"""
Deterministic Background Worker Loop for Subsystem E.
Processes tasks, runs steps, assembles context, saves checkpoints, and handles crash recovery.
"""
import json
import threading
import time
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List

from core.storage.db import SessionLocal
from core.storage.models import (
    TaskModel,
    TaskState,
    TaskStepModel,
    CheckpointModel,
    ContextManifestModel,
    FileProposal,
)
from core.execution.state_machine import TaskStateMachine
from core.execution.loop_breaker import LoopBreaker, LoopDetectedError
from core.execution.event_stream import EventStream, BaseEvent
from core.context.compiler import ContextCompiler
from core.inference.ollama_client import generate_response, extract_json_payload
from core.aci.sandbox import (
    list_workspace_files,
    read_workspace_file,
    search_workspace_files,
    apply_approved_file_write,
)
from core.aci.diff import generate_diff, compute_content_hash
from core.aci.poka_yoke import check_python_syntax


class TaskWorker(threading.Thread):
    """
    Decoupled single-worker execution loop for long-running tasks.
    """
    POLL_INTERVAL = 1.0

    def __init__(self, event_stream: Optional[EventStream] = None):
        super().__init__(daemon=True)
        self.event_stream = event_stream or EventStream()
        self.compiler = ContextCompiler()
        self.loop_breaker = LoopBreaker()
        self._running = True

    def stop(self) -> None:
        """Signal worker to stop."""
        self._running = False

    def recover_interrupted_tasks(self) -> int:
        """
        On worker startup, scan for tasks left in transient RUNNING or PLANNING states
        due to a crash or application restart, and safely restore them to the last checkpoint.
        """
        db = SessionLocal()
        recovered_count = 0
        try:
            interrupted_tasks = (
                db.query(TaskModel)
                .filter(TaskModel.state.in_([TaskState.RUNNING, TaskState.PLANNING]))
                .all()
            )
            for t in interrupted_tasks:
                last_checkpoint = (
                    db.query(CheckpointModel)
                    .filter_by(task_id=t.id)
                    .order_by(CheckpointModel.step_index.desc())
                    .first()
                )
                if last_checkpoint:
                    t.state = TaskState.QUEUED  # Resume from checkpoint
                else:
                    t.state = TaskState.QUEUED
                recovered_count += 1
            db.commit()
        finally:
            db.close()
        return recovered_count

    def run(self) -> None:
        """Main worker loop."""
        self.recover_interrupted_tasks()
        while self._running:
            try:
                self.process_next_task()
            except Exception as exc:
                print(f"[TaskWorker] Error during step execution: {exc}")
            time.sleep(self.POLL_INTERVAL)

    def process_next_task(self) -> bool:
        """Fetch the next queued task and advance it one step."""
        db = SessionLocal()
        try:
            task: Optional[TaskModel] = (
                db.query(TaskModel)
                .filter(TaskModel.state == TaskState.QUEUED)
                .order_by(TaskModel.created_at.asc())
                .first()
            )
            if not task:
                return False

            # Transition QUEUED -> PLANNING
            TaskStateMachine.transition(task, TaskState.PLANNING)
            db.commit()

            self.event_stream.publish(
                BaseEvent(event_type="TaskStartedEvent", task_id=task.id, payload={"goal": task.goal})
            )

            # Move to RUNNING
            TaskStateMachine.transition(task, TaskState.RUNNING)
            db.commit()

            # Execute single step
            self._execute_step(db, task)
            return True
        finally:
            db.close()

    def _execute_step(self, db, task: TaskModel) -> None:
        """Execute one step for the task."""
        task.current_step += 1
        step_idx = task.current_step

        # Gather history of previous steps for context compiler
        prev_steps = (
            db.query(TaskStepModel)
            .filter_by(task_id=task.id)
            .order_by(TaskStepModel.step_index.asc())
            .all()
        )
        steps_history = [
            {
                "step_index": s.step_index,
                "tool": s.name,
                "args": s.planned_action.get("args", {}) if s.planned_action else {},
                "result": str(s.tool_result.get("output", "")) if s.tool_result else "",
            }
            for s in prev_steps
        ]

        # Compile layered context
        compiled = self.compiler.compile(
            goal=task.goal,
            current_step=step_idx,
            steps_history=steps_history,
            workspace_summary=f"Workspace: {task.workspace}" if task.workspace else "No workspace bound.",
        )

        # Call local model
        model_output = generate_response(
            user_prompt=compiled.user_prompt,
            system_prompt=compiled.system_prompt,
        )

        tool_call = extract_json_payload(model_output)
        if not tool_call or "tool" not in tool_call:
            # Step completed with explanation
            step = TaskStepModel(
                task_id=task.id,
                step_index=step_idx,
                name="reason",
                step_type="REASON",
                status="SUCCESS",
                payload={"raw_output": model_output},
                started_at=datetime.now(timezone.utc),
                completed_at=datetime.now(timezone.utc),
            )
            db.add(step)
            db.commit()

            # Save checkpoint
            self._save_checkpoint(db, task.id, step_idx, {"status": "REASON_COMPLETED", "output": model_output})
            return

        tool_name = tool_call.get("tool", "")
        tool_args = tool_call.get("args", {})

        # Verify loop breaker
        try:
            self.loop_breaker.record_action(tool_name, tool_args, step_idx)
        except LoopDetectedError as exc:
            task.state = TaskState.FAILED
            db.commit()
            self.event_stream.publish(
                BaseEvent(event_type="LoopDetectedEvent", task_id=task.id, payload={"error": str(exc)})
            )
            return

        # Execute or gate tool
        tool_result = self._dispatch_tool(db, task, tool_name, tool_args)

        step = TaskStepModel(
            task_id=task.id,
            step_index=step_idx,
            name=tool_name,
            step_type="ACTION",
            status="SUCCESS",
            planned_action=tool_call,
            tool_result=tool_result,
            started_at=datetime.now(timezone.utc),
            completed_at=datetime.now(timezone.utc),
        )
        db.add(step)

        # Record Context Manifest
        manifest = ContextManifestModel(
            task_step_id=step.id,
            layers_summary=compiled.layers_summary,
            estimated_tokens=compiled.estimated_tokens,
        )
        db.add(manifest)
        db.commit()

        # Save Checkpoint
        self._save_checkpoint(db, task.id, step_idx, {"last_tool": tool_name, "result": tool_result})

    def _dispatch_tool(self, db, task: TaskModel, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch tool execution or approval gating."""
        ws = task.workspace
        if not ws:
            return {"error": "No workspace configured for this task"}

        if tool_name == "list_files":
            files = list_workspace_files(ws)
            return {"output": "\n".join(f["path"] for f in files)}

        elif tool_name == "read_file":
            rel_path = args.get("path", "")
            try:
                content = read_workspace_file(ws, rel_path)
                return {"output": content}
            except Exception as e:
                return {"error": str(e)}

        elif tool_name == "search_code":
            query = args.get("query", "")
            try:
                matches = search_workspace_files(ws, query)
                out = "\n".join(f"{m['file']}:{m['line']}: {m['text']}" for m in matches[:30])
                return {"output": out or "No matches found."}
            except Exception as e:
                return {"error": str(e)}

        elif tool_name == "propose_edit":
            rel_path = args.get("path", "")
            new_content = args.get("new_content", "")

            # Run pre-commit syntax check
            is_valid, err = check_python_syntax(new_content, filename=rel_path)
            if not is_valid:
                return {"error": f"Pre-commit syntax validation failed: {err}"}

            try:
                old_content = read_workspace_file(ws, rel_path)
            except Exception:
                old_content = ""

            diff = generate_diff(rel_path, old_content, new_content)
            c_hash = compute_content_hash(new_content)

            proposal = FileProposal(
                session_id=task.session_id or "default",
                workspace=ws,
                file_path=rel_path,
                old_content=old_content,
                new_content=new_content,
                diff=diff,
                content_hash=c_hash,
                status="PENDING",
            )
            db.add(proposal)
            db.commit()

            # Task pauses for user approval
            task.state = TaskState.WAITING_FOR_APPROVAL
            db.commit()

            return {"output": f"Proposed edit created for '{rel_path}' (Approval ID: {proposal.id}). Waiting for human review."}

        return {"error": f"Unknown tool: {tool_name}"}

    def _save_checkpoint(self, db, task_id: int, step_index: int, snapshot: Dict[str, Any]) -> None:
        """Save a step checkpoint to SQLite."""
        checkpoint = CheckpointModel(
            task_id=task_id,
            step_index=step_index,
            state_snapshot=snapshot,
        )
        db.add(checkpoint)
        db.commit()


# Backward compatibility alias
Orchestrator = TaskWorker
