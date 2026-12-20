"""
Measure Latch on real coding tasks with the local model.

    python evals/run.py                      all tasks once
    python evals/run.py fix_bug follow_up    chosen tasks
    python evals/run.py --repeat 3           each task three times

Everything happens in a temporary folder with a temporary database. Requested changes
are approved automatically there, as a user clicking Apply would. Results are saved
to evals/results/.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evals.tasks import TASKS, Task  # noqa: E402

MAX_ROUNDS = 6  # a message, then up to five approvals


def send(client, headers, prompt: str, record: dict) -> None:
    """Send one message and approve whatever the agent asks for until it stops."""
    body = {"prompt": prompt}
    for _ in range(MAX_ROUNDS):
        response = client.post("/api/chat/stream", headers=headers, json=body)
        resume = False
        for line in response.get_data(as_text=True).splitlines():
            event = json.loads(line)
            if event["type"] == "assistant":
                record["model_calls"] += 1
                if event["message"]["content"]:
                    record["replies"].append(event["message"]["content"])
                stats = (event["message"]["metadata"] or {}).get("stats", {})
                record["largest_prompt"] = max(record["largest_prompt"], stats.get("prompt_tokens") or 0)
            elif event["type"] == "tool":
                meta = event["message"]["metadata"]
                record["tools"].append({
                    "name": meta["tool_name"], "arguments": meta["arguments"], "status": meta["status"],
                    "result": event["message"]["content"][:300]})
                if meta["status"] == "pending":
                    kind, base = (("proposal", "proposals") if "proposal" in meta
                                  else ("mcp_call", "mcp/calls"))
                    # Never run a model's command, or send its web request, unattended:
                    # this is your real computer and network.
                    unattended = ("run_command", "web_fetch", "web_search")
                    decision = "reject" if meta["tool_name"] in unattended else "approve"
                    decided = client.post(f"/api/{base}/{meta[kind]['id']}/decision",
                                          headers=headers, json={"decision": decision}).get_json()
                    resume = resume or bool(decided.get("resume"))
            elif event["type"] == "error":
                record["errors"].append(event["message"])
            elif event["type"] == "done":
                record["endings"].append(event["reason"])
        if not resume:
            return
        body = {"resume": True}


def run_task(task: Task, client, workdir: Path) -> dict:
    root = workdir / f"{task.name}-{uuid.uuid4().hex[:6]}"
    task.create_project(root)
    headers = {"X-Session-ID": f"eval-{uuid.uuid4()}"}
    client.post("/api/session/workspace", headers=headers, json={"path": str(root)})
    record = {"task": task.name, "passed": False, "model_calls": 0, "largest_prompt": 0,
              "tools": [], "replies": [], "errors": [], "endings": []}
    started = time.perf_counter()
    for prompt in task.prompts:
        send(client, headers, prompt, record)
    record["seconds"] = round(time.perf_counter() - started, 1)
    try:
        record["passed"] = bool(task.check(root, record["replies"]))
    except Exception as exc:  # a missing or unreadable file is a failed task
        record["errors"].append(f"check: {exc!r}")
    return record


def describe(record: dict) -> str:
    failed_tools = sum(t["status"] == "error" for t in record["tools"])
    return (f"{'PASS' if record['passed'] else 'FAIL'}  {record['task']:<24} "
            f"{record['seconds']:>6}s  {record['model_calls']} model calls, "
            f"{len(record['tools'])} tools ({failed_tools} failed)")


def choose_model(latch, provider, model):
    """The main model for this run. The choice is saved only in the temporary folder."""
    if provider or model:
        provider = provider or "ollama"
        known = latch.models_hub.describe()["providers"]
        picks = next((p["picks"] for p in known if p["id"] == provider), {})
        # Asking for a provider on the command line is agreeing to send it the tasks.
        latch.models_hub.update({"consent": provider, "roles": {
            "main": {"provider": provider, "model": model or picks.get("main", "")}}})
    return latch.models_hub.client("main")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Latch's coding tasks with a real model")
    parser.add_argument("tasks", nargs="*", help="task names (default: all)")
    parser.add_argument("--repeat", type=int, default=1, help="runs per task")
    parser.add_argument("--provider", help="ollama (default), gemini, openai, anthropic, groq, ... "
                        "A cloud provider receives the small task projects and may charge you.")
    parser.add_argument("--model", help="model name; required for a provider without a suggestion")
    options = parser.parse_args()
    unknown = set(options.tasks) - {t.name for t in TASKS}
    if unknown:
        parser.error(f"unknown task(s): {', '.join(sorted(unknown))}")
    chosen = [t for t in TASKS if not options.tasks or t.name in options.tasks]

    workdir = Path(tempfile.mkdtemp(prefix="latch_eval_"))
    os.environ["AGENT_DB_PATH"] = str(workdir / "eval.db")  # before the app is imported
    os.environ["LATCH_COMMANDS"] = "off"                    # nothing is executed unattended
    os.environ.setdefault("LATCH_KEYS_FILE", str(ROOT / "state" / ".env"))  # your keys
    import app as latch  # noqa: E402
    latch.LAUNCH_TOKEN = None  # requests here never leave this process

    try:
        main_model = choose_model(latch, options.provider, options.model)
    except latch.SettingsError as err:
        print(err)
        shutil.rmtree(workdir, ignore_errors=True)
        return 2
    if main_model.provider == "ollama" and main_model.installed_models() is None:
        print("Ollama is not running. Start it, then run this again.")
        return 2
    if not main_model.ready:
        print(f"{main_model.label} is not set up. Add its API key, then run this again.")
        return 2

    client = latch.app.test_client()
    records = []
    try:
        for _ in range(max(1, options.repeat)):
            for task in chosen:
                records.append(run_task(task, client, workdir))
                print(describe(records[-1]), flush=True)
    finally:
        latch.mcp_manager.close_all()
        latch.engine.dispose()
        shutil.rmtree(workdir, ignore_errors=True)

        if records:
            passed = sum(r["passed"] for r in records)
            seconds = sum(r.get("seconds", 0) for r in records)
            print(f"\n{passed}/{len(records)} passed in {seconds:.0f}s "
                  f"with {main_model.model}")
            results = ROOT / "evals" / "results"
            results.mkdir(exist_ok=True)
            report = results / f"{datetime.now():%Y%m%d-%H%M%S}.json"
            report.write_text(json.dumps({
                "provider": main_model.provider, "model": main_model.model,
                "num_ctx": main_model.num_ctx, "passed": passed, "runs": len(records),
                "records": records}, indent=1), encoding="utf-8")
            print(f"Details: {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
