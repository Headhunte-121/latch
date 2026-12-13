"""
Plan mode (look, then say what would change) and the task list the agent keeps for longer
work.
"""
import json
import sys

import pytest

import app as app_module
from core.agent.loop import MAX_LIST_STEPS, MAX_STEPS
from core.agent.tasks import MAX_TASKS, read_tasks
from core.agent.tools import PLANNING
from core.storage.db import SessionLocal
from test_permissions import Chat, done, edit, folder, run  # noqa: F401  (folder is a fixture)

PLAN = "1. Change alpha to beta in notes.txt.\n2. Run the check."


@pytest.fixture
def chat(folder, monkeypatch):
    monkeypatch.setattr(app_module, "commands_enabled", True)
    yield Chat(monkeypatch, folder)
    for _, command in list(app_module._commands.values()):
        command.stop()
        command.finished.wait(10)
    app_module.mcp_manager.close_all()  # release folders used by tool servers


def set_mode(chat, mode):
    response = chat.post("/api/permissions", mode=mode)
    assert response.status_code == 200, response.get_json()
    return response.get_json()


def tool_names(model, call=0):
    return {tool["function"]["name"] for tool in model.calls[call][1]}


def system_prompt(model, call=0):
    return model.calls[call][0][0]["content"]


def todo(*items):
    return [("update_tasks", {"tasks": [{"title": title, "status": status}
                                        for title, status in items]})]


def tasks_of(chat):
    return [(t["title"], t["status"]) for t in chat.get("/api/tasks").get_json()["tasks"]]


def contents(chat):
    return [m["content"] for m in chat.results()]


# ---------------------------------------------------------------- plan mode
def test_plan_mode_offers_only_ways_to_look(chat):
    set_mode(chat, "plan")
    model = chat.model(PLAN)
    assert done(chat.stream(prompt="rename alpha")) == ["complete"]
    names = tool_names(model)
    assert {"list_files", "read_file", "search_code", "project__workspace_stats"} <= names
    assert not names & {"edit_file", "write_file", "run_command", "update_tasks"}
    # Only the tool listed in autoApprove is offered from the server.
    assert [n for n in names if n.startswith("project__")] == ["project__workspace_stats"]
    assert "plan mode" in system_prompt(model)
    assert "request the tests" not in system_prompt(model)


@pytest.mark.parametrize("calls", [
    edit("alpha", "beta"),
    [("write_file", {"path": "new.txt", "content": "x\n"})],
    run("python check.py"),
])
def test_nothing_changes_while_planning_even_if_asked(chat, folder, calls):
    set_mode(chat, "plan")
    chat.model(calls, PLAN)
    assert done(chat.stream(prompt="change it")) == ["complete"]
    assert contents(chat) == [PLANNING]
    assert (folder / "notes.txt").read_text() == "alpha\n" and not (folder / "new.txt").exists()
    assert chat.get("/api/proposals").get_json()["proposals"] == []
    assert chat.get("/api/mcp/calls").get_json()["calls"] == []


def test_an_always_allowed_command_does_not_run_while_planning(chat, folder):
    command = f'"{sys.executable}" -c "open(\'ran.txt\', \'w\')"'
    chat.allow_command(command)
    set_mode(chat, "plan")
    chat.model(run(command), PLAN)
    chat.stream(prompt="check it")
    assert contents(chat) == [PLANNING] and not (folder / "ran.txt").exists()


def test_a_tool_that_needs_approval_is_refused_while_planning(chat):
    chat_tools = [t.qualified_name for t in app_module.mcp_manager.tools(str(chat.folder))
                  if not t.auto_approve]
    assert chat_tools, "the project server should have a tool that asks"
    set_mode(chat, "plan")
    chat.model([(chat_tools[0], {})], PLAN)
    chat.stream(prompt="look")
    assert contents(chat) == [PLANNING]
    assert chat.get("/api/mcp/calls").get_json()["calls"] == []


def test_switching_to_plan_during_a_reply_stops_further_changes(chat, folder):
    chat.post("/api/permissions", mode="edits")
    model = chat.model(edit("alpha", "beta"), edit("beta", "gamma"), "ok")
    events = chat.agent(model).run(chat.id, folder, "change it twice")
    for event in events:
        if event["type"] == "tool":
            set_mode(chat, "plan")
            break
    list(events)
    assert (folder / "notes.txt").read_text() == "beta\n"
    assert contents(chat)[-1] == PLANNING


def test_plan_mode_can_be_chosen_without_a_folder(monkeypatch):
    client = app_module.app.test_client()
    headers = {"X-Session-ID": "plan-without-folder"}
    reply = client.post("/api/permissions", headers=headers, json={"mode": "plan"})
    assert reply.status_code == 200 and reply.get_json()["mode"] == "plan"


def test_changing_folder_keeps_plan_mode(chat, tmp_path):
    set_mode(chat, "plan")
    assert chat.choose(tmp_path).status_code == 200
    assert chat.permissions()["mode"] == "plan"


# ---------------------------------------------------------------- starting a plan
def test_a_plan_can_be_started_once_the_chat_ends_with_one(chat, folder):
    assert set_mode(chat, "plan")["plan_ready"] is False
    chat.model(PLAN)
    chat.stream(prompt="rename alpha")
    assert chat.permissions()["plan_ready"] is True

    model = chat.model(edit("alpha", "beta"))
    events = chat.stream(start_plan="ask")
    assert done(events) == ["approval"]
    assert chat.permissions()["mode"] == "ask" and chat.permissions()["plan_ready"] is False
    started = events[0]["message"]
    assert events[0]["type"] == "user" and started["metadata"] == {"plan": True}
    assert PLAN in started["content"] and "approve" in started["content"]
    assert {"edit_file", "run_command", "update_tasks"} <= tool_names(model)
    assert "plan mode" not in system_prompt(model)
    assert (folder / "notes.txt").read_text() == "alpha\n"  # still asks


def test_a_plan_can_be_started_applying_changes(chat, folder):
    set_mode(chat, "plan")
    chat.model(PLAN)
    chat.stream(prompt="rename alpha")
    chat.model(edit("alpha", "beta"), "Done.")
    assert done(chat.stream(start_plan="edits")) == ["complete"]
    assert chat.permissions()["mode"] == "edits"
    assert (folder / "notes.txt").read_text() == "beta\n"


def test_the_plan_survives_when_older_messages_are_left_out(chat):
    set_mode(chat, "plan")
    chat.model(PLAN)
    chat.stream(prompt="rename alpha " + "padding " * 3000)
    model = chat.model("Done.")
    model.num_ctx = 2048
    chat.stream(start_plan="ask")
    sent = [m["content"] for m in model.calls[0][0][1:]]
    assert len(sent) == 1 and PLAN in sent[0]


def test_an_ordinary_answer_is_not_offered_as_a_plan(chat):
    chat.model("Just an answer.")
    chat.stream(prompt="hello")
    assert set_mode(chat, "plan")["plan_ready"] is False
    assert chat.post("/api/chat/stream", start_plan="ask").status_code == 400


def test_a_stopped_plan_is_not_offered(chat, folder):
    set_mode(chat, "plan")
    events = chat.agent(chat.model(PLAN)).run(chat.id, folder, "plan")
    for event in events:
        if event["type"] == "content":
            break
    events.close()
    assert chat.get("/history").get_json()["history"][-1]["metadata"] == {"stopped": True}
    assert chat.permissions()["plan_ready"] is False


def test_thinking_is_not_part_of_the_plan(chat):
    set_mode(chat, "plan")
    chat.model("<think>secret musing</think>" + PLAN)
    chat.stream(prompt="plan")
    model = chat.model("Done.")
    events = chat.stream(start_plan="ask")
    assert "secret musing" not in events[0]["message"]["content"]
    assert model.calls


@pytest.mark.parametrize("script", [
    (run("python check.py"), ""),          # ends with an empty reply
    ([("read_file", {"path": "notes.txt"})],) * 3,  # ends in a loop, with no reply
])
def test_there_is_nothing_to_start_without_a_reply(chat, script):
    set_mode(chat, "plan")
    chat.model(*script)
    chat.stream(prompt="plan")
    assert chat.permissions()["plan_ready"] is False
    refused = chat.post("/api/chat/stream", start_plan="ask")
    assert refused.status_code == 400 and chat.permissions()["mode"] == "plan"


def test_a_plan_cannot_be_started_outside_plan_mode(chat):
    chat.model("Just an answer.")
    chat.stream(prompt="hello")
    assert chat.post("/api/chat/stream", start_plan="ask").status_code == 400
    assert chat.post("/api/chat/stream", start_plan="plan").status_code == 400
    assert chat.post("/api/chat/stream", start_plan=True).status_code == 400
    # The chat is free again afterwards.
    chat.model("Still here.")
    assert done(chat.stream(prompt="again")) == ["complete"]


def test_a_broad_folder_cannot_start_a_plan_applying_changes(chat, monkeypatch):
    set_mode(chat, "plan")
    chat.model(PLAN)
    chat.stream(prompt="plan")
    monkeypatch.setattr(app_module, "edits_problem", lambda db, sid, ws: "it is too broad")
    refused = chat.post("/api/chat/stream", start_plan="edits")
    assert refused.status_code == 400 and "too broad" in refused.get_json()["error"]
    assert chat.permissions()["mode"] == "plan"


# ---------------------------------------------------------------- the task list
def test_the_agent_keeps_a_task_list(chat):
    model = chat.model(todo(("Read", "in_progress"), ("Change", "pending")), "Working on it.")
    events = chat.stream(prompt="do two things")
    assert done(events) == ["complete"]
    assert tasks_of(chat) == [("Read", "in_progress"), ("Change", "pending")]
    result = next(e["message"] for e in events if e["type"] == "tool")
    assert result["content"] == "Task list updated: 0 of 2 done. Carry on."
    assert [t["title"] for t in result["metadata"]["tasks"]] == ["Read", "Change"]
    assert "update_tasks" in tool_names(model)


def test_the_task_list_needs_no_approval(chat):
    chat.model(todo(("Only", "done")), "Done.")
    assert done(chat.stream(prompt="go")) == ["complete"]
    assert chat.get("/api/mcp/calls").get_json()["calls"] == []


def test_an_unfinished_list_stays_and_is_repeated_to_the_model(chat):
    chat.model(todo(("Read", "done"), ("Change", "pending")), "Half way.")
    chat.stream(prompt="first")
    model = chat.model("Next.")
    chat.stream(prompt="carry on")
    assert tasks_of(chat) == [("Read", "done"), ("Change", "pending")]
    assert "[x] Read\n[ ] Change" in model.calls[0][0][-1]["content"]
    assert "task list so far" not in system_prompt(model)  # the start stays the same


def test_a_finished_list_is_dropped_when_the_next_request_starts(chat):
    chat.model(todo(("Read", "done")), "Finished.")
    chat.stream(prompt="first")
    assert tasks_of(chat) == [("Read", "done")]  # still shown after the reply
    model = chat.model("Sure.")
    chat.stream(prompt="something else")
    assert tasks_of(chat) == [] and "task list so far" not in json.dumps(model.calls[0][0])


def test_a_message_sent_mid_task_keeps_a_finished_list(chat, folder):
    model = chat.model(todo(("Read", "done")), "Finished.")
    events = chat.agent(model).run(chat.id, folder, "first")
    for event in events:
        if event["type"] == "tool":
            chat.post("/api/chat/queue", prompt="one more thing")
            break
    list(events)
    assert tasks_of(chat) == [("Read", "done")]


def test_the_user_can_dismiss_the_list(chat):
    chat.model(todo(("Read", "pending")), "ok")
    chat.stream(prompt="first")
    assert chat.delete("/api/tasks").get_json() == {"tasks": []}
    assert tasks_of(chat) == []


def test_an_empty_list_clears_it(chat):
    chat.model(todo(("Read", "pending")), todo(), "ok")
    chat.stream(prompt="first")
    assert tasks_of(chat) == []


@pytest.mark.parametrize("action", ["clear", "folder"])
def test_clearing_the_chat_or_changing_folder_removes_the_list(chat, tmp_path, action):
    chat.model(todo(("Read", "pending")), "ok")
    chat.stream(prompt="first")
    if action == "clear":
        assert chat.post("/clear").status_code == 200
    else:
        chat.choose(tmp_path)
    assert tasks_of(chat) == []


def test_each_chat_has_its_own_list(chat, folder, monkeypatch):
    chat.model(todo(("Mine", "pending")), "ok")
    chat.stream(prompt="first")
    other = Chat(monkeypatch, folder)
    assert tasks_of(other) == []
    other.delete("/api/tasks")
    assert tasks_of(chat) == [("Mine", "pending")]


def test_list_updates_do_not_use_up_the_step_limit(chat):
    updates = [todo((f"step {n}", "in_progress")) for n in range(MAX_LIST_STEPS)]
    reads = [[("search_code", {"query": f"word{n}"})] for n in range(MAX_STEPS - 1)]
    model = chat.model(*updates, *reads, "All done.")
    assert done(chat.stream(prompt="long work")) == ["complete"]
    assert len(model.calls) == MAX_STEPS + MAX_LIST_STEPS


def test_endless_list_updates_still_stop(chat):
    updates = [todo((f"step {n}", "in_progress")) for n in range(MAX_STEPS + MAX_LIST_STEPS + 5)]
    model = chat.model(*updates)
    assert done(chat.stream(prompt="loop")) == ["step_limit"]
    assert len(model.calls) == MAX_STEPS + MAX_LIST_STEPS


@pytest.mark.parametrize("sent, expected", [
    (["First", "  Second   thing "], [("First", "pending"), ("Second thing", "pending")]),
    ([{"title": "A", "status": "Completed"}, {"title": "B", "status": "in-progress"}],
     [("A", "done"), ("B", "in_progress")]),
    ([{"title": "x" * 500}], [("x" * 200, "pending")]),
])
def test_a_slightly_wrong_list_is_tidied(sent, expected):
    assert [(t["title"], t["status"]) for t in read_tasks(sent)] == expected


@pytest.mark.parametrize("sent", [
    [{"status": "done"}], [{"title": "  "}], [{"title": "A", "status": "maybe"}], [7],
    ["t"] * (MAX_TASKS + 1),
])
def test_a_wrong_list_is_explained_to_the_model(chat, sent):
    chat.model(todo(("Keep me", "pending")), [("update_tasks", {"tasks": sent})], "ok")
    chat.stream(prompt="go")
    assert contents(chat)[-1].startswith("Error: ")
    assert tasks_of(chat) == [("Keep me", "pending")]  # the good list stays


def test_an_old_database_gains_the_list_column(tmp_path):
    from sqlalchemy import create_engine

    from core.storage.models import init_db

    engine = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    with engine.connect() as conn:
        conn.exec_driver_sql(
            "CREATE TABLE sessions (id INTEGER PRIMARY KEY, session_id VARCHAR(64) NOT NULL, "
            "name VARCHAR(128), workspace TEXT, created_at DATETIME, updated_at DATETIME)")
        conn.exec_driver_sql("INSERT INTO sessions (session_id, name) VALUES ('old', 'Old chat')")
        conn.commit()
    init_db(engine)
    init_db(engine)
    with engine.connect() as conn:
        row = conn.exec_driver_sql(
            "SELECT name, permission_mode, task_list FROM sessions").fetchone()
    engine.dispose()
    assert tuple(row) == ("Old chat", None, None)
