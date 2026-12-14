"""Tests of the public surface: `pa_envs.api`, the scaffold, the HTTP service and the examples.

    python -m pytest -q tests
"""
from __future__ import annotations

import importlib.util
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from pa_envs import api

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "data" / "dev" / "live_dev.jsonl"


@pytest.fixture(scope="module")
def tasks():
    return api.load_tasks(DEV, limit=4)


def _example(name: str):
    spec = importlib.util.spec_from_file_location(f"example_{name}", ROOT / "examples" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_load_tasks_filters():
    all_tasks = api.load_tasks(DEV)
    assert len(all_tasks) == 54
    one = api.load_tasks(DEV, only=all_tasks[5]["task_id"])
    assert [t["task_id"] for t in one] == [all_tasks[5]["task_id"]]
    with pytest.raises(ValueError):
        api.load_tasks(DEV, only="no_such_task")


def test_every_dev_task_has_a_turn_budget_input():
    for t in api.load_tasks(DEV):
        assert int(t["meta"]["gold_n_actions"]) > 0, t["task_id"]


def test_selfcheck(tasks):
    for row in api.selfcheck(tasks[:2]):
        assert row["ok"], row
        assert row["reference"] and not row["noop"] and not row["extra_action"]
        assert row["n_counter_examples"] >= 3 and not row["counter_examples_passing"]


def test_reference_agent_passes_through_the_standard_driver(tasks):
    for t in tasks:
        r = api.run_episode(t, api.reference_agent(t), session_log=True)
        assert r["success"] and r["error"] is None, (t["task_id"], r["details"].get("failed"), r["stop_reason"])
        log = r["details"]["session_log"]
        assert any(x["type"] == "call" for x in log) and any(x["type"] == "deliver" for x in log)


def test_doing_nothing_fails_with_named_checks(tasks):
    r = api.run_episode(tasks[0], _example("custom_agent").patient_agent)
    assert not r["success"] and r["error"] is None
    assert r["details"]["failed"] and r["details"]["fail_categories"]


def test_custom_agent_receives_openai_formatted_tools(tasks):
    seen = []

    def spy_agent(messages, tools):
        seen.append(tools)
        return {"content": "done", "tool_calls": None}

    r = api.run_episode(tasks[0], spy_agent)
    assert r["error"] is None and seen
    tools = seen[0]
    assert tools and all(isinstance(t, dict) and t.get("type") == "function" and isinstance(t.get("function"), dict) for t in tools)
    assert all({"name", "description", "parameters"} <= set(t["function"].keys()) for t in tools)


def test_hand_written_loop_is_conforming(tasks):
    run = _example("manual_loop").run
    svc = api.make_service(tasks)
    for t in tasks[:3]:
        v = run(svc, t, api.reference_agent(t))
        assert v["success"], (t["task_id"], v["details"].get("failed"))


def test_evaluate_writes_results_and_resumes(tasks, tmp_path):
    rows = api.evaluate(tasks[:2], None, agent_factory=api.reference_agent, workers=2, out=tmp_path)
    assert [r["success"] for r in rows] == [True, True]
    assert len((tmp_path / "results.jsonl").read_text().splitlines()) == 2
    assert len(list((tmp_path / "traj").glob("*.json.gz"))) == 2
    assert api.evaluate(tasks[:2], None, agent_factory=api.reference_agent, out=tmp_path) == []      # all done


def test_http_service_roundtrip(tasks):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    threading.Thread(target=api.serve, args=(tasks[:2], "127.0.0.1", port), daemon=True).start()
    from pa_envs.client import EnvClient
    client = EnvClient(f"http://127.0.0.1:{port}")
    for _ in range(100):
        try:
            client.health()
            break
        except Exception:  # noqa: BLE001
            time.sleep(0.1)
    t = tasks[0]
    r = api.run_episode(t, api.reference_agent(t), service=f"http://127.0.0.1:{port}")
    assert r["success"] and r["error"] is None, r


def test_new_app_scaffold_passes_the_gate(tmp_path):
    from pa_envs.scaffold import new_app
    files = new_app("Pharmacy", tmp_path)
    assert {f.name for f in files} == {"pharmacy_app.py", "gen_pharmacy.py", "CHECKLIST.md"}
    with pytest.raises(FileExistsError):
        new_app("Pharmacy", tmp_path)
    with pytest.raises(ValueError):
        new_app("pharmacy", tmp_path)
    with pytest.raises(ValueError):
        new_app("Reservations", tmp_path)                     # already registered
    out = tmp_path / "tasks"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    p = subprocess.run([sys.executable, "-W", "ignore", str(tmp_path / "pharmacy" / "gen_pharmacy.py"), "--out", str(out)],
                       capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    summary = json.loads(p.stdout)
    assert summary["tasks"] == 8 and summary["gate1_pass"] == 8 and summary["gate3_pass"] == 8
    assert summary["counter_examples"] == summary["scoring_zero"] > 0
    # the generated tasks load and judge in a fresh process that knows the plugin only through PA_LIVE_PLUGINS
    env["PA_LIVE_PLUGINS"] = str(tmp_path / "pharmacy" / "pharmacy_app.py")
    p = subprocess.run([sys.executable, "-W", "ignore", "-m", "pa_envs.cli", "selfcheck", "--tasks", str(out / "tasks.jsonl")],
                       capture_output=True, text=True, env=env, cwd=ROOT)
    assert p.returncode == 0 and "4/4 tasks OK" in p.stdout, p.stdout[-2000:] + p.stderr[-2000:]
    p = subprocess.run([sys.executable, "-W", "ignore", "-m", "pa_envs.cli", "eval", "--tasks", str(out / "tasks.jsonl"),
                        "--agent", "reference", "--out", str(tmp_path / "run")], capture_output=True, text=True, env=env, cwd=ROOT)
    assert "pass 4/4" in p.stdout, p.stdout[-2000:] + p.stderr[-2000:]
