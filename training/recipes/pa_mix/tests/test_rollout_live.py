"""Event-driven tasks: the event-driven branch of the training rollout + the evaluation driver run_episode_v3, against
a real pool_server.

The tasks are built on the spot with `pa_envs.live.tasks.build_task` (two of them: live_desk L1, live_days L2). The
server and the task builder run in an interpreter that has the ARE package (event-driven sessions depend on it): the
one that runs pytest, or PA_ARE_PYTHON. The rollout / evaluation driver run in the pytest interpreter and reach the
server over HTTP. Without the ARE package or the scripted model `scripted.py` the whole file is skipped.

Covered:
- the reference policy scores 1 through the training path, a no-op 0, an unrequested extra action 0; the evaluation
  driver gives the same three results
- the messages appended to the conversation are the same, one by one, in training and evaluation (tool results,
  notification / interruption / wake-up messages); the opening system / user messages and the tool list are the same
- turn limit = max(30, 2×(number of calls of the reference policy + number of wake-ups)+10); only the session's own
  system prompt is used
- protocol rule b: text written in the same reply as a wait does not count as delivered; with `deliver` it does
- live not enabled in cfg: the open arguments are the same as before and the observation has no live (legacy path)
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import importlib.util  # noqa: E402

from conftest import ENVS_DIR, Server  # noqa: E402

# Interpreter for the task builder and the event-driven server (both need the ARE package): the one that runs pytest,
# or PA_ARE_PYTHON. `scripted.py` (a model that plays a fixed list of moves) must be importable: next to the tests or
# on PYTHONPATH.
ARE_PY = Path(os.environ.get("PA_ARE_PYTHON") or sys.executable)
SCRIPTED = importlib.util.find_spec("scripted")
LIVE_OK = bool(SCRIPTED and ARE_PY.exists() and (os.environ.get("PA_ARE_PYTHON") or importlib.util.find_spec("are")))
LIVE_SKIP_REASON = "needs the ARE package (or PA_ARE_PYTHON) and the scripted model scripted.py on sys.path"
pytestmark = pytest.mark.skipif(not LIVE_OK, reason=LIVE_SKIP_REASON)

from pa_mix.pa_common import EnvPool, PAMixConfig  # noqa: E402
from pa_mix.pa_rollout import run_episode  # noqa: E402

EXEC = ThreadPoolExecutor(max_workers=4)
CASES = [("live_desk", "L1", 0), ("live_days", "L2", 0)]

_BUILD = r"""
import json, sys
sys.path.insert(0, %(exp)r)
from pa_envs.evolve.registry import make_env
from pa_envs.live import tasks as LT
from scripted import live_scripts
from pa_envs.server import n_wake_of
out = {"tasks": [], "scripts": {}, "n_wake": {}}
for fam, tier, i in %(cases)r:
    dyn = LT.build_task(fam, tier, i)[0]
    out["tasks"].append(dyn)
env = make_env(out["tasks"], include_pool=False)
for t in out["tasks"]:
    out["scripts"][t["task_id"]] = live_scripts(env, t)
    out["n_wake"][t["task_id"]] = n_wake_of(t)
json.dump(out, open(%(dst)r, "w"))
"""


@pytest.fixture(scope="module")
def live_env():
    tmp = Path(tempfile.mkdtemp(prefix="u2_live_"))
    dst = tmp / "built.json"
    code = _BUILD % {"exp": str(Path(SCRIPTED.origin).parent), "cases": CASES, "dst": str(dst)}
    subprocess.run([str(ARE_PY), "-W", "ignore", "-c", code], cwd=str(ENVS_DIR), check=True,
                   env={**os.environ, "PYTHONPATH": str(ENVS_DIR)}, timeout=600)
    built = json.loads(dst.read_text())
    (tmp / "tasks").mkdir()
    with open(tmp / "tasks" / "live.jsonl", "w") as f:
        for t in built["tasks"]:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    old = {k: os.environ.get(k) for k in ("PA_WORLD_EVOLVE_ROOTS", "PA_POOL_TOOLS")}
    os.environ.update(PA_WORLD_EVOLVE_ROOTS=str(tmp), PA_POOL_TOOLS="task")
    try:
        srv = Server("are_evolve", module="pa_envs.evolve.pool_server", python=str(ARE_PY), ready_timeout=120,
                     extra=["--max-sessions", "16"])
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    yield srv, built
    srv.stop()


def v3_cfg(**kw) -> PAMixConfig:
    """The values of protocol v3 that concern the rollout (pa_envs/protocol_v3.env)."""
    from pa_envs.protocol import load_protocol
    p = load_protocol("v3")
    base = dict(max_turns=p.max_turns, per_turn_tokens=p.per_turn_tokens, ctx_budget=10 ** 7,
                max_parallel_calls=p.max_parallel_calls, max_tool_response_chars=p.tool_chars,
                turns_rule=p.turns_rule, turns_min=p.turns_min, turns_per_gold=p.turns_per_gold,
                turns_plus=p.turns_plus, ctx_mode=p.ctx_mode, ctx_trigger_frac=p.ctx_trigger_frac,
                live_text_with_wait=p.live_text_with_wait, live_out_clip=p.live_out_clip,
                live_system_prompt_mode=p.live_system_prompt_mode, live_turns_rule=p.live_turns_rule,
                open_fail_mode="raise")
    base.update(kw)
    return PAMixConfig.load(base)


def train(srv, tid, script, cfg=None):
    pool = EnvPool("are_evolve", [srv.url], timeout=120, cooldown_s=5)
    return asyncio.run(run_episode(
        cfg=cfg or v3_cfg(), pool=pool, task_id=tid, hooks=script.hooks(), prompt_length=10 ** 7,
        response_length=10 ** 7, executor=EXEC, fallback_messages=[{"role": "user", "content": "x"}]))


def evaluate(srv, tid, script, proto=None):
    from pa_envs.protocol import load_protocol, run_episode_v3
    return run_episode_v3(srv.url, tid, script.chat, proto or load_protocol("v3"), counter=lambda m, s: 0,
                          keep_messages=True)


@pytest.mark.parametrize("kind,want", [("reference", True), ("noop", False), ("extra", False)])
def test_train_and_eval_same_outcome_and_messages(live_env, kind, want):
    from scripted import Script, eval_feedback
    srv, built = live_env
    for t in built["tasks"]:
        tid = t["task_id"]
        turns = built["scripts"][tid][kind]
        s1, s2 = Script(turns), Script(turns)
        st = train(srv, tid, s1).stats
        ev = evaluate(srv, tid, s2)
        assert st.invalid_reason == "" and ev["error"] is None, (st.infra_errors, ev["error"])
        assert st.success is want and ev["success"] is want, (tid, kind, st.verify_details.get("failed"),
                                                            ev["details"].get("failed"))
        assert st.reward == float(want) and ev["reward"] == float(want)
        assert st.live and st.live_done and ev["live"]["done"]
        assert st.stop_reason == ev["stop_reason"] == "answered"
        # opening prompt and tool list
        assert s1.prompt_train == s2.prompt_eval
        tools_eval = [x.get("function", x) for x in s2.tools_eval]   # with or without the OpenAI wrapper
        assert [x["function"] for x in s1.tools_train] == tools_eval
        assert s1.prompt_train[0]["content"] == t["system_prompt"].strip() or \
            s1.prompt_train[0]["content"].startswith(t["system_prompt"].strip()[:200])
        assert "send_message_to_user" in {x["name"] for x in tools_eval}
        # every message appended to the conversation
        fb_eval = eval_feedback(ev, len(s2.prompt_eval))
        # when the episode ends after the tools of the last move, the training side does not append their results
        # (nothing is generated after them) while the evaluation side already has: these are the only difference
        last = ev["messages"][max(i for i, m in enumerate(ev["messages"]) if m["role"] == "assistant") + 1:]
        assert s1.fb_train == fb_eval[:len(s1.fb_train)]
        assert fb_eval[len(s1.fb_train):] == [{"role": m["role"], "content": m["content"]} for m in last]
        assert all(m["role"] == "tool" for m in last)
        assert st.live_injected == ev["live"]["injected"] and st.live_inject_turns == ev["live"]["inject_turns"]
        assert st.assistant_turns == ev["turns"] and st.tool_calls == ev["tool_calls"]
        gold_n = int(t["meta"].get("gold_n_actions") or 0)
        assert st.turn_budget == ev["max_turns"] == max(30, 2 * (gold_n + built["n_wake"][tid]) + 10)


def test_text_with_wait_drop_vs_deliver(live_env):
    from scripted import Script
    from pa_envs.protocol import load_protocol
    import dataclasses
    srv, built = live_env
    tid = built["tasks"][0]["task_id"]
    turns = [{"calls": [("wait", {})], "text": "I will remind you tomorrow."}]
    st = train(srv, tid, Script(turns)).stats
    assert st.verify_details["live_stats"]["n_says_with_wait"] == 0          # protocol rule b: not counted as delivered
    st2 = train(srv, tid, Script(turns), v3_cfg(live_text_with_wait="deliver")).stats
    assert st2.verify_details["live_stats"]["n_says_with_wait"] == 1
    ev = evaluate(srv, tid, Script(turns), dataclasses.replace(load_protocol("v3"), live_text_with_wait="deliver"))
    assert ev["details"]["live_stats"]["n_says_with_wait"] == 1
    ev = evaluate(srv, tid, Script(turns))
    assert ev["details"]["live_stats"]["n_says_with_wait"] == 0


def test_max_turns_truncates_and_still_judged(live_env):
    from scripted import Script
    srv, built = live_env
    tid = built["tasks"][1]["task_id"]
    st = train(srv, tid, Script([], tail={"calls": [("Contacts__search_contacts", {"query": "zz"})]})).stats
    assert st.stop_reason == "max_turns" and st.assistant_turns == st.turn_budget
    assert st.verified and st.success is False and st.verify_details["live_stats"]["truncated"] is True


def test_live_off_keeps_old_open(live_env):
    from scripted import Script
    srv, built = live_env
    tid = built["tasks"][0]["task_id"]
    cfg = PAMixConfig.load({"open_fail_mode": "raise", "max_turns": 2})
    assert cfg.live_open_opts() is None
    st = train(srv, tid, Script([{"say": "hi"}]), cfg).stats
    assert st.live is False and st.live_polls == 0 and st.stop_reason == "answered"
    from pa_envs.client import EnvClient
    ep = EnvClient(srv.url).open(tid, segments=True)
    assert "live" not in ep.observation and ep.live is None
    ep.close()


def test_progress_reward_switch_default_off():
    from pa_mix.pa_common import EpisodeStats
    from pa_mix.pa_reward import build_reward
    st = EpisodeStats(env="are_evolve", task_id="t", reward=0.0, success=False, verified=True,
                      verify_details={"progress": 0.6})
    r0, ex0, _, _ = build_reward(st, True, 0.0, PAMixConfig.load({}))
    r_none, ex_none, _, _ = build_reward(st, True, 0.0, None)
    assert r0 == r_none == 0.0 and ex0 == ex_none
    r1, ex1, _, _ = build_reward(st, True, 0.0, PAMixConfig.load({"progress_reward": 0.5}))
    assert abs(r1 - 0.3) < 1e-9 and ex1["pa_success"] == 0.0
    ok = EpisodeStats(env="are_evolve", task_id="t", reward=1.0, success=True, verified=True,
                      verify_details={"progress": 1.0})
    assert build_reward(ok, True, 0.0, PAMixConfig.load({"progress_reward": 0.5}))[0] == 1.0
    bad = EpisodeStats(env="are_evolve", task_id="t", invalid_reason="infra_call", verify_details={"progress": 0.9})
    assert build_reward(bad, True, 0.0, PAMixConfig.load({"progress_reward": 0.5}))[0] == 0.0
    st.repeat_err_calls = 2   # the repeated-error penalty still adds up as before
    r2 = build_reward(st, True, 0.0, PAMixConfig.load({"progress_reward": 0.5, "repeat_err_penalty": 0.05}))[0]
    assert abs(r2 - 0.2) < 1e-9


def test_prepare_data_writes_first_wake_only(live_env, tmp_path):
    from pa_envs.client import EnvClient
    from pa_mix import prepare_data as PD
    srv, built = live_env
    split = built["tasks"][0].get("split") or "train"
    cl = EnvClient(srv.url)
    plain = {t["task_id"]: t for t in cl.tasks(split)}
    rows = {t["task_id"]: t for t in cl.tasks(split, live=True)}
    out = tmp_path / "d.parquet"
    PD.main(["--servers", json.dumps({"are_evolve": [srv.url]}), "--split", split, "--out", str(out), "--no-dedup"])
    import pandas as pd
    df = pd.read_parquet(out)
    for t in built["tasks"]:
        if t.get("split", "train") != split:
            continue
        tid = t["task_id"]
        assert "live" not in plain[tid] and rows[tid]["live"]["n_wake"] == built["n_wake"][tid]
        ep = cl.open(tid, segments=True, live={"text_with_wait": "drop", "out_clip": 0})
        first = ep.observation["task"]["instruction"]
        ep.close()
        assert rows[tid]["instruction"] == first != plain[tid]["instruction"]
        r = df[df.task_id == tid].iloc[0]
        assert list(r.prompt)[0]["content"] == first
        assert r.extra_info["live"] and r.extra_info["n_wake"] == built["n_wake"][tid]
