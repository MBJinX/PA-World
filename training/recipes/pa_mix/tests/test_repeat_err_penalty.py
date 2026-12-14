"""Penalty for repeated failing calls: the same tool with the same arguments, whose previous call returned an error,
is sent again unchanged -> 1 `repeat_err_calls`; reward <- reward - min(repeat_err_cap, repeat_err_penalty x count)
(may go negative, pa_success is not changed).

Covered (seven acceptance points):
1. with the default config (penalty=0) the reward / extra of build_reward equal the values from before the change
   (the baseline was computed with the pa_reward.py from before the change and frozen here)
2. a clean trajectory gets no penalty
3. "the same call resent unchanged 3 times after an error": repeat_err_calls=3, reward = 1 - 0.15 / 0 - 0.15
4. the cap 0.3
5. changed arguments are not a repeat
6. a repeated call whose previous call did not fail is not counted
7. the extra keys of the fc loop have the same order and length as REWARD_EXTRA_KEYS; the new key is 0
Also: all three kinds of error (environment error / unknown tool / arguments that are not a JSON object) are
recognized; the metrics repeat_err_mean / repeat_err_rate; the environment variables PA_REPEAT_ERR_PENALTY /
PA_REPEAT_ERR_CAP; the reward_extra and the dump record of the verl-level agent loop carry the new fields.
"""

from __future__ import annotations

import asyncio
import json
import math

import numpy as np
import pytest

from conftest import tool_call_text
from pa_mix.pa_common import EpisodeStats, PAMixConfig, RepeatErrTracker, ToolCall, call_key
from pa_mix.pa_reward import REWARD_EXTRA_KEYS, build_reward, compute_env_metrics
from pa_mix.pa_rollout import run_episode
from test_rollout import EXEC, Script, pool_of, run

PEN = {"repeat_err_penalty": 0.05}            # suggested value for a launch; the cap is the default 0.3
CFG_PEN = lambda **kw: PAMixConfig.load({**PEN, **kw})  # noqa: E731


# ---------------- pure functions: call_key / RepeatErrTracker ----------------

def test_call_key_normalizes_arguments():
    assert call_key("f", '{"b": 1, "a": "x"}') == call_key("f", {"a": "x", "b": 1}) == call_key("f", ' {"a":"x","b":1} ')
    assert call_key("f", "") == call_key("f", {}) == call_key("f", "{}")
    assert call_key("f", {"a": 1}) != call_key("f", {"a": 2}) != call_key("g", {"a": 1})
    # arguments that are not a JSON object: keyed by the raw text with whitespace stripped, so the same text sent
    # again is recognized
    assert call_key("f", "[1, 2]") == call_key("f", " [1, 2]\n") and call_key("f", "[1, 2]") != call_key("f", "[1, 3]")
    assert call_key("f", "not json") == call_key("f", "not json ")


def test_tracker_counts_only_resend_after_error():
    t = RepeatErrTracker()
    k1, k2 = call_key("f", {"a": 1}), call_key("f", {"a": 2})
    assert t.record(k1, True) is False          # first error: not counted
    assert t.record(k2, True) is False          # changed arguments: not counted
    assert t.record(k1, True) is True           # k1 failed last time and is resent unchanged: counted
    assert t.record(k1, False) is True          # sent once more (it succeeds this time): the previous one failed, counted
    assert t.record(k1, True) is False          # the previous one succeeded: not counted
    assert t.record(k1, True) is True
    assert t.n == 3 and [d["n"] for d in t.detail] == [1, 2, 3] and t.detail[0]["name"] == "f"
    t2 = RepeatErrTracker()
    for _ in range(4):
        t2.record(call_key("g", {}), False)      # repeats without an error: 0
    assert t2.n == 0 and t2.detail == []
    t3 = RepeatErrTracker(detail_cap=2)
    for _ in range(6):
        t3.record(k1, True)
    assert t3.n == 5 and len(t3.detail) == 2    # detail is capped, the count is not


# ---------------- 1. default config: identical to before the change (baseline: the earlier pa_reward.py) ----------------

def _st(reward=1.0, success=True, tool_errors=0, turns=3, n_extra=None, invalid="", repeats=0):
    s = EpisodeStats(env="a", task_id="a/1", reward=reward, success=success, stop_reason="answered",
                     assistant_turns=turns, tool_errors=tool_errors, tool_calls=turns - 1, repeat_err_calls=repeats)
    if n_extra is not None:
        s.verify_details = {"footprint": {"n_extra_writes": n_extra, "n_touched_by_agent": 2, "n_gold_writes": 1}}
    if invalid:
        s.invalid_reason = invalid
    return s


_BASE = {"pa_turns": 3.0, "pa_tool_calls": 2.0, "pa_answered": 1.0}
# (stats arguments, build_reward arguments, reward before, non-zero entries of extra before, masked before)
_OLD_CASES = [
    (dict(reward=0.5, success=False, tool_errors=2), {}, 0.5,
     {**_BASE, "pa_reward": 0.5, "pa_valid": 1.0, "pa_tool_errors": 2.0}, False),
    (dict(n_extra=2), {"extra_write_penalty": 0.3}, 1.0 - 0.3 * 2,
     {**_BASE, "pa_reward": 1.0 - 0.3 * 2, "pa_success": 1.0, "pa_valid": 1.0, "pa_extra_writes": 2.0, "pa_fp_judged": 1.0,
      "pa_task_success": 1.0, "pa_normal": 1.0, "pa_changed": 1.0, "pa_extra_adj": 2.0}, False),
    (dict(reward=0.5, n_extra=5), {"extra_write_penalty": 0.3}, 0.0,
     {**_BASE, "pa_success": 1.0, "pa_valid": 1.0, "pa_extra_writes": 5.0, "pa_fp_judged": 1.0, "pa_task_success": 1.0,
      "pa_normal": 1.0, "pa_changed": 1.0, "pa_extra_adj": 5.0}, False),
    (dict(n_extra=4, invalid="infra_call"), {"extra_write_penalty": 0.3}, 0.0, dict(_BASE), True),
    (dict(reward=0.0, success=False, n_extra=3, tool_errors=4),
     {"extra_write_penalty": 0.2, "cfg": {"idle_penalty": 0.2, "restraint_act_penalty": 0.2, "reward_floor": -1.0,
                                          "extra_write_cap": 0.5}}, -0.5,
     {**_BASE, "pa_reward": -0.5, "pa_valid": 1.0, "pa_tool_errors": 4.0, "pa_extra_writes": 3.0, "pa_fp_judged": 1.0,
      "pa_normal": 1.0, "pa_changed": 1.0, "pa_extra_adj": 3.0}, False),
]


@pytest.mark.parametrize("repeats", [0, 3, 40])
@pytest.mark.parametrize("case", _OLD_CASES, ids=["plain_half", "fp_pen", "fp_floor", "invalid", "pref_mode"])
def test_default_identical_to_before(case, repeats):
    skw, bkw, old_r, old_nonzero, old_masked = case
    cfg = PAMixConfig.load(bkw["cfg"]) if "cfg" in bkw else None
    r, ex, _, masked = build_reward(_st(**skw, repeats=repeats), True, bkw.get("extra_write_penalty", 0.0), cfg)
    assert r == old_r and masked == old_masked and tuple(ex) == REWARD_EXTRA_KEYS and len(ex) == 43   # incl. two empty-argument keys
    assert {k: v for k, v in ex.items() if k != "pa_repeat_err" and v != 0.0} == old_nonzero
    # the new key records the real count (0 for an invalid sample), but with penalty=0 nothing is deducted
    assert ex["pa_repeat_err"] == (0.0 if old_masked else float(repeats))


# ---------------- 2-6. build_reward level ----------------

def test_penalty_success_and_fail_allow_negative():
    r, ex, _, _ = build_reward(_st(repeats=0), True, 0.0, CFG_PEN())
    assert r == 1.0 and ex["pa_repeat_err"] == 0.0                         # 2. clean: no penalty
    r, ex, _, _ = build_reward(_st(repeats=3), True, 0.0, CFG_PEN())
    assert r == pytest.approx(1 - 0.15) and ex["pa_reward"] == pytest.approx(0.85) and ex["pa_success"] == 1.0   # 3. success
    r, ex, _, _ = build_reward(_st(reward=0.0, success=False, repeats=3), True, 0.0, CFG_PEN())
    assert r == pytest.approx(-0.15) and ex["pa_success"] == 0.0 and ex["pa_clean"] == 0.0   # 3. failure goes negative
    # old protocol: the deduction for unrequested extra actions is clipped at 0 first, then the repeats: 0 - 0.15
    r, *_ = build_reward(_st(reward=0.5, n_extra=5, repeats=3), True, 0.3, CFG_PEN())
    assert r == pytest.approx(-0.15)
    # preference-training settings: clip to reward_floor first, then deduct the repeats; may go below the floor
    r, *_ = build_reward(_st(reward=0.0, success=False, n_extra=3, repeats=3), True, 0.2,
                         CFG_PEN(idle_penalty=0.2, reward_floor=-1.0, extra_write_cap=0.5))
    assert r == pytest.approx(-0.5 - 0.15)


def test_penalty_cap_and_invalid():
    r, ex, _, _ = build_reward(_st(repeats=10), True, 0.0, CFG_PEN())
    assert r == pytest.approx(0.7) and ex["pa_repeat_err"] == 10.0          # 4. 0.05 x 10 = 0.5 -> capped at 0.3
    r, *_ = build_reward(_st(repeats=100), True, 0.0, CFG_PEN())
    assert r == pytest.approx(0.7)
    r, *_ = build_reward(_st(repeats=10), True, 0.0, CFG_PEN(repeat_err_cap=0.1))
    assert r == pytest.approx(0.9)
    r, ex, _, masked = build_reward(_st(repeats=10, invalid="infra_call"), True, 0.0, CFG_PEN())
    assert r == 0.0 and masked and ex["pa_repeat_err"] == 0.0               # an invalid sample is not penalized
    r, *_ = build_reward(_st(repeats=10), True, 0.0, None)
    assert r == 1.0                                                          # no cfg (old calling convention) = no deduction
    assert math.isfinite(build_reward(_st(reward=float("nan"), repeats=3), True, 0.0, CFG_PEN())[0])


def test_env_metrics_repeat_err():
    rows = [_st(repeats=0), _st(repeats=3), _st(reward=0.0, success=False, repeats=1), _st(repeats=9, invalid="infra_call")]
    nt = {k: [] for k in REWARD_EXTRA_KEYS}
    nt["pa_env"] = []
    for s in rows:
        _, ex, f, _ = build_reward(s, True, 0.0, CFG_PEN())
        for k in REWARD_EXTRA_KEYS:
            nt[k].append(ex[k])
        nt["pa_env"].append(f["pa_env"])
    m = compute_env_metrics({k: np.array(v, dtype=object if k == "pa_env" else None) for k, v in nt.items()})
    assert m["pa_env/a/repeat_err_mean"] == pytest.approx(4 / 3)            # valid samples only
    assert m["pa_env/a/repeat_err_rate"] == pytest.approx(2 / 3)
    assert m["pa_env/a/reward_mean"] == pytest.approx((1.0 + 0.85 - 0.05) / 3)


def test_config_env_vars(monkeypatch):
    c = PAMixConfig.load()
    assert c.repeat_err_penalty == 0.0 and c.repeat_err_cap == 0.3
    monkeypatch.setenv("PA_REPEAT_ERR_PENALTY", "0.05")
    monkeypatch.setenv("PA_REPEAT_ERR_CAP", "0.2")
    c = PAMixConfig.load()
    assert c.repeat_err_penalty == 0.05 and c.repeat_err_cap == 0.2
    monkeypatch.setenv("PA_REPEAT_ERR_PENALTY", "-0.1")
    with pytest.raises(ValueError):
        PAMixConfig.load()
    monkeypatch.delenv("PA_REPEAT_ERR_PENALTY")
    monkeypatch.setenv("PA_REPEAT_ERR_CAP", "-1")
    with pytest.raises(ValueError):
        PAMixConfig.load()
    from pa_mix.pa_reward import SEG_KEYS

    assert REWARD_EXTRA_KEYS[-3] == "pa_repeat_err" and "pa_repeat_err" not in SEG_KEYS   # two empty-argument keys follow it


# ---------------- trajectory level: run_episode against a real toy_kv / fault-injection server ----------------

def _reward(res, **cfg_kw):
    cfg = PAMixConfig.load({**PEN, **cfg_kw})
    return build_reward(res.stats, True, cfg.extra_write_penalty, cfg)


def test_clean_trajectory_zero(toy_server):
    res = run(pool_of(toy_server), "toy_kv/0", Script([tool_call_text("set", key="color", value="blue"), "done"]))
    assert res.stats.repeat_err_calls == 0 and res.stats.repeat_err_detail == [] and res.stats.reward == 1.0
    assert _reward(res)[0] == 1.0                                            # 2. clean trajectory: no penalty


def test_env_error_resent_three_times(fault_server):
    """3. The same call with environment error=True is resent unchanged 3 times: the first one is not counted, the
    next 3 are -> 3; the task fails, 0 - 0.15."""
    ping = tool_call_text("ping", n=3)
    res = run(pool_of(fault_server), "fault/tool_error", Script([ping, ping, ping, ping, "done"]))
    st = res.stats
    assert st.tool_calls == 4 and st.tool_errors == 4 and st.repeat_err_calls == 3 and st.reward == 0.0
    assert [d["turn"] for d in st.repeat_err_detail] == [2, 3, 4] and st.repeat_err_detail[0]["name"] == "ping"
    r, ex, _, _ = _reward(res)
    assert r == pytest.approx(-0.15) and ex["pa_repeat_err"] == 3.0 and ex["pa_success"] == 0.0 and ex["pa_valid"] == 1.0
    assert _reward(res, repeat_err_penalty=0.0)[0] == 0.0                   # with the default coefficient still 0


def test_unknown_tool_resent_then_success(toy_server):
    """3. An unknown tool is resent unchanged 3 times, then the task is done right: success, 1 - 0.15 = 0.85, and
    pa_success stays 1."""
    bad = tool_call_text("delete_all")
    res = run(pool_of(toy_server), "toy_kv/0", Script([bad, bad, bad, bad, tool_call_text("set", key="color", value="blue"), "done"]))
    st = res.stats
    assert st.unknown_tool_calls == 4 and st.repeat_err_calls == 3 and st.success
    r, ex, _, _ = _reward(res)
    assert r == pytest.approx(0.85) and ex["pa_success"] == 1.0 and ex["pa_repeat_err"] == 3.0
    assert toy_server.sessions() == 0


def test_bad_json_arguments_resent(toy_server):
    """Arguments that are not a JSON object (the parser returned an array), resent unchanged: also a repeat."""
    s = Script([tool_call_text("set", key="k", value="v")] * 3 + ["done"])   # <tool_call> in turns 1-3 so that parsing runs
    hooks = s.hooks()

    async def parse(token_ids, tools):
        return [ToolCall("set", "[1, 2]")]

    hooks.parse_tool_calls = parse
    res = asyncio.run(run_episode(
        cfg=PAMixConfig.load(), pool=pool_of(toy_server), task_id="toy_kv/0", hooks=hooks, prompt_length=10**6,
        response_length=10**6, executor=EXEC, fallback_messages=[]))
    assert res.stats.tool_errors == 3 and res.stats.repeat_err_calls == 2 and "JSON object" in s.feedback[0][0]["content"]
    assert toy_server.sessions() == 0


def test_changed_arguments_not_repeat(fault_server):
    """5. Changed arguments are not counted: n=3 fails -> n=4 fails (not counted) -> n=5 fails (not counted) -> n=3
    again (counted, 1)."""
    res = run(pool_of(fault_server), "fault/tool_error",
              Script([tool_call_text("ping", n=3), tool_call_text("ping", n=4), tool_call_text("ping", n=5),
                      tool_call_text("ping", n=3), "done"]))
    assert res.stats.tool_errors == 4 and res.stats.repeat_err_calls == 1
    assert _reward(res)[0] == pytest.approx(-0.05)
    # two failing calls with different arguments sent in parallel in one turn are not counted either
    two = tool_call_text("ping", n=1) + "\n" + tool_call_text("ping", n=2)
    res = run(pool_of(fault_server), "fault/tool_error", Script([two, "done"]))
    assert res.stats.tool_errors == 2 and res.stats.repeat_err_calls == 0
    # the same call twice in one turn: the second one is counted
    res = run(pool_of(fault_server), "fault/tool_error", Script([tool_call_text("ping", n=1) + "\n" + tool_call_text("ping", n=1), "done"]))
    assert res.stats.repeat_err_calls == 1


def test_successful_repeat_not_counted(toy_server):
    """6. A repeated call whose previous call did not fail is not counted (get on the same key again and again)."""
    get = tool_call_text("get", key="color")
    res = run(pool_of(toy_server), "toy_kv/1", Script([get, get, get, get, "It is red."]))
    assert res.stats.tool_calls == 4 and res.stats.tool_errors == 0 and res.stats.repeat_err_calls == 0
    assert _reward(res)[0] == 1.0
    # error -> resent unchanged and it succeeds -> resent unchanged again: only the second one is counted (the call
    # before the third one succeeded). toy_kv has no tool that fails first and then succeeds, so this is checked on
    # the tracker directly, see test_tracker_counts_only_resend_after_error.


def test_cap_in_trajectory(fault_server):
    """4. Sent unchanged 12 times (11 repeats x 0.05 = 0.55) -> capped at 0.3 -> 0 - 0.3."""
    ping = tool_call_text("ping")
    res = run(pool_of(fault_server), "fault/tool_error", Script([ping] * 12 + ["done"]))
    assert res.stats.repeat_err_calls == 11
    assert _reward(res)[0] == pytest.approx(-0.3)
    assert _reward(res, repeat_err_cap=1.0)[0] == pytest.approx(-0.55)


def test_skipped_over_cap_calls_not_tracked(toy_server):
    """A call that is skipped because a turn exceeds the parallel-call limit is not executed and its key is not
    recorded: skipped twice and then really sent once is not a repeat."""
    bad = tool_call_text("delete_all")
    res = run(pool_of(toy_server), "toy_kv/0", Script([tool_call_text("get", key="color") + "\n" + bad, bad, "done"]),
              max_parallel_calls=1)
    # turn 1: get runs, delete_all is skipped (tool_errors + 1, but not executed); turn 2: delete_all is really sent
    # for the first time -> not a repeat
    assert res.stats.tool_errors == 2 and res.stats.unknown_tool_calls == 1 and res.stats.repeat_err_calls == 0


# ---------------- 7. extra keys of the fc loop ----------------

def test_fc_extra_keys_aligned():
    pytest.importorskip("verl.experimental.agent_loop.agent_loop")
    from pa_mix.fc_agent_loop import build_fc_reward

    r, ex, f, m = build_fc_reward({"reward": 1.0, "n_pred": 1}, "xlam_fc", "t1", "tool_calls")
    assert tuple(ex) == REWARD_EXTRA_KEYS and len(ex) == len(REWARD_EXTRA_KEYS) == 43
    assert ex["pa_repeat_err"] == 0.0 and r == 1.0 and not m
    r, ex, f, m = build_fc_reward({"reward": 0.0}, "xlam_fc", "t2", "prompt_overflow", "prompt_overflow")
    assert tuple(ex) == REWARD_EXTRA_KEYS and ex["pa_repeat_err"] == 0.0 and m


# ---------------- verl level: reward_extra and dump record of PAMixAgentLoop ----------------

def test_agent_loop_extra_and_dump(toy_server, monkeypatch, tmp_path):
    pytest.importorskip("verl.experimental.agent_loop.agent_loop")
    pytest.importorskip("omegaconf")
    import test_agent_loop_verl as T  # that module skips itself when there is no Qwen3.5 tokenizer
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(T.MODEL_DIR))
    monkeypatch.setenv("PA_ENV_SERVERS", json.dumps({"toy_kv": [toy_server.url]}))
    monkeypatch.setenv("PA_REPEAT_ERR_PENALTY", "0.05")
    bad = tool_call_text("delete_all")
    loop, _ = T.make_loop(tok, [bad, bad, bad, bad, tool_call_text("set", key="color", value="blue"), "done"],
                          max_turns=10, per_turn_tokens=256, rollout_dump=str(tmp_path))
    assert loop.cfg.repeat_err_penalty == 0.05 and loop.cfg.repeat_err_cap == 0.3
    out = T.run_loop(loop, T.sample_kwargs("toy_kv", "toy_kv/0"))
    rei = out.extra_fields["reward_extra_info"]
    assert tuple(rei) == REWARD_EXTRA_KEYS and rei["pa_repeat_err"] == 3.0 and rei["pa_success"] == 1.0
    assert out.reward_score == pytest.approx(0.85) and rei["pa_reward"] == pytest.approx(0.85)
    rec = json.loads([ln for ln in (next(tmp_path.glob("*.jsonl"))).read_text().splitlines() if ln][-1])
    assert rec["repeat_err_calls"] == 3 and len(rec["repeat_err_detail"]) == 3 and rec["reward_extra"]["pa_repeat_err"] == 3.0
    assert rec["repeat_err_detail"][0]["name"] == "delete_all" and rec["reward"] == pytest.approx(0.85)
    # the yaml keys work too (environment variables take precedence over yaml, so clear the variable first)
    monkeypatch.delenv("PA_REPEAT_ERR_PENALTY")
    loop2, _ = T.make_loop(tok, ["done"], repeat_err_penalty=0.1, repeat_err_cap=0.2)
    assert loop2.cfg.repeat_err_penalty == 0.1 and loop2.cfg.repeat_err_cap == 0.2
