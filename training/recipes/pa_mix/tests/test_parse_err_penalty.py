"""Penalty for tool-call parse errors: EpisodeStats.parse_errors = number of <tool_call> blocks the model wrote from
which no call can be parsed (example: <=wait> instead of <function=wait>). Penalty: reward ← reward −
min(parse_err_cap, parse_err_penalty × count); it may go negative, does not change pa_success and applies to valid
samples only; parse_err_penalty defaults to 0 (PA_PARSE_ERR_PENALTY), and with the default the reward is the same,
value for value, as without this penalty.
"""

from __future__ import annotations

import pytest

from conftest import tool_call_text
from pa_mix.pa_common import EpisodeStats, PAMixConfig
from pa_mix.pa_reward import build_reward
from test_rollout import Script, pool_of, run

PEN = {"parse_err_penalty": 0.05}


def _st(reward=1.0, success=True, perr=0, invalid=""):
    s = EpisodeStats(env="a", task_id="a/1", reward=reward, success=success, stop_reason="answered",
                     assistant_turns=3, tool_calls=2, parse_errors=perr)
    if invalid:
        s.invalid_reason = invalid
    return s


@pytest.mark.parametrize("perr", [0, 1, 30])
def test_default_no_penalty(perr):
    for cfg in (None, PAMixConfig.load()):
        r, ex, _, _ = build_reward(_st(perr=perr), True, 0.0, cfg)
        assert r == 1.0 and ex["pa_parse_errors"] == float(perr) and ex["pa_success"] == 1.0


def test_penalty_cap_invalid_and_stacking():
    cfg = PAMixConfig.load(PEN)
    assert build_reward(_st(perr=0), True, 0.0, cfg)[0] == 1.0
    r, ex, _, _ = build_reward(_st(perr=1), True, 0.0, cfg)
    assert r == pytest.approx(0.95) and ex["pa_success"] == 1.0                             # also on success; verdict kept
    assert build_reward(_st(reward=0.0, success=False, perr=2), True, 0.0, cfg)[0] == pytest.approx(-0.10)  # may go below 0
    assert build_reward(_st(perr=30), True, 0.0, cfg)[0] == pytest.approx(0.7)              # capped at 0.3
    assert build_reward(_st(perr=30), True, 0.0, PAMixConfig.load({**PEN, "parse_err_cap": 0.1}))[0] == pytest.approx(0.9)
    r, _, _, masked = build_reward(_st(perr=3, invalid="infra_call"), True, 0.0, cfg)
    assert r == 0.0 and masked                                                              # invalid sample: no deduction
    s = _st(perr=1); s.repeat_err_calls = 2; s.empty_arg_err_calls = 1                      # three independent penalties
    cfg3 = PAMixConfig.load({**PEN, "repeat_err_penalty": 0.05, "empty_arg_err_penalty": 0.05})
    assert build_reward(s, True, 0.0, cfg3)[0] == pytest.approx(0.80)


def test_config_env(monkeypatch):
    assert PAMixConfig.load().parse_err_penalty == 0.0 and PAMixConfig.load().parse_err_cap == 0.3
    monkeypatch.setenv("PA_PARSE_ERR_PENALTY", "0.05")
    assert PAMixConfig.load().parse_err_penalty == 0.05
    monkeypatch.setenv("PA_PARSE_ERR_PENALTY", "-0.1")
    with pytest.raises(ValueError):
        PAMixConfig.load()


def test_rollout_dropped_function_keyword(toy_server):
    """A form seen in real training output: inside <tool_call>, <=set> is written instead of <function=set> -> no call
    can be parsed, parse_errors records 1; after the correct form is sent again the task is still solved. With the
    penalty on, this successful trajectory gets 0.95; with it off, still 1.0."""
    bad = "<tool_call>\n<=set>\n<parameter=key>\ncolor\n</parameter>\n<parameter=value>\nblue\n</parameter>\n</function>\n</tool_call>"
    good = tool_call_text("set", key="color", value="blue")
    st = run(pool_of(toy_server), "toy_kv/0", Script([bad, good, "done"])).stats
    assert st.parse_errors == 1 and st.reward == 1.0
    r, ex, _, _ = build_reward(st, True, 0.0, PAMixConfig.load(PEN))
    assert r == pytest.approx(0.95) and ex["pa_parse_errors"] == 1.0 and ex["pa_success"] == 1.0
    assert build_reward(st, True, 0.0, PAMixConfig.load())[0] == 1.0
    st = run(pool_of(toy_server), "toy_kv/0", Script([good, "done"])).stats
    assert st.parse_errors == 0
