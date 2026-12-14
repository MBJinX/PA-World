"""Failed calls with empty arguments or a missing required argument:
EpisodeStats.empty_arg_err_calls = number of calls whose parsed arguments are empty or lack a parameter required by
the schema, and for which the environment returned an error (**the first one already counts**);
EpisodeStats.parse_errors_empty = number of times a call block has body text but parses to empty arguments (the text
is not wrapped in parameter tags).
Penalty: reward ← reward − min(empty_arg_err_cap, empty_arg_err_penalty × count); it may go negative and does not
change pa_success; empty_arg_err_penalty defaults to 0 (PA_EMPTY_ARG_ERR_PENALTY), and with the default the reward is
the same, value for value, as without this penalty (earlier runs stay reproducible).
"""

from __future__ import annotations

import pytest

from conftest import tool_call_text
from pa_mix.pa_common import EpisodeStats, PAMixConfig
from pa_mix.pa_reward import REWARD_EXTRA_KEYS, build_reward
from test_rollout import Script, pool_of, run

PEN = {"empty_arg_err_penalty": 0.05}


def _st(reward=1.0, success=True, empty=0, body=0, invalid=""):
    s = EpisodeStats(env="a", task_id="a/1", reward=reward, success=success, stop_reason="answered",
                     assistant_turns=3, tool_calls=2, empty_arg_err_calls=empty, parse_errors_empty=body)
    if invalid:
        s.invalid_reason = invalid
    return s


def test_keys_appended_at_end():
    assert REWARD_EXTRA_KEYS[-2:] == ("pa_empty_arg_err", "pa_parse_errors_empty")


@pytest.mark.parametrize("empty", [0, 1, 7])
def test_default_no_penalty(empty):
    for cfg in (None, PAMixConfig.load()):
        r, ex, _, _ = build_reward(_st(empty=empty, body=empty), True, 0.0, cfg)
        assert r == 1.0 and ex["pa_empty_arg_err"] == float(empty) and ex["pa_parse_errors_empty"] == float(empty)


def test_penalty_first_time_cap_invalid():
    cfg = PAMixConfig.load(PEN)
    assert build_reward(_st(empty=1), True, 0.0, cfg)[0] == pytest.approx(0.95)            # deducted from the first one
    assert build_reward(_st(reward=0.0, success=False, empty=2), True, 0.0, cfg)[0] == pytest.approx(-0.10)  # may go below 0
    assert build_reward(_st(empty=10), True, 0.0, cfg)[0] == pytest.approx(0.7)            # capped at 0.3
    assert build_reward(_st(empty=10), True, 0.0, PAMixConfig.load({**PEN, "empty_arg_err_cap": 0.1}))[0] == pytest.approx(0.9)
    r, ex, _, masked = build_reward(_st(empty=3, invalid="infra_call"), True, 0.0, cfg)
    assert r == 0.0 and masked and ex["pa_empty_arg_err"] == 0.0                           # invalid: no deduction, no record
    # adds up with the repeated-error penalty
    s = _st(empty=1); s.repeat_err_calls = 2
    assert build_reward(s, True, 0.0, PAMixConfig.load({**PEN, "repeat_err_penalty": 0.05}))[0] == pytest.approx(0.85)


def test_config_env(monkeypatch):
    assert PAMixConfig.load().empty_arg_err_penalty == 0.0
    monkeypatch.setenv("PA_EMPTY_ARG_ERR_PENALTY", "0.05")
    assert PAMixConfig.load().empty_arg_err_penalty == 0.05
    monkeypatch.setenv("PA_EMPTY_ARG_ERR_PENALTY", "-0.1")
    with pytest.raises(ValueError):
        PAMixConfig.load()


def test_rollout_body_without_param_tags(toy_server):
    """Body text is written inside the block but not wrapped in parameter tags -> parses to empty arguments -> set
    returns an error: both counters record 1; the corrected call sent afterwards succeeds."""
    bad = "<tool_call>\n<function=set>\nkey color, value blue\n</function>\n</tool_call>"
    good = tool_call_text("set", key="color", value="blue")
    res = run(pool_of(toy_server), "toy_kv/0", Script([bad, good, "done"]))
    st = res.stats
    assert st.parse_errors_empty == 1 and st.empty_arg_err_calls == 1 and st.parse_errors == 0 and st.reward == 1.0
    r, ex, _, _ = build_reward(st, True, 0.0, PAMixConfig.load(PEN))
    assert r == pytest.approx(0.95) and ex["pa_parse_errors_empty"] == 1.0 and ex["pa_success"] == 1.0
    assert build_reward(st, True, 0.0, PAMixConfig.load())[0] == 1.0


def test_rollout_missing_required_and_clean(toy_server):
    """A missing required argument (only key is given) with an error -> empty_arg_err records 1; all text is inside
    tags -> parse_errors_empty is 0; a clean trajectory has 0 for both."""
    miss = tool_call_text("set", key="color")
    good = tool_call_text("set", key="color", value="blue")
    st = run(pool_of(toy_server), "toy_kv/0", Script([miss, good, "done"])).stats
    assert st.empty_arg_err_calls == 1 and st.parse_errors_empty == 0
    st = run(pool_of(toy_server), "toy_kv/0", Script([good, "done"])).stats
    assert st.empty_arg_err_calls == 0 and st.parse_errors_empty == 0
