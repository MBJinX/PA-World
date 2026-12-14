"""Switch for the consecutive-empty-wait penalty: reward <- reward - min(empty_wait_cap, empty_wait_penalty x units).

Terms: empty wake-up = the assistant wakes up on a timer and the environment says "nothing new has come in";
consecutive empty wait = after an empty wake-up it does nothing, waits again and gets another empty wake-up (counted
by `pa_common.count_wait_polling`, unit-tested in test_wait_poll_count.py). units = empty_wakeup_wait_loops, plus
empty_wakeup_poll_loops (only read-only queries in between) when empty_wait_poll is on.

Covered:
1. Off by default (empty_wait_penalty=0) every value is unchanged: the reward and the success flags of success /
   failure / running out of turns / existing penalties / unrequested extra actions / invalid sample x five configs
   (no cfg, all defaults, the penalty combination of the main training recipe, the preference-training settings,
   dense reward) equal the baseline that was computed with the pa_reward.py from before the change and frozen
   here; and however many consecutive empty waits are counted in the episode, not a byte of the output changes.
   Also: when EW_BASE_REWARD points to the pa_reward.py from before the change, the two versions are compared
   value by value on a large grid
2. On: the amount per unit, the cap, whether list-then-wait is included, deducted independently of the
   repeated-error / parse-error penalties, with the preference-training settings the floor is applied before the
   deduction, an invalid sample is not penalized
3. Running out of turns has priority: for an episode that hits max_turns the zeroing and the 0.35 deduction are as
   before; when the reward before zeroing is positive the result is the same as without this switch; when it is
   not positive both deductions stay
4. Success flags are not changed: pa_success / pa_task_success / pa_clean and every reward_extra key (except
   pa_reward) are the same with the switch on and off; the key list is unchanged
5. Environment variables PA_EMPTY_WAIT_PENALTY / PA_EMPTY_WAIT_CAP / PA_EMPTY_WAIT_POLL, an error on negative
   values, pass-through in the launch script
6. Trajectory level (in-process fake environment) and the verl-level agent loop: a dump record carries the five
   counts and the amount actually deducted
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import math
import os

import pytest

from conftest import RECIPES_DIR, tool_call_text
from pa_mix.pa_common import WAIT_POLL_KEYS, EpisodeStats, PAMixConfig
from pa_mix.pa_reward import REWARD_EXTRA_KEYS, build_reward, empty_wait_penalty_of

# penalty combination of the main training recipe: zero the reward of an episode that runs out of turns + deduct
# 0.35; repeated errors / parse errors 0.05 each, capped at 0.3
WM1 = {"max_turns_zero_reward": True, "max_turns_penalty": 0.35, "repeat_err_penalty": 0.05, "parse_err_penalty": 0.05}
CFGS = {
    "none": None,
    "default": {},
    "wm1": WM1,
    "pref": {"idle_penalty": 0.2, "restraint_act_penalty": 0.2, "reward_floor": -1.0, "extra_write_cap": 0.5,
             "repeat_err_penalty": 0.05},
    "prog": {"progress_reward": 0.5, "empty_arg_err_penalty": 0.05, "max_turns_penalty": 0.35},
}
EPS = {
    "ok": dict(reward=1.0, success=True, stop="answered"),
    "fail": dict(reward=0.0, success=False, stop="answered"),
    "ok_errs": dict(reward=1.0, success=True, stop="answered", repeats=3, perr=2, earg=1),
    "fail_errs": dict(reward=0.0, success=False, stop="over_ctx", repeats=10, perr=9, earg=4),
    "mt_ok": dict(reward=1.0, success=True, stop="max_turns"),
    "mt_fail": dict(reward=0.0, success=False, stop="max_turns"),
    "mt_fail_errs": dict(reward=0.0, success=False, stop="max_turns", repeats=3, perr=1),
    "extra": dict(reward=1.0, success=True, stop="answered", n_extra=2),
    "invalid": dict(reward=1.0, success=True, stop="max_turns", invalid="infra_call", repeats=3),
}
# (reward, pa_success, pa_task_success, pa_clean, loss_masked) computed by the pa_reward.py from before the change;
# extra_write_penalty=0.2 for the preference-training settings, 0 for the others
_FROZEN = {
    ("none", "ok"): (1.0, 1.0, 1.0, 1.0, False),
    ("none", "fail"): (0.0, 0.0, 0.0, 0.0, False),
    ("none", "ok_errs"): (1.0, 1.0, 1.0, 1.0, False),
    ("none", "fail_errs"): (0.0, 0.0, 0.0, 0.0, False),
    ("none", "mt_ok"): (1.0, 1.0, 1.0, 1.0, False),
    ("none", "mt_fail"): (0.0, 0.0, 0.0, 0.0, False),
    ("none", "mt_fail_errs"): (0.0, 0.0, 0.0, 0.0, False),
    ("none", "extra"): (1.0, 1.0, 1.0, 0.0, False),
    ("none", "invalid"): (0.0, 0.0, 0.0, 0.0, True),
    ("default", "ok"): (1.0, 1.0, 1.0, 1.0, False),
    ("default", "fail"): (0.0, 0.0, 0.0, 0.0, False),
    ("default", "ok_errs"): (1.0, 1.0, 1.0, 1.0, False),
    ("default", "fail_errs"): (0.0, 0.0, 0.0, 0.0, False),
    ("default", "mt_ok"): (1.0, 1.0, 1.0, 1.0, False),
    ("default", "mt_fail"): (0.0, 0.0, 0.0, 0.0, False),
    ("default", "mt_fail_errs"): (0.0, 0.0, 0.0, 0.0, False),
    ("default", "extra"): (1.0, 1.0, 1.0, 0.0, False),
    ("default", "invalid"): (0.0, 0.0, 0.0, 0.0, True),
    ("wm1", "ok"): (1.0, 1.0, 1.0, 1.0, False),
    ("wm1", "fail"): (0.0, 0.0, 0.0, 0.0, False),
    ("wm1", "ok_errs"): (0.75, 1.0, 1.0, 1.0, False),
    ("wm1", "fail_errs"): (-0.6, 0.0, 0.0, 0.0, False),
    ("wm1", "mt_ok"): (-0.35, 1.0, 0.0, 0.0, False),
    ("wm1", "mt_fail"): (-0.35, 0.0, 0.0, 0.0, False),
    ("wm1", "mt_fail_errs"): (-0.55, 0.0, 0.0, 0.0, False),
    ("wm1", "extra"): (1.0, 1.0, 1.0, 0.0, False),
    ("wm1", "invalid"): (0.0, 0.0, 0.0, 0.0, True),
    ("pref", "ok"): (1.0, 1.0, 1.0, 1.0, False),
    ("pref", "fail"): (0.0, 0.0, 0.0, 0.0, False),
    ("pref", "ok_errs"): (0.85, 1.0, 1.0, 1.0, False),
    ("pref", "fail_errs"): (-0.3, 0.0, 0.0, 0.0, False),
    ("pref", "mt_ok"): (1.0, 1.0, 1.0, 1.0, False),
    ("pref", "mt_fail"): (0.0, 0.0, 0.0, 0.0, False),
    ("pref", "mt_fail_errs"): (-0.15000000000000002, 0.0, 0.0, 0.0, False),
    ("pref", "extra"): (0.6, 1.0, 1.0, 0.0, False),
    ("pref", "invalid"): (0.0, 0.0, 0.0, 0.0, True),
    ("prog", "ok"): (1.0, 1.0, 1.0, 1.0, False),
    ("prog", "fail"): (0.3, 0.0, 0.0, 0.0, False),
    ("prog", "ok_errs"): (0.95, 1.0, 1.0, 1.0, False),
    ("prog", "fail_errs"): (0.09999999999999998, 0.0, 0.0, 0.0, False),
    ("prog", "mt_ok"): (0.65, 1.0, 1.0, 1.0, False),
    ("prog", "mt_fail"): (-0.04999999999999999, 0.0, 0.0, 0.0, False),
    ("prog", "mt_fail_errs"): (-0.04999999999999999, 0.0, 0.0, 0.0, False),
    ("prog", "extra"): (1.0, 1.0, 1.0, 0.0, False),
    ("prog", "invalid"): (0.0, 0.0, 0.0, 0.0, True),
}
LOOPS = [(0, 0), (1, 0), (7, 3), (60, 60)]     # (strict consecutive empty waits, list-then-wait)


def _st(reward=1.0, success=True, stop="answered", invalid="", repeats=0, perr=0, earg=0, n_extra=None, loops=(0, 0)):
    s = EpisodeStats(env="are_evolve", task_id="are_evolve/t1", reward=reward, success=success, stop_reason=stop,
                     assistant_turns=40, tool_calls=39, parse_errors=perr, repeat_err_calls=repeats,
                     empty_arg_err_calls=earg, verify_details={"progress": 0.6})
    if n_extra is not None:
        s.verify_details["footprint"] = {"n_extra_writes": n_extra, "n_touched_by_agent": 2, "n_gold_writes": 1}
    s.invalid_reason = invalid
    s.empty_wakeup_wait_loops, s.empty_wakeup_poll_loops = loops
    s.wait_calls = s.wait_minutes_calls = sum(loops) + 2
    s.empty_wakeup_calls = sum(loops) + 1
    return s


def _cfg(name, **kw):
    base = CFGS[name]
    return None if base is None and not kw else PAMixConfig.load({**(base or {}), **kw})


def _ewp(name):
    return 0.2 if name == "pref" else 0.0


# ============================================================================== 1. off by default: every value unchanged

@pytest.mark.parametrize("cfg_name", list(CFGS))
@pytest.mark.parametrize("ep", list(EPS))
def test_off_by_default_identical_to_before(cfg_name, ep):
    want = _FROZEN[(cfg_name, ep)]
    outs = []
    for loops in LOOPS:
        r, ex, f, masked = build_reward(_st(**EPS[ep], loops=loops), True, _ewp(cfg_name), _cfg(cfg_name))
        assert (r, ex["pa_success"], ex["pa_task_success"], ex["pa_clean"], masked) == want, (cfg_name, ep, loops)
        assert math.copysign(1.0, r) == math.copysign(1.0, want[0]) and r == ex["pa_reward"]
        assert tuple(ex) == REWARD_EXTRA_KEYS and len(ex) == 43
        assert empty_wait_penalty_of(_st(**EPS[ep], loops=loops), _cfg(cfg_name)) == 0.0
        outs.append((r, ex, f, masked))
    assert all(o == outs[0] for o in outs)          # the number of consecutive empty waits changes no output
    if cfg_name != "none":                          # cap and "include list-then-wait" set, amount still 0: unchanged
        r2 = build_reward(_st(**EPS[ep], loops=(60, 60)), True, _ewp(cfg_name),
                          _cfg(cfg_name, empty_wait_cap=0.9, empty_wait_poll=True))
        assert r2 == outs[0]


def test_off_identical_to_base_file_on_grid():
    """With EW_BASE_REWARD=<the pa_reward.py from before the change>, compare the two versions value by value on a
    large grid; skipped when it is not set."""
    base = os.environ.get("EW_BASE_REWARD")
    if not base:
        pytest.skip("EW_BASE_REWARD is not set (path of the pa_reward.py from before the change)")
    spec = importlib.util.spec_from_file_location("pa_reward_base_ew", base)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    assert not hasattr(old, "empty_wait_penalty_of"), "the file EW_BASE_REWARD points to already has this change"
    n = 0
    for cfg_name, reward, success, stop, invalid, rep, perr, earg, nx, loops in itertools.product(
            CFGS, (0.0, 0.4, 1.0, float("nan")), (False, True), ("answered", "max_turns", "over_ctx"),
            ("", "infra_call"), (0, 3, 40), (0, 2, 9), (0, 4), (None, 0, 2), LOOPS):
        kw = dict(reward=reward, success=success, stop=stop, invalid=invalid, repeats=rep, perr=perr, earg=earg, n_extra=nx)
        a = old.build_reward(_st(**kw, loops=loops), True, _ewp(cfg_name), _cfg(cfg_name))
        b = build_reward(_st(**kw, loops=loops), True, _ewp(cfg_name), _cfg(cfg_name))
        assert a == b and math.copysign(1.0, a[0]) == math.copysign(1.0, b[0]) and list(a[1]) == list(b[1]), (cfg_name, kw)
        n += 1
    assert n == 5 * 4 * 2 * 3 * 2 * 3 * 3 * 2 * 3 * 4


# ============================================================================== 2. on: amount, cap, list-then-wait, stacking

ON = {"empty_wait_penalty": 0.05}       # a suggested value for real runs (not final); the cap is the default 0.3


def _r(cfg_name="wm1", **kw):
    cfg_kw = {k: kw.pop(k) for k in list(kw) if k.startswith("empty_wait_")}
    return build_reward(_st(**kw), True, _ewp(cfg_name), _cfg(cfg_name, **{**ON, **cfg_kw}))


def test_per_unit_amount_success_and_fail():
    r, ex, _, masked = _r(loops=(0, 0))
    assert r == 1.0 and not masked                                              # no consecutive empty wait: no deduction
    r, ex, _, _ = _r(loops=(1, 0))
    assert r == pytest.approx(0.95) and ex["pa_reward"] == pytest.approx(0.95)
    r, ex, _, _ = _r(loops=(3, 0))
    assert r == pytest.approx(1 - 0.15) and ex["pa_success"] == 1.0 and ex["pa_task_success"] == 1.0 and ex["pa_clean"] == 1.0
    r, ex, _, _ = _r(reward=0.0, success=False, loops=(3, 0))
    assert r == pytest.approx(-0.15) and ex["pa_success"] == 0.0 and ex["pa_task_success"] == 0.0   # may go negative
    r, *_ = _r(loops=(3, 0), empty_wait_penalty=0.02)
    assert r == pytest.approx(1 - 0.06)
    # the amount function returns exactly what is deducted
    for loops in LOOPS:
        st = _st(loops=loops)
        cfg = _cfg("wm1", **ON)
        assert build_reward(st, True, 0.0, cfg)[0] == pytest.approx(1.0 - empty_wait_penalty_of(st, cfg))


def test_cap():
    assert _r(loops=(6, 0))[0] == pytest.approx(0.7)                            # 0.05 x 6 = 0.30, exactly at the cap
    assert _r(loops=(10, 0))[0] == pytest.approx(0.7)                           # 0.50 -> capped at 0.30
    assert _r(loops=(1000, 0))[0] == pytest.approx(0.7)
    assert _r(loops=(10, 0), empty_wait_cap=0.1)[0] == pytest.approx(0.9)
    assert _r(loops=(10, 0), empty_wait_cap=1.0)[0] == pytest.approx(0.5)
    assert _r(loops=(10, 0), empty_wait_cap=0.0)[0] == 1.0                      # cap 0 = nothing can be deducted
    assert empty_wait_penalty_of(_st(loops=(10, 0)), _cfg("wm1", **ON)) == pytest.approx(0.3)
    assert empty_wait_penalty_of(_st(loops=(4, 0)), _cfg("wm1", **ON)) == pytest.approx(0.2)


def test_poll_inclusion():
    assert _r(loops=(1, 3))[0] == pytest.approx(0.95)                           # default: list-then-wait not included
    assert _r(loops=(0, 5))[0] == 1.0
    assert _r(loops=(1, 3), empty_wait_poll=True)[0] == pytest.approx(1 - 0.05 * 4)
    assert _r(loops=(0, 5), empty_wait_poll=True)[0] == pytest.approx(0.75)
    assert _r(loops=(4, 4), empty_wait_poll=True)[0] == pytest.approx(0.7)      # 8 units together -> capped at 0.30
    assert empty_wait_penalty_of(_st(loops=(0, 5)), _cfg("wm1", **ON)) == 0.0
    assert empty_wait_penalty_of(_st(loops=(0, 5)), _cfg("wm1", **ON, empty_wait_poll=True)) == pytest.approx(0.25)


def test_composes_with_existing_penalties_each_own_cap():
    # 3 repeated errors (0.15) + 2 parse errors (0.10) + 2 units of consecutive empty waits (0.10): each is
    # deducted on its own
    assert _r(repeats=3, perr=2, loops=(2, 0))[0] == pytest.approx(1 - 0.15 - 0.10 - 0.10)
    # each of the three has its own cap of 0.3; they do not share one
    assert _r(repeats=10, perr=9, loops=(10, 0))[0] == pytest.approx(1 - 0.3 - 0.3 - 0.3)
    assert _r(reward=0.0, success=False, stop="over_ctx", repeats=10, perr=9, loops=(10, 0))[0] == pytest.approx(-0.9)
    # preference-training settings: clip to reward_floor first, then deduct (same place as the repeated-error
    # penalty); the result may go below the floor
    r_off = build_reward(_st(reward=0.0, success=False, n_extra=3, loops=(3, 0)), True, 0.2, _cfg("pref"))[0]
    r_on = build_reward(_st(reward=0.0, success=False, n_extra=3, loops=(3, 0)), True, 0.2, _cfg("pref", **ON))[0]
    assert r_on == pytest.approx(r_off - 0.15)
    # dense reward: an unsuccessful sample first gets the milestone-fraction score, then the deduction
    assert _r("prog", reward=0.0, success=False, loops=(2, 0))[0] == pytest.approx(0.3 - 0.10)
    # old calling convention (no cfg) = no deduction
    assert build_reward(_st(loops=(10, 10)), True, 0.0, None)[0] == 1.0
    assert empty_wait_penalty_of(_st(loops=(10, 10)), None) == 0.0


def test_invalid_sample_not_penalized():
    r, ex, _, masked = _r(invalid="infra_call", loops=(10, 10), empty_wait_poll=True)
    assert r == 0.0 and masked and ex["pa_valid"] == 0.0
    assert empty_wait_penalty_of(_st(invalid="infra_call", loops=(10, 10)), _cfg("wm1", **ON)) == 0.0
    assert math.isfinite(_r(reward=float("nan"), loops=(3, 0))[0])


# ============================================================================== 3. running out of turns has priority

def test_max_turns_handling_keeps_priority():
    # the task is done, then the model polls until the turns run out: the judge gives 1.0. Before zeroing,
    # 1.0 - 0.30 = 0.70 is positive -> zeroed -> 0.35 deducted; the same number as without this switch
    for loops in LOOPS:
        r_on, ex_on, _, _ = _r(stop="max_turns", loops=loops, empty_wait_poll=True)
        r_off, ex_off, _, _ = build_reward(_st(stop="max_turns", loops=loops), True, 0.0, _cfg("wm1"))
        assert r_on == r_off == pytest.approx(-0.35)
        assert ex_on["pa_task_success"] == ex_off["pa_task_success"] == 0.0 and ex_on["pa_success"] == 1.0
        assert ex_on == ex_off
    # the task is not done and the model polls until the turns run out: before zeroing, 0 - 0.30 is not positive
    # -> both deductions stay, -0.30 - 0.35; without the switch -0.35
    assert _r(reward=0.0, success=False, stop="max_turns", loops=(6, 0))[0] == pytest.approx(-0.65)
    assert _r(reward=0.0, success=False, stop="max_turns", loops=(1, 0))[0] == pytest.approx(-0.40)
    assert _r(reward=0.0, success=False, stop="max_turns", loops=(0, 0))[0] == pytest.approx(-0.35)
    # plus 3 repeated errors and 1 parse error: -0.15 - 0.05 - 0.30 - 0.35
    assert _r(reward=0.0, success=False, stop="max_turns", repeats=3, perr=1, loops=(9, 0))[0] == pytest.approx(-0.85)
    # an episode that runs out of turns never scores higher than an otherwise equal episode that does not (the
    # empty-wait deduction does not cancel the max_turns handling)
    for reward, success in ((1.0, True), (0.0, False)):
        for loops in LOOPS:
            mt = _r(reward=reward, success=success, stop="max_turns", loops=loops)[0]
            assert mt <= _r(reward=reward, success=success, stop="answered", loops=loops)[0] - 0.35 + 1e-9
            assert mt <= -0.35 + 1e-9
    # with both max_turns switches off, an episode that hits max_turns only gets the empty-wait deduction, like any
    # other episode
    r, ex, _, _ = build_reward(_st(stop="max_turns", loops=(10, 0)), True, 0.0, PAMixConfig.load(ON))
    assert r == pytest.approx(0.7) and ex["pa_task_success"] == 1.0 and ex["pa_max_turns"] == 1.0


# ============================================================================== 4. success flags are not changed

@pytest.mark.parametrize("cfg_name", [k for k in CFGS if k != "none"])
@pytest.mark.parametrize("ep", list(EPS))
def test_success_flags_and_extra_untouched(cfg_name, ep):
    for loops in LOOPS:
        st_kw = dict(EPS[ep], loops=loops)
        r_off, ex_off, f_off, m_off = build_reward(_st(**st_kw), True, _ewp(cfg_name), _cfg(cfg_name))
        r_on, ex_on, f_on, m_on = build_reward(_st(**st_kw), True, _ewp(cfg_name),
                                               _cfg(cfg_name, empty_wait_penalty=0.05, empty_wait_poll=True))
        assert tuple(ex_on) == REWARD_EXTRA_KEYS and f_on == f_off and m_on == m_off
        assert {k: v for k, v in ex_on.items() if k != "pa_reward"} == {k: v for k, v in ex_off.items() if k != "pa_reward"}
        assert r_on <= r_off and r_off - r_on <= 0.3 + 1e-12 and r_on == ex_on["pa_reward"]


def test_reward_extra_keys_unchanged():
    """The columns the trainer sees are unchanged: no reward_extra key is added (pa_task_success, which the filter
    for all-correct prompt groups reads, is still in its place)."""
    assert len(REWARD_EXTRA_KEYS) == 43 and REWARD_EXTRA_KEYS[-1] == "pa_parse_errors_empty"
    assert not [k for k in REWARD_EXTRA_KEYS if "wait" in k or "wakeup" in k]
    assert "pa_task_success" in REWARD_EXTRA_KEYS


# ============================================================================== 5. config and pass-through

def test_config_env_vars(monkeypatch):
    c = PAMixConfig.load()
    assert c.empty_wait_penalty == 0.0 and c.empty_wait_cap == 0.3 and c.empty_wait_poll is False
    monkeypatch.setenv("PA_EMPTY_WAIT_PENALTY", "0.05")
    monkeypatch.setenv("PA_EMPTY_WAIT_CAP", "0.2")
    monkeypatch.setenv("PA_EMPTY_WAIT_POLL", "1")
    c = PAMixConfig.load()
    assert c.empty_wait_penalty == 0.05 and c.empty_wait_cap == 0.2 and c.empty_wait_poll is True
    assert build_reward(_st(loops=(1, 9)), True, 0.0, c)[0] == pytest.approx(0.8)
    monkeypatch.setenv("PA_EMPTY_WAIT_POLL", "0")
    assert PAMixConfig.load().empty_wait_poll is False
    monkeypatch.setenv("PA_EMPTY_WAIT_PENALTY", "-0.1")
    with pytest.raises(ValueError):
        PAMixConfig.load()
    monkeypatch.delenv("PA_EMPTY_WAIT_PENALTY")
    monkeypatch.setenv("PA_EMPTY_WAIT_CAP", "-1")
    with pytest.raises(ValueError):
        PAMixConfig.load()
    # the yaml keys work too; environment variables take precedence
    monkeypatch.delenv("PA_EMPTY_WAIT_CAP")
    monkeypatch.delenv("PA_EMPTY_WAIT_POLL")
    c = PAMixConfig.load({"empty_wait_penalty": 0.1, "empty_wait_cap": 0.25, "empty_wait_poll": True})
    assert (c.empty_wait_penalty, c.empty_wait_cap, c.empty_wait_poll) == (0.1, 0.25, True)
    monkeypatch.setenv("PA_EMPTY_WAIT_PENALTY", "0.05")
    assert PAMixConfig.load({"empty_wait_penalty": 0.1}).empty_wait_penalty == 0.05


def test_launch_script_passes_three_vars_through():
    """run_grpo.sh: the three variables are in the list of variables that are passed to the ray workers only when
    set, and recorded in launch_params.txt, next to PA_REPEAT_ERR_*; the script gives them no default (unset = off).
    A wrapper script hands them down through the process environment and neither needs nor should set a default."""
    src = (RECIPES_DIR / "pa_mix" / "run_grpo.sh").read_text(encoding="utf-8")
    block = src[src.index("PREF_RE=()"):src.index("if [ -n \"${!v:-}\" ]")]
    names = block.replace("\\", " ").split()
    for v in ("PA_REPEAT_ERR_PENALTY", "PA_REPEAT_ERR_CAP", "PA_EMPTY_WAIT_PENALTY", "PA_EMPTY_WAIT_CAP", "PA_EMPTY_WAIT_POLL"):
        assert names.count(v) == 1, v
    assert 'echo " $v=${!v}" | tee -a "$OUT/launch_params.txt"' in src
    for script in ("run_grpo.sh",):
        text = (RECIPES_DIR / "pa_mix" / script).read_text(encoding="utf-8")
        assert "PA_EMPTY_WAIT_PENALTY=" not in text and "PA_EMPTY_WAIT_PENALTY:-" not in text, script


# ============================================================================== 6. trajectory level and verl level

def test_trajectory_to_reward_with_fake_live_env():
    """In-process fake event-driven environment: an episode that keeps calling wait(30) -> counts -> deduction."""
    from test_wait_poll_count import LIST, SEND, W30, c, live_cfg, roll
    turns = [c(SEND)] + [c(W30)] * 5 + [c(LIST), c(W30), c(W30)]
    polls = [""] + ["E"] * 5 + ["", "E", "D"]
    res, _, _ = roll(turns, polls)
    st = res.stats
    assert (st.empty_wakeup_calls, st.empty_wakeup_wait_loops, st.empty_wakeup_poll_loops) == (6, 4, 1) and st.success
    cfg = lambda **kw: live_cfg(**WM1, **kw)  # noqa: E731
    assert build_reward(st, True, 0.0, cfg())[0] == 1.0                                    # off by default
    assert build_reward(st, True, 0.0, cfg(empty_wait_penalty=0.05))[0] == pytest.approx(0.8)
    assert build_reward(st, True, 0.0, cfg(empty_wait_penalty=0.05, empty_wait_poll=True))[0] == pytest.approx(0.75)
    assert build_reward(st, True, 0.0, cfg(empty_wait_penalty=0.1))[0] == pytest.approx(0.7)   # capped
    # the same polling until the turns run out: the max_turns handling has priority, -0.35 with the switch on or
    # off, and the task-success flag is set to 0
    res, _, _ = roll([c(W30)] * 20, ["E"] * 20, live_cfg(max_turns=8))
    st = res.stats
    assert st.stop_reason == "max_turns" and st.empty_wakeup_wait_loops == 6 and st.success
    for kw in ({}, {"empty_wait_penalty": 0.05}):
        r, ex, _, _ = build_reward(st, True, 0.0, cfg(**kw))
        assert r == pytest.approx(-0.35) and ex["pa_task_success"] == 0.0 and ex["pa_success"] == 1.0


def test_agent_loop_dump_fields_no_wait_tool(toy_server, monkeypatch, tmp_path):
    """verl level: in an environment without a wait tool (toy_kv) every dump record still carries the five counts
    (all 0) and empty_wait_penalty (0.0); the yaml keys are recognized."""
    pytest.importorskip("verl.experimental.agent_loop.agent_loop")
    pytest.importorskip("omegaconf")
    import test_agent_loop_verl as T  # that module skips itself when there is no Qwen3.5 tokenizer
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(T.MODEL_DIR))
    monkeypatch.setenv("PA_ENV_SERVERS", json.dumps({"toy_kv": [toy_server.url]}))
    monkeypatch.setenv("PA_EMPTY_WAIT_PENALTY", "0.05")
    loop, _ = T.make_loop(tok, [tool_call_text("wait", minutes=30), tool_call_text("set", key="color", value="blue"), "done"],
                          max_turns=10, per_turn_tokens=256, rollout_dump=str(tmp_path))
    assert loop.cfg.empty_wait_penalty == 0.05 and loop.cfg.empty_wait_cap == 0.3 and loop.cfg.empty_wait_poll is False
    out = T.run_loop(loop, T.sample_kwargs("toy_kv", "toy_kv/0"))
    assert out.reward_score == 1.0 and tuple(out.extra_fields["reward_extra_info"]) == REWARD_EXTRA_KEYS
    rec = json.loads([ln for ln in (next(tmp_path.glob("*.jsonl"))).read_text().splitlines() if ln][-1])
    assert [rec[k] for k in WAIT_POLL_KEYS] == [0, 0, 0, 0, 0] and rec["empty_wait_penalty"] == 0.0
    assert rec["unknown_tool_calls"] == 1 and rec["reward"] == 1.0
    monkeypatch.delenv("PA_EMPTY_WAIT_PENALTY")
    loop2, _ = T.make_loop(tok, ["done"], empty_wait_penalty=0.1, empty_wait_cap=0.2, empty_wait_poll=True)
    assert (loop2.cfg.empty_wait_penalty, loop2.cfg.empty_wait_cap, loop2.cfg.empty_wait_poll) == (0.1, 0.2, True)
    # an invalid placeholder sample that could not be opened: the record carries these keys all the same
    monkeypatch.setenv("PA_ENV_SERVERS", json.dumps({"toy_kv": ["http://127.0.0.1:9"]}))
    d2 = tmp_path / "bad"
    loop3, _ = T.make_loop(tok, ["done"], rollout_dump=str(d2), open_tries=1, env_timeout_s=2.0, empty_wait_penalty=0.05)
    out3 = T.run_loop(loop3, T.sample_kwargs("toy_kv", "toy_kv/0"))
    rec3 = json.loads([ln for ln in (next(d2.glob("*.jsonl"))).read_text().splitlines() if ln][-1])
    assert out3.extra_fields["loss_masked"] is True and rec3["valid"] is False
    assert [rec3[k] for k in WAIT_POLL_KEYS] == [0, 0, 0, 0, 0] and rec3["empty_wait_penalty"] == 0.0


@pytest.mark.parametrize("pen,poll,want_amt", [("", "", 0.0), ("0.05", "", 0.15), ("0.05", "1", 0.2), ("0.2", "1", 0.3)])
def test_agent_loop_dump_fields_live_polling(monkeypatch, tmp_path, pen, poll, want_amt):
    """verl level, event-driven episode (the environment is replaced by an in-process stand-in): with the real
    tokenizer and the real qwen3_coder parser, the five counts, the amount actually deducted and the reward in the
    dump record agree; with the switch off (environment variable not set) neither the reward nor the amount changes."""
    pytest.importorskip("verl.experimental.agent_loop.agent_loop")
    pytest.importorskip("omegaconf")
    import test_agent_loop_verl as T
    from transformers import AutoTokenizer
    from pa_mix import pa_agent_loop as AL
    from test_wait_poll_count import FakePool

    tok = AutoTokenizer.from_pretrained(str(T.MODEL_DIR))
    pool = FakePool(["E", "E", "E", "", "E", "E", "D"])
    monkeypatch.setattr(AL, "resolve_servers", lambda src: {"are_evolve": ["http://fake"]})
    monkeypatch.setattr(AL, "get_pool", lambda env, servers, cfg: pool)
    if pen:
        monkeypatch.setenv("PA_EMPTY_WAIT_PENALTY", pen)
    if poll:
        monkeypatch.setenv("PA_EMPTY_WAIT_POLL", poll)
    w30 = tool_call_text("wait", minutes=30)
    turns = [w30, w30, w30, tool_call_text("Helper__list_jobs"), w30, tool_call_text("wait", until="2026-01-05 17:00:00"), w30]
    loop, _ = T.make_loop(tok, turns, max_turns=20, per_turn_tokens=256, rollout_dump=str(tmp_path),
                          live_text_with_wait="drop", live_turns_rule="fixed")
    out = T.run_loop(loop, T.sample_kwargs("are_evolve", "are_evolve/fake"))
    rec = json.loads([ln for ln in (next(tmp_path.glob("*.jsonl"))).read_text().splitlines() if ln][-1])
    # 5 empty wake-ups: 1->2 and 2->3 strict, 3->4 list-then-wait, 4->5 strict (only wait(until))
    assert [rec[k] for k in WAIT_POLL_KEYS] == [6, 5, 5, 3, 1], rec
    assert rec["live"]["done"] is True and rec["stop_reason"] == "answered" and rec["success"] is True
    assert rec["empty_wait_penalty"] == pytest.approx(want_amt)
    assert out.reward_score == pytest.approx(1.0 - want_amt) and rec["reward"] == pytest.approx(1.0 - want_amt)
    rei = out.extra_fields["reward_extra_info"]
    assert tuple(rei) == REWARD_EXTRA_KEYS and rei["pa_success"] == 1.0 and rei["pa_task_success"] == 1.0
    assert rei["pa_reward"] == pytest.approx(1.0 - want_amt)


def test_minutes_only_exempts_wait_until_and_bare():
    """Narrowing against false positives: with PA_EMPTY_WAIT_MINUTES_ONLY=1 only consecutive empty waits whose
    repeated wait is wait(minutes) are penalized; a legitimate wait(until=deadline) and a bare wait() are exempt.
    It is off by default, and then the behaviour is unchanged."""
    from pa_mix.pa_common import count_wait_polling, count_wait_polling_minutes

    # 3 empty wake-ups with only wait(until) in between -> strict=2, min_strict=0
    until_turns = [
        {"calls": [("wait", {"until": "2026-10-19 17:30:00"})], "other": False, "wake": "empty"},
        {"calls": [("wait", {"until": "2026-10-19 17:30:00"})], "other": False, "wake": "empty"},
        {"calls": [("wait", {"until": "2026-10-19 17:30:00"})], "other": False, "wake": "empty"},
    ]
    assert count_wait_polling(until_turns)["empty_wakeup_wait_loops"] == 2
    assert count_wait_polling_minutes(until_turns) == {"empty_wakeup_min_wait_loops": 0, "empty_wakeup_min_poll_loops": 0}

    # mixed: 1->2 wait(minutes) strict, 2->3 wait(until) strict, 3->4 list + wait(minutes) list-then-wait,
    # 4->5 list + wait(until) list-then-wait
    mix_turns = [
        {"calls": [("wait", {"minutes": 30})], "other": False, "wake": "empty"},
        {"calls": [("wait", {"minutes": 30})], "other": False, "wake": "empty"},
        {"calls": [("wait", {"until": "2026-10-19 18:00:00"})], "other": False, "wake": "empty"},
        {"calls": [("Emails__list_emails", {}), ("wait", {"minutes": 30})], "other": False, "wake": "empty"},
        {"calls": [("Emails__list_emails", {}), ("wait", {"until": "2026-10-19 19:00:00"})], "other": False, "wake": "empty"},
    ]
    assert count_wait_polling(mix_turns)["empty_wakeup_wait_loops"] == 2
    assert count_wait_polling(mix_turns)["empty_wakeup_poll_loops"] == 2
    assert count_wait_polling_minutes(mix_turns) == {"empty_wakeup_min_wait_loops": 1, "empty_wakeup_min_poll_loops": 1}

    st = EpisodeStats(env="are_evolve", task_id="t", reward=1.0, success=True, verified=True,
                      empty_wakeup_wait_loops=2, empty_wakeup_poll_loops=2,
                      empty_wakeup_min_wait_loops=1, empty_wakeup_min_poll_loops=1)
    # off by default (empty_wait_minutes_only=False): deducts 2 * 0.05 = 0.10
    assert empty_wait_penalty_of(st, PAMixConfig(empty_wait_penalty=0.05)) == pytest.approx(0.10)
    # minutes_only on: deducts only 1 * 0.05 = 0.05 (wait(until) is exempt)
    assert empty_wait_penalty_of(st, PAMixConfig(empty_wait_penalty=0.05, empty_wait_minutes_only=True)) == pytest.approx(0.05)
    # minutes_only + poll on: deducts (1 + 1) * 0.05 = 0.10
    assert empty_wait_penalty_of(st, PAMixConfig(empty_wait_penalty=0.05, empty_wait_minutes_only=True, empty_wait_poll=True)) == pytest.approx(0.10)
    # an episode with only wait(until), minutes_only on: no deduction
    st_until = EpisodeStats(env="are_evolve", task_id="t2", reward=1.0, success=True, verified=True,
                            empty_wakeup_wait_loops=4, empty_wakeup_min_wait_loops=0)
    r, _, _, _ = build_reward(st_until, True, 0.0, PAMixConfig(empty_wait_penalty=0.05, empty_wait_minutes_only=True))
    assert r == pytest.approx(1.0)

