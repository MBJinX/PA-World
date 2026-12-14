"""Unit tests of zeroing the task reward and of the penalty when an episode runs out of turns (max_turns).

Checked:
1. off by default (max_turns_zero_reward=False, max_turns_penalty=0.0): value for value the same as the old behaviour;
2. with max_turns_zero_reward=True, an episode that hits max_turns gets reward 0, pa_task_success=0.0 and
   pa_clean=0.0, even if the judge gave 1.0 because finish() ran the clock to the end (pa_success keeps the raw
   verdict);
3. with max_turns_penalty=0.35 on top, hitting max_turns drops to -0.35, strictly worse than reaching the cap of
   repeat_err / parse_err (-0.30), so in a group where every rollout fails, idling without errors can no longer earn
   a positive GRPO advantage;
4. other stop reasons (answered / over_ctx) and invalid samples (loss_masked) are not affected;
5. agg_loss with an all-zero mask does not produce NaN.
"""

from __future__ import annotations

import pytest

from pa_mix.pa_common import EpisodeStats, PAMixConfig
from pa_mix.pa_reward import build_reward


def _st(reward=1.0, success=True, stop="max_turns", invalid="", repeat=0, perr=0):
    s = EpisodeStats(
        env="are_evolve",
        task_id="are_evolve/t1",
        reward=reward,
        success=success,
        stop_reason=stop,
        assistant_turns=82,
        tool_calls=82,
        parse_errors=perr,
        repeat_err_calls=repeat,
    )
    if invalid:
        s.invalid_reason = invalid
    return s


def test_default_off_backward_compatible():
    for cfg in (None, PAMixConfig.load()):
        r, ex, _, _ = build_reward(_st(reward=1.0, success=True, stop="max_turns"), True, 0.0, cfg)
        assert r == 1.0
        assert ex["pa_success"] == 1.0
        assert ex["pa_task_success"] == 1.0
        assert ex["pa_max_turns"] == 1.0


def test_zero_reward_and_penalty_blocks_reward_hacking():
    cfg = PAMixConfig.load({"max_turns_zero_reward": True, "max_turns_penalty": 0.35, "repeat_err_penalty": 0.05})
    # hits max_turns and the judge gives 1.0 -> zeroed, then minus 0.35 = -0.35
    r, ex, _, masked = build_reward(_st(reward=1.0, success=True, stop="max_turns"), True, 0.0, cfg)
    assert not masked
    assert r == pytest.approx(-0.35)
    assert ex["pa_success"] == 1.0          # the raw verdict of the judge is kept, for diagnosis
    assert ex["pa_task_success"] == 0.0     # effective task success 0 (dynamic_sampling then keeps the corrective group)
    assert ex["pa_clean"] == 0.0

    # within an all-fail group: a real attempt that reaches the repeat_err cap (-0.30) > idling without errors until
    # max_turns (-0.35)
    r_try, _, _, _ = build_reward(_st(reward=0.0, success=False, stop="answered", repeat=10), True, 0.0, cfg)
    r_loop, _, _, _ = build_reward(_st(reward=0.0, success=False, stop="max_turns", repeat=0), True, 0.0, cfg)
    assert r_try == pytest.approx(-0.30)
    assert r_loop == pytest.approx(-0.35)
    assert r_loop < r_try

    # normal answered / over_ctx episodes are not affected by the max_turns switches
    r_ok, ex_ok, _, _ = build_reward(_st(reward=1.0, success=True, stop="answered"), True, 0.0, cfg)
    assert r_ok == 1.0 and ex_ok["pa_task_success"] == 1.0

    # an invalid sample: no deduction, still masked
    r_inv, _, _, masked_inv = build_reward(_st(reward=1.0, success=True, stop="max_turns", invalid="infra"), True, 0.0, cfg)
    assert r_inv == 0.0 and masked_inv


def test_env_loading_and_validation(monkeypatch):
    monkeypatch.setenv("PA_MAX_TURNS_ZERO_REWARD", "1")
    monkeypatch.setenv("PA_MAX_TURNS_PENALTY", "0.35")
    cfg = PAMixConfig.load()
    assert cfg.max_turns_zero_reward is True
    assert cfg.max_turns_penalty == pytest.approx(0.35)

    monkeypatch.setenv("PA_MAX_TURNS_PENALTY", "-0.1")
    with pytest.raises(ValueError):
        PAMixConfig.load()


def test_agg_loss_all_zero_mask_no_nan():
    torch = pytest.importorskip("torch")
    agg_loss = pytest.importorskip("verl.trainer.ppo.core_algos").agg_loss

    loss_mat = torch.ones((2, 4), dtype=torch.float32)
    zero_mask = torch.zeros((2, 4), dtype=torch.float32)
    for mode in ("token-mean", "seq-mean-token-sum", "seq-mean-token-mean"):
        val = agg_loss(loss_mat, zero_mask, loss_agg_mode=mode)
        assert torch.isfinite(val) and float(val) == 0.0
