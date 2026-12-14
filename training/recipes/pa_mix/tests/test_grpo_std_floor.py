"""CPU unit tests: std_floor in the GRPO advantage computation (pa_grpo and verl's compute_grpo_outcome_advantage)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

PA_WORLD = Path(os.environ.get("PA_WORLD_ROOT") or Path(__file__).resolve().parents[4])
sys.path.insert(0, str(PA_WORLD / "training" / "recipes"))
sys.path.insert(0, str(PA_WORLD / "training" / "verl"))

from pa_mix.pa_reward import compute_pa_grpo_advantage  # noqa: E402
compute_grpo_outcome_advantage = pytest.importorskip("verl.trainer.ppo.core_algos").compute_grpo_outcome_advantage


def _make_batch(group_scores: list[list[float]]):
    flat = [x for g in group_scores for x in g]
    idx = np.array([f"g{gi}" for gi, g in enumerate(group_scores) for _ in g], dtype=object)
    bsz = len(flat)
    rewards = torch.zeros((bsz, 3), dtype=torch.float32)
    rewards[:, -1] = torch.tensor(flat, dtype=torch.float32)
    mask = torch.ones((bsz, 3), dtype=torch.float32)
    mask[:, 0] = 0.0
    return rewards, mask, idx


def test_pa_grpo_std_floor_default_bit_identical(monkeypatch):
    monkeypatch.delenv("PA_GRPO_STD_FLOOR", raising=False)
    monkeypatch.delenv("VERL_GRPO_STD_FLOOR", raising=False)
    rewards, mask, idx = _make_batch([[1.0] * 7 + [0.95], [1.0] * 4 + [0.0] * 4, [0.95] * 8])
    adv0, _ = compute_pa_grpo_advantage(rewards, mask, idx, config={"norm_adv_by_std_in_grpo": True})
    adv_zero, _ = compute_pa_grpo_advantage(
        rewards, mask, idx, config={"norm_adv_by_std_in_grpo": True, "grpo_std_floor": 0.0}
    )
    assert torch.equal(adv0, adv_zero)
    # without a floor, the single penalised sample of 7×1.0 + 1×0.95 is amplified to about -2.47
    assert adv0[7, -1].item() == pytest.approx(-2.4747, abs=1e-3)


def test_pa_grpo_std_floor_damps_small_penalty_and_preserves_mixed(monkeypatch):
    monkeypatch.delenv("PA_GRPO_STD_FLOOR", raising=False)
    monkeypatch.delenv("VERL_GRPO_STD_FLOOR", raising=False)
    # group 0: all pass, one loses 0.05 (std≈0.0177 < 0.25) -> must be shrunk by std_floor=0.25
    # group 1: 4 pass, 4 fail (std≈0.5345 > 0.25) -> must be unchanged, value for value
    # group 2: 7 pass, 1 fail (std≈0.3536 > 0.25) -> must be unchanged, value for value
    # group 3: all rewards the same (0.95×8) -> must be exactly 0.0
    rewards, mask, idx = _make_batch(
        [[1.0] * 7 + [0.95], [1.0] * 4 + [0.0] * 4, [1.0] * 7 + [0.0], [0.95] * 8]
    )
    adv_raw, _ = compute_pa_grpo_advantage(rewards, mask, idx, config={"norm_adv_by_std_in_grpo": True})
    adv_flr, _ = compute_pa_grpo_advantage(
        rewards, mask, idx, config={"norm_adv_by_std_in_grpo": True, "grpo_std_floor": 0.25}
    )

    # group 0: -0.04375 / 0.25 = -0.175; +0.00625 / 0.25 = +0.025
    assert adv_flr[7, -1].item() == pytest.approx(-0.04375 / (0.25 + 1e-6), abs=1e-5)
    assert adv_flr[0, -1].item() == pytest.approx(0.00625 / (0.25 + 1e-6), abs=1e-5)
    # groups 1 and 2 (std > 0.25): unchanged, value for value
    assert torch.allclose(adv_flr[8:16], adv_raw[8:16], atol=0.0, rtol=0.0)
    assert torch.allclose(adv_flr[16:24], adv_raw[16:24], atol=0.0, rtol=0.0)
    # group 3: a group whose rewards are all the same is exactly 0
    assert torch.all(adv_flr[24:32] == 0.0)
    # token positions with mask=0 stay 0
    assert torch.all(adv_flr[:, 0] == 0.0)


def test_pa_grpo_std_floor_env_and_loss_masked(monkeypatch):
    monkeypatch.setenv("PA_GRPO_STD_FLOOR", "0.25")
    rewards, mask, idx = _make_batch([[1.0, 1.0, 1.0, 0.95, 0.0]])
    ntb = {"loss_masked": np.array([False, False, False, False, True])}
    adv, _ = compute_pa_grpo_advantage(rewards, mask, idx, non_tensor_batch=ntb)
    # the valid samples are [1.0, 1.0, 1.0, 0.95]: mean 0.9875, std≈0.025 < 0.25
    assert adv[3, -1].item() == pytest.approx(-0.0375 / (0.25 + 1e-6), abs=1e-5)
    assert adv[4, -1].item() == 0.0
    # an explicit 0.0 in the config must override the environment variable
    adv_override, _ = compute_pa_grpo_advantage(
        rewards, mask, idx, non_tensor_batch=ntb, config={"grpo_std_floor": 0.0}
    )
    assert adv_override[3, -1].item() == pytest.approx(-1.5, abs=1e-3)


def test_verl_core_grpo_matches_pa_grpo_with_std_floor(monkeypatch):
    monkeypatch.setenv("PA_GRPO_STD_FLOOR", "0.25")
    rewards, mask, idx = _make_batch([[1.0] * 7 + [0.95], [1.0] * 4 + [0.0] * 4, [0.95] * 8])
    adv_pa, _ = compute_pa_grpo_advantage(rewards, mask, idx)
    adv_core, _ = compute_grpo_outcome_advantage(rewards, mask, idx)
    assert torch.allclose(adv_pa, adv_core, atol=1e-6)


def test_invalid_std_floor_raises(monkeypatch):
    rewards, mask, idx = _make_batch([[1.0, 0.0]])
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            compute_pa_grpo_advantage(rewards, mask, idx, config={"grpo_std_floor": bad})
        with pytest.raises(ValueError):
            compute_grpo_outcome_advantage(rewards, mask, idx, config={"grpo_std_floor": bad})
