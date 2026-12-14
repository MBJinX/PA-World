"""pa_reward: reward assembly, metrics grouped by environment, the pa_grpo advantage estimator (cross-checked against
verl's original GRPO), the driver patches."""

from __future__ import annotations

import numpy as np
import pytest

from pa_mix.pa_common import EpisodeStats
from pa_mix.pa_reward import REWARD_EXTRA_KEYS, build_reward, compute_env_metrics, compute_pa_grpo_advantage

torch = pytest.importorskip("torch")


def _stats(env="a", reward=1.0, success=True, invalid="", infra=False, turns=3, stop="answered", tool_errors=0):
    s = EpisodeStats(env=env, task_id=f"{env}/1", reward=reward, success=success, stop_reason=stop,
                     assistant_turns=turns, tool_errors=tool_errors, tool_calls=turns - 1)
    if infra:
        s.mark_infra("call", RuntimeError("x"))
    elif invalid:
        s.invalid_reason = invalid
    return s


def test_build_reward_valid_and_invalid():
    r, extra, fields, masked = build_reward(_stats(reward=0.5, success=False, tool_errors=2))
    assert r == 0.5 and tuple(extra) == REWARD_EXTRA_KEYS and extra["pa_valid"] == 1.0 and not masked
    assert extra["pa_tool_errors"] == 2.0 and extra["pa_answered"] == 1.0 and fields["pa_env"] == "a"
    assert all(isinstance(v, float) for v in extra.values())  # validation metrics must be numeric
    r, extra, fields, masked = build_reward(_stats(reward=1.0, infra=True, stop="infra"))
    assert r == 0.0 and extra["pa_valid"] == 0.0 and extra["pa_infra"] == 1.0 and masked and fields["loss_masked"]
    assert fields["pa_invalid_reason"] == "infra_call"
    _, _, fields, masked = build_reward(_stats(infra=True), infra_mask=False)
    assert not masked and not fields["loss_masked"]
    r, *_ = build_reward(_stats(reward=float("nan")))
    assert r == 0.0


def _batch(stats_list):
    nt = {k: [] for k in REWARD_EXTRA_KEYS}
    nt["pa_env"] = []
    nt["loss_masked"] = []
    for s in stats_list:
        _, extra, fields, masked = build_reward(s)
        for k in REWARD_EXTRA_KEYS:
            nt[k].append(extra[k])
        nt["pa_env"].append(fields["pa_env"])
        nt["loss_masked"].append(masked)
    return {k: np.array(v, dtype=object if k == "pa_env" else None) for k, v in nt.items()}


def test_env_metrics_grouping():
    batch = _batch([
        _stats("wb", 1.0, True, turns=2), _stats("wb", 0.0, False, turns=4), _stats("wb", infra=True),
        _stats("wa", 1.0, True, turns=6, stop="max_turns"),
    ])
    m = compute_env_metrics(batch)
    assert m["pa_env/wb/n"] == 3 and m["pa_env/wb/infra_rate"] == pytest.approx(1 / 3)
    assert m["pa_env/wb/success_rate"] == 0.5 and m["pa_env/wb/turns_mean"] == 3.0  # valid samples only
    assert m["pa_env/wa/max_turns_rate"] == 1.0 and m["pa_env/wa/reward_mean"] == 1.0
    assert m["pa_env/_all/n"] == 4 and m["pa_env/_all/success_rate"] == pytest.approx(2 / 3)
    assert compute_env_metrics({"foo": np.array([1])}) == {}
    only_bad = compute_env_metrics(_batch([_stats("x", infra=True)]))
    assert only_bad["pa_env/x/valid_rate"] == 0.0 and "pa_env/x/success_rate" not in only_bad


def _rewards(scores, L=5):
    t = torch.zeros(len(scores), L)
    t[:, -1] = torch.tensor(scores, dtype=torch.float32)
    return t


def test_pa_grpo_matches_verl_grpo_when_all_valid():
    core_algos = pytest.importorskip("verl.trainer.ppo.core_algos")
    scores = [1.0, 0.0, 0.5, 1.0, 0.0, 0.0, 1.0, 0.2]
    index = np.array(["u1"] * 4 + ["u2"] * 4, dtype=object)
    mask = torch.ones(8, 5)
    mask[0, 3:] = 0
    ref, _ = core_algos.compute_grpo_outcome_advantage(_rewards(scores), mask, index)
    ours, _ = compute_pa_grpo_advantage(_rewards(scores), mask, index,
                                        non_tensor_batch={"loss_masked": np.zeros(8, dtype=bool)})
    assert torch.allclose(ref, ours, atol=1e-6)
    ref2, _ = core_algos.compute_grpo_outcome_advantage(_rewards(scores), mask, index, norm_adv_by_std_in_grpo=False)
    ours2, _ = compute_pa_grpo_advantage(_rewards(scores), mask, index, non_tensor_batch=None,
                                         config={"norm_adv_by_std_in_grpo": False})
    assert torch.allclose(ref2, ours2, atol=1e-6)


def test_pa_grpo_excludes_masked():
    scores = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0]
    index = np.array(["u1"] * 4 + ["u2"] * 2, dtype=object)
    masked = np.array([False, False, True, False, True, False])
    mask = torch.ones(6, 5)
    mask[masked] = 0  # the agent loop has already zeroed the response_mask of invalid samples
    adv, _ = compute_pa_grpo_advantage(_rewards(scores), mask, index, non_tensor_batch={"loss_masked": masked})
    # the valid samples of u1 are {1,0,1}: mean 2/3; the placeholder score 0 of the masked sample is left out
    valid = torch.tensor([1.0, 0.0, 1.0])
    exp = (valid - valid.mean()) / (valid.std() + 1e-6)
    assert torch.allclose(adv[[0, 1, 3], 0], exp, atol=1e-5)
    assert torch.all(adv[2] == 0) and torch.all(adv[4] == 0)
    assert torch.all(adv[5] == 0)  # u2 has only 1 valid sample left -> no signal


def test_driver_hooks_install():
    pytest.importorskip("verl.trainer.ppo.ray_trainer")
    from verl.trainer.ppo import core_algos
    from verl.trainer.ppo import ray_trainer as rt

    import pa_mix.driver_hooks  # noqa: F401  importing installs the hooks

    assert core_algos.get_adv_estimator_fn("pa_grpo") is compute_pa_grpo_advantage
    assert getattr(rt.compute_data_metrics, "_pa_mix_patched", False)
    from pa_mix.pa_reward import install_driver_hooks

    install_driver_hooks()  # idempotent
    assert rt.compute_data_metrics._pa_mix_orig is not rt.compute_data_metrics


# ---------------- unrequested extra actions: pa_extra_writes / pa_clean / extra_write_penalty ----------------


def _fp_stats(reward=1.0, success=True, n_extra=0, judged=True, invalid=""):
    s = _stats(reward=reward, success=success, invalid=invalid)
    if judged is not None:
        s.verify_details = {"footprint": {"n_extra_writes": n_extra if judged else None}}
    return s


def test_extra_writes_keys_and_default_no_penalty():
    r, extra, *_ = build_reward(_fp_stats(n_extra=2))
    assert r == 1.0  # no deduction by default, existing training behaviour is unchanged
    assert extra["pa_extra_writes"] == 2.0 and extra["pa_fp_judged"] == 1.0 and extra["pa_clean"] == 0.0
    r, extra, *_ = build_reward(_fp_stats(n_extra=0))
    assert extra["pa_clean"] == 1.0 and extra["pa_extra_writes"] == 0.0
    r, extra, *_ = build_reward(_fp_stats(success=False, reward=0.0, n_extra=0))
    assert extra["pa_clean"] == 0.0
    # not judged (no gold footprint / an old server without the footprint key): extras recorded as 0, judged 0, clean
    # equals success
    for s in (_fp_stats(n_extra=3, judged=False), _fp_stats(judged=None)):
        _, extra, *_ = build_reward(s)
        assert extra["pa_extra_writes"] == 0.0 and extra["pa_fp_judged"] == 0.0 and extra["pa_clean"] == 1.0


def test_extra_write_penalty_and_floor():
    r, extra, *_ = build_reward(_fp_stats(reward=1.0, n_extra=2), extra_write_penalty=0.3)
    assert r == pytest.approx(0.4) and extra["pa_reward"] == pytest.approx(0.4)
    r, *_ = build_reward(_fp_stats(reward=0.5, n_extra=5), extra_write_penalty=0.3)
    assert r == 0.0  # clipped at the lower bound 0
    r, *_ = build_reward(_fp_stats(reward=1.0, n_extra=4, judged=False), extra_write_penalty=0.3)
    assert r == 1.0  # no deduction when not judged
    r, extra, _, masked = build_reward(_fp_stats(reward=1.0, n_extra=4, invalid="infra_call"), extra_write_penalty=0.3)
    assert r == 0.0 and masked and extra["pa_fp_judged"] == 0.0  # invalid samples as before


def test_extra_write_metrics():
    batch = _batch([_fp_stats(n_extra=0), _fp_stats(n_extra=2), _fp_stats(success=False, reward=0.0, n_extra=0),
                    _fp_stats(n_extra=5, judged=False)])
    m = compute_env_metrics(batch)
    assert m["pa_env/a/fp_judged_rate"] == pytest.approx(3 / 4)
    assert m["pa_env/a/extra_write_rate"] == pytest.approx(1 / 3)       # computed over judged samples only
    assert m["pa_env/a/extra_writes_mean"] == pytest.approx(2 / 3)
    assert m["pa_env/a/clean_success_rate"] == pytest.approx(1 / 3)


def test_penalty_config_from_env(monkeypatch):
    from pa_mix.pa_common import PAMixConfig

    assert PAMixConfig.load().extra_write_penalty == 0.0
    monkeypatch.setenv("PA_EXTRA_WRITE_PENALTY", "0.25")
    assert PAMixConfig.load().extra_write_penalty == 0.25
    monkeypatch.setenv("PA_EXTRA_WRITE_PENALTY", "-1")
    with pytest.raises(ValueError):
        PAMixConfig.load()
