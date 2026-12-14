"""After a resume that restores the optimizer state, the learning rate follows the current config
(verl_F.reconcile_resume_lr).

Reproduces the failure: the checkpoint was saved with lr=1e-6, the resume config says 5e-7, and after
load_state_dict the run still trains with 1e-6.
"""

import copy
import importlib.util
import os
from pathlib import Path

import pytest
import torch

try:
    from verl.utils.torch_functional import (
        get_constant_schedule_with_warmup,
        get_cosine_schedule_with_warmup,
        reconcile_resume_lr,
    )
except Exception:  # verl's dependencies are not all installed: load only the three functions used here from source
    import math  # noqa: F401
    from torch.optim import Optimizer  # noqa: F401
    from torch.optim.lr_scheduler import LambdaLR  # noqa: F401

    _src = (Path(__file__).resolve().parents[2] / "verl/utils/torch_functional.py").read_text(encoding="utf-8")
    _ns = {"math": math, "Optimizer": Optimizer, "LambdaLR": LambdaLR, "torch": torch}

    def _grab(name):
        i = _src.index(f"\ndef {name}(")
        j = _src.find("\ndef ", i + 1)
        exec(_src[i: j if j > 0 else len(_src)], _ns)
        return _ns[name]

    get_constant_schedule_with_warmup = _grab("get_constant_schedule_with_warmup")
    get_cosine_schedule_with_warmup = _grab("get_cosine_schedule_with_warmup")
    reconcile_resume_lr = _grab("reconcile_resume_lr")


def _make(lr, kind="constant", total=100):
    torch.manual_seed(0)
    m = torch.nn.Linear(4, 4)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    if kind == "constant":
        sch = get_constant_schedule_with_warmup(optimizer=opt, num_warmup_steps=0)
    else:
        sch = get_cosine_schedule_with_warmup(optimizer=opt, num_warmup_steps=0, num_training_steps=total)
    return m, opt, sch


def _train(m, opt, sch, n):
    lrs = []
    for _ in range(n):
        opt.zero_grad()
        m(torch.ones(2, 4)).sum().backward()
        opt.step()
        sch.step()
        lrs.append(sch.get_last_lr()[0])
    return lrs


def _resume(lr_cfg, kind="constant", ckpt_lr=1e-6, steps=80):
    m0, o0, s0 = _make(ckpt_lr, kind)
    _train(m0, o0, s0, steps)
    ck = copy.deepcopy((m0.state_dict(), o0.state_dict(), s0.state_dict()))
    m1, o1, s1 = _make(lr_cfg, kind)
    m1.load_state_dict(ck[0])
    o1.load_state_dict(ck[1])
    s1.load_state_dict(ck[2])
    return (m0, o0, s0), (m1, o1, s1)


def test_bug_reproduced_without_fix():
    _, (m1, o1, s1) = _resume(5e-7)
    assert o1.param_groups[0]["lr"] == pytest.approx(1e-6)          # the configured 5e-7 was overwritten
    assert _train(m1, o1, s1, 2) == [pytest.approx(1e-6)] * 2


def test_constant_lr_follows_config_and_keeps_moments():
    (m0, o0, s0), (m1, o1, s1) = _resume(5e-7)
    before = copy.deepcopy(o1.state_dict()["state"])
    out = reconcile_resume_lr(o1, s1, 5e-7)
    assert out is not None and out[0] == [pytest.approx(1e-6)] and out[1] == [pytest.approx(5e-7)]
    g = o1.param_groups[0]
    assert g["lr"] == pytest.approx(5e-7) and g["initial_lr"] == pytest.approx(5e-7)
    assert s1.base_lrs == [pytest.approx(5e-7)] and s1.get_last_lr() == [pytest.approx(5e-7)]
    assert s1.last_epoch == 80
    after = o1.state_dict()["state"]
    for k in before:                                                 # first / second moments and step count unchanged
        for name in ("exp_avg", "exp_avg_sq", "step"):
            assert torch.equal(torch.as_tensor(before[k][name]), torch.as_tensor(after[k][name]))
    assert float(torch.as_tensor(after[0]["step"])) == 80
    w = m1.weight.detach().clone()
    assert _train(m1, o1, s1, 3) == [pytest.approx(5e-7)] * 3        # every later step still uses the config value
    # On the same batch the first parameter update is half of the one with 1e-6 (same moment state, only the
    # learning rate differs).
    w0 = m0.weight.detach().clone()
    _train(m0, o0, s0, 1)
    m1b, o1b, s1b = _resume(5e-7)[1]
    reconcile_resume_lr(o1b, s1b, 5e-7)
    _train(m1b, o1b, s1b, 1)
    d_full, d_half = (m0.weight.detach() - w0).abs().sum(), (m1b.weight.detach() - w).abs().sum()
    assert float(d_half / d_full) == pytest.approx(0.5, rel=2e-2)


def test_noop_when_config_matches_checkpoint():
    _, (m1, o1, s1) = _resume(1e-6)
    snap = (copy.deepcopy(o1.state_dict()), copy.deepcopy(s1.state_dict()))
    assert reconcile_resume_lr(o1, s1, 1e-6) is None
    assert str(snap[0]["param_groups"]) == str(o1.state_dict()["param_groups"])
    assert {k: v for k, v in snap[1].items() if k != "lr_lambdas"} == {k: v for k, v in s1.state_dict().items() if k != "lr_lambdas"}


def test_cosine_keeps_progress():
    _, (m1, o1, s1) = _resume(5e-7, kind="cosine", ckpt_lr=1e-6, steps=50)
    ratio = o1.param_groups[0]["lr"] / 1e-6                          # cosine factor halfway through the schedule
    assert 0 < ratio < 1
    reconcile_resume_lr(o1, s1, 5e-7)
    assert o1.param_groups[0]["lr"] == pytest.approx(5e-7 * ratio)
    nxt = _train(m1, o1, s1, 1)[0]
    assert 0 < nxt < 5e-7 * ratio


def test_env_switch_keeps_checkpoint_lr(monkeypatch):
    monkeypatch.setenv("VERL_RESUME_KEEP_CKPT_LR", "1")
    _, (m1, o1, s1) = _resume(5e-7)
    assert reconcile_resume_lr(o1, s1, 5e-7) is None
    assert o1.param_groups[0]["lr"] == pytest.approx(1e-6)


def test_no_scheduler():
    _, (m1, o1, _s) = _resume(5e-7)
    assert reconcile_resume_lr(o1, None, 5e-7) is not None
    assert o1.param_groups[0]["lr"] == pytest.approx(5e-7)
