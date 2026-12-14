"""Per-sample log-probability audit (rollout against training): at every step, on the driver, the log-probabilities
recorded by vLLM at generation time are compared with the old-policy log-probabilities recomputed by FSDP on the
training side, per sample and token by token, only on the tokens the model generated (response_mask=1); one jsonl
line is written per sample.

Why: after old tool results are cleared (ctx_mode=clear_tool), the prompt of the sequence handed to training is the
token stream rendered again after the clearing; if the context the training side recomputes on is not token for
token the same as at generation time, the difference shows up here directly (|Δlogp| of cleared samples is far
larger than that of samples that were not cleared). Active only when `PA_LOGP_AUDIT_DIR` is set
(`actor_rollout_ref.rollout.calculate_log_probs` is already True in verl's default config, so the batch has
`rollout_log_probs` anyway);
when it is not set, nothing is installed and training is byte for byte the same as without this module. It changes
neither the batch nor any metric; it only writes extra files.

How it is hooked: it wraps `verl.utils.debug.metrics.calculate_debug_metrics`. ray_trainer runs
`from verl.utils.debug.metrics import calculate_debug_metrics` inside the function body, after old_log_prob is
computed, so replacing the module attribute is enough (the same approach as the driver patches of pa_reward).
Each line: step (index of the call), uid / pa_task_id / pa_env, prompt_len / resp_len (real token counts, used to
match the lines of the rollout dump), n_gen (number of generated tokens), mean_abs / max_abs / p99_abs
(|old − rollout|, in nats), mean_signed, n_gt_1, mean_abs_prob (|exp(old) − exp(rollout)|, the per-sample version of
verl's own training/rollout_probs_diff_mean).
"""
from __future__ import annotations

import json
import os
import time

_STATE = {"step": 0, "installed": False}


def _rows(batch) -> list[dict]:
    import torch

    b = batch.batch
    old = b["old_log_probs"].float()
    roll = b["rollout_log_probs"].float()
    resp = b["responses"]
    R = resp.size(1)
    mask = b["response_mask"][:, -R:].bool() if "response_mask" in b.keys() else b["attention_mask"][:, -R:].bool()
    attn = b["attention_mask"]
    P = attn.size(1) - R
    nt = batch.non_tensor_batch
    out = []
    for i in range(resp.size(0)):
        m = mask[i]
        n = int(m.sum())
        rec = {"i": i, "prompt_len": int(attn[i, :P].sum()), "resp_len": int(attn[i, P:].sum()), "n_gen": n}
        for k in ("uid", "pa_task_id", "pa_env", "pa_stop_reason", "data_source"):
            if k in nt:
                v = nt[k][i]
                rec[k] = v.item() if hasattr(v, "item") else str(v)
        if n:
            d = (old[i][m] - roll[i][m])
            a = d.abs()
            rec.update({"mean_abs": round(float(a.mean()), 6), "max_abs": round(float(a.max()), 4),
                        "p99_abs": round(float(torch.quantile(a, 0.99)) if n > 1 else float(a.max()), 4),
                        "mean_signed": round(float(d.mean()), 6), "n_gt_1": int((a > 1.0).sum()),
                        "mean_abs_prob": round(float((old[i][m].exp() - roll[i][m].exp()).abs().mean()), 6)})
        out.append(rec)
    return out


def install_logp_audit(out_dir: str | None = None) -> bool:
    out_dir = out_dir or os.environ.get("PA_LOGP_AUDIT_DIR") or ""
    if not out_dir or _STATE["installed"]:
        return False
    from verl.utils.debug import metrics as M

    orig = M.calculate_debug_metrics
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"logp_audit_pid{os.getpid()}.jsonl")

    def calculate_debug_metrics(data):
        res = orig(data)
        _STATE["step"] += 1
        try:
            rows = _rows(data)
            with open(path, "a", encoding="utf-8") as f:
                for r in rows:
                    r["step"] = _STATE["step"]
                    r["t"] = round(time.time(), 1)
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        except Exception as e:  # noqa: BLE001  a failed audit must not crash training
            print(f"[pa_mix] logp_audit failed: {type(e).__name__}: {e}", flush=True)
        return res

    calculate_debug_metrics._pa_mix_orig = orig  # type: ignore[attr-defined]
    M.calculate_debug_metrics = calculate_debug_metrics
    _STATE["installed"] = True
    print(f"[pa_mix] logp audit installed → {path}", flush=True)
    return True
