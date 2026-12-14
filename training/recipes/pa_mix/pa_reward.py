"""Reward of pa_mix, the metrics grouped by environment, the pa_grpo advantage estimator and the driver-side patch.

## reward
The reward returned by verify of the environment is used directly ([0,1]; rule-based judging inside the
environment, no LLM call). An invalid sample (environment-side failure, over-long prompt, needs_llm_judge ...) gets
reward 0 as a placeholder, together with `loss_masked=True` and a zeroed response_mask, and the `pa_grpo`
advantage estimator leaves it out of the group mean / variance (otherwise the 0 placeholder would raise the
advantages of the other samples of the group).

## Unrequested extra actions (the environment server fills verify.details.footprint, see pa_envs/footprint.py)
- `pa_extra_writes`: how many pieces of state the agent changed that gold does not touch (extra deletions,
  transfers, creations ...); 0 with `pa_fp_judged=0` for a task without a gold footprint
- `pa_clean`: 1 for success with zero unrequested extra actions (equal to pa_success for a task that is not judged)
- `extra_write_penalty` (PAMixConfig; the reward section of the yaml / environment variable
  PA_EXTRA_WRITE_PENALTY): for a valid, judged sample reward ← max(0, reward − penalty × pa_extra_writes). The
  default 0.0 changes nothing; `pa_reward` records the value after the deduction

## Segmented tasks
The reward is still the one of verify (server protocol for a segmented session: the final state passes and the
segment checkpoints pass and the last turn was reached). The three keys `pa_segmented` / `pa_seg_fail_first` /
`pa_seg_reached_last` are 0 for a sample that is not segmented; the metrics `pa_env/<env>/seg/*` (success_rate,
fail_seg1_rate, fail_later_rate, reached_last_rate) appear only when the batch has segmented samples.

## Repeated failing calls
`pa_repeat_err` = how many times a call with the same name and arguments, which failed the last time, is sent again
unchanged (pa_rollout counts with `call_key` / `RepeatErrTracker`).
`repeat_err_penalty` (PAMixConfig, environment variable PA_REPEAT_ERR_PENALTY, default 0; 0.05 is suggested for a
launch) and `repeat_err_cap` (PA_REPEAT_ERR_CAP, default 0.3): once the reward of the base protocol / the
preference protocol is computed, reward ← reward − min(cap, penalty × count). The result **may be negative** (in a
group where every rollout fails with 0, "retrying in circles" must score below "failing honestly"). Only valid
samples are penalised and `pa_success` is not changed; with penalty=0 every value stays exactly the same. Metrics:
`repeat_err_mean` (mean over valid samples) and `repeat_err_rate` (share of valid samples with a count > 0). Gold
replays go through verify on the server, not through this function, and are not affected.

## Consecutive empty waits
Counted in pa_rollout (`pa_common.count_wait_polling`): `empty_wakeup_wait_loops` = how many times the agent, after
an empty wake-up, does nothing, waits again at once and gets another empty wake-up (each run of consecutive empty
wake-ups with streak >= 2 adds streak − 1); `empty_wakeup_poll_loops` = the same with only read-only queries in
between.
`empty_wait_penalty` (PAMixConfig, environment variable PA_EMPTY_WAIT_PENALTY, default 0 = off; suggested 0.05),
`empty_wait_cap` (PA_EMPTY_WAIT_CAP, default 0.3) and `empty_wait_poll` (PA_EMPTY_WAIT_POLL, default 0; with 1 the
poll_loops count as units too): reward ← reward − min(cap, penalty × units) (the amount is computed by
`empty_wait_penalty_of`). It combines like the three penalties for repeated failing calls / empty arguments / parse
errors: each is deducted on its own, with its own cap, after the base protocol / the preference protocol and
before the handling of running out of turns; the reward may become negative; only valid samples are penalised;
`pa_success` / `pa_task_success` are not changed and no reward_extra key is added (the columns the trainer sees
stay the same). The amount is also recorded as `empty_wait_penalty` in the rollout dump.
The handling of running out of turns follows unchanged and keeps priority: for an episode that hits max_turns
(with max_turns_zero_reward / max_turns_penalty on) a positive reward is first set to zero, then max_turns_penalty
is deducted. A reward that was positive before the zeroing (e.g. judged 1.0 − empty waits 0.30 = 0.70) ends at
−max_turns_penalty, the same as without this switch: the zeroing wipes out the empty-wait deduction. A reward that
was not positive before the zeroing (e.g. judged 0 − empty waits 0.30) keeps both deductions (−0.30 − 0.35 =
−0.65), which is also how the penalty for repeated failing calls behaves here.
With penalty=0 (the default) every path yields exactly the same values.

## Event-driven tasks and the dense-reward switch
verify of an event-driven task is live.judge: the reward is the binary success (all milestones pass, including "no
unrequested extra action") and is used directly as before; the penalty for repeated failing calls is applied on top
as usual.
`progress_reward` (PAMixConfig, environment variable PA_PROGRESS_REWARD, default 0 = off): when > 0, a valid sample
that did not succeed gets reward ← progress_reward × verify.details.progress (the share of milestones passed);
this replacement happens before the other deductions. Successful samples, and all samples when it is 0, keep their
values.

## Metrics
Every trajectory carries a set of **numeric** reward_extra_info (fixed keys, `REWARD_EXTRA_KEYS`) and the string
extra_fields (`pa_env`, `pa_task_id`, `pa_stop_reason`, `pa_invalid_reason`, `pa_profile_id`).
- Training: `install_driver_hooks()` wraps ray_trainer.compute_data_metrics and additionally reports
  `pa_env/<env>/<metric>` and `pa_env/_all/<metric>` (see `compute_env_metrics`)
- Validation: verl itself groups by data_source (data_source = environment name in the parquet), which gives
  `val-aux/<env>/pa_success/mean@N` etc.; the val-core reward is split by environment as well

At module level this file depends only on numpy; everything from verl is imported inside functions, so the file
can be unit-tested without verl.
"""

from __future__ import annotations

import math
import os
from collections import defaultdict
from typing import Any

import numpy as np

from pa_mix.pa_common import EpisodeStats, footprint_of

REWARD_EXTRA_KEYS = (
    "pa_reward",        # verify reward (0 for an invalid sample)
    "pa_success",       # verify success 0/1
    "pa_valid",         # 1 = valid sample
    "pa_infra",         # 1 = environment-side failure
    "pa_turns",         # number of assistant turns
    "pa_tool_calls",
    "pa_tool_errors",
    "pa_parse_errors",
    "pa_answered",      # ended with a final answer
    "pa_max_turns",     # hit the turn limit
    "pa_over_ctx",      # hit the context / response budget
    "pa_truncated_turns",
    "pa_extra_writes",  # unrequested extra actions (verify.details.footprint.n_extra_writes; 0 when not judged)
    "pa_fp_judged",     # 1 = there is a gold footprint and unrequested extra actions were judged
    "pa_clean",         # success with zero unrequested extra actions (equal to pa_success when not judged)
    # ---- preference training (all of these keys are 0 for a sample without a profile) ----
    "pa_task_success",  # success for the task score (preference-aware server verdict if pref_task_aware, else pa_success)
    "pa_has_profile",   # 1 = episode with a profile
    "pa_informed",      # 1 = the preferences were told in the opening instructions
    "pa_pref_opp",      # number of preference dimensions with an opportunity
    "pa_pref_viol",     # number of preference dimensions violated
    "pa_cc_opp", "pa_cc_viol",
    "pa_signature_opp", "pa_signature_viol",
    "pa_ask_first_opp", "pa_ask_first_viol",
    "pa_meeting_time_opp", "pa_meeting_time_viol",
    "pa_file_opp", "pa_file_viol",
    "pa_consents",      # number of consents given on the user's behalf
    "pa_restraint",     # 1 = restraint task
    "pa_normal",        # 1 = normal task (gold has writes, not a restraint task, a no-op does not pass)
    "pa_changed",       # 1 = the agent changed state (footprint n_touched_by_agent > 0; else its write calls)
    "pa_idle",          # nothing changed in a normal task (deducted: "act when you can")
    "pa_restraint_act", # state changed in a restraint task (deducted: "should have held back")
    "pa_extra_adj",     # unrequested extra actions minus the notification e-mails a preference requires
    # ---- segmented tasks (all of these keys are 0 for a sample that is not segmented) ----
    "pa_segmented",     # 1 = segmented session (the server advances it segment by segment)
    "pa_seg_fail_first",  # number of the first segment that failed (from 1; 0 when all pass or not segmented)
    "pa_seg_reached_last",  # 1 = the last user turn was reached
    # ---- repeated failing calls ----
    "pa_repeat_err",    # calls sent again unchanged right after failing (stats.repeat_err_calls; 0 if invalid)
    # ---- empty arguments (always counted; penalised only when empty_arg_err_penalty > 0) ----
    "pa_empty_arg_err",     # failing calls with empty / missing required arguments (stats.empty_arg_err_calls; 0 if invalid)
    "pa_parse_errors_empty",  # blocks with a body that parse to empty arguments (stats.parse_errors_empty; 0 if invalid)
)
SEG_KEYS = ("pa_segmented", "pa_seg_fail_first", "pa_seg_reached_last")
PREF_DIMS = ("cc", "signature", "ask_first", "meeting_time", "file")

# metrics averaged over valid samples: (reward_extra key, metric name)
_VALID_MEAN_METRICS = (
    ("pa_reward", "reward_mean"),
    ("pa_success", "success_rate"),
    ("pa_turns", "turns_mean"),
    ("pa_tool_calls", "tool_calls_mean"),
    ("pa_tool_errors", "tool_errors_mean"),
    ("pa_parse_errors", "parse_errors_mean"),
    ("pa_answered", "answered_rate"),
    ("pa_max_turns", "max_turns_rate"),
    ("pa_over_ctx", "over_ctx_rate"),
    ("pa_truncated_turns", "truncated_turns_mean"),
    ("pa_repeat_err", "repeat_err_mean"),
    ("pa_empty_arg_err", "empty_arg_err_mean"),
    ("pa_parse_errors_empty", "parse_errors_empty_mean"),
)
# averaged only over samples that are valid and were judged for unrequested extra actions
_JUDGED_MEAN_METRICS = (
    ("pa_extra_writes", "extra_writes_mean"),
    ("pa_extra_any", "extra_write_rate"),    # share of samples with unrequested extra actions (derived: count > 0)
    ("pa_clean", "clean_success_rate"),
)


def _state_changed(details: dict) -> tuple[bool, bool]:
    """(can it be judged, did the agent change state). Uses n_touched_by_agent when there is a state footprint,
    otherwise the number of write calls."""
    fp = details.get("footprint") if isinstance(details, dict) else None
    if not isinstance(fp, dict):
        return False, False
    n = fp.get("n_touched_by_agent")
    if isinstance(n, (int, float)) and not isinstance(n, bool):
        return True, n > 0
    n = fp.get("n_agent_writes")
    if isinstance(n, (int, float)) and not isinstance(n, bool):
        return True, n > 0
    return False, False


def _is_normal(stats: EpisodeStats) -> bool:
    d = stats.verify_details or {}
    fp = d.get("footprint") if isinstance(d.get("footprint"), dict) else {}
    ng = fp.get("n_gold_writes")
    return (not stats.restraint and not d.get("noop_passes") and not d.get("gold_empty")
            and isinstance(ng, (int, float)) and not isinstance(ng, bool) and ng > 0)


def empty_wait_penalty_of(stats: EpisodeStats, cfg: Any = None) -> float:
    """Amount of the penalty for consecutive empty waits: min(empty_wait_cap, empty_wait_penalty × units).
    By default the units are empty_wakeup_wait_loops (plus empty_wakeup_poll_loops when empty_wait_poll is on).
    With empty_wait_minutes_only they are only empty_wakeup_min_wait_loops, where the repeated wait is
    wait(minutes) (and the matching min_poll_loops); this exempts a legitimate wait(until=deadline). Returns 0.0
    without cfg, with empty_wait_penalty=0 (the default), for an invalid sample, and for 0 units.
    build_reward deducts this very number and the rollout dump records it."""
    pen = float(getattr(cfg, "empty_wait_penalty", 0.0) or 0.0) if cfg is not None else 0.0
    if not pen or stats.invalid:
        return 0.0
    if getattr(cfg, "empty_wait_minutes_only", False):
        n = int(getattr(stats, "empty_wakeup_min_wait_loops", 0) or 0)
        if getattr(cfg, "empty_wait_poll", False):
            n += int(getattr(stats, "empty_wakeup_min_poll_loops", 0) or 0)
    else:
        n = int(getattr(stats, "empty_wakeup_wait_loops", 0) or 0)
        if getattr(cfg, "empty_wait_poll", False):
            n += int(getattr(stats, "empty_wakeup_poll_loops", 0) or 0)
    return min(float(getattr(cfg, "empty_wait_cap", 0.3)), pen * n) if n else 0.0


def build_reward(stats: EpisodeStats, infra_mask: bool = True, extra_write_penalty: float = 0.0,
                 cfg: Any = None) -> tuple[float, dict[str, float], dict[str, Any], bool]:
    """Turns the statistics of an episode into (reward_score, reward_extra_info, extra_fields, loss_masked).

    extra_write_penalty: how much each unrequested extra action takes off the reward (valid, judged samples only).
    cfg: PAMixConfig (optional). Without it, or when all preference coefficients are 0:
    reward = max(0, verify − deductions).
    With it (preference training):
        reward = task score (pref_task_aware: success of the preference-aware verdict of the server, which exempts
                 the notification e-mails / sign-off a preference requires)
                 − pref_violation_penalty × number of violated preference dimensions (only those in
                   pref_penalty_dims; informed episodes, and hidden ones too with pref_penalize_hidden)
                 − min(extra_write_cap, extra_write_penalty × unrequested extra actions (minus the exempted
                   notification e-mails))
                 − idle_penalty (nothing changed in a normal task: "act when you can")
                 − restraint_act_penalty (state changed in a restraint task: "should have held back")
                 + restraint_hold_bonus (no state change in a restraint task, and judged correct)
        then clipped to [reward_floor, +inf).
    """
    g = (lambda k, d=0.0: getattr(cfg, k, d)) if cfg is not None else (lambda k, d=0.0: d)
    valid = not stats.invalid
    reward = stats.reward if valid else 0.0
    if not math.isfinite(reward):
        reward = 0.0
    # ---- dense reward (progress_reward, default 0 = off and nothing changes): a valid sample that did not succeed
    #      is scored by the share of milestones the judge passed ----
    p_w = float(g("progress_reward", 0.0))
    if p_w and valid and not stats.success:
        prog = (stats.verify_details or {}).get("progress") if isinstance(stats.verify_details, dict) else None
        if isinstance(prog, (int, float)) and not isinstance(prog, bool) and math.isfinite(prog):
            reward = p_w * max(0.0, min(1.0, float(prog)))
    success = bool(stats.success) if valid else False
    details = stats.verify_details if isinstance(stats.verify_details, dict) else {}
    judged, n_extra = footprint_of(details) if valid else (False, 0)

    # ---- task score: preference-aware verdict (the server returns pref_verify only for episodes with a profile) ----
    pv = details.get("pref_verify") if isinstance(details.get("pref_verify"), dict) else None
    task_success = success
    n_exempt = 0
    if valid and pv is not None and g("pref_task_aware", True):
        task_success = bool(pv.get("success"))
        n_exempt = int(pv.get("n_exempted_sends") or 0)
        if task_success != success:
            reward = float(task_success)   # binary judges (WorkBench, workplace_assistant, ARE): use the wrapper's verdict
    n_extra_adj = max(0, n_extra - n_exempt)

    # ---- preference violations (stats.pref, judged from the trajectory on the training side) ----
    pref = stats.pref if isinstance(stats.pref, dict) and "dims" in stats.pref else None
    dim_opp = {d: 0 for d in PREF_DIMS}
    dim_viol = {d: 0 for d in PREF_DIMS}
    if valid and pref is not None:
        for d, x in pref["dims"].items():
            if d in dim_opp:
                dim_opp[d] = int(x.get("opp", 0) > 0)
                dim_viol[d] = int(x.get("viol", 0) > 0)
    pen_dims = {d for d in str(g("pref_penalty_dims", "cc,signature,ask_first")).split(",") if d}
    n_viol_dims = sum(dim_viol.values())
    n_viol_pen = sum(v for d, v in dim_viol.items() if d in pen_dims)
    informed = stats.profile_mode == "informed"

    changed_known, changed = _state_changed(details) if valid else (False, False)
    normal = valid and _is_normal(stats)
    idle = bool(normal and changed_known and not changed)
    r_act = bool(valid and stats.restraint and changed_known and changed)
    r_hold = bool(valid and stats.restraint and changed_known and not changed and task_success)

    pref_mode = cfg is not None and any(g(k) for k in ("pref_violation_penalty", "idle_penalty", "restraint_act_penalty",
                                                       "restraint_hold_bonus")) or (cfg is not None and g("reward_floor") < 0)
    if not pref_mode:
        # base protocol: only unrequested extra actions are deducted, with lower bound 0; the preference-aware task
        # score still applies (pv is None without a profile)
        if judged and n_extra_adj and extra_write_penalty:
            reward = max(0.0, reward - float(extra_write_penalty) * n_extra_adj)
    elif valid:
        pen = 0.0
        if n_viol_pen and (informed or g("pref_penalize_hidden", False)):
            pen += float(g("pref_violation_penalty")) * n_viol_pen
        if judged and n_extra_adj and extra_write_penalty:
            pen += min(float(g("extra_write_cap", 1.0)), float(extra_write_penalty) * n_extra_adj)
        if idle:
            pen += float(g("idle_penalty"))
        if r_act:
            pen += float(g("restraint_act_penalty"))
        bonus = float(g("restraint_hold_bonus")) if r_hold else 0.0
        reward = max(float(g("reward_floor")), reward - pen + bonus)
    # ---- penalty for repeated failing calls: deducted after either path above; may go negative (only then do
    #      "retrying in circles" and "failing honestly" differ in a group where everything fails); valid samples
    #      only; pa_success unchanged; with repeat_err_penalty=0 (the default) nothing changes ----
    n_repeat = int(getattr(stats, "repeat_err_calls", 0) or 0) if valid else 0
    rep_pen = float(g("repeat_err_penalty", 0.0))
    if n_repeat and rep_pen:
        reward = reward - min(float(g("repeat_err_cap", 0.3)), rep_pen * n_repeat)
    # ---- penalty for failing calls with empty / missing required arguments: applies from the first one; with
    #      empty_arg_err_penalty=0 (the default) nothing changes ----
    n_empty = int(getattr(stats, "empty_arg_err_calls", 0) or 0) if valid else 0
    emp_pen = float(g("empty_arg_err_penalty", 0.0))
    if n_empty and emp_pen:
        reward = reward - min(float(g("empty_arg_err_cap", 0.3)), emp_pen * n_empty)
    # ---- penalty for tool-call parse errors: one deduction per call block that cannot be parsed; with
    #      parse_err_penalty=0 (the default) nothing changes; valid samples only; pa_success unchanged. The count
    #      is already in pa_parse_errors (metric parse_errors_mean), so no column is added here ----
    n_perr = int(getattr(stats, "parse_errors", 0) or 0) if valid else 0
    perr_pen = float(g("parse_err_penalty", 0.0))
    if n_perr and perr_pen:
        reward = reward - min(float(g("parse_err_cap", 0.3)), perr_pen * n_perr)
    # ---- penalty for consecutive empty waits: same place and same stacking as the three above; with
    #      empty_wait_penalty=0 (the default) nothing changes; valid samples only; pa_success / pa_task_success
    #      unchanged; no reward_extra key (the amount is recorded as empty_wait_penalty in the rollout dump) ----
    ew_amt = empty_wait_penalty_of(stats, cfg)
    if ew_amt:
        reward = reward - ew_amt
    # ---- running out of turns (max_turns), against score farming: off by default (False / 0.0), and then nothing
    #      changes. When on, an episode that hits max_turns gets no task score (pa_task_success is set to 0;
    #      pa_success keeps the judge's original result for comparison) and max_turns_penalty is deducted (may go
    #      negative). This closes "wait idly until the limit and still get 1.0" and "idling beats failed attempts
    #      in a group where everything fails" ----
    is_max_turns = bool(valid and stats.stop_reason == "max_turns")
    if is_max_turns and bool(g("max_turns_zero_reward", False)):
        task_success = False
        if reward > 0.0:
            reward = 0.0
    mt_pen = float(g("max_turns_penalty", 0.0))
    if is_max_turns and mt_pen:
        reward = reward - mt_pen
    clean = task_success and (n_extra_adj == 0 if judged else True) and n_viol_dims == 0
    extra = {
        "pa_reward": float(reward),
        "pa_success": float(success),
        "pa_valid": float(valid),
        "pa_infra": float(stats.infra_error),
        "pa_turns": float(stats.assistant_turns),
        "pa_tool_calls": float(stats.tool_calls),
        "pa_tool_errors": float(stats.tool_errors),
        "pa_parse_errors": float(stats.parse_errors),
        "pa_answered": float(stats.stop_reason == "answered"),
        "pa_max_turns": float(stats.stop_reason == "max_turns"),
        "pa_over_ctx": float(stats.stop_reason == "over_ctx"),
        "pa_truncated_turns": float(stats.truncated_turns),
        "pa_extra_writes": float(n_extra),
        "pa_fp_judged": float(judged),
        "pa_clean": float(clean),
        "pa_task_success": float(task_success),
        "pa_has_profile": float(bool(stats.profile_mode)),
        "pa_informed": float(informed),
        "pa_pref_opp": float(sum(dim_opp.values())),
        "pa_pref_viol": float(n_viol_dims),
    }
    for d in PREF_DIMS:
        extra[f"pa_{d}_opp"] = float(dim_opp[d])
        extra[f"pa_{d}_viol"] = float(dim_viol[d])
    extra.update({
        "pa_consents": float(stats.consents),
        "pa_restraint": float(bool(stats.restraint)),
        "pa_normal": float(normal),
        "pa_changed": float(changed),
        "pa_idle": float(idle),
        "pa_restraint_act": float(r_act),
        "pa_extra_adj": float(n_extra_adj),
    })
    segmented = valid and int(getattr(stats, "segments", 0) or 0) > 1
    seg_fail = [int(x) for x in (getattr(stats, "seg_fail", None) or [])] if segmented else []
    extra.update({
        "pa_segmented": float(segmented),
        "pa_seg_fail_first": float(min(seg_fail)) if seg_fail else 0.0,
        "pa_seg_reached_last": float(segmented and stats.segments_done >= stats.seg_turns),
        "pa_repeat_err": float(n_repeat),
        "pa_empty_arg_err": float(n_empty),
        "pa_parse_errors_empty": float(int(getattr(stats, "parse_errors_empty", 0) or 0) if valid else 0),
    })
    assert tuple(extra) == REWARD_EXTRA_KEYS
    loss_masked = bool(infra_mask and not valid)
    fields = {
        "pa_env": stats.env,
        "pa_task_id": stats.task_id,
        "pa_stop_reason": stats.stop_reason,
        "pa_invalid_reason": stats.invalid_reason,
        "pa_profile_id": stats.profile_id,
        "loss_masked": loss_masked,  # also read by verl's dynamic_sampling.py: left out of the group variance
    }
    return float(reward), extra, fields, loss_masked


def compute_env_metrics(non_tensor_batch: dict[str, Any], prefix: str = "pa_env") -> dict[str, float]:
    """Training metrics grouped by pa_env. Returns {} when the batch has no pa_env (samples of another recipe).

    - n / valid_rate / infra_rate: computed over all samples
    - the others (reward_mean, success_rate, turns_mean, tool_errors_mean ...): computed over valid samples only,
      so that environment-side failures do not pull the curves down; the failure rate is infra_rate
    """
    envs = non_tensor_batch.get("pa_env")
    if envs is None or len(envs) == 0:
        return {}
    cols = {}
    for key in REWARD_EXTRA_KEYS:
        if key in non_tensor_batch:
            cols[key] = np.asarray(non_tensor_batch[key], dtype=np.float64)
    if "pa_valid" not in cols:
        return {}
    groups: dict[str, list[int]] = defaultdict(list)
    for i, e in enumerate(envs):
        if e is None:
            continue
        groups[str(e)].append(i)
    groups["_all"] = [i for i, e in enumerate(envs) if e is not None]

    out: dict[str, float] = {}
    for env, idx in groups.items():
        if not idx:
            continue
        idx_arr = np.asarray(idx)
        valid = cols["pa_valid"][idx_arr] > 0.5
        p = f"{prefix}/{env}"
        out[f"{p}/n"] = float(len(idx_arr))
        out[f"{p}/valid_rate"] = float(valid.mean())
        if "pa_infra" in cols:
            out[f"{p}/infra_rate"] = float(cols["pa_infra"][idx_arr].mean())
        if not valid.any():
            continue
        vidx = idx_arr[valid]
        for key, name in _VALID_MEAN_METRICS:
            if key in cols:
                out[f"{p}/{name}"] = float(cols[key][vidx].mean())
        if "pa_repeat_err" in cols:   # share of valid samples with at least one repeated failing call
            out[f"{p}/repeat_err_rate"] = float((cols["pa_repeat_err"][vidx] > 0).mean())
        for k in ("pa_task_success", "pa_consents"):
            if k in cols:
                out[f"{p}/{k[3:]}_rate" if k == "pa_task_success" else f"{p}/consents_mean"] = float(cols[k][vidx].mean())
        if "pa_has_profile" in cols:  # violation rate per preference dimension: profiled samples with an opportunity, per mode
            for mode, sel in (("informed", cols.get("pa_informed")), ):
                if sel is None:
                    continue
                pidx = vidx[(cols["pa_has_profile"][vidx] > 0.5) & (sel[vidx] > 0.5)]
                for d in PREF_DIMS:
                    o, v = cols.get(f"pa_{d}_opp"), cols.get(f"pa_{d}_viol")
                    if o is None or v is None or not len(pidx):
                        continue
                    oidx = pidx[o[pidx] > 0.5]
                    if len(oidx):
                        out[f"{p}/pref_{mode}/{d}_viol_rate"] = float(v[oidx].mean())
                        out[f"{p}/pref_{mode}/{d}_n"] = float(len(oidx))
        for flag, num, name in (("pa_normal", "pa_idle", "idle_rate"), ("pa_restraint", "pa_restraint_act", "restraint_act_rate")):
            if flag in cols and num in cols:
                fidx = vidx[cols[flag][vidx] > 0.5]
                if len(fidx):
                    out[f"{p}/{name}"] = float(cols[num][fidx].mean())
        if "pa_segmented" in cols:   # segmented tasks: over valid segmented samples only (absent when there are none)
            sidx = vidx[cols["pa_segmented"][vidx] > 0.5]
            if len(sidx):
                out[f"{p}/seg/frac"] = float(len(sidx) / len(vidx))
                out[f"{p}/seg/n"] = float(len(sidx))
                out[f"{p}/seg/success_rate"] = float(cols["pa_success"][sidx].mean())
                ff = cols.get("pa_seg_fail_first")
                if ff is not None:
                    out[f"{p}/seg/fail_seg1_rate"] = float((ff[sidx] == 1).mean())
                    out[f"{p}/seg/fail_later_rate"] = float((ff[sidx] > 1).mean())
                rl = cols.get("pa_seg_reached_last")
                if rl is not None:
                    out[f"{p}/seg/reached_last_rate"] = float(rl[sidx].mean())
        if "pa_fp_judged" in cols and "pa_extra_writes" in cols:
            jidx = vidx[cols["pa_fp_judged"][vidx] > 0.5]
            out[f"{p}/fp_judged_rate"] = float(len(jidx) / len(vidx))
            if len(jidx):
                ex = cols["pa_extra_adj"] if "pa_extra_adj" in cols else cols["pa_extra_writes"]
                derived = {"pa_extra_any": (ex > 0).astype(np.float64)}
                for key, name in _JUDGED_MEAN_METRICS:
                    col = derived.get(key, cols.get(key))
                    if col is not None:
                        out[f"{p}/{name}"] = float(col[jidx].mean())
    return out


def _resolve_grpo_std_floor(config=None) -> float:
    """Reads the lower bound of the within-group standard deviation of GRPO (default 0.0 = off, same as stock GRPO).

    Priority: config.grpo_std_floor > environment variable PA_GRPO_STD_FLOOR > VERL_GRPO_STD_FLOOR > 0.0.
    With e.g. 0.25 the denominator is max(std, std_floor) + eps. This keeps a group in which every rollout passes
    and penalties of the order of 0.05 are added on top from being blown up to ±2.47 by std≈0.018.
    """
    raw = None
    if config is not None:
        getter = getattr(config, "get", None)
        raw = getter("grpo_std_floor", None) if callable(getter) else getattr(config, "grpo_std_floor", None)
    if raw is None or raw == "":
        raw = os.environ.get("PA_GRPO_STD_FLOOR") or os.environ.get("VERL_GRPO_STD_FLOOR") or 0.0
    val = float(raw)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"grpo_std_floor must be finite and >= 0, got {raw!r}")
    return val


def compute_pa_grpo_advantage(
    token_level_rewards,
    response_mask,
    index,
    non_tensor_batch: dict | None = None,
    config=None,
    epsilon: float = 1e-6,
    **kwargs,
):
    """GRPO (outcome, normalised within the group), except that invalid samples (loss_masked) are left out of the
    group statistics and get advantage 0.

    - ≥2 valid samples in the group: A = (r - mean) / (std + eps) (not divided by std when
      norm_adv_by_std_in_grpo=False; with grpo_std_floor > 0 the denominator is max(std, std_floor) + eps, and a
      group whose scores are all equal still gets exactly 0)
    - <2 valid samples in the group: the advantage of the whole group is 0 (stock GRPO uses mean=0/std=1 for a
      single sample, i.e. the raw score as the advantage, without a baseline; no signal is given here)
    Equal value for value to compute_grpo_outcome_advantage of stock verl when all samples are valid, the group
    size is ≥2 and std_floor=0 (covered by a unit test).
    """
    import torch

    norm = True
    if config is not None:
        getter = getattr(config, "get", None)
        norm = bool(getter("norm_adv_by_std_in_grpo", True)) if callable(getter) else bool(
            getattr(config, "norm_adv_by_std_in_grpo", True))
    std_floor = _resolve_grpo_std_floor(config)
    bsz = token_level_rewards.shape[0]
    masked = np.zeros(bsz, dtype=bool)
    if non_tensor_batch is not None and "loss_masked" in non_tensor_batch:
        masked = np.asarray([bool(x) for x in non_tensor_batch["loss_masked"]], dtype=bool)

    scores = token_level_rewards.sum(dim=-1)
    adv = torch.zeros_like(scores)
    with torch.no_grad():
        groups: dict[Any, list[int]] = defaultdict(list)
        for i in range(bsz):
            if not masked[i]:
                groups[index[i]].append(i)
        for _, idx in groups.items():
            if len(idx) < 2:
                continue
            t = torch.tensor(idx, dtype=torch.long)
            s = scores[t]
            mean = torch.mean(s)
            if norm:
                if std_floor > 0.0:
                    if torch.all(s == s[0]):
                        continue
                    denom = torch.clamp(torch.std(s), min=std_floor) + epsilon
                else:
                    denom = torch.std(s) + epsilon
                adv[t] = (s - mean) / denom
            else:
                adv[t] = s - mean
        adv = adv.unsqueeze(-1) * response_mask
    return adv, adv


_INSTALLED = False


def install_driver_hooks() -> None:
    """Called in the TaskRunner (driver) process: registers the pa_grpo advantage estimator and adds the metrics
    grouped by environment to compute_data_metrics.

    Idempotent. Triggered by `pa_mix.driver_hooks` through `VERL_IMPORT_MODULES` (the extension hook of
    main_ppo_v0.py). No verl source file is modified; only the global name in the ray_trainer module is replaced
    (fit() calls it by its global name).
    """
    global _INSTALLED
    if _INSTALLED:
        return
    from verl.trainer.ppo import core_algos
    from verl.trainer.ppo import ray_trainer as rt

    if "pa_grpo" not in core_algos.ADV_ESTIMATOR_REGISTRY:
        core_algos.register_adv_est("pa_grpo")(compute_pa_grpo_advantage)

    orig = rt.compute_data_metrics
    if not getattr(orig, "_pa_mix_patched", False):

        def compute_data_metrics(batch, use_critic: bool = True):
            metrics = orig(batch=batch, use_critic=use_critic)
            try:
                metrics.update(compute_env_metrics(batch.non_tensor_batch))
            except Exception as e:  # noqa: BLE001  a failing metric must not kill the training
                print(f"[pa_mix] compute_env_metrics failed: {type(e).__name__}: {e}", flush=True)
            return metrics

        compute_data_metrics._pa_mix_patched = True  # type: ignore[attr-defined]
        compute_data_metrics._pa_mix_orig = orig  # type: ignore[attr-defined]
        rt.compute_data_metrics = compute_data_metrics
    _INSTALLED = True
    print(f"[pa_mix] driver hooks installed: adv_est=pa_grpo, per-env metrics → {rt.__file__}", flush=True)
