#!/usr/bin/env python3
"""Health check of training runs and evaluation results (read-only, standard library only). Prints an ALARM line
whenever a check is over its threshold.

What is read (both options can be repeated):
  --seg <name>[=<lr>]  a training run, resolved to $PA_TRAIN_ROOT/<name>/run (default
                       <repository root>/runs/train/<name>/run, the default output layout of run_grpo.sh): its
                       train*.log and its episode records pa_rollout_dump/attempt_*/*.jsonl. The value after "=" is
                       the learning rate the run should have; without it, the lr is read from the configuration
                       printed at launch.
  --tag <label>        evaluation results, resolved to $PA_EVAL_ROOT/<label>/*/results.jsonl (default
                       <repository root>/runs/eval/<label>/*/results.jsonl); each results file (one test set) is
                       reported on its own.

Checks of a training run (invalid / masked episodes count only in check 4):
  1. Learning rate actually used: the actor/lr logged at every step in train.log differs from the lr of the launch
     configuration (on resume the checkpoint can overwrite it). With --lr-range lo:hi (for cosine decay) the logged
     values have to lie inside that interval instead.
  2. Tool-call parse errors (parse_errors: a <tool_call> block was output but no call could be parsed from it, e.g.
     <=name> written for <function=name>): per step, the share of episodes with an error and the average count per
     episode. ALARM when the share over the last 3 steps is above --perr-frac (0.05) or the share of a single step
     is above --perr-peak-frac (0.10).
  3. Running out of turns (stop_reason = max_turns): share of episodes. ALARM when the last 3 steps are above
     --maxturn-frac (0.03) or a single step is above --maxturn-peak-frac (0.08). An episode that ran out of turns
     and still has a reward > 0.5 is an ALARM as well (--allow-maxturn-reward skips this check, for old logs).
  4. Invalid / masked episodes: ALARM when their share of all recorded episodes is above --mask-frac (0.15).
  5. Saturation: among the prompt groups of the last 3 steps (at least 2 episodes each), the share in which every
     episode succeeds. ALARM above --sat-frac (0.90) when there are at least 10 such groups.
  6. Polling sentinel: over all sampled episodes (the records are written before all-correct prompt groups are
     filtered out, so dropped groups are included), the share of wait(minutes) among all wait calls
     (sum(wait_minutes_calls) / sum(wait_calls)) and the share of episodes with consecutive empty waits
     (empty_wakeup_wait_loops > 0). Read-outs without alarm are printed too: for every field (including
     empty_wakeup_poll_loops, "empty wake-up → read-only query → wait again") the share of episodes that show the
     behaviour and the average count per episode, for the whole run and for the last 3 steps.
     No alarm threshold is set by default: --waitmin-frac / --waitmin-peak-frac (wait(minutes) among all wait calls:
     last 3 steps / single-step peak), --waitloop-frac / --waitloop-peak-frac (share of episodes with consecutive
     empty waits: last 3 steps / single-step peak). A threshold is given but the episode records lack the field →
     ALARM; the field is there but the run has no wait call at all → "no wait calls" is printed, no alarm.
Checks of evaluation results, per results file: the completion rate is printed; ALARM when the share of episodes
with parse errors is above --perr-frac or the share of episodes that ran out of turns is above --maxturn-frac.

Usage (from the repository root):
  python3 training/tools/health_check.py --seg <name>[=5e-7] [--seg ...]
  python3 training/tools/health_check.py --tag <label> [--tag ...]
  --quiet leaves out the per-step lines; ALARM lines and summary lines are still printed.
Exit code: 1 when there was an ALARM, otherwise 0.
"""
import argparse
import collections
import glob
import json
import os
import re
import sys

PA_WORLD = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser()
ap.add_argument("--seg", action="append", default=[])
ap.add_argument("--tag", action="append", default=[])
ap.add_argument("--lr-range", default="", help="allowed learning-rate interval lo:hi (for cosine decay; without it the exact value is compared)")
ap.add_argument("--perr-frac", type=float, default=0.05)
ap.add_argument("--perr-peak-frac", type=float, default=0.10, help="alarm threshold for the single-step peak of parse errors")
ap.add_argument("--maxturn-frac", type=float, default=0.03)
ap.add_argument("--maxturn-peak-frac", type=float, default=0.08, help="alarm threshold for the single-step peak of episodes that run out of turns")
ap.add_argument("--sat-frac", type=float, default=0.90, help="alarm threshold for the share of all-correct prompt groups in the last 3 steps (a high value means heavy saturation)")
ap.add_argument("--mask-frac", type=float, default=0.15, help="alarm threshold for the share of invalid / masked episodes")
ap.add_argument("--allow-maxturn-reward", action="store_true", help="skip the alarm for episodes that run out of turns with a high reward (>0.5) (for old logs)")
ap.add_argument("--waitmin-frac", type=float, default=None, help="alarm threshold for the share of wait(minutes) among all wait calls in the last 3 steps (sum(wait_minutes_calls)/sum(wait_calls), 0–1; not set by default = no alarm)")
ap.add_argument("--waitmin-peak-frac", type=float, default=None, help="alarm threshold for the single-step peak of the share of wait(minutes) among all wait calls (not set by default)")
ap.add_argument("--waitloop-frac", type=float, default=None, help="alarm threshold for the share of episodes with consecutive empty waits (empty_wakeup_wait_loops > 0) in the last 3 steps (not set by default)")
ap.add_argument("--waitloop-peak-frac", type=float, default=None, help="alarm threshold for the single-step peak of the share of episodes with consecutive empty waits (not set by default)")
ap.add_argument("--quiet", action="store_true")
a = ap.parse_args()
alarms = 0
# Fields of the episode records read by the polling sentinel (older training runs do not have them): (field name,
# display name)
POLL_KEYS = (
    ("wait_calls", "wait"),
    ("wait_minutes_calls", "wait(minutes)"),
    ("empty_wakeup_wait_loops", "consecutive empty waits"),
    ("empty_wakeup_poll_loops", "empty wake-up → read-only query → wait again"),
)
NPK = len(POLL_KEYS)

LR_RANGE = None
if a.lr_range:
    _lo, _hi = a.lr_range.split(":", 1)
    LR_RANGE = (float(_lo), float(_hi))


def alarm(msg):
    global alarms
    alarms += 1
    print("ALARM", msg)


def seg_check(seg):
    want = None
    if "=" in seg:                                   # --seg <name>=<lr>: the expected learning rate is given explicitly
                                                     # (otherwise it is taken from the launch configuration in train.log)
        seg, w = seg.split("=", 1)
        want = float(w)
    run = os.path.join(os.environ.get("PA_TRAIN_ROOT") or os.path.join(PA_WORLD, "runs", "train"), seg, "run")
    cfg_lr, lrs, rec, in_actor = want, [], 0, False
    for f in sorted(glob.glob(os.path.join(run, "train*.log"))):
        for ln in open(f, errors="replace"):
            if cfg_lr is None:                       # the configuration printed at launch is a dict spread over lines: take
                                                     # the first 'lr' after 'actor': { (the lr of the critic is another value)
                if "'actor': {" in ln:
                    in_actor = True
                if in_actor:
                    m = re.search(r"'lr': ([0-9.e+-]+)", ln[ln.index("'actor': {"):] if "'actor': {" in ln else ln)
                    if m:
                        cfg_lr = float(m.group(1))
            rec += "RESUME_LR_RECONCILED" in ln
            if "training/global_step:" in ln:
                g = re.search(r"training/global_step:(\d+)", ln)
                m = re.search(r"actor/lr:(?:np\.float64\()?([0-9.e+-]+)", ln)
                if g and m:
                    lrs.append((int(g.group(1)), float(m.group(1))))
    by = collections.OrderedDict()
    by_grp = collections.defaultdict(lambda: collections.defaultdict(list))
    total_all = 0
    total_masked = 0
    mt_high_rew = 0
    poll = {}                                        # step -> for every polling field [episodes that have the field, of
                                                     # which > 0, sum of the counts], followed by one more item
                                                     # [episodes that have both wait_calls and wait_minutes_calls,
                                                     # sum of wait(minutes) calls, sum of wait calls]
    for f in sorted(glob.glob(os.path.join(run, "pa_rollout_dump", "attempt_*", "*.jsonl"))):
        for ln in open(f, errors="replace"):
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            total_all += 1
            if not r.get("valid", True) or r.get("loss_masked"):
                total_masked += 1
                continue
            st = r.get("step")
            b = by.setdefault(st, [0, 0, 0.0, 0, 0.0])
            pe = float(r.get("parse_errors") or 0)
            is_mt = r.get("stop_reason") == "max_turns"
            rew = r.get("reward")
            if is_mt and rew is not None and float(rew) > 0.5:
                mt_high_rew += 1
            b[0] += 1; b[1] += pe > 0; b[2] += pe; b[3] += is_mt; b[4] += float(bool(r.get("success")))
            uid = r.get("uid") or r.get("task_id")
            if st is not None and uid is not None:
                by_grp[st][uid].append(bool(r.get("success")))
            pw = poll.setdefault(st, [[0, 0, 0.0] for _ in range(NPK + 1)])
            pv = {}
            for i, pk in enumerate(POLL_KEYS):       # a record without this key (or with a non-numeric value) stays out of the denominator
                try:
                    v = float(r[pk[0]])
                except (KeyError, TypeError, ValueError):
                    continue
                if v != v:
                    continue
                pv[pk[0]] = v
                pw[i][0] += 1; pw[i][1] += v > 0; pw[i][2] += v
            if "wait_calls" in pv and "wait_minutes_calls" in pv:
                pw[NPK][0] += 1; pw[NPK][1] += pv["wait_minutes_calls"]; pw[NPK][2] += pv["wait_calls"]
    seen = sorted(set(x for _, x in lrs))
    print("SEG %s config_lr=%s logged_lr=%s steps_logged=%d reconciled_lines=%d" % (seg, cfg_lr, seen, len(lrs), rec))
    if LR_RANGE is not None and lrs:
        lo, hi = LR_RANGE
        bad = [(s, x) for s, x in lrs if x < lo * (1.0 - 1e-6) or x > hi * (1.0 + 1e-6)]
        if bad:
            alarm("%s learning rate in use is outside the decay interval [%g, %g]: step %d ran with %g (%d steps in total)" % (seg, lo, hi, bad[0][0], bad[0][1], len(bad)))
    elif cfg_lr is not None and lrs:
        bad = [(s, x) for s, x in lrs if abs(x - cfg_lr) > 1e-9 * max(abs(cfg_lr), 1e-30)]
        if bad:
            alarm("%s learning rate in use differs from the configuration: configured %g, from step %d on %g is used (%d steps in total)" % (seg, cfg_lr, bad[0][0], bad[0][1], len(bad)))
    elif not lrs:
        print("  (no training step in train.log yet)")
    steps = [s for s in by if s is not None]
    tot = [sum(by[s][i] for s in by) for i in range(5)]
    if tot[0]:
        mask_pct = 100.0 * total_masked / max(1, total_all)
        print("  episodes %d (masked %.1f%%): with parse errors %.1f%%, %.2f per episode, out of turns %.1f%% (with a high reward %d), pass rate %.1f%%" % (
            tot[0], mask_pct, 100 * tot[1] / tot[0], tot[2] / tot[0], 100 * tot[3] / tot[0], mt_high_rew, 100 * tot[4] / tot[0]))
        if total_all and (total_masked / total_all) > a.mask_frac:
            alarm("%s invalid / masked episodes %.1f%% (threshold %.0f%%)" % (seg, mask_pct, 100 * a.mask_frac))
        if mt_high_rew > 0 and not a.allow_maxturn_reward:
            alarm("%s found %d trajectories that hit max_turns and still got a high reward (>0.5)" % (seg, mt_high_rew))
    peak_perr = (0.0, None)
    peak_mt = (0.0, None)
    for s in steps:
        n, pos, pe, mt, ok = by[s]
        pf = pos / n if n else 0.0
        mf = mt / n if n else 0.0
        if pf > peak_perr[0]:
            peak_perr = (pf, s)
        if mf > peak_mt[0]:
            peak_mt = (mf, s)
        if not a.quiet:
            print("  step %s n=%d perr_frac=%.1f%% perr_avg=%.2f max_turns=%.1f%% pass=%.1f%%" % (s, n, 100 * pf, pe / n, 100 * mf, 100 * ok / n))
    if peak_perr[1] is not None and peak_perr[0] > a.perr_peak_frac:
        alarm("%s single-step peak (step %s): episodes with parse errors %.1f%% (peak threshold %.0f%%)" % (seg, peak_perr[1], 100 * peak_perr[0], 100 * a.perr_peak_frac))
    if peak_mt[1] is not None and peak_mt[0] > a.maxturn_peak_frac:
        alarm("%s single-step peak (step %s): episodes out of turns %.1f%% (peak threshold %.0f%%)" % (seg, peak_mt[1], 100 * peak_mt[0], 100 * a.maxturn_peak_frac))
    last = steps[-3:]
    if last:
        n = sum(by[s][0] for s in last); pos = sum(by[s][1] for s in last); mt = sum(by[s][3] for s in last)
        if n and pos / n > a.perr_frac:
            alarm("%s last %d steps: training episodes with parse errors %.1f%% (threshold %.0f%%)" % (seg, len(last), 100 * pos / n, 100 * a.perr_frac))
        if n and mt / n > a.maxturn_frac:
            alarm("%s last %d steps: training episodes out of turns %.1f%% (threshold %.0f%%)" % (seg, len(last), 100 * mt / n, 100 * a.maxturn_frac))
        # share of all-correct (saturated) prompt groups in the last 3 steps (guards against idling on a saturated pool)
        g_tot = 0
        g_all1 = 0
        for s in last:
            for vals in by_grp[s].values():
                if len(vals) >= 2:
                    g_tot += 1
                    if all(vals):
                        g_all1 += 1
        if g_tot >= 10 and (g_all1 / g_tot) > a.sat_frac:
            alarm("%s last %d steps: all-correct (saturated) prompt groups %.1f%% (%d/%d, threshold %.0f%%)" % (seg, len(last), 100 * g_all1 / g_tot, g_all1, g_tot, 100 * a.sat_frac))
    # Polling sentinel: the denominator is the episodes, among the valid episodes above, that have the field (all
    # sampled episodes; the records are written before all-correct prompt groups are filtered out).
    # The non-peak thresholds use the same window as parse errors / out of turns above (the last 3 steps); the
    # read-outs for the whole run are printed without alarm.
    psum = lambda ss, i: [sum(poll[s][i][j] for s in ss) for j in range(3)]
    share = lambda x, n: "%.1f%% (%d/%d)" % (100 * x / n, x, n)
    if not a.quiet and any(psum(steps, i)[0] for i in range(NPK)):
        for s in steps:
            print("  step %s polling sentinel %s wait_minutes_share=%s" % (s, " ".join(
                "%s n=%d frac=%.1f%% avg=%.2f" % (pk[0], pn, 100 * pos / pn, sm / pn) if pn else "%s n=0" % pk[0]
                for pk, (pn, pos, sm) in zip(POLL_KEYS, poll[s])), "%.1f%%" % (100 * poll[s][NPK][1] / poll[s][NPK][2]) if poll[s][NPK][2] else "n/a"))
    absent = [pk[0] for i, pk in enumerate(POLL_KEYS) if not psum(poll, i)[0]]
    if absent:
        print("  polling sentinel: the episode records have no field %s (valid episodes %d) → that sentinel is not evaluated" % (", ".join(absent), tot[0]))
    for i, (key, name) in enumerate(POLL_KEYS):      # read-outs only: share of episodes with the behaviour, average count per episode
        pn, pos, sm = psum(poll, i)
        ln, lpos, lsm = psum(last, i)
        if pn:
            print("  polling sentinel %s: valid episodes with the field over the whole run %d/%d, of which episodes with %s %.1f%%, %.2f per episode; last %d steps %s" % (
                name, pn, tot[0], name, 100 * pos / pn, sm / pn, len(last),
                "%.1f%%, %.2f per episode (%d episodes)" % (100 * lpos / ln, lsm / ln, ln) if ln else "no episode with the field"))
    # share of wait(minutes) among all wait calls = sum(wait_minutes_calls) / sum(wait_calls), over the valid episodes
    # that have both fields
    bn, bwm, bwc = psum(poll, NPK)
    ln, lwm, lwc = psum(last, NPK)
    if not bn:
        if a.waitmin_frac is not None or a.waitmin_peak_frac is not None:
            alarm("%s a polling-sentinel threshold is set, but no episode record has both wait_minutes_calls and wait_calls (valid episodes %d): cannot be evaluated" % (seg, tot[0]))
    else:
        print("  polling sentinel wait(minutes) among all wait calls: whole run %s; last %d steps %s" % (
            share(bwm, bwc) if bwc else "no wait calls", len(last),
            share(lwm, lwc) if lwc else ("no wait calls" if ln else "no episode with the fields")))
        if a.waitmin_frac is not None:
            if not ln:
                alarm("%s a polling-sentinel threshold is set, but in the last %d steps no episode has both wait_minutes_calls and wait_calls: cannot be evaluated" % (seg, len(last)))
            elif lwc and lwm / lwc > a.waitmin_frac:
                alarm("%s last %d steps: wait(minutes) among all wait calls %.1f%% (threshold %g%%)" % (seg, len(last), 100 * lwm / lwc, 100 * a.waitmin_frac))
        peak = (0.0, None)
        for s in steps:
            if poll[s][NPK][2] and poll[s][NPK][1] / poll[s][NPK][2] > peak[0]:
                peak = (poll[s][NPK][1] / poll[s][NPK][2], s)
        if a.waitmin_peak_frac is not None and peak[1] is not None and peak[0] > a.waitmin_peak_frac:
            alarm("%s single-step peak (step %s): wait(minutes) among all wait calls %.1f%% (peak threshold %g%%)" % (seg, peak[1], 100 * peak[0], 100 * a.waitmin_peak_frac))
    # share of episodes with consecutive empty waits (empty_wakeup_wait_loops > 0)
    wl = [pk[0] for pk in POLL_KEYS].index("empty_wakeup_wait_loops")
    pn = psum(poll, wl)[0]
    ln, lpos, _ = psum(last, wl)
    if not pn:
        if a.waitloop_frac is not None or a.waitloop_peak_frac is not None:
            alarm("%s a polling-sentinel threshold is set, but the episode records have no field empty_wakeup_wait_loops (valid episodes %d): cannot be evaluated" % (seg, tot[0]))
    else:
        if a.waitloop_frac is not None:
            if not ln:
                alarm("%s a polling-sentinel threshold is set, but in the last %d steps no episode has the field empty_wakeup_wait_loops: cannot be evaluated" % (seg, len(last)))
            elif lpos / ln > a.waitloop_frac:
                alarm("%s last %d steps: training episodes with consecutive empty waits %.1f%% (threshold %g%%)" % (seg, len(last), 100 * lpos / ln, 100 * a.waitloop_frac))
        peak = (0.0, None)
        for s in steps:
            if poll[s][wl][0] and poll[s][wl][1] / poll[s][wl][0] > peak[0]:
                peak = (poll[s][wl][1] / poll[s][wl][0], s)
        if a.waitloop_peak_frac is not None and peak[1] is not None and peak[0] > a.waitloop_peak_frac:
            alarm("%s single-step peak (step %s): episodes with consecutive empty waits %.1f%% (peak threshold %g%%)" % (seg, peak[1], 100 * peak[0], 100 * a.waitloop_peak_frac))


def tag_check(tag):
    ps = sorted(glob.glob(os.path.join(os.environ.get("PA_EVAL_ROOT") or os.path.join(PA_WORLD, "runs", "eval"), tag, "*", "results.jsonl")))
    if not ps:
        print("TAG %s no results" % tag)
        return
    for p in ps:
        last = {}
        for ln in open(p, errors="replace"):
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            k = (r.get("task_id"), r.get("k"))
            if k not in last or not r.get("error"):
                last[k] = r
        n = len(last)
        if not n:
            continue
        pe = [float(r.get("parse_errors") or 0) for r in last.values()]
        pos = sum(x > 0 for x in pe); mt = sum(r.get("stop_reason") == "max_turns" for r in last.values())
        ok = sum(bool(r.get("success")) and not r.get("error") for r in last.values())
        pack = os.path.basename(os.path.dirname(p))
        print("TAG %s %s episodes %d: completion rate %.1f%%, with parse errors %.1f%%, %.2f per episode, out of turns %d episodes (%.1f%%)" % (
            tag, pack, n, 100 * ok / n, 100 * pos / n, sum(pe) / n, mt, 100 * mt / n))
        if pos / n > a.perr_frac:
            alarm("%s %s evaluation episodes with parse errors %.1f%% (threshold %.0f%%)" % (tag, pack, 100 * pos / n, 100 * a.perr_frac))
        if mt / n > a.maxturn_frac:
            alarm("%s %s evaluation episodes out of turns %.1f%% (threshold %.0f%%)" % (tag, pack, 100 * mt / n, 100 * a.maxturn_frac))


for s in a.seg:
    seg_check(s)
for t in a.tag:
    tag_check(t)
print("HEALTH_DONE alarms=%d" % alarms)
sys.exit(1 if alarms else 0)
