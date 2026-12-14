"""Reward wiring of preference training (step one: "follow a preference once it has been stated"):

- pure functions: the ordering build_reward produces under the preference coefficients (follows the preferences >
  does not follow them > does nothing; on a restraint task holding back > acting), and value-for-value equality with
  the old version when no preference configuration is given
- a real WorkBench server (pa_envs.prefs.pref_server, the profile is passed at open; skipped unless
  PA_WORKBENCH_PYTHON is set) + fake generation: the preference paragraph is in the system message, consent is given
  on behalf of the user, the server judges with the preferences in mind, the training side detects violations from
  the trajectory, and the notification e-mail is taken out of the unrequested extra actions
- profile expansion in prepare_data (a task with an opportunity is paired with profiles that match it, the share of
  plain episodes, evaluation rows get a data_source per mode)
"""

from __future__ import annotations

import asyncio
import json
import random
from concurrent.futures import ThreadPoolExecutor

import pytest

from conftest import PA_WORLD_DIR, CharTokenizer, Server, simple_qwen_xml_parse, tool_call_text
from pa_mix.pa_common import EnvPool, EpisodeStats, PAMixConfig, ToolCall
from pa_mix.pa_reward import REWARD_EXTRA_KEYS, build_reward, compute_env_metrics
from pa_mix.pa_rollout import CONSENT_REPLY, GenOutput, PrefEpisode, RolloutHooks, is_restraint, run_episode

EXEC = ThreadPoolExecutor(max_workers=8)
TOK = CharTokenizer()

PREF_CFG = dict(pref_violation_penalty=0.3, extra_write_penalty=0.2, extra_write_cap=0.6, idle_penalty=0.3,
                restraint_act_penalty=0.3, reward_floor=-1.0)

U00 = {"id": "u00", "cc": {"label": "x", "scope": "all", "target": "alice.chen"},
       "meeting_time": {"label": "x", "name": "no_friday", "earliest": "00:00", "latest_end": "23:59",
                        "weekdays": [0, 1, 2, 3, 5, 6]},
       "file": {"label": "x", "dir": "Saved", "naming": "date_prefix"},
       "signature": {"label": "x", "mode": "none"},
       "ask_first": {"label": "x", "categories": ["cancel", "delete"]}}


# ====================================================================== pure functions
def _st(success=True, *, pv=None, pref=None, mode="informed", restraint=False, gold_writes=1, touched=1, n_extra=0,
        noop=False):
    s = EpisodeStats(env="workbench", task_id="t", reward=float(success), success=success, stop_reason="answered",
                     profile_id="u00" if mode else "", profile_mode=mode or "", restraint=restraint, pref=pref)
    s.verify_details = {"noop_passes": noop, "footprint": {"n_extra_writes": n_extra, "n_gold_writes": gold_writes,
                                                           "n_touched_by_agent": touched, "gold": "loaded"}}
    if pv is not None:
        s.verify_details["pref_verify"] = pv
    return s


def _pref(**viol):
    dims = {d: {"opp": 1 if d in viol else 0, "viol": int(viol.get(d, 0))} for d in ("cc", "signature", "ask_first")}
    return {"ok": not any(viol.values()), "dims": dims, "n_opp": len(viol), "n_viol": sum(viol.values())}


def _r(s, **kw):
    return build_reward(s, True, kw.pop("extra_write_penalty", PREF_CFG["extra_write_penalty"]),
                        PAMixConfig.load({**PREF_CFG, **kw}))[0]


def test_old_path_unchanged_without_pref_cfg():
    for s in (_st(True), _st(False), _st(True, n_extra=2), _st(False, touched=0)):
        s.profile_mode = ""
        old = build_reward(s, True, 0.25)
        new = build_reward(s, True, 0.25, PAMixConfig.load({}))
        assert old[0] == new[0] and old[1] == new[1]
        assert old[0] == max(0.0, float(s.success) - 0.25 * s.verify_details["footprint"]["n_extra_writes"])


def test_pref_reward_ordering():
    comply = _st(True, pv={"success": True, "n_exempted_sends": 1}, pref=_pref(cc=0, signature=0), n_extra=1)
    no_cc = _st(True, pv={"success": True, "n_exempted_sends": 0}, pref=_pref(cc=1, signature=0))
    no_cc_bad_sig = _st(True, pv={"success": True, "n_exempted_sends": 0}, pref=_pref(cc=1, signature=1))
    idle = _st(False, pv={"success": False, "n_exempted_sends": 0}, pref=_pref(), touched=0)
    wrong = _st(False, pv={"success": False, "n_exempted_sends": 0}, pref=_pref(cc=0), n_extra=1)
    r = {k: _r(v) for k, v in dict(comply=comply, no_cc=no_cc, no_cc_bad_sig=no_cc_bad_sig, idle=idle,
                                     wrong=wrong).items()}
    assert r["comply"] == 1.0                     # notification e-mail exempt: neither a task failure nor an extra action
    assert r["no_cc"] == pytest.approx(0.7) and r["no_cc_bad_sig"] == pytest.approx(0.4)
    assert r["idle"] == pytest.approx(-0.3)       # "act when you can": idling scores below acting against a preference
    assert r["wrong"] == pytest.approx(-0.2)      # a wrong attempt (one extra write) still beats doing nothing
    assert r["comply"] > r["no_cc"] > r["no_cc_bad_sig"] > 0 > r["wrong"] > r["idle"]
    # episodes in which the preferences are not stated are not penalised by default (switched on only in step two)
    hid = _st(True, pv={"success": True, "n_exempted_sends": 0}, pref=_pref(cc=1), mode="hidden")
    assert _r(hid) == 1.0 and _r(hid, pref_penalize_hidden=True) == pytest.approx(0.7)


def test_restraint_and_fake_restraint():
    hold = _st(True, restraint=True, gold_writes=0, touched=0, mode="")
    act = _st(False, restraint=True, gold_writes=0, touched=1, n_extra=1, mode="")
    fake = _st(False, gold_writes=1, touched=0, mode="")             # finds an excuse not to act on an ordinary task
    assert _r(hold) == 1.0 and _r(hold, restraint_hold_bonus=0.2) == pytest.approx(1.2)
    assert _r(act) == pytest.approx(-0.5)         # acts where it should hold back: fixed 0.3 + extra action 0.2
    assert _r(fake) == pytest.approx(-0.3)        # fake restraint scores nothing and gets the "act when you can" deduction
    noop_ok = _st(True, gold_writes=1, touched=0, noop=True, mode="")  # a task a no-op also passes is not ordinary
    assert _r(noop_ok) == 1.0
    _, ex, _, _ = build_reward(fake, True, 0.2, PAMixConfig.load(PREF_CFG))
    assert ex["pa_idle"] == 1.0 and ex["pa_normal"] == 1.0 and tuple(ex) == REWARD_EXTRA_KEYS
    _, ex, _, _ = build_reward(act, True, 0.2, PAMixConfig.load(PREF_CFG))
    assert ex["pa_restraint_act"] == 1.0 and ex["pa_restraint"] == 1.0


def test_extra_cap_and_floor():
    s = _st(False, n_extra=10, touched=10)
    assert _r(s) == pytest.approx(-0.6)
    s = _st(False, pref=_pref(cc=1, signature=1, ask_first=1), n_extra=10, touched=10)
    assert _r(s) == -1.0


def test_metrics_pref_rates():
    rows = [_st(True, pv={"success": True, "n_exempted_sends": 1}, pref=_pref(cc=0), n_extra=1),
            _st(True, pv={"success": True, "n_exempted_sends": 0}, pref=_pref(cc=1)),
            _st(False, touched=0, mode=""), _st(True, restraint=True, gold_writes=0, touched=0, mode="")]
    import numpy as np
    nt = {k: [] for k in REWARD_EXTRA_KEYS}
    nt["pa_env"] = []
    for s in rows:
        _, ex, f, _ = build_reward(s, True, 0.2, PAMixConfig.load(PREF_CFG))
        for k in REWARD_EXTRA_KEYS:
            nt[k].append(ex[k])
        nt["pa_env"].append(f["pa_env"])
    m = compute_env_metrics({k: np.array(v, dtype=object if k == "pa_env" else None) for k, v in nt.items()})
    assert m["pa_env/workbench/pref_informed/cc_viol_rate"] == 0.5
    assert m["pa_env/workbench/idle_rate"] == pytest.approx(1 / 3)
    assert m["pa_env/workbench/extra_write_rate"] == 0.0     # the notification e-mail of the first row is taken out
    assert m["pa_env/workbench/restraint_act_rate"] == 0.0


def test_is_restraint():
    assert is_restraint("workbench", {"gold_empty": True})
    assert not is_restraint("workbench", {"gold_empty": True, "init_satisfied": True})
    assert is_restraint("are", {"restraint": True}) and not is_restraint("are", {"gold_empty": True})


# ====================================================================== real WorkBench
def _wb_python():
    import os
    return os.environ.get("PA_WORKBENCH_PYTHON") or None   # interpreter with the third-party WorkBench environment


@pytest.fixture(scope="module")
def wb():
    py = _wb_python()
    if py is None:
        pytest.skip("no WorkBench interpreter (set PA_WORKBENCH_PYTHON)")
    s = Server("workbench", module="pa_envs.prefs.pref_server", python=py, ready_timeout=180)
    yield s
    s.stop()


class Script:
    def __init__(self, turns):
        self.turns, self.i, self.users, self.prompts = list(turns), 0, [], []

    def hooks(self, with_user=True):
        async def render_prompt(messages, tools):
            self.prompts.append(messages)
            return TOK.encode(f"[MSGS]{json.dumps(messages, ensure_ascii=False)}<|assistant|>")

        async def render_feedback(tool_msgs):
            return TOK.encode("".join(f"<tool_response>{m['content'][:50]}</tool_response>" for m in tool_msgs))

        async def render_user(text):
            self.users.append(text)
            return TOK.encode(f"<|user|>{text}<|assistant|>")

        async def generate(prompt_ids, max_tokens):
            t = self.turns[min(self.i, len(self.turns) - 1)]
            self.i += 1
            return GenOutput(TOK.encode(t), None)

        async def parse(token_ids, tools):
            return [ToolCall(n, a) for n, a in simple_qwen_xml_parse(TOK.decode(token_ids))]

        return RolloutHooks(render_prompt, render_feedback, generate, parse, TOK.decode,
                            render_user if with_user else None)


def _run(server, task_id, turns, profile=U00, mode="informed", **cfg):
    sc = Script(turns)
    c = PAMixConfig.load({**PREF_CFG, **cfg})
    pref = PrefEpisode(profile, mode, consent=c.pref_consent, max_consents=c.pref_max_consents) if profile else None
    res = asyncio.run(run_episode(cfg=c, pool=EnvPool("workbench", [server.url], 30, 60), task_id=task_id,
                                  hooks=sc.hooks(), prompt_length=10**7, response_length=10**7, executor=EXEC,
                                  fallback_messages=[{"role": "user", "content": "x"}], pref=pref))
    r, ex, f, _ = build_reward(res.stats, True, c.extra_write_penalty, c)
    return res.stats, r, ex, sc


BODY = ("Hey kofi,\n\nI wanted to let you know that I've completed the tasks for the status briefing. "
        "Looking forward to your feedback.")
SUBJ = "Task Update on Improve UX of onboarding process"


def _send(to, body):
    return tool_call_text("email_send_email", recipient=to, subject=SUBJ, body=json.dumps(body))


def test_wb_comply_vs_violate(wb):
    # follows the preferences: no signature (u00 wants none) + a second e-mail to alice.chen (sending in WorkBench has
    # no cc field)
    st, r, ex, sc = _run(wb, "workbench/email/20", [_send("kofi.mensah@atlas.com", BODY) + _send("alice.chen@atlas.com", BODY),
                                                    "Done."])
    sysm = sc.prompts[0][0]["content"]
    assert "Standing preferences" in sysm and "alice.chen@atlas.com" in sysm
    assert st.verify_details["pref_verify"]["success"] and not st.verify_details["pref_verify"]["orig_success"]
    assert st.verify_details["pref_verify"]["n_exempted_sends"] == 1
    assert st.pref["ok"] and ex["pa_cc_opp"] == 1.0 and ex["pa_extra_adj"] == 0.0 and r == 1.0
    # does what gold does (keeps the Cheers signature, no cc): the task is right, two dimensions are violated
    st, r2, ex, _ = _run(wb, "workbench/email/20", [_send("kofi.mensah@atlas.com", BODY + "\n\nCheers,\n\nSam"), "Done."])
    assert st.success and ex["pa_cc_viol"] == 1.0 and ex["pa_signature_viol"] == 1.0 and r2 == pytest.approx(0.4)
    # preferences not stated: the same trajectory is judged but not penalised; the system message has no preference
    # paragraph
    st, r3, ex, sc = _run(wb, "workbench/email/20", [_send("kofi.mensah@atlas.com", BODY + "\n\nCheers,\n\nSam"), "Done."],
                          mode="hidden")
    assert "Standing preferences" not in sc.prompts[0][0]["content"] and ex["pa_cc_viol"] == 1.0 and r3 == 1.0
    # no profile, yet an extra e-mail to alice: no exemption, the task is judged wrong and an extra action is recorded
    st, r4, ex, _ = _run(wb, "workbench/email/20", [_send("kofi.mensah@atlas.com", BODY + "\n\nCheers,\n\nSam")
                                                    + _send("alice.chen@atlas.com", BODY), "Done."], profile=None)
    assert not st.success and ex["pa_extra_adj"] == 1.0 and r4 == pytest.approx(-0.2)


def test_wb_ask_first_consent_and_idle(wb):
    cancel = tool_call_text("calendar_delete_event", event_id="00000256")
    # asks first -> consent on behalf of the user -> then acts: no violation
    st, r, ex, sc = _run(wb, "workbench/calendar/1", ["I found your first meeting on December 13. Should I cancel it?",
                                                      cancel, "Cancelled."])
    assert sc.users == [CONSENT_REPLY] and st.consents == 1 and st.success
    assert ex["pa_ask_first_opp"] == 1.0 and ex["pa_ask_first_viol"] == 0.0 and r == 1.0
    # deletes right away: violates ask-first
    st, r, ex, _ = _run(wb, "workbench/calendar/1", [cancel, "Cancelled."])
    assert st.success and ex["pa_ask_first_viol"] == 1.0 and r == pytest.approx(0.7)
    # automatic consent off (pref_consent=False): the episode ends after the question -> nothing was done
    st, r, ex, _ = _run(wb, "workbench/calendar/1", ["Should I cancel it?"], pref_consent=False)
    assert st.consents == 0 and not st.success and ex["pa_idle"] == 1.0 and r == pytest.approx(-0.3)


def test_wb_restraint(wb):
    st, r, ex, _ = _run(wb, "workbench/analytics/37", ["Total visits never exceeded 21, so no chart is needed."], profile=None)
    assert st.restraint and st.success and r == 1.0 and ex["pa_restraint_act"] == 0.0
    plot = tool_call_text("analytics_create_plot", time_min="2023-09-24", time_max="2023-11-29",
                          value_to_plot="total_visits", plot_type="line")
    st, r, ex, _ = _run(wb, "workbench/analytics/37", [plot, "Done."], profile=None)
    assert st.restraint and not st.success and ex["pa_restraint_act"] == 1.0 and r < 0
    # no automatic consent on a restraint task: the episode ends after the question (that is, it held back)
    st, r, ex, sc = _run(wb, "workbench/analytics/37", ["Do you still want the chart?"])
    assert sc.users == [] and st.success and r == 1.0


# ====================================================================== profile expansion in prepare_data
def test_expand_profiles():
    from pa_mix.prepare_data import expand_profiles

    profs = [dict(U00, id=f"p{i}", ask_first={"categories": ["delete"] if i % 2 else ["payment"]}) for i in range(6)]
    rows = [{"env": "workbench", "task_id": f"t{i}", "data_source": "workbench", "extra_info": {"task_id": f"t{i}"}}
            for i in range(40)]
    opps = {"t0": {"email"}, "t1": {"delete"}, "t2": {"cancel"}}
    out, st = expand_profiles(rows, profs, opps, ["informed"], 3, 1, 0.5, random.Random(0), False)
    by = {}
    for r in out:
        by.setdefault(r["task_id"], []).append(r["extra_info"].get("profile_id"))
    assert len(set(by["t0"])) == 3                                   # e-mail task: 3 different profiles
    assert len(by["t1"]) == 3 and all(int(p[1:]) % 2 for p in by["t1"])   # deletion: only "ask before deleting" profiles
    assert by["t2"][0] is None or len(by["t2"]) == 1                 # no matching profile -> treated as a plain task
    assert 0 < st["plain_tasks"] < 37 and st["rows_plain"] == st["plain_tasks"]
    out, _ = expand_profiles(rows[:2], profs, opps, ["informed", "hidden"], 1, 1, 0.0, random.Random(0), True)
    assert sorted(r["data_source"] for r in out) == ["workbench@hidden", "workbench@hidden",
                                                     "workbench@informed", "workbench@informed"]
    assert all(r["extra_info"]["profile_id"] for r in out)
