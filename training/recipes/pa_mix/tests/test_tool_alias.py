"""Tool-name / parameter-name perturbation (pa_envs.tool_alias + the tool_alias_* switches of pa_rollout).

Covered:
- pure functions: the mapping is reversible (including nested objects, objects that are array elements, and the only
  structured branch of an anyOf); same seed, same mapping / different seed, different mapping; aliases never collide
  with real names; required follows; text replacement (identifier boundaries, single-word names only in code-like
  contexts, the parameter name in `alias(parameter=`); a real parameter name is an error
- switch off (default): the same episodes are identical, item by item, to the pa_rollout from before the change (the
  git HEAD version): opening prompt, tool list, every message appended to the conversation, token stream, stats
- switch on (event-driven tasks on a real pool_server): the reference solution renamed through the mapping still gets
  full marks, the no-op / the unrequested extra action still get zero, and the server's judging details are the same
  as without perturbation; the opening prompt / tool list / tool results the model sees contain no real tool name; a
  call with a real name -> unknown tool; a real name for a renamed parameter -> not executed, an error is returned
"""

from __future__ import annotations

import asyncio
import dataclasses
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from conftest import PA_WORLD_DIR

from pa_envs import tool_alias as TA

SPECS = [
    {"name": "Emails__send_email", "description": "Send an email. Use `wait` after Calendar__add_calendar_event.",
     "parameters": {"type": "object", "properties": {
         "recipients": {"type": "array", "items": {"type": "string"}},
         "subject": {"type": "string"},
         "attachments": {"type": "array", "items": {"type": "object", "properties": {
             "path": {"type": "string"}, "name": {"type": "string"}}, "required": ["path"]}},
         "meta": {"anyOf": [{"type": "null"}, {"type": "object", "properties": {"priority": {"type": "string"},
                                                                                  "tags": {"type": "array"}}}]}},
         "required": ["recipients", "subject"]}},
    {"name": "Calendar__add_calendar_event", "description": "Add an event.",
     "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "start_datetime": {"type": "string"}}}},
    {"name": "wait", "description": "Wait.", "parameters": {"type": "object", "properties": {"until": {"type": "string"}}}},
    {"name": "send_message_to_user", "description": "Say.", "parameters": {"type": "object", "properties": {"content": {"type": "string"}}}},
]
ARGS = {"recipients": ["a@x.com"], "subject": "hi", "attachments": [{"path": "/f", "name": "n"}, {"path": "/g"}],
        "meta": {"priority": "high", "tags": ["x"]}, "unknown_extra": 1}


@pytest.mark.parametrize("mode", ["semantic", "neutral"])
@pytest.mark.parametrize("seed", [1, 7, 12345, 2 ** 40])
def test_roundtrip_nested(mode, seed):
    plan = TA.build_plan(SPECS, mode, seed, 1.0)   # every parameter is renamed, nested ones too
    for sp in SPECS:
        a = plan.real2alias[sp["name"]]
        assert a != sp["name"] and a not in {s["name"] for s in SPECS}
    a, aargs = plan.alias_call("Emails__send_email", ARGS)
    assert set(aargs) & {"recipients", "subject", "attachments", "meta"} == set()   # all renamed
    real, back, err = plan.unmap_call(a, aargs)
    assert err == "" and real == "Emails__send_email" and back == ARGS                # reversible (unknown extra arg kept)
    # nested: the properties of objects that are array elements and of the only object branch of an anyOf are renamed
    att_alias = next(k for k, (r, _) in plan.pmaps[a].props.items() if r == "attachments")
    assert set(aargs[att_alias][0]) & {"path", "name"} == set()
    meta_alias = next(k for k, (r, _) in plan.pmaps[a].props.items() if r == "meta")
    assert "priority" not in aargs[meta_alias]
    # required follows in the tool list
    spec2 = plan.rename_specs(SPECS)[0]
    req = spec2["parameters"]["required"]
    assert len(req) == 2 and set(req) <= set(spec2["parameters"]["properties"])
    assert spec2["parameters"]["properties"][att_alias]["items"]["required"][0] != "path"
    # descriptions and types do not change (real tool names inside a description are replaced)
    assert spec2["parameters"]["properties"][att_alias]["type"] == "array"
    assert "Calendar__add_calendar_event" not in spec2["description"] and "`wait`" not in spec2["description"]
    # the original specs are not modified
    assert SPECS[0]["parameters"]["required"] == ["recipients", "subject"]


def test_same_seed_same_plan_and_different_seed_differs():
    s1 = TA.build_plan(SPECS, "semantic", 99, 0.5).summary()
    s2 = TA.build_plan(SPECS, "semantic", 99, 0.5).summary()
    assert s1 == s2
    plans = {json.dumps(TA.build_plan(SPECS, "neutral", k, 0.5).summary()["tools"], sort_keys=True) for k in range(20)}
    assert len(plans) == 20
    # the switch: p=0 is always off; p=1 is always on; the share of the two modes is about semantic_frac
    assert all(TA.decide(0.0, 0.5, k) is None for k in range(200))
    modes = [TA.decide(1.0, 0.5, TA.episode_seed(1111, f"1|t|{k}")) for k in range(2000)]
    assert None not in modes and 0.45 < modes.count("semantic") / 2000 < 0.55
    on = [TA.decide(0.5, 0.5, TA.episode_seed(1111, f"1|t|{k}")) for k in range(2000)]
    assert 0.45 < sum(m is not None for m in on) / 2000 < 0.55


def test_param_p_zero_keeps_params():
    plan = TA.build_plan(SPECS, "neutral", 3, 0.0)
    a = plan.real2alias["Emails__send_email"]
    assert plan.rename_specs(SPECS)[0]["parameters"] == SPECS[0]["parameters"]
    assert plan.unmap_call(a, dict(ARGS)) == ("Emails__send_email", ARGS, "")


def test_real_param_name_rejected():
    plan = TA.build_plan(SPECS, "neutral", 5, 1.0)
    a = plan.real2alias["Emails__send_email"]
    real, _, err = plan.unmap_call(a, {"recipients": ["x"], "subject": "s"})
    assert err.startswith("Error: unknown parameter(s)") and "recipients" in err
    _, aargs = plan.alias_call("Emails__send_email", ARGS)
    att = next(k for k, (r, _) in plan.pmaps[a].props.items() if r == "attachments")
    aargs[att] = [{"path": "/f"}]                     # a real name inside a nested object is rejected too
    assert plan.unmap_call(a, aargs)[2] != ""


def test_text_replacement():
    plan = TA.build_plan(SPECS, "neutral", 11, 1.0)
    w = plan.real2alias["wait"]
    s = plan.text("Call `wait` or wait(until=\"9am\"), then Emails__send_email. Please wait for me. "
                  "send_message_to_user / my_Emails__send_email_x")
    assert f"`{w}`" in s and "Please wait for me" in s
    assert plan.real2alias["Emails__send_email"] in s and "my_Emails__send_email_x" in s   # identifier boundaries
    until_alias = next(k for k, (r, _) in plan.pmaps[w].props.items() if r == "until")
    assert f"{w}({until_alias}=" in s
    out = plan.tool_output("Error: unexpected argument 'subject' for Emails__send_email; valid arguments: ['recipients']",
                           True, plan.real2alias["Emails__send_email"])
    assert "'subject'" not in out and "'recipients'" not in out and "Emails__send_email" not in out
    assert plan.tool_output("subject: hello", False, plan.real2alias["Emails__send_email"]) == "subject: hello"


def test_config_default_off_and_validation():
    from pa_mix.pa_common import PAMixConfig
    cfg = PAMixConfig.load({})
    assert cfg.tool_alias_p == 0.0
    with pytest.raises(ValueError):
        PAMixConfig.load({"tool_alias_p": 1.5})


# ==================================================================== against a real pool_server (event-driven tasks)
from test_rollout_live import LIVE_OK, LIVE_SKIP_REASON, live_env, v3_cfg  # noqa: E402,F401  fixtures

live_mark = pytest.mark.skipif(not LIVE_OK, reason=LIVE_SKIP_REASON)


def _head_rollout():
    """Loads the pa_rollout from before the change (the git HEAD version) as the reference module."""
    import os
    if os.environ.get("MT_HEAD_ROLLOUT"):   # the reference file is given separately
        src = Path(os.environ["MT_HEAD_ROLLOUT"]).read_text()
    else:
        try:
            src = subprocess.run(["git", "show", "HEAD:training/recipes/pa_mix/pa_rollout.py"], cwd=str(PA_WORLD_DIR),
                                 capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            pytest.skip("no git HEAD version of pa_rollout.py to compare with; set MT_HEAD_ROLLOUT to a reference file")
    if "tool_alias" in src:
        pytest.skip("the HEAD version already contains the perturbation change; nothing to compare with")
    p = Path(tempfile.mkdtemp(prefix="mt_head_")) / "pa_rollout_head.py"
    p.write_text(src)
    spec = importlib.util.spec_from_file_location("pa_rollout_head", p)
    m = importlib.util.module_from_spec(spec)
    sys.modules["pa_rollout_head"] = m
    spec.loader.exec_module(m)
    return m


def _run(mod, srv, tid, hooks, cfg, key=""):
    from pa_mix.pa_common import EnvPool
    from concurrent.futures import ThreadPoolExecutor
    pool = EnvPool("are_evolve", [srv.url], timeout=120, cooldown_s=5)
    kw = {"alias_key": key} if key else {}
    return asyncio.run(mod.run_episode(cfg=cfg, pool=pool, task_id=tid, hooks=hooks, prompt_length=10 ** 7,
                                       response_length=10 ** 7, executor=ThreadPoolExecutor(4),
                                       fallback_messages=[{"role": "user", "content": "x"}], **kw))


@live_mark
@pytest.mark.parametrize("kind", ["reference", "noop", "extra"])
def test_off_identical_to_head(live_env, kind):
    from scripted import Script
    from pa_mix import pa_rollout as NEW
    head = _head_rollout()
    srv, built = live_env
    for t in built["tasks"]:
        tid = t["task_id"]
        turns = built["scripts"][tid][kind]
        s_old, s_new = Script(turns), Script(turns)
        r_old = _run(head, srv, tid, s_old.hooks(), v3_cfg())
        r_new = _run(NEW, srv, tid, s_new.hooks(), v3_cfg())
        assert s_old.prompt_train == s_new.prompt_train and s_old.tools_train == s_new.tools_train
        assert s_old.fb_train == s_new.fb_train
        assert (r_old.prompt_ids, r_old.response_ids, r_old.response_mask, r_old.response_logprobs, r_old.turn_end_pos) == \
               (r_new.prompt_ids, r_new.response_ids, r_new.response_mask, r_new.response_logprobs, r_new.turn_end_pos)
        a, b = dataclasses.asdict(r_old.stats), dataclasses.asdict(r_new.stats)
        for d in (a, b):
            d.pop("wall_s"); d.pop("base")
        assert a == b
        assert r_new.tool_alias is None


class AliasScript:
    """Translates a script written with real names into aliases: the mapping is built at the opening from the tool
    list the model sees and the server's real tool list (same order)."""

    def __init__(self, script, real_tools: list[dict], cfg, key: str):
        self.s = script
        seed = TA.episode_seed(cfg.tool_alias_seed, key)
        mode = TA.decide(cfg.tool_alias_p, cfg.tool_alias_semantic_frac, seed)
        self.plan = TA.build_plan(real_tools, mode, seed, cfg.tool_alias_param_p) if mode else None

    def hooks(self):
        from pa_mix.pa_common import ToolCall
        h = self.s.hooks()
        inner = h.parse_tool_calls

        async def parse(ids, tools):
            out = await inner(ids, tools)
            if self.plan is None:
                return out
            res = []
            for c in out:
                a, aa = self.plan.alias_call(c.name, json.loads(c.arguments))
                res.append(ToolCall(a, json.dumps(aa, ensure_ascii=False)))
            return res
        return dataclasses.replace(h, parse_tool_calls=parse)


def _real_tools(srv, tid):
    from pa_envs.client import EnvClient
    ep = EnvClient(srv.url).open(tid, segments=True, live={"text_with_wait": "drop", "out_clip": 0})
    tools = ep.observation["tools"]
    ep.close()
    return tools


@live_mark
@pytest.mark.parametrize("mode_frac", [1.0, 0.0])        # 1.0 = all semantic, 0.0 = all neutral
@pytest.mark.parametrize("kind,want", [("reference", True), ("noop", False), ("extra", False)])
def test_on_judging_unchanged(live_env, mode_frac, kind, want):
    from scripted import Script
    from pa_mix import pa_rollout as NEW
    srv, built = live_env
    cfg = v3_cfg(tool_alias_p=1.0, tool_alias_semantic_frac=mode_frac, tool_alias_param_p=1.0, tool_alias_seed=1111)
    for t in built["tasks"]:
        tid = t["task_id"]
        turns = built["scripts"][tid][kind]
        real = _real_tools(srv, tid)
        key = f"3|{tid}|0"
        sc = Script(turns)
        r = _run(NEW, srv, tid, AliasScript(sc, real, cfg, key).hooks(), cfg, key)
        base = _run(NEW, srv, tid, Script(turns).hooks(), v3_cfg())
        st = r.stats
        assert st.invalid_reason == "" and st.success is want and st.reward == float(want), (tid, kind, st.verify_details)
        assert st.tool_errors == base.stats.tool_errors and st.unknown_tool_calls == 0
        # the server's judging details are the same as without perturbation (checks only, no timestamp-like fields)
        for k in ("failed", "passed", "live_stats"):
            if k in base.stats.verify_details:
                assert st.verify_details.get(k) == base.stats.verify_details[k], k
        ti = r.tool_alias
        assert ti["on"] and ti["mode"] == ("semantic" if mode_frac == 1.0 else "neutral") and ti["bad_param_calls"] == 0
        # nothing the model sees contains a real tool name
        names = {x["name"] for x in real}
        seen = json.dumps([sc.prompt_train, sc.tools_train, sc.fb_train], ensure_ascii=False)
        leak = [n for n in names if "_" in n and n in seen]
        assert not leak, leak
        assert {x["function"]["name"] for x in sc.tools_train} == set(ti["tools"].values())


@live_mark
def test_on_real_name_and_real_param_rejected(live_env):
    from scripted import Script
    from pa_mix import pa_rollout as NEW
    srv, built = live_env
    cfg = v3_cfg(tool_alias_p=1.0, tool_alias_semantic_frac=0.0, tool_alias_param_p=1.0, tool_alias_seed=7)
    tid = built["tasks"][0]["task_id"]
    real = _real_tools(srv, tid)
    key = f"5|{tid}|0"
    plan = AliasScript(Script([]), real, cfg, key).plan
    q_alias, _ = plan.alias_call("Contacts__search_contacts", {"query": "x"}) if "Contacts__search_contacts" in plan.real2alias \
        else (None, None)
    turns = [{"calls": [("Contacts__search_contacts", {"query": "zz"})]}]
    st = _run(NEW, srv, tid, Script(turns, tail={"say": "done"}).hooks(), cfg, key).stats   # uses the real name
    assert st.unknown_tool_calls == 1
    if q_alias is not None and plan.pmaps.get(q_alias) is not None:
        turns = [{"calls": [(q_alias, {"query": "zz"})]}]   # alias + real parameter name
        r = _run(NEW, srv, tid, Script(turns, tail={"say": "done"}).hooks(), cfg, key)
        assert r.tool_alias["bad_param_calls"] == 1 and r.stats.unknown_tool_calls == 0
