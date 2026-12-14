"""Context management: one set of rules for the evaluation side (pa_envs.ctx_manage / gate_harden.solve_once) and the
training side (pa_rollout).

Covered: the keep and skip rules of plan_clear and the determinism of the placeholder; both sides read the PA_CTX_*
environment variables into the same policy; clear_messages / EvalCtx on the evaluation side; solve_once returns the
same value when the feature is off, and the model sees placeholders when it is on; on the training side, when on, the
episode is cut into windows and every emitted window is consistent between rollout and training (prompt +
response[:i] is exactly the tokens fed to that generation turn), with the two ways to emit (first / last), and when
off the result equals the default item by item; for the same conversation both sides clear the same items and replace
them with the same text.
"""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from conftest import CharTokenizer, simple_qwen_xml_parse, tool_call_text
from pa_envs import ctx_manage as cm
from pa_mix.pa_common import EnvPool, PAMixConfig, ToolCall
from pa_mix.pa_rollout import GenOutput, RolloutHooks, run_episode

EXEC = ThreadPoolExecutor(max_workers=4)
TOK = CharTokenizer()
LONG = "x" * 300


# ------------------------------- the rules themselves -------------------------------


def test_plan_clear_keeps_recent_and_skips_short_and_cleared():
    p = cm.CtxPolicy(mode="clear_tool", keep_recent=2, min_chars=10)
    items = [("a", "y" * 50), ("b", "short"), ("c", cm.placeholder("c", 99)), ("d", "z" * 40), ("e", "w" * 40), ("f", "v" * 40)]
    plan = cm.plan_clear(items, p)
    assert sorted(plan) == [0, 3]                       # the 2 most recent (e, f) stay; short ones and placeholders stay
    assert plan[0] == cm.placeholder("a", 50) and cm.is_cleared(plan[0])
    assert cm.plan_clear(items, p) == plan              # deterministic
    assert cm.plan_clear(items, cm.CtxPolicy(mode="clear_tool", keep_recent=10, min_chars=0)) == {}


def test_policy_trigger_and_validate():
    p = cm.CtxPolicy(mode="clear_tool")
    assert p.trigger(32768) == 24576 and p.should_clear(24576, 32768) and not p.should_clear(24575, 32768)
    assert cm.CtxPolicy(mode="clear_tool", trigger_tokens=1000).trigger(32768) == 1000
    assert not cm.CtxPolicy().should_clear(10 ** 9, 32768)          # off never clears
    with pytest.raises(ValueError):
        cm.CtxPolicy(mode="summarize").validate()
    with pytest.raises(ValueError):
        cm.CtxPolicy(mode="clear_tool", trigger_frac=1.5).validate()


def test_same_env_vars_give_same_policy_both_sides(monkeypatch):
    for k, v in {"PA_CTX_MODE": "clear_tool", "PA_CTX_TRIGGER_FRAC": "0.6", "PA_CTX_KEEP_RECENT": "3",
                 "PA_CTX_MIN_CHARS": "150", "PA_CTX_TRIGGER_TOKENS": "0"}.items():
        monkeypatch.setenv(k, v)
    eval_side = cm.CtxPolicy.from_env()
    train_side = PAMixConfig.load().ctx_policy()
    assert eval_side == train_side and eval_side.trigger(32768) == int(32768 * 0.6)


def test_config_default_off_and_bad_values():
    cfg = PAMixConfig.load()
    assert cfg.ctx_mode == "off" and cfg.ctx_policy() is None
    with pytest.raises(ValueError):
        PAMixConfig.load({"ctx_mode": "clear_tool", "ctx_keep_recent": -1})
    with pytest.raises(ValueError):
        PAMixConfig.load({"ctx_emit": "middle"})


def _conv(outputs: list[tuple[str, str]]) -> list[dict]:
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "do it"}]
    for i, (name, out) in enumerate(outputs):
        msgs.append({"role": "assistant", "content": f"step {i}",
                     "tool_calls": [{"id": f"id{i}", "type": "function", "function": {"name": name, "arguments": "{}"}}]})
        msgs.append({"role": "tool", "tool_call_id": f"id{i}", "content": out})
    return msgs


def test_clear_messages_names_and_no_mutation():
    msgs = _conv([("Emails__list_emails", LONG), ("Files__cat", LONG), ("Emails__get_email_by_id", LONG)])
    before = json.dumps(msgs)
    new, k, saved = cm.clear_messages(msgs, cm.CtxPolicy(mode="clear_tool", keep_recent=1, min_chars=200))
    assert k == 2 and json.dumps(msgs) == before                      # the original list is untouched
    tools = [m["content"] for m in new if m["role"] == "tool"]
    assert tools == [cm.placeholder("Emails__list_emails", 300), cm.placeholder("Files__cat", 300), LONG]
    assert saved == 2 * 300 - len(tools[0]) - len(tools[1])
    assert [m for m in new if m["role"] != "tool"] == [m for m in msgs if m["role"] != "tool"]   # nothing else changes


def test_eval_ctx_prepare_triggers_once_and_records():
    count = lambda msgs, specs: sum(len(m.get("content") or "") for m in msgs)  # noqa: E731
    ctx = cm.EvalCtx(policy=cm.CtxPolicy(mode="clear_tool", trigger_tokens=800, keep_recent=1, min_chars=200),
                     count=count, window=10_000)
    small = _conv([("a", LONG)])
    assert ctx.prepare(small, None) is small and ctx.n_clears == 0
    big = _conv([("a", LONG), ("b", LONG), ("c", LONG)])
    out = ctx.prepare(big, None)
    assert ctx.n_clears == 1 and ctx.n_cleared_msgs == 2 and count(out, None) < count(big, None)
    st = ctx.stats()
    # the recorded length is what is really sent (after clearing); the length before clearing is in clear_log
    assert st["n_calls"] == 2 and st["max_prompt_tokens"] == count(out, None) and st["trigger"] == 800
    assert st["clear_log"] == [{"call": 1, "before": count(big, None), "after": count(out, None), "cleared": 2}]


# ------------------------------- evaluation side: solve_once -------------------------------


class FakeEnv:
    """The smallest environment gate_harden.solve_once can run on: one read tool `get` that returns 300 characters."""

    def __init__(self):
        self._apps = True
        self._specs = [SimpleNamespace(name="get", description="read", parameters={"type": "object", "properties": {}})]

    def reset(self, task_id):
        pass

    def _snapshot(self):
        return 0

    def call_tool(self, name, args):
        return SimpleNamespace(output=LONG, error=False)

    def verify(self, answer):
        return SimpleNamespace(success=answer == "done", details={"progress": 1.0, "milestones": {}})


class FakeLLM:
    base_url = "http://127.0.0.1:9/v1"   # no /tokenize -> counting falls back to a rough estimate
    model = "fake"
    extra_body = {}

    def __init__(self, n_calls=4):
        self.n = n_calls
        self.seen: list[list[dict]] = []

    def chat_full(self, msgs, **kw):
        self.seen.append(json.loads(json.dumps(msgs)))
        i = len(self.seen)
        if i <= self.n:
            return {"role": "assistant", "content": f"look {i}",
                    "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "get", "arguments": "{}"}}]}
        return {"role": "assistant", "content": "done"}


TASK = {"task_id": "fake/1", "system_prompt": "sys", "instruction": "read it four times"}


def test_solve_once_off_is_unchanged_and_on_clears():
    from pa_envs.gates.gate_harden import solve_once

    a, la = solve_once(FakeEnv(), TASK, (l1 := FakeLLM()), max_steps=10), l1
    b = solve_once(FakeEnv(), TASK, (l2 := FakeLLM()), max_steps=10, ctx_policy=cm.CtxPolicy())
    assert a == b and "ctx" not in a and la.seen == l2.seen        # off: same return value, same conversations sent
    assert all(not cm.is_cleared(m.get("content") or "") for m in la.seen[-1])
    on = cm.CtxPolicy(mode="clear_tool", trigger_tokens=300, keep_recent=1, min_chars=200)
    c = solve_once(FakeEnv(), TASK, (l3 := FakeLLM()), max_steps=10, ctx_policy=on)
    assert c["success"] and c["calls"] == a["calls"] and c["ctx"]["n_clears"] >= 1
    last = [m["content"] for m in l3.seen[-1] if m["role"] == "tool"]
    assert last[-1] == LONG and all(x == cm.placeholder("get", 300) for x in last[:-1])


# ------------------------------- training side: pa_rollout -------------------------------


class IdScript:
    """Fake generation: emits `turns` in order; records the token ids fed in at every turn and the messages every
    render_feedback call receives."""

    def __init__(self, turns):
        self.turns = list(turns)
        self.i = 0
        self.prompts: list[list[int]] = []
        self.feedback: list[list[dict]] = []

    def hooks(self) -> RolloutHooks:
        async def render_prompt(messages, tools):
            names = [t["function"]["name"] for t in tools] if tools else []
            return TOK.encode(f"[SYS+USER]{messages}[TOOLS]{names}<|assistant|>")

        async def render_feedback(tool_msgs):
            self.feedback.append([dict(m) for m in tool_msgs])
            return TOK.encode("".join(f"<tool_response>{m['content']}</tool_response>" for m in tool_msgs) + "<|assistant|>")

        async def generate(prompt_ids, max_tokens):
            self.prompts.append(list(prompt_ids))
            text = self.turns[min(self.i, len(self.turns) - 1)]
            self.i += 1
            ids = TOK.encode(text)[:max_tokens]
            return GenOutput(ids, [-0.5] * len(ids))

        async def parse(token_ids, tools):
            return [ToolCall(n, a) for n, a in simple_qwen_xml_parse(TOK.decode(token_ids))]

        return RolloutHooks(render_prompt, render_feedback, generate, parse, TOK.decode)


def _turns():
    return [tool_call_text("set", key="note", value=LONG)] + [tool_call_text("get", key="note")] * 5 + ["Done."]


def _run(pool, script, **cfg_kw):
    cfg = PAMixConfig.load(cfg_kw)
    return asyncio.run(run_episode(cfg=cfg, pool=pool, task_id="toy_kv/2", hooks=script.hooks(), prompt_length=100_000,
                                   response_length=100_000, executor=EXEC,
                                   fallback_messages=[{"role": "user", "content": "placeholder"}]))


def _pool(server):
    return EnvPool("x", [server.url], timeout=10.0, cooldown_s=60.0)


def _check_window(res, script):
    """The emitted window: at the start of every span of model tokens, prompt + response[:pos] must be exactly the ids
    fed to generate in that turn."""
    full = res.prompt_ids + res.response_ids
    m = res.response_mask
    starts = [i for i in range(len(m)) if m[i] == 1 and (i == 0 or m[i - 1] == 0)]
    seen = {tuple(p) for p in script.prompts}
    assert starts, "the emitted window has no model tokens"
    for st in starts:
        assert tuple(full[: len(res.prompt_ids) + st]) in seen
    assert len(res.response_logprobs) == len(res.response_ids)


def test_rollout_off_equals_default(toy_server):
    a = _run(_pool(toy_server), s1 := IdScript(_turns()))
    b = _run(_pool(toy_server), s2 := IdScript(_turns()), ctx_mode="off", ctx_keep_recent=1)
    assert (a.prompt_ids, a.response_ids, a.response_mask, a.response_logprobs) == \
        (b.prompt_ids, b.response_ids, b.response_mask, b.response_logprobs)
    assert s1.prompts == s2.prompts and a.stats.ctx_windows == [] and a.stats.ctx_emitted == -1
    _check_window(a, s1)


@pytest.mark.parametrize("emit", ["first", "last"])
def test_rollout_clear_windows_consistent(toy_server, emit):
    base = _run(_pool(toy_server), s0 := IdScript(_turns()))
    trig = len(s0.prompts[3])            # triggers before the 4th generation (three 300-character results so far)
    res = _run(_pool(toy_server), s := IdScript(_turns()), ctx_mode="clear_tool", ctx_trigger_tokens=trig,
               ctx_keep_recent=1, ctx_min_chars=200, ctx_emit=emit)
    st = res.stats
    assert st.ctx_clears >= 1 and len(st.ctx_windows) == st.ctx_clears + 1
    assert st.reward == base.stats.reward and st.tool_calls == base.stats.tool_calls   # the environment side is unchanged
    assert st.ctx_emitted == (0 if emit == "first" else len(st.ctx_windows) - 1)
    _check_window(res, s)
    # in the context fed to the model after clearing: old get results are placeholders, the most recent one is intact
    after = TOK.decode(s.prompts[3])
    assert cm.placeholder("get", 300) in after and after.count(LONG) >= 1
    assert len(s.prompts[3]) < trig
    if emit == "first":
        assert res.prompt_ids == base.prompt_ids and cm.placeholder("get", 300) not in TOK.decode(res.response_ids)
    else:
        assert cm.placeholder("get", 300) in TOK.decode(res.prompt_ids)


def test_rollout_and_eval_clear_the_same_items(toy_server):
    """Same conversation: the tool results re-rendered on the training side == the result of clear_messages on the
    evaluation side."""
    s0 = IdScript(_turns())
    _run(_pool(toy_server), s0)
    s = IdScript(_turns())
    pol = dict(ctx_mode="clear_tool", ctx_trigger_tokens=len(s0.prompts[4]), ctx_keep_recent=1, ctx_min_chars=200)
    _run(_pool(toy_server), s, **pol)
    n_first = 4                          # 4 feedback pieces appended before the trigger (ok of set + three 300-char gets)
    first = [fb[0] for fb in s.feedback[:n_first]]
    rerendered = [fb[0]["content"] for fb in s.feedback[n_first:] if cm.is_cleared(fb[0]["content"])]
    names = ["set", "get", "get", "get"]
    msgs = _conv([(n, f["content"]) for n, f in zip(names, first)])
    new, k, _ = cm.clear_messages(msgs, PAMixConfig.load(pol).ctx_policy())
    eval_cleared = [m["content"] for m in new if m["role"] == "tool" and cm.is_cleared(m["content"])]
    assert k == 2 and len(eval_cleared) == 2 and rerendered[:k] == eval_cleared


def test_rollout_last_window_must_fit_prompt_length(toy_server):
    """emit=last, but the prompt of the last window exceeds rollout.prompt_length (verl would truncate it on the left):
    fall back to the window that fits."""
    s0 = IdScript(_turns())
    _run(_pool(toy_server), s0)
    trig = len(s0.prompts[3])
    cfg = PAMixConfig.load(dict(ctx_mode="clear_tool", ctx_trigger_tokens=trig, ctx_keep_recent=1, ctx_min_chars=200,
                                ctx_emit="last"))
    s = IdScript(_turns())
    res = asyncio.run(run_episode(cfg=cfg, pool=_pool(toy_server), task_id="toy_kv/2", hooks=s.hooks(),
                                  prompt_length=len(s0.prompts[0]) + 1, response_length=100_000, executor=EXEC,
                                  fallback_messages=[{"role": "user", "content": "placeholder"}]))
    assert res.stats.ctx_clears >= 1 and res.stats.ctx_emitted == 0 and len(res.prompt_ids) <= len(s0.prompts[0])
    _check_window(res, s)
