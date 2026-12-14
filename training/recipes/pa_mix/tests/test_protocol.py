"""Protocol v3: the training launch and the evaluation episodes share pa_envs/protocol_v3.env.

Covered: how the values file is read; with no protocol selected both sides take the legacy path; the protocol file
read through PAMixConfig gives the same rules as Protocol; the turn_budget rule; the per-task turn budget takes
effect on the training side; on the evaluation side the tool list / system prompt / truncation / verbatim error text /
over_ctx of solve_v3; gate_harden.solve_once is unchanged by default; the tool trimming of the training server calls
the same function.
"""
from __future__ import annotations

import ast
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import CharTokenizer, simple_qwen_xml_parse, tool_call_text
from pa_envs import protocol as P
from pa_mix import pa_common as C
from pa_mix.pa_common import EnvPool, PAMixConfig, ToolCall
from pa_mix.pa_rollout import GenOutput, RolloutHooks, run_episode

EXEC = ThreadPoolExecutor(max_workers=4)
TOK = CharTokenizer()
EVAL_ONLY = {"PA_POOL_TOOLS", "PA_EVAL_WINDOW", "PA_EVAL_TEMPERATURE", "PA_THINKING", "PA_TRAIN_CTX_BUDGET"}
NO_META = None


def _raises(fn, *a, **kw):
    try:
        fn(*a, **kw)
    except ValueError:
        return True
    return False


# ------------------------------- the values file -------------------------------


def test_read_env_file_rules(tmp_path):
    f = tmp_path / "p.env"
    f.write_text("# c\nPA_A=1\n\nPA_B = 'x y'  # tail\n", encoding="utf-8")
    assert P.read_env_file(f) == {"PA_A": "1", "PA_B": "x y"}
    bads = ["PA_A\n", "pa_a=1\n", "X=1\n", "PA_A=1\nPA_A=2\n", "PA_A$(x)=1\n"]
    results = []
    for bad in bads:
        f.write_text(bad, encoding="utf-8")
        results.append(_raises(P.read_env_file, f))
    assert results == [True] * len(bads)


def test_default_is_legacy_everywhere():
    assert P.load_protocol(None) is None
    assert P.load_protocol("") is None
    assert P.load_protocol("legacy") is None
    assert P.protocol_from_env({}) is None
    assert _raises(P.load_protocol, "v9")
    cfg = PAMixConfig.load()
    assert cfg.turns_rule == "fixed"
    assert cfg.turn_budget({"gold_n_actions": 30}) == cfg.max_turns == 50
    assert cfg.ctx_mode == "off" and cfg.max_tool_response_chars == 8000


def test_v3_file_values():
    p = P.load_protocol("v3")
    assert (p.tools, p.tool_chars, p.max_parallel_calls, p.per_turn_tokens) == ("task", 8000, 8, 2048)
    assert (p.turns_rule, p.turns_min, p.turns_per_gold, p.turns_plus, p.max_turns) == ("gold", 30, 2, 10, 40)
    assert (p.ctx_mode, p.ctx_trigger_frac, p.ctx_keep_recent, p.ctx_min_chars, p.ctx_emit) == (
        "clear_tool", 0.75, 5, 200, "first")
    assert (p.eval_window, p.train_ctx_budget, p.eval_temperature, p.thinking) == (65536, 32768, 0.7, "off")
    assert set(p.values) <= set(P._KEYS)


def test_v3_file_read_by_training_config_gives_same_rules(monkeypatch):
    """The launch script exports the PA_* values of the file as they are (except the few evaluation-only ones); the
    rules PAMixConfig reads from them must agree with Protocol."""
    p = P.load_protocol("v3")
    for k, v in p.values.items():
        if k not in EVAL_ONLY:
            monkeypatch.setenv(k, v)
    cfg = PAMixConfig.load()
    assert cfg.max_tool_response_chars == p.tool_chars
    assert cfg.max_parallel_calls == p.max_parallel_calls
    assert cfg.per_turn_tokens == p.per_turn_tokens
    assert cfg.seg_reserve_turns == p.seg_reserve_turns
    assert cfg.ctx_policy() == p.ctx_policy() and cfg.ctx_emit == p.ctx_emit
    metas = [{"gold_n_actions": 5}, {"gold_n_actions": 12}, {"gold_n_actions": 40}, {}, NO_META]
    assert [cfg.turn_budget(m) for m in metas] == [p.turn_budget(m) for m in metas]


def test_turn_budget_rule_and_shared_text():
    tb = P.turn_budget
    assert tb({"gold_n_actions": 5}) == 30
    assert tb({"gold_n_actions": 12}) == 34
    assert tb({"gold_n_actions": 40}) == 90
    assert tb({"meta": {"gold_n_actions": 18}}) == 46
    assert tb({"gold_actions": [{}] * 20}) == 50
    assert tb({}) == 40 and tb(NO_META) == 40
    assert tb({"gold_n_actions": "x"}) == 40 and tb({"gold_n_actions": 0}) == 40
    assert tb({"gold_n_actions": 40}, rule="fixed", fallback=40) == 40
    assert C.truncate_middle("a" * 9000, 8000) == P.truncate_middle("a" * 9000, 8000)
    assert C.DEFAULT_SYSTEM_PROMPT == P.DEFAULT_SYSTEM_PROMPT
    assert C.PARSE_ERROR_MSG == P.PARSE_ERROR_MSG


def test_system_text_matches_training_build_messages():
    obs = {"system_prompt": "  env sys  ", "task": {"instruction": "do it"}}
    msgs = C.build_messages(obs, PAMixConfig.load())
    assert msgs[0]["content"] == P.system_text("  env sys  ")
    assert msgs[1]["content"] == "do it"
    msgs2 = C.build_messages({"task": {"instruction": "x"}}, PAMixConfig.load())
    assert msgs2[0]["content"] == P.system_text("")


def test_openai_function_matches_training():
    spec = {"name": "A__b", "description": "d" * 900, "parameters": {"properties": {"x": {"type": "string"}}}}
    want = C.tool_spec_to_openai(spec)["function"]
    assert want == P.openai_function(spec["name"], spec["description"], spec["parameters"])


def test_task_tool_names_rule():
    names = [f"{a}__t{i}" for a in ("Calendar", "Emails", "Shopping", "Bank", "Files") for i in range(3)]
    task = {"gold_actions": [{"name": "Shopping__t1"}], "meta": {}}
    got = P.task_tool_names(names, task)
    assert {n.split("__")[0] for n in got} == {"Calendar", "Emails", "Files", "Shopping"}
    assert got == [n for n in names if n in set(got)]
    task2 = {"gold_actions": [], "meta": {"segmented": {"apps": ["Bank"]}}}
    assert "Bank__t2" in P.task_tool_names(names, task2)


# ------------------------------- training side: per-task turn budget -------------------------------


class Loop:
    """Fake generation: keeps calling get until the turn limit stops it."""

    def __init__(self):
        self.n = 0

    async def render_prompt(self, messages, tools):
        return TOK.encode(f"[{messages}]<|a|>")

    async def render_feedback(self, tool_msgs):
        return TOK.encode("".join(f"<r>{m['content']}</r>" for m in tool_msgs) + "<|a|>")

    async def generate(self, prompt_ids, max_tokens):
        self.n += 1
        ids = TOK.encode(tool_call_text("get", key="color"))
        return GenOutput(ids, [-0.1] * len(ids))

    async def parse(self, token_ids, tools):
        return [ToolCall(n, a) for n, a in simple_qwen_xml_parse(TOK.decode(token_ids))]

    def hooks(self) -> RolloutHooks:
        return RolloutHooks(self.render_prompt, self.render_feedback, self.generate, self.parse, TOK.decode)


def _run(server, **cfg_kw):
    cfg = PAMixConfig.load(cfg_kw)
    s = Loop()
    pool = EnvPool("toy_kv", [server.url], timeout=10.0, cooldown_s=60.0)
    coro = run_episode(cfg=cfg, pool=pool, task_id="toy_kv/0", hooks=s.hooks(), prompt_length=1_000_000,
         response_length=1_000_000, executor=EXEC,
  fallback_messages=[{"role": "user", "content": "x"}])
    return asyncio.run(coro), s


def test_rollout_turn_budget_default_and_gold(toy_server):
    a, sa = _run(toy_server, max_turns=7, ctx_budget=1_000_000)
    b, sb = _run(toy_server, max_turns=7, ctx_budget=1_000_000, turns_rule="fixed", turns_min=3)
    assert sa.n == sb.n == 7 and a.stats.stop_reason == "max_turns" and a.stats.turn_budget == 0
    assert (a.prompt_ids, a.response_ids, a.response_mask) == (b.prompt_ids, b.response_ids, b.response_mask)
    c, sc = _run(toy_server, max_turns=7, ctx_budget=1_000_000, turns_rule="gold", turns_min=3)
    assert sc.n == 7 and c.stats.turn_budget == 7   # toy_kv tasks have no gold_n_actions -> falls back to max_turns


_ORIG_OPEN = EnvPool.open


def _open_with_gold_meta(self, *a, **kw):
    h = _ORIG_OPEN(self, *a, **kw)
    task = h.observation.setdefault("task", {})
    task.setdefault("meta", {})["gold_n_actions"] = 2
    return h


def test_rollout_turn_budget_reads_meta(toy_server, monkeypatch):
    """When observation.task.meta carries gold_n_actions the budget is per task: max(3, 2×2+1) = 5 turns."""
    monkeypatch.setattr(EnvPool, "open", _open_with_gold_meta)
    r, s = _run(toy_server, max_turns=40, ctx_budget=1_000_000, turns_rule="gold", turns_min=3,
         turns_per_gold=2, turns_plus=1)
    assert s.n == 5 and r.stats.turn_budget == 5 and r.stats.stop_reason == "max_turns"


def test_config_rejects_bad_turns():
    bads = [{"turns_rule": "x"}, {"turns_min": 0}, {"turns_per_gold": -1}]
    assert [_raises(PAMixConfig.load, kw) for kw in bads] == [True, True, True]


# ------------------------------- evaluation side: solve_v3 -------------------------------

LONG = "y" * 9000


def _spec(n):
    return SimpleNamespace(name=n, description=f"desc {n}", parameters={"type": "object", "properties": {}})


class FakeEnv:
    """The smallest environment solve_v3 can run on: Emails__get (returns 9000 characters), Bank__pay (a write),
    Shopping__x (not needed by the task)."""

    def __init__(self):
        self._apps = True
        self._specs = [_spec("Emails__get"), _spec("Bank__pay"), _spec("Shopping__x")]
        self.state = 0

    def reset(self, task_id):
        self.state = 0

    def _snapshot(self):
        return self.state

    def call_tool(self, name, args):
        if name == "Bank__pay":
            self.state += 1
            return SimpleNamespace(output="paid", error=False)
        return SimpleNamespace(output=LONG, error=False)

    def verify(self, answer):
        ok = self.state == 1 and answer == "done"
        return SimpleNamespace(success=ok, details={"progress": 1.0, "milestones": {"paid": self.state == 1}})


class FakeLLM:
    base_url = "http://127.0.0.1:9/v1"
    model = "fake"
    extra_body = {}

    def __init__(self, script):
        self.script = list(script)
        self.seen = []

    def chat_full(self, msgs, **kw):
        rec = {"msgs": json.loads(json.dumps(msgs)), "tools": [t["name"] for t in kw.get("tools") or []],
               "max_tokens": kw.get("max_tokens"), "temperature": kw.get("temperature")}
        self.seen.append(rec)
        step = self.script.pop(0) if self.script else {"content": "done"}
        return {"role": "assistant", **step}


class BoomLLM(FakeLLM):
    def chat_full(self, msgs, **kw):
        raise RuntimeError("HTTP 400: This model's maximum context length is 65536 tokens")


def _tc(i, name, args="{}"):
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": args}}


def _tools_in(seen_rec):
    return [m["content"] for m in seen_rec["msgs"] if m["role"] == "tool"]


TASK = {"task_id": "fake/1", "system_prompt": "env sys", "instruction": "pay",
        "gold_actions": [{"name": "Bank__pay"}], "meta": {"gold_n_actions": 1}}


def test_solve_v3_tools_prompt_truncation_errors():
    proto = P.load_protocol("v3")
    step1 = {"content": "", "tool_calls": [_tc(1, "Emails__get"), _tc(2, "Nope__z"), _tc(3, "Bank__pay", "[1]")]}
    step2 = {"content": "", "tool_calls": [_tc(i, "Emails__get") for i in range(9)]}
    step3 = {"content": "", "tool_calls": [_tc(10, "Bank__pay")]}
    llm = FakeLLM([step1, step2, step3, {"content": "done"}])
    r = P.solve_v3(FakeEnv(), TASK, llm, proto, counter=lambda m, s: 100)
    assert r["success"] and r["stop_reason"] == "answered"
    assert r["max_turns"] == 30 and r["turns"] == 4
    first = llm.seen[0]
    assert first["tools"] == ["Emails__get", "Bank__pay"]   # Shopping: not a standard app, not used by the task -> trimmed
    assert first["msgs"][0] == {"role": "system", "content": P.system_text("env sys")}
    assert first["max_tokens"] == 2048 and first["temperature"] == 0.7
    tools1 = _tools_in(llm.seen[1])
    assert tools1[0] == P.truncate_middle(LONG, 8000) and len(tools1[0]) < 8100
    assert tools1[1].startswith("Error: unknown tool 'Nope__z'. Available tools: ['Bank__pay', 'Emails__get']")
    assert tools1[2] == "Error: arguments must be a JSON object"
    tools2 = _tools_in(llm.seen[2])
    assert tools2[-1] == "Error: at most 8 tool calls are executed per turn; call 'Emails__get' was skipped."
    assert r["tool_errors"] == 3 and r["unknown_tool_calls"] == 1 and r["n_write_calls"] == 1
    assert r["ctx"]["mode"] == "clear_tool" and r["ctx"]["window"] == 65536


def test_solve_v3_over_ctx_is_failure_not_error():
    proto = P.load_protocol("v3")
    counts = iter([1000, 70000, 70000, 70000])
    llm = FakeLLM([{"content": "", "tool_calls": [_tc(1, "Emails__get")]}])
    r = P.solve_v3(FakeEnv(), TASK, llm, proto, counter=lambda m, s: next(counts))
    assert r["over_ctx"] and r["stop_reason"] == "over_ctx"
    assert not r["success"] and "error" not in r
    assert len(llm.seen) == 1


def test_solve_v3_ctx_error_from_server_is_over_ctx():
    proto = P.load_protocol("v3")
    r = P.solve_v3(FakeEnv(), TASK, BoomLLM([]), proto, counter=lambda m, s: 10)
    assert r["over_ctx"] and not r["success"]


def test_solve_v3_max_turns_by_gold():
    proto = P.load_protocol("v3")
    llm = FakeLLM([{"content": "", "tool_calls": [_tc(i, "Emails__get")]} for i in range(100)])
    r = P.solve_v3(FakeEnv(), TASK, llm, proto, counter=lambda m, s: 10)
    assert r["stop_reason"] == "max_turns" and len(llm.seen) == 30 == r["turns"]


def _fake_counter(llm, window=None):
    return lambda m, s: 10


def test_gate_harden_default_unchanged_and_protocol_routes(monkeypatch):
    import pa_envs.ctx_manage as cm
    from pa_envs.gates.gate_harden import solve_once

    script = [{"content": "", "tool_calls": [_tc(1, "Bank__pay")]}, {"content": "done"}]
    la = FakeLLM(list(script))
    a = solve_once(FakeEnv(), TASK, la, max_steps=10)
    assert "protocol" not in a
    assert la.seen[0]["msgs"][0]["content"].startswith("env sys")   # legacy protocol: the task's own prompt + BLIND_SUFFIX
    assert la.seen[0]["tools"] == ["Emails__get", "Bank__pay", "Shopping__x"]
    monkeypatch.setattr(cm, "VllmTokenCounter", _fake_counter)
    lb = FakeLLM(list(script))
    b = solve_once(FakeEnv(), TASK, lb, max_steps=10, protocol="v3")
    assert b["protocol"] == "v3" and b["success"]
    assert lb.seen[0]["tools"] == ["Emails__get", "Bank__pay"]
    monkeypatch.setenv("PA_PROTOCOL", "v3")
    c = solve_once(FakeEnv(), TASK, FakeLLM(list(script)), max_steps=10)
    assert c["protocol"] == "v3"


def test_pool_server_uses_same_trim():
    """PoolEnv.reset of the training server calls task_tool_names (the call site is checked by reading the source;
    pool_server is not imported because it replaces the registry)."""
    import pa_envs.evolve as E

    src = (Path(E.__file__).parent / "pool_server.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    resets = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "reset"]
    called = {n.func.id for n in ast.walk(resets[0]) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert "task_tool_names" in called
