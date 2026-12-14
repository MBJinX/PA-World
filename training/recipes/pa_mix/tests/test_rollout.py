"""Tests of the multi-turn episode loop (pa_rollout.run_episode) against real toy_kv / fault-injection servers.

The generation function is fake: it emits preset texts turn by turn from a script (character-level tokens); tool calls
are parsed with a minimal Qwen3.5 XML parser.
Covered: the multi-turn loop, tool parsing, verify, close, parse failure, unknown tool, tool error, the turn limit,
the context budget, an over-long prompt, the three places of environment-side failure (open / call / verify), routing
around a dead address, a server dying mid-episode, and close still being called when an exception on the training
side propagates.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor

import pytest

from conftest import CharTokenizer, simple_qwen_xml_parse, tool_call_text
from pa_mix.pa_common import PARSE_ERROR_MSG, EnvPool, PAMixConfig, ToolCall
from pa_mix.pa_rollout import GenOutput, RolloutHooks, run_episode

EXEC = ThreadPoolExecutor(max_workers=8)
TOK = CharTokenizer()


class Script:
    """Fake generation: emits the texts in `turns` in order and repeats the last one when they run out. Records the
    prompt seen at every turn."""

    def __init__(self, turns, on_turn=None):
        self.turns = list(turns)
        self.i = 0
        self.seen_prompts: list[str] = []
        self.feedback: list[list[dict]] = []
        self.on_turn = on_turn

    def hooks(self) -> RolloutHooks:
        async def render_prompt(messages, tools):
            names = [t["function"]["name"] for t in tools] if tools else []
            return TOK.encode(f"[SYS+USER]{messages}[TOOLS]{names}<|assistant|>")

        async def render_feedback(tool_msgs):
            self.feedback.append(tool_msgs)
            return TOK.encode("".join(f"<tool_response>{m['content']}</tool_response>" for m in tool_msgs) + "<|assistant|>")

        async def generate(prompt_ids, max_tokens):
            self.seen_prompts.append(TOK.decode(prompt_ids))
            if self.on_turn:
                self.on_turn(self.i)
            text = self.turns[min(self.i, len(self.turns) - 1)]
            self.i += 1
            ids = TOK.encode(text)[:max_tokens]
            return GenOutput(ids, [-0.5] * len(ids))

        async def parse(token_ids, tools):
            return [ToolCall(n, a) for n, a in simple_qwen_xml_parse(TOK.decode(token_ids))]

        return RolloutHooks(render_prompt, render_feedback, generate, parse, TOK.decode)


def run(pool, task_id, script, prompt_length=100_000, response_length=100_000, **cfg_kw):
    cfg = PAMixConfig.load(cfg_kw)
    return asyncio.run(run_episode(
        cfg=cfg, pool=pool, task_id=task_id, hooks=script.hooks(), prompt_length=prompt_length,
        response_length=response_length, executor=EXEC, fallback_messages=[{"role": "user", "content": "placeholder"}],
    ))


def pool_of(*servers, cooldown=60.0, timeout=10.0):
    urls = [s if isinstance(s, str) else s.url for s in servers]
    return EnvPool("x", urls, timeout=timeout, cooldown_s=cooldown)


def check_mask_alignment(res):
    """The tokens with mask=1, concatenated, must be exactly the model output; the lengths agree; logprobs are aligned
    with the mask."""
    assert len(res.response_ids) == len(res.response_mask)
    if res.response_logprobs is not None:
        assert len(res.response_logprobs) == len(res.response_ids)
        for m, lp in zip(res.response_mask, res.response_logprobs):
            assert (lp == -0.5) if m == 1 else (lp == 0.0)


# ------------------------------- normal path -------------------------------


def test_set_task_success_and_closed(toy_server):
    s = Script([tool_call_text("set", key="color", value="blue"), "Done, color is blue."])
    res = run(pool_of(toy_server), "toy_kv/0", s)
    st = res.stats
    assert st.stop_reason == "answered" and st.verified and st.reward == 1.0 and st.success
    assert st.assistant_turns == 2 and st.user_turns == 1 and st.tool_calls == 1 and st.tool_errors == 0
    assert st.final_answer == "Done, color is blue." and not st.invalid
    assert toy_server.sessions() == 0  # always closed
    check_mask_alignment(res)
    model_text = TOK.decode([t for t, m in zip(res.response_ids, res.response_mask) if m == 1])
    assert model_text == s.turns[0] + s.turns[1]
    tool_text = TOK.decode([t for t, m in zip(res.response_ids, res.response_mask) if m == 0])
    assert "<tool_response>ok</tool_response>" in tool_text
    # the prompt holds the system prompt, the task instruction and the tool names
    p = TOK.decode(res.prompt_ids)
    assert "Set color to blue" in p and "'get', 'set'" in p


def test_answer_task_uses_final_answer(toy_server):
    s = Script([tool_call_text("get", key="color"), "<think>\nok\n</think>\n\nIt is red."])
    res = run(pool_of(toy_server), "toy_kv/1", s)
    assert res.stats.reward == 1.0 and res.stats.final_answer == "It is red."
    assert s.feedback[0][0]["content"] == "red"
    s2 = Script(["It is green."])
    res2 = run(pool_of(toy_server), "toy_kv/1", s2)
    assert res2.stats.reward == 0.0 and not res2.stats.invalid and res2.stats.assistant_turns == 1
    assert toy_server.sessions() == 0


def test_parallel_calls_and_cap(toy_server):
    two = tool_call_text("set", key="color", value="blue") + "\n" + tool_call_text("get", key="color")
    s = Script([two, "done"])
    res = run(pool_of(toy_server), "toy_kv/0", s)
    assert res.stats.tool_calls == 2 and [m["content"] for m in s.feedback[0]] == ["ok", "blue"]
    s = Script([two, "done"])
    res = run(pool_of(toy_server), "toy_kv/0", s, max_parallel_calls=1)
    assert res.stats.tool_calls == 1 and res.stats.tool_errors == 1 and "skipped" in s.feedback[0][1]["content"]


# ------------------------------- failures on the agent side (valid samples) -------------------------------


def test_parse_error_feedback_and_continue(toy_server):
    bad = "<tool_call>\n<function=set>\n<parameter=key>\ncolor\n</parameter>\n"  # not closed
    s = Script([bad, tool_call_text("set", key="color", value="blue"), "done"])
    res = run(pool_of(toy_server), "toy_kv/0", s)
    st = res.stats
    assert st.parse_errors == 1 and st.reward == 1.0 and st.assistant_turns == 3 and not st.invalid
    assert s.feedback[0] == [{"role": "tool", "content": PARSE_ERROR_MSG}]


def test_unknown_tool_and_bad_args(toy_server):
    s = Script([tool_call_text("delete_all"), "give up"])
    res = run(pool_of(toy_server), "toy_kv/0", s)
    assert res.stats.unknown_tool_calls == 1 and res.stats.tool_errors == 1 and res.stats.reward == 0.0
    assert "unknown tool 'delete_all'" in s.feedback[0][0]["content"] and not res.stats.invalid


def test_tool_error_result_is_agent_failure(fault_server):
    s = Script([tool_call_text("ping", n=3), "done"])
    res = run(pool_of(fault_server), "fault/tool_error", s)
    assert res.stats.tool_errors == 1 and not res.stats.invalid and res.stats.verified and res.stats.reward == 0.0
    assert s.feedback[0][0]["content"] == "ping failed: bad n"


def test_max_turns_still_verifies(toy_server):
    s = Script([tool_call_text("get", key="color")])  # calls a tool forever
    res = run(pool_of(toy_server), "toy_kv/0", s, max_turns=3)
    st = res.stats
    assert st.stop_reason == "max_turns" and st.assistant_turns == 3 and st.verified and st.final_answer is None
    assert st.user_turns == 2  # no feedback is appended after the last turn
    assert res.response_mask[-1] == 1  # ends with a model token, so the reward sits on a model token
    assert toy_server.sessions() == 0


def test_over_ctx_budget(toy_server):
    s = Script([tool_call_text("get", key="color")])
    res = run(pool_of(toy_server), "toy_kv/0", s, ctx_budget=600, per_turn_tokens=50, max_turns=50)
    assert res.stats.stop_reason == "over_ctx" and res.stats.verified
    assert len(res.prompt_ids) + len(res.response_ids) + 50 <= 600 + 200  # ends within budget (last feedback not appended)


def test_truncated_turn_counted(toy_server):
    s = Script(["x" * 100])
    res = run(pool_of(toy_server), "toy_kv/1", s, per_turn_tokens=10)
    assert res.stats.truncated_turns == 1 and res.stats.stop_reason == "answered"


def test_response_length_budget(toy_server):
    s = Script([tool_call_text("get", key="color")])
    res = run(pool_of(toy_server), "toy_kv/0", s, response_length=300, per_turn_tokens=60)
    assert res.stats.stop_reason == "over_ctx" and len(res.response_mask) + 60 < 300 + 60


# ------------------------------- invalid samples -------------------------------


def test_prompt_overflow_is_invalid_and_closed(toy_server):
    s = Script(["unused"])
    res = run(pool_of(toy_server), "toy_kv/0", s, prompt_length=10)
    assert res.stats.invalid_reason == "prompt_overflow" and s.i == 0 and res.response_ids == []
    assert toy_server.sessions() == 0


def test_needs_llm_judge_masked(fault_server):
    s = Script([tool_call_text("ping"), "done"])
    res = run(pool_of(fault_server), "fault/judge", s)
    assert res.stats.verified and res.stats.invalid_reason == "needs_llm_judge"
    res = run(pool_of(fault_server), "fault/judge", Script([tool_call_text("ping"), "done"]), mask_llm_judge=False)
    assert not res.stats.invalid


def test_open_failure_masked_placeholder(fault_server):
    s = Script(["unused"])
    res = run(pool_of(fault_server), "fault/reset_crash", s, open_tries=2)
    st = res.stats
    assert st.invalid_reason == "infra_open" and st.infra_error and st.stop_reason == "infra"
    assert TOK.decode(res.prompt_ids).find("placeholder") >= 0 and res.response_ids == [] and s.i == 0
    assert "injected reset crash" in st.infra_errors[0]
    with pytest.raises(Exception):
        run(pool_of(fault_server), "fault/reset_crash", Script(["x"]), open_tries=1, open_fail_mode="raise")


def test_call_crash_is_infra_and_closed(fault_server):
    s = Script([tool_call_text("ping"), "done"])
    res = run(pool_of(fault_server), "fault/call_crash", s)
    st = res.stats
    assert st.invalid_reason == "infra_call" and not st.verified and "500" in st.infra_errors[0]
    assert fault_server.sessions() == 0


def test_verify_crash_is_infra(fault_server):
    res = run(pool_of(fault_server), "fault/verify_crash", Script([tool_call_text("ping"), "done"]))
    assert res.stats.invalid_reason == "infra_verify" and res.stats.assistant_turns == 2
    assert fault_server.sessions() == 0


def test_dead_base_is_routed_around(toy_server):
    dead = "http://127.0.0.1:1"  # nobody listens there
    pool = pool_of(dead, toy_server)
    for _ in range(20):  # ties in the in-use count are random; missing the dead address 20 times has chance 2^-20
        res = asyncio.run(run_episode(
            cfg=PAMixConfig.load({"open_tries": 2}), pool=pool, task_id="toy_kv/1",
            hooks=Script(["red"]).hooks(), prompt_length=10**6, response_length=10**6, executor=EXEC,
            fallback_messages=[{"role": "user", "content": "p"}]))
        assert not res.stats.invalid and res.stats.base == toy_server.url
    assert pool.bad_until[dead] > 0 and pool.inflight == {dead: 0, toy_server.url: 0}


def test_all_bases_dead_is_infra_open():
    res = run(pool_of("http://127.0.0.1:1", "http://127.0.0.1:2", timeout=2), "toy_kv/0", Script(["x"]), open_tries=2)
    assert res.stats.invalid_reason == "infra_open" and "connection failed" in res.stats.infra_errors[0]


def test_server_dies_mid_episode(make_server):
    srv = make_server("toy_kv")
    pool = pool_of(srv, timeout=3)

    def kill_before_second_turn(i):
        if i == 1:
            srv.stop()

    s = Script([tool_call_text("get", key="color"), tool_call_text("set", key="color", value="blue"), "done"],
               on_turn=kill_before_second_turn)
    res = run(pool, "toy_kv/0", s)
    assert res.stats.invalid_reason == "infra_call" and "connection failed" in res.stats.infra_errors[0]
    assert pool.bad_until[srv.url] > 0 and pool.inflight[srv.url] == 0  # the count is given back after close


def test_trainer_side_exception_propagates_but_closes(toy_server):
    s = Script(["x"])
    hooks = s.hooks()

    async def boom(prompt_ids, max_tokens):
        raise RuntimeError("vllm died")

    hooks.generate = boom
    with pytest.raises(RuntimeError, match="vllm died"):
        asyncio.run(run_episode(
            cfg=PAMixConfig.load(), pool=pool_of(toy_server), task_id="toy_kv/0", hooks=hooks,
            prompt_length=10**6, response_length=10**6, executor=EXEC, fallback_messages=[]))
    assert toy_server.sessions() == 0


def test_concurrent_episodes_two_servers(toy_server, toy_server2):
    pool = pool_of(toy_server, toy_server2)

    async def many():
        cfg = PAMixConfig.load()
        jobs = [run_episode(cfg=cfg, pool=pool, task_id="toy_kv/0",
                            hooks=Script([tool_call_text("set", key="color", value="blue"), "ok"]).hooks(),
                            prompt_length=10**6, response_length=10**6, executor=EXEC, fallback_messages=[])
                for _ in range(16)]
        return await asyncio.gather(*jobs)

    results = asyncio.run(many())
    assert all(r.stats.reward == 1.0 for r in results)
    assert {r.stats.base for r in results} == {toy_server.url, toy_server2.url}
    assert toy_server.sessions() == 0 and toy_server2.sessions() == 0
