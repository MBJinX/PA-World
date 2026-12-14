"""The segmented-task path of run_episode: a fake pool / fake session + fake character-level generation, no server.

Covered: after the model answers one segment the next one starts (render_user, mask 0); a forced advance to the next
segment when the reserve is used up (the tool result and the utterance of the next segment are appended together); a
feedback task with three segments; the shared turn budget; over_ctx; an error when render_user is missing; nothing is
declared when cfg.segments=False; a non-segmented task never touches segment; the three new keys of pa_reward and the
seg/* metrics of compute_env_metrics (for non-segmented samples the new keys are 0 and the old keys are unchanged,
value for value).
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from conftest import CharTokenizer, simple_qwen_xml_parse, tool_call_text
from pa_mix.pa_common import EpisodeStats, PAMixConfig, ToolCall
from pa_mix.pa_reward import REWARD_EXTRA_KEYS, build_reward, compute_env_metrics
from pa_mix.pa_rollout import GenOutput, RolloutHooks, run_episode

EXEC = ThreadPoolExecutor(max_workers=4)
TOK = CharTokenizer()


class FakeHandle:
    def __init__(self, turns: list[str] | None, fail_segs=None):
        self.base = "fake://0"
        self.turns = turns
        self.calls: list[tuple[str, dict]] = []
        self.seg_calls: list[int] = []
        self.verified_with = "<unset>"
        self.closed = False
        self.fail_segs = fail_segs or []
        obs = {"task": {"task_id": "t", "instruction": turns[0] if turns else "do it", "meta": {}},
               "tools": [{"name": "set", "description": "set a key",
                          "parameters": {"type": "object", "properties": {"key": {"type": "string"}}}}]}
        if turns is not None and len(turns) > 1:
            obs["segments"] = {"n_segments": 2, "n_turns": len(turns), "index": 0,
                               "kinds": ["request"] + ["segment"] * (len(turns) - 1)}
        self.observation = obs

    def segment(self, index):
        assert index == len(self.seg_calls) + 1, (index, self.seg_calls)
        self.seg_calls.append(index)
        return {"index": index, "kind": "segment", "instruction": self.turns[index], "advance_s": 0.0}

    def call(self, name, args):
        self.calls.append((name, args))
        return {"output": "ok", "error": False}

    def verify(self, answer):
        self.verified_with = answer
        reached = self.turns is None or len(self.seg_calls) == len(self.turns) - 1
        fail = list(self.fail_segs) + ([] if reached else [2])
        return {"reward": float(not fail), "success": not fail,
                "details": {"fail_segs": sorted(set(fail)), "segments": {"reached_all": reached}}}

    def close(self):
        self.closed = True


class FakePool:
    env = "are_evolve"

    def __init__(self, handle):
        self.handle = handle
        self.open_kw = None

    def open(self, task_id, tries, **kw):
        self.open_kw = kw
        return self.handle


class Script:
    def __init__(self, turns, with_user=True):
        self.turns, self.i, self.with_user = list(turns), 0, with_user
        self.users: list[str] = []
        self.feedback: list[list[dict]] = []

    def hooks(self) -> RolloutHooks:
        async def render_prompt(messages, tools):
            return TOK.encode(f"[P]{messages[-1]['content']}<|assistant|>")

        async def render_feedback(msgs):
            self.feedback.append(msgs)
            return TOK.encode("".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in msgs) + "<|assistant|>")

        async def render_user(text):
            self.users.append(text)
            return TOK.encode(f"<user>{text}</user><|assistant|>")

        async def generate(ids, max_tokens):
            text = self.turns[min(self.i, len(self.turns) - 1)]
            self.i += 1
            out = TOK.encode(text)[:max_tokens]
            return GenOutput(out, [-0.5] * len(out))

        async def parse(ids, tools):
            return [ToolCall(n, a) for n, a in simple_qwen_xml_parse(TOK.decode(ids))]

        return RolloutHooks(render_prompt, render_feedback, generate, parse, TOK.decode,
                            render_user if self.with_user else None)


def run(handle, script, response_length=100_000, **cfg_kw):
    pool = FakePool(handle)
    res = asyncio.run(run_episode(
        cfg=PAMixConfig.load(cfg_kw), pool=pool, task_id="t", hooks=script.hooks(), prompt_length=100_000,
        response_length=response_length, executor=EXEC, fallback_messages=[{"role": "user", "content": "x"}]))
    return res, pool


def model_text(res):
    return TOK.decode([t for t, m in zip(res.response_ids, res.response_mask) if m == 1])


def env_text(res):
    return TOK.decode([t for t, m in zip(res.response_ids, res.response_mask) if m == 0])


SET = tool_call_text("set", key="a")


def test_answer_then_next_turn():
    h = FakeHandle(["first part", "second part"])
    s = Script([SET, "done one", SET, "done two"])
    res, pool = run(h, s)
    st = res.stats
    assert pool.open_kw == {"segments": True}
    assert "[P]first part" in TOK.decode(res.prompt_ids) and "second part" not in TOK.decode(res.prompt_ids)
    assert h.seg_calls == [1] and s.users == ["second part"]
    assert (st.segments, st.seg_turns, st.segments_done, st.seg_forced) == (2, 2, 2, 0)
    assert st.seg_log == [{"index": 1, "kind": "segment", "assistant_turn": 2, "forced": False, "advance_s": 0.0}]
    assert st.stop_reason == "answered" and h.verified_with == "done two" and st.reward == 1.0
    assert st.user_turns == 3            # two tool feedbacks + one utterance of the next segment
    assert model_text(res) == SET + "done one" + SET + "done two"
    assert "<user>second part</user>" in env_text(res)   # the utterance of the next segment has mask 0
    assert len(h.calls) == 2 and h.closed and st.seg_fail == []


def test_forced_advance_when_budget_runs_out():
    """Keeps calling tools without wrapping up: when remaining turns ≤ reserve × remaining segments, the utterance of
    the next segment follows the tool result directly."""
    h = FakeHandle(["first part", "second part"])
    s = Script([SET] * 5 + ["all done"])
    res, _ = run(h, s, max_turns=8, seg_reserve_turns=3)
    st = res.stats
    assert h.seg_calls == [1] and st.seg_forced == 1 and st.seg_log[0]["forced"] and st.seg_log[0]["assistant_turn"] == 5
    fb = s.feedback[4]
    assert [m["role"] for m in fb] == ["tool", "user"] and fb[-1]["content"] == "second part"
    assert s.users == []                  # a forced advance goes through render_feedback, not render_user
    assert st.stop_reason == "answered" and st.reward == 1.0 and h.verified_with == "all done"
    assert st.user_turns == 6             # 5 tool feedbacks + 1 next segment (appended together with the 5th feedback)


def test_feedback_three_turns_and_shared_budget():
    h = FakeHandle(["req", "you forgot X", "(One week later) more"])
    s = Script(["ok1", "ok2", "ok3"])
    res, _ = run(h, s, max_turns=10)
    st = res.stats
    assert h.seg_calls == [1, 2] and s.users == ["you forgot X", "(One week later) more"]
    assert (st.seg_turns, st.segments_done, st.assistant_turns) == (3, 3, 3)
    assert h.verified_with == "ok3" and st.reward == 1.0
    # the total turn budget is shared: with only 2 turns, the episode must stop after the answer of turn 2 although one
    # user segment is left
    h = FakeHandle(["req", "fb", "more"])
    res, _ = run(h, Script(["ok1", "ok2", "ok3"]), max_turns=2)
    assert res.stats.stop_reason == "max_turns" and h.seg_calls == [1] and res.stats.reward == 0.0
    assert res.stats.seg_fail == [2] and h.verified_with == "ok2"


def test_over_ctx_on_user_turn():
    h = FakeHandle(["first part", "x" * 500])
    res, _ = run(h, Script(["done one", "done two"]), response_length=300, per_turn_tokens=64)
    assert res.stats.stop_reason == "over_ctx" and res.stats.segments_done == 2 and h.closed
    assert res.stats.verified and h.verified_with is None      # next utterance does not fit: verify as usual, answer None
    assert "x" * 500 not in TOK.decode(res.response_ids)


def test_missing_render_user_is_error():
    with pytest.raises(RuntimeError, match="render_user"):
        run(FakeHandle(["a", "b"]), Script(["x"], with_user=False))


def test_non_segmented_unchanged():
    h = FakeHandle(None)
    s = Script([SET, "done"])
    res, pool = run(h, s)
    st = res.stats
    assert pool.open_kw == {"segments": True} and h.seg_calls == [] and s.users == []
    assert (st.segments, st.seg_turns, st.segments_done, st.seg_forced, st.seg_fail, st.seg_log) == (0, 0, 0, 0, [], [])
    assert st.user_turns == 1 and st.reward == 1.0
    _, pool = run(FakeHandle(None), Script(["done"]), segments=False)
    assert pool.open_kw == {}            # when off, open is called the same way as before the feature


def test_segments_off_flattens():
    """cfg.segments=False: segments are not declared and the server gives the flattened single instruction as before
    (so the observation of the fake session here has no segments either)."""
    h = FakeHandle(["only"])
    res, pool = run(h, Script(["done"]), segments=False)
    assert pool.open_kw == {} and res.stats.segments == 0 and res.stats.reward == 1.0


# ------------------------------- reward / metrics -------------------------------

def _stats(seg: bool, ok: bool, fail=(), done=2, turns=2):
    s = EpisodeStats(env="are_evolve", task_id="t", verified=True, reward=float(ok), success=ok, stop_reason="answered",
                     assistant_turns=3)
    if seg:
        s.segments, s.seg_turns, s.segments_done, s.seg_fail = 2, turns, done, list(fail)
    return s


def test_reward_keys():
    from pa_mix.pa_reward import SEG_KEYS

    assert SEG_KEYS == ("pa_segmented", "pa_seg_fail_first", "pa_seg_reached_last")
    i = REWARD_EXTRA_KEYS.index(SEG_KEYS[0])
    assert REWARD_EXTRA_KEYS[i:i + 3] == SEG_KEYS   # three contiguous keys (pa_repeat_err follows them, so not "at the end")
    r0, ex0, _, _ = build_reward(_stats(False, True))
    assert (ex0["pa_segmented"], ex0["pa_seg_fail_first"], ex0["pa_seg_reached_last"]) == (0.0, 0.0, 0.0)
    _, ex, _, _ = build_reward(_stats(True, False, fail=[2, 1]))
    assert (ex["pa_segmented"], ex["pa_seg_fail_first"], ex["pa_seg_reached_last"]) == (1.0, 1.0, 1.0)
    _, ex, _, _ = build_reward(_stats(True, False, fail=[2], done=1))
    assert (ex["pa_seg_fail_first"], ex["pa_seg_reached_last"]) == (2.0, 0.0)
    # old keys: the segment fields do not affect the other keys
    r1, ex1, _, _ = build_reward(_stats(True, True))
    rest = [k for k in REWARD_EXTRA_KEYS if k not in SEG_KEYS]
    assert r1 == r0 and {k: ex1[k] for k in rest} == {k: ex0[k] for k in rest}


def test_env_metrics_seg():
    rows = [_stats(False, True), _stats(True, True), _stats(True, False, fail=[1]), _stats(True, False, fail=[2], done=1)]
    nt = {k: [] for k in REWARD_EXTRA_KEYS}
    nt["pa_env"] = []
    for s in rows:
        _, ex, f, _ = build_reward(s)
        for k in REWARD_EXTRA_KEYS:
            nt[k].append(ex[k])
        nt["pa_env"].append(f["pa_env"])
    m = compute_env_metrics({k: np.array(v, dtype=object if k == "pa_env" else None) for k, v in nt.items()})
    p = "pa_env/are_evolve/seg"
    assert m[f"{p}/frac"] == 0.75 and m[f"{p}/n"] == 3.0
    assert m[f"{p}/success_rate"] == pytest.approx(1 / 3)
    assert m[f"{p}/fail_seg1_rate"] == pytest.approx(1 / 3) and m[f"{p}/fail_later_rate"] == pytest.approx(1 / 3)
    assert m[f"{p}/reached_last_rate"] == pytest.approx(2 / 3)
    # no segmented sample: the seg/* metrics are not produced
    nt1 = {k: np.array(v[:1], dtype=object if k == "pa_env" else None) for k, v in nt.items()}
    assert not [k for k in compute_env_metrics(nt1) if "/seg/" in k]
