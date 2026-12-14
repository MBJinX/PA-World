"""The segmented-task path of PAMixAgentLoop with the real Qwen3.5-4B chat template.

The environment is the fake pool / fake session of test_rollout_seg (pa_agent_loop.get_pool is monkeypatched);
generation uses the FakeServerManager of test_agent_loop_verl.
Two things are checked: the utterance of the next segment is rendered as a user block of its own with mask 0; on a
forced advance "tool result + utterance of the next segment" are appended in one go and the template does not fail.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("verl.experimental.agent_loop.agent_loop")

from conftest import tool_call_text  # noqa: E402
from test_agent_loop_verl import make_loop, run_loop, sample_kwargs, tokenizer  # noqa: E402,F401
from test_rollout_seg import FakeHandle, FakePool  # noqa: E402

LEAD = "(a moment later, same conversation) "


def _run(tok, monkeypatch, handle, turns, **kw):
    import pa_mix.pa_agent_loop as AL

    monkeypatch.setenv("PA_ENV_SERVERS", json.dumps({"are_evolve": ["fake://0"]}))
    monkeypatch.setattr(AL, "get_pool", lambda env, servers, cfg: FakePool(handle))
    loop, sm = make_loop(tok, turns, max_turns=kw.pop("max_turns", 10), per_turn_tokens=256, **kw)
    out = run_loop(loop, sample_kwargs("are_evolve", "t"))
    resp = out.response_ids
    mask = out.response_mask
    env_txt = tok.decode([t for t, m in zip(resp, mask) if m == 0])
    model_txt = tok.decode([t for t, m in zip(resp, mask) if m == 1])
    return out, sm, env_txt, model_txt


def test_next_segment_renders_as_user_turn(tokenizer, monkeypatch):  # noqa: F811
    h = FakeHandle(["First part.", LEAD + "Second part."])
    call = tool_call_text("set", key="a")
    out, sm, env_txt, model_txt = _run(tokenizer, monkeypatch, h, [call, "Done one.", "Done two."])
    assert h.seg_calls == [1] and h.verified_with == "Done two." and out.reward_score == 1.0
    assert "Second part." not in tokenizer.decode(out.prompt_ids)
    assert f"<|im_start|>user\n{LEAD}Second part.<|im_end|>\n<|im_start|>assistant\n" in env_txt
    assert "Second part." not in model_txt and "Done one." in model_txt
    ri = out.extra_fields["reward_extra_info"]
    assert (ri["pa_segmented"], ri["pa_seg_fail_first"], ri["pa_seg_reached_last"]) == (1.0, 0.0, 1.0)
    # the prompt seen by the 3rd generation ends with the utterance of the next segment + the generation prefix
    assert tokenizer.decode(sm.prompts[2]).endswith(f"{LEAD}Second part.<|im_end|>\n<|im_start|>assistant\n"
                                                    "<think>\n\n</think>\n\n")


def test_forced_advance_renders_tool_then_user(tokenizer, monkeypatch):  # noqa: F811
    h = FakeHandle(["First part.", LEAD + "Second part."])
    call = tool_call_text("set", key="a")
    out, sm, env_txt, _ = _run(tokenizer, monkeypatch, h, [call, call, "All done."], max_turns=4,
                               seg_reserve_turns=2)
    assert h.seg_calls == [1] and h.verified_with == "All done."
    tail = tokenizer.decode(sm.prompts[2])   # 4 turns, reserve 2: after turn 2's tools 2 left ≤ 2×1 -> forced advance
    assert tail.endswith("<tool_response>\nok\n</tool_response><|im_end|>\n"
                         f"<|im_start|>user\n{LEAD}Second part.<|im_end|>\n<|im_start|>assistant\n"
                         "<think>\n\n</think>\n\n"), tail[-300:]
    assert env_txt.count("Second part.") == 1
