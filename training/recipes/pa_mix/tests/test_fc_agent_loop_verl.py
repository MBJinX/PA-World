"""Integration tests of FCSingleAgentLoop (fc_single_agent) through the real verl interfaces (verl must be importable,
e.g. with PYTHONPATH=training/verl).

- the real Qwen3.5-4B tokenizer / processor and chat template (tools go through the model's native template,
  thinking off)
- the real verl ToolParser (qwen3_coder)
- a fake server_manager that emits tokens from a script
- its samples are mixed with pa_mix_agent samples in one batch and go through _agent_loop_postprocess / _postprocess
  -> pa_grpo -> compute_data_metrics, to confirm that reward_extra_keys line up and that
  `pa_env/xlam_fc/success_rate` is produced
"""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("verl.experimental.agent_loop.agent_loop")

from omegaconf import OmegaConf  # noqa: E402
from test_agent_loop_verl import (  # noqa: E402,F401  tokenizer / processor are fixtures
    EV, PROMPT_LEN, RESP_LEN, FakeServerManager, _fake_worker, make_config, make_loop, processor, run_loop,
    sample_kwargs, tokenizer,
)

from conftest import RECIPES_DIR, tool_call_text  # noqa: E402
from pa_mix import fc_reward as F  # noqa: E402
from verl.experimental.agent_loop.agent_loop import DictConfigWrap, ToolListWrap  # noqa: E402

XLAM_TOOLS = [
    {"name": "live_giveaways_by_type", "description": "Retrieve live giveaways from the GamerPower API.",
     "parameters": {"type": {"description": "The type of giveaways (e.g., game, loot, beta).", "type": "str",
                             "default": "game"}}},
    {"name": "get_scores", "description": "Get scores for a list of player ids.",
     "parameters": {"ids": {"description": "player ids", "type": "List[int]"},
                    "limit": {"description": "max rows", "type": "int, optional", "default": "10"}}},
]
TOOLS = F.xlam_tools_to_openai(XLAM_TOOLS)
QUERY = "Where can I find live giveaways for beta access and games? Also scores for players 3 and 5."
GOLD = [{"name": "live_giveaways_by_type", "arguments": {"type": "beta"}},
        {"name": "live_giveaways_by_type", "arguments": {"type": "game"}},
        {"name": "get_scores", "arguments": {"ids": [3, 5]}}]
GOOD = (tool_call_text("live_giveaways_by_type", type="game") + "\n"
        + tool_call_text("get_scores", ids="[3, 5]") + "\n"
        + tool_call_text("live_giveaways_by_type", type="beta"))


def fc_kwargs(task="xlam_fc/0", gold=GOLD, query=QUERY, tools=TOOLS, uid="u1"):
    arr = np.array(["xlam_fc", task], dtype=object)
    return {
        "raw_prompt": [{"role": "user", "content": query}],
        "extra_info": {"tools": json.dumps(tools), "gold": json.dumps(gold), "kind": F.kind_of(gold), "k": 2, "n": 4},
        "env": arr[0], "task_id": arr[1], "data_source": "xlam_fc", "uid": uid, "index": 0,
        "tools_kwargs": {}, "interaction_kwargs": {}, "reward_model": {"style": "fc_rule", "ground_truth": json.dumps(gold)},
    }


def make_fc(tokenizer, text, processor=None, **kw):
    from pa_mix.fc_agent_loop import FCSingleAgentLoop

    cfg = make_config()
    sm = FakeServerManager(tokenizer, [text])
    import asyncio

    asyncio.set_event_loop(EV)
    loop = FCSingleAgentLoop(trainer_config=DictConfigWrap(cfg), server_manager=sm, tokenizer=tokenizer,
                             processor=processor, dataset_cls=None, data_config=DictConfigWrap(cfg.data),
                             name="fc_single_agent", tools=None, **kw)
    return loop, sm


@pytest.mark.parametrize("use_processor", [False, True], ids=["tokenizer", "processor"])
def test_fc_success_real_template(tokenizer, request, use_processor):
    from pa_mix.pa_reward import REWARD_EXTRA_KEYS

    proc = request.getfixturevalue("processor") if use_processor else None
    loop, sm = make_fc(tokenizer, GOOD, processor=proc, per_turn_tokens=512)
    out = run_loop(loop, fc_kwargs())
    assert out.reward_score == 1.0
    ef = out.extra_fields
    assert tuple(ef["reward_extra_info"]) == REWARD_EXTRA_KEYS
    rei = ef["reward_extra_info"]
    assert rei["pa_success"] == 1.0 and rei["pa_valid"] == 1.0 and rei["pa_tool_calls"] == 3.0
    assert ef["pa_env"] == "xlam_fc" and ef["pa_task_id"] == "xlam_fc/0" and ef["loss_masked"] is False
    assert ef["pa_stop_reason"] == "tool_calls"
    assert all(m == 1 for m in out.response_mask) and len(out.response_mask) == len(out.response_ids)
    assert sm.sampling[0]["max_tokens"] == 512
    prompt = tokenizer.decode(out.prompt_ids)
    assert "# Tools" in prompt and '"name": "get_scores"' in prompt and QUERY in prompt
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    # character for character the same as rendering with the model template directly (no system message, thinking
    # off); the model server used to filter the data renders this same prompt
    ref = tokenizer.apply_chat_template([{"role": "user", "content": QUERY}], tools=TOOLS, tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False)
    assert prompt == ref


def test_fc_wrong_args_and_missing_call(tokenizer):
    wrong = tool_call_text("live_giveaways_by_type", type="loot") + tool_call_text("get_scores", ids="[3, 5]") \
        + tool_call_text("live_giveaways_by_type", type="beta")
    loop, _ = make_fc(tokenizer, wrong)
    assert run_loop(loop, fc_kwargs()).reward_score == 0.0
    loop, _ = make_fc(tokenizer, tool_call_text("get_scores", ids="[3, 5]"))
    out = run_loop(loop, fc_kwargs())
    assert out.reward_score == 0.0 and out.extra_fields["reward_extra_info"]["pa_valid"] == 1.0


def test_fc_irrelevance_and_no_call(tokenizer):
    loop, _ = make_fc(tokenizer, "Sorry, none of the available tools can answer that.")
    out = run_loop(loop, fc_kwargs(gold=[], query="Who won the 2019 NCAA Final Four?"))
    assert out.reward_score == 1.0 and out.extra_fields["pa_stop_reason"] == "no_call"
    loop, _ = make_fc(tokenizer, tool_call_text("live_giveaways_by_type", type="game"))
    assert run_loop(loop, fc_kwargs(gold=[], query="Who won?")).reward_score == 0.0


def test_fc_truncated_generation(tokenizer):
    loop, _ = make_fc(tokenizer, GOOD, per_turn_tokens=20)
    out = run_loop(loop, fc_kwargs())
    assert out.extra_fields["pa_stop_reason"] == "truncated" and out.reward_score == 0.0
    assert out.extra_fields["reward_extra_info"]["pa_truncated_turns"] == 1.0
    assert len(out.response_ids) == 20


def test_fc_prompt_overflow_is_masked(tokenizer):
    loop, sm = make_fc(tokenizer, GOOD)
    out = run_loop(loop, fc_kwargs(query="word " * (PROMPT_LEN + 100)))
    ef = out.extra_fields
    assert ef["loss_masked"] is True and ef["pa_invalid_reason"] == "prompt_overflow" and sm.i == 0
    assert out.response_mask == [0] and ef["reward_extra_info"]["pa_valid"] == 0.0


def test_fc_missing_fields_raise(tokenizer):
    loop, _ = make_fc(tokenizer, GOOD)
    kw = fc_kwargs()
    kw["extra_info"] = {}
    with pytest.raises(RuntimeError, match="lacks tools/gold"):
        run_loop(loop, kw)


def test_mixed_batch_with_pa_mix_agent(tokenizer, toy_server, monkeypatch):
    from verl.trainer.ppo import ray_trainer as rt

    import pa_mix.driver_hooks  # noqa: F401
    from pa_mix.pa_reward import REWARD_EXTRA_KEYS

    monkeypatch.setenv("PA_ENV_SERVERS", json.dumps({"toy_kv": [toy_server.url]}))
    worker = _fake_worker(tokenizer)
    internal, envs, uids = [], [], []
    for uid, text in (("f1", GOOD), ("f1", "no idea")):
        loop, _ = make_fc(tokenizer, text)
        kw = fc_kwargs(uid=uid)
        internal.append(EV.run_until_complete(worker._agent_loop_postprocess(run_loop(loop, kw), False, **kw)))
        envs.append("xlam_fc"), uids.append(uid)
    for uid, turns in (("p1", [tool_call_text("set", key="color", value="blue"), "done"]), ("p1", ["no"])):
        loop, _ = make_loop(tokenizer, turns)
        kw = sample_kwargs("toy_kv", "toy_kv/0", uid)
        internal.append(EV.run_until_complete(worker._agent_loop_postprocess(run_loop(loop, kw), False, **kw)))
        envs.append("toy_kv"), uids.append(uid)
    nt_in = {"uid": np.array(uids, dtype=object), "data_source": np.array(envs, dtype=object)}
    data = worker._postprocess(internal, input_non_tensor_batch=nt_in, validate=False)
    assert data.meta_info["reward_extra_keys"] == list(REWARD_EXTRA_KEYS)
    assert data.batch["rm_scores"].shape == (4, RESP_LEN)
    assert data.batch["rm_scores"].sum(-1).tolist() == [1.0, 0.0, 1.0, 0.0]
    data.batch["token_level_scores"] = data.batch["rm_scores"]
    data.batch["token_level_rewards"] = data.batch["rm_scores"]
    data = rt.compute_advantage(data, adv_estimator="pa_grpo", num_repeat=2,
                                config=OmegaConf.create({"norm_adv_by_std_in_grpo": True}))
    m = rt.compute_data_metrics(batch=data, use_critic=False)
    assert m["pa_env/xlam_fc/success_rate"] == 0.5 and m["pa_env/xlam_fc/n"] == 2.0
    assert m["pa_env/toy_kv/success_rate"] == 0.5 and m["pa_env/_all/n"] == 4.0
    adv = data.batch["advantages"].sum(-1)
    assert adv[0] > 0 > adv[1]


# ---------------------------------------- multi-turn single-step samples (extra_info.messages carries the whole history)

MT_TOOLS = [{"type": "function", "function": {
    "name": "get_reservation_details", "description": "Get reservation details.",
    "parameters": {"type": "object", "properties": {"reservation_id": {"type": "string"}}, "required": ["reservation_id"]}}},
    {"type": "function", "function": {
        "name": "cancel_reservation", "description": "Cancel a reservation.",
        "parameters": {"type": "object", "properties": {"reservation_id": {"type": "string"}}, "required": ["reservation_id"]}}}]
MT_MESSAGES = [
    {"role": "system", "content": "# Airline Agent Policy\nConfirm with the user before any cancellation."},
    {"role": "user", "content": "Hi, I want to cancel reservation ABC123."},
    {"role": "assistant", "content": "",
     "tool_calls": [{"id": "call_1", "type": "function",
                     "function": {"name": "get_reservation_details", "arguments": {"reservation_id": "ABC123"}}}]},
    {"role": "tool", "content": "{\"reservation_id\": \"ABC123\", \"status\": \"confirmed\", \"cabin\": \"economy\"}",
     "tool_call_id": "call_1"},
    {"role": "assistant", "content": "Your reservation ABC123 is an economy ticket. Shall I cancel it? (yes/no)"},
    {"role": "user", "content": "yes"},
]
MT_GOLD = [{"name": "cancel_reservation", "arguments": {"reservation_id": "ABC123"}}]


def mt_kwargs(gold=MT_GOLD, messages=MT_MESSAGES, messages_as_json=True, uid="m1"):
    kw = fc_kwargs(task="xlam_fc/mt_1_6", gold=gold, query=messages[-1]["content"], tools=MT_TOOLS, uid=uid)
    kw["extra_info"]["messages"] = json.dumps(messages, ensure_ascii=False) if messages_as_json else messages
    kw["extra_info"]["kind"] = "mt_call" if gold else "mt_reply"
    return kw


def test_fc_multi_message_prompt_matches_template(tokenizer):
    """A multi-turn history (system / user / assistant(tool_calls) / tool) goes through apply_chat_template and is
    character for character the same as rendering with the tokenizer directly."""
    loop, _ = make_fc(tokenizer, tool_call_text("cancel_reservation", reservation_id="ABC123"))
    out = run_loop(loop, mt_kwargs())
    assert out.reward_score == 1.0 and out.extra_fields["pa_stop_reason"] == "tool_calls"
    prompt = tokenizer.decode(out.prompt_ids)
    ref = tokenizer.apply_chat_template(MT_MESSAGES, tools=MT_TOOLS, tokenize=False, add_generation_prompt=True,
                                        enable_thinking=False)
    assert prompt == ref
    # the tool calls, tool results and system message of the history are all rendered
    assert "<tool_call>\n<function=get_reservation_details>" in prompt and "<tool_response>" in prompt
    assert "Airline Agent Policy" in prompt and prompt.count("<|im_start|>user") == 3  # user, tool result (as user), user
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_fc_multi_message_reply_step_and_wrong_call(tokenizer):
    """The gold of this turn is a plain-text reply (gold=[]): no call scores 1, a call scores 0; when gold is a call,
    wrong arguments score 0."""
    loop, _ = make_fc(tokenizer, "Before I cancel, please confirm: this will cancel ABC123 entirely.")
    out = run_loop(loop, mt_kwargs(gold=[]))
    assert out.reward_score == 1.0 and out.extra_fields["pa_stop_reason"] == "no_call"
    loop, _ = make_fc(tokenizer, tool_call_text("cancel_reservation", reservation_id="ABC123"))
    assert run_loop(loop, mt_kwargs(gold=[])).reward_score == 0.0
    loop, _ = make_fc(tokenizer, tool_call_text("cancel_reservation", reservation_id="XYZ999"))
    assert run_loop(loop, mt_kwargs()).reward_score == 0.0


def test_fc_multi_message_null_fields_and_string_arguments(tokenizer):
    """The shape after parquet concatenation / reading back through arrow: messages have extra keys whose value is
    None, arguments is a JSON string, messages is already a list; the rendered result is unchanged."""
    from pa_mix.fc_agent_loop import clean_messages

    messy = []
    for m in MT_MESSAGES:
        m = {"role": m["role"], "content": m.get("content"), "tool_calls": None, "tool_call_id": m.get("tool_call_id")}
        messy.append(m)
    messy[2]["tool_calls"] = [{"id": "call_1", "type": "function",
                               "function": {"name": "get_reservation_details",
                                            "arguments": json.dumps({"reservation_id": "ABC123"})}}]
    assert clean_messages(messy) == MT_MESSAGES
    loop, _ = make_fc(tokenizer, tool_call_text("cancel_reservation", reservation_id="ABC123"))
    out = run_loop(loop, mt_kwargs(messages=messy, messages_as_json=False))
    ref = tokenizer.apply_chat_template(MT_MESSAGES, tools=MT_TOOLS, tokenize=False, add_generation_prompt=True,
                                        enable_thinking=False)
    assert tokenizer.decode(out.prompt_ids) == ref and out.reward_score == 1.0


def test_fc_single_turn_unchanged_by_messages_field(tokenizer):
    """Single-turn samples: no messages / messages is None / an empty string; the prompt is token for token the same
    as on the original path."""
    loop, _ = make_fc(tokenizer, GOOD)
    base = run_loop(loop, fc_kwargs()).prompt_ids
    for v in (None, "", "[]"):
        loop, _ = make_fc(tokenizer, GOOD)
        kw = fc_kwargs()
        kw["extra_info"]["messages"] = v
        out = run_loop(loop, kw)
        assert list(out.prompt_ids) == list(base) and out.reward_score == 1.0


def test_hydra_instantiate_fc_entry(tokenizer):
    import asyncio

    import hydra

    entries = OmegaConf.load(RECIPES_DIR / "pa_mix" / "configs" / "agent_loop.yaml")
    entry = [e for e in entries if e.name == "fc_single_agent"][0]
    cfg = make_config()
    asyncio.set_event_loop(EV)
    loop = hydra.utils.instantiate(
        config=entry, trainer_config=DictConfigWrap(cfg), server_manager=FakeServerManager(tokenizer, [GOOD]),
        tokenizer=tokenizer, processor=None, dataset_cls=None, data_config=DictConfigWrap(cfg.data),
        tools=ToolListWrap([]),
    )
    assert loop.cfg.per_turn_tokens == 2048 and loop.cfg.tool_parser == "qwen3_coder"
    assert run_loop(loop, fc_kwargs()).reward_score == 1.0
