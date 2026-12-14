"""Integration tests of PAMixAgentLoop through the real verl interfaces (verl must be importable, e.g. with
PYTHONPATH=training/verl; PA_TEST_MODEL points to a local Qwen3.5 model directory).

- the real Qwen3.5-4B tokenizer and chat template (tools go through the model's native template, thinking off)
- the real verl ToolParser (qwen3_coder)
- a fake server_manager: emits tokens from a script (stands in for vLLM generation, with <|im_end|> at the end)
- real toy_kv / fault-injection environment servers
- the outputs then go through AgentLoopWorker._agent_loop_postprocess / _postprocess (padding, rm_scores,
  reward_extra_keys), then ray_trainer.compute_advantage(pa_grpo) and the patched compute_data_metrics (metrics
  grouped by environment)
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("verl.experimental.agent_loop.agent_loop")
pytest.importorskip("omegaconf")

from omegaconf import OmegaConf  # noqa: E402

from conftest import tool_call_text  # noqa: E402
from verl.experimental.agent_loop.agent_loop import AgentLoopWorker, DictConfigWrap  # noqa: E402
from verl.workers.rollout.replica import TokenOutput  # noqa: E402

MODEL_DIR = Path(os.environ.get("PA_TEST_MODEL") or "PA_TEST_MODEL-is-not-set")
if not (MODEL_DIR / "tokenizer_config.json").exists():
    pytest.skip(f"no Qwen3.5 tokenizer (set PA_TEST_MODEL to a local model directory): {MODEL_DIR}", allow_module_level=True)

PROMPT_LEN = 8192
RESP_LEN = 4096
# AgentLoopBase stores the current event loop at construction (for run_in_executor), so construction and run must
# happen in the same loop
EV = asyncio.new_event_loop()


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(MODEL_DIR))


def make_config():
    return OmegaConf.create({
        "actor_rollout_ref": {
            "rollout": {"prompt_length": PROMPT_LEN, "response_length": RESP_LEN},
            "model": {"path": str(MODEL_DIR), "tokenizer_path": None},
        },
        "data": {
            "apply_chat_template_kwargs": {"enable_thinking": False},
            "mm_processor_kwargs": {},
            "continuous_token": {"enable": False, "model_family": None},
        },
    })


class FakeServerManager:
    """Returns the scripted turns one by one; records every prompt it receives."""

    def __init__(self, tokenizer, turns):
        self.tok = tokenizer
        self.turns = list(turns)
        self.i = 0
        self.prompts: list[list[int]] = []
        self.sampling: list[dict] = []
        self.im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")

    async def generate(self, request_id, *, prompt_ids, sampling_params, **kw):
        self.prompts.append(list(prompt_ids))
        self.sampling.append(dict(sampling_params))
        text = self.turns[min(self.i, len(self.turns) - 1)]
        self.i += 1
        ids = self.tok.encode(text, add_special_tokens=False) + [self.im_end]
        ids = ids[: sampling_params["max_tokens"]]
        return TokenOutput(token_ids=ids, log_probs=[-0.25] * len(ids), num_preempted=0)


@pytest.fixture(scope="module")
def processor():
    from verl.utils import hf_processor

    p = hf_processor(str(MODEL_DIR))
    if p is None:
        pytest.skip("this model has no processor")
    return p


def make_loop(tokenizer, turns, processor=None, **yaml_kw):
    from pa_mix.pa_agent_loop import PAMixAgentLoop

    cfg = make_config()
    sm = FakeServerManager(tokenizer, turns)
    asyncio.set_event_loop(EV)
    loop = PAMixAgentLoop(
        trainer_config=DictConfigWrap(cfg), server_manager=sm, tokenizer=tokenizer, processor=processor,
        dataset_cls=None, data_config=DictConfigWrap(cfg.data), name="pa_mix_agent", tools=None, **yaml_kw,
    )
    return loop, sm


def sample_kwargs(env, task_id, uid="u1"):
    # mimics the elements AgentLoopWorker takes out of non_tensor_batch (elements of a numpy object array)
    arr = np.array([env, task_id], dtype=object)
    return {
        "raw_prompt": [{"role": "user", "content": "placeholder instruction"}],
        "extra_info": {"env": env, "task_id": task_id, "split": "train", "index": 0},
        "env": arr[0], "task_id": arr[1], "data_source": env, "uid": uid, "index": 0,
        "tools_kwargs": {}, "interaction_kwargs": {}, "reward_model": {"style": "pa_env", "ground_truth": ""},
    }


def run_loop(loop, kwargs):
    return EV.run_until_complete(loop.run({"temperature": 1.0, "top_p": 1.0, "top_k": -1, "logprobs": True}, **kwargs))


@pytest.mark.parametrize("use_processor", [False, True], ids=["tokenizer", "processor"])
def test_success_episode_real_template(tokenizer, toy_server, monkeypatch, request, use_processor):
    # for Qwen3.5-4B verl actually loads Qwen3VLProcessor (the processor branch); both branches are tested
    proc = request.getfixturevalue("processor") if use_processor else None
    monkeypatch.setenv("PA_ENV_SERVERS", json.dumps({"toy_kv": [toy_server.url]}))
    call = tool_call_text("set", key="color", value="blue")
    loop, sm = make_loop(tokenizer, [call, "Done. The color is now blue."], processor=proc, max_turns=10,
                         per_turn_tokens=256)
    out = run_loop(loop, sample_kwargs("toy_kv", "toy_kv/0"))

    assert out.reward_score == 1.0
    ef = out.extra_fields
    assert ef["pa_env"] == "toy_kv" and ef["pa_task_id"] == "toy_kv/0" and ef["pa_stop_reason"] == "answered"
    assert ef["loss_masked"] is False and ef["reward_extra_info"]["pa_success"] == 1.0
    assert ef["reward_extra_info"]["pa_turns"] == 2.0 and out.num_turns == 4
    assert toy_server.sessions() == 0
    assert sm.sampling[0]["max_tokens"] == 256

    prompt_text = tokenizer.decode(out.prompt_ids)
    assert "# Tools" in prompt_text and '"name": "set"' in prompt_text and "Set color to blue" in prompt_text
    assert "final answer" in prompt_text and prompt_text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")

    # the mask=1 spans are exactly the model output, the mask=0 spans are the tool feedback
    ids, mask = out.response_ids, out.response_mask
    assert len(ids) == len(mask) == len(out.response_logprobs)
    model_txt = tokenizer.decode([t for t, m in zip(ids, mask) if m])
    tool_txt = tokenizer.decode([t for t, m in zip(ids, mask) if not m])
    assert model_txt == call + "<|im_end|>" + "Done. The color is now blue.<|im_end|>"
    assert tool_txt.startswith("\n<|im_start|>user\n<tool_response>\nok\n</tool_response><|im_end|>\n")

    # the incrementally concatenated sequence == the whole conversation rendered by the model template (no misplaced
    # separators between turns, the kind of problem reported in verl issue #6501)
    obs_tools = [{"type": "function", "function": {"name": "get", "description": "Read a key", "parameters": {
        "type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}}},
        {"type": "function", "function": {"name": "set", "description": "Write a key", "parameters": {
            "type": "object", "properties": {"key": {"type": "string"}, "value": {"type": "string"}},
            "required": ["key", "value"]}}}]
    from pa_mix.pa_common import DEFAULT_SYSTEM_PROMPT

    conv = [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": "Set color to blue"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": "set", "arguments": {"key": "color", "value": "blue"}}}]},
        {"role": "tool", "content": "ok"},
        {"role": "assistant", "content": "Done. The color is now blue."},
    ]
    full = tokenizer.apply_chat_template(conv, tools=obs_tools, tokenize=False, enable_thinking=False)
    assert tokenizer.decode(out.prompt_ids + ids) + "\n" == full


def test_qwen3_coder_parser_types_and_parse_error(tokenizer, fault_server, monkeypatch):
    monkeypatch.setenv("PA_ENV_SERVERS", json.dumps({"fault": [fault_server.url]}))
    bad = "<tool_call>\n<function=ping\n</tool_call>"  # the function header lacks '>', the parser drops it
    loop, sm = make_loop(tokenizer, [bad, tool_call_text("ping", n=7), "done"])
    out = run_loop(loop, sample_kwargs("fault", "fault/ok"))
    rei = out.extra_fields["reward_extra_info"]
    assert rei["pa_parse_errors"] == 1.0 and rei["pa_tool_calls"] == 1.0 and out.reward_score == 1.0
    second_prompt = tokenizer.decode(sm.prompts[1])
    assert "could not be parsed" in second_prompt
    third_prompt = tokenizer.decode(sm.prompts[2])
    assert "pong n=7 type=int" in third_prompt  # anyOf[integer,null] becomes int through the simplified schema


def test_infra_and_open_failure_outputs(tokenizer, fault_server, monkeypatch):
    monkeypatch.setenv("PA_ENV_SERVERS", json.dumps({"fault": [fault_server.url]}))
    loop, _ = make_loop(tokenizer, [tool_call_text("ping"), "done"])
    out = run_loop(loop, sample_kwargs("fault", "fault/call_crash"))
    assert out.extra_fields["loss_masked"] is True and out.reward_score == 0.0
    assert out.extra_fields["pa_invalid_reason"] == "infra_call" and sum(out.response_mask) == 0
    loop, sm = make_loop(tokenizer, ["unused"], open_tries=1)
    out = run_loop(loop, sample_kwargs("fault", "fault/reset_crash"))
    assert out.extra_fields["pa_invalid_reason"] == "infra_open" and sm.i == 0
    assert len(out.response_ids) == 1 and out.response_mask == [0]
    assert "placeholder instruction" in tokenizer.decode(out.prompt_ids)
    with pytest.raises(KeyError):
        run_loop(loop, sample_kwargs("not_configured", "x/1"))


def _fake_worker(tokenizer):
    w = object.__new__(AgentLoopWorker)
    cfg = make_config()
    w.config = cfg
    w.rollout_config = cfg.actor_rollout_ref.rollout
    w.tokenizer = tokenizer
    w.processor = None
    w.mm_processor_kwargs = {}
    w.reward_loop_worker_handles = None
    w.distillation_enabled = False
    return w


def test_batch_postprocess_advantage_and_env_metrics(tokenizer, toy_server, fault_server, monkeypatch):
    from verl import DataProto
    from verl.trainer.ppo import ray_trainer as rt

    import pa_mix.driver_hooks  # noqa: F401
    from pa_mix.pa_reward import REWARD_EXTRA_KEYS

    monkeypatch.setenv("PA_ENV_SERVERS", json.dumps({"toy_kv": [toy_server.url], "fault": [fault_server.url]}))
    plan = [  # (env, task, uid, script)
        ("toy_kv", "toy_kv/0", "g1", [tool_call_text("set", key="color", value="blue"), "done"]),
        ("toy_kv", "toy_kv/0", "g1", ["I will not do it."]),
        ("toy_kv", "toy_kv/0", "g1", [tool_call_text("set", key="color", value="blue"), "done"]),
        ("fault", "fault/ok", "g2", [tool_call_text("ping"), "done"]),
        ("fault", "fault/call_crash", "g2", [tool_call_text("ping"), "done"]),
        ("fault", "fault/ok", "g2", ["nothing"]),
    ]
    worker = _fake_worker(tokenizer)
    internal = []
    for env, task, uid, turns in plan:
        loop, _ = make_loop(tokenizer, turns)
        kw = sample_kwargs(env, task, uid)
        out = run_loop(loop, kw)
        internal.append(EV.run_until_complete(worker._agent_loop_postprocess(out, False, **kw)))
    nt_in = {"uid": np.array([p[2] for p in plan], dtype=object),
             "data_source": np.array([p[0] for p in plan], dtype=object)}
    data = worker._postprocess(internal, input_non_tensor_batch=nt_in, validate=False)

    assert data.meta_info["reward_extra_keys"] == list(REWARD_EXTRA_KEYS)
    rm = data.batch["rm_scores"]
    assert rm.shape == (6, RESP_LEN)
    assert rm.sum(-1).tolist() == [1.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    last = data.batch["attention_mask"][:, PROMPT_LEN:].sum(-1) - 1
    assert rm[0, last[0]] == 1.0  # the scalar sits on the last valid token
    assert list(data.non_tensor_batch["pa_env"]) == [p[0] for p in plan]
    assert list(data.non_tensor_batch["loss_masked"]) == [False, False, False, False, True, False]
    assert data.batch["response_mask"][4].sum() == 0

    # the later processing inside a training step (in the order of ray_trainer.fit)
    data.batch["token_level_scores"] = rm
    data.batch["token_level_rewards"] = rm
    algo = OmegaConf.create({"norm_adv_by_std_in_grpo": True})
    data = rt.compute_advantage(data, adv_estimator="pa_grpo", num_repeat=3, config=algo)
    adv = data.batch["advantages"]
    assert adv[4].abs().sum() == 0  # an invalid sample gets no advantage
    g2 = adv[[3, 5]].sum(-1) / data.batch["response_mask"][[3, 5]].sum(-1)
    assert g2[0] > 0 > g2[1]  # group g2 uses only its two valid samples as the baseline
    m = rt.compute_data_metrics(batch=data, use_critic=False)
    assert m["pa_env/toy_kv/success_rate"] == pytest.approx(2 / 3)
    assert m["pa_env/fault/infra_rate"] == pytest.approx(1 / 3) and m["pa_env/fault/success_rate"] == 0.5
    assert "critic/score/mean" in m  # the original metrics are still there
    assert isinstance(data, DataProto)


def test_hydra_instantiate_from_recipe_yaml(tokenizer, toy_server):
    """The way AgentLoopWorker._run_agent_loop does it: read configs/agent_loop.yaml, then hydra.utils.instantiate."""
    import hydra
    from verl.experimental.agent_loop.agent_loop import ToolListWrap

    from conftest import RECIPES_DIR

    entries = OmegaConf.load(RECIPES_DIR / "pa_mix" / "configs" / "agent_loop.yaml")
    entry = [e for e in entries if e.name == "pa_mix_agent"][0]
    entry = OmegaConf.merge(entry, {"servers": {"toy_kv": [toy_server.url]}, "max_turns": 5})
    cfg = make_config()
    sm = FakeServerManager(tokenizer, ["It is red."])
    asyncio.set_event_loop(EV)
    loop = hydra.utils.instantiate(
        config=entry, trainer_config=DictConfigWrap(cfg), server_manager=sm, tokenizer=tokenizer, processor=None,
        dataset_cls=None, data_config=DictConfigWrap(cfg.data), tools=ToolListWrap([]),
    )
    assert loop.cfg.max_turns == 5 and loop.cfg.system_prompt_mode == "both"
    out = run_loop(loop, sample_kwargs("toy_kv", "toy_kv/1"))
    assert out.reward_score == 1.0
    bad = OmegaConf.merge(entry, {"max_turn": 3})
    with pytest.raises(Exception, match="unknown keys"):
        hydra.utils.instantiate(
            config=bad, trainer_config=DictConfigWrap(cfg), server_manager=sm, tokenizer=tokenizer, processor=None,
            dataset_cls=None, data_config=DictConfigWrap(cfg.data), tools=ToolListWrap([]),
        )
