"""FCSingleAgentLoop: agent loop for general function-calling data (xlam, single turn; verl 0.9). It is trained
together with pa_mix_agent to keep the BFCL score.

Registered as `fc_single_agent` (configs/agent_loop.yaml points to this class; @register is used as a fallback too).
verl dispatches per sample by the `agent_name` column of the parquet, so samples of pa_mix_agent and of this loop
can be mixed in one batch.
Each sample (one parquet row):
    prompt = [user: query], extra_info.tools = the OpenAI function schemas as a json string, extra_info.gold = the
    gold calls as a json string;
    a multi-turn single-step sample (APIGen-MT-5k) also carries extra_info.messages = all messages up to that turn
    (system / user / assistant(tool_calls) / tool) as a json string. When present it is the conversation and the
    prompt column is not used (the prompt column then holds only the latest user message, for the length filter
    of the verl dataset);
    a single-turn sample has no messages and uses the prompt column (`prompt_messages` / `clean_messages`).
Flow: apply_chat_template(messages, tools=tools) (native tool template of Qwen3.5; the thinking switch goes through
    data.apply_chat_template_kwargs) → one generation (max_tokens = per_turn_tokens, capped at response_length)
    → parsing by the verl ToolParser (qwen3_coder) → rule-based judging 0/1 by fc_reward.score_calls
    → AgentLoopOutput (response_mask all 1)

extra_fields have the same shape as those of pa_mix_agent: the numeric keys are pa_reward.REWARD_EXTRA_KEYS (same
order, same names; verl _postprocess reads from every sample the keys of the first sample of the batch, so a
missing key raises KeyError), the string keys are pa_env / pa_task_id / pa_stop_reason / pa_invalid_reason /
pa_profile_id, plus loss_masked. compute_env_metrics therefore reports `pa_env/xlam_fc/success_rate` directly, and
pa_grpo leaves out invalid samples as usual.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register
from verl.experimental.agent_loop.tool_parser import ToolParser
from verl.tools.schemas import OpenAIFunctionToolSchema
from verl.utils.profiler import simple_timer
from verl.utils.rollout_trace import rollout_trace_op

from pa_mix import fc_reward
from pa_mix.pa_agent_loop import _BASE_KWARGS, _check_verl_tree, _scalar
from pa_mix.pa_common import PAMixConfig, append_dump, sanitize_tool_for_parser
from pa_mix.pa_reward import REWARD_EXTRA_KEYS

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# keys accepted in the yaml besides _target_ / name (the environment variable PA_<UPPER-CASE KEY> takes priority;
# PA_PER_TURN_TOKENS etc. are shared with pa_mix_agent)
_YAML_KEYS = {"per_turn_tokens", "tool_parser", "rollout_dump", "expect_verl", "infra_mask"}
DEFAULT_ENV = "xlam_fc"


def _json_field(v: Any) -> Any:
    v = _scalar(v)
    return json.loads(v) if isinstance(v, str) else v


def _plain(v: Any) -> Any:
    """numpy array / scalar → native Python (nested lists read back from parquet are often ndarrays)."""
    v = _scalar(v)
    if hasattr(v, "tolist") and not isinstance(v, (str, bytes)):
        v = v.tolist()
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def clean_messages(messages: list[dict]) -> list[dict]:
    """Tidies a multi-turn history before it goes into the chat template (a single-turn
    `[{"role": "user", "content": q}]` is returned unchanged):
    - keys whose value is None are dropped (after parquet files are concatenated, fields that pa rows / single-turn
      rows lack are read as null; the Qwen template renders a None content as an empty string, but a key such as
      tool_calls=None can run into the `is iterable` branch of the template, so dropping them all is the safest);
    - assistant.tool_calls[].function.arguments is loaded into a dict when it is a JSON string: the Qwen template
      applies `|items` to arguments and accepts only a mapping; a vLLM server that receives a string also loads it
      before rendering, so the template sees the same dict on both sides.
    """
    out = []
    for m in _plain(messages) or []:
        m = {k: v for k, v in dict(m).items() if v is not None}
        if m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                tc = {k: v for k, v in dict(tc).items() if v is not None}
                fn = tc.get("function")
                if isinstance(fn, dict):
                    fn = {k: v for k, v in fn.items() if v is not None}
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        fn["arguments"] = json.loads(args) if args.strip() else {}
                    tc["function"] = fn
                tcs.append(tc)
            m["tool_calls"] = tcs
        out.append(m)
    return out


def prompt_messages(extra_info: dict, raw_prompt: Any) -> list[dict]:
    """Conversation messages of a sample: extra_info.messages (multi-turn: the whole history up to that turn, a
    json string or a list) when present, otherwise the prompt column of the parquet (single turn, [user: query]).
    A single-turn sample carries no messages and takes the latter path."""
    hist = _scalar(extra_info.get("messages")) if isinstance(extra_info, dict) else None
    if isinstance(hist, str) and hist.strip():
        hist = json.loads(hist)
    if hist is not None and not isinstance(hist, str) and len(hist) > 0:
        return clean_messages(list(hist))
    return clean_messages(list(_scalar(raw_prompt) or []))


def build_fc_reward(score: dict, env: str, task_id: str, stop_reason: str, invalid_reason: str = "",
                    infra_mask: bool = True) -> tuple[float, dict[str, float], dict[str, Any], bool]:
    """Judging result → (reward, reward_extra_info, extra_fields, loss_masked), with exactly the keys of
    pa_reward.build_reward."""
    valid = not invalid_reason
    reward = float(score.get("reward", 0.0)) if valid else 0.0
    extra = {k: 0.0 for k in REWARD_EXTRA_KEYS}
    extra.update({
        "pa_reward": reward, "pa_success": reward, "pa_task_success": reward, "pa_valid": float(valid),
        "pa_turns": 1.0 if valid else 0.0, "pa_tool_calls": float(score.get("n_pred", 0)),
        "pa_truncated_turns": float(stop_reason == "truncated"),
    })
    assert tuple(extra) == REWARD_EXTRA_KEYS
    loss_masked = bool(infra_mask and not valid)
    fields = {
        "pa_env": env, "pa_task_id": task_id, "pa_stop_reason": stop_reason, "pa_invalid_reason": invalid_reason,
        "pa_profile_id": "", "loss_masked": loss_masked,
    }
    return reward, extra, fields, loss_masked


@register("fc_single_agent")
class FCSingleAgentLoop(AgentLoopBase):
    def __init__(self, *args, **kwargs):
        overrides = {k: kwargs.pop(k) for k in list(kwargs) if k in _YAML_KEYS}
        unknown = sorted(k for k in kwargs if k not in _BASE_KWARGS)
        if unknown:
            raise TypeError(f"unknown keys in the agent loop yaml: {unknown} (allowed: {sorted(_YAML_KEYS)})")
        kwargs.pop("name", None)
        kwargs.pop("tools", None)  # the tools come from extra_info.tools of the parquet, not from verl's tool_config
        super().__init__(*args, **kwargs)
        self.cfg = PAMixConfig.load(overrides)
        _check_verl_tree(self.cfg.expect_verl)
        self.prompt_length = self.rollout_config.prompt_length
        self.response_length = self.rollout_config.response_length
        self.tool_parser = ToolParser.get_tool_parser(self.cfg.tool_parser, self.tokenizer)
        if self.enable_continuous_token:
            raise RuntimeError("fc_single_agent does not support data.continuous_token.enable=True; turn it off")

    @rollout_trace_op
    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        extra_info = _scalar(kwargs.get("extra_info")) or {}
        env = str(_scalar(kwargs.get("env")) or extra_info.get("env") or DEFAULT_ENV)
        task_id = str(_scalar(kwargs.get("task_id")) or extra_info.get("task_id") or "")
        if "tools" not in extra_info or "gold" not in extra_info:
            raise RuntimeError(f"fc sample: extra_info lacks tools/gold: task_id={task_id}")
        tools = _json_field(extra_info["tools"])
        gold = _json_field(extra_info["gold"])
        messages = prompt_messages(extra_info, kwargs.get("raw_prompt"))
        if not messages:
            raise RuntimeError(f"fc sample has no raw_prompt (needs data.return_raw_chat=True): task_id={task_id}")
        uid = str(_scalar(kwargs.get("uid", "")))
        step = _scalar(kwargs.get("global_steps", -1))
        metrics: dict[str, Any] = {}
        t0 = time.time()

        prompt_ids = list(await self.apply_chat_template(messages, tools=tools))
        response_ids: list[int] = []
        response_logprobs: list[float] | None = None
        calls: list[dict] = []
        text = ""
        invalid_reason, stop_reason = "", ""
        max_tokens = min(self.cfg.per_turn_tokens, self.response_length)
        if len(prompt_ids) >= self.prompt_length:  # already left-truncated to prompt_length: tool descriptions are cut off
            invalid_reason = stop_reason = "prompt_overflow"
        else:
            sp = {**sampling_params, "max_tokens": max_tokens}
            with simple_timer("generate_sequences", metrics):
                out = await self.server_manager.generate(request_id=uuid4().hex, prompt_ids=prompt_ids,
                                                         sampling_params=sp)
            metrics["num_preempted"] = out.num_preempted if out.num_preempted is not None else -1
            response_ids = list(out.token_ids)
            response_logprobs = list(out.log_probs) if out.log_probs else None
            if not response_ids:
                invalid_reason = stop_reason = "no_generation"
            else:
                schemas = []
                for t in tools:
                    try:
                        schemas.append(OpenAIFunctionToolSchema(**sanitize_tool_for_parser(t)))
                    except Exception as e:  # noqa: BLE001  a bad schema only affects type conversion for that tool
                        logger.warning("tool schema conversion failed %s: %s", t.get("function", {}).get("name"), e)
                try:
                    text, parsed = await self.tool_parser.extract_tool_calls(response_ids, schemas)
                except Exception as e:  # noqa: BLE001  parser exception = zero calls
                    logger.warning("tool call parsing raised an exception: %s", e)
                    parsed = []
                calls = [{"name": c.name, "arguments": c.arguments} for c in parsed]
                eos = self.tokenizer.eos_token_id
                ended = response_ids[-1] in ({eos} if isinstance(eos, int) else set(eos or [])) or \
                    response_ids[-1] == self.tokenizer.convert_tokens_to_ids("<|im_end|>")
                stop_reason = "truncated" if (len(response_ids) >= max_tokens and not ended) else (
                    "tool_calls" if calls else "no_call")
        metrics["tool_calls"] = 0.0

        score = fc_reward.score_calls(calls, gold, tools) if not invalid_reason else {"reward": 0.0, "n_pred": 0,
                                                                                         "reason": invalid_reason}
        reward, reward_extra, fields, loss_masked = build_fc_reward(score, env, task_id, stop_reason, invalid_reason,
                                                                    self.cfg.infra_mask)
        response_mask = [1] * len(response_ids)
        if not response_ids:
            pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
            response_ids, response_mask = [int(pad)], [0]
            response_logprobs = [0.0] if response_logprobs is not None else None
        if loss_masked:
            response_mask = [0] * len(response_mask)

        output = AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids[: self.response_length],
            response_mask=response_mask[: self.response_length],
            response_logprobs=response_logprobs[: self.response_length] if response_logprobs else None,
            reward_score=reward,
            num_turns=2,
            metrics=metrics,
            extra_fields={**fields, "reward_extra_info": reward_extra, "turn_scores": [], "tool_rewards": []},
        )
        # its own sub-directory: the record fields differ from pa_mix_agent's, keep them out of the same jsonl files
        append_dump(os.path.join(self.cfg.rollout_dump, "fc") if self.cfg.rollout_dump else "", {
            "time": time.time(), "step": step, "uid": uid, "env": env, "task_id": task_id,
            "reward": reward, "success": bool(reward), "valid": not invalid_reason, "invalid_reason": invalid_reason,
            "stop_reason": stop_reason, "judge_reason": score.get("reason"), "kind": extra_info.get("kind"),
            "tool_calls": len(calls), "pred_calls": calls[:8], "gold_calls": gold,
            "response_text": (text or "")[:1500],
            "data_source": str(_scalar(kwargs.get("data_source")) or ""),
            "prompt_len": len(prompt_ids), "response_len": len(response_ids), "loss_masked": loss_masked,
            "wall_s": round(time.time() - t0, 2),
        })
        return output
