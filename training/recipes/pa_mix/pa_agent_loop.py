"""PAMixAgentLoop: a multi-turn tool-calling agent loop that samples from several personal-assistant environment
servers (verl 0.9).

Registered as `pa_mix_agent` (configs/agent_loop.yaml points to this class; @register is used as a fallback too).
Each sample (one parquet row) carries `env` (the registered name of the environment) and `task_id`; with these the loop:
    looks up the server pool of env → open(task_id) → builds the prompt from the task instruction of the
    observation + the tools (OpenAI tools format, through the native tool-calling template of Qwen3.5) →
    multi-turn generation / qwen3_coder parsing / ep.call →
    final answer or turn limit → ep.verify(final_answer) gives the reward → ep.close()

The main loop is pa_rollout.run_episode (independent of verl, unit-testable); this module only plugs in the verl parts:
- generation: self.server_manager.generate (vLLM), max_tokens = per_turn_tokens in every turn
- template: self.apply_chat_template (the tools argument goes through the model's own template; the thinking switch
  goes through data.apply_chat_template_kwargs)
- tool feedback: turn_separator + apply_chat_template(tool messages, remove_system_prompt=True), as in ToolAgentLoop
- parsing: verl ToolParser (default qwen3_coder, i.e. the <tool_call><function=...> XML format of Qwen3.5)

Note: verl creates a new agent loop instance for every sample, so the constructor must be cheap; the config, the
server pools and the thread pool are cached per process (pa_common).
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register
from verl.experimental.agent_loop.tool_parser import ToolParser
from verl.tools.schemas import OpenAIFunctionToolSchema
from verl.utils.profiler import simple_timer
from verl.utils.rollout_trace import rollout_trace_op

from pa_mix import pa_reward
from pa_mix.pa_common import (
    PAMixConfig,
    ToolCall,
    append_dump,
    get_executor,
    get_pool,
    resolve_servers,
    sanitize_tool_for_parser,
)
from pa_mix.pa_rollout import GenOutput, PrefEpisode, RolloutHooks, run_episode

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_VERL_CHECKED = False
# hydra passes every key of the agent loop yaml except _target_ as a constructor argument; these are the keys this
# recipe accepts
_YAML_KEYS = {
    "max_turns", "per_turn_tokens", "ctx_budget", "max_parallel_calls", "max_tool_response_chars",
    "tool_parser", "system_prompt_mode", "system_prompt", "infra_mask", "mask_llm_judge", "open_tries",
    "open_fail_mode", "env_timeout_s", "env_threads", "bad_base_cooldown_s", "open_full_wait_s", "rollout_dump", "expect_verl",
    "extra_write_penalty", "pref_profile_file", "pref_consent", "pref_max_consents", "pref_task_aware",
    "pref_violation_penalty", "pref_penalize_hidden", "pref_penalty_dims", "extra_write_cap", "idle_penalty", "restraint_act_penalty",
    "restraint_hold_bonus", "reward_floor", "segments", "seg_reserve_turns", "repeat_err_penalty", "repeat_err_cap",
    "empty_arg_err_penalty", "empty_arg_err_cap", "parse_err_penalty", "parse_err_cap",
    "max_turns_zero_reward", "max_turns_penalty", "empty_wait_penalty", "empty_wait_cap", "empty_wait_poll", "empty_wait_minutes_only", "dump_trace",
    "ctx_mode", "ctx_trigger_frac", "ctx_trigger_tokens", "ctx_keep_recent", "ctx_min_chars", "ctx_emit",
    "turns_rule", "turns_min", "turns_per_gold", "turns_plus",
    "live_text_with_wait", "live_out_clip", "live_system_prompt_mode", "live_turns_rule", "progress_reward",
    "tool_alias_p", "tool_alias_semantic_frac", "tool_alias_param_p", "tool_alias_seed",
}

# Episode key of the tool-name perturbation = step|task id|index. The uid is generated randomly by verl at every step
# and is not part of the key (a rerun would not be reproducible otherwise). The trajectories of one task within one
# step (a group of n, occasionally two groups of the same task in one step) are numbered in order of arrival within
# the process: a worker creates the tasks synchronously in batch order (_run_agent_loop enters run before its first
# await) and the batch order is fixed by the data seed, so the index is reproducible. The episode seed is also
# written to the dump, so the mapping can be rebuilt afterwards from the seed and the tool list.
_ALIAS_SEEN: dict[tuple, int] = {}


def alias_key_of(step: Any, task_id: str) -> str:
    k = (step, task_id)
    i = _ALIAS_SEEN.get(k, 0)
    _ALIAS_SEEN[k] = i + 1
    if len(_ALIAS_SEEN) > 100000:   # keep only the current step
        for old in [x for x in _ALIAS_SEEN if x[0] != step]:
            _ALIAS_SEEN.pop(old, None)
    return f"{step}|{task_id}|{i}"


# Keys that AgentLoopWorker passes to the constructor through hydra (plus the yaml's name)
_BASE_KWARGS = {"trainer_config", "server_manager", "tokenizer", "processor", "dataset_cls", "data_config", "tools", "name"}


def _check_verl_tree(expect: str) -> None:
    global _VERL_CHECKED
    if _VERL_CHECKED or not expect:
        return
    import verl

    actual = str(Path(verl.__file__).resolve())
    if expect not in actual:
        raise RuntimeError(f"wrong verl tree: the path should contain {expect!r}, got {actual}")
    _VERL_CHECKED = True


_PROFILES: dict[str, dict[str, dict]] = {}


def load_profile(path: str, pid: str) -> dict:
    """Profile files are cached by path (per process). path may be several comma-separated files (training profiles +
    the sealed profiles used for validation; the training set must carry training profiles only). A profile that is
    not found raises immediately (a configuration error, not treated as infra)."""
    if path not in _PROFILES:
        from pa_envs.prefs.profiles import load_profiles

        merged: dict[str, dict] = {}
        for f in [x for x in path.split(",") if x]:
            for p in load_profiles(f):
                if p["id"] in merged and merged[p["id"]] != p:
                    raise ValueError(f"profile {p['id']} has different values in several files: {path}")
                merged[p["id"]] = p
        _PROFILES[path] = merged
    ps = _PROFILES[path]
    if pid not in ps:
        raise KeyError(f"profile {pid!r} is not in {path} (available: {sorted(ps)})")
    return ps[pid]


def pref_episode_of(extra_info: dict, cfg: PAMixConfig) -> PrefEpisode | None:
    """profile_id / profile_mode in the parquet extra_info → PrefEpisode. Returns None for a sample without profile_id."""
    pid = extra_info.get("profile_id") if isinstance(extra_info, dict) else None
    if not pid:
        return None
    if not cfg.pref_profile_file:
        raise RuntimeError(f"the sample has profile_id={pid} but pref_profile_file (PA_PREF_PROFILE_FILE) is not set")
    return PrefEpisode(profile=load_profile(cfg.pref_profile_file, str(pid)),
                       mode=str(extra_info.get("profile_mode") or "informed"),
                       consent=cfg.pref_consent, max_consents=cfg.pref_max_consents)


def _scalar(v: Any) -> Any:
    """An element taken from non_tensor_batch may be a numpy scalar / 0-dimensional array."""
    if hasattr(v, "item") and getattr(v, "shape", None) == ():
        return v.item()
    return v


@register("pa_mix_agent")
class PAMixAgentLoop(AgentLoopBase):
    def __init__(self, *args, servers: Any = None, **kwargs):
        overrides = {k: kwargs.pop(k) for k in list(kwargs) if k in _YAML_KEYS}
        unknown = sorted(k for k in kwargs if k not in _BASE_KWARGS)
        if unknown:
            raise TypeError(f"unknown keys in the agent loop yaml: {unknown} (allowed: {sorted(_YAML_KEYS | {'servers'})})")
        kwargs.pop("name", None)
        kwargs.pop("tools", None)  # tools come from the environment observation, not from verl's tool_config
        super().__init__(*args, **kwargs)
        self.cfg = PAMixConfig.load(overrides)
        _check_verl_tree(self.cfg.expect_verl)
        try:  # hydra passes a DictConfig/ListConfig; convert it to plain containers
            from omegaconf import OmegaConf

            if OmegaConf.is_config(servers):
                servers = OmegaConf.to_container(servers, resolve=True)
        except ImportError:
            pass
        self._servers_src = servers
        self.prompt_length = self.rollout_config.prompt_length
        self.response_length = self.rollout_config.response_length
        self.tool_parser = ToolParser.get_tool_parser(self.cfg.tool_parser, self.tokenizer)
        if self.enable_continuous_token:
            raise RuntimeError("pa_mix does not support data.continuous_token.enable=True; turn it off")

    @rollout_trace_op
    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        extra_info = _scalar(kwargs.get("extra_info")) or {}
        env = _scalar(kwargs.get("env")) or extra_info.get("env") or _scalar(kwargs.get("data_source"))
        task_id = _scalar(kwargs.get("task_id")) or extra_info.get("task_id")
        if not env or not task_id:
            raise RuntimeError(f"the sample has no env/task_id (the parquet needs env and task_id columns, or the same keys in extra_info): env={env} task_id={task_id}")
        env, task_id = str(env), str(task_id)
        uid = str(_scalar(kwargs.get("uid", "")))
        step = _scalar(kwargs.get("global_steps", -1))
        akey = alias_key_of(step, task_id) if self.cfg.tool_alias_p > 0 else ""

        servers = resolve_servers(self._servers_src)
        pool = get_pool(env, servers, self.cfg)
        executor = get_executor(self.cfg.env_threads)
        metrics: dict[str, Any] = {}
        request_id = uuid4().hex
        turn_sampling = {**sampling_params}

        parser_schema_cache: dict[int, list[OpenAIFunctionToolSchema]] = {}

        async def render_prompt(messages, tools):
            return await self.apply_chat_template(messages, tools=tools)

        async def render_feedback(tool_msgs):
            delta = await self.apply_chat_template(tool_msgs, remove_system_prompt=True)
            return list(self.turn_separator) + list(delta)

        async def generate(prompt_ids, max_tokens):
            sp = {**turn_sampling, "max_tokens": max_tokens}
            with simple_timer("generate_sequences", metrics):
                out = await self.server_manager.generate(request_id=request_id, prompt_ids=prompt_ids, sampling_params=sp)
            if metrics.get("num_preempted") is None:
                metrics["num_preempted"] = out.num_preempted if out.num_preempted is not None else -1
            else:
                metrics["num_preempted"] += out.num_preempted or 0
            return GenOutput(token_ids=list(out.token_ids), log_probs=list(out.log_probs) if out.log_probs else None)

        async def parse_tool_calls(token_ids, tools):
            key = id(tools)
            if key not in parser_schema_cache:
                schemas = []
                for t in tools:
                    try:
                        schemas.append(OpenAIFunctionToolSchema(**sanitize_tool_for_parser(t)))
                    except Exception as e:  # noqa: BLE001  a bad schema only affects type conversion for that tool
                        logger.warning("tool schema conversion failed %s: %s", t.get("function", {}).get("name"), e)
                parser_schema_cache[key] = schemas
            try:
                _, calls = await self.tool_parser.extract_tool_calls(token_ids, parser_schema_cache[key])
            except Exception as e:  # noqa: BLE001  parser exception = this turn fails to parse (parse_errors), no crash
                logger.warning("tool call parsing raised an exception: %s", e)
                return []
            return [ToolCall(name=c.name, arguments=c.arguments) for c in calls]

        def decode(token_ids):
            return self.tokenizer.decode(token_ids, skip_special_tokens=True)

        async def render_user(text):
            delta = await self.apply_chat_template([{"role": "user", "content": text}], remove_system_prompt=True)
            return list(self.turn_separator) + list(delta)

        hooks = RolloutHooks(render_prompt, render_feedback, generate, parse_tool_calls, decode, render_user)
        pref = pref_episode_of(extra_info, self.cfg)
        fallback_messages = list(_scalar(kwargs.get("raw_prompt")) or [{"role": "user", "content": task_id}])
        with simple_timer("tool_calls", metrics):  # wall clock of the whole episode (generation included), for perf metrics
            result = await run_episode(
                cfg=self.cfg,
                pool=pool,
                task_id=task_id,
                hooks=hooks,
                prompt_length=self.prompt_length,
                response_length=self.response_length,
                executor=executor,
                fallback_messages=fallback_messages,
                pref=pref,
                **({"alias_key": akey} if akey else {}),
            )
        metrics["tool_calls"] = max(0.0, metrics.get("tool_calls", 0.0) - metrics.get("generate_sequences", 0.0))

        stats = result.stats
        reward, reward_extra, fields, loss_masked = pa_reward.build_reward(stats, self.cfg.infra_mask, self.cfg.extra_write_penalty,
                                                                       self.cfg)
        response_ids = list(result.response_ids)
        response_mask = list(result.response_mask)
        response_logprobs = list(result.response_logprobs) if result.response_logprobs else None
        if not response_ids:
            # open failed / prompt too long / no turn generated anything: emit one placeholder token (mask=0) so that
            # the batch shape and the scoring position stay valid
            pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
            response_ids, response_mask = [int(pad)], [0]
            response_logprobs = [0.0] if response_logprobs is not None else None
        if loss_masked:
            response_mask = [0] * len(response_mask)

        output = AgentLoopOutput(
            prompt_ids=list(result.prompt_ids),
            response_ids=response_ids[: self.response_length],
            response_mask=response_mask[: self.response_length],
            response_logprobs=response_logprobs[: self.response_length] if response_logprobs else None,
            reward_score=reward,
            num_turns=stats.assistant_turns + stats.user_turns + 1,
            metrics=metrics,
            extra_fields={
                **fields,
                "reward_extra_info": reward_extra,
                "turn_scores": [],
                "tool_rewards": [],
            },
        )

        append_dump(self.cfg.rollout_dump, {
            "time": time.time(),
            "step": step,
            "uid": uid,
            "env": env,
            "task_id": task_id,
            "base": stats.base,
            "reward": reward,
            "success": stats.success,
            "valid": not stats.invalid,
            "invalid_reason": stats.invalid_reason,
            "stop_reason": stats.stop_reason,
            "infra_errors": stats.infra_errors[:5],
            "assistant_turns": stats.assistant_turns,
            "tool_calls": stats.tool_calls,
            "tool_errors": stats.tool_errors,
            "unknown_tool_calls": stats.unknown_tool_calls,
            "parse_errors": stats.parse_errors,
            "truncated_turns": stats.truncated_turns,
            "final_answer": (stats.final_answer or "")[:500],
            "verify_details": stats.verify_details,
            "profile_id": stats.profile_id,
            "profile_mode": stats.profile_mode,
            "consents": stats.consents,
            "restraint": stats.restraint,
            "pref": stats.pref,
            "segments": stats.segments,
            "seg_turns": stats.seg_turns,
            "segments_done": stats.segments_done,
            "seg_forced": stats.seg_forced,
            "seg_fail": stats.seg_fail,
            "seg_log": stats.seg_log,
            "user_turns": stats.user_turns,
            "repeat_err_calls": stats.repeat_err_calls,
            "repeat_err_detail": stats.repeat_err_detail,
            "empty_arg_err_calls": stats.empty_arg_err_calls,
            "parse_errors_empty": stats.parse_errors_empty,
            # Polling counters: written in every record (0 for environments without a wait tool and for placeholder
            # samples that generated nothing); training/tools/health_check.py reads them over all episodes
            "wait_calls": stats.wait_calls,
            "wait_minutes_calls": stats.wait_minutes_calls,
            "empty_wakeup_calls": stats.empty_wakeup_calls,
            "empty_wakeup_wait_loops": stats.empty_wakeup_wait_loops,
            "empty_wakeup_poll_loops": stats.empty_wakeup_poll_loops,
            "empty_wakeup_min_wait_loops": stats.empty_wakeup_min_wait_loops,
            "empty_wakeup_min_poll_loops": stats.empty_wakeup_min_poll_loops,
            # Amount of the consecutive empty-wait penalty computed and subtracted in this episode (0.0 when the
            # switch is off or the sample is invalid), used to verify the values of a run afterwards; in an episode
            # that hits max_turns with a positive reward before zeroing, the amount disappears with the zeroing (the
            # order of composition is described in pa_reward)
            "empty_wait_penalty": pa_reward.empty_wait_penalty_of(stats, self.cfg),
            "reward_extra": reward_extra,
            "data_source": str(_scalar(kwargs.get("data_source")) or ""),
            "prompt_len": len(result.prompt_ids),
            "response_len": len(result.response_ids),
            "response_truncated": len(result.response_ids) > self.response_length,
            "loss_masked": loss_masked,
            "wall_s": round(stats.wall_s, 2),
            # Context management: present only when something was actually cleared
            **({"ctx": {"clears": stats.ctx_clears, "cleared_msgs": stats.ctx_cleared_msgs,
                        "chars_saved": stats.ctx_chars_saved, "windows": stats.ctx_windows,
                        "emitted": stats.ctx_emitted}} if stats.ctx_windows else {}),
            # Per-task turn budget (protocol v3): present only when turns_rule=gold
            **({"turn_budget": stats.turn_budget} if stats.turn_budget else {}),
            # Event-driven tasks: present only for event-driven sessions
            **({"live": {"says": stats.live_says, "polls": stats.live_polls, "injected": stats.live_injected,
                         "inject_turns": stats.live_inject_turns, "done": stats.live_done}} if stats.live else {}),
            # Tool-name / parameter-name perturbation: present only when PA_TOOL_ALIAS_P > 0 (on or off, tier, mapping
            # tables, counters)
            **({"tool_alias": result.tool_alias} if result.tool_alias is not None else {}),
            # Full conversation (read by the strong-model environment-update loop): present only when PA_DUMP_TRACE=1
            **({"trace": result.dump_trace} if result.dump_trace is not None else {}),
        })
        return output
