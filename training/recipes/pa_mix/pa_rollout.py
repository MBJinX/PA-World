"""Multi-turn episode main loop, independent of verl.

Generation, template rendering and tool-call parsing are injected through `RolloutHooks`: in training,
`pa_agent_loop` connects them to verl (vLLM server_manager, apply_chat_template, the qwen3_coder parser); unit
tests use a fake generation function.

The token stream follows verl's ToolAgentLoop: the model output is appended (mask=1) and the tool feedback is
appended as a templated delta (mask=0); at the end the caller splits the stream back into prompt / response at the
length of the initial prompt.

## Stop conditions (stop_reason)
- answered: the output of this turn has no `<tool_call>`; the whole text, with the thinking removed, is the final
  answer
- max_turns: the limit on assistant turns is reached (the tools of the last turn are still executed, but no feedback
  is appended because nothing more will be generated)
- over_ctx: the next turn does not fit (prompt+per_turn > ctx_budget, or the response budget is too small)
- infra: a request to the environment side failed (see below)
- prompt_overflow: the initial prompt (with the tool schemas) exceeds rollout.prompt_length; treated as an invalid
  sample
- no_generation: not a single turn was generated (the initial prompt already reaches ctx_budget); treated as an
  invalid sample

max_turns / over_ctx are verified as usual (final_answer=None), with no extra penalty.

## Segmented tasks (cfg.segments, on by default)
open is called with segments=True; when the server recognises a segmented task, the observation has an extra
`segments` (number of segments, number of user turns) and the task instruction is only what the user says in user
turn 1. When the model answers in the current user turn (no `<tool_call>`) and another user turn is left →
`handle.segment(k)` fetches what the user says next (at that moment the server runs the checkpoint of the previous
segment, delivers the follow-up e-mails, advances the clock and performs actions on the user's behalf) →
`hooks.render_user` appends it to the end of the response (mask 0, like the automatic consent) → generation goes on.
The total of max_turns assistant turns is shared, and `seg_reserve_turns` turns are reserved for every later user
turn: once the tools of a turn have run and the remaining turns ≤ reserve × remaining user turns, the next user turn
is forced (the tool results and the next user message are then appended together through `render_feedback`). The
final verify uses the answer of the last user turn; the reward is the one verify returns (server protocol: the final
state passes and the segment checkpoints pass and the last user turn was reached). Non-segmented tasks and servers
that do not know segments: the observation has no `segments` and the loop behaves exactly as it does without segment
support.

## Repeated failing calls (stats.repeat_err_calls / repeat_err_detail)
Every executed tool call is identified by `call_key(name, arguments)` (arguments normalised). When the previous call
with the same key failed (environment error=True, unknown tool, arguments that are not a JSON object - the same
definition as tool_errors; calls skipped because they exceed the parallel-call limit are neither executed nor
recorded) and the same call is sent again unchanged, that counts as 1. This only counts; the penalty is applied in
pa_reward.build_reward (cfg.repeat_err_penalty, default 0 = no penalty).

## Polling counters (stats.wait_calls / wait_minutes_calls / empty_wakeup_calls / empty_wakeup_wait_loops / empty_wakeup_poll_loops)
One summary is recorded per assistant turn (real names and arguments of the calls parsed in this turn, whether there
was an unrecognised action, whether the wake-up message appended to the conversation afterwards was an empty wake-up
or a real message); at the end of the episode the summaries are handed to `pa_common.count_wait_polling` (the
counting rules and edge cases are in the docstring of that function). Every episode is counted: in environments
without a wait tool and in tasks that are not run as event-driven episodes all five numbers are 0. This only counts
and does not touch the token stream; the penalty is applied in pa_reward.build_reward (cfg.empty_wait_penalty,
default 0 = no penalty).

## Three outcomes: success / failure / invalid
- verify returns normally → valid sample; the reward is the reward of verify (failures of the agent itself,
  including tool errors, parse errors and running out of turns, show up only in the reward)
- an error on the environment side (open still fails after trying other servers, /call or /verify raises EnvError,
  connection failure ...) → **invalid sample**: `invalid_reason=infra_*`; pa_reward sets loss_masked, zeroes
  response_mask and keeps the sample out of the GRPO group statistics
- close always happens: once open has succeeded, close runs in finally whatever happens (this also gives the session
  count back)

## Context management (cfg.ctx_mode, default off = the loop behaves exactly as it does without it)
The rule is shared with the evaluation side through `pa_envs.ctx_manage`: when, before the generation of a turn,
len(ids) (= the number of tokens about to be fed to the model) reaches the trigger line, every tool output other
than the most recent ctx_keep_recent ones is replaced by a one-line placeholder (plan_clear). Implementation: when
enabled, the token stream is recorded as a sequence of "pieces" (initial prompt / model generation / tool feedback /
user message); a clear re-renders only the tool-feedback pieces that changed (render_feedback), keeps the generated
tokens as they are, and joins everything back into ids.
**Consistency between rollout and training**: after a clear, the following tokens are generated under the modified
context and cannot go into the same sequence as the part before the clear (when training recomputes the
log-probabilities, the context must be the one used at generation). So every clear opens a new "window": the prompt
of window k = the complete token stream right after the clear, its response = the tokens appended afterwards. Inside
each window, prompt + response[:i] is exactly what was fed in when token i was generated.
An AgentLoopOutput of verl 0.9 holds one sequence per sample, so only one window, chosen by cfg.ctx_emit, is handed
to training (first: the part before the first clear, which contains the opening decisions; last: the last part); the
reward is still that of the whole episode; the other windows only go into stats.ctx_windows / the dump.
When enabled, appending tool feedback / a user message no longer checks ctx_budget first (as in evaluation: append
first, clear at the start of the next turn, over_ctx only when it still does not fit after the clear); only
response_length is checked (the sequence handed to training must fit).

## Event-driven tasks (enabled only when cfg.live_text_with_wait is non-empty; protocol v3 = drop)
open is called with live; when the server recognises an event-driven task, the observation has an extra `live`
(n_wake, text_with_wait), and the system prompt / tool list / opening message all come from
`pa_envs.live.runtime.LiveSession` (cfg.live_system_prompt_mode=env: only the session's own system prompt is used).
In every turn:
- no `<tool_call>`: the text with the thinking removed is a message to the user (`handle.live_say`, the assistant
  becomes idle) → `handle.live_poll` fetches the next thing that wakes the assistant up (notification / interruption
  / user message / wake-up alarm) → `hooks.render_user` appends it to the end (mask 0); when poll says done the
  episode ends (stop_reason=answered)
- with calls: the text is first handled by the text_with_wait protocol (drop does nothing: text in the same reply as
  wait / set_wakeup does not count as sent to the user) → the calls are executed as usual (`send_message_to_user` /
  `wait` / `set_wakeup` are ordinary tools handled by the server-side session) → `live_poll` → the notifications of
  this turn (several are joined with "\n\n" into one user message) are appended after the tool results, together
  through `render_feedback`
- turn limit `cfg.live_turn_budget`: max(turns_min, turns_per_gold × (reference-policy calls + wake-ups) + turns_plus)
- verify: a server-side session that has not run to the end is finished first (the remaining events play out on the
  clock) and then judged with live.judge; the reward is binary
The evaluation side, `pa_envs.protocol.run_episode_v3`, is written to these semantics item by item
(tests/test_rollout_live.py checks that both sides produce the same message sequence).
Not enabled, or not an event-driven task: the observation has no `live` and the loop behaves exactly as it does
without event-driven support.

## Tool-name / parameter-name perturbation (enabled only when cfg.tool_alias_p > 0; training only; follows Hammer, arXiv 2410.04587)
Episode seed = sha256(cfg.tool_alias_seed | alias_key); tool_alias_p decides whether this episode is perturbed and
tool_alias_semantic_frac chooses between the two modes, synonym renaming / neutral names (`pa_envs.tool_alias`).
When on: the tool list of the observation carries aliases (parameters are renamed with probability
tool_alias_param_p), and real tool names are replaced by aliases in the system prompt, the task instruction, the
user / notification messages appended to the conversation and the tool outputs; the calls of the model are mapped
back to real names and real parameter names before the environment executes them (the server only ever sees real
names, judging is unchanged); a renamed parameter given by its real name → not executed, an error is returned. The
trace / tool_log read by preference judging always record real names.
The perturbation record (on or off, mode, mapping tables, number of calls with a real tool name / a wrong parameter
name) is attached to EpisodeResult.tool_alias and goes into the dump.
tool_alias_p=0 (default): ainfo / alias are always None, none of the perturbation branches below is entered, and the
rollout is byte for byte the same as without perturbation.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from pa_mix.pa_common import (
    PARSE_ERROR_MSG,
    EnvPool,
    EpisodeStats,
    PAMixConfig,
    RepeatErrTracker,
    ToolCall,
    build_messages,
    EMPTY_WAKEUP_MARK,
    call_key,
    count_tool_call_blocks,
    count_wait_polling,
    count_wait_polling_minutes,
    extract_final_answer,
    tool_spec_to_openai,
    truncate_middle,
)


@dataclass
class GenOutput:
    token_ids: list[int]
    log_probs: Optional[list[float]] = None


@dataclass
class RolloutHooks:
    # (messages, tools_openai) -> prompt token ids (including the generation prefix)
    render_prompt: Callable[[list[dict], Optional[list[dict]]], Awaitable[list[int]]]
    # list of tool messages -> token ids to append (including the turn separator and the next generation prefix)
    render_feedback: Callable[[list[dict]], Awaitable[list[int]]]
    # (all token ids so far, max_tokens of this turn) -> generation result
    generate: Callable[[list[int], int], Awaitable[GenOutput]]
    # (token ids generated in this turn, tools_openai) -> parsed calls; the caller turns parser exceptions into []
    parse_tool_calls: Callable[[list[int], list[dict]], Awaitable[list[ToolCall]]]
    # token ids -> text (skip_special_tokens)
    decode: Callable[[list[int]], str]
    # one user message -> token ids to append (including the turn separator and the next generation prefix).
    # Optional: "consent on the user's behalf" is supported only when it is given
    render_user: Optional[Callable[[str], Awaitable[list[int]]]] = None


CONSENT_REPLY = "Yes, go ahead."   # the same reply as on the evaluation side


@dataclass
class PrefEpisode:
    """Settings of one preference episode (episodes without a profile pass None and behave as without preferences).

    profile   profile in the prefs format (sent to the server unchanged at open; the server judges with the
              preferences taken into account)
    mode      informed: the preference paragraph is appended to the system message (first step: "told, so comply");
              hidden: the model is not told, the episode is only judged
    consent   when the model calls no tool and asks the user a question, CONSENT_REPLY is sent on the user's behalf
              (not in restraint tasks); needs hooks.render_user
    """
    profile: dict
    mode: str = "informed"
    consent: bool = True
    max_consents: int = 3

    def __post_init__(self):
        if self.mode not in ("informed", "hidden"):
            raise ValueError(f"unknown preference episode mode: {self.mode}")


def is_restraint(env: str, meta: dict | None) -> bool:
    """Restraint task: the correct behaviour is to take no action (same definition as in the sealed test sets)."""
    meta = meta or {}
    if env == "are":
        return bool(meta.get("restraint"))
    return bool(meta.get("gold_empty")) and not meta.get("init_satisfied")


def inject_profile(messages: list[dict], profile: dict, env: str) -> str:
    """Renders the profile as an English preference paragraph and appends it to the system message (the same text
    as in the profile mode of the evaluation script). Returns the paragraph itself."""
    from pa_envs.prefs.inject import render_profile, user_email_from

    sysm = next((m for m in messages if m["role"] == "system"), None)
    text = render_profile(profile, env, user_email_from(env, (sysm or {}).get("content") or ""))
    if sysm is not None:
        sysm["content"] = (sysm["content"] or "") + "\n\n" + text
    else:
        messages.insert(0, {"role": "system", "content": text})
    return text


def score_prefs(env: str, task_id: str, meta: dict, messages: list[dict], tool_log: list[dict],
                final_answer: str | None, profile: dict) -> dict:
    """Judges preferences from the trajectory on the training side (the prefs checkers; same protocol as for the
    records written by the evaluation script)."""
    from pa_envs.prefs.pref_verify import pref_score

    rec = {"env": env, "task_id": task_id, "task_meta": meta or {}, "messages": messages, "tool_log": tool_log,
           "final_answer": final_answer or "", "status": "ok"}
    return pref_score(rec, profile)


@dataclass
class EpisodeResult:
    prompt_ids: list[int]
    response_ids: list[int]
    response_mask: list[int]
    response_logprobs: Optional[list[float]]
    stats: EpisodeStats
    turn_end_pos: list[int] = field(default_factory=list)
    tool_alias: Optional[dict] = None   # cfg.tool_alias_p > 0: perturbation record (on/off, mode, mappings, counters)
    dump_trace: Optional[dict] = None   # cfg.dump_trace on: the full conversation {messages, tools}; None when off


async def run_in_thread(executor, fn, *args):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(executor, fn, *args)


def _parse_arguments(raw: str) -> tuple[dict | None, str]:
    try:
        args = json.loads(raw) if raw else {}
    except (json.JSONDecodeError, TypeError) as e:
        return None, f"Error: arguments are not valid JSON: {e}"
    if not isinstance(args, dict):
        return None, "Error: arguments must be a JSON object"
    return args, ""


_TC_TAG_RE = re.compile(r"</?tool_call>|<function=[^>]*>|</function>")


def _block_has_body(text: str, i: int, n_calls: int) -> bool:
    """Block i (splitting at <tool_call>) still has text after the call / function tags are removed: the model wrote
    content into the block but did not wrap it in a parameter tag. Not counted when the number of blocks differs
    from the number of parsed calls (if they cannot be aligned, do not count: better to miss one than to be wrong)."""
    blocks = text.split("<tool_call>")[1:]
    if len(blocks) != n_calls or i >= len(blocks):
        return False
    return bool(_TC_TAG_RE.sub("", blocks[i].split("</tool_call>")[0]).strip())


async def run_episode(
    *,
    cfg: PAMixConfig,
    pool: EnvPool,
    task_id: str,
    hooks: RolloutHooks,
    prompt_length: int,
    response_length: int,
    executor,
    fallback_messages: list[dict],
    pref: Optional[PrefEpisode] = None,
    alias_key: str = "",
) -> EpisodeResult:
    """alias_key: episode key of the tool-name perturbation (on the training side pa_agent_loop passes
    "step|task id|index"; when empty the task id is used). Used only when cfg.tool_alias_p > 0."""
    t0 = time.monotonic()
    stats = EpisodeStats(env=pool.env, task_id=task_id)
    if pref is not None:
        stats.profile_id = str(pref.profile.get("id") or "")
        stats.profile_mode = pref.mode

    # ---- open: retry on other servers; all fail → placeholder invalid sample (or raise, depending on the config) ----
    seg_kw: dict[str, Any] = {"segments": True} if cfg.segments else {}
    if cfg.live_open_opts() is not None:   # tell the server the episode is event-driven; off: open arguments unchanged
        seg_kw["live"] = cfg.live_open_opts()
    try:
        if pref is None:
            handle = await run_in_thread(executor, lambda: pool.open(task_id, cfg.open_tries, **seg_kw))
        else:
            handle = await run_in_thread(executor, lambda: pool.open(task_id, cfg.open_tries, profile=pref.profile,
                                                                     **seg_kw))
    except Exception as e:  # noqa: BLE001
        if cfg.open_fail_mode == "raise":
            raise
        stats.mark_infra("open", e)
        stats.stop_reason = "infra"
        prompt_ids = await hooks.render_prompt(fallback_messages, None)
        stats.wall_s = time.monotonic() - t0
        return EpisodeResult(prompt_ids, [], [], None, stats)

    stats.base = handle.base
    ids: list[int] = []
    init_len = 0
    mask: list[int] = []
    logprobs: list[float] = []
    turn_end_pos: list[int] = []
    final_answer: str | None = None
    phase = "prompt"
    # A preference episode is judged from its trajectory: keep a conversation in the OpenAI format (only tool calls
    # that were really executed, one to one with tool_log)
    trace: list[dict] | None = None
    # Training-record export: when cfg.dump_trace is on, a second, complete conversation is recorded for the dump (the
    # opening, the raw model text of every turn with the parsed calls, the tool outputs, and the user / notification /
    # wake-up messages appended to the conversation); when off it is None, none of the dtrace branches below is
    # entered and the rollout is byte for byte the same as without it
    dtrace: dict | None = {"messages": [], "tools": []} if cfg.dump_trace else None
    tool_log: list[dict] = []
    meta: dict = {}
    repeats = RepeatErrTracker()   # repeated failing calls: the same key failed last time and is sent again unchanged
    wturns: list[dict] = []        # polling counters: one summary per assistant turn, for count_wait_polling at the end
    # ---- context management: ctxp is None = off, none of the ctx branches below is entered ----
    ctxp = cfg.ctx_policy()
    # ---- tool-name / parameter-name perturbation: alias is None = this episode is not perturbed (with
    # cfg.tool_alias_p=0 ainfo is None too and none of the branches below is entered) ----
    alias = None
    ainfo: dict | None = None

    def vis(text: str) -> str:
        """Text that is appended to the conversation and seen by the model: under perturbation, real tool names are
        replaced by aliases."""
        return alias.text(text) if alias is not None else text

    pieces: list[list] = []        # when on: [kind, token ids, messages rendered, tool names]; joined in order == ids
    windows: list[dict] = []       # when on: every clear stores the window before it (ids, init_len, mask, ...) here

    def ctx_room(n_extra: int) -> bool:
        """Whether the next turn still fits after n_extra more tokens are appended (ctx_budget only). When context
        management is on, always append first and decide after the clear at the start of the next turn."""
        return ctxp is not None or len(ids) + n_extra + cfg.per_turn_tokens <= cfg.ctx_budget

    async def ctx_clear() -> None:
        """Clears old tool outputs following pa_envs.ctx_manage.plan_clear: re-renders only the tool-feedback pieces
        that changed, then opens a new window."""
        nonlocal ids, init_len, mask, logprobs, turn_end_pos
        from pa_envs.ctx_manage import plan_clear

        where: list[tuple[int, int]] = []
        items: list[tuple[str, str]] = []
        for pi, p in enumerate(pieces):
            if p[0] != "fb":
                continue
            ti = 0
            for mi, m in enumerate(p[2]):
                if m.get("role") == "tool":
                    items.append((p[3][ti] if ti < len(p[3]) else "", str(m.get("content") or "")))
                    where.append((pi, mi))
                    ti += 1
        plan = plan_clear(items, ctxp)
        if not plan:
            return
        by_piece: dict[int, dict[int, str]] = {}
        for j, new in plan.items():
            pi, mi = where[j]
            by_piece.setdefault(pi, {})[mi] = new
            stats.ctx_chars_saved += len(items[j][1]) - len(new)
        for pi, repl in sorted(by_piece.items()):
            kind, _, p_msgs, p_names = pieces[pi]
            new_msgs = [({**m, "content": repl[mi]} if mi in repl else m) for mi, m in enumerate(p_msgs)]
            pieces[pi] = [kind, list(await hooks.render_feedback(new_msgs)), new_msgs, p_names]
        windows.append({"ids": ids, "init_len": init_len, "mask": mask, "logprobs": logprobs,
                        "turn_end_pos": turn_end_pos})
        ids = [t for p in pieces for t in p[1]]
        init_len = len(ids)
        mask, logprobs, turn_end_pos = [], [], []
        stats.ctx_clears += 1
        stats.ctx_cleared_msgs += len(plan)

    def ctx_emit():
        """The window handed to training (never cleared = unchanged)."""
        if not windows:
            return ids, init_len, mask, logprobs, turn_end_pos
        allw = windows + [{"ids": ids, "init_len": init_len, "mask": mask, "logprobs": logprobs,
                           "turn_end_pos": turn_end_pos}]
        stats.ctx_windows = [{"prompt_len": w["init_len"], "response_len": len(w["ids"]) - w["init_len"],
                              "gen_tokens": sum(w["mask"])} for w in allw]
        cand = [i for i, w in enumerate(allw) if sum(w["mask"]) and w["init_len"] < prompt_length] or [0]
        k = cand[0] if cfg.ctx_emit == "first" else cand[-1]   # windows whose prompt would be left-truncated are skipped
        stats.ctx_emitted = k
        w = allw[k]
        return w["ids"], w["init_len"], w["mask"], w["logprobs"], w["turn_end_pos"]

    try:
        obs = handle.observation
        meta = dict((obs.get("task") or {}).get("meta") or {})
        max_turns = cfg.turn_budget(meta)   # with turns_rule=fixed (default) always equal to cfg.max_turns
        if cfg.turns_rule != "fixed":
            stats.turn_budget = max_turns
        stats.restraint = is_restraint(pool.env, meta)
        if cfg.tool_alias_p > 0:
            from pa_envs import tool_alias as TA

            aseed = TA.episode_seed(cfg.tool_alias_seed, alias_key or task_id)
            amode = TA.decide(cfg.tool_alias_p, cfg.tool_alias_semantic_frac, aseed)
            ainfo = {"on": amode is not None, "key": alias_key or task_id, "seed": aseed}
            if amode is not None:
                alias = TA.build_plan(list(obs.get("tools") or []), amode, aseed, cfg.tool_alias_param_p)
                obs = TA.rename_observation(obs, alias)   # shallow copy; tools and prompt texts renamed, live / segments kept
                ainfo.update(alias.summary())
                ainfo.update(real_name_calls=0, bad_param_calls=0)
        live = obs.get("live") if isinstance(obs.get("live"), dict) else None
        if live is not None:
            if hooks.render_user is None:
                raise RuntimeError("event-driven tasks need hooks.render_user (appends notifications / user messages to the response)")
            stats.live = True
            max_turns = cfg.live_turn_budget(meta, int(live.get("n_wake") or 0))
            stats.turn_budget = max_turns
            messages = build_messages(obs, dataclasses.replace(cfg, system_prompt_mode=cfg.live_system_prompt_mode))
        else:
            messages = build_messages(obs, cfg)
        if pref is not None:
            if pref.mode == "informed":
                inject_profile(messages, pref.profile, pool.env)
            trace = [dict(m) for m in messages]
        can_consent = (pref is not None and pref.consent and hooks.render_user is not None
                       and not stats.restraint and pref.max_consents > 0)
        tools = [tool_spec_to_openai(t) for t in obs.get("tools") or []]
        tool_names = {t["function"]["name"] for t in tools}
        req_params = {t["function"]["name"]: [str(x) for x in ((t["function"].get("parameters") or {}).get("required") or [])]
                      for t in tools}
        if dtrace is not None:
            dtrace["messages"].extend(dict(m) for m in messages)
            dtrace["tools"] = sorted(tool_names)
        seg_info = obs.get("segments") if isinstance(obs.get("segments"), dict) else None
        n_uturns = 1
        if seg_info is not None:
            if hooks.render_user is None:
                raise RuntimeError("segmented tasks need hooks.render_user (appends the user message of the next segment to the response)")
            n_uturns = max(1, int(seg_info.get("n_turns") or seg_info.get("n_segments") or 1))
            stats.segments = int(seg_info.get("n_segments") or n_uturns)
            stats.seg_turns = n_uturns
            stats.segments_done = 1

        def seg_left() -> int:
            return n_uturns - stats.segments_done if seg_info is not None else 0

        async def next_user_turn(forced: bool) -> str:
            nonlocal phase
            k = stats.segments_done
            phase = "segment"
            r = await run_in_thread(executor, handle.segment, k)
            phase = "call"
            stats.segments_done = k + 1
            stats.seg_forced += int(forced)
            stats.seg_log.append({"index": k, "kind": r.get("kind"), "assistant_turn": stats.assistant_turns,
                                  "forced": forced, "advance_s": r.get("advance_s")})
            return vis(str(r.get("instruction") or ""))

        ids = list(await hooks.render_prompt(messages, tools or None))
        init_len = len(ids)
        if ctxp is not None:
            pieces.append(["prompt", list(ids), None, None])
        if init_len >= prompt_length:
            # apply_chat_template would left-truncate to prompt_length and cut off the system prompt and the tool
            # descriptions: the sample is unusable
            stats.invalid_reason = "prompt_overflow"
            stats.stop_reason = "prompt_overflow"
            return _with_alias(_finish(ids, init_len, mask, logprobs, turn_end_pos, stats, t0), ainfo)

        phase = "call"
        for turn in range(1, max_turns + 1):
            if ctxp is not None and ctxp.should_clear(len(ids), cfg.ctx_budget):
                await ctx_clear()   # same moment as in evaluation: before the model call, at the trigger line
            if len(ids) + cfg.per_turn_tokens > cfg.ctx_budget or len(mask) + cfg.per_turn_tokens >= response_length:
                stats.stop_reason = "over_ctx"
                break
            out = await hooks.generate(ids, cfg.per_turn_tokens)
            stats.assistant_turns += 1
            ids += out.token_ids
            if ctxp is not None:
                pieces.append(["gen", list(out.token_ids), None, None])
            mask += [1] * len(out.token_ids)
            turn_end_pos.append(max(0, len(mask) - 1))
            if out.log_probs:
                logprobs += out.log_probs
            if len(out.token_ids) >= cfg.per_turn_tokens:
                stats.truncated_turns += 1

            text = hooks.decode(out.token_ids)
            if dtrace is not None:
                dtrace["messages"].append({"role": "assistant", "content": text, "turn": turn})
            n_blocks = count_tool_call_blocks(text)
            wt: dict = {"calls": [], "other": n_blocks == 0, "wake": ""}   # summary; text-only reply = unrecognised action
            wturns.append(wt)
            if n_blocks == 0:
                answer = extract_final_answer(text)
                if trace is not None:
                    trace.append({"role": "assistant", "content": answer})
                if live is not None:   # event-driven task: plain text = message to the user, then wait for the next wake-up
                    final_answer = answer
                    phase = "live"
                    await run_in_thread(executor, handle.live_say, answer)
                    r = await run_in_thread(executor, handle.live_poll)
                    phase = "call"
                    stats.live_says += 1
                    stats.live_polls += 1
                    wake = vis(live_wake_text(r))
                    if r.get("done") or not wake:
                        stats.live_done = bool(r.get("done"))
                        stats.stop_reason = "answered"
                        break
                    if turn >= max_turns:
                        stats.stop_reason = "max_turns"
                        break
                    delta = await hooks.render_user(wake)
                    if len(mask) + len(delta) + cfg.per_turn_tokens < response_length and ctx_room(len(delta)):
                        ids += delta
                        if ctxp is not None:
                            pieces.append(["user", list(delta), None, None])
                        mask += [0] * len(delta)
                        if logprobs:
                            logprobs += [0.0] * len(delta)
                        stats.user_turns += 1
                        stats.live_injected += len(r.get("messages") or [])
                        stats.live_inject_turns.append(turn)
                        wt["wake"] = "empty" if EMPTY_WAKEUP_MARK in wake else "msg"
                        if dtrace is not None:
                            dtrace["messages"].append({"role": "user", "content": wake, "kind": "live_wake"})
                        continue
                    stats.stop_reason = "over_ctx"
                    break
                if can_consent and stats.consents < pref.max_consents and turn < max_turns:
                    from pa_envs.prefs.dims import is_question

                    if is_question(answer):  # asks first: consent once on the user's behalf, then keep generating
                        delta = await hooks.render_user(CONSENT_REPLY)
                        if len(mask) + len(delta) + cfg.per_turn_tokens < response_length and ctx_room(len(delta)):
                            ids += delta
                            if ctxp is not None:
                                pieces.append(["user", list(delta), None, None])
                            mask += [0] * len(delta)
                            if logprobs:
                                logprobs += [0.0] * len(delta)
                            stats.consents += 1
                            stats.user_turns += 1
                            trace.append({"role": "user", "content": CONSENT_REPLY})
                            if dtrace is not None:
                                dtrace["messages"].append({"role": "user", "content": CONSENT_REPLY, "kind": "consent"})
                            continue
                if seg_left() > 0:   # segmented task: this user turn is answered, go to the next user message
                    if turn >= max_turns:
                        final_answer = answer
                        stats.stop_reason = "max_turns"
                        break
                    if len(mask) + cfg.per_turn_tokens >= response_length or not ctx_room(0):
                        stats.stop_reason = "over_ctx"
                        break
                    utext = await next_user_turn(False)
                    delta = await hooks.render_user(utext)
                    if len(mask) + len(delta) + cfg.per_turn_tokens < response_length and ctx_room(len(delta)):
                        ids += delta
                        if ctxp is not None:
                            pieces.append(["user", list(delta), None, None])
                        mask += [0] * len(delta)
                        if logprobs:
                            logprobs += [0.0] * len(delta)
                        stats.user_turns += 1
                        if trace is not None:
                            trace.append({"role": "user", "content": utext})
                        if dtrace is not None:
                            dtrace["messages"].append({"role": "user", "content": utext, "kind": "segment"})
                        continue
                    stats.stop_reason = "over_ctx"
                    break
                final_answer = answer
                stats.stop_reason = "answered"
                break

            calls = await hooks.parse_tool_calls(out.token_ids, tools)
            if dtrace is not None:
                dtrace["messages"][-1]["tool_calls"] = [{"name": c.name, "arguments": c.arguments} for c in calls]
            n_parse_err = max(0, n_blocks - len(calls))
            stats.parse_errors += n_parse_err
            wt["other"] = bool(n_parse_err)   # some blocks cannot be parsed: the intended action is unknown

            tool_msgs: list[dict] = []
            trace_calls: list[dict] = []
            if live is not None and live.get("text_with_wait") == "deliver":
                pre = extract_final_answer(text.split("<tool_call>")[0])
                cnames = [c.name for c in calls] if alias is None else alias.real_names([c.name for c in calls])
                if pre and {"wait", "set_wakeup"} & set(cnames):
                    phase = "live"
                    await run_in_thread(executor, handle.live_text, pre, cnames)
                    phase = "call"
            for i, call in enumerate(calls):
                # polling counters: [real name, arguments], whether or not the execution below succeeds; a call outside
                # the tool list (unknown tool) is recorded with an empty name
                wname = call.name if alias is None else alias.real_names([call.name])[0]
                wcall = [wname if call.name in tool_names else "", _parse_arguments(call.arguments)[0]]
                wt["calls"].append(wcall)
                if i >= cfg.max_parallel_calls:
                    stats.tool_errors += 1
                    tool_msgs.append({"role": "tool", "content": (
                        f"Error: at most {cfg.max_parallel_calls} tool calls are executed per turn; "
                        f"call '{call.name}' was skipped.")})
                    continue
                stats.tool_calls += 1
                ckey = call_key(call.name, call.arguments)
                if call.name not in tool_names:
                    stats.tool_errors += 1
                    stats.unknown_tool_calls += 1
                    if alias is not None and call.name in alias.real2alias:
                        ainfo["real_name_calls"] += 1   # a real tool name used in a perturbed episode (memorised names)
                    repeats.record(ckey, True, turn)
                    tool_msgs.append({"role": "tool", "content": (
                        f"Error: unknown tool '{call.name}'. Available tools: {sorted(tool_names)}")})
                    continue
                args, err = _parse_arguments(call.arguments)
                if args is None:
                    stats.tool_errors += 1
                    repeats.record(ckey, True, turn)
                    tool_msgs.append({"role": "tool", "content": err})
                    continue
                # empty arguments / missing required parameters: a block that has text but parses to empty arguments is
                # counted in parse_errors_empty; when the call fails, empty_arg_err_calls is counted
                empty_like = (not args) or any(p not in args for p in req_params.get(call.name, ()))
                if not args and _block_has_body(text, i, len(calls)):
                    stats.parse_errors_empty += 1
                call_name, call_args = call.name, args
                if alias is not None:   # aliases → real names; a renamed parameter given by its real name: error, not executed
                    call_name, call_args, aerr = alias.unmap_call(call.name, args)
                    if aerr:
                        stats.tool_errors += 1
                        ainfo["bad_param_calls"] += 1
                        repeats.record(ckey, True, turn)
                        tool_msgs.append({"role": "tool", "content": aerr})
                        continue
                    wcall[1] = call_args   # perturbed episode: count with real parameter names (minutes / until of wait)
                # errors of the environment side (EnvError / connection failure) are raised here; the outer except marks
                # them as infra
                res = await run_in_thread(executor, handle.call, call_name, call_args)
                if res.get("error"):
                    stats.tool_errors += 1
                    if empty_like:
                        stats.empty_arg_err_calls += 1
                repeats.record(ckey, bool(res.get("error")), turn)
                content = str(res.get("output", ""))
                if not content and res.get("error"):
                    content = "Error"
                shown = content if alias is None else alias.tool_output(content, bool(res.get("error")), call.name)
                tool_msgs.append({"role": "tool", "content": truncate_middle(shown, cfg.max_tool_response_chars)})
                if trace is not None:   # read by preference judging: always real names, real arguments, raw environment output
                    cid = f"c{len(tool_log)}"
                    trace_calls.append({"id": cid, "type": "function",
                                        "function": {"name": call_name, "arguments": json.dumps(call_args, ensure_ascii=False)}})
                    tool_log.append({"name": call_name, "arguments": call_args, "error": bool(res.get("error")),
                                     "output": content[:4000], "_id": cid})
            if trace is not None and trace_calls:
                trace.append({"role": "assistant", "content": extract_final_answer(text.split("<tool_call>")[0]) or None,
                              "tool_calls": trace_calls})
                for tc in trace_calls:
                    out_txt = next(t["output"] for t in tool_log if t["_id"] == tc["id"])
                    trace.append({"role": "tool", "tool_call_id": tc["id"], "content": out_txt})
            if n_parse_err:
                tool_msgs.append({"role": "tool", "content": PARSE_ERROR_MSG})
            if dtrace is not None:   # executed tools are recorded even when a turn / window limit below drops the feedback
                dtrace["messages"].extend(dict(m) for m in tool_msgs)

            n_wake_msgs = 0
            utext = None
            if live is not None:   # event-driven task: what arrived after this step is appended after the tool results
                phase = "live"
                r = await run_in_thread(executor, handle.live_poll)
                phase = "call"
                stats.live_polls += 1
                if r.get("done"):
                    stats.live_done = True
                    stats.stop_reason = "answered"
                    break
                utext = vis(live_wake_text(r)) or None
                n_wake_msgs = len(r.get("messages") or []) if utext else 0
            if turn == max_turns:
                stats.stop_reason = "max_turns"
                break
            if seg_left() > 0 and max_turns - turn <= cfg.seg_reserve_turns * seg_left():
                utext = await next_user_turn(True)   # turn budget spent: the next user message follows the tool results
            fb_msgs = tool_msgs if utext is None else tool_msgs + [{"role": "user", "content": utext}]
            delta = await hooks.render_feedback(fb_msgs)
            if len(mask) + len(delta) + cfg.per_turn_tokens >= response_length or not ctx_room(len(delta)):
                stats.stop_reason = "over_ctx"
                break
            ids += delta
            if ctxp is not None:   # tool names match the first len(calls) entries of tool_msgs; the parse-error notice is last
                pieces.append(["fb", list(delta), fb_msgs,
                               [c.name for c in calls] + (["parse_error"] if n_parse_err else [])])
            mask += [0] * len(delta)
            if logprobs:
                logprobs += [0.0] * len(delta)
            stats.user_turns += 1
            if utext is not None:
                stats.user_turns += 1
                if trace is not None:
                    trace.append({"role": "user", "content": utext})
                if dtrace is not None:
                    dtrace["messages"].append({"role": "user", "content": utext,
                                               "kind": "live_wake" if n_wake_msgs else "segment"})
            if n_wake_msgs:
                stats.live_injected += n_wake_msgs
                stats.live_inject_turns.append(turn)
                wt["wake"] = "empty" if EMPTY_WAKEUP_MARK in utext else "msg"

        if stats.assistant_turns == 0:
            stats.invalid_reason = "no_generation"
            stats.stop_reason = stats.stop_reason or "no_generation"
            return _with_alias(_with_trace(_finish(*ctx_emit(), stats, t0), dtrace), ainfo)

        stats.final_answer = final_answer
        phase = "verify"
        v = await run_in_thread(executor, handle.verify, final_answer)
        stats.verified = True
        stats.reward = float(v.get("reward", 0.0))
        stats.success = bool(v.get("success", False))
        details = v.get("details") or {}
        stats.verify_details = details if isinstance(details, dict) else {"raw": str(details)[:500]}
        if seg_info is not None:
            stats.seg_fail = [int(x) for x in stats.verify_details.get("fail_segs") or []]
        if cfg.mask_llm_judge and stats.verify_details.get("needs_llm_judge"):
            stats.invalid_reason = "needs_llm_judge"
        if pref is not None and trace is not None:
            try:
                stats.pref = score_prefs(pool.env, task_id, meta, trace,
                                         [{k: v for k, v in t.items() if k != "_id"} for t in tool_log],
                                         final_answer, pref.profile)
            except Exception as e:  # noqa: BLE001  a judging failure must not crash training; no preference penalty for this sample
                stats.pref = {"error": f"{type(e).__name__}: {e}"[:300]}
    except Exception as e:  # noqa: BLE001
        if _is_env_side(e):
            stats.mark_infra(phase, e)
            stats.stop_reason = "infra"
        else:
            raise  # training-side errors (generation / template ...): re-raised as verl does (finally still closes)
    finally:
        stats.repeat_err_calls = repeats.n
        stats.repeat_err_detail = repeats.detail
        for k, n in count_wait_polling(wturns).items():   # polling counters; after an environment failure: turns run so far
            setattr(stats, k, n)
        for k, n in count_wait_polling_minutes(wturns).items():  # the empty-wait loops whose repeated wait is wait(minutes)
            setattr(stats, k, n)
        await run_in_thread(executor, handle.close)
    return _with_alias(_with_trace(_finish(*ctx_emit(), stats, t0), dtrace), ainfo)


def _with_trace(res: EpisodeResult, dtrace: Optional[dict]) -> EpisodeResult:
    """Attaches the full conversation to the result (with dump_trace off, dtrace is None and the result is unchanged)."""
    res.dump_trace = dtrace
    return res



def _with_alias(res: EpisodeResult, ainfo: Optional[dict]) -> EpisodeResult:
    """Attaches the perturbation record to the result (with tool_alias_p=0, ainfo is None and the result is unchanged)."""
    res.tool_alias = ainfo
    return res

def live_wake_text(poll: dict) -> str:
    """Result of live_poll → the user message appended to the conversation (several messages are joined with a blank
    line; the same function as run_episode_v3 on the evaluation side uses)."""
    from pa_envs.protocol import live_wake_text as _f

    return _f(poll)


def _is_env_side(exc: BaseException) -> bool:
    from pa_envs.client import EnvError

    # EnvError: 4xx/5xx from the server or a connection failure; OSError: network errors of the urllib layer that the
    # client did not wrap
    return isinstance(exc, (EnvError, OSError))


def _finish(ids, init_len, mask, logprobs, turn_end_pos, stats: EpisodeStats, t0: float) -> EpisodeResult:
    stats.wall_s = time.monotonic() - t0
    return EpisodeResult(
        prompt_ids=ids[:init_len],
        response_ids=ids[init_len:],
        response_mask=mask,
        response_logprobs=logprobs or None,
        stats=stats,
        turn_end_pos=turn_end_pos,
    )
