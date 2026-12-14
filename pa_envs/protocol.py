"""Evaluation and training protocol: the **single** set of values and rules shared by the training launcher and
the evaluation entry points.

Why it exists: the two sides used to have their own defaults, and these did not agree:
    tool list         evaluation: every tool of the task group (103 for a single-segment task, descriptions cut
                      to 400 characters); training: trimmed per task (the five standard apps + the apps the task
                      uses, at most 40 tools)
    tool output       evaluation: only the first 2000 characters; training: truncated in the middle to 8000
    turn limit        evaluation: 50 for a single-segment task, 2 × gold + 6 per segment for a segmented task;
                      training: 40 for the whole episode, with 4 turns reserved for every later segment
    system prompt     evaluation: the task's own + BLIND_SUFFIX; training: DEFAULT_SYSTEM_PROMPT + the task's own
    calls per turn    evaluation: unlimited; training: at most 8 are executed, the rest get an error
    clearing old tool outputs   off by default on both sides; the window was 32768 on both sides
This module turns the unified protocol (protocol v3) into something executable:

    values      `protocol_v3.env` (same directory, KEY=VALUE; the training launcher reads it line by line and
                exports it to the runtime environment of the rollout workers; this module reads the same file)
    rules       `task_tool_names` (tool list; the training server `evolve.pool_server.PoolEnv` calls it too),
                `turn_budget` (turn limit per task), `truncate_middle` and `system_text` (character for character
                the same as their training-side counterparts; `system_text` is the system-prompt mode "both");
                old tool outputs are cleared by `pa_envs.ctx_manage` (shared by both sides anyway)
    evaluation  `solve_v3`: a message-level episode loop that follows the semantics of the training rollout item
                by item (the exact error text for an unknown tool / arguments that are not a JSON object / more
                calls than allowed per turn, the hint after a parse failure, segmented tasks advance their user
                turns through the same `SegSession` as the server, before the turns run out a reserve is kept for
                every later segment and the next segment is forced, a context that no longer fits is judged as
                over_ctx instead of raising). `gate_harden.solve_once(..., protocol=...)` delegates to it.

    driver      `run_episode_v3(env, task_id, chat, proto)`: given a "send a request, get a reply" function and a
                task, runs the whole episode and returns the judging result and statistics. It goes through the
                environment service (the same server processes as training, or an in-process EnvService).
                Event-driven tasks (live), segmented tasks and the three external task sources (AppWorld /
                Automation-Pro / LegoEnv) all use it; the semantics follow the training rollout item by item
                (including the event-driven branch).

**No protocol is selected by default**: `load_protocol(None)` / an unset `PA_PROTOCOL` returns None and every
caller takes the legacy path, whose behaviour is byte-for-byte what it was before this module existed.

Differences between the two sides that remain and that this module cannot remove: training appends to the history
token by token, evaluation re-renders the whole conversation through the chat API every turn; the sampling
temperature is 1.0 in training and 0.7 in evaluation (the measurement setting; deliberately not unified); tool
calls are parsed by the trainer's qwen3_coder parser in training and by vLLM's qwen3_coder parser in evaluation.
Depends only on the standard library (so does `ctx_manage`).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PROTOCOL_FILES = {"v3": HERE / "protocol_v3.env"}

STD_APPS = ("Calendar", "Contacts", "Emails", "Messages", "Files")

# Character for character the same as the constants of the same name on the training side.
DEFAULT_SYSTEM_PROMPT = (
    "You are a personal assistant that completes the user's request by calling the provided tools. "
    "Call tools as needed, one step at a time, and read each tool response carefully. "
    "When the request has been fully handled, reply to the user with a brief final answer "
    "and do not call any more tools. If the user asked a question, include the answer in your final reply."
)
PARSE_ERROR_MSG = (
    "Error: your tool call could not be parsed. Use exactly this format:\n"
    "<tool_call>\n<function=FUNCTION_NAME>\n<parameter=PARAM_NAME>\nvalue\n</parameter>\n</function>\n</tool_call>"
)
CTX_ERR = "maximum context length"


# ============================================================================== values file
def read_env_file(path: str | Path) -> dict[str, str]:
    """Read KEY=VALUE lines (`#` starts a comment, blank lines are skipped, surrounding whitespace and one pair of
    matching quotes are stripped from the value). No shell expansion of any kind; a key must be an upper-case name
    starting with PA_."""
    out: dict[str, str] = {}
    for n, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if "=" not in line:
            raise ValueError(f"{path}:{n} is not KEY=VALUE: {raw!r}")
        k, v = (x.strip() for x in line.split("=", 1))
        if not (k.startswith("PA_") and k.replace("_", "").isalnum() and k.upper() == k):
            raise ValueError(f"{path}:{n} a key must be an upper-case name starting with PA_: {k!r}")
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        if k in out:
            raise ValueError(f"{path}:{n} duplicate key: {k}")
        out[k] = v
    return out


@dataclass(frozen=True)
class Protocol:
    name: str
    values: dict = field(default_factory=dict, compare=False, repr=False)   # the file as read (what the launcher exports)
    tools: str = "task"                  # task: trimmed per task (same as PA_POOL_TOOLS=task in training) | all
    tool_chars: int = 8000               # tool output is truncated in the middle to this many characters
    max_parallel_calls: int = 8
    per_turn_tokens: int = 2048
    max_turns: int = 40                  # turn limit when the number of reference steps is unknown (PA_MAX_TURNS)
    turns_rule: str = "gold"             # gold: max(turns_min, turns_per_gold × reference steps + turns_plus) | fixed: max_turns
    turns_min: int = 30
    turns_per_gold: int = 2
    turns_plus: int = 10
    seg_reserve_turns: int = 4
    system_prompt_mode: str = "both"
    ctx_mode: str = "clear_tool"
    ctx_trigger_frac: float = 0.75
    ctx_trigger_tokens: int = 0
    ctx_keep_recent: int = 5
    ctx_min_chars: int = 200
    ctx_emit: str = "first"
    eval_window: int = 65536
    train_ctx_budget: int = 32768
    eval_temperature: float = 0.7
    thinking: str = "off"
    # ---- event-driven tasks and external tasks (keys are only added; the values of the keys above never change) ----
    live_text_with_wait: str = "drop"    # text in the same reply as wait / set_wakeup does not count as sent to the user
    live_out_clip: int = 0               # no clipping of tool output inside an event-driven session (≤0); tool_chars applies
    live_system_prompt_mode: str = "env"  # event-driven tasks use only the session's own system prompt
    live_turns_rule: str = "gold_wake"   # max(turns_min, turns_per_gold × (reference-policy calls + wake-ups) + turns_plus)
    legoenv_lenient_args: int = 1        # LegoEnv: an optional argument given as "None" / "null" counts as not given
    ap_judge: str = "ours_v2"            # judge variant for Automation-Pro (adapter argument judge=)
    legoenv_judge: str = "ours_v1"       # judge variant for LegoEnv: upstream assertions + a check for extra writes
    train_ctx_budget_long: int = 65536   # training window when the training set has event-driven / long external tasks

    def live_open_opts(self) -> dict:
        return {"text_with_wait": self.live_text_with_wait, "out_clip": self.live_out_clip}

    def live_turn_budget(self, meta: dict | None, n_wake: int) -> int:
        if self.live_turns_rule == "fixed":
            return int(self.max_turns)
        return live_turn_budget(meta, n_wake, lo=self.turns_min, per=self.turns_per_gold, plus=self.turns_plus)

    def env_kwargs(self, env: str) -> dict:
        """Protocol-dependent constructor arguments for starting a server / building an instance of one of the three
        external environments (used by the env spec of the training side and by the evaluation side alike).

        The main reward is binary (done, with no unrequested extra action = 1). reward_mode=binary is written out
        for all three because the AppWorld adapter defaults to fraction."""
        if env == "legoenv":
            return {"reward_mode": "binary", "lenient_args": bool(self.legoenv_lenient_args), "judge": self.legoenv_judge}
        if env == "automation_pro":
            return {"reward_mode": "binary", "judge": self.ap_judge}
        if env == "appworld":
            return {"reward_mode": "binary"}
        return {}

    def ctx_policy(self):
        from pa_envs.ctx_manage import CtxPolicy
        return CtxPolicy(mode=self.ctx_mode, trigger_frac=self.ctx_trigger_frac, trigger_tokens=self.ctx_trigger_tokens,
                         keep_recent=self.ctx_keep_recent, min_chars=self.ctx_min_chars).validate()

    def turn_budget(self, task_or_meta: dict | None) -> int:
        return turn_budget(task_or_meta, rule=self.turns_rule, lo=self.turns_min, per=self.turns_per_gold,
                           plus=self.turns_plus, fallback=self.max_turns)

    def summary(self) -> dict:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__ if k != "values"}
        d["file"] = str(PROTOCOL_FILES.get(self.name, ""))
        return d


_KEYS = {   # key in the file → Protocol field and type
    "PA_POOL_TOOLS": ("tools", str), "PA_MAX_TOOL_RESPONSE_CHARS": ("tool_chars", int),
    "PA_MAX_PARALLEL_CALLS": ("max_parallel_calls", int), "PA_PER_TURN_TOKENS": ("per_turn_tokens", int),
    "PA_MAX_TURNS": ("max_turns", int), "PA_TURNS_RULE": ("turns_rule", str), "PA_TURNS_MIN": ("turns_min", int),
    "PA_TURNS_PER_GOLD": ("turns_per_gold", int), "PA_TURNS_PLUS": ("turns_plus", int),
    "PA_SEG_RESERVE_TURNS": ("seg_reserve_turns", int), "PA_SYSTEM_PROMPT_MODE": ("system_prompt_mode", str),
    "PA_CTX_MODE": ("ctx_mode", str), "PA_CTX_TRIGGER_FRAC": ("ctx_trigger_frac", float),
    "PA_CTX_TRIGGER_TOKENS": ("ctx_trigger_tokens", int), "PA_CTX_KEEP_RECENT": ("ctx_keep_recent", int),
    "PA_CTX_MIN_CHARS": ("ctx_min_chars", int), "PA_CTX_EMIT": ("ctx_emit", str),
    "PA_EVAL_WINDOW": ("eval_window", int), "PA_TRAIN_CTX_BUDGET": ("train_ctx_budget", int),
    "PA_EVAL_TEMPERATURE": ("eval_temperature", float), "PA_THINKING": ("thinking", str),
    "PA_LIVE_TEXT_WITH_WAIT": ("live_text_with_wait", str), "PA_LIVE_OUT_CLIP": ("live_out_clip", int),
    "PA_LIVE_SYSTEM_PROMPT_MODE": ("live_system_prompt_mode", str), "PA_LIVE_TURNS_RULE": ("live_turns_rule", str),
    "PA_LEGOENV_LENIENT_ARGS": ("legoenv_lenient_args", int), "PA_AP_JUDGE": ("ap_judge", str),
    "PA_LEGOENV_JUDGE": ("legoenv_judge", str),
    "PA_TRAIN_CTX_BUDGET_LONG": ("train_ctx_budget_long", int),
}


def load_protocol(name: str | None) -> Protocol | None:
    """None / "" / "legacy" → None (the legacy path); "v3" → read protocol_v3.env. An unknown name raises."""
    if not name or name == "legacy":
        return None
    if name not in PROTOCOL_FILES:
        raise ValueError(f"unknown protocol {name!r} (available: legacy | {' | '.join(PROTOCOL_FILES)})")
    vals = read_env_file(PROTOCOL_FILES[name])
    unknown = sorted(set(vals) - set(_KEYS))
    if unknown:
        raise ValueError(f"{PROTOCOL_FILES[name]} has unknown keys: {unknown}")
    kw = {f: typ(vals[k]) for k, (f, typ) in _KEYS.items() if k in vals}
    p = Protocol(name=name, values=dict(vals), **kw)
    if p.tools not in ("task", "all"):
        raise ValueError(f"PA_POOL_TOOLS must be task|all: {p.tools}")
    if p.turns_rule not in ("gold", "fixed"):
        raise ValueError(f"PA_TURNS_RULE must be gold|fixed: {p.turns_rule}")
    if p.system_prompt_mode != "both":
        raise ValueError("the evaluation side implements only PA_SYSTEM_PROMPT_MODE=both (the training default)")
    if p.live_text_with_wait not in ("drop", "deliver"):
        raise ValueError(f"PA_LIVE_TEXT_WITH_WAIT must be drop|deliver: {p.live_text_with_wait}")
    if p.live_system_prompt_mode not in ("env", "both"):
        raise ValueError(f"PA_LIVE_SYSTEM_PROMPT_MODE must be env|both: {p.live_system_prompt_mode}")
    if p.live_turns_rule not in ("gold_wake", "fixed"):
        raise ValueError(f"PA_LIVE_TURNS_RULE must be gold_wake|fixed: {p.live_turns_rule}")
    p.ctx_policy()
    return p


def protocol_from_env(env: dict | None = None) -> Protocol | None:
    e = os.environ if env is None else env
    return load_protocol((e.get("PA_PROTOCOL") or "").strip() or None)


# ============================================================================== rules (shared by both sides)
def n_gold_of(task_or_meta: dict | None) -> int | None:
    """Number of reference steps: meta.gold_n_actions of the task (present in observation.task.meta on the training
    side); if it is missing, count gold_actions."""
    if not isinstance(task_or_meta, dict):
        return None
    meta = task_or_meta.get("meta") if isinstance(task_or_meta.get("meta"), dict) else task_or_meta
    v = meta.get("gold_n_actions")
    if v is None and isinstance(task_or_meta.get("gold_actions"), list):
        v = len(task_or_meta["gold_actions"])
    if v is None:
        v = meta.get("gold_num_api_calls")   # AppWorld: number of API calls of the reference solution (name in the adapter's meta)
    try:
        v = int(v)
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def turn_budget(task_or_meta: dict | None, *, rule: str = "gold", lo: int = 30, per: int = 2, plus: int = 10,
                fallback: int = 40) -> int:
    """Limit on the number of assistant turns in one episode. gold: max(lo, per × reference steps + plus); when the
    number of reference steps is unknown (other environments, generic data), fallback is used."""
    if rule == "fixed":
        return int(fallback)
    n = n_gold_of(task_or_meta)
    if n is None:
        return int(fallback)
    return max(int(lo), int(per) * n + int(plus))


def live_turn_budget(task_or_meta: dict | None, n_wake: int, *, lo: int = 30, per: int = 2, plus: int = 10) -> int:
    """Turn limit of an event-driven task: max(lo, per × (reference-policy calls + wake-ups) + plus). The number of
    reference-policy calls is meta.gold_n_actions; wake-ups = number of events whose notify is not False
    (observation.live.n_wake from the server). Every wake-up needs at least one turn to read and one to reply."""
    return max(int(lo), int(per) * ((n_gold_of(task_or_meta) or 0) + int(n_wake)) + int(plus))


def live_wake_text(poll: dict) -> str:
    """Result of live_poll → the single user message appended to the conversation (several messages are joined by a
    blank line). Shared by the training rollout and the evaluation driver."""
    return "\n\n".join(str(m.get("content") or "") for m in (poll or {}).get("messages") or [] if m.get("content"))


def task_apps(task: dict) -> set[str]:
    apps = set(((task.get("meta") or {}).get("segmented") or {}).get("apps") or [])
    return apps | {a["name"].split("__")[0] for a in task.get("gold_actions") or []}


def task_tool_names(all_names: list[str], task: dict) -> list[str]:
    """Trim the tool list per task: the five standard apps + the generated apps used by the task's gold /
    meta.segmented.apps; above 40 tools, rarely used tools that gold does not call are removed in the order of
    segment_tasks.TRIM_TOOLS. The order follows all_names. PoolEnv.reset of the training server calls this very
    function."""
    from pa_envs.evolve.segment_tasks import MAX_TOOLS, TRIM_TOOLS
    apps = set(STD_APPS) | task_apps(task)
    names = [n for n in all_names if n.split("__")[0] in apps]
    used = {a["name"] for a in task.get("gold_actions") or []}
    for name in TRIM_TOOLS:
        if len(names) <= MAX_TOOLS:
            break
        if name not in used:
            names = [n for n in names if n != name]
    return names


def truncate_middle(text: str, limit: int) -> str:
    """Keep the first and the last limit // 2 characters with a marker in between. Character for character the same
    as truncate_middle on the training side."""
    if limit <= 0 or len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n...(truncated {len(text) - 2 * half} chars)...\n{text[-half:]}"


def system_text(env_system_prompt: str | None) -> str:
    """System prompt as the training side builds it (mode=both): the default instructions + the environment's own,
    separated by a blank line."""
    return "\n\n".join(x for x in (DEFAULT_SYSTEM_PROMPT.strip(), (env_system_prompt or "").strip()) if x)


def openai_function(spec_name: str, description: str | None, parameters: Any) -> dict:
    """The `function` part of an OpenAI tool spec, the same as on the training side (full description; type /
    properties filled in when missing)."""
    params = dict(parameters) if isinstance(parameters, dict) else {}
    params.setdefault("type", "object")
    params.setdefault("properties", {})
    return {"name": spec_name, "description": description or "", "parameters": params}


def eval_tool_specs(env, task: dict, proto: Protocol) -> list[dict]:
    """Tool list given to the model on the evaluation side (function dicts of the chat API); identical to the
    training side's observation.tools after conversion to the OpenAI format."""
    if env._apps is None:
        env._build()
    full = list(getattr(env, "_all_specs", None) or env._specs)
    names = task_tool_names([s.name for s in full], task) if proto.tools == "task" else [s.name for s in full]
    keep = set(names)
    return [openai_function(s.name, s.description, s.parameters) for s in full if s.name in keep]


def _parse_arguments(raw: Any) -> tuple[dict | None, str]:
    """Same as in the training rollout: not JSON → the exact error text; not an object → the exact error text."""
    if isinstance(raw, dict):
        return raw, ""
    try:
        args = json.loads(raw) if raw else {}
    except (json.JSONDecodeError, TypeError) as e:
        return None, f"Error: arguments are not valid JSON: {e}"
    if not isinstance(args, dict):
        return None, "Error: arguments must be a JSON object"
    return args, ""


# ============================================================================== evaluation-side episode loop
def solve_v3(env, task: dict, llm, proto: Protocol, *, temperature: float | None = None, ctx_policy=None,
             counter=None) -> dict:
    """Solve a task once under the protocol (fresh context). The returned fields are compatible with the legacy
    return value of gate_harden.solve_once (success / calls / failed / answer ...), plus protocol / stop_reason /
    turns / max_turns / tool_errors / unknown_tool_calls / parse_errors / over_ctx / n_tools / ctx.

    counter: function that counts tokens (default: vLLM /tokenize, window = proto.eval_window); unit tests pass a
    fake one."""
    from pa_envs.ctx_manage import EvalCtx, VllmTokenCounter
    from pa_envs.evolve.seg_session import SegSession, is_segmented

    temperature = proto.eval_temperature if temperature is None else temperature
    policy = proto.ctx_policy() if ctx_policy is None else ctx_policy.validate()
    window = int(proto.eval_window)
    if counter is None:
        counter = VllmTokenCounter(llm, window=window)
    ctx = EvalCtx(policy=policy, count=counter, window=window)   # tokens are counted even when clearing is off: over_ctx needs it

    seg = SegSession(env, task, allow_stop=True) if is_segmented(task) else None   # SegSession resets the environment itself
    if seg is None:
        env.reset(task["task_id"])
        first_text = task["instruction"]
        n_uturns = 1
    else:
        first_text = seg.instruction(0)
        n_uturns = len(seg.turns)
    specs = eval_tool_specs(env, task, proto)
    names = {s["name"] for s in specs}
    sys_text = system_text(task.get("system_prompt"))
    msgs: list[dict] = ([{"role": "system", "content": sys_text}] if sys_text else []) + \
                       [{"role": "user", "content": first_text}]
    max_turns = proto.turn_budget(task)
    st = {"segments_done": 1, "seg_forced": 0, "tool_errors": 0, "unknown_tool_calls": 0, "parse_errors": 0}
    calls: list[dict] = []
    n_writes = 0
    answer: str | None = None
    stop = None
    turns = 0

    def seg_left() -> int:
        return n_uturns - st["segments_done"]

    def cur_seg() -> int | None:
        if seg is None:
            return None
        return task["segments"][seg.turns[seg.cur]["seg_i"]]["seg"]

    def next_user_turn(forced: bool) -> str:
        r = seg.advance(st["segments_done"])
        st["segments_done"] += 1
        st["seg_forced"] += int(forced)
        return str(r.get("instruction") or "")

    for turn in range(1, max_turns + 1):
        msgs = ctx.prepare(msgs, specs) if policy.on else msgs
        n_prompt = ctx.prompt_tokens[-1] if policy.on else counter(msgs, specs)
        if n_prompt + proto.per_turn_tokens > window:      # as in training: next turn does not fit = over_ctx; judged as usual (a failure, not an error)
            stop = "over_ctx"
            break
        try:
            m = llm.chat_full(msgs, kind="v3_solve", tools=specs, temperature=temperature,
                              max_tokens=proto.per_turn_tokens)
        except Exception as e:  # noqa: BLE001
            if CTX_ERR in str(e):                            # fallback when token counting used the rough estimate: the server saying "does not fit" is over_ctx too
                stop = "over_ctx"
                break
            raise
        turns = turn
        tc = m.get("tool_calls") or []
        content = m.get("content") or ""
        msgs.append({k: v for k, v in m.items() if k in ("role", "content", "tool_calls")})
        n_bad = content.count("<tool_call>")                # call blocks vLLM cannot parse stay in the text (counted as parse_errors, as in training)
        if not tc and n_bad == 0:
            ans = content.strip()
            if seg is not None and seg_left() > 0:
                if turn >= max_turns:
                    answer, stop = ans, "max_turns"
                    break
                msgs.append({"role": "user", "content": next_user_turn(False)})
                continue
            answer, stop = ans, "answered"
            break
        st["parse_errors"] += n_bad
        for i, c in enumerate(tc):
            fn = c.get("function") or {}
            name = fn.get("name") or ""
            cid = c.get("id") or name
            if i >= proto.max_parallel_calls:
                st["tool_errors"] += 1
                out = (f"Error: at most {proto.max_parallel_calls} tool calls are executed per turn; "
                       f"call '{name}' was skipped.")
            elif name not in names:
                st["tool_errors"] += 1
                st["unknown_tool_calls"] += 1
                out = f"Error: unknown tool '{name}'. Available tools: {sorted(names)}"
                calls.append({"tool": name, "args": {}, "error": True, "unknown": True,
                              **({"seg": cur_seg()} if seg is not None else {})})
            else:
                args, err = _parse_arguments(fn.get("arguments"))
                if args is None:
                    st["tool_errors"] += 1
                    out = err
                else:
                    s0 = env._snapshot()
                    r = env.call_tool(name, args)
                    n_writes += int(s0 != env._snapshot())
                    if r.error:
                        st["tool_errors"] += 1
                    out = str(r.output if r.output is not None else "")
                    if not out and r.error:
                        out = "Error"
                    calls.append({"tool": name, "args": args, "error": bool(r.error),
                                  **({"out": out[:200]} if r.error else {}),
                                  **({"seg": cur_seg()} if seg is not None else {})})
                    out = truncate_middle(out, proto.tool_chars)
            msgs.append({"role": "tool", "tool_call_id": cid, "content": out})
        if n_bad:
            msgs.append({"role": "tool", "tool_call_id": "parse_error", "content": PARSE_ERROR_MSG})
        if turn == max_turns:
            stop = "max_turns"
            break
        if seg is not None and seg_left() > 0 and max_turns - turn <= proto.seg_reserve_turns * seg_left():
            msgs.append({"role": "user", "content": next_user_turn(True)})   # as in training: keep a reserve for every later segment, force the next one

    if seg is not None:
        v = seg.finish(answer)
        d = dict(v.details or {})
        failed = sorted(k for k, ok in (d.get("milestones") or {}).items() if not ok)
        out = {"task_id": task["task_id"], "success": bool(v.success), "progress": d.get("progress"),
               "n_write_calls": n_writes, "n_calls": len(calls), "answer": (answer or "")[:300], "calls": calls,
               "failed": failed, "segmented": True, "checkpoints": d.get("checkpoints"),
               "fail_segs": d.get("fail_segs"), "segments": d.get("segments"), "seg_forced": st["seg_forced"]}
    else:
        v = env.verify(answer)
        out = {"task_id": task["task_id"], "success": bool(v.success), "progress": v.details.get("progress"),
               "n_write_calls": n_writes, "n_calls": len(calls), "answer": (answer or "")[:300], "calls": calls,
               "failed": sorted(k for k, ok in (v.details.get("milestones") or {}).items() if not ok)}
    out.update({"protocol": proto.name, "stop_reason": stop or "answered", "over_ctx": stop == "over_ctx",
                "turns": turns, "max_turns": max_turns, "n_tools": len(specs),
                "tool_errors": st["tool_errors"], "unknown_tool_calls": st["unknown_tool_calls"],
                "parse_errors": st["parse_errors"], "ctx": ctx.stats()})
    return out


# ============================================================================== evaluation driver: event-driven tasks and the three external task sources
class LocalEpisode:
    """In-process session (calls server.EnvService directly) with the interface of client.Episode: observation /
    call / verify / segment / live_* / close."""

    def __init__(self, svc, task_id: str, *, segments: bool = True, live: dict | None = None):
        o = svc.open(task_id, None, segments, live)
        self.svc, self.session_id, self.observation = svc, o["session_id"], o["observation"]

    def call(self, name: str, arguments: dict | None = None) -> dict:
        return self.svc.call(self.session_id, name, arguments or {})

    def verify(self, final_answer: str | None = None) -> dict:
        return self.svc.verify(self.session_id, final_answer)

    def segment(self, index: int) -> dict:
        return self.svc.segment(self.session_id, int(index))

    def gold(self) -> dict:
        return self.svc.gold(self.session_id)

    def live_text(self, content: str | None, tool_names: list[str]) -> bool:
        return bool(self.svc.live_text(self.session_id, content, list(tool_names))["delivered"])

    def live_say(self, text: str | None) -> None:
        self.svc.live_say(self.session_id, text)

    def live_poll(self) -> dict:
        return self.svc.live_poll(self.session_id)

    def close(self) -> None:
        self.svc.close(self.session_id)


def open_episode(env, task_id: str, proto: Protocol):
    """env: address(es) of the environment service (str or list; the same server processes as training) /
    client.EnvClient / server.EnvService (in-process).
    The episode is always opened with the segments and live declarations (as in training under protocol v3); the
    server ignores them for a task that is not segmented / not event-driven."""
    live = proto.live_open_opts()
    if isinstance(env, (str, list, tuple)):
        from pa_envs.client import EnvClient
        env = EnvClient(env)
    if hasattr(env, "live_poll") and hasattr(env, "sessions"):   # server.EnvService
        return LocalEpisode(env, task_id, segments=True, live=live)
    return env.open(task_id, segments=True, live=live)


def make_llm(base_url: str, model: str, proto: Protocol, **kw):
    """Chat object for protocol v3 (evolve.llm.OpenAICompatLLM): temperature eval_temperature, per_turn_tokens per
    turn, thinking as set by PA_THINKING."""
    from pa_envs.evolve.llm import OpenAICompatLLM
    extra = {"chat_template_kwargs": {"enable_thinking": proto.thinking == "on"}}
    kw.setdefault("api_key_env", "")
    return OpenAICompatLLM(base_url, model, temperature=proto.eval_temperature, max_tokens=proto.per_turn_tokens,
                           extra_body=extra, **kw)


def _as_chat(chat, proto: Protocol, temperature: float | None):
    if hasattr(chat, "chat_full"):
        t = proto.eval_temperature if temperature is None else temperature
        return lambda msgs, tools: chat.chat_full(msgs, kind="v3_episode", tools=tools, temperature=t,
                                                  max_tokens=proto.per_turn_tokens)
    return lambda msgs, tools: chat(
        msgs,
        [s if (isinstance(s, dict) and s.get("type") == "function" and "function" in s)
         else {"type": "function", "function": s} for s in (tools or [])],
    )


def _strip_think(text: str) -> str:
    """Remove <think> blocks and return the remaining text (same as the final-answer extraction on the training
    side)."""
    import re
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.replace("<think>", "").strip()


def _rough_count(messages: list[dict], specs: list[dict] | None) -> int:
    return len(json.dumps({"m": messages, "t": specs or []}, ensure_ascii=False)) // 3


def run_episode_v3(env, task_id: str, chat, proto: Protocol, *, counter=None, temperature: float | None = None,
                   keep_messages: bool = False) -> dict:
    """Run one whole episode under protocol v3 and judge it. The evaluation side calls this directly; the training
    rollout is a token-level implementation of the same semantics (with one scripted model, both sides append the
    same messages to the conversation, one by one).

    env      address(es) of the environment service (str / list), a client.EnvClient, or an in-process
             server.EnvService. Event-driven tasks and are_evolve tasks are served by pool_server; AppWorld /
             Automation-Pro / LegoEnv by a pa_envs.server started in their own venv (constructor arguments:
             proto.env_kwargs)
    chat     "send a request, get a reply": callable(messages, tools) -> {"content", "tool_calls"} (OpenAI format),
             or an llm object with chat_full (built by make_llm). When the context does not fit, an exception whose
             text contains "maximum context length" → recorded as over_ctx
    counter  function that counts prompt tokens, (messages, tools) -> int. Default: vLLM /tokenize if chat has a
             base_url, otherwise a rough estimate
    returns  {task_id, env, success, reward, progress, stop_reason, over_ctx, error, turns, max_turns, n_tools, tool_calls,
             tool_errors, unknown_tool_calls, parse_errors, n_extra_writes, live{...}, ctx{...}, details, wall_s[, messages]}
             a non-empty error = an environment / API error (protocol v3: counts as a failure and is reported
             separately by the caller); stop_reason ∈ answered | max_turns | over_ctx | error
    """
    import time
    from pa_envs.ctx_manage import EvalCtx, VllmTokenCounter

    t0 = time.monotonic()
    policy = proto.ctx_policy()
    window = int(proto.eval_window)
    if counter is None:
        counter = VllmTokenCounter(chat, window=window) if getattr(chat, "base_url", None) else _rough_count
    ctx = EvalCtx(policy=policy, count=counter, window=window)
    ask = _as_chat(chat, proto, temperature)
    st = {"tool_calls": 0, "tool_errors": 0, "unknown_tool_calls": 0, "parse_errors": 0, "segments_done": 1,
          "seg_forced": 0}
    lv = {"says": 0, "polls": 0, "injected": 0, "inject_turns": [], "done": False}
    out: dict[str, Any] = {"task_id": task_id, "env": None, "protocol": proto.name, "success": False, "reward": 0.0,
                           "progress": None, "stop_reason": None, "over_ctx": False, "error": None, "turns": 0,
                           "max_turns": None, "n_tools": 0}
    msgs: list[dict] = []
    ep = None
    answer: str | None = None
    stop = None
    try:
        ep = open_episode(env, task_id, proto)
        obs = ep.observation
        task = obs.get("task") or {}
        meta = dict(task.get("meta") or {})
        out["env"] = task.get("env")
        live = obs.get("live") if isinstance(obs.get("live"), dict) else None
        seg_info = obs.get("segments") if isinstance(obs.get("segments"), dict) else None
        specs = [openai_function(t["name"], t.get("description"), t.get("parameters")) for t in obs.get("tools") or []]
        names = {s["name"] for s in specs}
        env_sys = (obs.get("system_prompt") or "").strip()
        sys_text = env_sys if (live is not None and proto.live_system_prompt_mode == "env") else system_text(env_sys)
        msgs = ([{"role": "system", "content": sys_text}] if sys_text else []) + \
               [{"role": "user", "content": task.get("instruction") or ""}]
        max_turns = (proto.live_turn_budget(meta, int(live.get("n_wake") or 0)) if live is not None
                     else proto.turn_budget(meta))
        n_uturns = max(1, int(seg_info.get("n_turns") or seg_info.get("n_segments") or 1)) if seg_info else 1
        out.update(max_turns=max_turns, n_tools=len(specs))

        def seg_left() -> int:
            return n_uturns - st["segments_done"] if seg_info else 0

        def next_user_turn(forced: bool) -> str:
            r = ep.segment(st["segments_done"])
            st["segments_done"] += 1
            st["seg_forced"] += int(forced)
            return str(r.get("instruction") or "")

        for turn in range(1, max_turns + 1):
            msgs = ctx.prepare(msgs, specs) if policy.on else msgs
            n_prompt = ctx.prompt_tokens[-1] if policy.on else counter(msgs, specs)
            if n_prompt + proto.per_turn_tokens > window:
                stop = "over_ctx"
                break
            try:
                m = ask(msgs, specs)
            except Exception as e:  # noqa: BLE001
                if CTX_ERR in str(e):
                    stop = "over_ctx"
                    break
                raise
            out["turns"] = turn
            tc = m.get("tool_calls") or []
            content = m.get("content") or ""
            msgs.append({"role": "assistant", "content": content, **({"tool_calls": tc} if tc else {})})
            n_bad = content.count("<tool_call>")
            if not tc and n_bad == 0:
                ans = _strip_think(content)
                if live is not None:
                    answer = ans
                    ep.live_say(ans)
                    r = ep.live_poll()
                    lv["says"] += 1
                    lv["polls"] += 1
                    wake = live_wake_text(r)
                    if r.get("done") or not wake:
                        lv["done"] = bool(r.get("done"))
                        stop = "answered"
                        break
                    if turn >= max_turns:
                        stop = "max_turns"
                        break
                    msgs.append({"role": "user", "content": wake})
                    lv["injected"] += len(r.get("messages") or [])
                    lv["inject_turns"].append(turn)
                    continue
                if seg_left() > 0:
                    if turn >= max_turns:
                        answer, stop = ans, "max_turns"
                        break
                    msgs.append({"role": "user", "content": next_user_turn(False)})
                    continue
                answer, stop = ans, "answered"
                break
            st["parse_errors"] += n_bad
            cnames = [(c.get("function") or {}).get("name") or "" for c in tc]
            if live is not None and live.get("text_with_wait") == "deliver":
                pre = _strip_think(content.split("<tool_call>")[0])
                if pre and {"wait", "set_wakeup"} & set(cnames):
                    ep.live_text(pre, cnames)
            for i, c in enumerate(tc):
                fn = c.get("function") or {}
                name = fn.get("name") or ""
                cid = c.get("id") or name
                if i >= proto.max_parallel_calls:
                    st["tool_errors"] += 1
                    res = (f"Error: at most {proto.max_parallel_calls} tool calls are executed per turn; "
                           f"call '{name}' was skipped.")
                else:
                    st["tool_calls"] += 1
                    args, err = _parse_arguments(fn.get("arguments"))
                    if name not in names:
                        st["tool_errors"] += 1
                        st["unknown_tool_calls"] += 1
                        res = f"Error: unknown tool '{name}'. Available tools: {sorted(names)}"
                    elif args is None:
                        st["tool_errors"] += 1
                        res = err
                    else:
                        r = ep.call(name, args)
                        if r.get("error"):
                            st["tool_errors"] += 1
                        res = str(r.get("output", ""))
                        if not res and r.get("error"):
                            res = "Error"
                        res = truncate_middle(res, proto.tool_chars)
                msgs.append({"role": "tool", "tool_call_id": cid, "content": res})
            if n_bad:
                msgs.append({"role": "tool", "tool_call_id": "parse_error", "content": PARSE_ERROR_MSG})
            wake = None
            if live is not None:
                r = ep.live_poll()
                lv["polls"] += 1
                if r.get("done"):
                    lv["done"] = True
                    stop = "answered"
                    break
                wake = live_wake_text(r) or None
                if wake:
                    lv["injected"] += len(r.get("messages") or [])
                    lv["inject_turns"].append(turn)
            if turn == max_turns:
                stop = "max_turns"
                break
            if seg_left() > 0 and max_turns - turn <= proto.seg_reserve_turns * seg_left():
                wake = next_user_turn(True)
            if wake:
                msgs.append({"role": "user", "content": wake})
        v = ep.verify(answer)
        d = v.get("details") if isinstance(v.get("details"), dict) else {}
        fp = d.get("footprint") if isinstance(d.get("footprint"), dict) else {}
        out.update(success=bool(v.get("success")), reward=float(v.get("reward") or 0.0), progress=d.get("progress"),
                   n_extra_writes=fp.get("n_extra_writes"),
                   details={k: x for k, x in d.items() if k not in ("footprint",)})
        if live is not None:
            out["live"] = dict(lv, n_wake=live.get("n_wake"), stats=d.get("live_stats"))
        if seg_info:
            out["segments"] = {"n_turns": n_uturns, "done": st["segments_done"], "forced": st["seg_forced"]}
    except Exception as e:  # noqa: BLE001  protocol v3: an error counts as a failure; the caller reports `error` separately
        stop = "error"
        out["error"] = f"{type(e).__name__}: {e}"[:500]
    finally:
        if ep is not None:
            try:
                ep.close()
            except Exception:  # noqa: BLE001
                pass
    out.update(st, stop_reason=stop or "answered", over_ctx=stop == "over_ctx", ctx=ctx.stats(),
               wall_s=round(time.monotonic() - t0, 2))
    out.pop("segments_done", None)
    out.pop("seg_forced", None)
    if keep_messages:
        out["messages"] = msgs
    return out
