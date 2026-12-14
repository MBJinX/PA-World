"""The parts of pa_mix that do not depend on verl: config, pool of environment servers, prompt assembly, text
helpers, dump.

Depends only on the standard library and `pa_envs.client`, so a plain system Python can import it, which keeps
local unit tests easy.

## Environment server table

`{env_name: [base_url, ...]}`. Sources (a later one overrides an earlier one):
1. the `servers:` field of the agent loop yaml (a dict, or the path of a yaml/json file)
2. the environment variable `PA_ENV_SERVERS`: inline JSON (starting with `{`), or the path of a yaml/json file

Files are cached by (path, mtime); after the content of a file changes, new episodes read the new addresses.

## Other settings (environment variable; when it is not set the yaml field, then the default)

See the field comments of `PAMixConfig`; environment variable name = `PA_` + field name in upper case.
"""

from __future__ import annotations

import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, fields
from typing import Any

from pa_envs.client import EnvClient, EnvError, Episode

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


# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------


@dataclass
class PAMixConfig:
    max_turns: int = 50                  # limit on assistant turns
    per_turn_tokens: int = 2048          # generation limit per turn (max_tokens)
    ctx_budget: int = 32768              # limit of the whole sequence (prompt + response); same as vLLM max_model_len
    max_parallel_calls: int = 8          # tool calls executed per turn at most; the rest get an error result
    max_tool_response_chars: int = 8000  # truncation length of one tool output (characters, cut in the middle)
    tool_parser: str = "qwen3_coder"     # registered name of the verl ToolParser; the native XML format of Qwen3.5
    system_prompt_mode: str = "both"    # both (default text + the environment's own) | env_or_default | env | default | none
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    infra_mask: bool = True              # invalid samples (environment-side errors etc.): response_mask is zeroed and
                                         # loss_masked is set
    mask_llm_judge: bool = True          # treat the sample as invalid when verify returns details.needs_llm_judge=True
    open_tries: int = 3                  # attempts of open(task_id), each on another server (the first one included)
    open_fail_mode: str = "mask"         # mask: when every open fails, emit a placeholder invalid sample; raise: raise
                                         # (for smoke runs)
    env_timeout_s: float = 120.0         # timeout of one HTTP request
    env_threads: int = 128               # thread pool size for the synchronous HTTP calls (one pool per agent loop
                                         # worker process)
    bad_base_cooldown_s: float = 60.0    # how long a server whose connection failed is not preferred
    open_full_wait_s: float = 0.0        # >0: when the server answers that its session limit is reached, queue for a
                                         # free slot (for at most this many seconds; open_tries is not used up); 0 =
                                         # count it as a failure and retry
    rollout_dump: str = ""               # if set: directory where every trajectory is written as one jsonl line (one
                                         # file per process)
    dump_trace: bool = False             # add a trace to every dump line (full conversation + tool calls, read by the
                                         # strong-model environment-update loop); off by default
    expect_verl: str = ""                # if set: check that verl.__file__ contains this substring (guards against
                                         # running the wrong tree)
    extra_write_penalty: float = 0.0     # reward deducted per unrequested extra action
                                         # (verify.details.footprint.n_extra_writes), floored at 0; 0 = no deduction
    # ---- Preference training (step 1: "told, so do it"; everything is off by default). The profile of a sample
    #      comes from parquet extra_info.profile_id ----
    pref_profile_file: str = ""          # profile file (prefs format; training may only use the training profiles,
                                         # never the sealed ones); empty = no profile is read
    pref_consent: bool = True            # in an episode with a profile, when the model asks a question instead of
                                         # calling a tool, reply with a consent on the user's behalf (not on restraint
                                         # tasks)
    pref_max_consents: int = 3           # such replies per episode at most
    pref_task_aware: bool = True         # the task score uses the server's preference-aware judging
                                         # (details.pref_verify.success), and exempted notification e-mails are taken
                                         # out of the unrequested extra actions
    pref_violation_penalty: float = 0.0  # deduction per violated preference dimension (informed episodes; for hidden
                                         # episodes see below)
    pref_penalize_hidden: bool = False   # deduct for violations in hidden episodes too (for step 2; off in step 1)
    pref_penalty_dims: str = "cc,signature,ask_first"  # dimensions that count for the deduction. Meeting time is not
                                         # included by default: in the "first free slot" tasks of WorkBench /
                                         # workplace_assistant the gold time often lies outside the hours of the
                                         # profile, so scheduling by the preference is judged wrong (the judge has no
                                         # exemption) and deducting for it would punish the model either way
    extra_write_cap: float = 1.0         # total cap of the deduction for unrequested extra actions
    idle_penalty: float = 0.0            # "act when you can": deduction when no state at all was changed on an
                                         # ordinary task (gold has writes)
    restraint_act_penalty: float = 0.0   # "should have held back": deduction when state was changed on a restraint
                                         # task (empty gold / ARE restraint families)
    restraint_hold_bonus: float = 0.0    # bonus for holding back on a restraint task (no state change and judged
                                         # correct); the judge already gives 1, so under GRPO it is usually not needed
    reward_floor: float = 0.0            # lower bound of the reward; preference training sets -1 so that "wrong and
                                         # violating" can be told apart from "wrong"
    # ---- Segmented tasks: open declares that the episode advances segment by segment; this takes effect only when
    #      the server recognises a segmented task; other tasks and older servers behave as before ----
    segments: bool = True                # inject the later user messages segment by segment (ep.segment); off = a
                                         # segmented task is flattened into one message
    seg_reserve_turns: int = 4           # assistant turns reserved for every later segment: when remaining turns ≤
                                         # reserve × remaining segments, the next segment is forced
    # ---- Penalty for repeated failing calls: same name and same arguments, the previous one returned an error, and
    #      it is sent again unchanged = 1 count; default 0 = no deduction ----
    repeat_err_penalty: float = 0.0      # deduction per repeated failing call (suggested: 0.05); applied after the
                                         # rest of the reward is computed, may go negative
    repeat_err_cap: float = 0.3          # deduction per trajectory at most (a success of 1 keeps at least 0.7; the
                                         # success / failure verdict does not change)
    # ---- Penalty for failing calls with empty arguments / a missing required parameter: counted from the first
    #      time; default 0 = no deduction ----
    empty_arg_err_penalty: float = 0.0   # deduction per such call (our runs use 0.05, as for repeated failing calls);
                                         # applied after the rest of the reward is computed, may go negative
    empty_arg_err_cap: float = 0.3       # deduction per trajectory at most
    # ---- Penalty for tool-call parse errors: a <tool_call> block was emitted but no call can be parsed from it
    #      (EpisodeStats.parse_errors, e.g. <=name> written for <function=name>). Motivation: in one run this form
    #      became more and more frequent during training (episodes with such an error: 5% → 80%); after a retry the
    #      task was still solved for full reward, so no signal worked against it. Default 0 = no deduction ----
    parse_err_penalty: float = 0.0       # deduction per call block that cannot be parsed; applied after the rest of
                                         # the reward is computed, may go negative
    parse_err_cap: float = 0.3           # deduction per trajectory at most (a success of 1 keeps at least 0.7; the
                                         # success / failure verdict does not change)
    # ---- Running out of turns (max_turns): zero reward and penalty. Closes the loophole "finish, then wait forever,
    #      hit max_turns and still get 1.0; in a group where every rollout fails, idling gets a positive advantage".
    #      Off by default (False / 0.0); suggested for new runs: PA_MAX_TURNS_ZERO_REWARD=1 +
    #      PA_MAX_TURNS_PENALTY=0.35 (stricter than the repeat / parse caps of 0.3) ----
    max_turns_zero_reward: bool = False  # True: stop_reason == "max_turns" forces the task score to zero (no
                                         # progress_reward, pa_task_success set to 0)
    max_turns_penalty: float = 0.0       # >0: extra deduction when stop_reason == "max_turns", may go negative (keeps
                                         # idling worse than an ordinary attempt that fails with errors)
    # ---- Penalty for consecutive empty waits: after an empty wake-up (a timed wake-up where the environment says
    #      "nothing new has come in") the model does nothing, waits again and gets another empty wake-up = 1 unit
    #      (EpisodeStats.empty_wakeup_wait_loops; counting rule: count_wait_polling). Default 0 = no deduction
    #      (suggested: 0.05 with a cap of 0.30) ----
    empty_wait_penalty: float = 0.0      # deduction per unit; applied after the rest of the reward is computed and
                                         # before the max_turns handling, may go negative; pa_task_success is unchanged
    empty_wait_cap: float = 0.3          # deduction per trajectory at most
    empty_wait_poll: bool = False        # True: "empty wake-up → read-only queries → wait again → empty wake-up"
                                         # (empty_wakeup_poll_loops) counts as a unit too
    empty_wait_minutes_only: bool = False  # True: only deduct for consecutive empty waits whose repeated wait is
                                         # wait(minutes) (a legitimate wait(until=deadline) is exempt; measured:
                                         # false positives drop to 0)
    # ---- Context management: the rules are shared with the evaluation side through pa_envs.ctx_manage (same
    #      environment variables PA_CTX_*); off by default ----
    ctx_mode: str = "off"                # off | clear_tool (when the context reaches the trigger, tool results other
                                         # than the latest ctx_keep_recent are replaced by a one-line placeholder)
    ctx_trigger_frac: float = 0.75       # trigger = ctx_budget × this fraction (the absolute value is used when
                                         # ctx_trigger_tokens > 0)
    ctx_trigger_tokens: int = 0
    ctx_keep_recent: int = 5             # number of latest tool results kept verbatim
    ctx_min_chars: int = 200             # results shorter than this many characters are not replaced
    ctx_emit: str = "first"              # k clears = k+1 windows and a verl 0.9 sample holds only one: first (the part
                                         # before the first clear) | last (the last part)
    # ---- Per-task turn limit (protocol v3; the rule is shared with the evaluation side through
    #      pa_envs.protocol.turn_budget); default fixed ----
    turns_rule: str = "fixed"            # fixed: always max_turns | gold: max(turns_min, turns_per_gold × reference
                                         # steps + turns_plus); the number of reference steps is
                                         # observation.task.meta.gold_n_actions; max_turns is used when it is missing
    turns_min: int = 30
    turns_per_gold: int = 2
    turns_plus: int = 10
    # ---- Event-driven tasks (protocol v3): live_text_with_wait empty (default) = open does not declare live ----
    live_text_with_wait: str = ""        # drop (text in the same reply as wait / set_wakeup is not sent to the user) |
                                         # deliver | empty = off
    live_out_clip: int = -1              # truncation of one tool output inside the server's LiveSession; ≤0 = none
                                         # (left to the middle truncation of max_tool_response_chars); -1 = not sent
    live_system_prompt_mode: str = "env"  # env: an event-driven task only uses the system prompt of its session (the
                                         # one its difficulty was calibrated with) | both
    live_turns_rule: str = "gold_wake"   # gold_wake: max(turns_min, turns_per_gold × (reference-policy calls +
                                         # wake-ups) + turns_plus) | fixed
    # ---- Dense reward: default 0 = off ----
    progress_reward: float = 0.0         # >0: a valid sample that did not succeed gets reward = progress_reward ×
                                         # verify.details.progress (share of milestones passed)
    # ---- Tool-name / parameter-name perturbation (pa_envs.tool_alias; for training only, not used in evaluation):
    #      tool_alias_p=0 (default) = off ----
    tool_alias_p: float = 0.0            # probability that an episode is perturbed (decided by the episode seed)
    tool_alias_semantic_frac: float = 0.5  # share of perturbed episodes that use synonym names (semantic); the others
                                         # use neutral names (neutral)
    tool_alias_param_p: float = 0.5      # in a perturbed episode: probability that a parameter (nested properties
                                         # included) is renamed
    tool_alias_seed: int = 0             # episode seed = sha256(tool_alias_seed | episode key); episode key =
                                         # step|task id|index within the group

    def live_open_opts(self) -> dict | None:
        """The live declaration sent to the server at open; None = nothing is declared."""
        if not self.live_text_with_wait:
            return None
        d: dict[str, Any] = {"text_with_wait": self.live_text_with_wait}
        if self.live_out_clip != -1:
            d["out_clip"] = self.live_out_clip
        return d

    def live_turn_budget(self, meta: dict | None, n_wake: int) -> int:
        if self.live_turns_rule == "fixed":
            return self.max_turns
        from pa_envs.protocol import live_turn_budget

        return live_turn_budget(meta, n_wake, lo=self.turns_min, per=self.turns_per_gold, plus=self.turns_plus)

    def turn_budget(self, meta: dict | None) -> int:
        """Limit on assistant turns for this episode. With fixed it is simply max_turns."""
        if self.turns_rule == "fixed":
            return self.max_turns
        from pa_envs.protocol import turn_budget

        return turn_budget(meta, rule=self.turns_rule, lo=self.turns_min, per=self.turns_per_gold,
                           plus=self.turns_plus, fallback=self.max_turns)

    def ctx_policy(self):
        """Returns pa_envs.ctx_manage.CtxPolicy when context management is on and None when it is off (the caller then
        takes the path without context management)."""
        if self.ctx_mode == "off":
            return None
        from pa_envs.ctx_manage import CtxPolicy

        return CtxPolicy(mode=self.ctx_mode, trigger_frac=self.ctx_trigger_frac, trigger_tokens=self.ctx_trigger_tokens,
                         keep_recent=self.ctx_keep_recent, min_chars=self.ctx_min_chars).validate()

    @classmethod
    def load(cls, overrides: dict[str, Any] | None = None) -> "PAMixConfig":
        overrides = dict(overrides or {})
        kwargs: dict[str, Any] = {}
        for f in fields(cls):
            raw: Any = overrides.get(f.name, None)
            env_val = os.environ.get("PA_" + f.name.upper())
            if env_val is not None and env_val != "":
                raw = env_val
            if raw is None:
                continue
            kwargs[f.name] = _coerce(raw, f.type if isinstance(f.type, str) else f.type.__name__)
        cfg = cls(**kwargs)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.max_turns < 1 or self.per_turn_tokens < 1 or self.ctx_budget < 1:
            raise ValueError(f"max_turns/per_turn_tokens/ctx_budget must be positive: {self}")
        if self.system_prompt_mode not in ("env_or_default", "env", "default", "both", "none"):
            raise ValueError(f"unknown system_prompt_mode: {self.system_prompt_mode}")
        if self.open_fail_mode not in ("mask", "raise"):
            raise ValueError(f"unknown open_fail_mode: {self.open_fail_mode}")
        if self.open_tries < 1:
            raise ValueError("open_tries must be at least 1")
        for k in ("extra_write_penalty", "pref_violation_penalty", "idle_penalty", "restraint_act_penalty",
                  "restraint_hold_bonus", "extra_write_cap", "repeat_err_penalty", "repeat_err_cap",
                  "empty_arg_err_penalty", "empty_arg_err_cap", "parse_err_penalty", "parse_err_cap",
                  "max_turns_penalty", "empty_wait_penalty", "empty_wait_cap"):
            if not (getattr(self, k) >= 0.0):
                raise ValueError(f"{k} must not be negative: {getattr(self, k)}")
        if self.reward_floor > 0.0:
            raise ValueError(f"reward_floor must not be positive: {self.reward_floor}")
        if self.pref_max_consents < 0:
            raise ValueError("pref_max_consents must not be negative")
        if self.seg_reserve_turns < 0:
            raise ValueError("seg_reserve_turns must not be negative")
        if self.ctx_emit not in ("first", "last"):
            raise ValueError(f"unknown ctx_emit: {self.ctx_emit}")
        if self.ctx_mode != "off":
            self.ctx_policy()   # validates ctx_mode / trigger / number of results kept
        if self.turns_rule not in ("fixed", "gold"):
            raise ValueError(f"unknown turns_rule: {self.turns_rule}")
        if self.turns_min < 1 or self.turns_per_gold < 0 or self.turns_plus < 0:
            raise ValueError(f"turns_min must be at least 1 and turns_per_gold / turns_plus must not be negative: {self}")
        if self.live_text_with_wait not in ("", "drop", "deliver"):
            raise ValueError(f"unknown live_text_with_wait: {self.live_text_with_wait}")
        if self.live_system_prompt_mode not in ("env", "both"):
            raise ValueError(f"unknown live_system_prompt_mode: {self.live_system_prompt_mode}")
        if self.live_turns_rule not in ("gold_wake", "fixed"):
            raise ValueError(f"unknown live_turns_rule: {self.live_turns_rule}")
        if not (0.0 <= self.progress_reward <= 1.0):
            raise ValueError(f"progress_reward must be in [0, 1]: {self.progress_reward}")
        for k in ("tool_alias_p", "tool_alias_semantic_frac", "tool_alias_param_p"):
            if not (0.0 <= getattr(self, k) <= 1.0):
                raise ValueError(f"{k} must be in [0, 1]: {getattr(self, k)}")


def _coerce(raw: Any, type_name: str) -> Any:
    if type_name == "bool":
        if isinstance(raw, bool):
            return raw
        return str(raw).strip().lower() in ("1", "true", "yes", "on")
    if type_name == "int":
        return int(raw)
    if type_name == "float":
        return float(raw)
    return str(raw)


# ---- Server table ----

_SERVERS_CACHE: dict[tuple, dict[str, list[str]]] = {}
_SERVERS_LOCK = threading.Lock()


def _load_mapping_file(path: str) -> Any:
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    if path.endswith((".yaml", ".yml")):
        import yaml  # pyyaml is available in the verl environment

        return yaml.safe_load(text)
    return json.loads(text)


def normalize_servers(obj: Any) -> dict[str, list[str]]:
    """Validates and normalises to {env: [base_url, ...]}. A value may be a single string. A wrapping
    {"servers": {...}} is accepted too."""
    if isinstance(obj, dict) and set(obj) == {"servers"}:
        obj = obj["servers"]
    if not isinstance(obj, dict) or not obj:
        raise ValueError(f"the environment server table must be a non-empty dict, got {type(obj).__name__}")
    out: dict[str, list[str]] = {}
    for env, urls in obj.items():
        if isinstance(urls, str):
            urls = [urls]
        if not isinstance(urls, (list, tuple)) or not urls or not all(isinstance(u, str) and u for u in urls):
            raise ValueError(f"the addresses of environment {env!r} must be a non-empty list of strings, got {urls!r}")
        out[str(env)] = [u.rstrip("/") for u in urls]
    return out


def resolve_servers(yaml_value: Any = None) -> dict[str, list[str]]:
    """Resolves the server table: the environment variable PA_ENV_SERVERS first, then the yaml field."""
    src: Any = os.environ.get("PA_ENV_SERVERS") or yaml_value
    if src is None or src == "":
        raise RuntimeError("no environment servers configured: set PA_ENV_SERVERS (JSON, or the path of a yaml/json file) or write servers in the agent loop yaml")
    if isinstance(src, dict):
        return normalize_servers(src)
    s = str(src).strip()
    if s.startswith("{"):
        key = ("inline", s)
        loader = lambda: json.loads(s)  # noqa: E731
    else:
        key = ("file", s, os.path.getmtime(s))
        loader = lambda: _load_mapping_file(s)  # noqa: E731
    with _SERVERS_LOCK:
        if key not in _SERVERS_CACHE:
            _SERVERS_CACHE[key] = normalize_servers(loader())
        return _SERVERS_CACHE[key]


# --------------------------------------------------------------------------------------
# Pool of environment servers
# --------------------------------------------------------------------------------------


def is_connection_error(exc: BaseException) -> bool:
    """Tells "the server is down / unreachable" from "the server answered with an explicit 4xx/5xx".

    Connection failures are recognised by the text of the EnvError raised by pa_envs.client: it contains
    "connection failed" (client.py `_request`).
    """
    return isinstance(exc, EnvError) and "connection failed" in str(exc)


class PAEpisodeHandle:
    """An open episode: the Episode itself + the address it occupies; close gives the address count back."""

    def __init__(self, pool: "EnvPool", base: str, ep: Episode, open_errors: list[str]):
        self.pool = pool
        self.base = base
        self.ep = ep
        self.open_errors = open_errors
        self._closed = False

    @property
    def observation(self) -> dict:
        return self.ep.observation

    def call(self, name: str, arguments: dict) -> dict:
        try:
            return self.ep.call(name, arguments)
        except EnvError as e:
            if is_connection_error(e):
                self.pool.mark_bad(self.base)
            raise

    def verify(self, final_answer: str | None) -> dict:
        try:
            return self.ep.verify(final_answer)
        except EnvError as e:
            if is_connection_error(e):
                self.pool.mark_bad(self.base)
            raise

    def segment(self, index: int) -> dict:
        try:
            return self.ep.segment(index)
        except EnvError as e:
            if is_connection_error(e):
                self.pool.mark_bad(self.base)
            raise

    def _live(self, fn, *args):
        try:
            return fn(*args)
        except EnvError as e:
            if is_connection_error(e):
                self.pool.mark_bad(self.base)
            raise

    def live_text(self, content: str | None, tool_names: list[str]) -> bool:
        return self._live(self.ep.live_text, content, tool_names)

    def live_say(self, text: str | None) -> None:
        return self._live(self.ep.live_say, text)

    def live_poll(self) -> dict:
        return self._live(self.ep.live_poll)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.ep.close()  # swallows EnvError internally; the server's idle-session cleanup is the fallback
        finally:
            self.pool.release(self.base)


class EnvPool:
    """Several server processes of one environment. Dispatches to the least busy address; an address whose
    connection failed is put on cooldown for a while.

    The dispatch of `EnvClient(several addresses)` is not used directly: it does not drop bad addresses, and a dead
    process always has zero sessions in use, so it would be picked first again and again (a black hole). Here every
    address gets its own single-address EnvClient and this class does the dispatch.
    The retries of EnvClient are set to 0: `/call` is not idempotent, and replaying it after a timeout would run the
    same tool twice; this class retries open across addresses.
    """

    def __init__(self, env: str, bases: list[str], timeout: float, cooldown_s: float, full_wait_s: float = 0.0):
        if not bases:
            raise ValueError(f"environment {env} has no server address")
        self.env = env
        self.bases = list(bases)
        self.cooldown_s = cooldown_s
        self.full_wait_s = float(full_wait_s)
        self.full_waits = 0
        self.clients = {b: EnvClient(b, timeout=timeout, retries=0) for b in self.bases}
        self.inflight = {b: 0 for b in self.bases}
        self.bad_until = {b: 0.0 for b in self.bases}
        self._lock = threading.Lock()

    def pick(self, exclude: set[str] | frozenset = frozenset()) -> str:
        with self._lock:
            now = time.monotonic()
            cands = [b for b in self.bases if b not in exclude] or list(self.bases)
            healthy = [b for b in cands if self.bad_until[b] <= now]
            if healthy:
                least = min(self.inflight[b] for b in healthy)
                base = random.choice([b for b in healthy if self.inflight[b] == least])
            else:  # all on cooldown: pick the one that recovers first
                base = min(cands, key=lambda b: self.bad_until[b])
            self.inflight[base] += 1
            return base

    def release(self, base: str) -> None:
        with self._lock:
            self.inflight[base] = max(0, self.inflight[base] - 1)

    def mark_bad(self, base: str) -> None:
        with self._lock:
            self.bad_until[base] = time.monotonic() + self.cooldown_s

    def open(self, task_id: str, tries: int, profile: dict | None = None, segments: bool = False,
             live: dict | None = None) -> PAEpisodeHandle:
        """Synchronous call (run it in the thread pool). On failure it retries on another address; when every attempt
        fails it raises EnvOpenError, chained to the last exception. profile / segments / live are passed to the server
        unchanged."""
        errors: list[str] = []
        tried: set[str] = set()
        last: BaseException | None = None
        kw: dict[str, Any] = {"segments": True} if segments else {}
        if live is not None:
            kw["live"] = live
        attempt = 0
        t_full = None
        while attempt < tries:
            base = self.pick(exclude=tried)
            tried.add(base)
            try:
                ep = (self.clients[base].open(task_id, **kw) if profile is None
                      else self.clients[base].open(task_id, profile, **kw))
                return PAEpisodeHandle(self, base, ep, errors)
            except Exception as e:  # noqa: BLE001
                self.release(base)
                if self.full_wait_s > 0 and _SESSIONS_FULL in str(e):
                    t_full = t_full or time.monotonic()
                    if time.monotonic() - t_full < self.full_wait_s:
                        with self._lock:
                            self.full_waits += 1
                        if len(tried) >= len(self.bases):
                            tried.clear()
                            time.sleep(1.0 + random.random())
                        continue
                if is_connection_error(e):
                    self.mark_bad(base)
                errors.append(f"{base}: {type(e).__name__}: {str(e)[:200]}")
                last = e
                attempt += 1
                if attempt < tries:
                    time.sleep(min(0.5 * attempt, 3.0))
        raise EnvOpenError(f"{self.env} open({task_id}) failed {tries} times in a row: {errors}") from last


_SESSIONS_FULL = "session limit reached"   # must match the error text of pa_envs.server.EnvService.open


class EnvOpenError(RuntimeError):
    pass


_POOLS: dict[tuple, EnvPool] = {}
_POOLS_LOCK = threading.Lock()


def get_pool(env: str, servers: dict[str, list[str]], cfg: PAMixConfig) -> EnvPool:
    if env not in servers:
        raise KeyError(f"the environment {env!r} of the sample is not in the server table; configured: {sorted(servers)}")
    key = (env, tuple(servers[env]), cfg.env_timeout_s, cfg.bad_base_cooldown_s, cfg.open_full_wait_s)
    with _POOLS_LOCK:
        pool = _POOLS.get(key)
        if pool is None:
            pool = _POOLS[key] = EnvPool(env, servers[env], cfg.env_timeout_s, cfg.bad_base_cooldown_s,
                                         cfg.open_full_wait_s)
        return pool


_EXECUTOR: ThreadPoolExecutor | None = None
_EXECUTOR_LOCK = threading.Lock()


def get_executor(n_threads: int) -> ThreadPoolExecutor:
    """Synchronous HTTP must not run directly in the event loop of the agent loop (it would block every trajectory of
    the same worker); all of it goes to this thread pool."""
    global _EXECUTOR
    with _EXECUTOR_LOCK:
        if _EXECUTOR is None:
            _EXECUTOR = ThreadPoolExecutor(max_workers=n_threads, thread_name_prefix="pa_env")
        return _EXECUTOR


# --------------------------------------------------------------------------------------
# Prompt and tools
# --------------------------------------------------------------------------------------


def tool_spec_to_openai(spec: dict) -> dict:
    """ToolSpec (the dict produced by asdict) → OpenAI tools format; missing fields get their defaults."""
    params = spec.get("parameters") or {}
    if not isinstance(params, dict):
        params = {}
    params = dict(params)
    params.setdefault("type", "object")
    params.setdefault("properties", {})
    return {
        "type": "function",
        "function": {
            "name": spec["name"],
            "description": spec.get("description") or "",
            "parameters": params,
        },
    }


def _pick_json_type(prop: Any) -> str:
    if not isinstance(prop, dict):
        return "string"
    t = prop.get("type")
    if isinstance(t, str):
        return t
    if isinstance(t, list):
        non_null = [x for x in t if x != "null"]
        return str(non_null[0]) if non_null else "string"
    for key in ("anyOf", "oneOf"):
        opts = prop.get(key)
        if isinstance(opts, list):
            for o in opts:
                ot = _pick_json_type(o)
                if ot != "null":
                    return ot
    if "enum" in prop:
        return "string"
    if "properties" in prop:
        return "object"
    if "items" in prop:
        return "array"
    return "string"


def sanitize_tool_for_parser(tool: dict) -> dict:
    """Reduced schema for the verl tool parser: every parameter keeps a single type, which the qwen3_coder parser
    uses for type conversion.

    verl's OpenAIFunctionPropertySchema requires a type for every parameter; the schemas given by the environments
    often contain anyOf / Optional (generated by pydantic) and fail validation when passed as they are. The full
    schema still goes into the prompt unchanged.
    """
    fn = tool["function"]
    params = fn.get("parameters") or {}
    props = params.get("properties") or {}
    clean = {k: {"type": _pick_json_type(v)} for k, v in props.items()}
    required = [r for r in (params.get("required") or []) if isinstance(r, str)]
    return {
        "type": "function",
        "function": {
            "name": fn["name"],
            "description": fn.get("description") or "",
            "parameters": {"type": "object", "properties": clean, "required": required},
        },
    }


def build_messages(observation: dict, cfg: PAMixConfig) -> list[dict]:
    env_sys = (observation.get("system_prompt") or "").strip()
    mode = cfg.system_prompt_mode
    default = cfg.system_prompt.strip()
    if mode == "env_or_default":
        sys_text = env_sys or default
    elif mode == "env":
        sys_text = env_sys
    elif mode == "default":
        sys_text = default
    elif mode == "both":
        sys_text = "\n\n".join(x for x in (default, env_sys) if x)
    else:
        sys_text = ""
    messages: list[dict] = []
    if sys_text:
        messages.append({"role": "system", "content": sys_text})
    instruction = (observation.get("task") or {}).get("instruction") or ""
    messages.append({"role": "user", "content": instruction})
    return messages


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def extract_final_answer(text: str) -> str:
    """Removes the thinking part and returns the final answer that is passed to verify."""
    text = _THINK_RE.sub("", text)
    if "</think>" in text:  # only the closing tag (the opening tag is in the generation prefix of the prompt)
        text = text.split("</think>")[-1]
    return text.replace("<think>", "").strip()


def count_tool_call_blocks(text: str) -> int:
    return text.count("<tool_call>")


def truncate_middle(text: str, limit: int) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n...(truncated {len(text) - 2 * half} chars)...\n{text[-half:]}"


def append_dump(dump_dir: str, record: dict) -> None:
    if not dump_dir:
        return
    try:
        os.makedirs(dump_dir, exist_ok=True)
        path = os.path.join(dump_dir, f"pa_rollout_pid{os.getpid()}.jsonl")
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except Exception:  # noqa: BLE001  a failed dump must not crash training
        pass


def footprint_of(details: Any) -> tuple[bool, int]:
    """Takes (whether unrequested extra actions were judged, their number) from the verify details.

    The environment server puts the result of the "no unrequested extra actions" check in details["footprint"]
    (pa_envs/footprint.py); n_extra_writes being null (the task has no gold footprint) and the key being absent (an
    old server, --footprint off) both count as not judged."""
    fp = details.get("footprint") if isinstance(details, dict) else None
    n = fp.get("n_extra_writes") if isinstance(fp, dict) else None
    if isinstance(n, bool) or not isinstance(n, (int, float)) or n != n or n in (float("inf"), float("-inf")):
        return False, 0
    return True, max(0, int(n))


@dataclass
class ToolCall:
    name: str
    arguments: str  # JSON string (output of the parser)


def call_key(name: str, arguments: Any) -> str:
    """Identity of one tool call: tool name + the normalised string of its arguments (sorted keys, no whitespace).

    arguments may be a dict (already parsed) or a raw string (output of the parser / the original text when parsing
    failed). A raw string that parses into a JSON object is normalised as an object, otherwise the stripped original
    text is used, so that a call whose arguments are not a JSON object is still recognised when it is sent again
    unchanged.
    The training side (pa_rollout) and the offline scan scripts all use this one function, so there is a single rule."""
    args: Any = arguments
    if isinstance(arguments, str):
        try:
            args = json.loads(arguments) if arguments.strip() else {}
        except (json.JSONDecodeError, TypeError):
            args = None
    if isinstance(args, dict):
        norm = json.dumps(args, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    else:
        norm = arguments.strip() if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False, default=str)
    return f"{name}\x00{norm}"


class RepeatErrTracker:
    """Counts "the previous call with the same key returned an error and it is sent again unchanged" (one instance
    per trajectory).

    record(key, errored) → whether this call counts as a repeat (bool); if so n is incremented and one entry is added
    to detail (at most detail_cap entries; they go to the dump, not into the reward).
    Only the **previous** result of the same key matters: error → corrected arguments → the old arguments again still
    counts (the old arguments failed last time); error → sent again unchanged and it succeeds (the state changed) →
    a third time does not count (the previous one succeeded)."""

    def __init__(self, detail_cap: int = 20):
        self.last_err: dict[str, bool] = {}
        self.n = 0
        self.detail: list[dict] = []
        self.detail_cap = detail_cap

    def record(self, key: str, errored: bool, turn: int = 0) -> bool:
        repeat = bool(self.last_err.get(key, False))
        if repeat:
            self.n += 1
            if len(self.detail) < self.detail_cap:
                name, _, args = key.partition("\x00")
                self.detail.append({"turn": turn, "name": name, "args": args[:300], "n": self.n, "errored": bool(errored)})
        self.last_err[key] = bool(errored)
        return repeat


# --------------------------------------------------------------------------------------
# Polling counters
# --------------------------------------------------------------------------------------

# A fragment of the empty wake-up text: the user message that the environment appends to the conversation at a timed
# wake-up when nothing new has arrived (pa_envs/live/runtime.py LiveSession._advance).
# The result of live_poll carries no structured marker, so the text is the only thing to go by.
EMPTY_WAKEUP_MARK = "nothing new has come in"
WAIT_POLL_KEYS = ("wait_calls", "wait_minutes_calls", "empty_wakeup_calls", "empty_wakeup_wait_loops",
                  "empty_wakeup_poll_loops")
WAIT_POLL_MIN_KEYS = ("empty_wakeup_min_wait_loops", "empty_wakeup_min_poll_loops")
# Allow-list of the verbs of read-only tools. A tool spec (ToolSpec) only has name / description / parameters and no
# read / write flag, so the name is the only thing to go by. check is left out on purpose (check_in / checkout and
# the like may change state); view is included.
READ_ONLY_VERBS = frozenset({"get", "list", "search", "read", "view", "find", "lookup", "ls", "cat", "tree", "info",
                             "exists", "show"})


def is_read_only_tool(name: str) -> bool:
    """Recognises read-only / listing tools by name (rather too few than too many): the name is "App__action" and the
    first word of the action (after `__`, before the first `_`; whole-word, case-insensitive comparison) is in
    READ_ONLY_VERBS. Helper__list_jobs, Emails__get_email_by_id and Files__cat qualify; names without `__` (wait /
    set_wakeup / send_message_to_user), Helper__research and Shopping__checkout do not. For a call outside the tool
    list the caller records an empty name first (see count_wait_polling), so it never qualifies, whatever its name."""
    app, sep, func = str(name or "").partition("__")
    return bool(app and sep) and func.split("_")[0].lower() in READ_ONLY_VERBS


def _json_object(arguments: Any) -> dict | None:
    args = arguments
    if isinstance(arguments, str):
        try:
            args = json.loads(arguments) if arguments.strip() else {}
        except (json.JSONDecodeError, TypeError):
            return None
    return args if isinstance(args, dict) else None


def wait_kind(arguments: Any) -> str:
    """The form of one wait call: until | minutes | bare (no time limit); "" when the arguments are not a JSON object.

    Same test and same precedence as the environment (LiveSession._wait): until non-empty → until; otherwise minutes
    not None / empty string → minutes (0 and a mistyped non-integer count too: what the model wrote is "with
    minutes"); with both given it is until (the environment ignores minutes in that case)."""
    args = _json_object(arguments)
    if args is None:
        return ""
    if args.get("until"):
        return "until"
    if args.get("minutes") not in (None, ""):
        return "minutes"
    return "bare"


def count_wait_polling(turns: list[dict]) -> dict[str, int]:
    """Counts the polling in one episode (a pure function: a summary of the episode's turns in, the five integers of
    WAIT_POLL_KEYS out; shared by the training rollout and the offline statistics).

    turns: one item per assistant turn, in chronological order
        calls  all tool calls parsed in this turn [(real tool name, arguments as dict or JSON string)], whether or
               not they were executed (calls whose arguments are not a JSON object and calls skipped because of the
               parallel-call limit are included); a call that is not in the tool list of this episode (unknown
               tool) gets an empty name: in an environment without a wait tool, a wait the model makes up does not
               count as a wait call
        other  True = this turn contains an action that cannot be recognised: a plain-text reply (in an event-driven
               task = a message to the user), or a <tool_call> block that cannot be parsed
        wake   the wake-up message appended to the conversation after this turn: "empty" (empty wake-up, the text
               contains EMPTY_WAKEUP_MARK) | "msg" (a real message: notification / interruption / the user
               speaking) | "" (none: the model was not waiting and no notification was due, or the episode ended
               here)

    The five numbers:
    - wait_calls            number of calls named wait (all three forms count, also when the arguments are not a
                            JSON object)
    - wait_minutes_calls    those of them with wait_kind == "minutes"
    - empty_wakeup_calls    number of times wake == "empty". Only those appended to the conversation, which the
                            model can see, are counted; an empty wake-up that happens after the last turn of the
                            episode but is no longer appended (turn limit / context limit reached) is not counted:
                            it is not in the conversation record, so offline counting cannot see it either
    - empty_wakeup_wait_loops (strict consecutive empty waits) and empty_wakeup_poll_loops (list, then wait again):
      every pair of **adjacent** empty wake-ups (no other wake-up message in between) is classified by the assistant
      turns between the two, and each pair goes into one number only:
        · every turn has only wait calls (at least one, no other call, no other) → wait_loops += 1
        · every turn has only wait and read-only tools (is_read_only_tool), with at least one read-only call and no
          other → poll_loops += 1
          (wait(30) → list_jobs → wait(30) written in two turns, or list_jobs + wait(30) in parallel in one turn:
          both count)
        · anything else (a write, set_wakeup, send_message_to_user, an unknown tool, a plain-text reply, a block that
          cannot be parsed) → neither is incremented and the run is broken
      This is the same number as "for every run of consecutive empty wake-ups with streak >= 2, add streak − 1": a
      run contains streak − 1 pairs of adjacent empty wake-ups. Two long polling runs with a real message in between
      are two runs (the real message clears the pending empty wake-up); when the episode ends in the middle of a
      run, what has been appended to the conversation is counted as it is, nothing is added or removed.

    Edge cases:
    - several parallel calls in one turn: the turn is classified as a whole (all wait → strict; wait + read-only →
      list, then wait again; anything else mixed in → broken)
    - wait with both until and minutes: it counts as until and does not enter wait_minutes_calls (see wait_kind);
      whether it is a consecutive empty wait only depends on whether another empty wake-up follows, not on the form
      of the wait (a legitimate wait(until=deadline) followed by work after waking up → not counted; waking up,
      waiting again unchanged and getting another empty wake-up → counted)
    - a <tool_call> block that cannot be parsed between two empty wake-ups: broken (the intention cannot be
      recognised and it is not treated as a wait; this case has its own parse_err_penalty)
    - a wait with wrong arguments that the environment rejects (no waiting happened, no wake-up message), followed
      by a wait in the next turn that ends in an empty wake-up: both turns have only wait, so it still counts as a
      strict consecutive empty wait
    """
    out = dict.fromkeys(WAIT_POLL_KEYS, 0)
    link: str | None = None   # None: no pending empty wake-up; "": just woke up empty, no action since; "wait" /
                              # "poll": classification of the turns since the empty wake-up
    for t in turns:
        names = [str(n) for n, _ in t.get("calls") or []]
        for n, a in t.get("calls") or []:
            if n == "wait":
                out["wait_calls"] += 1
                out["wait_minutes_calls"] += int(wait_kind(a) == "minutes")
        if link is not None:
            if t.get("other") or not names or not all(n == "wait" or is_read_only_tool(n) for n in names):
                link = None
            elif link == "poll" or any(n != "wait" for n in names):
                link = "poll"
            else:
                link = "wait"
        wake = t.get("wake") or ""
        if wake == "empty":
            out["empty_wakeup_calls"] += 1
            if link == "wait":
                out["empty_wakeup_wait_loops"] += 1
            elif link == "poll":
                out["empty_wakeup_poll_loops"] += 1
            link = ""
        elif wake:
            link = None
    return out


def count_wait_polling_minutes(turns: list[dict]) -> dict[str, int]:
    """Counts, among the strict consecutive empty waits and the "list, then wait again" loops, those whose repeated
    wait is wait(minutes). A legitimate wait(until=deadline), or a wait() without arguments that is woken by an
    earlier alarm and then repeated unchanged, is not counted, to avoid false positives."""
    out = dict.fromkeys(WAIT_POLL_MIN_KEYS, 0)
    link: str | None = None
    last_wait_kind = ""
    for t in turns:
        calls = t.get("calls") or []
        names = [str(n) for n, _ in calls]
        if link is not None:
            if t.get("other") or not names or not all(n == "wait" or is_read_only_tool(n) for n in names):
                link = None
                last_wait_kind = ""
            else:
                if link == "poll" or any(n != "wait" for n in names):
                    link = "poll"
                else:
                    link = "wait"
                for n, a in calls:
                    if str(n) == "wait":
                        last_wait_kind = wait_kind(a)
        wake = t.get("wake") or ""
        if wake == "empty":
            if last_wait_kind == "minutes":
                if link == "wait":
                    out["empty_wakeup_min_wait_loops"] += 1
                elif link == "poll":
                    out["empty_wakeup_min_poll_loops"] += 1
            link = ""
            last_wait_kind = ""
        elif wake:
            link = None
            last_wait_kind = ""
    return out


def wait_turns_from_messages(messages: list[dict], tools: Any = None) -> list[dict]:
    """One conversation → the turn summary that count_wait_polling expects (for offline statistics / cross-checks;
    the training rollout does not go through here).

    Two notations are recognised: trace.messages of the training dump (PA_DUMP_TRACE=1; tool_calls is
    [{name, arguments}], wake-up messages carry kind=live_wake) and the messages of the evaluation
    run_episode_v3(keep_messages=True) (tool_calls is [{function: {name, arguments}}], user messages carry no kind).
    Everything before the first assistant message is the opening; a user message with a kind other than live_wake (a
    reply on the user's behalf, the next segment of a segmented task) is not a wake-up.
    tools: the tool names of this episode (trace.tools of the dump); when given, calls outside the list are recorded
    as unknown tools (empty name, the same protocol as the rollout); when not given, every call is taken by its name.
    Tool names are taken as written in the conversation: for an episode with tool-name perturbation
    (PA_TOOL_ALIAS_P > 0), map them back to the real names with the tool_alias mapping of the dump first."""
    known = None if tools is None else set(tools)
    turns: list[dict] = []
    for m in messages or []:
        role = m.get("role")
        if role == "assistant":
            calls = []
            for c in m.get("tool_calls") or []:
                fn = c.get("function") if isinstance(c.get("function"), dict) else c
                name = str(fn.get("name") or "")
                calls.append((name if known is None or name in known else "", fn.get("arguments")))
            turns.append({"calls": calls, "other": not calls, "wake": ""})
        elif not turns:
            continue
        elif role == "tool" and (m.get("content") == PARSE_ERROR_MSG or m.get("tool_call_id") == "parse_error"):
            turns[-1]["other"] = True
        elif role == "user" and m.get("kind", "live_wake") == "live_wake":
            turns[-1]["wake"] = "empty" if EMPTY_WAKEUP_MARK in str(m.get("content") or "") else "msg"
    return turns


@dataclass
class EpisodeStats:
    env: str
    task_id: str
    base: str = ""
    reward: float = 0.0
    success: bool = False
    verified: bool = False
    stop_reason: str = ""            # answered | max_turns | over_ctx | infra | prompt_overflow | no_generation
    invalid_reason: str = ""         # non-empty = invalid sample (no gradient, not in the group statistics)
    infra_errors: list[str] = field(default_factory=list)
    assistant_turns: int = 0
    user_turns: int = 0              # number of tool-feedback turns
    tool_calls: int = 0
    tool_errors: int = 0             # environment returned error=True + unknown tool + arguments not a JSON object
                                     # + over the parallel-call limit
    unknown_tool_calls: int = 0
    parse_errors: int = 0            # number of <tool_call> blocks that failed to parse
    truncated_turns: int = 0         # number of turns whose generation hit the per-turn limit
    final_answer: str | None = None
    verify_details: dict = field(default_factory=dict)
    wall_s: float = 0.0
    # ---- Preference episodes (all defaults when there is no profile) ----
    profile_id: str = ""
    profile_mode: str = ""           # informed (preferences written into the opening instruction) | hidden (not
                                     # told, only judged) | "" (no profile)
    consents: int = 0                # number of consents given on the user's behalf
    pref: dict | None = None         # result of pa_envs.prefs.pref_verify.pref_score (judged per trajectory on the
                                     # training side)
    restraint: bool = False          # restraint task (gold is empty and the task is not already satisfied in the
                                     # initial state / ARE meta.restraint)
    # ---- Segmented tasks (all defaults for other tasks) ----
    segments: int = 0                # number of segments of the task (observation.segments.n_segments from the
                                     # server); 0 = not a segmented session
    seg_turns: int = 0               # number of user turns (segment 2 of a feedback task has two turns, "feedback +
                                     # request", so this exceeds the number of segments)
    segments_done: int = 0           # index of the user turn that was reached (from 1; = seg_turns means all done)
    seg_forced: int = 0              # times the next segment was forced by the reserve (otherwise it starts after
                                     # the model has answered)
    seg_fail: list = field(default_factory=list)   # verify details.fail_segs: numbers of the failed segments (from 1)
    seg_log: list = field(default_factory=list)    # every segment entry: {index, kind, assistant_turn, forced}
    # ---- Repeated failing calls ----
    repeat_err_calls: int = 0        # times a call with the same name and arguments whose previous attempt returned
                                     # an error was sent again unchanged (call_key / RepeatErrTracker)
    repeat_err_detail: list = field(default_factory=list)  # every repeat: {turn, name, args, n, errored} (at most
                                                           # 20, dump only)
    # ---- Empty arguments ----
    empty_arg_err_calls: int = 0     # calls whose parsed arguments were empty or lacked a required parameter of the
                                     # tool schema, and for which the environment returned an error (from the first)
    parse_errors_empty: int = 0      # times a call block had body text but parsed into empty arguments (the text was
                                     # not wrapped in <parameter=…> tags; separate from the block-level parse_errors)
    # ---- Polling counters (counting rule: count_wait_polling; counted only, the deduction is in pa_reward; all 0
    #      for environments without a wait tool) ----
    wait_calls: int = 0              # total number of wait calls (without arguments / with until / with minutes)
    wait_minutes_calls: int = 0      # those of them with minutes
    empty_wakeup_calls: int = 0      # number of empty wake-ups (a timed wake-up where the environment says "nothing
                                     # new has come in")
    empty_wakeup_wait_loops: int = 0  # strict consecutive empty waits: after an empty wake-up only wait, then another
                                     # empty wake-up; every run of consecutive empty wake-ups with streak >= 2 adds
                                     # streak − 1
    empty_wakeup_poll_loops: int = 0  # list, then wait again: after an empty wake-up only read-only queries, then
                                     # wait, then another empty wake-up; counted the same way, no overlap with the
                                     # previous counter
    empty_wakeup_min_wait_loops: int = 0  # strict consecutive empty waits whose repeated wait is wait(minutes)
                                     # (narrowed to avoid false positives)
    empty_wakeup_min_poll_loops: int = 0  # "list, then wait again" loops whose repeated wait is wait(minutes)
    # ---- Context management (all defaults when ctx_mode=off) ----
    ctx_clears: int = 0              # number of clears triggered (= number of windows - 1)
    ctx_cleared_msgs: int = 0        # total number of tool results replaced by a placeholder
    ctx_chars_saved: int = 0         # characters saved
    ctx_windows: list = field(default_factory=list)   # after a clear, per window: {prompt_len, response_len, gen_tokens}
    ctx_emitted: int = -1            # index of the window handed to training (-1 = never cleared, the whole sequence
                                     # is one window)
    turn_budget: int = 0             # turn limit of this episode (computed per task when turns_rule=gold; stays 0
                                     # with fixed and does not appear in the dump)
    # ---- Event-driven tasks (all defaults, and absent from the dump, when the session is not event-driven) ----
    live: bool = False
    live_says: int = 0               # number of plain-text replies (sent to the user, the session goes idle)
    live_polls: int = 0              # number of times notifications were fetched (after every action)
    live_injected: int = 0           # number of notification / interruption / wake-up messages appended to the
                                     # conversation (role=user, mask=0)
    live_inject_turns: list = field(default_factory=list)   # assistant turn numbers after which a message was appended
                                                            # (the log-probability audit picks trajectories by it)
    live_done: bool = False          # the event list ran to its end (natural end); False = finished by the server
                                     # after the turn / context limit was reached

    @property
    def infra_error(self) -> bool:
        return bool(self.infra_errors)

    @property
    def invalid(self) -> bool:
        return bool(self.invalid_reason)

    def mark_infra(self, where: str, exc: BaseException) -> None:
        self.infra_errors.append(f"{where}: {type(exc).__name__}: {str(exc)[:300]}")
        if not self.invalid_reason:
            self.invalid_reason = f"infra_{where}"
