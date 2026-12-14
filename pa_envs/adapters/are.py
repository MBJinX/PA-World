"""Adapter for Meta ARE (registered name `are`).

Upstream: meta-agents-research-environments 1.2.0 (MIT, package of the same name on PyPI). Only the app classes of
upstream are imported; no code is copied and the upstream files are not modified. **Gaia2 data is not used** (its
data card asks not to train on it): all tasks are produced programmatically by the generators in
`pa_envs/scenarios/are_pa/`; see that package.

How it runs
- The Environment event loop of ARE is not started. Every adapter instance holds 5 ARE app instances
  (Calendar=CalendarApp, Contacts=ContactsApp, Emails=EmailClientV2, Messages=MessagingAppV2[PHONE_NUMBER mode],
  Files=SandboxLocalFileSystem), and call_tool calls the AppTool of the app directly. Reason: the time-based event
  loop runs in real seconds (measured: an idle run with duration=20 takes 18 s), and the queue-based loop is
  restricted to oracle mode by the framework; the tasks here have no asynchronous environment events and need no
  event loop.
- The simulated clock is frozen at the `now` of the task (UTC) and advances by 1 second per tool call, so that the
  timestamps of new e-mails / messages are deterministic and ordered.
- reset = clear the state of every app, then load the world spec again (including rewriting the sandbox
  directory), about 1-3 ms. The ids of new objects come from the rng of each app; the rng is reseeded here per
  task_id (upstream set_seed uses hash(), which depends on PYTHONHASHSEED), so every reset of a task gives the same
  result.

Offline
- The state_directory of upstream SandboxLocalFileSystem defaults to hf://datasets/.../demo_filesystem, and
  load_state would fetch it from HF. Before the import this adapter forces DEMO_FS_PATH to a local empty directory
  and sets HF_HUB_OFFLINE=1, and it never calls Files.load_state (files are written straight into the sandbox
  directory), so it runs fully offline.

Tools
- The 5 apps have 53 agent tools in total; without Files__open (returns a file handle, meaningless for a JSON call)
  and Files__display (for the UI only), 51 are exposed. Tool names keep the "<app>__<method>" form of ARE, which
  satisfies the OpenAI naming rules. The JSON Schema is generated from the type annotations (upstream to_open_ai
  only gives string types such as "list[str]", which is not a valid schema); **kwargs is not exposed.
- Arguments are coerced lightly: int/float/bool accept a string, list accepts a single string, dict accepts a JSON
  string; an unknown argument name is an error.
- The output is JSON text: dataclasses are expanded into their fields, timestamp fields become UTC strings,
  attachments are listed by file name without their content, bytes are decoded as UTF-8 where possible.
  This differs from the str() output of ARE's own agent (upstream Email.__str__ has no email_id, so the model has
  nothing to refer to).
- A tool that raises → ToolResult.error=True with the content "Error: <type>: <message>".

Judging (rules only: no LLM call; the judge / soft checker of ARE are not used)
- A normalised snapshot (contacts, events, e-mails, messages, conversations, files) is taken at reset and at verify
  and handed to are_pa.verifier: success requires that every target milestone is reached **and** that there is no
  collateral damage (unplanned deletions / modifications / additions). See verifier.py for details.
- All times are UTC (timeutil.parse_utc); the unit test scenarios/are_pa/tests/test_timezone.py runs the regression
  under Asia/Shanghai and America/Los_Angeles.
- reward is binary by default (success → 1.0); details["progress"] is the fraction of milestones passed and can
  serve as dense shaping; with the constructor argument reward_mode="progress", reward is progress itself.
- The restraint family (empty gold) requires zero state changes and a non-empty final answer that hits the
  explanatory keywords; a no-op (no answer) fails, hence meta.noop_passes=False and answer_scored=True.

Snapshot, restore, fork (core.PAEnv.snapshot / restore / fork)
- Supported. The state lives in the in-memory app objects plus the sandbox directory. A snapshot = a deep copy of
  the data attributes of every app + the rng state + the bytes of the sandbox files + clock and counters; restore
  writes it back in place (app objects and tool bindings are not replaced).

Concurrency
- Every instance has its own app objects, clock and sandbox directory; the switch of upstream EventRegisterer is
  thread-local; the class-level fallback_stats dict of FallbackFileSystem is replaced by an instance-level empty
  dict in this adapter. Measured: no cross-talk under multi-threaded concurrency, so thread_safe=True. Pure Python
  computation is limited by the GIL; throughput is scaled by starting more server processes.
"""

from __future__ import annotations

import atexit
import base64
import copy
import dataclasses
import enum
import hashlib
import inspect
import json
import os
import random
import shutil
import tempfile
import threading
import types
import typing
from typing import Any

from pa_envs import core
from pa_envs.adapters._common import import_from, third_party_repo
from pa_envs.scenarios.are_pa import generate
from pa_envs.scenarios.are_pa import verifier as V
from pa_envs.scenarios.are_pa.timeutil import fmt_utc, parse_utc

_REPO = third_party_repo("meta-agents-research-environments")

# ---- Process-level temporary root: pa_world_are_<pid>_xxx. atexit does not run when the process is killed by
#      SIGTERM / SIGKILL, so the leftovers of dead processes are removed by pid at the next import ----
def _sweep_stale_roots() -> None:
    base = tempfile.gettempdir()
    for n in os.listdir(base):
        import re as _re
        m = _re.match(r"^pa_world_are_(\d+)_", n)
        if not m:
            continue
        pid = int(m.group(1))
        try:
            os.kill(pid, 0)
            continue  # the process is still alive
        except ProcessLookupError:
            shutil.rmtree(os.path.join(base, n), ignore_errors=True)
        except PermissionError:
            continue


_sweep_stale_roots()
_PROC_ROOT = tempfile.mkdtemp(prefix=f"pa_world_are_{os.getpid()}_")
atexit.register(shutil.rmtree, _PROC_ROOT, True)

# ---- offline: must be set before are.simulation.config is imported ----
_EMPTY_DEMO_FS = os.path.join(_PROC_ROOT, "empty_demo_fs")
os.makedirs(_EMPTY_DEMO_FS, exist_ok=True)
os.environ["DEMO_FS_PATH"] = _EMPTY_DEMO_FS
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

_old_tempdir = tempfile.tempdir
tempfile.tempdir = _PROC_ROOT  # upstream config mkdtemps a sandbox root at import; keep it under this process root so it is cleaned up too
try:
    with import_from(_REPO):
        from are.simulation.apps.app import Protocol
        from are.simulation.apps.calendar import CalendarApp, CalendarEvent
        from are.simulation.apps.contacts import Contact, ContactsApp, Gender, Status
        from are.simulation.apps.email_client import Email, EmailClientV2, EmailFolderName
        from are.simulation.apps.messaging_v2 import ConversationV2, MessageV2, MessagingAppMode, MessagingAppV2
        from are.simulation.apps.sandbox_file_system import SandboxLocalFileSystem
        from are.simulation.time_manager import TimeManager
finally:
    tempfile.tempdir = _old_tempdir

EXCLUDED_TOOLS = frozenset({"Files__open", "Files__display"})
_TIME_FIELDS = frozenset({"timestamp", "start_datetime", "end_datetime", "last_updated"})


class _SimClock(TimeManager):
    """Frozen simulated clock: time() advances only explicitly, in call_tool."""

    def __init__(self) -> None:
        super().__init__()
        self.t = 0.0

    def time(self) -> float:
        return self.t

    def time_passed(self) -> float:
        return 0.0


# ------------------------------------------------------------------------- task cache
_tasks_lock = threading.Lock()
_tasks_cache: dict[tuple, tuple[list[dict], dict[str, dict]]] = {}


def _load_tasks(seed: int, per_family: int, per_restraint: int) -> tuple[list[dict], dict[str, dict]]:
    key = (seed, per_family, per_restraint)
    with _tasks_lock:
        if key not in _tasks_cache:
            ts = generate(seed=seed, per_family=per_family, per_restraint=per_restraint)
            _tasks_cache[key] = (ts, {t["task_id"]: t for t in ts})
        return _tasks_cache[key]


# ------------------------------------------------------------------------- schema and arguments
def _schema(tp: Any) -> dict:
    if tp is str:
        return {"type": "string"}
    if tp is bool:
        return {"type": "boolean"}
    if tp is int:
        return {"type": "integer"}
    if tp is float:
        return {"type": "number"}
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if origin in (typing.Union, types.UnionType):
        inner = [a for a in args if a is not type(None)]
        if len(inner) == 1:
            return _schema(inner[0])
        return {"anyOf": [_schema(a) for a in inner]}
    if origin is list or tp is list:
        return {"type": "array", "items": _schema(args[0]) if args else {}}
    if origin is dict or tp is dict:
        return {"type": "object"}
    return {}


def _base_type(tp: Any) -> Any:
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if origin in (typing.Union, types.UnionType):
        inner = [a for a in args if a is not type(None)]
        return _base_type(inner[0]) if len(inner) == 1 else tp
    return origin or tp


def _var_kw_names(fn) -> set[str]:
    try:
        return {n for n, p in inspect.signature(fn).parameters.items() if p.kind is inspect.Parameter.VAR_KEYWORD}
    except (TypeError, ValueError):
        return set()


def _tool_spec(tool) -> core.ToolSpec:
    skip = _var_kw_names(tool.function)
    props, req = {}, []
    for a in tool.args:
        if a.name in skip:
            continue
        s = _schema(a.type_obj)
        if a.description:
            s["description"] = a.description
        if a.has_default and a.default is not None and isinstance(a.default, (str, int, float, bool)):
            s["default"] = a.default
        props[a.name] = s
        if not a.has_default:
            req.append(a.name)
    desc = (tool.function_description or "").strip()
    if tool.return_description:
        desc += f"\nReturns: {tool.return_description.strip()}"
    return core.ToolSpec(tool.name, desc, {"type": "object", "properties": props, "required": req})


def _coerce(tool, arguments: dict) -> dict:
    skip = _var_kw_names(tool.function)
    spec = {a.name: a for a in tool.args if a.name not in skip}
    out = {}
    for k, v in arguments.items():
        if k not in spec:
            raise ValueError(f"unexpected argument '{k}' for {tool.name}; valid arguments: {sorted(spec)}")
        bt = _base_type(spec[k].type_obj)
        if v is None:
            out[k] = v
            continue
        try:
            if bt is int and isinstance(v, str) and v.strip().lstrip("-").isdigit():
                v = int(v)
            elif bt is int and isinstance(v, float) and v.is_integer():
                v = int(v)
            elif bt is float and isinstance(v, (int, str)) and not isinstance(v, bool):
                v = float(v)
            elif bt is bool and isinstance(v, str) and v.lower() in ("true", "false"):
                v = v.lower() == "true"
            elif bt is list and isinstance(v, str):
                s = v.strip()
                v = json.loads(s) if s.startswith("[") else [v]
            elif bt is dict and isinstance(v, str):
                v = json.loads(v)
        except (ValueError, json.JSONDecodeError):
            pass  # left to the upstream type_check to report
        out[k] = v
    return out


# ------------------------------------------------------------------------- output
def _jsonable(x: Any) -> Any:
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    if isinstance(x, bytes):
        try:
            return x.decode("utf-8")
        except UnicodeDecodeError:
            return f"<{len(x)} bytes>"
    if isinstance(x, enum.Enum):
        return x.value
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        d = {}
        for f in dataclasses.fields(x):
            v = getattr(x, f.name)
            if f.name == "attachments":
                d[f.name] = sorted(v) if v else []
            elif f.name == "attachment":
                d[f.name] = None if v is None else "<binary attachment>"
            elif f.name in _TIME_FIELDS and isinstance(v, (int, float)) and not isinstance(v, bool):
                d[f.name] = fmt_utc(float(v))
            else:
                d[f.name] = _jsonable(v)
        return d
    if isinstance(x, dict):
        return {str(_jsonable(k)): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in x]
    return str(x)


def _render(x: Any) -> str:
    if isinstance(x, str):
        return x
    if isinstance(x, bytes):  # Files__cat returns bytes
        j = _jsonable(x)
        return j if isinstance(j, str) and not j.startswith("<") else json.dumps(j)
    return json.dumps(_jsonable(x), ensure_ascii=False)


def _stable_seed(*parts: str) -> int:
    return int(hashlib.sha256(":".join(parts).encode()).hexdigest()[:8], 16)


# ------------------------------------------------------------------------- adapter
@core.register("are")
class AREEnv(core.PAEnv):
    name = "are"
    thread_safe = True

    def __init__(self, seed: int = 0, per_family: int = 50, per_restraint: int = 20,
                 reward_mode: str = "binary") -> None:
        if reward_mode not in ("binary", "progress"):
            raise ValueError("reward_mode must be binary or progress")
        self.reward_mode = reward_mode
        self._tasks, self._by_id = _load_tasks(seed, per_family, per_restraint)
        self._root: str | None = None
        self._apps: dict[str, Any] | None = None
        self._tools: dict[str, Any] = {}
        self._specs: list[core.ToolSpec] = []
        self._task: dict | None = None
        self._init_snap: dict | None = None
        self._verified = False
        self._n_calls = 0
        self._n_errors = 0

    # ---- building the apps and loading data ----
    def _build(self) -> None:
        self._root = tempfile.mkdtemp(prefix="inst_", dir=_PROC_ROOT)
        self._clock = _SimClock()
        fs = SandboxLocalFileSystem(name="Files", sandbox_dir=self._root)
        fs.local_fs.fallback_stats = {}  # a class-level mutable dict upstream; made instance-level here
        cal = CalendarApp(name="Calendar")
        con = ContactsApp(name="Contacts")
        mail = EmailClientV2(name="Emails")
        msg = MessagingAppV2(name="Messages", mode=MessagingAppMode.PHONE_NUMBER)
        mail.connect_to_protocols({Protocol.FILE_SYSTEM: fs})
        msg.connect_to_protocols({Protocol.FILE_SYSTEM: fs})
        self._apps = {"Calendar": cal, "Contacts": con, "Emails": mail, "Messages": msg, "Files": fs}
        for app in self._apps.values():
            app.register_time_manager(self._clock)
            for t in app.get_tools():
                if t.name not in EXCLUDED_TOOLS:
                    self._tools[t.name] = t
        self._specs = [_tool_spec(t) for t in self._tools.values()]

    def _load_world(self, task: dict) -> None:
        w = task["world"]
        a = self._apps
        self._clock.t = parse_utc(w["now"])
        for name, app in a.items():  # reseed the rng for new object ids per task, for reproducibility (upstream set_seed depends on PYTHONHASHSEED)
            app.seed = _stable_seed(task["task_id"], name)
            app.rng = random.Random(app.seed)

        a["Calendar"].events = {
            e["event_id"]: CalendarEvent(
                event_id=e["event_id"], title=e["title"], start_datetime=parse_utc(e["start"]),
                end_datetime=parse_utc(e["end"]), tag=e["tag"], description=e["description"],
                location=e["location"], attendees=list(e["attendees"]))
            for e in w["events"]}

        a["Contacts"].contacts = {
            c["contact_id"]: Contact(
                first_name=c["first_name"], last_name=c["last_name"], contact_id=c["contact_id"],
                is_user=c["is_user"], gender=Gender(c["gender"]), age=c["age"], nationality=c["nationality"],
                city_living=c["city_living"], country=c["country"], status=Status(c["status"]), job=c["job"],
                description=c["description"], phone=c["phone"], email=c["email"], address=c["address"])
            for c in w["contacts"]}

        mail = a["Emails"]
        mail.user_email = w["user"]["email"]
        for f in mail.folders.values():
            f.emails = []
        for m in w["emails"]:
            mail.folders[EmailFolderName[m["folder"]]].emails.append(Email(
                sender=m["sender"], recipients=list(m["recipients"]), subject=m["subject"], content=m["content"],
                email_id=m["email_id"], parent_id=m["parent_id"], cc=list(m["cc"]),
                attachments={k: base64.b64encode(v.encode()) for k, v in m["attachments"].items()},
                timestamp=parse_utc(m["timestamp"]), is_read=m["is_read"]))
        for f in mail.folders.values():
            f.emails.sort(key=lambda e: e.timestamp, reverse=True)

        msg = a["Messages"]
        u = w["user"]
        msg.current_user_id, msg.current_user_name = u["phone"], u["full_name"]
        msg.id_to_name = {p: n for n, p in w["known_users"].items()}
        msg.id_to_name[u["phone"]] = u["full_name"]
        msg.name_to_id = {n: p for p, n in msg.id_to_name.items()}
        convs = {}
        for cv in w["conversations"]:
            msgs = [MessageV2(sender_id=x["sender"], message_id=x["message_id"], timestamp=parse_utc(x["timestamp"]),
                              content=x["content"]) for x in cv["messages"]]
            convs[cv["conversation_id"]] = ConversationV2(
                participant_ids=list(cv["participants"]), messages=msgs, title=cv["title"],
                conversation_id=cv["conversation_id"],
                last_updated=max((m.timestamp for m in msgs), default=self._clock.t))
        msg.conversations = convs

        fs = a["Files"]
        root = fs.tmpdir
        for entry in os.listdir(root):
            p = os.path.join(root, entry)
            shutil.rmtree(p) if os.path.isdir(p) and not os.path.islink(p) else os.remove(p)
        for d in ("Documents", "Downloads"):
            os.makedirs(os.path.join(root, d), exist_ok=True)
        for path, text in w["files"].items():
            real = fs._validate_path(path)
            os.makedirs(os.path.dirname(real), exist_ok=True)
            with open(real, "wb") as fh:
                fh.write(text.encode())

    def _snapshot(self) -> dict:
        a = self._apps
        snap: dict[str, dict] = {k: {} for k in V.COLLECTIONS}
        for cid, c in a["Contacts"].contacts.items():
            snap["contacts"][cid] = V.norm_contact(vars(c))
        for eid, e in a["Calendar"].events.items():
            snap["events"][eid] = V.norm_event(vars(e), e.start_datetime, e.end_datetime)
        for fname, folder in a["Emails"].folders.items():
            for m in folder.emails:
                raw = {k: V.b64_raw(v) for k, v in (m.attachments or {}).items()}
                snap["emails"][m.email_id] = V.norm_email(vars(m), fname.value, raw)
        for cid, cv in a["Messages"].conversations.items():
            parts = sorted(V.digits(p) for p in cv.participant_ids)
            snap["conversations"][cid] = {"participants": parts, "title": cv.title or ""}
            for m in cv.messages:
                snap["messages"][m.message_id] = {
                    "conversation_id": cid, "participants": parts, "sender": V.digits(m.sender_id),
                    "content": m.content or "", "attachment_name": getattr(m, "attachment_name", None) or ""}
        root = a["Files"].tmpdir
        for dp, _, fns in os.walk(root):
            for fn in fns:
                p = os.path.join(dp, fn)
                with open(p, "rb") as fh:
                    snap["files"]["/" + os.path.relpath(p, root)] = V.sha(fh.read())
        return snap

    # ---- PAEnv ----
    def list_tasks(self, split: str) -> list[core.Task]:
        return [core.Task(t["task_id"], self.name, t["split"], t["instruction"],
                          {**t["meta"], "family": t["family"], "category": t["category"]})
                for t in self._tasks if t["split"] == split]

    def reset(self, task_id: str) -> core.Observation:
        task = self._by_id.get(task_id)
        if task is None:
            raise KeyError(f"unknown task: {task_id}")
        if self._apps is None:
            self._build()
        self._task = task
        self._load_world(task)
        self._init_snap = self._snapshot()
        self._verified = False
        self._n_calls = self._n_errors = 0
        t = core.Task(task["task_id"], self.name, task["split"], task["instruction"],
                      {**task["meta"], "family": task["family"], "category": task["category"]})
        return core.Observation(t, list(self._specs), task["system_prompt"])

    def call_tool(self, name: str, arguments: dict[str, Any]) -> core.ToolResult:
        if self._task is None:
            return core.ToolResult("Error: environment not reset", error=True)
        if self._verified:
            return core.ToolResult("Error: episode already verified", error=True)
        self._n_calls += 1
        tool = self._tools.get(name)
        if tool is None:
            self._n_errors += 1
            return core.ToolResult(f"Error: unknown tool '{name}'. Available tools: {', '.join(self._tools)}",
                                   error=True)
        if not isinstance(arguments, dict):
            self._n_errors += 1
            return core.ToolResult("Error: arguments must be a JSON object", error=True)
        try:
            kwargs = _coerce(tool, arguments)
        except ValueError as e:
            self._n_errors += 1
            return core.ToolResult(f"Error: {e}", error=True)
        self._clock.t += 1.0
        try:
            out = tool(**kwargs)
        except Exception as e:  # wrong argument type (upstream type_check raises TypeError), nonexistent id, etc.
            self._n_errors += 1
            return core.ToolResult(f"Error: {type(e).__name__}: {e}", error=True)
        return core.ToolResult(_render(out))

    def verify(self, final_answer: str | None = None) -> core.VerifyResult:
        if self._task is None:
            raise RuntimeError("the environment has not been reset")
        self._verified = True
        u = self._task["world"]["user"]
        ctx = {"user_name": u["full_name"], "user_phone": u["phone"], "user_email": u["email"]}
        r = V.verify(self._task["expect"], self._init_snap, self._snapshot(), ctx, final_answer)
        m = self._task["meta"]
        details = {
            **r, "family": self._task["family"], "category": self._task["category"],
            "restraint": m["restraint"], "gold_empty": m["gold_empty"], "noop_passes": m["noop_passes"],
            "answer_scored": m["answer_scored"], "n_actions": self._n_calls, "exec_errors": self._n_errors,
        }
        reward = r["progress"] if self.reward_mode == "progress" else float(r["success"])
        return core.VerifyResult(float(reward), bool(r["success"]), details)

    # ---- snapshot, restore (hooks of core.PAEnv) ----
    # The whole state lives in the in-memory app objects, plus the sandbox directory of Files:
    #   the data attributes of every app (events / contacts / folders / conversations / the mapping of user phone
    #   numbers ...) are deep-copied as a whole, the rng is saved with getstate(); the wiring between apps
    #   (internal_fs, time_manager, the tool registries) is left alone, so after a restore the tools are still bound
    #   to the original apps;
    #   the sandbox directory is saved as {relative path: bytes} plus a list of directories (every file of these
    #   tasks is a few hundred bytes, so keeping them in memory is fastest);
    #   the adapter itself: simulated clock, call counters, verified flag, current task and the initial snapshot
    #   (the verifier compares against it for collateral damage).
    _APP_SKIP = frozenset({
        "name", "_initial_args", "_initial_kwargs", "add_event_callbacks", "_tool_registries", "time_manager",
        "internal_fs", "rng",
        # wiring and caches of Files (an fsspec file-system object)
        "tmpdir", "local_fs", "dircache", "_fs_token_", "_cached", "_intrans", "_transaction",
        "_invalidated_caches_in_transaction", "storage_args", "storage_options", "state_directory",
    })

    def _capture_state(self) -> dict:
        if self._task is None or self._apps is None:
            raise RuntimeError("the environment has not been reset; cannot take a snapshot")
        apps = {}
        for n, app in self._apps.items():
            data = {k: v for k, v in vars(app).items() if k not in self._APP_SKIP}
            apps[n] = {"data": copy.deepcopy(data), "rng": app.rng.getstate()}
        root = self._apps["Files"].tmpdir
        dirs, files = [], {}
        for dp, dns, fns in os.walk(root):
            rel = os.path.relpath(dp, root)
            for d in dns:
                dirs.append(os.path.normpath(os.path.join(rel, d)))
            for fn in fns:
                with open(os.path.join(dp, fn), "rb") as fh:
                    files[os.path.normpath(os.path.join(rel, fn))] = fh.read()
        return {"task_id": self._task["task_id"], "apps": apps, "dirs": sorted(dirs), "files": files,
                "clock": self._clock.t, "n_calls": self._n_calls, "n_errors": self._n_errors,
                "verified": self._verified, "init_snap": self._init_snap}

    def _apply_state(self, p: dict) -> None:
        if self._task is None or self._apps is None or self._task["task_id"] != p["task_id"]:
            self.reset(p["task_id"])
        for n, app in self._apps.items():
            saved = p["apps"][n]
            for k in [k for k in vars(app) if k not in self._APP_SKIP and k not in saved["data"]]:
                delattr(app, k)  # attributes that appeared only after the snapshot
            for k, v in copy.deepcopy(saved["data"]).items():
                setattr(app, k, v)
            app.rng.setstate(saved["rng"])
        fs = self._apps["Files"]
        root = fs.tmpdir
        for entry in os.listdir(root):
            q = os.path.join(root, entry)
            shutil.rmtree(q) if os.path.isdir(q) and not os.path.islink(q) else os.remove(q)
        for d in p["dirs"]:
            os.makedirs(os.path.join(root, d), exist_ok=True)
        for rel, data in p["files"].items():
            with open(os.path.join(root, rel), "wb") as fh:
                fh.write(data)
        fs.invalidate_cache()
        self._clock.t = p["clock"]
        self._n_calls, self._n_errors, self._verified = p["n_calls"], p["n_errors"], p["verified"]
        self._init_snap = p["init_snap"]  # created at reset and read-only afterwards, so the reference can be shared

    def gold_actions(self) -> list[core.GoldAction] | None:
        if self._task is None:
            return None
        return [core.GoldAction(a["name"], json.loads(json.dumps(a["arguments"]))) for a in self._task["gold_actions"]]

    def gold_answer(self) -> str | None:
        return None if self._task is None else self._task["gold_answer"]

    def close(self) -> None:
        if self._root:
            shutil.rmtree(self._root, ignore_errors=True)
        self._root = None
        self._apps = None
        self._tools = {}
        self._task = None
