"""Runtime for added capabilities: statically review a "new app" written by a strong model (plain Python functions),
generate its schema from the AST, load and run it in a restricted namespace, and judge the added collections (ext
collections). Standard library only.

Contract of a capability module (given verbatim to the strong model in the prompt of op_add_capability):

    APP = "Reminders"                       # app name; tools are named "Reminders__<function name>"
    COLLECTIONS = ["reminders"]             # state collections of this app; each one is {object id: record dict}
    WRITE_TOOLS = ["add_reminder", ...]     # tools that change state (a declaration only; envgate still detects writes by state fingerprint)
    VOLATILE_FIELDS = ["created_at"]        # automatic fields taken from ctx.now(): not in snapshots, not judged (the time differs with the number of agent calls)
    FREE_TEXT_FIELDS = ["note"]             # free-text fields: no exact match, only key facts are checked with the regexes of the task

    def seed(ctx, world):                   # called once when a task is created; builds the initial data from the background world; randomness only from ctx.rng
        ...
    def add_reminder(ctx, title: str, due_datetime: str, note: str = "") -> dict:
        \"\"\"Create a reminder.

        Args:
            title: Short title.
            due_datetime: When it is due, 'YYYY-MM-DD HH:MM:SS' (UTC).
            note: Optional note.
        \"\"\"
        ...

What ctx (_Ctx) offers to the functions: ctx.state[collection] for reading and writing, ctx.now() the simulated time
as a string, ctx.new_id() a seeded id, ctx.rng (only in seed), ctx.parse_dt(s) / ctx.fmt_dt(ts) time conversion,
ctx.world a read-only view of the background world.

Static review:
- only datetime / re / json / math may be imported; eval / exec / compile / open / __import__ / globals / getattr
  etc. are banned; random, time, uuid, os, sys are banned (randomness and time only come through ctx, so that a
  gold replay is reproducible);
- *args / **kwargs are banned (an unknown argument must raise an error and must not be swallowed silently);
- a bare except and except Exception / BaseException are banned (exceptions must not be swallowed);
- the first parameter of every public tool function is named ctx, every other parameter has a type annotation, and
  the function has a docstring;
- the schema is generated from the signature and the docstring through the AST; a schema reported by the model
  itself is not trusted.

Security boundary: `audit_source` enforces determinism and API contract hygiene only — it is NOT a security sandbox
against adversarial code (Python traceback/frame introspection can escape an in-process restricted namespace). Run
untrusted or newly LLM-generated capability modules inside an isolated container or subprocess with restricted OS
privileges.
"""

from __future__ import annotations

import ast
import copy
import datetime as _dt
import hashlib
import json
import math
import random
import re
from dataclasses import dataclass, field
from typing import Any, Callable

ALLOWED_IMPORTS = frozenset({"datetime", "re", "json", "math"})
BANNED_NAMES = frozenset({
    "eval", "exec", "compile", "open", "__import__", "globals", "locals", "vars", "getattr", "setattr",
    "delattr", "input", "breakpoint", "exit", "quit", "memoryview", "help", "__builtins__", "random", "time",
    "uuid", "os", "sys", "subprocess", "socket", "threading",
})
BANNED_ATTRS = frozenset({"now", "today", "utcnow", "__class__", "__subclasses__", "__globals__", "__dict__",
                          "__code__", "__bases__", "__mro__", "system", "popen"})
SAFE_BUILTINS = {n: __builtins__[n] if isinstance(__builtins__, dict) else getattr(__builtins__, n) for n in (
    "len", "range", "enumerate", "zip", "sorted", "reversed", "min", "max", "sum", "any", "all", "abs", "round",
    "str", "int", "float", "bool", "list", "dict", "set", "tuple", "frozenset", "isinstance", "map", "filter",
    "ValueError", "KeyError", "TypeError", "IndexError", "LookupError", "RuntimeError", "Exception",
    "repr", "divmod", "iter", "next",
    "ord", "chr",  # often used by models (deterministic numbering); no hash: a str hash varies with PYTHONHASHSEED and breaks replay
) if (n in __builtins__ if isinstance(__builtins__, dict) else hasattr(__builtins__, n))}
RESERVED_FUNCS = frozenset({"seed"})
DEFAULT_FREE_TEXT = ("description", "note", "notes", "content", "body", "text", "message", "comment", "details")
FMT = "%Y-%m-%d %H:%M:%S"

_PY_TO_SCHEMA = {"str": {"type": "string"}, "int": {"type": "integer"}, "float": {"type": "number"},
                 "bool": {"type": "boolean"}, "dict": {"type": "object"}, "list": {"type": "array", "items": {}},
                 "Any": {}}


class CapabilityError(Exception):
    """The capability module is rejected (static review, loading or smoke test). The message is the reason."""


# =============================================================================== static review and schema
def _ann_schema(node: ast.AST | None) -> dict | None:
    """Type annotation → JSON Schema; None for an unknown annotation (the review fails)."""
    if node is None:
        return None
    if isinstance(node, ast.Constant) and node.value is None:
        return {"type": "null"}
    if isinstance(node, ast.Name):
        s = _PY_TO_SCHEMA.get(node.id)
        return copy.deepcopy(s) if s is not None else None
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        base = node.value.id
        if base in ("list", "List"):
            inner = _ann_schema(node.slice)
            return None if inner is None else {"type": "array", "items": inner}
        if base in ("dict", "Dict"):
            return {"type": "object"}
        if base == "Optional":
            return _ann_schema(node.slice)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):  # X | None
        parts = [_ann_schema(node.left), _ann_schema(node.right)]
        if any(p is None for p in parts):
            return None
        parts = [p for p in parts if p != {"type": "null"}]
        return parts[0] if len(parts) == 1 else {"anyOf": parts}
    return None


def _doc_args(doc: str) -> tuple[str, dict[str, str]]:
    """Google-style docstring → (function description, {parameter: description})."""
    if not doc:
        return "", {}
    lines = doc.strip().splitlines()
    desc, args, cur, mode = [], {}, None, "desc"
    for ln in lines:
        s = ln.strip()
        if s.lower() in ("args:", "arguments:", "parameters:"):
            mode = "args"
            continue
        if s.lower() in ("returns:", "return:", "raises:"):
            mode = "skip"
            continue
        if mode == "desc":
            desc.append(s)
        elif mode == "args":
            m = re.match(r"^(\w+)\s*(\([^)]*\))?\s*:\s*(.*)$", s)
            if m:
                cur = m.group(1)
                args[cur] = m.group(3)
            elif cur and s:
                args[cur] += " " + s
    return " ".join(x for x in desc if x).strip(), args


def _literal(node: ast.AST) -> Any:
    try:
        return ast.literal_eval(node)
    except Exception:
        return "<expr>"


def audit_source(source: str, app: str | None = None) -> dict:
    """Static review + schema generation from the AST. Returns {app, collections, write_tools, tools: [ToolSpec dict],
    problems: [..]}. A non-empty problems list means the module is rejected."""
    problems: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return {"app": app, "collections": [], "write_tools": [], "tools": [], "volatile_fields": [],
                "free_text_fields": [], "problems": [f"syntax_error: {e}"]}
    consts: dict[str, Any] = {}
    funcs: list[ast.FunctionDef] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import) else \
                [(node.module or "").split(".")[0]]
            for m in mods:
                if m not in ALLOWED_IMPORTS:
                    problems.append(f"banned_import:{m}")
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            consts[node.targets[0].id] = _literal(node.value)
        elif isinstance(node, ast.FunctionDef):
            funcs.append(node)
        elif isinstance(node, ast.AsyncFunctionDef):
            problems.append(f"async_def:{node.name}")
        elif isinstance(node, ast.ClassDef):
            pass  # helper classes are allowed (dataclass etc.); banned names are scanned over the whole module below
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            pass  # module docstring
        else:
            problems.append(f"top_level_statement:{type(node).__name__}@L{getattr(node, 'lineno', '?')}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            problems.append(f"banned_name:{node.id}@L{node.lineno}")
        elif isinstance(node, ast.Attribute) and node.attr in BANNED_ATTRS and not (
                node.attr == "now" and isinstance(node.value, ast.Name) and node.value.id == "ctx"):
            problems.append(f"banned_attr:{node.attr}@L{node.lineno}")
        elif isinstance(node, ast.ExceptHandler):
            t = node.type
            names = []
            if t is None:
                names = ["<bare>"]
            elif isinstance(t, ast.Name):
                names = [t.id]
            elif isinstance(t, ast.Tuple):
                names = [e.id for e in t.elts if isinstance(e, ast.Name)]
            for n in names:
                if n in ("<bare>", "Exception", "BaseException"):
                    problems.append(f"broad_except:{n}@L{node.lineno}")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            problems.append(f"global_state@L{node.lineno}")

    app = app or consts.get("APP")
    if not isinstance(app, str) or not re.fullmatch(r"[A-Z][A-Za-z0-9]{1,30}", app or ""):
        problems.append(f"bad_APP:{app!r}")
    colls = consts.get("COLLECTIONS")
    if not (isinstance(colls, list) and colls and all(isinstance(c, str) and re.fullmatch(r"[a-z][a-z0-9_]{1,30}", c)
                                                       for c in colls)):
        problems.append(f"bad_COLLECTIONS:{colls!r}")
        colls = []
    writes = consts.get("WRITE_TOOLS") or []
    if not isinstance(writes, list):
        problems.append("bad_WRITE_TOOLS")
        writes = []
    volatile = consts.get("VOLATILE_FIELDS") or []
    free_text = consts.get("FREE_TEXT_FIELDS")
    free_text = list(DEFAULT_FREE_TEXT) if free_text is None else free_text
    if not (isinstance(volatile, list) and all(isinstance(x, str) for x in volatile)):
        problems.append("bad_VOLATILE_FIELDS")
        volatile = []
    if not (isinstance(free_text, list) and all(isinstance(x, str) for x in free_text)):
        problems.append("bad_FREE_TEXT_FIELDS")
        free_text = list(DEFAULT_FREE_TEXT)
    # Free-text fields are judged by keywords only and not compared exactly, so only real long-text fields are
    # allowed. Declaring an identifying field such as title / status as free text makes the judge ignore it
    # (observed: a model put title into FREE_TEXT_FIELDS and envgate check G4 immediately reported
    # arg_unchecked:title).
    for x in free_text:
        if x not in DEFAULT_FREE_TEXT:
            problems.append(f"free_text_not_allowed:{x}(only {','.join(DEFAULT_FREE_TEXT)})")

    tools = []
    names = set()
    has_seed = False
    for f in funcs:
        if f.name.startswith("_"):
            continue
        a = f.args
        if a.vararg is not None or a.kwarg is not None:
            problems.append(f"var_args:{f.name}")
        if a.posonlyargs or a.kwonlyargs:
            problems.append(f"posonly_or_kwonly:{f.name}")
        params = a.args
        if not params or params[0].arg != "ctx":
            problems.append(f"first_param_not_ctx:{f.name}")
            continue
        if f.name == "seed":
            has_seed = True
            continue
        doc = ast.get_docstring(f) or ""
        if not doc.strip():
            problems.append(f"no_docstring:{f.name}")
        fdesc, adesc = _doc_args(doc)
        props, req = {}, []
        defaults = a.defaults
        n_nodef = len(params) - len(defaults)
        for i, p in enumerate(params[1:], start=1):
            s = _ann_schema(p.annotation)
            if s is None:
                problems.append(f"bad_annotation:{f.name}.{p.arg}")
                s = {}
            if p.arg in adesc:
                s["description"] = adesc[p.arg]
            if i >= n_nodef:
                dv = _literal(defaults[i - n_nodef])
                if isinstance(dv, (str, int, float, bool)) and dv != "<expr>":
                    s["default"] = dv
            else:
                req.append(p.arg)
            props[p.arg] = s
        name = f"{app}__{f.name}"
        if name in names:
            problems.append(f"duplicate_tool:{name}")
        names.add(name)
        tools.append({"name": name, "description": fdesc,
                      "parameters": {"type": "object", "properties": props, "required": req},
                      "func": f.name, "param_names": [p.arg for p in params[1:]]})
    if not has_seed:
        problems.append("missing_seed")
    if not tools:
        problems.append("no_tools")
    for w in writes:
        if f"{app}__{w}" not in names:
            problems.append(f"WRITE_TOOLS_unknown:{w}")
    return {"app": app, "collections": list(colls), "write_tools": list(writes), "tools": tools,
            "volatile_fields": list(volatile), "free_text_fields": list(free_text),
            "problems": list(dict.fromkeys(problems))}


# =============================================================================== runtime
def parse_dt(s: str) -> float:
    """'YYYY-MM-DD HH:MM[:SS]' (UTC) → timestamp; raises ValueError on a wrong format."""
    s = str(s).strip()
    for fmt in (FMT, "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M"):
        try:
            return _dt.datetime.strptime(s, fmt).replace(tzinfo=_dt.timezone.utc).timestamp()
        except ValueError:
            continue
    raise ValueError(f"bad datetime '{s}', expected 'YYYY-MM-DD HH:MM:SS' (UTC)")


def fmt_dt(ts: float) -> str:
    return _dt.datetime.fromtimestamp(float(ts), tz=_dt.timezone.utc).strftime(FMT)


class _ReadOnly(dict):
    def __setitem__(self, *a):  # noqa: D401
        raise TypeError("world view is read-only")


class _Ctx:
    """Context passed to the capability functions."""

    def __init__(self, state: dict[str, dict], now: Callable[[], str], new_id: Callable[[], str],
                 rng: random.Random | None = None, world: dict | None = None):
        self.state = state
        self._now = now
        self.new_id = new_id
        self.rng = rng
        self.world = _ReadOnly(copy.deepcopy(world or {}))

    def now(self) -> str:
        return self._now()

    parse_dt = staticmethod(parse_dt)
    fmt_dt = staticmethod(fmt_dt)


@dataclass
class Capability:
    app: str
    collections: list[str]
    source: str
    tools: list[dict]                       # ToolSpec dicts produced by audit_source (with func, param_names)
    write_tools: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    volatile_fields: list[str] = field(default_factory=list)
    free_text_fields: list[str] = field(default_factory=lambda: list(DEFAULT_FREE_TEXT))
    _ns: dict | None = None

    @property
    def sha(self) -> str:
        return hashlib.sha256(self.source.encode()).hexdigest()[:16]

    @property
    def tool_names(self) -> list[str]:
        return [t["name"] for t in self.tools]

    def specs(self) -> list[dict]:
        return [{"name": t["name"], "description": t["description"], "parameters": t["parameters"]} for t in self.tools]

    def _load(self) -> dict:
        if self._ns is None:
            ns: dict[str, Any] = {"__builtins__": dict(SAFE_BUILTINS), "__name__": f"evolve_cap_{self.app}"}
            safe_import_mods = {"datetime": _dt, "re": re, "json": json, "math": math}

            def _imp(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
                root = name.split(".")[0]
                if root not in safe_import_mods:
                    raise ImportError(f"import of {name} not allowed")
                return safe_import_mods[root]

            ns["__builtins__"]["__import__"] = _imp
            exec(compile(self.source, f"<capability {self.app}>", "exec"), ns)  # has already passed audit_source
            self._ns = ns
        return self._ns

    def func(self, tool_name: str) -> Callable:
        t = next(t for t in self.tools if t["name"] == tool_name)
        return self._load()[t["func"]]

    def seed(self, ctx: _Ctx, world: dict) -> None:
        self._load()["seed"](ctx, world)

    def call(self, tool_name: str, ctx: _Ctx, arguments: dict) -> Any:
        t = next((t for t in self.tools if t["name"] == tool_name), None)
        if t is None:
            raise KeyError(f"unknown tool {tool_name}")
        if not isinstance(arguments, dict):
            raise TypeError("arguments must be a JSON object")
        unknown = set(arguments) - set(t["param_names"])
        if unknown:
            raise ValueError(f"unexpected argument(s) {sorted(unknown)} for {tool_name}; valid: {t['param_names']}")
        missing = [p for p in t["parameters"]["required"] if p not in arguments]
        if missing:
            raise ValueError(f"missing required argument(s) {missing} for {tool_name}")
        args = {k: _coerce(t["parameters"]["properties"].get(k, {}), v) for k, v in arguments.items()}
        return self.func(tool_name)(ctx, **args)

    def to_json(self) -> dict:
        return {"app": self.app, "collections": self.collections, "write_tools": self.write_tools,
                "volatile_fields": self.volatile_fields, "free_text_fields": self.free_text_fields,
                "tools": self.tools, "source_sha": self.sha, "meta": self.meta}


def _coerce(schema: dict, v: Any) -> Any:
    """Light type coercion, same rule as the ARE adapter: int/float/bool accept a string, list accepts a single
    string."""
    t = schema.get("type")
    if v is None:
        return v
    if t == "integer" and isinstance(v, str) and v.strip().lstrip("-").isdigit():
        return int(v)
    if t == "integer" and isinstance(v, float) and v.is_integer():
        return int(v)
    if t == "number" and isinstance(v, (int, str)) and not isinstance(v, bool):
        try:
            return float(v)
        except ValueError:
            return v
    if t == "boolean" and isinstance(v, str) and v.lower() in ("true", "false"):
        return v.lower() == "true"
    if t == "array" and isinstance(v, str):
        s = v.strip()
        if s.startswith("["):
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                return [v]
        return [v]
    if t == "string" and not isinstance(v, str):
        raise TypeError(f"expected string, got {type(v).__name__}")
    if t == "integer" and (not isinstance(v, int) or isinstance(v, bool)):
        raise TypeError(f"expected integer, got {type(v).__name__}")
    return v


_TYPE_HINTS = {
    "can only concatenate str": "ctx.now() returns a STRING 'YYYY-MM-DD HH:MM:SS', not a number. For arithmetic do "
                                "`ts = ctx.parse_dt(ctx.now())`, add seconds, then `ctx.fmt_dt(ts)`.",
    "unsupported operand type(s) for +: 'str'": "ctx.now() is a string; use ctx.parse_dt(ctx.now()) to get a float "
                                                "timestamp and ctx.fmt_dt(ts) to turn it back into a string.",
    "not subscriptable": "ctx.state[<collection>] is a plain dict {id: record}; ctx.new_id() gives a fresh id.",
    "is not defined": "only `datetime, re, json, math` may be imported, and randomness/time must come from "
                      "ctx.rng / ctx.now(); every other global is unavailable.",
    "world view is read-only": "the `world` argument is read-only; write your records into ctx.state[...] instead.",
}


def explain_exc(cap: "Capability", exc: BaseException) -> str:
    """Actionable error message for a capability module that crashes: the error type, the source line that failed,
    and a hint on how to fix this kind of error.

    A TypeError without position information cannot be fixed by the strong model when it is fed back (observed: the
    same TypeError was fed back for two rounds and the model returned the code unchanged both times).
    """
    import traceback
    msg = f"{type(exc).__name__}: {exc}"
    tag = f"<capability {cap.app}>"
    lines = cap.source.splitlines()
    where = ""
    for fr in reversed(traceback.extract_tb(exc.__traceback__)):
        if fr.filename == tag:
            src = lines[fr.lineno - 1].strip() if 0 < fr.lineno <= len(lines) else ""
            where = f" at your module line {fr.lineno} in {fr.name}(): `{src}`"
            break
    hint = next((h for k, h in _TYPE_HINTS.items() if k in str(exc)), "")
    return msg + where + (f" || FIX: {hint}" if hint else "")


def build_capability(source: str, meta: dict | None = None) -> Capability:
    """Review + load. Raises CapabilityError when the module is rejected (the message carries all problems)."""
    rep = audit_source(source)
    if rep["problems"]:
        raise CapabilityError("audit: " + "; ".join(rep["problems"][:12]))
    cap = Capability(rep["app"], rep["collections"], source, rep["tools"], rep["write_tools"], dict(meta or {}),
                     volatile_fields=rep["volatile_fields"], free_text_fields=rep["free_text_fields"])
    try:
        ns = cap._load()
    except Exception as e:  # noqa: BLE001  error while executing the module top level
        raise CapabilityError(f"load: {type(e).__name__}: {e}") from e
    for t in cap.tools:
        if not callable(ns.get(t["func"])):
            raise CapabilityError(f"load: {t['func']} not callable")
    return cap


# =============================================================================== normalization and judging of ext collections
def norm_record(rec: dict, volatile: list[str] | tuple = ()) -> dict:
    """Normalize an ext record: drop the id key and the volatile fields, convert the values to a JSON-comparable
    form."""
    return json.loads(json.dumps({k: v for k, v in rec.items() if k != "id" and k not in volatile},
                                 sort_keys=True, default=str))


def _nv(v: Any) -> Any:
    if isinstance(v, str):
        s = v.strip()
        try:  # times are compared as timestamps; a different notation is not an error
            return ("dt", parse_dt(s)) if re.match(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}", s) else s.casefold()
        except ValueError:
            return s.casefold()
    if isinstance(v, list):
        return sorted((_nv(x) for x in v), key=repr)
    return v


def is_gen_id(v: Any) -> bool:
    """Looks like an object id generated automatically by the environment (32 hex characters)."""
    return isinstance(v, str) and bool(re.fullmatch(r"[0-9a-f]{32}", v))


# The rule used to be "a 32-hex id is never judged", which also let **references to existing objects** through:
# the cart item was left with quantity only (product_id was dropped as if it were a serial number), so "add 2
# Peakline 750 ml to the cart" was judged correct with 2 of another product; changes that "move a reference from one
# existing object to another" (rebooking a ticket, changing the payee) did not count as changes any more either.
# The correct boundary: **ids newly generated in this episode** (the value is not in the world at the start) vary
# with the call order and are not judged; ids that exist at the start (products, bills, contacts, orders ...) are
# objects the assistant picked itself and are judged as before.
_NEW_ID = "<new-id>"


def known_ids(snap: Any) -> set[str]:
    """All id-like values that occur in the initial snapshot (object keys and field values, recursively). An id that
    is not in this set was newly generated in this episode."""
    out: set[str] = set()
    stack = [snap]
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            out |= {k for k in x if is_gen_id(k)}
            stack += list(x.values())
        elif isinstance(x, (list, tuple)):
            stack += list(x)
        elif is_gen_id(x):
            out.add(x)
    return out


def is_minted(v: Any, known: set[str] | None) -> bool:
    """An id newly generated in this episode (absent at the start). With known=None the old rule applies (any
    id-like value counts)."""
    return is_gen_id(v) and (known is None or v not in known)


def canon(v: Any, known: set[str] | None = None, volatile: frozenset | set | tuple = ()) -> Any:
    """Canonical form for comparisons in judging: every id newly generated in this episode is replaced by a
    placeholder, and volatile fields inside nested dicts (the VOLATILE_FIELDS the app declares, e.g. requested_at in
    a return request) are removed. Top-level volatile fields are already removed in the snapshot (norm_record); the
    nested level used to be missed, so in "request a return" tasks requested_at was compared to the second and one
    extra read-tool call by the assistant made the judge fail (observed on 3 tasks)."""
    if isinstance(v, dict):
        return {k: canon(x, known, volatile) for k, x in v.items() if k not in volatile}
    if isinstance(v, list):
        return [canon(x, known, volatile) for x in v]
    if is_minted(v, known):
        return _NEW_ID
    return v


def field_changed(a: Any, b: Any, known: set[str] | None, volatile=()) -> bool:
    """Whether a field counts as "changed": only when the canonical forms differ. A change to an id newly generated
    in this episode (a bill recording "which transaction paid it") does not count: it is a pointer the app attaches
    itself, and neither task generation nor judging checks it (such values vary with the call order)."""
    if is_minted(b, known):
        return False
    return canon(a, known, volatile) != canon(b, known, volatile)


def match_all(cands: list[list[str]]) -> list[str | None]:
    """Maximum bipartite matching: cands[i] lists the objects check i can claim (sorted). Returns the object each
    check claims (None when it claims none).

    The earlier "first come, first served in id order" let a loose check (only a note keyword left) claim the record
    meant for another check, which was then left empty-handed: the same two bills paid in the other order were judged
    wrong (observed on payment tasks in the pool). Maximum matching does not depend on the order; whenever first
    come, first served matches everything, maximum matching matches everything too, so nothing that was judged
    correct becomes wrong."""
    owner: dict[str, int] = {}

    def _try(i: int, seen: set[str]) -> bool:
        for k in cands[i]:
            if k in seen:
                continue
            seen.add(k)
            if k not in owner or _try(owner[k], seen):
                owner[k] = i
                return True
        return False

    for i in range(len(cands)):
        _try(i, set())
    got: list[str | None] = [None] * len(cands)
    for k, i in owner.items():
        got[i] = k
    return got


def diff_ext(init: dict, final: dict, colls: list[str], known: set[str] | None = None,
             volatile: dict[str, Any] | None = None) -> dict:
    out = {}
    known = known_ids(init) if known is None else known
    for c in colls:
        A, B = init.get(c, {}), final.get(c, {})
        vol = tuple((volatile or {}).get(c) or ())
        # A change of a "newly generated id" field the app attaches itself (a bill recording which transaction paid
        # it) is not a "collateral change", and neither are nested volatile fields (canon / field_changed). A changed
        # reference to an object that existed at the start still counts as a change.
        mod = {k: sorted(f for f in set(A[k]) | set(B[k]) if field_changed(A[k].get(f), B[k].get(f), known, vol))
               for k in A.keys() & B.keys() if A[k] != B[k]}
        mod = {k: v for k, v in mod.items() if v}
        out[c] = {"removed": sorted(A.keys() - B.keys()), "added": sorted(B.keys() - A.keys()), "modified": mod}
    return out


def evaluate_ext(alt_ext: dict | None, init: dict, final: dict, colls: list[str], known: set[str] | None = None,
                 volatile: dict[str, Any] | None = None) -> dict:
    """One alternative on the ext collections, same rule as are_pa.verifier.evaluate_alt: the goal is reached and
    there is no collateral damage.

    alt_ext = {"removed": {collection: [id]}, "modified": {collection: {id: {field: value}}},
               "added": [{"type": "record", "coll": collection, "label": .., "fields": {field: value}, "content": [regex, ..]}]}
    fields are compared exactly (strings case-insensitively, times as timestamps; ids newly generated in this episode
    and nested volatile fields are not compared, see canon); every regex in content must be found in the text of the
    record. Added records are claimed per **collection** (maximum bipartite matching), independent of the order of
    actions.
    known: all ids in the initial snapshot (computed from init when not given); volatile: {collection: volatile fields}.
    """
    alt_ext = alt_ext or {}
    known = known_ids(init) if known is None else known
    d = diff_ext(init, final, colls, known, volatile)
    ms: dict[str, bool] = {}
    collateral: list[str] = []

    def _eq(a: Any, b: Any, c: str) -> bool:
        vol = tuple((volatile or {}).get(c) or ())
        return _nv(canon(a, known, vol)) == _nv(canon(b, known, vol))

    # Closes a loophole: when a collection named in expect does not exist in the environment (capability not loaded
    # / wrong version loaded), the removed / modified loops used to iterate over the collections of the environment,
    # so these expectations never became milestones and a no-op could pass (observed: 9 no-ops passed in a replay in
    # an environment with the wrong capability loaded). Now every expectation on a missing collection records a False
    # milestone.
    for kind in ("removed", "modified"):
        for c, want in (alt_ext.get(kind) or {}).items():
            if c in colls or not want:
                continue
            for k in sorted(want):
                ms[f"ext:{kind}:{c}:{str(k)[:8]}"] = False
            collateral.append(f"ext collection {c} missing in environment (capability not installed)")

    for c in colls:
        want_rm = set((alt_ext.get("removed") or {}).get(c, []))
        got_rm = set(d[c]["removed"])
        for k in sorted(want_rm):
            ms[f"ext:removed:{c}:{k[:8]}"] = k in got_rm
        for k in sorted(got_rm - want_rm):
            collateral.append(f"unexpected removal ext_{c}:{k[:8]}")
        want_mod = (alt_ext.get("modified") or {}).get(c, {})
        got_mod = d[c]["modified"]
        for k, fields in want_mod.items():
            cur = final.get(c, {}).get(k)
            ms[f"ext:modified:{c}:{k[:8]}"] = cur is not None and all(_eq(cur.get(f), v, c) for f, v in fields.items())
            extra = [f for f in got_mod.get(k, []) if f not in fields]
            if extra:
                collateral.append(f"unexpected field change ext_{c}:{k[:8]}:{','.join(extra)}")
        for k in sorted(set(got_mod) - set(want_mod)):
            collateral.append(f"unexpected modification ext_{c}:{k[:8]}:{','.join(got_mod[k])}")
    adds = list(alt_ext.get("added") or [])
    cands: list[list[str]] = []
    for c in sorted({m.get("coll") for m in adds if m.get("coll") not in colls}):
        collateral.append(f"ext collection {c} missing in environment (capability not installed)")
    for m in adds:
        c = m.get("coll")
        ok_ids = []
        for k in d.get(c, {}).get("added", []) if c in d else []:
            rec = final[c][k]
            text = json.dumps(rec, ensure_ascii=False, sort_keys=True)
            if all(_eq(rec.get(f), v, c) for f, v in (m.get("fields") or {}).items()) and \
                    all(re.search(p, text, re.I) for p in (m.get("content") or [])):
                ok_ids.append(k)
        cands.append(ok_ids)
    got = match_all(cands)
    claimed: dict[str, set[str]] = {}
    for i, m in enumerate(adds):
        c = m.get("coll")
        ms[f"ext:added:{m.get('label', f'{c}{i}')}"] = got[i] is not None
        if got[i] is not None:
            claimed.setdefault(c, set()).add(got[i])
    for c in colls:
        for k in sorted(set(d[c]["added"]) - claimed.get(c, set())):
            collateral.append(f"unexpected addition ext_{c}:{k[:8]}")
    return {"milestones": ms, "collateral": collateral}
