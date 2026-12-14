"""Tool-name / parameter-name perturbation for the training side (follows Hammer, arXiv 2410.04587).

**Used only by the training rollout (training/recipes/pa_mix/pa_rollout.py, enabled only when PA_TOOL_ALIAS_P > 0);
evaluation is never perturbed, protocol v3 is unchanged.**
This module consists of pure functions (standard library only) and does not touch the environment servers: the
server only ever sees real names.

When an episode is perturbed (decided by the episode seed, reproducible):
- every tool in the tool list of this episode gets an alias, in one of two modes:
    semantic: words are replaced by synonyms / reordered (Emails__send_email → Mail__dispatch_message)
    neutral : neutral names without meaning (tool_k3f9)
- every parameter (including properties of nested objects and of objects that are array elements) gets an alias
  with probability param_p (same mode), and required follows; tool descriptions, parameter descriptions, types and
  value constraints do not change.
- the model calls with aliases → `unmap_call` maps them back to the real name and the real parameter names before
  the environment executes the call. When the model uses real names directly: tool name → "unknown tool" error (the
  same as for any unknown tool); real name of a renamed parameter → the client returns an error and does not execute
  (otherwise the model could still get by with memorised parameter names).
- every real tool name in text the model sees is replaced by its alias (system prompt, task instruction, tool
  descriptions, tool outputs, user / notification messages appended to the conversation): names with an underscore
  are replaced at identifier boundaries; single-word names without an underscore (such as wait) are replaced only in
  code-like contexts (`wait`, 'wait', "wait", wait(). Parameter names in the form `wait(until=...)` are replaced
  too. Parameter names are not replaced in free text (date / query and the like are ordinary words); only quoted
  parameter names in error outputs are replaced.

The mapping is fixed within an episode; across episodes it is decided by the episode seed. The mapping tables and
the mode are recorded in the dump (`plan.summary()`).
"""

from __future__ import annotations

import copy
import hashlib
import random
import re
import string
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------------------------- synonym table
# Keys are lower-case words; values are candidates (one is picked). Only words that are common in tool names /
# parameter names are listed; words that are not in the table are kept as they are.
SYN: dict[str, tuple[str, ...]] = {
    # applications
    "emails": ("mail", "mailbox", "inbox"), "email": ("mail", "message", "letter"), "mail": ("email", "letter"),
    "messages": ("chat", "messenger", "texts"), "message": ("text", "note", "msg"), "messaging": ("chat",),
    "calendar": ("agenda", "schedule", "planner"), "contacts": ("people", "address_book", "directory"),
    "contact": ("person", "entry"), "files": ("storage", "drive", "docs"), "file": ("document", "doc"),
    "reservations": ("booking", "bookings", "tables"), "reservation": ("booking",), "helper": ("assistant", "aide", "agent"),
    "notes": ("memos", "notebook"), "note": ("memo",), "shopping": ("store", "shop"), "cab": ("taxi", "ride"),
    "system": ("os", "device"), "user": ("owner", "principal", "human"), "apartment": ("flat", "housing"),
    # verbs
    "send": ("dispatch", "deliver", "transmit", "post"), "get": ("fetch", "retrieve", "read", "obtain"),
    "list": ("enumerate", "browse", "show", "index"), "search": ("find", "lookup", "query"), "find": ("search", "locate"),
    "add": ("create", "insert", "new", "put"), "create": ("make", "new", "add"), "delete": ("remove", "erase", "drop"),
    "remove": ("delete", "drop"), "update": ("modify", "edit", "change"), "edit": ("modify", "update"),
    "read": ("view", "open", "load"), "reply": ("respond", "answer"), "respond": ("reply", "answer"),
    "forward": ("relay", "pass_on", "redirect"), "download": ("fetch", "save", "pull"), "request": ("ask", "order", "solicit"),
    "set": ("assign", "configure", "schedule"), "wait": ("idle", "pause", "hold", "sleep"), "cancel": ("abort", "revoke"),
    "book": ("reserve",), "move": ("relocate", "transfer"), "mark": ("flag", "tag"), "archive": ("stash", "file_away"),
    "research": ("investigate", "look_into", "study"), "nudge": ("remind", "ping", "prompt"), "cat": ("print", "show", "dump"),
    "open": ("view", "load"), "check": ("verify", "inspect"), "accept": ("approve", "confirm"), "decline": ("reject", "refuse"),
    "upload": ("push", "attach"), "write": ("save", "store"), "share": ("send",), "call": ("phone", "ring"), "order": ("buy", "purchase"),
    # nouns
    "event": ("appointment", "entry", "meeting"), "events": ("appointments", "entries", "meetings"),
    "attachments": ("files", "attached_files"), "attachment": ("file",), "quote": ("estimate", "price", "offer"),
    "table": ("seat", "spot"), "offer": ("proposal", "bid"), "requests": ("orders", "asks"), "wakeup": ("alarm", "reminder", "alert"),
    "conversation": ("thread", "chat"), "conversations": ("threads", "chats"), "folder": ("directory", "dir"), "inbox": ("mailbox",),
    "id": ("identifier", "key", "ref"), "ids": ("identifiers", "keys"), "query": ("terms", "text", "keywords"),
    "date": ("day",), "time": ("moment", "clock"), "datetime": ("timestamp",), "start": ("begin", "from"), "end": ("finish", "until"),
    "title": ("name", "heading"), "subject": ("topic", "title"), "content": ("body", "text"), "body": ("content", "text"),
    "text": ("content", "message"), "description": ("details", "summary"), "location": ("place", "venue"),
    "attendees": ("participants", "guests"), "recipients": ("to_list", "addressees"), "recipient": ("addressee", "target"),
    "cc": ("copy_to",), "path": ("location", "filepath"), "name": ("label", "title"), "phone": ("telephone",),
    "number": ("num",), "limit": ("max_items", "cap"), "offset": ("skip",), "until": ("till", "deadline"),
    "party": ("group",), "size": ("count",), "restaurant": ("venue", "eatery"), "price": ("cost",), "item": ("entry",),
    "items": ("entries",), "user_id": ("owner_id",), "status": ("state",), "info": ("details",), "details": ("info",),
    # words that are common in external environments (AppWorld / Automation-Pro / LegoEnv) and extension applications
    "payments": ("billing", "finance"), "payment": ("charge", "transfer"), "pay": ("settle", "remit"), "bill": ("invoice", "charge"),
    "schedule": ("plan", "queue"), "run": ("execute", "process", "trigger"), "due": ("pending", "outstanding"),
    "show": ("describe", "display", "view"), "api": ("endpoint", "service", "interface"), "apis": ("endpoints", "services"),
    "apps": ("applications", "programs"), "app": ("application", "program"), "doc": ("spec", "docs", "manual"),
    "fetch": ("http_call", "request", "invoke"), "encode": ("convert", "pack", "serialize"), "base64": ("b64", "base_sixty_four"),
    "decode": ("unpack", "parse"), "execute": ("run", "eval"), "python": ("code", "script"), "complete": ("finish", "submit"),
    "task": ("job", "assignment"), "uuid4": ("random_id", "new_uuid"), "datetime": ("now", "timestamp"), "login": ("sign_in",),
    "logout": ("sign_out",), "expenses": ("spending", "costs"), "expense": ("cost", "spend"), "photos": ("pictures", "images"),
    "photo": ("picture", "image"), "reminders": ("alerts", "notifications"), "reminder": ("alert",), "todo": ("tasks", "checklist"),
    "travel": ("trips", "itinerary"), "trip": ("journey",), "flight": ("plane",), "hotel": ("lodging", "stay"),
    "approve": ("accept", "sign_off"), "reject": ("decline", "deny"), "submit": ("file", "send_in"), "report": ("summary",),
    "tag": ("label",), "album": ("collection",), "complete_task": ("finish_job",), "account": ("profile",), "balance": ("funds",),
    "transfer": ("move", "send"), "note_id": ("memo_id",), "count": ("number", "total"), "total": ("sum",), "amount": ("sum", "value"),
    "value": ("amount",), "top": ("best", "first"), "k": ("n",), "url": ("address", "link"), "method": ("verb", "http_method"),
    "params": ("query_args", "parameters"), "headers": ("header_map",), "page": ("page_no",), "access": ("auth",), "token": ("key",),
}
# connecting words inside a name are not replaced and carry no meaning
STOP = {"to", "from", "and", "of", "by", "for", "in", "on", "the", "a", "an", "with", "all"}

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _words(s: str) -> list[str]:
    """Splits snake / camel case into words (digits stay attached to the preceding word)."""
    out: list[str] = []
    for part in s.split("_"):
        if not part:
            continue
        out += [w for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+[0-9]*|[0-9]+", part) if w]
    return [w.lower() for w in out] or [s.lower()]


def _syn_words(words: list[str], rng: random.Random) -> list[str]:
    return [rng.choice(SYN[w]) if w in SYN else w for w in words]


def semantic_name(real: str, rng: random.Random, taken: set[str]) -> str:
    """Synonym renaming: App__verb_noun → words replaced; when the method part has two or more words, the first word
    (the verb) is moved to the end with probability one half. Guarantees ≠ the real name and no duplicates."""
    app, sep, meth = real.partition("__")
    if not sep:
        app, meth = "", real
    w0 = _words(meth)
    mw = _syn_words(w0, rng)
    if len(mw) >= 2 and (rng.random() < 0.5 or mw == w0):   # always reorder when no word was replaced
        mw = mw[1:] + mw[:1]
    elif mw == w0:                                            # a single word that is not in the table: add a verb prefix
        mw = [rng.choice(("do", "invoke", "perform"))] + mw
    meth2 = "_".join(mw)
    if app:
        aw = _syn_words(_words(app), rng)
        app2 = "".join(w[:1].upper() + w[1:] for w in "_".join(aw).split("_"))
        cand = f"{app2}__{meth2}" if rng.random() < 0.7 else f"{app2.lower()}_{meth2}"
    else:
        cand = meth2
    return _uniq(cand, real, rng, taken)


def neutral_name(prefix: str, rng: random.Random, taken: set[str], n: int = 4) -> str:
    alpha = string.ascii_lowercase + string.digits
    while True:
        cand = prefix + "".join(rng.choice(alpha) for _ in range(n))
        if cand not in taken:
            taken.add(cand)
            return cand


def _uniq(cand: str, real: str, rng: random.Random, taken: set[str]) -> str:
    cand = re.sub(r"[^A-Za-z0-9_]", "_", cand).strip("_") or "fn"
    if cand[0].isdigit():
        cand = "f_" + cand
    if cand.lower() == real.lower():      # no word is in the synonym table: add an action suffix
        cand = cand + rng.choice(("_op", "_action", "_fn", "_call"))
    base, i = cand, 2
    while cand in taken:
        cand = f"{base}_{i}"
        i += 1
    taken.add(cand)
    return cand


def semantic_param(real: str, rng: random.Random, taken: set[str]) -> str:
    cand = "_".join(_syn_words(_words(real), rng))
    if cand == real:
        cand = real + rng.choice(("_value", "_arg", "_field"))
    return _uniq(cand, real, rng, taken)


# ---------------------------------------------------------------------------------------------- parameter mapping
@dataclass
class PMap:
    """Parameter mapping of one object level: props = {alias: (real name, sub-mapping)}; items = mapping of the array
    elements (when the parameter itself is an array)."""
    props: dict[str, tuple[str, "PMap | None"]] = field(default_factory=dict)
    items: "PMap | None" = None
    renamed_real: set[str] = field(default_factory=set)   # real names renamed at this level (used by the model → error)

    def to_json(self) -> dict:
        d: dict[str, Any] = {}
        if self.props:
            d["props"] = {a: [r, (c.to_json() if c else None)] for a, (r, c) in self.props.items()}
        if self.items is not None:
            d["items"] = self.items.to_json()
        return d

    def n_renamed(self) -> int:
        n = len(self.renamed_real)
        for _, c in self.props.values():
            n += c.n_renamed() if c else 0
        return n + (self.items.n_renamed() if self.items else 0)


def _single_struct(alts: list) -> int | None:
    """Returns the index of the branch of anyOf / oneOf that has structure (properties / items) when there is exactly
    one; otherwise None (no renaming inside)."""
    idx = [i for i, a in enumerate(alts) if isinstance(a, dict) and ("properties" in a or "items" in a)]
    return idx[0] if len(idx) == 1 else None


def _rename_schema(schema: Any, rng: random.Random, mode: str, param_p: float, depth: int = 0) -> tuple[Any, PMap | None]:
    """Returns (renamed copy of the schema, mapping); the mapping is None when there is no structure to rename."""
    if not isinstance(schema, dict) or depth > 6:
        return schema, None
    s = dict(schema)
    pm = PMap()
    touched = False
    props = s.get("properties")
    if isinstance(props, dict) and props:
        taken = set(props)
        new_props: dict[str, Any] = {}
        alias_of: dict[str, str] = {}
        for k, v in props.items():
            child, cmap = _rename_schema(v, rng, mode, param_p, depth + 1)
            a = k
            if _IDENT.match(k) and rng.random() < param_p:
                a = semantic_param(k, rng, taken) if mode == "semantic" else neutral_name("arg_", rng, taken, 3)
                pm.renamed_real.add(k)
                if isinstance(child, dict) and "title" in child:   # pydantic derives title from the real name (top_k → "Top K"): a leak
                    child = {x: y for x, y in child.items() if x != "title"}
            alias_of[k] = a
            new_props[a] = child
            pm.props[a] = (k, cmap)
            touched = touched or a != k or cmap is not None
        s["properties"] = new_props
        if isinstance(s.get("required"), list):
            s["required"] = [alias_of.get(r, r) if isinstance(r, str) else r for r in s["required"]]
    if isinstance(s.get("items"), dict):
        s["items"], pm.items = _rename_schema(s["items"], rng, mode, param_p, depth + 1)
        touched = touched or pm.items is not None
    for key in ("anyOf", "oneOf"):
        alts = s.get(key)
        if isinstance(alts, list):
            i = _single_struct(alts)
            if i is not None:
                alts = list(alts)
                alts[i], sub = _rename_schema(alts[i], rng, mode, param_p, depth + 1)
                s[key] = alts
                if sub is not None:   # merged into this level (the only structured branch of anyOf is the structure of this parameter)
                    pm.props.update(sub.props)
                    pm.items = pm.items or sub.items
                    pm.renamed_real |= sub.renamed_real
                    touched = True
    if not touched:
        return schema, None
    return s, pm


def _unmap_value(v: Any, pm: PMap | None, path: str, errs: list[str]) -> Any:
    if pm is None:
        return v
    if isinstance(v, dict) and pm.props:
        return _unmap_obj(v, pm, path, errs)
    if isinstance(v, list) and pm.items is not None:
        return [_unmap_value(x, pm.items, f"{path}[]", errs) for x in v]
    return v


def _unmap_obj(args: dict, pm: PMap, path: str, errs: list[str]) -> dict:
    out: dict = {}
    for k, v in args.items():
        if k in pm.props:
            real, cm = pm.props[k]
            out[real] = _unmap_value(v, cm, f"{path}{k}.", errs)
        elif k in pm.renamed_real:
            errs.append(f"{path}{k}")
        else:
            out[k] = v
    return out


def _map_value(v: Any, pm: PMap | None) -> Any:
    """Real arguments → alias arguments (the inverse of unmap)."""
    if pm is None:
        return v
    if isinstance(v, dict) and pm.props:
        r2a = {r: (a, c) for a, (r, c) in pm.props.items()}
        return {(r2a[k][0] if k in r2a else k): _map_value(x, r2a[k][1] if k in r2a else None) for k, x in v.items()}
    if isinstance(v, list) and pm.items is not None:
        return [_map_value(x, pm.items) for x in v]
    return v


# ---------------------------------------------------------------------------------------------- text replacement
def _name_pattern(names: list[str]) -> re.Pattern | None:
    """Names with an underscore (or __): identifier boundaries; single-word names: only in code-like contexts. Longer
    names first."""
    ids = sorted({n for n in names if "_" in n}, key=len, reverse=True)
    words = sorted({n for n in names if "_" not in n}, key=len, reverse=True)
    alts = []
    if ids:
        alts.append(r"(?<![A-Za-z0-9_])(?P<id>" + "|".join(map(re.escape, ids)) + r")(?![A-Za-z0-9_])")
    if words:
        w = "|".join(map(re.escape, words))
        alts.append(r"(?P<q>[`'\"])(?P<w1>" + w + r")(?P=q)")          # `wait` 'wait' "wait"
        alts.append(r"(?<![A-Za-z0-9_])(?P<w2>" + w + r")(?=\()")      # wait(
    return re.compile("|".join(alts)) if alts else None


@dataclass
class AliasPlan:
    mode: str                                   # semantic | neutral
    seed: int
    real2alias: dict[str, str]
    alias2real: dict[str, str]
    pmaps: dict[str, PMap | None]               # key: alias
    params: dict[str, Any] = field(default_factory=dict)   # key: alias → renamed parameters schema
    _pat: Any = None

    # ---- what the model sees ----
    def rename_specs(self, specs: list[dict]) -> list[dict]:
        """observation.tools (a list of ToolSpec dicts) → renamed copy (real tool names inside descriptions are
        replaced too)."""
        out = []
        for sp in specs:
            sp2 = copy.deepcopy(sp)
            a = self.real2alias.get(sp.get("name"), sp.get("name"))
            sp2["name"] = a
            if isinstance(sp2.get("description"), str):
                sp2["description"] = self.text(sp2["description"])
            params = copy.deepcopy(self.params.get(a, sp.get("parameters")))
            if isinstance(params, dict) and params.get("title") == f"{sp.get('name')}_args":   # pydantic: <tool name>_args
                params["title"] = f"{a}_args"
            sp2["parameters"] = self._texts(params)
            out.append(sp2)
        return out

    def _texts(self, x: Any) -> Any:
        """Replaces real tool names in every description text of a parameter schema (e.g. "as returned by list_apps")."""
        if isinstance(x, dict):
            return {k: (self.text(v) if k == "description" and isinstance(v, str) else self._texts(v)) for k, v in x.items()}
        if isinstance(x, list):
            return [self._texts(v) for v in x]
        return x

    def text(self, s: str) -> str:
        """Real tool names in free text → aliases; parameter names inside `alias(real_parameter=` are replaced too."""
        if not s or self._pat is None:
            return s

        def sub(m: re.Match) -> str:
            g = m.groupdict()
            if g.get("id"):
                return self.real2alias[g["id"]]
            if g.get("w1"):
                return g["q"] + self.real2alias[g["w1"]] + g["q"]
            return self.real2alias[g["w2"]]

        s = self._pat.sub(sub, s)
        return self._call_params(s)

    def _call_params(self, s: str) -> str:
        for a, pm in self.pmaps.items():
            if pm is None or not pm.renamed_real or (a + "(") not in s:
                continue
            r2a = {r: al for al, (r, _) in pm.props.items() if r in pm.renamed_real}
            s = re.sub(re.escape(a) + r"\(([^)]*)\)",
                       lambda m: a + "(" + re.sub(r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]*)(?=\s*=)",
                                                  lambda k: r2a.get(k.group(1), k.group(1)), m.group(1)) + ")", s)
        return s

    def tool_output(self, s: str, error: bool, alias: str | None = None) -> str:
        """Tool output: real tool names are replaced; in error outputs, quoted names of renamed parameters are replaced
        too (only those of this tool)."""
        s = self.text(s)
        if error and alias and self.pmaps.get(alias) is not None:
            pm = self.pmaps[alias]
            for al, (r, _) in pm.props.items():
                if r in pm.renamed_real:
                    s = re.sub(r"(['\"`])" + re.escape(r) + r"\1", lambda m, al=al: m.group(1) + al + m.group(1), s)
        return s

    # ---- calls sent by the model ----
    def unmap_call(self, alias: str, args: dict) -> tuple[str, dict, str]:
        """(alias, arguments) → (real name, real arguments, error text); a non-empty error text = do not execute, return
        this sentence to the model. The caller has already checked that the alias is in the tool list (not in it =
        unknown tool, reported as any unknown tool)."""
        real = self.alias2real[alias]
        pm = self.pmaps.get(alias)
        if pm is None or not isinstance(args, dict):
            return real, args, ""
        errs: list[str] = []
        out = _unmap_obj(args, pm, "", errs)
        if errs:
            valid = sorted(pm.props)
            return real, args, (f"Error: unknown parameter(s) {errs} for tool '{alias}'. "
                                f"Valid parameters: {valid}")
        return real, out, ""

    def alias_call(self, real: str, args: Any) -> tuple[str, Any]:
        """The opposite direction (only for tests / replaying reference solutions): (real name, real arguments) → (alias,
        alias arguments)."""
        a = self.real2alias[real]
        return a, _map_value(args, self.pmaps.get(a))

    def real_names(self, aliases: list[str]) -> list[str]:
        return [self.alias2real.get(a, a) for a in aliases]

    def summary(self) -> dict:
        """For the dump: mode, seed, tool mapping, parameter mapping (only tools with renamed parameters are listed)."""
        return {"mode": self.mode, "seed": self.seed, "tools": dict(self.real2alias),
                "params": {a: pm.to_json() for a, pm in self.pmaps.items() if pm is not None and pm.n_renamed()},
                "n_params_renamed": sum(pm.n_renamed() for pm in self.pmaps.values() if pm is not None)}


def episode_seed(base_seed: int, key: str) -> int:
    return int(hashlib.sha256(f"{base_seed}|{key}".encode()).hexdigest()[:16], 16)


def decide(p: float, semantic_frac: float, seed: int) -> str | None:
    """Whether this episode is perturbed and in which mode. Uses a random stream different from the one that builds
    the mapping, so that changing p does not change the mapping itself."""
    r = random.Random(seed ^ 0x5A5A5A5A)
    if p <= 0.0 or r.random() >= p:
        return None
    return "semantic" if r.random() < semantic_frac else "neutral"


def build_plan(specs: list[dict], mode: str, seed: int, param_p: float) -> AliasPlan:
    """specs: observation.tools (each {name, description, parameters})."""
    if mode not in ("semantic", "neutral"):
        raise ValueError(f"unknown perturbation mode {mode}")
    rng = random.Random(seed)
    reals = [sp["name"] for sp in specs]
    taken: set[str] = set(reals)
    r2a: dict[str, str] = {}
    for n in reals:
        r2a[n] = semantic_name(n, rng, taken) if mode == "semantic" else neutral_name("tool_", rng, taken)
    a2r = {a: r for r, a in r2a.items()}
    pmaps: dict[str, PMap | None] = {}
    renamed_params: dict[str, Any] = {}
    for sp in specs:
        a = r2a[sp["name"]]
        newp, pm = _rename_schema(sp.get("parameters") or {}, rng, mode, param_p)
        pmaps[a] = pm
        renamed_params[a] = newp if pm is not None else sp.get("parameters")
    plan = AliasPlan(mode=mode, seed=seed, real2alias=r2a, alias2real=a2r, pmaps=pmaps, params=renamed_params)
    plan._pat = _name_pattern(reals)
    return plan


def rename_observation(obs: dict, plan: AliasPlan) -> dict:
    """Shallow copy of the observation: tools renamed; real tool names in system_prompt and task.instruction replaced.
    The original obs is not modified."""
    o = dict(obs)
    o["tools"] = plan.rename_specs(list(obs.get("tools") or []))
    if isinstance(o.get("system_prompt"), str):
        o["system_prompt"] = plan.text(o["system_prompt"])
    if isinstance(o.get("task"), dict):
        t = dict(o["task"])
        if isinstance(t.get("instruction"), str):
            t["instruction"] = plan.text(t["instruction"])
        o["task"] = t
    return o
