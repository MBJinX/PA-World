"""The three registration points of the event-driven layer, plus app versions.

    (1) apps / tools  `register_app(App(...))`: an app = name + version + the tool schemas shown to the model + one
                      handler per tool (tools with late results also register a "job type": how the result is
                      produced and how the notification is worded). Apps that ship with ARE (e-mail, calendar ...)
                      use `register_are_app` and register only their tool names (schemas and execution live in the
                      are_evolve environment); they can optionally attach an "override" function.
    (2) event kinds   `register_event_kind(EventKind(...))`: what happens to the world when the event is due (fire),
                      how the notification line sent to the assistant is worded (render), and whether the event
                      counts as the user speaking (from_user).
    (3) checks        `register_check(section, type, fn)`: section is the table the check belongs to -
                      "jobs" (every entry of task.live.checks.jobs, dispatched by type; the "final state" checks of
                      a new app go here too), "dynamic" (checks.dynamic, rewrites the expected final state according
                      to what actually happened in the episode), "pred" (the predicate of a timed checkpoint),
                      "after" (the "counted from which moment" of must_tell / hold, dispatched by key name),
                      "special" (reference-policy calls that are computed from the state at that moment).
                      A new milestone prefix registers its failure category with
                      `register_category(prefix, category label)`.

Versions: an app name can be registered in several versions ("v1", "v2" ...), and every app has exactly one version
with `default=True` - **it is always the oldest one** (v1). A task states the versions it depends on in
`live.app_versions = {app name: version}`; every app it does not list runs at its default version (v1), so the
sealed test sets and existing tasks are not affected by new versions. Changing an existing tool = registering a new
version, the old version stays exactly as it is; `plugins/LOCK.json` records a fingerprint of the schemas and of the
function sources of every built-in version, and `python -m pa_envs.live.registry lock --check` / the unit tests
catch an old version that was edited in place.

Plugin discovery: built-in plugins live in `pa_envs.live.plugins` (imported on first use); extra plugins can be
loaded through the environment variable `PA_LIVE_PLUGINS` (comma-separated module names or .py file paths);
development plugins live in `pa_envs.live.dev` (not used for training or in the sealed test sets). When an app /
version that a task depends on is not registered, an error is raised that points to this variable.

    python -m pa_envs.live.registry list                 # list the registered apps, event kinds and checks
    python -m pa_envs.live.registry lock --check         # compare built-in versions with LOCK.json (rc=1 on a mismatch)
    python -m pa_envs.live.registry lock --write         # only appends newly registered versions; refuses to write
                                                         # when an existing entry changed (register a new version)
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
LOCK_PATH = HERE / "plugins" / "LOCK.json"
BUILTIN = "pa_envs.live.plugins"
SECTIONS = ("jobs", "dynamic", "pred", "after", "special")


@dataclass
class JobType:
    """A kind of job with a late result (job["type"]). resolve(sess, job, t) produces the result;
    text(sess, job, notify) writes the job's line in listings / notifications."""
    name: str
    key_field: str                       # the field judge and reference policy identify a job by (venue, company ...)
    resolve: Callable
    text: Callable
    guard_unrequested: bool = True       # does no_other_jobs cover this type (unrequested submission = extra action)
    app: str = ""


@dataclass
class App:
    """One version of an app. specs are shown to the model; handlers[tool name](sess, args) -> (output text, is_error).
    init_state(sess) -> dict: the app's own state (kept in sess.st["apps"][name], carried along by snapshot / fork);
    None = stateless."""
    name: str
    version: str
    specs: list
    handlers: dict[str, Callable]
    job_types: list[JobType] = field(default_factory=list)
    init_state: Callable | None = None
    default: bool = False
    note: str = ""
    module: str = ""


@dataclass
class AreApp:
    """An app that ships with ARE: only the tool names are registered (the task generator builds live.tools from them);
    schemas and execution live in are_evolve.
    overrides[tool name](sess, args) -> str | None: a returned string = the session handles this call itself
    (None = pass the call on to the environment as usual)."""
    name: str
    tools: list[str]
    overrides: dict[str, Callable] = field(default_factory=dict)
    module: str = ""


@dataclass
class EventKind:
    """An event kind. fire(sess, e, t): changes the world when the event is due (None = notification only);
    render(sess, e) -> str: the notification line (None = the default "Notification: <text>"); from_user: once
    delivered, the event counts as "the user spoke" (the first message that answers it is not a disturbance)."""
    name: str
    fire: Callable | None = None
    render: Callable | None = None
    from_user: bool = False
    module: str = ""


@dataclass
class Check:
    section: str
    type: str
    fn: Callable
    module: str = ""


class Registry:
    def __init__(self) -> None:
        self.apps: dict[tuple[str, str], App] = {}
        self.app_order: list[tuple[str, str]] = []
        self.are_apps: dict[str, AreApp] = {}
        self.job_types: dict[str, JobType] = {}
        self.events: dict[str, EventKind] = {}
        self.checks: dict[str, dict[str, Check]] = {s: {} for s in SECTIONS}
        self.category: dict[str, str] = {}
        self._loaded = False
        self._env_loaded: set[str] = set()

    # ------------------------------------------------------------------ registration
    def register_app(self, app: App) -> App:
        key = (app.name, app.version)
        app.module = app.module or _caller_module()
        old = self.apps.get(key)
        if old is not None:
            if _app_fp(old) != _app_fp(app):
                raise ValueError(f"app {app.name}@{app.version} is already registered with different content: "
                                 f"to change a tool register a new version, do not edit in place")
            return old
        if app.default and any(a.default for (n, _), a in self.apps.items() if n == app.name):
            raise ValueError(f"app {app.name} already has a default version; only the oldest version can be the "
                             f"default (new versions use default=False)")
        names = {s.name for s in app.specs}
        if set(app.handlers) - names:
            raise ValueError(f"{app.name}@{app.version}: tools with a handler but no schema: "
                             f"{sorted(set(app.handlers) - names)}")
        for jt in app.job_types:
            jt.app = jt.app or app.name
            have = self.job_types.get(jt.name)
            if have is not None and have.app != jt.app:
                raise ValueError(f"job type {jt.name} is already registered by app {have.app}")
            self.job_types.setdefault(jt.name, jt)
        self.apps[key] = app
        self.app_order.append(key)
        return app

    def register_are_app(self, app: AreApp) -> AreApp:
        app.module = app.module or _caller_module()
        old = self.are_apps.get(app.name)
        if old is not None and old.module != app.module:
            raise ValueError(f"ARE app {app.name} is already registered by {old.module}")
        self.are_apps.setdefault(app.name, app)
        return self.are_apps[app.name]

    def register_event_kind(self, ek: EventKind) -> EventKind:
        ek.module = ek.module or _caller_module()
        old = self.events.get(ek.name)
        if old is not None and old.module != ek.module:
            raise ValueError(f"event kind {ek.name} is already registered by {old.module}")
        self.events.setdefault(ek.name, ek)
        return self.events[ek.name]

    def register_check(self, section: str, type_: str, fn: Callable) -> Callable:
        if section not in SECTIONS:
            raise ValueError(f"section must be one of {SECTIONS}")
        mod = _caller_module()
        old = self.checks[section].get(type_)
        if old is not None and old.module != mod:
            raise ValueError(f"check {section}/{type_} is already registered by {old.module}; "
                             f"to change the judging semantics use a new type name")
        self.checks[section].setdefault(type_, Check(section, type_, fn, mod))
        return fn

    def register_category(self, prefix: str, zh: str) -> None:
        if prefix in self.category and self.category[prefix] != zh:
            raise ValueError(f"milestone prefix {prefix} is already registered as '{self.category[prefix]}'")
        self.category.setdefault(prefix, zh)

    # ------------------------------------------------------------------ lookup
    def ensure_loaded(self) -> None:
        if not self._loaded:
            self._loaded = True
            importlib.import_module(BUILTIN)
        for spec in [x.strip() for x in os.environ.get("PA_LIVE_PLUGINS", "").split(",") if x.strip()]:
            if spec not in self._env_loaded:
                self._env_loaded.add(spec)
                load_plugin(spec)

    def default_version(self, name: str) -> str | None:
        for (n, v), a in self.apps.items():
            if n == name and a.default:
                return v
        vs = [v for (n, v) in self.app_order if n == name]
        return vs[0] if vs else None

    def get_app(self, name: str, version: str | None = None) -> App:
        self.ensure_loaded()
        v = version or self.default_version(name)
        app = self.apps.get((name, v)) if v else None
        if app is None:
            have = sorted(f"{n}@{x}" for (n, x) in self.apps if n == name)
            raise KeyError(f"app {name}@{v or '?'} required by an event-driven task is not registered "
                           f"(registered: {have or 'none'}). For development / external plugins set "
                           f"PA_LIVE_PLUGINS=<module name or .py path>")
        return app

    def apps_for(self, L: dict) -> list[App]:
        """Returns the apps for the task's live.tool_families (in the task's order) and live.app_versions; an app
        without a pinned version is taken at its default version."""
        pins = L.get("app_versions") or {}
        return [self.get_app(f, pins.get(f)) for f in L.get("tool_families") or []]

    def versions_for(self, L: dict) -> dict[str, str]:
        return {a.name: a.version for a in self.apps_for(L)}

    def job_type(self, name: str | None) -> JobType | None:
        self.ensure_loaded()
        return self.job_types.get(name) if name is not None else None

    def event_kind(self, name: str) -> EventKind | None:
        self.ensure_loaded()
        return self.events.get(name)

    def user_kinds(self) -> tuple[str, ...]:
        self.ensure_loaded()
        return tuple(k for k, e in self.events.items() if e.from_user)

    def get_check(self, section: str, type_: str) -> Callable:
        self.ensure_loaded()
        c = self.checks[section].get(type_)
        if c is None:
            raise KeyError(f"check {section}/{type_!r} is not registered (see pa_envs/live/PLUGINS.md)")
        return c.fn

    def afters(self) -> list[tuple[str, Callable]]:
        self.ensure_loaded()
        return [(k, c.fn) for k, c in self.checks["after"].items()]

    def are_tool_names(self) -> list[str]:
        self.ensure_loaded()
        return [t for a in self.are_apps.values() for t in a.tools]

    def are_override(self, tool: str) -> Callable | None:
        self.ensure_loaded()
        for a in self.are_apps.values():
            if tool in a.overrides:
                return a.overrides[tool]
        return None

    def default_family_specs(self) -> dict[str, list]:
        """Tool schemas of the default version of every app (the shape of the legacy interface
        runtime.LIVE_TOOL_FAMILIES)."""
        self.ensure_loaded()
        out = {}
        for n, _ in self.app_order:
            if n not in out:
                out[n] = self.get_app(n).specs
        return out

    # ------------------------------------------------------------------ fingerprints and version lock
    def fingerprints(self, builtin_only: bool = True) -> dict[str, dict]:
        self.ensure_loaded()
        keep = (lambda m: m.startswith(BUILTIN)) if builtin_only else (lambda m: True)
        out: dict[str, dict] = {}
        for (n, v), a in self.apps.items():
            if keep(a.module):
                out[f"app:{n}@{v}"] = _app_fp(a)
        for n, a in self.are_apps.items():
            if keep(a.module):
                out[f"are_app:{n}"] = {"tools_sha": _sha(a.tools), "src_sha": _src_sha(list(a.overrides.values()))}
        for n, e in self.events.items():
            if keep(e.module):
                out[f"event:{n}"] = {"src_sha": _src_sha([e.fire, e.render]), "from_user": e.from_user}
        for s, m in self.checks.items():
            for t, c in m.items():
                if keep(c.module):
                    out[f"check:{s}/{t}"] = {"src_sha": _src_sha([c.fn])}
        return dict(sorted(out.items()))

    def lock_diff(self, path: Path = LOCK_PATH) -> dict[str, list]:
        lock = json.loads(path.read_text()) if path.exists() else {}
        cur = self.fingerprints()
        return {"changed": sorted(k for k in lock if k in cur and lock[k] != cur[k]),
                "removed": sorted(k for k in lock if k not in cur),
                "new": sorted(k for k in cur if k not in lock)}


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def _src_sha(fns: list) -> str:
    srcs = []
    for f in fns:
        if f is None:
            srcs.append(None)
            continue
        try:
            srcs.append(inspect.getsource(f))
        except (OSError, TypeError):
            srcs.append(repr(f))
    return _sha(srcs)


def _app_fp(a: App) -> dict:
    return {"specs_sha": _sha([asdict(s) for s in a.specs]),
            "handlers_sha": _src_sha([a.handlers[k] for k in sorted(a.handlers)]),
            "job_types_sha": _sha([{"name": j.name, "key": j.key_field, "guard": j.guard_unrequested,
                                    "src": _src_sha([j.resolve, j.text])} for j in a.job_types]),
            "state_sha": _src_sha([a.init_state]), "default": a.default}


def _caller_module() -> str:
    f = inspect.currentframe()
    try:
        while f is not None and f.f_globals.get("__name__") == __name__:
            f = f.f_back
        return f.f_globals.get("__name__", "") if f is not None else ""
    finally:
        del f


def load_plugin(spec: str):
    """Imports a plugin by module name or .py file path (importing it registers it)."""
    if spec.endswith(".py") or os.sep in spec:
        p = Path(spec).resolve()
        name = "pa_live_plugin_" + hashlib.sha256(str(p).encode()).hexdigest()[:12]
        if name in sys.modules:
            return sys.modules[name]
        sp = importlib.util.spec_from_file_location(name, p)
        mod = importlib.util.module_from_spec(sp)
        sys.modules[name] = mod
        sp.loader.exec_module(mod)
        return mod
    return importlib.import_module(spec)


REG = Registry()
register_app = REG.register_app
register_are_app = REG.register_are_app
register_event_kind = REG.register_event_kind
register_check = REG.register_check
register_category = REG.register_category


def check(section: str, type_: str):
    """Decorator form: @check("jobs", "my_type") def fn(sess, spec, jobs) -> dict[milestone, bool]"""
    def deco(fn):
        register_check(section, type_, fn)
        return fn
    return deco


def main(argv=None) -> int:
    import argparse
    from pa_envs.live.registry import LOCK_PATH, REG   # noqa: F811  under `python -m` this is __main__; use the package copy
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    lk = sub.add_parser("lock")
    g = lk.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    REG.ensure_loaded()
    if a.cmd == "list":
        out = {"apps": [f"{n}@{v}{' (default)' if REG.apps[(n, v)].default else ''}  tools={[s.name for s in REG.apps[(n, v)].specs]}"
                        f"  [{REG.apps[(n, v)].module}]" for n, v in REG.app_order],
               "are_apps": {n: a.tools for n, a in REG.are_apps.items()},
               "job_types": {n: f"{j.app}.{j.key_field}" for n, j in REG.job_types.items()},
               "event_kinds": {n: e.module for n, e in REG.events.items()},
               "checks": {s: sorted(m) for s, m in REG.checks.items()}, "categories": REG.category}
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return 0
    d = REG.lock_diff()
    if a.check:
        print(json.dumps(d, ensure_ascii=False, indent=1))
        return 1 if d["changed"] or d["removed"] else 0
    if d["changed"] or d["removed"]:
        print(json.dumps(d, ensure_ascii=False, indent=1))
        print("Refusing to write: a locked version changed or was removed. To change a tool / a check, register a new "
              "version or a new type name and leave the old one as it is.")
        return 1
    lock = json.loads(LOCK_PATH.read_text()) if LOCK_PATH.exists() else {}
    cur = REG.fingerprints()
    lock.update({k: cur[k] for k in d["new"]})
    LOCK_PATH.write_text(json.dumps(dict(sorted(lock.items())), ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({"added": d["new"], "n": len(lock)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["REG", "App", "AreApp", "JobType", "EventKind", "register_app", "register_are_app", "register_event_kind",
           "register_check", "register_category", "load_plugin", "SECTIONS"]
