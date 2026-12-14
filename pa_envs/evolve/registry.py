"""Registry of the artefacts of the update loop: where new task bundles and new capabilities that passed the gates
live, and how the are_evolve environment reads them. Standard library only.

Layout (every root has the same structure; roots are layered in order; a later capability with the same name does not
override an earlier one, and a repeated task_id is an error):
    <root>/capabilities/<App>/capability.json   capability metadata (app, collections, AST-generated schema, source
                                                sha, provenance)
    <root>/capabilities/<App>/module.py         capability source written by a strong model (passed static review)
    <root>/tasks/<pack_id>.jsonl                 one task in the are_pa format per line (with world, gold_actions,
                                                expect, meta)
    <root>/judges/<ext_id>.json                  judge extension (judge_ext.JudgeExt; written only after passing the
                                                gates of op_extend_judge)
    <root>/manifest.jsonl                        one line per admission: time, round, kind, count, provenance

There are two default roots:
    CURATED_ROOT (pa_envs/scenarios/are_pa/ext/)   extensions checked in after manual review (does not exist yet; once
                                                   approved, copy the pool content there)
    POOL_ROOT                                      artefacts admitted to the pool automatically by the loop (not
                                                   checked in)
Both hold **new files** only; no existing file under scenarios is modified, and generate() of are_pa and the `are`
environment are not affected at all.

The code of generated apps that have been in the task pool is checked in under
WORLD_APPS/<App>/<version>/{capability.json,module.py} (manifest: WORLD_MANIFEST). An entry of a task's `cap_roots` can
be either a "pool root" as above or directly a capability directory (one that contains capability.json + module.py);
capability_dirs accepts both. An app can have several versions under the same name (old versions are kept for tasks
that test finding a workaround), and **one environment cannot hold two apps with the same name and different
content**: on such a conflict capability_dirs / load_authority_pool warn by default and keep the first one (so that
existing callers are not interrupted); with strict=True / on_conflict="raise" they raise CapabilityConflict. To build
environments grouped by the tasks' cap_roots, use load_authority_groups.
"""

from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path

PA_WORLD_ROOT = Path(__file__).resolve().parents[2]
CURATED_ROOT = PA_WORLD_ROOT / "pa_envs" / "scenarios" / "are_pa" / "ext"
POOL_ROOT = PA_WORLD_ROOT / "outputs" / "evolve" / "pool" / "are_pa"
EVOLVE_OUT = PA_WORLD_ROOT / "outputs" / "evolve"
# Authoritative task pool: pool.jsonl has one task per line (without world) + worlds/<sha16>.json
AUTHORITY_ROOT = PA_WORLD_ROOT / "pa_world" / "tasks"
# Code of the generated apps: apps/<App>/<version>/, with the manifest MANIFEST.json
WORLD_ROOT = PA_WORLD_ROOT / "pa_world" / "world"
WORLD_APPS = WORLD_ROOT / "apps"
WORLD_MANIFEST = WORLD_APPS / "MANIFEST.json"


class CapabilityConflict(ValueError):
    """An app with the same name but different content (another version) appears in one environment."""


class CapabilityConflictWarning(UserWarning):
    """Same as above, but the caller did not ask for strict mode: the first one is kept and only a warning is issued."""


def check_root(p) -> Path:
    """Seal check: a pool root may only be under EVOLVE_OUT, CURATED_ROOT, AUTHORITY_ROOT, WORLD_ROOT or the system
    temp directory (unit tests); evaluation directories are always rejected."""
    import tempfile
    r = Path(p).resolve()
    assert_not_eval_path(r)
    ok = [EVOLVE_OUT, CURATED_ROOT, AUTHORITY_ROOT, WORLD_ROOT, Path(tempfile.gettempdir())]
    inside = lambda d: r == d.resolve() or d.resolve() in r.parents  # noqa: E731
    if (PA_WORLD_ROOT / "benchmark").resolve() in [r, *r.parents] or not any(inside(d) for d in ok):
        raise ValueError(f"[seal check] pool root {p} is not inside the allow-list (outputs/evolve/, "
                         f"{CURATED_ROOT.relative_to(PA_WORLD_ROOT)}, {AUTHORITY_ROOT.relative_to(PA_WORLD_ROOT)}, "
                         f"{WORLD_ROOT.relative_to(PA_WORLD_ROOT)}, temp directory)")
    return Path(p)


def assert_not_eval_path(p) -> None:
    """Delegates to `assert_not_eval_path` of the held-out guard (it is not in a package, so it is loaded by file)."""
    import importlib.util
    path = PA_WORLD_ROOT / "benchmark" / "seal_guard.py"
    if not path.is_file():      # public release: the held-out guard is not shipped, nothing to protect
        return
    spec = importlib.util.spec_from_file_location("pa_world_seal_guard", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.assert_not_eval_path(p)


def pool_root() -> Path:
    """Root for automatic admission to the pool: the last entry of PA_WORLD_EVOLVE_ROOTS when it is set (for unit tests
    and isolated dry runs), otherwise POOL_ROOT."""
    env = os.environ.get("PA_WORLD_EVOLVE_ROOTS")
    if env:
        return check_root([p for p in env.split(os.pathsep) if p][-1])
    return POOL_ROOT


def default_roots() -> list[Path]:
    env = os.environ.get("PA_WORLD_EVOLVE_ROOTS")
    if env:
        return [check_root(p) for p in env.split(os.pathsep) if p]
    return [CURATED_ROOT, POOL_ROOT]


def is_capability_dir(d: Path | str) -> bool:
    d = Path(d)
    return (d / "capability.json").is_file() and (d / "module.py").is_file()


def capability_ident(d: Path | str) -> tuple[str, str]:
    """Capability directory -> (app name, content fingerprint source_sha). When capability.json yields no app, falls
    back to the directory name and an empty fingerprint."""
    d = Path(d)
    try:
        meta = json.loads((d / "capability.json").read_text(encoding="utf-8"))
        return str(meta.get("app") or d.name), str(meta.get("source_sha") or "")
    except (OSError, json.JSONDecodeError, AttributeError):
        return d.name, ""


def capability_dirs(roots: list[Path] | None = None, *, on_conflict: str = "warn") -> list[Path]:
    """The capability directories in the given roots, de-duplicated by app name, first one wins. A root entry can be
    either a pool root (looks at <root>/capabilities/<App>/) or directly a capability directory
    (<root>/capability.json + module.py, e.g. WORLD_APPS/<App>/<version>/).
    When an app name appears again with a different source_sha (another version): on_conflict="warn" (default) issues
    a CapabilityConflictWarning and keeps the first; "raise" raises CapabilityConflict; "ignore" is silent (the old
    behaviour). Same name and same content (copies in several places) is not a conflict."""
    out: list[Path] = []
    seen: dict[str, tuple[Path, str]] = {}
    cands: list[Path] = []
    for r in roots or default_roots():
        r = Path(r)
        if is_capability_dir(r):
            cands.append(r)
            continue
        d = r / "capabilities"
        if not d.is_dir():
            continue
        cands += [sub for sub in sorted(d.iterdir()) if is_capability_dir(sub)]
    for sub in cands:
        app, sha = capability_ident(sub)
        if app not in seen:
            seen[app] = (sub, sha)
            out.append(sub)
            continue
        first, sha0 = seen[app]
        if sha and sha0 and sha == sha0:
            continue
        msg = (f"two different versions of app {app} are loaded into one environment: first {first} "
               f"(sha {sha0 or '?'}), then {sub} (sha {sha or '?'}); "
               f"keeping the first makes the gold of tasks that depend on the second fail / gives them the wrong tool "
               f"signatures; build one environment per cap_roots group (registry.load_authority_groups)")
        if on_conflict == "raise":
            raise CapabilityConflict(msg)
        if on_conflict != "ignore":
            warnings.warn(msg, CapabilityConflictWarning, stacklevel=2)
    return out


def load_capabilities(roots: list[Path], *, strict: bool = True) -> list:
    """Load the capabilities of the given roots; with strict=True, same name with different content raises
    CapabilityConflict."""
    return [load_capability(d) for d in capability_dirs(roots, on_conflict="raise" if strict else "warn")]


def world_manifest() -> dict:
    """The content of WORLD_MANIFEST (an empty dict when it does not exist)."""
    try:
        return json.loads(WORLD_MANIFEST.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def norm_cap_root(c: str | Path) -> str:
    """Normalise a cap_roots entry to a string relative to PA_WORLD_ROOT (the meta.cap_roots stored in tasks can contain
    absolute paths)."""
    s = str(c)
    try:
        return str(Path(s).resolve().relative_to(PA_WORLD_ROOT)) if os.path.isabs(s) else s.rstrip("/")
    except ValueError:
        return s


def rows_by_cap_roots(rows: list[dict]) -> dict[tuple[str, ...], list[dict]]:
    """Group rows of the authoritative pool by cap_roots (normalised, sorted, de-duplicated). Tasks with empty
    cap_roots go into the group ()."""
    out: dict[tuple[str, ...], list[dict]] = {}
    for r in rows:
        key = tuple(sorted({norm_cap_root(c) for c in r.get("cap_roots") or []}))
        out.setdefault(key, []).append(r)
    return out


def task_files(roots: list[Path] | None = None) -> list[Path]:
    out = []
    for r in roots or default_roots():
        d = Path(r) / "tasks"
        if d.is_dir():
            out += sorted(p for p in d.iterdir() if p.suffix == ".jsonl")
    return out


def read_jsonl(path: Path | str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def write_jsonl(path: Path | str, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    tmp.replace(path)


def load_capability(d: Path | str):
    from .capability import build_capability
    d = Path(d)
    meta = json.loads((d / "capability.json").read_text(encoding="utf-8"))
    cap = build_capability((d / "module.py").read_text(encoding="utf-8"), meta.get("meta"))
    if meta.get("source_sha") and meta["source_sha"] != cap.sha:
        raise ValueError(f"{d}: module.py does not match the sha recorded in capability.json (edited by hand?)")
    return cap


def retired(roots: list[Path] | None = None) -> dict[str, dict]:
    """Tasks retired in the retired.jsonl of each root: task_id -> that row (why / round / ts). A later root can retire
    tasks of an earlier root; the task files of earlier rounds themselves are not touched (to reproduce the numbers of
    an earlier round, leave out the later roots)."""
    out: dict[str, dict] = {}
    for r in roots or default_roots():
        p = Path(r) / "retired.jsonl"
        if p.is_file():
            for row in read_jsonl(p):
                out.setdefault(row["task_id"], row)
    return out


def load_pool(roots: list[Path] | None = None, *, include_retired: bool = False,
              for_training: bool = False) -> tuple[list, list[dict]]:
    """Returns (list of capabilities, list of tasks). Retired tasks (retired.jsonl) are not returned by default.
    With for_training=True, tasks marked too_easy are removed as well (tasks that are too easy enter the pool but not
    the training set).
    A root that has a pool.jsonl is read as an authoritative pool (load_authority_pool); for a task_id that also
    occurs in another root, the first one wins."""
    roots = [check_root(r) for r in roots] if roots else None
    caps = [load_capability(d) for d in capability_dirs(roots)]
    tasks = []
    for p in task_files(roots):
        tasks += read_jsonl(p)
    if not include_retired:
        gone = retired(roots)
        if gone:
            tasks = [t for t in tasks if t["task_id"] not in gone]
    for r in roots or default_roots():
        if (Path(r) / "pool.jsonl").is_file():
            acaps, atasks = load_authority_pool(r, train_only=for_training)
            caps = merge_caps(caps, acaps)
            have = {t["task_id"] for t in tasks}
            tasks += [t for t in atasks if t["task_id"] not in have]
    if for_training:
        tasks = training_tasks(tasks)
    return caps, tasks


def merge_caps(base: list, extra: list, *, on_conflict: str = "warn") -> list:
    """Merge the capabilities of extra whose app name is not yet present into base (first one wins); same name with
    a different sha warns / raises according to on_conflict."""
    out = list(base)
    for c in extra or []:
        same = next((x for x in out if x.app == c.app), None)
        if same is None:
            out.append(c)
        elif same.sha != c.sha:
            msg = (f"two versions of app {c.app} are loaded into one environment (first sha {same.sha}, then sha "
                   f"{c.sha}); the first is kept; "
                   f"the gold of tasks that depend on the second will fail; build one environment per cap_roots group")
            if on_conflict == "raise":
                raise CapabilityConflict(msg)
            if on_conflict != "ignore":
                warnings.warn(msg, CapabilityConflictWarning, stacklevel=2)
    return out


def read_authority_rows(root: Path | str = AUTHORITY_ROOT) -> list[dict]:
    """Raw rows of the authoritative pool (with gates / dims7 / frozen_in / provenance etc.; the task body is in the
    task field, without world)."""
    return read_jsonl(Path(root) / "pool.jsonl")


def _authority_rows(root: Path, statuses: tuple, train_only: bool, ids: set | None) -> list[dict]:
    return [r for r in read_authority_rows(root) if r["status"] in statuses
            and (not train_only or r["train_eligible"]) and (ids is None or r["task_id"] in ids)]


def hydrate_task(row: dict, root: Path | str = AUTHORITY_ROOT) -> dict:
    """One row of the authoritative pool -> a complete task (world restored)."""
    t = dict(row["task"])
    t["world"] = json.loads((Path(root) / row["world_ref"]).read_text(encoding="utf-8"))
    return t


def load_authority_pool(root: Path | str = AUTHORITY_ROOT, *, statuses: tuple = ("active",),
                        train_only: bool = False, ids: set | None = None, strict: bool = False) -> tuple[list, list[dict]]:
    """Rebuild complete tasks from the authoritative pool (world restored). train_only=True keeps only train_eligible
    tasks.
    Capabilities are loaded in the order of the tasks' cap_roots and the first app with a given name wins. This loads
    **the whole pool at once**: when an app has several versions, the gold of some tasks fails and they get the wrong
    tool signatures (confirmed by replay). By default a CapabilityConflictWarning is issued; strict=True raises
    CapabilityConflict. To build environments correctly, use load_authority_groups (grouped by cap_roots)."""
    root = check_root(root)
    rows = _authority_rows(root, statuses, train_only, ids)
    tasks, cap_roots = [], []
    for r in rows:
        tasks.append(hydrate_task(r, root))
        cap_roots += [PA_WORLD_ROOT / norm_cap_root(c) for c in r.get("cap_roots") or []
                      if PA_WORLD_ROOT / norm_cap_root(c) not in cap_roots]
    caps = [load_capability(d) for d in capability_dirs(cap_roots, on_conflict="raise" if strict else "warn")] \
        if cap_roots else []
    return caps, tasks


def load_authority_groups(root: Path | str = AUTHORITY_ROOT, *, statuses: tuple = ("active",),
                          train_only: bool = False, ids: set | None = None) -> list[dict]:
    """Load the authoritative pool grouped by cap_roots (several versions under one name no longer fall back to
    first-wins):
    returns [{"cap_roots": (relative path, ...), "caps": [Capability], "tasks": [complete tasks], "rows": [raw rows]}].
    Within a group loading is strict (same name with different content raises CapabilityConflict, which means that
    the cap_roots of some task list two versions and the task pool has to be fixed).
    The caller runs make_env(g["tasks"], g["caps"], include_pool=False) for each group."""
    root = check_root(root)
    rows = _authority_rows(root, statuses, train_only, ids)
    out = []
    cache: dict[tuple[str, ...], list] = {}
    for key, rs in rows_by_cap_roots(rows).items():
        if key not in cache:
            cache[key] = load_capabilities([PA_WORLD_ROOT / c for c in key], strict=True) if key else []
        out.append({"cap_roots": key, "caps": cache[key], "tasks": [hydrate_task(r, root) for r in rs], "rows": rs})
    return out


# Two further kinds of task, stored separately in pool_ext.jsonl (fields: see SCHEMA.md): event-driven tasks
# (category=live) and external tasks (category=external)
def read_ext_rows(root: Path | str = AUTHORITY_ROOT, *, category: str | None = None, splits: tuple | None = None,
                  statuses: tuple = ("active",), train_only: bool = False) -> list[dict]:
    """Raw rows of pool_ext.jsonl; an empty list when the file does not exist. splits filters on the split field
    (train / core / same_type / unseen / reserve / hold)."""
    p = Path(root) / "pool_ext.jsonl"
    if not p.is_file():
        return []
    return [r for r in read_jsonl(p) if r["status"] in statuses and (category is None or r["category"] == category)
            and (splits is None or r["split"] in splits) and (not train_only or r["train_eligible"])]


def load_live_pool(root: Path | str = AUTHORITY_ROOT, *, splits: tuple | None = ("train",),
                   train_only: bool = True, ids: set | None = None) -> list[dict]:
    """Rebuild event-driven tasks as complete tasks (world restored), ready for make_env(tasks, include_pool=False);
    by default only the train_eligible tasks of the training side are returned."""
    root = check_root(root)
    rows = read_ext_rows(root, category="live", splits=splits, train_only=train_only)
    return [hydrate_task(r, root) for r in rows if ids is None or r["task_id"] in ids]


TOO_EASY_FIELD = "too_easy"


def is_too_easy(task: dict) -> bool:
    return bool((task.get("meta") or {}).get(TOO_EASY_FIELD))


def training_tasks(tasks: list[dict]) -> list[dict]:
    """For the training export: skips tasks with meta.too_easy."""
    return [t for t in tasks if not is_too_easy(t)]


def mark_too_easy(task: dict, info: dict | None = None) -> dict:
    """Returns a copy marked too_easy (info records which model solved it and how many times it passed every time)."""
    import copy
    t = copy.deepcopy(task)
    t.setdefault("meta", {})[TOO_EASY_FIELD] = True
    if info:
        t["meta"]["too_easy_info"] = info
    return t


def retire_tasks(rows: list[dict], root: Path | None = None, info: dict | None = None) -> int:
    """Retire tasks: every row has at least task_id and why. Appends to <root>/retired.jsonl (tasks already retired
    are not written again) and adds one line to the manifest."""
    root = Path(root or pool_root())
    have = set(retired([root]))
    new = [{"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **(info or {}), **r} for r in rows if r["task_id"] not in have]
    if not new:
        return 0
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "retired.jsonl", "a", encoding="utf-8") as f:
        for r in new:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    _manifest(root, {"kind": "retire", "n": len(new), "why": dict(_count(r.get("why") for r in new)), **(info or {})})
    return len(new)


def _count(xs) -> dict:
    out: dict = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return out


def _manifest(root: Path, row: dict) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "manifest.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **row}, ensure_ascii=False) + "\n")


def accept_tasks(pack_id: str, tasks: list[dict], info: dict | None = None, root: Path | None = None) -> Path:
    root = Path(root or pool_root())
    p = root / "tasks" / f"{pack_id}.jsonl"
    write_jsonl(p, tasks)
    _manifest(root, {"kind": "tasks", "pack_id": pack_id, "n": len(tasks), **(info or {})})
    return p


def accept_capability(cap, info: dict | None = None, root: Path | None = None) -> Path:
    root = Path(root or pool_root())
    d = root / "capabilities" / cap.app
    d.mkdir(parents=True, exist_ok=True)
    (d / "module.py").write_text(cap.source, encoding="utf-8")
    (d / "capability.json").write_text(json.dumps(cap.to_json(), ensure_ascii=False, indent=1), encoding="utf-8")
    _manifest(root, {"kind": "capability", "app": cap.app, "sha": cap.sha, "tools": cap.tool_names, **(info or {})})
    return d


def load_judges(roots: list[Path] | None = None) -> list[dict]:
    """The judge extensions in the pool (JSON returned as is; for the same ext_id the root that comes first wins, so
    manually reviewed extensions take precedence over automatically admitted ones)."""
    out, seen = [], set()
    for r in roots or default_roots():
        d = Path(r) / "judges"
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.json")):
            try:
                j = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(j, dict) and j.get("ext_id") and j["ext_id"] not in seen:
                seen.add(j["ext_id"])
                out.append(j)
    return out


def accept_judge(judge, info: dict | None = None, root: Path | None = None) -> Path:
    """Admit a judge extension that passed the gates: writes <root>/judges/<ext_id>.json and adds one line to the
    manifest."""
    root = Path(root or pool_root())
    d = root / "judges"
    d.mkdir(parents=True, exist_ok=True)
    j = judge.to_json() if hasattr(judge, "to_json") else dict(judge)
    j["status"] = "accepted"
    p = d / f"{j['ext_id']}.json"
    p.write_text(json.dumps(j, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    _manifest(root, {"kind": "judge", "ext_id": j["ext_id"], "coll": j.get("coll"), "author": j.get("author"),
                     **(info or {})})
    return p


# Hooks for environment updates: what else has to happen when a given kind of update occurs. On import,
# op_extend_judge registers "a new app was added as a capability -> also produce the checks for this app and send
# them through the same gates" (on_capability_added).
HOOKS: dict[str, list] = {"capability_added": []}


def register_hook(event: str, fn) -> None:
    if fn not in HOOKS.setdefault(event, []):
        HOOKS[event].append(fn)


def run_hooks(event: str, **kw) -> list:
    """Call the registered hooks one by one and return their results; a failing hook only yields an error entry and
    does not interrupt the caller (adding the capability itself proceeds as usual)."""
    if event == "capability_added":
        from . import op_extend_judge  # noqa: F401  makes sure the default hook is registered
    out = []
    for fn in list(HOOKS.get(event, [])):
        try:
            out.append(fn(**kw))
        except Exception as e:  # noqa: BLE001
            out.append({"hook": getattr(fn, "__name__", str(fn)), "error": f"{type(e).__name__}: {e}"[:300]})
    return out


def make_env(tasks: list[dict] | None = None, caps: list | None = None, *, include_pool: bool = True,
             include_base: bool = False, roots: list[Path] | None = None, **kw):
    """Build an are_evolve environment instance: the capabilities already in the pool (optionally plus caps) + the
    given tasks (optionally plus the tasks in the pool and the original are_pa tasks)."""
    from . import are_evolve_env  # noqa: F401  registers the environment
    from pa_envs import core
    pool_caps, pool_tasks = load_pool(roots) if include_pool else ([], [])
    all_caps = merge_caps(list(pool_caps), list(caps or []))
    all_tasks = list(tasks or [])
    if include_pool:
        ids = {t["task_id"] for t in all_tasks}
        all_tasks += [t for t in pool_tasks if t["task_id"] not in ids]
    return core.make("are_evolve", tasks=all_tasks, capabilities=all_caps, include_base=include_base, **kw)
