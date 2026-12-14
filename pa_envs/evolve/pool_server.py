"""Pool server for are_evolve: loads capabilities and tasks from `PA_WORLD_EVOLVE_ROOTS`; the registered name is still
`are_evolve`.

    python -m pa_envs.server --env are_evolve \\
        --module pa_envs.evolve.pool_server --port 14000

`pa_envs.server` can only pass JSON through `--env-kwargs`, so a `Capability` object cannot be handed in. A server
started directly with `--env are_evolve` therefore gets an empty environment with no generated apps and no tasks
(gold is bound to fail). This module replaces `are_evolve` in the registry with a factory: at server start it calls
`registry.load_pool(default_roots())`, i.e. for every root directory in `PA_WORLD_EVOLVE_ROOTS` its `capabilities/`
(or the root itself when it is a capability directory of the form `<App>/<version>/`) plus `<root>/tasks/*.jsonl`;
an authoritative pool root (one that has a `pool.jsonl`) is read with `load_authority_pool`.

**One server can hold only one version of an app with a given name** (`load_pool`: first one with that name wins),
so `PA_WORLD_EVOLVE_ROOTS` must give exactly one version directory per app. To serve several versions at once, group by
cap_roots and start one set of servers per group (the grouping of `load_authority_groups`).

When `tasks` / `capabilities` are given explicitly in the constructor arguments (`--env-kwargs`), they are used and
the root directories are not read. `include_base` defaults to False (the original are_pa tasks are not added). Use
this module only as the server's `--module`; do not import it in other processes.

**Per-task tool list trimming** (`PA_POOL_TOOLS=task`; the default `all` does not trim): in each episode only the
tools of "the five standard apps + the generated apps used by this task's gold / `meta.segmented.apps`" are sent to
the model, and when that exceeds `segment_tasks.MAX_TOOLS` (40), rarely used tools that the gold does not need are
removed in the order of `TRIM_TOOLS`. This is the same protocol under which the `pass_by_model` records in the task
pool were measured. The capabilities themselves are all loaded as usual (the `ext` data in the world is unchanged);
only the tools of unused apps are not exposed: with everything loaded and no trimming, one measured batch of tasks
had 103 tools and about 53k characters of schema; after trimming there are at most 40 tools.
"""
from __future__ import annotations

import os
import sys

from pa_envs import core

from . import are_evolve_env as E
from . import registry as R

# The trimming rule lives in pa_envs.protocol.task_tool_names (evaluation protocol v3 calls the same function);
# these two names are kept for older callers
from pa_envs.protocol import STD_APPS, task_apps  # noqa: E402,F401


class PoolEnv(E.AREEvolveEnv):
    """Trims the tool list per task in every episode (`_all_specs` keeps the full list; recomputed on reset)."""

    def reset(self, task_id: str):
        from pa_envs.protocol import task_tool_names
        obs = super().reset(task_id)
        if getattr(self, "_all_specs", None) is None:
            self._all_specs = list(self._specs)
        task = self._by_id[task_id]
        if isinstance(task.get("live"), dict):   # event-driven task: LiveSession sets the tools (live.tools)
            self._specs = list(self._all_specs)
            obs.tools = list(self._specs)
            return obs
        keep = set(task_tool_names([s.name for s in self._all_specs], task))
        specs = [s for s in self._all_specs if s.name in keep]
        self._specs = specs
        obs.tools = list(specs)
        return obs


def _factory(tasks: list[dict] | None = None, capabilities: list | None = None,
             include_base: bool = False, **kw):
    if tasks is None or capabilities is None:
        roots = R.default_roots()
        pool_caps, pool_tasks = R.load_pool(roots)
        if capabilities is None:
            capabilities = pool_caps
        if tasks is None:
            tasks = pool_tasks
        print(f"PA_POOL_SERVER roots={[str(r) for r in roots]} caps={[c.app for c in capabilities]} "
              f"tasks={len(tasks)} tools={os.environ.get('PA_POOL_TOOLS', 'all')}", file=sys.stderr, flush=True)
        if not tasks:
            raise SystemExit("[pool_server] no task loaded: check that PA_WORLD_EVOLVE_ROOTS has <root>/tasks/*.jsonl"
                             f" (current PA_WORLD_EVOLVE_ROOTS={os.environ.get('PA_WORLD_EVOLVE_ROOTS')!r})")
    if os.environ.get("PA_LIVE_PLUGINS"):   # import extra plugins at server start (fail fast on import errors)
        from pa_envs.live.registry import REG
        REG.ensure_loaded()
        print(f"PA_POOL_SERVER live_plugins={os.environ['PA_LIVE_PLUGINS']} "
              f"apps={[f'{n}@{v}' for n, v in REG.app_order]}", file=sys.stderr, flush=True)
    cls = PoolEnv if os.environ.get("PA_POOL_TOOLS", "all") == "task" else E.AREEvolveEnv
    return cls(tasks=tasks, capabilities=capabilities, include_base=include_base, **kw)


core._REGISTRY[E.ENV_NAME] = _factory
