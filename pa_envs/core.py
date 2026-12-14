"""Unified interface of the personal-assistant environment collection.

Each existing environment (AppWorld, ARE, AgentDojo, WorkBench, NeMo workplace_assistant ...) gets one `PAEnv`
subclass as its adapter. The adapter is installed in that environment's own venv and wrapped into an HTTP service
by `server.py`; the training side only uses `client.py` and does not depend on the package of any environment.
The conflicting dependencies of the environments (e.g. the pydantic version pinned by AppWorld) are thus resolved
by process isolation.

This file uses only the standard library, so the venv of any environment can import it directly.

Life cycle of one episode:
    env.reset(task_id)                 → Observation (task instruction + available tools)
    env.call_tool(name, args) × N      → ToolResult
    env.verify(final_answer)           → VerifyResult (reward ∈ [0, 1])
    env.close()

Conventions:
- The reward is decided by rules inside the environment (state diff / assertions); no LLM is called. Tasks whose
  judging really depends on an LLM should be filtered out by the adapter in list_tasks, or marked with
  `needs_llm_judge=True` in VerifyResult.details.
- The episode ends after verify; calling call_tool afterwards is a usage error.
- gold_actions is used by the quality probes (gold replay check, no-op control); tasks without a gold return None.

Snapshot, restore, fork (optional capability; the "undo" and "stop midway" kinds of feedback rely on it):
    sid = env.snapshot()               → snapshot id (kept in this instance, discarded on close/clear_snapshots)
    env.restore(sid)                   → world state and per-episode counters (action log, clock, verified flag)
                                         go back to the moment of the snapshot
    env.fork(sid, n, factory)          → n new instances, each restored to that snapshot, independent of each other
An adapter only has to implement the two hooks `_capture_state` / `_apply_state`; calling these methods on an
adapter that does not implement them raises SnapshotNotSupported (a subclass of NotImplementedError).
`supports_snapshot(env)` asks for the capability beforehand.
"""

from __future__ import annotations

import abc
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Callable


class SnapshotNotSupported(NotImplementedError):
    """The adapter does not implement snapshot/restore/fork. The server reports it as HTTP 501."""


class SnapshotNotFound(KeyError):
    """The snapshot id does not exist (misspelt, already dropped, or owned by another instance). The server reports
    it as HTTP 404."""

    def __str__(self) -> str:  # KeyError wraps its message in quotes by default
        return str(self.args[0]) if self.args else "snapshot not found"


@dataclass
class Task:
    task_id: str            # globally unique; "<env>/<original id>" is recommended
    env: str                # environment name, same as the registered name
    split: str              # "train" / "dev" / "test"
    instruction: str        # task instruction for the agent (without tool documentation)
    meta: dict[str, Any] = field(default_factory=dict)  # domain, difficulty, source ...; passed through uninterpreted


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema (object), same shape as OpenAI function calling

    def to_openai(self) -> dict[str, Any]:
        return {"type": "function", "function": asdict(self)}


@dataclass
class Observation:
    task: Task
    tools: list[ToolSpec]
    system_prompt: str = ""     # the environment's own system prompt (may be empty); the trainer decides whether to use it


@dataclass
class ToolResult:
    output: str                 # text shown to the model
    error: bool = False         # the tool call failed (bad arguments, unknown tool ...); does not end the episode


@dataclass
class VerifyResult:
    reward: float               # [0, 1]; partial credit is allowed
    success: bool               # whether the task is fully completed
    details: dict[str, Any] = field(default_factory=dict)  # per-check assertions, failure reasons ...


@dataclass
class GoldAction:
    name: str
    arguments: dict[str, Any]


class PAEnv(abc.ABC):
    """Environment instance for a single episode. One instance serves one episode at a time and can be reused via
    reset."""

    name: str = ""
    # Whether several instances can coexist in one process and be called concurrently from several threads.
    # If False, the server serialises all calls and concurrency is scaled by running more processes (environments
    # with process-level global state, such as AppWorld, are False).
    thread_safe: bool = False

    @abc.abstractmethod
    def list_tasks(self, split: str) -> list[Task]:
        """List all tasks of a split. Read-only metadata; does not build any world state."""

    @abc.abstractmethod
    def reset(self, task_id: str) -> Observation:
        """Restore the world state to the initial state of the task; return the task instruction and tool list."""

    @abc.abstractmethod
    def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Execute one tool call. Unknown tools and bad arguments return error=True instead of raising."""

    @abc.abstractmethod
    def verify(self, final_answer: str | None = None) -> VerifyResult:
        """Judge the current world state (and the final answer, if the task needs it)."""

    def gold_actions(self) -> list[GoldAction] | None:
        """Reference action sequence of the current task, used by the gold replay check. Returns None when there is
        none. Must be called after reset."""
        return None

    def gold_answer(self) -> str | None:
        """Reference final answer of the current task (needed by information-retrieval tasks); None when there is
        none."""
        return None

    # ---- state footprint (defence against unrequested extra actions, see footprint.py) ----
    # Granularity name and the unit prefixes ignored when judging (traces left by reads, derived views ...); only
    # meaningful for adapters that implement state_footprint.
    footprint_kind: str = "unit"
    footprint_ignore: tuple[str, ...] = ()

    def state_footprint(self) -> dict[str, str] | None:
        """Diff-able snapshot of the current state: {state unit id: content digest}. Must be called after reset.

        Unit ids are best written as "<collection>/<object id>"; added objects are counted per collection (when ids
        are assigned by the environment, those of the gold and of the agent do not match).
        Returns None by default: the footprints of the five integrated environments are read from outside by
        footprint.FOOTPRINTERS (adapters untouched); for an environment that is neither registered there nor
        implements this method, only write calls are counted."""
        return None

    def close(self) -> None:
        """Release resources (temporary directories, sub-processes ...)."""

    # ---- snapshot, restore, fork ----
    # An adapter only implements the two hooks below; the base class provides the other methods. Hook contract:
    #   _capture_state() returns a self-contained payload (including task_id) that nobody modifies afterwards
    #     (deep-copy when capturing);
    #   _apply_state(p) restores this instance to what the payload describes and **must not modify or keep references
    #     to mutable objects inside the payload** (deep-copy when applying), because the same payload is restored
    #     repeatedly and read concurrently by several forked instances;
    #     when this instance is not on that task (fresh instance, or reset to another task), the hook first resets
    #     to the task of the payload itself.
    # Per-episode counters (action log, number of execution errors, simulated clock, verified flag) are state too and
    # are saved and restored with it: a verify after restore only sees the actions before the snapshot plus the
    # actions redone after it.
    max_snapshots: int = 512   # per-instance limit; exceeding it raises (no silent eviction that only shows up at restore)

    def _capture_state(self) -> Any:
        raise SnapshotNotSupported(f"the {self.name or type(self).__name__} adapter does not support snapshot/restore/fork")

    def _apply_state(self, payload: Any) -> None:
        raise SnapshotNotSupported(f"the {self.name or type(self).__name__} adapter does not support snapshot/restore/fork")

    def _snaps(self) -> dict[str, Any]:
        # subclasses usually do not call super().__init__, so the snapshot table is attached to the instance on demand
        d = self.__dict__.get("_pa_snaps")
        if d is None:
            d = self.__dict__["_pa_snaps"] = {}
        return d

    def _put_snapshot(self, payload: Any, snap_id: str | None = None) -> str:
        d = self._snaps()
        if snap_id not in d and len(d) >= self.max_snapshots:
            raise RuntimeError(f"snapshot limit {self.max_snapshots} reached; drop_snapshot / clear_snapshots first")
        sid = snap_id or uuid.uuid4().hex[:16]
        d[sid] = payload
        return sid

    def snapshot(self) -> str:
        """Snapshot the current state and return the snapshot id. Must be called after reset."""
        return self._put_snapshot(self._capture_state())

    def restore(self, snap_id: str) -> None:
        """Restore: the state goes back to the moment of the snapshot. A snapshot can be restored repeatedly."""
        self._apply_state(self.export_snapshot(snap_id))

    def fork(self, snap_id: str, n: int, factory: Callable[[], "PAEnv"] | None = None) -> list["PAEnv"]:
        """Fork: create n new instances and restore each to snap_id (the snapshot is available under the same id in
        the children too). factory defaults to the no-argument constructor type(self)(); adapters whose constructor
        takes arguments (or the instance pool of the server) should pass their own."""
        if n < 1:
            raise ValueError("fork: n must be at least 1")
        payload = self.export_snapshot(snap_id)
        make_child = factory or (lambda: type(self)())
        kids: list[PAEnv] = []
        try:
            for _ in range(n):
                kid = make_child()
                kids.append(kid)
                kid.import_snapshot(payload, snap_id)
                kid.restore(snap_id)
        except Exception:
            for k in kids:
                k.close()
            raise
        return kids

    def export_snapshot(self, snap_id: str) -> Any:
        """Return the snapshot payload (in-process object, read-only) so that it can be forked into other instances."""
        if type(self)._capture_state is PAEnv._capture_state:
            self._capture_state()  # raises SnapshotNotSupported
        try:
            return self._snaps()[snap_id]
        except KeyError:
            raise SnapshotNotFound(f"snapshot not found: {snap_id}") from None

    def import_snapshot(self, payload: Any, snap_id: str | None = None) -> str:
        """Register a payload exported by another instance as a snapshot of this instance (without restoring);
        return its id."""
        if type(self)._apply_state is PAEnv._apply_state:
            self._apply_state(payload)  # raises SnapshotNotSupported
        return self._put_snapshot(payload, snap_id)

    def drop_snapshot(self, snap_id: str) -> None:
        self._snaps().pop(snap_id, None)

    def clear_snapshots(self) -> None:
        self.__dict__.pop("_pa_snaps", None)


def supports_snapshot(env: PAEnv | type) -> bool:
    """Whether the adapter implements the snapshot hooks (without actually calling them)."""
    cls = env if isinstance(env, type) else type(env)
    return cls._capture_state is not PAEnv._capture_state and cls._apply_state is not PAEnv._apply_state


# ---- registry ----

_REGISTRY: dict[str, Callable[..., PAEnv]] = {}


def register(name: str):
    """Decorator: @register("workbench") class WorkBenchEnv(PAEnv): ..."""

    def deco(factory: Callable[..., PAEnv]):
        if name in _REGISTRY:
            raise ValueError(f"environment name registered twice: {name}")
        _REGISTRY[name] = factory
        return factory

    return deco


def make(name: str, **kwargs: Any) -> PAEnv:
    if name not in _REGISTRY:
        raise KeyError(f"unknown environment: {name}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name](**kwargs)


def registered() -> list[str]:
    return sorted(_REGISTRY)
