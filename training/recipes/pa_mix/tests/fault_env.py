"""Fault-injection environment for the tests (loaded with `pa_envs.server --module fault_env`; not part of the package).

Tasks:
- fault/ok           normal: verify returns 1 after `ping` was called
- fault/tool_error   `ping` returns error=True (a tool error on the agent side, not an environment failure)
- fault/call_crash   `ping` raises -> the server answers 500 (a failure on the environment side)
- fault/verify_crash verify raises -> 500
- fault/reset_crash  reset raises -> open fails
- fault/gold_empty   meta.gold_empty=True (for the filter of prepare_data)
- fault/judge        verify returns details.needs_llm_judge=True
"""

from __future__ import annotations

from typing import Any

from pa_envs import core

_IDS = ["ok", "tool_error", "call_crash", "verify_crash", "reset_crash", "gold_empty", "judge"]
_TASKS = [
    core.Task(f"fault/{k}", "fault", "train", f"fault task {k}: call ping then answer done",
              {"gold_empty": k == "gold_empty", "noop_passes": k == "gold_empty", "kind": k})
    for k in _IDS
]


@core.register("fault")
class FaultEnv(core.PAEnv):
    name = "fault"
    thread_safe = True

    def __init__(self) -> None:
        self.task: core.Task | None = None
        self.pinged = False

    def list_tasks(self, split: str) -> list[core.Task]:
        return [t for t in _TASKS if t.split == split]

    def reset(self, task_id: str) -> core.Observation:
        self.task = next(t for t in _TASKS if t.task_id == task_id)
        if self.task.meta["kind"] == "reset_crash":
            raise RuntimeError("injected reset crash")
        self.pinged = False
        tools = [core.ToolSpec("ping", "ping the env", {
            "type": "object",
            "properties": {"n": {"anyOf": [{"type": "integer"}, {"type": "null"}], "description": "optional"}},
        })]
        return core.Observation(self.task, tools, system_prompt="You are in the fault env.")

    def call_tool(self, name: str, arguments: dict[str, Any]) -> core.ToolResult:
        kind = self.task.meta["kind"]
        if name != "ping":
            return core.ToolResult(f"unknown tool {name}", error=True)
        if kind == "call_crash":
            raise RuntimeError("injected call crash")
        if kind == "tool_error":
            return core.ToolResult("ping failed: bad n", error=True)
        self.pinged = True
        return core.ToolResult(f"pong n={arguments.get('n')!r} type={type(arguments.get('n')).__name__}")

    def verify(self, final_answer: str | None = None) -> core.VerifyResult:
        kind = self.task.meta["kind"]
        if kind == "verify_crash":
            raise RuntimeError("injected verify crash")
        ok = self.pinged
        details = {"needs_llm_judge": True} if kind == "judge" else {}
        return core.VerifyResult(float(ok), ok, details)
