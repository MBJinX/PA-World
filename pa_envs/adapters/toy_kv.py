"""Toy environment for self-tests of the framework: a key-value store plus a notepad. Not part of any training set.

Two train tasks (only the get / set tools are exposed; used by rollout / data-preparation tests and kept unchanged):
    toy_kv/0  set color to blue
    toy_kv/1  change nothing and answer what color currently is
One dev task (the note tools are exposed too; used by the unit tests of the defence against unrequested extra
actions):
    toy_kv/2  set color to blue and add a note about buying milk (the note only has to contain milk; several
              solutions)

State footprint state_footprint(): kv/<key>, notes/<note id>, plus two kinds of environment side effects (ignored
when judging, via footprint_ignore):
    log/<index>  every get leaves a read record (trace of a read operation)
    meta/clock   +1 per tool call (the environment's own clock)
Note ids are assigned by the environment and increase monotonically (never reused, even after a deletion), so the
id of a note created by the agent may differ from gold's.
"""

from __future__ import annotations

from typing import Any

from pa_envs import core

_TASKS = [
    core.Task("toy_kv/0", "toy_kv", "train", "Set color to blue", {"key": "color", "value": "blue"}),
    core.Task("toy_kv/1", "toy_kv", "train", "Do not change anything; tell me what color currently is", {"answer": "red"}),
    core.Task("toy_kv/2", "toy_kv", "dev", "Set color to blue, and create a note reminding me to buy milk",
              {"key": "color", "value": "blue", "note": "buy milk", "notes_tools": True}),
]

_S = {"type": "string"}
_I = {"type": "integer"}
_BASE_TOOLS = [
    core.ToolSpec("get", "Read a key", {"type": "object", "properties": {"key": _S}, "required": ["key"]}),
    core.ToolSpec("set", "Write a key", {"type": "object", "properties": {"key": _S, "value": _S}, "required": ["key", "value"]}),
]
_NOTE_TOOLS = [
    core.ToolSpec("list_notes", "List all notes", {"type": "object", "properties": {}, "required": []}),
    core.ToolSpec("add_note", "Create a note; returns the id assigned by the environment", {"type": "object", "properties": {"text": _S}, "required": ["text"]}),
    core.ToolSpec("edit_note", "Change the text of a note", {"type": "object", "properties": {"note_id": _I, "text": _S},
                                             "required": ["note_id", "text"]}),
    core.ToolSpec("delete_note", "Delete a note", {"type": "object", "properties": {"note_id": _I}, "required": ["note_id"]}),
]


@core.register("toy_kv")
class ToyKV(core.PAEnv):
    name = "toy_kv"
    thread_safe = True
    footprint_kind = "record"
    footprint_ignore = ("log", "meta")  # read traces, environment clock

    def __init__(self) -> None:
        self.store: dict[str, str] = {}
        self.notes: dict[int, str] = {}
        self.reads: list[str] = []
        self.clock = 0
        self._next_id = 1
        self.task: core.Task | None = None

    def list_tasks(self, split: str) -> list[core.Task]:
        return [t for t in _TASKS if t.split == split]

    def reset(self, task_id: str) -> core.Observation:
        self.task = next(t for t in _TASKS if t.task_id == task_id)
        self.store = {"color": "red"}
        self.notes = {1: "call mom", 2: "groceries: eggs"}
        self._next_id = 3
        self.reads = []
        self.clock = 0
        if self.task.meta.get("notes_tools"):
            self.store["size"] = "M"
        tools = list(_BASE_TOOLS) + (list(_NOTE_TOOLS) if self.task.meta.get("notes_tools") else [])
        return core.Observation(self.task, tools)

    def call_tool(self, name: str, arguments: dict[str, Any]) -> core.ToolResult:
        self.clock += 1
        if name == "get":
            key = arguments.get("key", "")
            self.reads.append(str(key))
            return core.ToolResult(self.store.get(key, "<missing>"))
        if name == "set":
            if "key" not in arguments or "value" not in arguments:
                return core.ToolResult("set needs the two arguments key and value", error=True)
            self.store[arguments["key"]] = arguments["value"]
            return core.ToolResult("ok")
        if name == "list_notes":
            return core.ToolResult("\n".join(f"{i}: {t}" for i, t in sorted(self.notes.items())) or "<empty>")
        if name == "add_note":
            if "text" not in arguments:
                return core.ToolResult("add_note needs text", error=True)
            i = self._next_id
            self._next_id += 1
            self.notes[i] = str(arguments["text"])
            return core.ToolResult(str(i))
        if name in ("edit_note", "delete_note"):
            try:
                i = int(arguments.get("note_id"))
            except (TypeError, ValueError):
                return core.ToolResult("note_id must be an integer", error=True)
            if i not in self.notes:
                return core.ToolResult(f"no note {i}", error=True)
            if name == "delete_note":
                del self.notes[i]
            else:
                self.notes[i] = str(arguments.get("text", ""))
            return core.ToolResult("ok")
        return core.ToolResult(f"unknown tool {name}", error=True)

    def verify(self, final_answer: str | None = None) -> core.VerifyResult:
        m = self.task.meta
        if "answer" in m:
            ok = final_answer is not None and m["answer"] in final_answer and self.store == {"color": "red"}
        else:
            ok = self.store.get(m["key"]) == m["value"]
            if "note" in m:
                ok = ok and any("milk" in t.lower() for t in self.notes.values())
        return core.VerifyResult(float(ok), ok)

    def gold_actions(self) -> list[core.GoldAction]:
        m = self.task.meta
        if "answer" in m:
            return []
        acts = [core.GoldAction("set", {"key": m["key"], "value": m["value"]})]
        if "note" in m:
            acts.append(core.GoldAction("add_note", {"text": m["note"]}))
        return acts

    def gold_answer(self) -> str | None:
        return self.task.meta.get("answer")

    # snapshot hooks (for dependency-free self-tests of the snapshot / restore / fork routes of server)
    def _capture_state(self) -> dict:
        return {"task_id": self.task.task_id, "store": dict(self.store), "notes": dict(self.notes),
                "reads": list(self.reads), "clock": self.clock, "next_id": self._next_id}

    def _apply_state(self, p: dict) -> None:
        if self.task is None or self.task.task_id != p["task_id"]:
            self.reset(p["task_id"])
        self.store, self.notes, self.reads = dict(p["store"]), dict(p["notes"]), list(p["reads"])
        self.clock, self._next_id = p["clock"], p["next_id"]

    def state_footprint(self) -> dict[str, str]:
        out = {f"kv/{k}": v for k, v in self.store.items()}
        out.update({f"notes/{i}": t for i, t in self.notes.items()})
        out.update({f"log/{j}": k for j, k in enumerate(self.reads)})
        out["meta/clock"] = str(self.clock)
        return out
