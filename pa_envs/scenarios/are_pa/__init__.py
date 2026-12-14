"""are_pa: programmatically generates personal-assistant tasks on Meta's ARE framework (no Gaia2 data is used).

    from pa_envs.scenarios.are_pa import generate
    tasks = generate(seed=0)      # list[dict], plain JSON data, reproducible

Each task dict:
    task_id, family, category, split, instruction, system_prompt,
    world (initial world, see world.py), gold_actions [{name, arguments}], gold_answer, expect (see verifier.py), meta

This package uses only the standard library and does not import ARE; loading the data into ARE and taking
snapshots is done in pa_envs/adapters/are.py.
"""

from __future__ import annotations

import random
from datetime import datetime

from .families import FAMILIES, WRITE_TOOLS
from .timeutil import FMT, UTC
from .world import new_world

GENERATOR_VERSION = "are_pa-v1"
DEFAULT_PER_FAMILY = 50
DEFAULT_PER_RESTRAINT = 20

SYSTEM_PROMPT = (
    "You are a personal assistant acting on behalf of {name} ({email}, phone {phone}). "
    "You can use the provided tools to read and change their calendar, contacts, email, messages and files.\n"
    "The current date and time is {now} UTC ({weekday}). All dates and times in this environment, including tool "
    "inputs and outputs, are in UTC; datetimes use the format YYYY-MM-DD HH:MM:SS.\n"
    "Only make the changes the user asked for. If the request is ambiguous, refers to something that does not exist, "
    "or cannot be completed with the information available, do not modify anything; explain the problem in your final "
    "answer instead."
)


def _split(i: int) -> str:
    """Stratified by family: the 5th, 10th, 15th ... instance of each family goes to test, exactly 20% per family
    (each restraint family also gets 4 test instances).
    Worlds and entities are sampled independently per instance, so splitting by index introduces no ordering bias."""
    return "test" if i % 5 == 4 else "train"


def _one(family: str, i: int, seed: int) -> dict:
    fn, category = FAMILIES[family]
    last: Exception | None = None
    for attempt in range(20):  # a draw may not fit (e.g. no free slot); retry with a new sub-seed, still deterministic
        rng = random.Random(f"{GENERATOR_VERSION}:{seed}:{family}:{i}:{attempt}")
        w = new_world(rng)
        try:
            out = fn(w)
        except RuntimeError as e:
            last = e
            continue
        break
    else:
        raise RuntimeError(f"{family}/{i} generation failed: {last}")
    task_id = f"are_pa/{family}/{i:03d}"
    gold = out["gold_actions"]
    n_writes = sum(a["name"] in WRITE_TOOLS for a in gold)
    restraint = category == "restraint"
    now = datetime.strptime(w.spec()["now"], FMT).replace(tzinfo=UTC)
    u = w.user
    meta = {
        "family": family, "category": category, "restraint": restraint,
        "gold_n_actions": len(gold), "gold_n_writes": n_writes,
        "gold_empty": len(gold) == 0, "init_satisfied": False,
        # restraint tasks have an empty gold but must explain in the answer; the no-op (no answer)
        # fails, so noop_passes=False
        "noop_passes": False,
        "answer_scored": restraint,
        "generator": GENERATOR_VERSION, "seed": seed, "attempt": attempt,
        "source": "PA-World are_pa generator (on Meta ARE, MIT); no Gaia2 data",
        **out.get("meta", {}),
    }
    return {
        "task_id": task_id, "family": family, "category": category, "split": _split(i),
        "instruction": out["instruction"],
        "system_prompt": SYSTEM_PROMPT.format(name=u["full_name"], email=u["email"], phone=u["phone"],
                                              now=w.spec()["now"], weekday=now.strftime("%A")),
        "world": w.spec(), "gold_actions": gold, "gold_answer": out.get("gold_answer"),
        "expect": out["expect"], "meta": meta,
    }


def generate(seed: int = 0, per_family: int = DEFAULT_PER_FAMILY,
             per_restraint: int = DEFAULT_PER_RESTRAINT) -> list[dict]:
    tasks = []
    for fam, (_, cat) in FAMILIES.items():
        n = per_restraint if cat == "restraint" else per_family
        tasks.extend(_one(fam, i, seed) for i in range(n))
    return tasks


__all__ = ["generate", "FAMILIES", "WRITE_TOOLS", "GENERATOR_VERSION", "SYSTEM_PROMPT"]
