"""v0 skeleton of the loop that updates the environment from user feedback.

    attribute.py          attributor: one judged trajectory -> environment error / task error / judge error /
                          missing capability / under-tested / agent error / preference mismatch
    op_targeted_tasks.py  operator 1, "write targeted tasks": failure mode -> an LLM writes task blueprints -> executing
                          them gives the gold, and the judge is derived from the state diff
    gate.py               gating: the six envgate checks (called unchanged) + checks may only be added, never removed,
                          gold does not get shorter, two replays agree
    are_evolve_env.py     registered name are_evolve: layers new tasks and new capabilities on top of the are adapter
                          (adapters/are.py is not modified)
    registry.py           where artefacts admitted to the pool live, and how they are loaded
    capability.py         static review of a new capability, schema generation, restricted loading, judging of ext
                          collections
    compile.py            task blueprint -> a task in the are_pa format
    llm.py / mock_fixtures.py  OpenAI-compatible client and mock

attribute.py / capability.py / llm.py / registry.py use only the standard library; everything else has to run inside
the ARE venv.
"""
