"""Moved to `pa_envs.gates.gate_easy`. The old path is kept: on import this name points to the same module object
(private names and mock.patch keep working), and `python -m pa_envs.evolve.gate_easy` runs the new module."""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("pa_envs.gates.gate_easy", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("pa_envs.gates.gate_easy")
