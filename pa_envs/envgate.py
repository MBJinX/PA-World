"""Moved to `pa_envs.gates.envgate`. The old path is kept: importing it binds this name to the same module object
(private names and mock.patch keep working), and `python -m pa_envs.envgate` runs the new module."""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("pa_envs.gates.envgate", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("pa_envs.gates.envgate")
