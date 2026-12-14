"""Scaffold for a new app plugin: `python -m pa_envs.cli new-app <Name> [--out DIR]`.

Writes a working plugin (app, late-result job type, event kind, check, thread template), a task generator that
runs the quality gate, and a checklist. The generated code passes the gate unchanged, so a developer (or a coding
agent) starts from green and keeps it green while replacing the placeholder domain.
"""
from __future__ import annotations

import keyword
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = {"app_plugin.py.tmpl": "{app}_app.py", "gen_tasks.py.tmpl": "gen_{app}.py", "CHECKLIST.md.tmpl": "CHECKLIST.md"}
_NAME = re.compile(r"[A-Z][A-Za-z0-9]*\Z")


def new_app(name: str, out: str | Path = "plugins", force: bool = False) -> list[Path]:
    """Create `<out>/<name lower-case>/` with the three files; returns their paths."""
    if not _NAME.match(name):
        raise ValueError(f"app name must be CamelCase letters and digits starting with a capital, got {name!r}")
    low = name.lower()
    if keyword.iskeyword(low):
        raise ValueError(f"{low!r} is a Python keyword; pick another app name")
    from pa_envs.live.registry import REG
    REG.ensure_loaded()
    if any(n == name for n, _ in REG.apps) or name in REG.are_apps:
        raise ValueError(f"an app called {name} is already registered; pick another name or register a new version")
    d = Path(out) / low
    d.mkdir(parents=True, exist_ok=True)
    written = []
    for src, dst in FILES.items():
        p = d / dst.format(app=low)
        if p.exists() and not force:
            raise FileExistsError(f"{p} exists (use --force to overwrite)")
        p.write_text((HERE / src).read_text(encoding="utf-8").replace("{{App}}", name).replace("{{app}}", low),
                     encoding="utf-8")
        written.append(p)
    return written
