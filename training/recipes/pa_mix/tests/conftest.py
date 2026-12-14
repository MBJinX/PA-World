"""Shared test helpers of pa_mix: sys.path, environment server fixtures, a fake tokenizer and a fake parser.

Servers are started the documented way: `python -m pa_envs.server --env <env> --port <port>`, run in the directory
that contains `pa_envs/`. The fault-injection environment is loaded with `--module fault_env` (this directory, found
through PYTHONPATH; nothing is added to the package).
The server uses only the standard library, so the interpreter that runs pytest can start it.
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import pytest

# Do not write __pycache__ into pa_envs/
sys.dont_write_bytecode = True

TESTS_DIR = Path(__file__).resolve().parent
RECIPES_DIR = TESTS_DIR.parents[1]
PA_WORLD_DIR = TESTS_DIR.parents[3]
ENVS_DIR = PA_WORLD_DIR / "envs" if (PA_WORLD_DIR / "envs").is_dir() else PA_WORLD_DIR   # the directory that contains pa_envs/
VERL_DIR = PA_WORLD_DIR / "training" / "verl"

for p in (RECIPES_DIR, ENVS_DIR, TESTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def health(url: str) -> dict | None:
    try:
        with urllib.request.urlopen(url + "/health", timeout=2) as r:
            return json.loads(r.read())
    except Exception:  # noqa: BLE001
        return None


class Server:
    def __init__(self, env: str, module: str | None = None, extra: list[str] | None = None,
                 python: str | None = None, ready_timeout: float = 30.0):
        self.env = env
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        cmd = [python or sys.executable, "-m", "pa_envs.server", "--env", env, "--port", str(self.port)]
        if module:
            cmd += ["--module", module]
        cmd += extra or []
        pp = os.pathsep.join([str(ENVS_DIR), str(TESTS_DIR), os.environ.get("PYTHONPATH", "")])
        self.log = tempfile.NamedTemporaryFile(prefix=f"pa_{env}_{self.port}_", suffix=".log", delete=False)
        env_vars = {**os.environ, "PYTHONPATH": pp, "PYTHONDONTWRITEBYTECODE": "1", "PA_WORLD_ROOT": str(PA_WORLD_DIR)}
        self.proc = subprocess.Popen(cmd, cwd=str(ENVS_DIR), env=env_vars,
                                     stdout=self.log, stderr=subprocess.STDOUT)
        deadline = time.time() + ready_timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                out = Path(self.log.name).read_text(errors="replace")
                raise RuntimeError(f"server failed to start {cmd}:\n{out}")
            if health(self.url) is not None:
                return
            time.sleep(0.1)
        self.stop()
        raise RuntimeError(f"server not ready within {ready_timeout}s: {cmd}")

    def sessions(self) -> int:
        h = health(self.url)
        return -1 if h is None else int(h["sessions"])

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=10)


@pytest.fixture(scope="session")
def toy_server():
    s = Server("toy_kv")
    yield s
    s.stop()


@pytest.fixture(scope="session")
def toy_server2():
    s = Server("toy_kv")
    yield s
    s.stop()


@pytest.fixture(scope="session")
def fault_server():
    s = Server("fault", module="fault_env")
    yield s
    s.stop()


@pytest.fixture
def make_server():
    started: list[Server] = []

    def _make(env: str = "toy_kv", module: str | None = None) -> Server:
        s = Server(env, module)
        started.append(s)
        return s

    yield _make
    for s in started:
        s.stop()


@pytest.fixture(autouse=True)
def _clean_pa_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith("PA_"):
            monkeypatch.delenv(k, raising=False)


# ---------------- fake tokenizer / fake parser (for pure-logic tests) ----------------


class CharTokenizer:
    """Character level: token id = ord(c)."""

    @staticmethod
    def encode(text: str) -> list[int]:
        return [ord(c) for c in text]

    @staticmethod
    def decode(ids: list[int]) -> str:
        return "".join(chr(i) for i in ids)


_CALL_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.DOTALL)


def simple_qwen_xml_parse(text: str) -> list[tuple[str, str]]:
    """Minimal Qwen3.5 XML tool-call parser (complete blocks only; a value is parsed as JSON, else kept as a string)."""
    calls = []
    for name, body in _CALL_RE.findall(text):
        args = {}
        for k, v in _PARAM_RE.findall(body):
            try:
                args[k] = json.loads(v)
            except json.JSONDecodeError:
                args[k] = v
        calls.append((name.strip(), json.dumps(args, ensure_ascii=False)))
    return calls


def tool_call_text(name: str, **params) -> str:
    """Write one tool call in the format of the Qwen3.5 template (same as what chat_template.jinja renders)."""
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"
