"""launch_env_servers.py: starts two toy_kv processes from a spec, writes the server table; they exit after stop."""

from __future__ import annotations

import json
import subprocess
import sys
import time

import random
import socket

from conftest import RECIPES_DIR, health

SCRIPT = RECIPES_DIR / "pa_mix" / "launch_env_servers.py"


def _free_low_pair() -> int:
    """The launcher rejects the ephemeral port range 32768-60999; find two free consecutive ports within 20000-30000."""
    for _ in range(200):
        p = random.randint(20000, 29998)
        try:
            with socket.socket() as a, socket.socket() as b:
                a.bind(("127.0.0.1", p))
                b.bind(("127.0.0.1", p + 1))
            return p
        except OSError:
            continue
    raise RuntimeError("no free port found")


def test_rejects_ephemeral_port(tmp_path):
    spec = {"envs": {"toy_kv": {"python": sys.executable, "procs": 1, "port": 40000}}}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    r = subprocess.run([sys.executable, str(SCRIPT), "start", "--spec", str(tmp_path / "spec.json"),
                        "--out", str(tmp_path / "s.json"), "--log-dir", str(tmp_path / "logs")],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode != 0 and "ephemeral port range" in r.stderr


def test_start_and_stop(tmp_path):
    port = _free_low_pair()
    spec = {"host": "127.0.0.1", "envs": {"toy_kv": {"python": sys.executable, "procs": 2, "port": port,
                                                       "max_sessions": 8}}}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    out = tmp_path / "servers.json"
    r = subprocess.run([sys.executable, str(SCRIPT), "start", "--spec", str(tmp_path / "spec.json"), "--out", str(out),
                        "--log-dir", str(tmp_path / "logs"), "--wait", "60"], capture_output=True, text=True, timeout=120)
    try:
        assert r.returncode == 0, r.stderr
        servers = json.loads(out.read_text())
        assert servers == {"toy_kv": [f"http://127.0.0.1:{port}", f"http://127.0.0.1:{port + 1}"]}
        assert all(health(u)["env"] == "toy_kv" for u in servers["toy_kv"])
    finally:
        subprocess.run([sys.executable, str(SCRIPT), "stop", "--out", str(out)], timeout=60)
    deadline = time.time() + 10
    while time.time() < deadline and any(health(u) for u in servers["toy_kv"]):
        time.sleep(0.2)
    assert not any(health(u) for u in servers["toy_kv"])
