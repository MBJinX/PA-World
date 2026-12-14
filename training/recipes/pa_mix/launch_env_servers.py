"""Start the environment server processes listed in a spec, wait until all of them are ready, write the server table.
Standard library only (a yaml spec needs pyyaml).

    python training/recipes/pa_mix/launch_env_servers.py start \
        --spec training/recipes/pa_mix/configs/env_servers.example.yaml \
        --out  runs/servers.json --log-dir runs/env_logs [--wait 300]
    python training/recipes/pa_mix/launch_env_servers.py stop --out runs/servers.json

Spec format (yaml or JSON): see configs/env_servers.example.yaml. Per environment: `port` (first port; process k
listens on port + k; the ephemeral range 32768-60999 is rejected) and optionally `procs`, `python`, `module`,
`env_kwargs`, `max_sessions`, `idle_timeout`, `env_vars`, and `plugins: [module name or .py path]` (event-driven
layer plugins, passed to the process as the environment variable PA_LIVE_PLUGINS).
Each process is started in the directory that contains `pa_envs/` (the repository root) as:
    <python> -m pa_envs.server --env <env> --port <port> --host <host>
        [--module ...] [--env-kwargs '<json>'] [--max-sessions N] [--idle-timeout S]
`start` waits up to --wait seconds for every server to answer /health, then writes the server table
`{env: [http://host:port, ...]}` to --out and the pids to <out>.pids.json; one log file per process goes to
--log-dir. For training set `PA_ENV_SERVERS=<out>`. `stop` sends SIGTERM according to the pid file.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
ENVS_DIR = _ROOT / "envs" if (_ROOT / "envs").is_dir() else _ROOT   # the directory that contains pa_envs/


def load_spec(path: str) -> dict:
    text = Path(path).read_text(encoding="utf-8")
    if path.endswith((".yaml", ".yml")):
        import yaml

        return yaml.safe_load(text)
    return json.loads(text)


def _healthy(url: str, timeout: float = 3.0) -> bool:
    try:
        with urllib.request.urlopen(url + "/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def start(args) -> int:
    spec = load_spec(args.spec)
    host = spec.get("host", "127.0.0.1")
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    servers: dict[str, list[str]] = {}
    pids: list[dict] = []
    for env, es in (spec.get("envs") or {}).items():
        py = es.get("python", sys.executable)
        procs = int(es.get("procs", 1))
        port0 = int(es["port"])
        for k in range(procs):
            port = port0 + k
            if 32768 <= port <= 60999:
                raise SystemExit(f"{env}: port {port} is in the ephemeral port range 32768-60999; use another first port")
            cmd = [py, "-m", "pa_envs.server", "--env", env, "--port", str(port), "--host", host]
            if es.get("module"):
                cmd += ["--module", es["module"]]
            if es.get("env_kwargs"):
                cmd += ["--env-kwargs", json.dumps(es["env_kwargs"])]
            for key, flag in (("max_sessions", "--max-sessions"), ("idle_timeout", "--idle-timeout")):
                if es.get(key) is not None:
                    cmd += [flag, str(es[key])]
            log = open(log_dir / f"{env}_{port}.log", "ab")
            env_vars = {**os.environ, **{str(a): str(b) for a, b in (es.get("env_vars") or {}).items()}}
            if es.get("plugins"):   # spec shorthand: a `plugins` list of event-driven layer plugins (= PA_LIVE_PLUGINS)
                want = ",".join(str(x) for x in es["plugins"])
                if (es.get("env_vars") or {}).get("PA_LIVE_PLUGINS") not in (None, want):
                    raise SystemExit(f"{env}: plugins and env_vars.PA_LIVE_PLUGINS disagree")
                env_vars["PA_LIVE_PLUGINS"] = want
            p = subprocess.Popen(cmd, cwd=str(ENVS_DIR), stdout=log, stderr=subprocess.STDOUT,
                                 env=env_vars, start_new_session=True)
            url = f"http://{host}:{port}"
            servers.setdefault(env, []).append(url)
            pids.append({"env": env, "port": port, "pid": p.pid, "url": url})
    deadline = time.time() + args.wait
    pending = {d["url"] for d in pids}
    dead: list[dict] = []
    while pending and time.time() < deadline:
        pending = {u for u in pending if not _healthy(u)}
        dead = [d for d in pids if d["url"] in pending and os.waitpid(d["pid"], os.WNOHANG)[0] == d["pid"]]
        if dead:        # it will never answer: stop waiting
            break
        if pending:
            time.sleep(1.0)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(str(out) + ".pids.json").write_text(json.dumps(pids, indent=2))
    if dead:
        print(f"[FAILED] {len(dead)} server(s) exited during start-up: {sorted(d['url'] for d in dead)}; the reason is "
              f"at the end of {log_dir}/<env>_<port>.log. Servers that did start are stopped with: stop --out {out}",
              file=sys.stderr)
        return 1
    if pending:
        print(f"[FAILED] {len(pending)} server(s) not ready in {args.wait}s: {sorted(pending)}; logs: {log_dir}", file=sys.stderr)
        return 1
    out.write_text(json.dumps(servers, indent=2))
    print(f"all {len(pids)} server(s) ready, server table {out}")
    return 0


def stop(args) -> int:
    pid_file = Path(str(args.out) + ".pids.json")
    if not pid_file.exists():
        print(f"no pid file {pid_file}", file=sys.stderr)
        return 1
    for d in json.loads(pid_file.read_text()):
        try:
            os.killpg(d["pid"], signal.SIGTERM)
        except ProcessLookupError:
            pass
    print(f"sent SIGTERM to the process groups listed in {pid_file}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("--spec", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--log-dir", required=True)
    s.add_argument("--wait", type=float, default=300.0)
    t = sub.add_parser("stop")
    t.add_argument("--out", required=True)
    args = ap.parse_args()
    return start(args) if args.cmd == "start" else stop(args)


if __name__ == "__main__":
    raise SystemExit(main())
