"""Environment client for the training side. Uses only the standard library and does not depend on the package of
any environment.

    from pa_envs.client import EnvClient
    c = EnvClient(["http://127.0.0.1:9100", "http://127.0.0.1:9101"])  # several processes of the same environment
    tasks = c.tasks("train")
    with c.open(tasks[0]["task_id"]) as ep:
        obs = ep.observation               # {"task": {...}, "tools": [...], "system_prompt": ...}
        r = ep.call("send_email", {"to": "a@b.c", "body": "hi"})
        v = ep.verify(final_answer=None)   # {"reward": 1.0, "success": True, "details": {...}}

With several base_urls a new episode goes to the one with the fewest sessions in use; all requests of one episode
are sent to the same process.

Snapshot, restore, fork (if the adapter supports them; otherwise EnvNotSupported is raised, and c.capabilities()
asks beforehand):
        sid = ep.snapshot()                # take a snapshot
        ep.call(...)                       # keep working
        ep.restore(sid)                    # undo back to the snapshot (action log and verified flag go back too)
        kids = ep.fork(sid, 4)             # 4 new Episodes, all starting at the snapshot; close each when done

Segmented tasks (open(task_id, segments=True)): ep.segments gives the number of segments / user turns; after
finishing a turn, ep.segment(k) returns what the user says in turn k.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from typing import Any


class EnvError(RuntimeError):
    """status: HTTP status code of the server; None means no answer was received (connection failed or timed out),
    which is an infrastructure failure."""

    def __init__(self, msg: str, status: int | None = None):
        super().__init__(msg)
        self.status = status

    @property
    def infra(self) -> bool:
        """Whether this is an environment-side / infrastructure failure (not to be blamed on the agent)."""
        return self.status is None or self.status >= 500


class EnvNotSupported(EnvError):
    """Server answered 501: the adapter of this environment does not implement the requested capability (e.g.
    snapshot/restore/fork). This is a usage problem, not an infrastructure failure."""

    @property
    def infra(self) -> bool:
        return False


def _is_refused(e: Exception) -> bool:
    """The request was never sent (connection refused), so replaying it is safe."""
    reason = getattr(e, "reason", e)
    return isinstance(reason, ConnectionRefusedError)


def _request(base: str, method: str, path: str, payload: dict | None, timeout: float, retries: int,
             idempotent: bool) -> Any:
    """Non-idempotent requests (POST /sessions, /call, /verify) are retried only when the connection was refused;
    after a timeout or a dropped connection the server may already have executed the request, and replaying it
    would run the same tool twice."""
    data = None if payload is None else json.dumps(payload).encode()
    last: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(base + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read() or b"null")
        except urllib.error.HTTPError as e:
            # 4xx/5xx is a definite answer from the server; retrying is pointless
            try:
                msg = json.loads(e.read()).get("error", "")
            except Exception:
                msg = str(e)
            cls = EnvNotSupported if e.code == 501 else EnvError
            raise cls(f"{method} {path} → {e.code}: {msg}", status=e.code) from None
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
            last = e
            if not idempotent and not _is_refused(e):
                break
            if attempt < retries:
                time.sleep(min(2 ** attempt, 8))
    raise EnvError(f"{method} {base}{path} connection failed: {last}", status=None)


class Episode:
    def __init__(self, client: "EnvClient", base: str, opened: dict):
        self._client = client
        self.base = base
        self.session_id: str = opened["session_id"]
        self.observation: dict = opened["observation"]
        self._closed = False

    def call(self, name: str, arguments: dict | None = None) -> dict:
        return self._client._req(self.base, "POST", f"/sessions/{self.session_id}/call",
                                 {"name": name, "arguments": arguments or {}})

    def verify(self, final_answer: str | None = None) -> dict:
        return self._client._req(self.base, "POST", f"/sessions/{self.session_id}/verify",
                                 {"final_answer": final_answer})

    def gold(self) -> dict:
        return self._client._req(self.base, "GET", f"/sessions/{self.session_id}/gold", None)

    # ---- segmented tasks ("segments" is in the observation only if open was called with segments=True and the
    #      server recognises the task as segmented) ----
    @property
    def segments(self) -> dict | None:
        """{"n_segments", "n_turns", "index", "kinds"}; None for a session that is not segmented."""
        s = self.observation.get("segments")
        return s if isinstance(s, dict) else None

    def segment(self, index: int) -> dict:
        """Enter user turn `index` (must be the current one + 1): the server runs the checkpoint of the previous
        segment, releases the follow-up events, advances the clock and executes the user's own actions, then returns
        {"instruction" (already with the opening phrase), "index", "n_turns", "n_segments", "seg", "kind",
        "advance_s", ...}."""
        return self._client._req(self.base, "POST", f"/sessions/{self.session_id}/segment", {"index": int(index)})

    # ---- event-driven tasks ("live" is in the observation only if open was called with live and the server
    #      recognises the task as event-driven) ----
    @property
    def live(self) -> dict | None:
        """{"mode", "text_with_wait", "n_wake", "out_clip", "n_events", "done"}; None for a session that is not
        event-driven."""
        s = self.observation.get("live")
        return s if isinstance(s, dict) else None

    def live_text(self, content: str | None, tool_names: list[str]) -> bool:
        """A reply with text + tool calls: call this before executing the tools. Returns whether the text counts as
        delivered to the user (decided by the text_with_wait setting of the protocol)."""
        return bool(self._client._req(self.base, "POST", f"/sessions/{self.session_id}/live/text",
                                      {"content": content, "tool_names": list(tool_names)})["delivered"])

    def live_say(self, text: str | None) -> None:
        """A reply with text only: deliver it to the user; the assistant becomes idle."""
        self._client._req(self.base, "POST", f"/sessions/{self.session_id}/live/say", {"text": text})

    def live_poll(self) -> dict:
        """Call after every move of the assistant: {"messages": [role=user messages...], "done": bool, "now": str}."""
        return self._client._req(self.base, "POST", f"/sessions/{self.session_id}/live/poll", {})

    # ---- snapshot, restore, fork ----
    def snapshot(self) -> str:
        return self._client._req(self.base, "POST", f"/sessions/{self.session_id}/snapshot", {})["snap_id"]

    def restore(self, snap_id: str) -> None:
        self._client._req(self.base, "POST", f"/sessions/{self.session_id}/restore", {"snap_id": snap_id})

    def fork(self, snap_id: str, n: int = 1) -> list["Episode"]:
        """n new sessions (in the same process), each starting at the snapshot; the parent session is not affected.
        Each child session must be closed separately."""
        r = self._client._req(self.base, "POST", f"/sessions/{self.session_id}/fork", {"snap_id": snap_id, "n": n})
        kids = []
        for opened in r["sessions"]:
            self._client._hold(self.base)
            kids.append(Episode(self._client, self.base, opened))
        return kids

    def drop_snapshot(self, snap_id: str) -> None:
        self._client._req(self.base, "DELETE", f"/sessions/{self.session_id}/snapshots/{snap_id}", None)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._client._req(self.base, "DELETE", f"/sessions/{self.session_id}", None, retries=1)
        except EnvError:
            pass  # the server reclaims idle sessions as a fallback
        finally:
            self._client._done(self.base)

    def __enter__(self) -> "Episode":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class EnvClient:
    def __init__(self, base_urls: list[str] | str, timeout: float = 120.0, retries: int = 3,
                 cooldown: float = 30.0):
        self.bases = [base_urls] if isinstance(base_urls, str) else list(base_urls)
        self.bases = [b.rstrip("/") for b in self.bases]
        self.timeout = timeout
        self.retries = retries
        self._inflight = {b: 0 for b in self.bases}
        self._bad_until: dict[str, float] = {}   # unreachable addresses cool down, so a dead process is not always picked first
        self.cooldown = cooldown
        self._lock = threading.Lock()

    def _req(self, base: str, method: str, path: str, payload: dict | None, retries: int | None = None) -> Any:
        try:
            return _request(base, method, path, payload, self.timeout,
                            self.retries if retries is None else retries, idempotent=method in ("GET", "DELETE"))
        except EnvError as e:
            if e.status is None:
                with self._lock:
                    self._bad_until[base] = time.time() + self.cooldown
            raise

    def _pick(self) -> str:
        """Dispatch to the address with the fewest sessions in use, skipping bad addresses that are cooling down
        (if all are bad, all take part again, so that the request is not rejected outright)."""
        with self._lock:
            now = time.time()
            alive = [b for b in self.bases if self._bad_until.get(b, 0) <= now] or self.bases
            base = min(alive, key=lambda b: self._inflight[b])
            self._inflight[base] += 1
            return base

    def _hold(self, base: str) -> None:
        with self._lock:
            self._inflight[base] += 1

    def _done(self, base: str) -> None:
        with self._lock:
            self._inflight[base] = max(0, self._inflight[base] - 1)

    def health(self) -> list[dict]:
        return [self._req(b, "GET", "/health", None, retries=0) for b in self.bases]

    def capabilities(self) -> dict:
        """{"env", "snapshot", "fork"}; all False when an older server does not have this route."""
        try:
            return self._req(self.bases[0], "GET", "/capabilities", None, retries=0)
        except EnvError as e:
            if e.status == 404:
                return {"env": None, "snapshot": False, "fork": False}
            raise

    def tasks(self, split: str = "train", segments: bool = False, live: bool = False) -> list[dict]:
        """segments: for a segmented task, instruction holds only what the user says in turn 1 and the row carries a
        `segments` key (older servers ignore this parameter and return the flattened original text).
        live: for an event-driven task, instruction holds only the messages of the first wake-up at the start and
        the row carries a `live` key (older servers ignore it and return the original task instruction)."""
        q = f"/tasks?split={split}" + ("&segments=1" if segments else "") + ("&live=1" if live else "")
        return self._req(self.bases[0], "GET", q, None)["tasks"]

    def open(self, task_id: str, profile: dict | None = None, segments: bool = False,
             live: dict | None = None) -> Episode:
        """profile: optional profile of the simulated user for this episode (prefs format). Accepted only if the
        server-side adapter implements set_profile (see pa_envs.prefs.pref_server); when omitted, the request body
        is exactly the same as in earlier versions.
        segments: the client will advance segment by segment (ep.segment); the observation of a segmented task holds
        only what the user says in turn 1. When omitted, the request body is the same as in earlier versions.
        live: {"text_with_wait", "out_clip"}; the client will advance by event-driven turns (ep.live_*); the
        observation of an event-driven task carries "live". When omitted, the request body is the same as in earlier
        versions."""
        base = self._pick()
        body: dict[str, Any] = {"task_id": task_id}
        if profile is not None:
            body["profile"] = profile
        if segments:
            body["segments"] = True
        if live is not None:
            body["live"] = dict(live)
        try:
            opened = self._req(base, "POST", "/sessions", body)
        except Exception:
            self._done(base)
            raise
        return Episode(self, base, opened)
