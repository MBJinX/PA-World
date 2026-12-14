"""LLM back ends for the closed loop: clients for OpenAI-compatible chat/completions and for Anthropic messages
(standard-library urllib only, so they also run inside the ARE venv), plus a mock.

Strong model: any service with the OpenAI-compatible or the Anthropic messages shape, selected through the
    environment variables EVOLVE_BASE_URL / EVOLVE_API_KEY (an address ending in /responses is switched to the sibling
    chat/completions automatically; the Anthropic shape is recognised from the address or the model name).

    llm = OpenAICompatLLM(base_url="http://127.0.0.1:8000/v1", model="Qwen3.8-27B")
    text = llm.chat([{"role": "system", "content": ...}, {"role": "user", "content": ...}], kind="targeted_tasks")
    obj = llm.chat_json(messages, kind="targeted_tasks")     # extract JSON from the reply (drops <think> and ``` fences)

API key: read only from an environment variable (its name is given by --api-key-env, default EVOLVE_API_KEY); a local
vLLM server needs none; the key is never printed or written to disk.
The prompt and reply of every call (without the key) can be written to log_dir, to review what the strong model made.

MockLLM: routes by kind to canned reply functions (mock_fixtures.py); used by unit tests and by dry runs without a
service.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable


class LLMError(Exception):
    pass


def extract_json(text: str) -> Any:
    """Extract JSON from a model reply: drop <think>…</think> and ``` fences, take the first complete {…} or […].

    The `strict=False` pass is required: when a model puts a whole block of code into a JSON string it often writes
    real line breaks instead of escaping them as \\n (seen in practice: a 21k-character reply was off by just this),
    and in strict mode the whole reply is lost; the bracket scan then degrades to recognising only some small inner
    object (which leads to an unhelpful error such as no_module_source).
    """
    if text is None:
        raise LLMError("empty response")
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, flags=re.S)
    if m:
        t = m.group(1).strip()
    for strict in (True, False):
        try:
            return json.loads(t, strict=strict)
        except json.JSONDecodeError:
            pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        i = t.find(open_c)
        while i != -1:
            depth, ins, esc = 0, False, False
            for j in range(i, len(t)):
                ch = t[j]
                if ins:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        ins = False
                    continue
                if ch == '"':
                    ins = True
                elif ch == open_c:
                    depth += 1
                elif ch == close_c:
                    depth -= 1
                    if depth == 0:
                        for strict in (True, False):
                            try:
                                return json.loads(t[i:j + 1], strict=strict)
                            except json.JSONDecodeError:
                                pass
                        break
            i = t.find(open_c, i + 1)
    raise LLMError(f"no JSON found in response ({len(text)} chars)")


# Intermittent failures of API proxies (the same key works again a few seconds later): 401 "Invalid token" or an
# "API key or user error" message, 400 "Access to Anthropic models is not allowed for this account", 403. If the key
# really is wrong, the error is merely reported a few minutes later; without retries gate 3 would record such failed
# calls as "the model did not solve the task".
_GATEWAY_FLAKY = re.compile(r"Invalid token|APIkey|not allowed for this account|organization|oauth|channel", re.I)
RETRY_CODES = (408, 429, 500, 502, 503, 504, 529)


def _retryable(code: int, body: str) -> bool:
    return code in RETRY_CODES or (code in (400, 401, 403) and bool(_GATEWAY_FLAKY.search(body or "")))


def _backoff(attempt: int, last: str) -> float:
    return min(90, 10 * 2 ** attempt) if _GATEWAY_FLAKY.search(last or "") or "HTTP 429" in (last or "") \
        else min(30, 2 ** attempt)


class BaseLLM:
    name = "base"

    def __init__(self, log_dir: str | Path | None = None):
        self.log_dir = Path(log_dir) if log_dir else None
        self.n_calls = 0

    def _log(self, kind: str, messages: list[dict], reply: str, meta: dict) -> None:
        if not self.log_dir:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest()[:10]
        p = self.log_dir / f"{time.strftime('%H%M%S')}_{kind}_{self.n_calls:03d}_{h}.json"
        p.write_text(json.dumps({"kind": kind, "llm": self.name, "meta": meta, "messages": messages, "reply": reply},
                                ensure_ascii=False, indent=1), encoding="utf-8")

    def chat(self, messages: list[dict], kind: str = "chat", **kw) -> str:
        raise NotImplementedError

    def chat_full(self, messages: list[dict], kind: str = "chat", **kw) -> dict:
        """The whole assistant message; implementations without tool calling return only content."""
        kw.pop("tools", None)
        return {"role": "assistant", "content": self.chat(messages, kind=kind, **kw)}

    def chat_json(self, messages: list[dict], kind: str = "chat", retries: int = 1, **kw) -> Any:
        last: Exception | None = None
        msgs = list(messages)
        for _ in range(retries + 1):
            text = self.chat(msgs, kind=kind, **kw)
            try:
                return extract_json(text)
            except LLMError as e:
                last = e
                msgs = msgs + [{"role": "assistant", "content": text[:4000]},
                               {"role": "user", "content": "Your reply was not valid JSON. Reply with the JSON object only."}]
        raise LLMError(str(last))


# Per-model parameter quirks of the server are remembered at process level (the 400 that rejects max_tokens can take
# 44 s to come back, and the 400 for tools over chat/completions 198 s; hitting them again for every new instance
# wastes minutes per generation job). Known quirks are preset here.
_QUIRKS: dict[str, dict] = {}


def _is_reasoning_model(model: str) -> bool:
    """Reasoning models (e.g. o3 / o4-mini / gpt-6+): they accept only max_completion_tokens and no temperature."""
    return bool(re.match(r"(?:gpt-[6-9](?:[.\-]|$)|o[1-9](?:-|$))", (model or "").lower()))


class OpenAICompatLLM(BaseLLM):
    """OpenAI-compatible /v1/chat/completions. For Qwen3.5 served by vLLM,
    extra_body={"chat_template_kwargs": {"enable_thinking": false}} is recommended."""

    def __init__(self, base_url: str, model: str, api_key_env: str = "EVOLVE_API_KEY", temperature: float = 0.7,
                 max_tokens: int = 8192, timeout_s: float = 600, max_attempts: int = 6,
                 extra_body: dict | None = None, log_dir: str | Path | None = None):
        super().__init__(log_dir)
        self.name = f"openai_compat:{model}"
        self.base_url = base_url.rstrip("/")
        if self.base_url.endswith("/responses"):  # Responses endpoint given; chat/completions is its sibling
            self.base_url = self.base_url.rsplit("/responses", 1)[0]
        if not self.base_url.endswith("/v1"):
            self.base_url += "/v1"
        self.model = model
        self._key = os.environ.get(api_key_env, "") if api_key_env else ""
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.max_attempts = max_attempts
        self.extra_body = dict(extra_body or {})
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0}
        q = _QUIRKS.setdefault(model, {})
        self._renamed: dict[str, str] = q.setdefault("renamed", {})  # rejected parameter name -> replacement ("" = drop it)
        if _is_reasoning_model(model):
            # These models reject max_tokens / temperature. Some API proxies do not pass the upstream error text
            # through (only UPSTREAM_PARAMETER_ILLEGAL / failover: non_2xx_status), which defeats the way _adapt
            # fixes parameters from the error text, so the compatible parameters are used from the first request on.
            self._renamed.setdefault("max_tokens", "max_completion_tokens")
            self._renamed.setdefault("temperature", "")
        self._quirks = q

    def _responses_full(self, messages: list[dict], kind: str, max_tokens: int | None, tools: list[dict]) -> dict:
        """Tool calling through the OpenAI Responses API; input and output are converted to the chat/completions shape."""
        instructions, items = [], []
        for m in messages:
            role, content = m.get("role"), m.get("content") or ""
            if role == "system":
                instructions.append(content)
            elif role == "tool":
                items.append({"type": "function_call_output", "call_id": m.get("tool_call_id", ""),
                              "output": str(content)})
            else:
                if content:
                    items.append({"role": role, "content": content})
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function", {})
                    items.append({"type": "function_call", "call_id": tc.get("id", ""), "name": fn.get("name", ""),
                                  "arguments": fn.get("arguments") or "{}"})
        body = {"model": self.model, "input": items, "max_output_tokens": max_tokens or self.max_tokens,
                "tools": [{"type": "function", "name": t["name"], "description": t.get("description", ""),
                           "strict": False,      # keep optional arguments optional, as on chat/completions
                           "parameters": t.get("parameters") or {"type": "object", "properties": {}}} for t in tools]}
        if instructions:
            body["instructions"] = "\n\n".join(instructions)
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"}
        last = ""
        for attempt in range(self.max_attempts):
            req = urllib.request.Request(self.base_url + "/responses", data=json.dumps(body).encode(), headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                    j = json.loads(r.read().decode())
                text, calls = "", []
                for it in j.get("output") or []:
                    if it.get("type") == "message":
                        text += "".join(c.get("text", "") for c in it.get("content") or []
                                        if c.get("type") == "output_text")
                    elif it.get("type") == "function_call":
                        calls.append({"id": it.get("call_id", ""), "type": "function",
                                      "function": {"name": it.get("name", ""), "arguments": it.get("arguments", "{}")}})
                u = j.get("usage") or {}
                self.usage["prompt_tokens"] += int(u.get("input_tokens") or 0)
                self.usage["completion_tokens"] += int(u.get("output_tokens") or 0)
                self.n_calls += 1
                self._log(kind, messages, text, {"usage": u, "attempt": attempt, "tool_calls": calls or None,
                                                 "endpoint": "responses"})
                msg = {"role": "assistant", "content": text}
                if calls:
                    msg["tool_calls"] = calls
                return msg
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}"
                if not _retryable(e.code, last):
                    break
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError, KeyError) as e:
                last = f"{type(e).__name__}: {e}"
            time.sleep(_backoff(attempt, last))
        raise LLMError(f"LLM call failed after {self.max_attempts} attempts: {last}")

    def _adapt(self, body: dict, err: str) -> bool:
        """Reasoning models reject max_tokens / temperature: rename or drop the parameter as the error says, retry,
        and remember not to send it again."""
        m = re.search(r"Unsupported (?:parameter|value): '(\w+)'|`(\w+)` is (?:deprecated|not supported)"
                      r"|\b(?=temperature)(\w+): this model only accepts", err)
        name = m and next(g for g in m.groups() if g)
        if not name and re.search(r"UPSTREAM_PARAMETER_ILLEGAL|failover: non_2xx_status", err):
            # fallback when the proxy hides the upstream text: first rename max_tokens, then drop temperature, once each
            name = "max_tokens" if "max_tokens" in body else ("temperature" if "temperature" in body else None)
        if not name or name not in body:
            return False
        new = "max_completion_tokens" if name == "max_tokens" else ""
        self._renamed[name] = new
        val = body.pop(name)
        if new:
            body[new] = val
        return True

    def chat(self, messages: list[dict], kind: str = "chat", temperature: float | None = None,
             max_tokens: int | None = None, **kw) -> str:
        return self.chat_full(messages, kind=kind, temperature=temperature, max_tokens=max_tokens,
                              **kw).get("content") or ""

    def chat_full(self, messages: list[dict], kind: str = "chat", temperature: float | None = None,
                  max_tokens: int | None = None, tools: list[dict] | None = None, **kw) -> dict:
        """Return the whole assistant message (including tool_calls), for callers that need tool calling (the
        adversarial model of gate 3)."""
        if tools and self._quirks.get("tools_via_responses"):
            return self._responses_full(messages, kind, max_tokens, tools)
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens or self.max_tokens,
                "temperature": self.temperature if temperature is None else temperature, **self.extra_body}
        if tools:
            body["tools"] = [
                t if (isinstance(t, dict) and t.get("type") == "function" and "function" in t)
                else {"type": "function", "function": t}
                for t in tools
            ]
            body["tool_choice"] = kw.pop("tool_choice", "auto")
        for old, new in self._renamed.items():
            if old in body:
                val = body.pop(old)
                if new:
                    body[new] = val
        headers = {"Content-Type": "application/json"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        last = ""
        for attempt in range(self.max_attempts):
            data = json.dumps(body).encode()
            req = urllib.request.Request(self.base_url + "/chat/completions", data=data, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                    j = json.loads(r.read().decode())
                msg = j["choices"][0]["message"]
                text = msg.get("content") or ""
                u = j.get("usage") or {}
                for k in self.usage:
                    self.usage[k] += int(u.get(k) or 0)
                self.n_calls += 1
                self._log(kind, messages, text, {"usage": u, "attempt": attempt,
                                                 "tool_calls": msg.get("tool_calls")})
                return msg
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}"
                if e.code == 400 and tools and "use /v1/responses" in last:
                    # this model cannot combine tools and reasoning in chat/completions; switch to Responses
                    self._quirks["tools_via_responses"] = True
                    return self._responses_full(messages, kind, max_tokens, tools)
                if e.code == 400 and self._adapt(body, last):
                    continue
                if not _retryable(e.code, last):
                    break
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError, KeyError) as e:
                last = f"{type(e).__name__}: {e}"
            time.sleep(_backoff(attempt, last))
        raise LLMError(f"LLM call failed after {self.max_attempts} attempts: {last}")

    def ping(self) -> bool:
        try:
            with urllib.request.urlopen(self.base_url + "/models", timeout=10) as r:
                return r.status == 200
        except Exception:  # noqa: BLE001
            return False


class AnthropicLLM(BaseLLM):
    """Anthropic /v1/messages (for services with the Anthropic shape). Input and output are converted to the OpenAI
    shape, so callers can use it interchangeably with OpenAICompatLLM: system messages are merged into the system
    field; tool-role messages become tool_result; tool_use blocks of the reply become tool_calls."""

    def __init__(self, base_url: str, model: str, api_key_env: str = "EVOLVE_API_KEY", temperature: float = 0.7,
                 max_tokens: int = 8192, timeout_s: float = 600, max_attempts: int = 6,
                 log_dir: str | Path | None = None, **_ignored):
        super().__init__(log_dir)
        self.name = f"anthropic:{model}"
        self.base_url = base_url.rstrip("/")
        if not self.base_url.endswith("/v1"):
            self.base_url += "/v1"
        self.model = model
        self._key = os.environ.get(api_key_env, "") if api_key_env else ""
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.max_attempts = max_attempts
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0}
        self._dropped: set[str] = set()

    @staticmethod
    def _convert(messages: list[dict]) -> tuple[str, list[dict]]:
        system, out = [], []
        for m in messages:
            role, content = m.get("role"), m.get("content") or ""
            if role == "system":
                system.append(content)
                continue
            if role == "tool":
                block = {"type": "tool_result", "tool_use_id": m.get("tool_call_id", ""), "content": str(content)}
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
                continue
            if role == "assistant" and m.get("tool_calls"):
                blocks = [{"type": "text", "text": content}] if content else []
                for tc in m["tool_calls"]:
                    fn = tc.get("function", {})
                    args = fn.get("arguments") or "{}"
                    try:
                        args = json.loads(args) if isinstance(args, str) else args
                    except json.JSONDecodeError:
                        args = {"_raw": args}
                    blocks.append({"type": "tool_use", "id": tc.get("id", ""), "name": fn.get("name", ""), "input": args})
                out.append({"role": "assistant", "content": blocks})
                continue
            out.append({"role": "user" if role != "assistant" else "assistant", "content": content})
        return "\n\n".join(system), out

    def chat(self, messages: list[dict], kind: str = "chat", temperature: float | None = None,
             max_tokens: int | None = None, **kw) -> str:
        return self.chat_full(messages, kind=kind, temperature=temperature, max_tokens=max_tokens,
                              **kw).get("content") or ""

    def chat_full(self, messages: list[dict], kind: str = "chat", temperature: float | None = None,
                  max_tokens: int | None = None, tools: list[dict] | None = None, **kw) -> dict:
        system, msgs = self._convert(messages)
        body = {"model": self.model, "messages": msgs, "max_tokens": max_tokens or self.max_tokens,
                "temperature": self.temperature if temperature is None else temperature}
        if system:
            body["system"] = system
        if tools:
            body["tools"] = [{"name": t["name"], "description": t.get("description", ""),
                              "input_schema": t.get("parameters") or {"type": "object", "properties": {}}}
                             for t in tools]
        for name in self._dropped:
            body.pop(name, None)
        headers = {"Content-Type": "application/json", "anthropic-version": "2023-06-01"}
        if self._key:
            headers["x-api-key"] = self._key
            headers["Authorization"] = f"Bearer {self._key}"
        last = ""
        for attempt in range(self.max_attempts):
            data = json.dumps(body).encode()
            req = urllib.request.Request(self.base_url + "/messages", data=data, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                    j = json.loads(r.read().decode())
                text = "".join(b.get("text", "") for b in j.get("content", []) if b.get("type") == "text")
                calls = [{"id": b.get("id", ""), "type": "function",
                          "function": {"name": b.get("name", ""), "arguments": json.dumps(b.get("input") or {})}}
                         for b in j.get("content", []) if b.get("type") == "tool_use"]
                u = j.get("usage") or {}
                self.usage["prompt_tokens"] += int(u.get("input_tokens") or 0)
                self.usage["completion_tokens"] += int(u.get("output_tokens") or 0)
                self.n_calls += 1
                self._log(kind, messages, text, {"usage": u, "attempt": attempt, "tool_calls": calls or None,
                                                 "stop_reason": j.get("stop_reason")})
                msg = {"role": "assistant", "content": text}
                if calls:
                    msg["tool_calls"] = calls
                return msg
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}"
                m = re.search(r"`(\w+)` is (?:deprecated|not supported)|\b(?=temperature)(\w+): this model only accepts",
                              last)
                name = m and (m.group(1) or m.group(2))
                if e.code == 400 and name and name in body:
                    self._dropped.add(name)   # some models reject temperature
                    body.pop(name)
                    continue
                if not _retryable(e.code, last):
                    break
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError, KeyError) as e:
                last = f"{type(e).__name__}: {e}"
            time.sleep(_backoff(attempt, last))
        raise LLMError(f"LLM call failed after {self.max_attempts} attempts: {last}")


class MockLLM(BaseLLM):
    """Routes by kind to a reply function fn(messages) -> str. An unregistered kind raises an error."""

    name = "mock"

    def __init__(self, routes: dict[str, Callable[[list[dict]], str]] | None = None,
                 log_dir: str | Path | None = None):
        super().__init__(log_dir)
        if routes is None:
            from .mock_fixtures import default_routes
            routes = default_routes()
        self.routes = routes
        self.calls: list[tuple[str, int]] = []

    def chat(self, messages: list[dict], kind: str = "chat", **kw) -> str:
        fn = self.routes.get(kind)
        if fn is None:
            raise LLMError(f"MockLLM has no route for kind={kind}")
        text = fn(messages)
        self.n_calls += 1
        self.calls.append((kind, len(text)))
        self._log(kind, messages, text, {"mock": True})
        return text


def make_llm(base_url: str | None, model: str | None, mock: bool = False, log_dir: str | Path | None = None,
             api_style: str = "auto", timeout_s: float = 180, **kw) -> BaseLLM:
    """api_style: openai / anthropic / auto (Anthropic when the address contains anthropic or the model name starts
    with claude).

    timeout_s is the timeout of a single request (each retry counts separately). When the service occasionally hangs,
    600 s would stall a whole group of threads, hence the default of 180; long generations of more than 10k tokens
    (writing tasks, writing app code, revising blueprints) pass a longer value explicitly at the call site."""
    if mock or not base_url:
        return MockLLM(log_dir=log_dir)
    if api_style == "auto":
        api_style = "anthropic" if ("anthropic" in base_url or (model or "").startswith("claude")) else "openai"
    if api_style == "anthropic":
        kw.pop("extra_body", None)
        return AnthropicLLM(base_url, model or "default", log_dir=log_dir, timeout_s=timeout_s, **kw)
    return OpenAICompatLLM(base_url, model or "default", log_dir=log_dir, timeout_s=timeout_s, **kw)


def long_timeout(max_tokens: int) -> float:
    """Timeout of a single long generation: at roughly 60-100 tokens/s, 180 s is not enough beyond 12k tokens."""
    return 600 if max_tokens >= 12000 else 180


def add_llm_args(ap) -> None:
    ap.add_argument("--base-url", default=None,
                    help="address of an OpenAI-compatible service, e.g. http://127.0.0.1:8000/v1; mock when omitted")
    ap.add_argument("--model", default=None)
    ap.add_argument("--api-key-env", default="EVOLVE_API_KEY",
                    help="read the API key from this environment variable (may be unset for a local vLLM)")
    ap.add_argument("--api-style", default="auto", choices=("auto", "openai", "anthropic"))
    ap.add_argument("--mock", action="store_true", help="force the mock LLM")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--no-thinking", action="store_true",
                    help="vLLM Qwen3.x: extra_body.chat_template_kwargs.enable_thinking=false")


def llm_from_args(args, log_dir: str | Path | None = None) -> BaseLLM:
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if getattr(args, "no_thinking", False) else None
    return make_llm(args.base_url, args.model, mock=args.mock, log_dir=log_dir, api_key_env=args.api_key_env,
                    api_style=getattr(args, "api_style", "auto"),
                    temperature=args.temperature, max_tokens=args.max_tokens, extra_body=extra,
                    timeout_s=long_timeout(args.max_tokens))
