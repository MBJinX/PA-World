"""Pure functions and the server pool of pa_common (no dependency on verl)."""

from __future__ import annotations

import json

import pytest

from pa_mix.pa_common import (
    DEFAULT_SYSTEM_PROMPT,
    EnvPool,
    PAMixConfig,
    build_messages,
    extract_final_answer,
    is_connection_error,
    normalize_servers,
    resolve_servers,
    sanitize_tool_for_parser,
    tool_spec_to_openai,
    truncate_middle,
)
from pa_envs.client import EnvError


def test_config_precedence(monkeypatch):
    cfg = PAMixConfig.load({"max_turns": 7, "infra_mask": False})
    assert cfg.max_turns == 7 and cfg.infra_mask is False and cfg.per_turn_tokens == 2048
    monkeypatch.setenv("PA_MAX_TURNS", "9")
    monkeypatch.setenv("PA_INFRA_MASK", "1")
    monkeypatch.setenv("PA_ENV_TIMEOUT_S", "3.5")
    cfg = PAMixConfig.load({"max_turns": 7, "infra_mask": False})
    assert cfg.max_turns == 9 and cfg.infra_mask is True and cfg.env_timeout_s == 3.5


def test_config_validate(monkeypatch):
    with pytest.raises(ValueError):
        PAMixConfig.load({"system_prompt_mode": "bogus"})
    with pytest.raises(ValueError):
        PAMixConfig.load({"open_fail_mode": "explode"})


def test_servers_inline_file_and_errors(monkeypatch, tmp_path):
    monkeypatch.setenv("PA_ENV_SERVERS", json.dumps({"a": "http://h:1/", "b": ["http://h:2", "http://h:3"]}))
    assert resolve_servers() == {"a": ["http://h:1"], "b": ["http://h:2", "http://h:3"]}
    f = tmp_path / "s.yaml"
    f.write_text("servers:\n  c: [http://x:9]\n")
    monkeypatch.setenv("PA_ENV_SERVERS", str(f))
    assert resolve_servers() == {"c": ["http://x:9"]}
    monkeypatch.delenv("PA_ENV_SERVERS")
    assert resolve_servers({"d": "http://y:1"}) == {"d": ["http://y:1"]}  # falls back to the yaml field
    with pytest.raises(RuntimeError):
        resolve_servers(None)
    with pytest.raises(ValueError):
        normalize_servers({"a": []})


def test_tool_conversion_and_sanitize():
    spec = {"name": "f", "description": "d", "parameters": {
        "type": "object",
        "properties": {
            "a": {"type": "integer"},
            "b": {"anyOf": [{"type": "null"}, {"type": "number"}]},
            "c": {"type": ["null", "boolean"]},
            "d": {"enum": ["x", "y"]},
            "e": {"items": {"type": "string"}},
            "g": {},
        },
        "required": ["a"],
    }}
    oa = tool_spec_to_openai(spec)
    assert oa["type"] == "function" and oa["function"]["parameters"]["properties"]["b"]["anyOf"]
    s = sanitize_tool_for_parser(oa)
    types = {k: v["type"] for k, v in s["function"]["parameters"]["properties"].items()}
    assert types == {"a": "integer", "b": "number", "c": "boolean", "d": "string", "e": "array", "g": "string"}
    assert s["function"]["parameters"]["required"] == ["a"]
    # a spec without parameters converts too
    assert tool_spec_to_openai({"name": "h"})["function"]["parameters"] == {"type": "object", "properties": {}}


def test_build_messages_modes():
    obs = {"task": {"instruction": "do it"}, "system_prompt": "ENV SYS"}
    m = build_messages(obs, PAMixConfig.load())  # default: both
    assert m[0]["role"] == "system" and DEFAULT_SYSTEM_PROMPT in m[0]["content"] and "ENV SYS" in m[0]["content"]
    assert m[-1] == {"role": "user", "content": "do it"}
    assert build_messages(obs, PAMixConfig.load({"system_prompt_mode": "env"}))[0]["content"] == "ENV SYS"
    assert len(build_messages(obs, PAMixConfig.load({"system_prompt_mode": "none"}))) == 1
    assert build_messages({"task": {"instruction": "x"}}, PAMixConfig.load({"system_prompt_mode": "env_or_default"}))[0][
        "content"] == DEFAULT_SYSTEM_PROMPT


def test_text_helpers():
    assert extract_final_answer("<think>\nhmm\n</think>\n\nThe color is red.") == "The color is red."
    assert extract_final_answer("reasoning</think>answer") == "answer"
    assert extract_final_answer("  plain  ") == "plain"
    t = truncate_middle("a" * 50 + "b" * 50, 20)
    assert t.startswith("a" * 10) and t.endswith("b" * 10) and "truncated 80 chars" in t
    assert truncate_middle("short", 20) == "short"


def test_connection_error_detection():
    assert is_connection_error(EnvError("POST http://x/sessions connection failed (0 retries): refused"))
    assert not is_connection_error(EnvError("POST /sessions → 500: boom"))
    assert not is_connection_error(ValueError("connection failed"))


def test_pool_least_inflight_and_cooldown():
    pool = EnvPool("e", ["http://a", "http://b"], timeout=1, cooldown_s=60)
    b1 = pool.pick()
    b2 = pool.pick()
    assert {b1, b2} == {"http://a", "http://b"}
    pool.release(b1)
    assert pool.pick() == b1  # least in use
    pool.release(b1)
    pool.release(b2)
    pool.mark_bad("http://a")
    assert all(pool.pick() == "http://b" for _ in range(5))  # a server in cool-down is not picked
    assert pool.pick(exclude={"http://b"}) == "http://a"  # picked when only servers in cool-down are left
