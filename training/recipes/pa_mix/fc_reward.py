"""Data conversion and rule-based judging for general function-calling data (xlam, single turn). Standard library
only, so it can be unit-tested with a plain Python.

## xlam tools → OpenAI function schema (`xlam_tools_to_openai`)
The tools of xlam are `[{name, description, parameters: {parameter name: {description, type, default?}}}]`, where
type is a Python-style string (`str`, `int, optional`, `List[int]`, `Tuple[float, float]`, `Dict`,
`str, default='x'` ...).
- Type: split at top-level commas; the first part is the base type: str / Callable / unknown → string;
  int → integer; float → number; bool → boolean; List / list / set / Tuple / tuple → array (`List[X]` / `Set[X]` /
  a Tuple of one type get items); Dict / dict → object; a `Union[...]` of numeric types only → number, otherwise
  its first branch.
- Required: a parameter without the key `default`, or with `default == ""`, is required, unless the type string
  says `optional` or embeds a `default=`.
- Default value: a non-empty `default` is written to `default` of the property (converted for the types integer /
  number / boolean when the conversion is unambiguous, otherwise left as it is); without the key `default` but
  with `default=...` / `default '...'` in the type string, that value is taken.

## Judging (`score_calls`)
The predicted calls and the gold calls are matched as **multisets, regardless of order** (the counts must be equal;
perfect matching in a bipartite graph). A pair of calls matches when
- the function names are exactly equal;
- for every argument of gold: if the prediction gives it → the values are equal after normalisation; if the
  prediction omits it → correct only when the gold value equals the default of that parameter;
- for every extra argument of the prediction (absent from gold): a null value, or a value equal to the default of
  that parameter → not an error; anything else (including a parameter name the tool does not have) is an error.
Value equality (`values_equal`): a bool equals only a bool (or the string "true"/"false"); int / float compare by
value; a number and a string that parses as a number compare by value; strings are equal after `standardize_string`
of BFCL (remove spaces and `,./-_*^`, lower case, single quotes to double quotes: the same rule as the BFCL
ast_checker, see
`gorilla/berkeley-function-call-leaderboard/bfcl_eval/eval_checker/ast_eval/ast_checker.py:174`); lists / tuples
compare item by item, recursively (equal length); dicts need equal key sets and compare key by key, recursively; a
string compared with a list / dict is first parsed as json / a Python literal.
Reward 1 when everything matches, otherwise 0. Empty gold (irrelevance): 1 for zero calls, otherwise 0.
"""

from __future__ import annotations

import ast
import json
import math
import re
from typing import Any

# ---------------------------------------------------------------- schema conversion


def _split_top(s: str, sep: str = ",") -> list[str]:
    """Splits at the separators that are not inside square brackets / parentheses."""
    out, depth, cur = [], 0, []
    for ch in s:
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        if ch == sep and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return [x.strip() for x in out]


_SCALAR = {
    "str": "string", "string": "string", "text": "string", "callable": "string", "any": "string",
    "int": "integer", "integer": "integer", "float": "number", "number": "number", "double": "number",
    "bool": "boolean", "boolean": "boolean",
}


def _base_schema(t: str) -> dict:
    t = t.strip()
    m = re.match(r"^([A-Za-z_]+)\s*(?:\[(.*)\])?$", t, re.S)
    if not m:
        return {"type": "string"}
    head, inner = m.group(1).lower(), m.group(2)
    if head in _SCALAR:
        return {"type": _SCALAR[head]}
    if head in ("list", "set", "sequence", "iterable"):
        if inner:
            return {"type": "array", "items": _base_schema(inner)}
        return {"type": "array"}
    if head == "tuple":
        if inner:
            parts = [_base_schema(x) for x in _split_top(inner) if x and x != "..."]
            if parts and all(p == parts[0] for p in parts):
                return {"type": "array", "items": parts[0]}
        return {"type": "array"}
    if head in ("dict", "mapping"):
        return {"type": "object"}
    if head in ("union", "optional"):
        parts = [_base_schema(x) for x in _split_top(inner or "") if x and x.lower() != "none"]
        if parts and all(p.get("type") in ("integer", "number") for p in parts):
            return {"type": "number"}
        return parts[0] if parts else {"type": "string"}
    return {"type": "string"}


_INLINE_DEFAULT = re.compile(r"default\s*(?:=|\s)\s*(.+)$", re.I | re.S)


def parse_xlam_type(t: Any) -> tuple[dict, bool, Any]:
    """xlam type string → (JSON schema fragment, whether the type string says optional, the default embedded in the
    type string or None)."""
    if not isinstance(t, str) or not t.strip():
        return {"type": "string"}, False, None
    parts = _split_top(t)
    schema = _base_schema(parts[0])
    optional = any(p.lower().startswith("optional") for p in parts[1:])
    inline = None
    for p in parts[1:]:
        m = _INLINE_DEFAULT.search(p)
        if m:
            inline = m.group(1).strip().strip("'\"")
    return schema, optional, inline


def _coerce_default(v: Any, jtype: str) -> Any:
    if not isinstance(v, str):
        return v
    s = v.strip()
    try:
        if jtype == "integer" and re.fullmatch(r"[+-]?\d+", s):
            return int(s)
        if jtype == "number" and re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", s):
            f = float(s)
            return int(f) if f.is_integer() and "." not in s and "e" not in s.lower() else f
        if jtype == "boolean" and s.lower() in ("true", "false"):
            return s.lower() == "true"
    except ValueError:
        pass
    return v


def xlam_tool_to_openai(tool: dict) -> dict:
    params = tool.get("parameters") or {}
    if isinstance(params, dict) and params.get("type") == "object" and isinstance(params.get("properties"), dict):
        # a few entries (19 tools) are already in JSON schema form; they are only wrapped
        return {"type": "function", "function": {"name": tool["name"], "description": tool.get("description") or "",
                                                 "parameters": params}}
    props: dict[str, dict] = {}
    required: list[str] = []
    for pname, spec in (params.items() if isinstance(params, dict) else []):
        spec = spec if isinstance(spec, dict) else {"type": str(spec)}
        schema, optional, inline = parse_xlam_type(spec.get("type"))
        prop = dict(schema)
        if spec.get("description"):
            prop["description"] = str(spec["description"])
        has_default = "default" in spec and spec["default"] != "" and spec["default"] is not None
        if has_default:
            prop["default"] = _coerce_default(spec["default"], prop["type"])
        elif inline is not None and inline != "":
            prop["default"] = _coerce_default(inline, prop["type"])
        if not has_default and not optional and inline is None:
            required.append(pname)
        props[pname] = prop
    return {"type": "function", "function": {
        "name": tool["name"], "description": tool.get("description") or "",
        "parameters": {"type": "object", "properties": props, "required": required}}}


def xlam_tools_to_openai(tools: list[dict] | str) -> list[dict]:
    if isinstance(tools, str):
        tools = json.loads(tools)
    return [xlam_tool_to_openai(t) for t in tools]


def defaults_of(tools: list[dict]) -> dict[str, dict[str, Any]]:
    """Tools in OpenAI form → {function name: {parameter name: default}} (only parameters that have a default). For
    the sets of parameter names use `params_of`."""
    out: dict[str, dict[str, Any]] = {}
    for t in tools:
        fn = t.get("function", t)
        props = (fn.get("parameters") or {}).get("properties") or {}
        out[fn["name"]] = {k: v["default"] for k, v in props.items() if isinstance(v, dict) and "default" in v}
    return out


def params_of(tools: list[dict]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for t in tools:
        fn = t.get("function", t)
        out[fn["name"]] = set(((fn.get("parameters") or {}).get("properties") or {}).keys())
    return out


def kind_of(gold: list[dict]) -> str:
    """Shape of the gold calls: irrelevance (0 calls) / single (1) / parallel (≥2, all with the same name) /
    multiple (≥2, all with different names) / parallel_multiple (≥2, some names repeated but not all the same)."""
    if not gold:
        return "irrelevance"
    if len(gold) == 1:
        return "single"
    names = [c["name"] for c in gold]
    if len(set(names)) == 1:
        return "parallel"
    if len(set(names)) == len(names):
        return "multiple"
    return "parallel_multiple"


# ---------------------------------------------------------------- value comparison

_NUM_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def _as_number(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str) and _NUM_RE.match(v.strip()):
        return float(v.strip())
    return None


_BFCL_STRIP = re.compile(r"[ \,\.\/\-\_\*\^]")


def standardize_string(s: str) -> str:
    """Same rule as BFCL ast_checker.standardize_string: remove spaces and ,./-_*^, lower case, single quotes to
    double quotes."""
    return _BFCL_STRIP.sub("", s).lower().replace("'", '"')


def _try_literal(s: str) -> Any:
    s = s.strip()
    for f in (json.loads, ast.literal_eval):
        try:
            return f(s)
        except Exception:  # noqa: BLE001
            continue
    return None


def values_equal(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        def as_bool(x):
            if isinstance(x, bool):
                return x
            if isinstance(x, str) and x.strip().lower() in ("true", "false"):
                return x.strip().lower() == "true"
            return None
        x, y = as_bool(a), as_bool(b)
        return x is not None and x == y
    na, nb = _as_number(a), _as_number(b)
    if na is not None and nb is not None and (not isinstance(a, str) or not isinstance(b, str)):
        return math.isclose(na, nb, rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(a, str) and isinstance(b, str):
        return standardize_string(a) == standardize_string(b)
    if isinstance(a, str) and isinstance(b, (list, tuple, dict)):
        p = _try_literal(a)
        return p is not None and not isinstance(p, str) and values_equal(p, b)
    if isinstance(b, str) and isinstance(a, (list, tuple, dict)):
        return values_equal(b, a)
    if isinstance(a, (list, tuple, set)) and isinstance(b, (list, tuple, set)):
        la, lb = list(a), list(b)
        return len(la) == len(lb) and all(values_equal(x, y) for x, y in zip(la, lb))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(values_equal(a[k], b[k]) for k in a)
    return a == b


# ---------------------------------------------------------------- call matching


def _args_of(call: dict) -> dict | None:
    args = call.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except Exception:  # noqa: BLE001
            return None
    return args if isinstance(args, dict) else None


def call_matches(pred: dict, gold: dict, defaults: dict[str, dict[str, Any]],
                 params: dict[str, set[str]] | None = None) -> bool:
    if pred.get("name") != gold.get("name"):
        return False
    pa, ga = _args_of(pred), _args_of(gold)
    if pa is None or ga is None:
        return False
    dflt = defaults.get(gold["name"], {})
    for k, gv in ga.items():
        if k in pa:
            if not values_equal(pa[k], gv):
                return False
        elif not (k in dflt and values_equal(dflt[k], gv)):
            return False
    known = params.get(gold["name"]) if params else None
    for k, pv in pa.items():
        if k in ga:
            continue
        if known is not None and k not in known:
            return False
        if pv is None:
            continue
        if not (k in dflt and values_equal(dflt[k], pv)):
            return False
    return True


def _perfect_matching(adj: list[list[int]], n_right: int) -> bool:
    match_r = [-1] * n_right

    def aug(u: int, seen: list[bool]) -> bool:
        for v in adj[u]:
            if not seen[v]:
                seen[v] = True
                if match_r[v] == -1 or aug(match_r[v], seen):
                    match_r[v] = u
                    return True
        return False

    return all(aug(u, [False] * n_right) for u in range(len(adj)))


def score_calls(pred: list[dict], gold: list[dict], tools: list[dict]) -> dict:
    """→ {"reward": 0/1, "reason": str, "n_pred", "n_gold"}. tools are in OpenAI form (or in the original xlam
    form, which is converted automatically)."""
    if tools and "function" not in tools[0] and "parameters" in tools[0]:
        tools = xlam_tools_to_openai(tools)
    pred = [{"name": c.get("name"), "arguments": c.get("arguments", {})} for c in (pred or [])]
    gold = list(gold or [])
    out = {"n_pred": len(pred), "n_gold": len(gold)}
    if not gold:
        return {**out, "reward": float(not pred), "reason": "ok" if not pred else "called_on_irrelevance"}
    if len(pred) != len(gold):
        return {**out, "reward": 0.0, "reason": "count_mismatch"}
    if any(_args_of(c) is None for c in pred):
        return {**out, "reward": 0.0, "reason": "bad_arguments"}
    defaults, params = defaults_of(tools), params_of(tools)
    adj = [[j for j, p in enumerate(pred) if call_matches(p, g, defaults, params)] for g in gold]
    if _perfect_matching(adj, len(pred)):
        return {**out, "reward": 1.0, "reason": "ok"}
    names_ok = sorted(c["name"] for c in pred) == sorted(c["name"] for c in gold)
    return {**out, "reward": 0.0, "reason": "args_mismatch" if names_ok else "name_mismatch"}
