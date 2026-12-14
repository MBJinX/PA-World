"""fc_reward: conversion of xlam schemas and the judging rule "multiset matching of calls". Standard library only."""

from __future__ import annotations

import json

from pa_mix import fc_reward as F

XLAM_TOOLS = [
    {"name": "live_giveaways_by_type", "description": "Retrieve live giveaways.",
     "parameters": {"type": {"description": "giveaway type", "type": "str", "default": "game"}}},
    {"name": "search", "description": "Search.",
     "parameters": {"q": {"description": "query", "type": "str", "default": ""},
                    "limit": {"description": "max results", "type": "int, optional", "default": "10"},
                    "safe": {"description": "safe search", "type": "bool, optional", "default": "true"},
                    "lang": {"description": "language", "type": "str, optional", "default": ""}}},
    {"name": "stats", "description": "Stats on numbers.",
     "parameters": {"nums": {"description": "numbers", "type": "List[float]"},
                    "opts": {"description": "options", "type": "Dict, optional"}}},
]
TOOLS = F.xlam_tools_to_openai(XLAM_TOOLS)


def c(name, **args):
    return {"name": name, "arguments": args}


def score(pred, gold):
    return F.score_calls(pred, gold, TOOLS)["reward"]


# ---------------------------------------------------------------- schema conversion

def test_schema_types_required_and_defaults():
    p = TOOLS[1]["function"]["parameters"]
    assert p["properties"]["q"]["type"] == "string" and p["required"] == ["q"]
    assert p["properties"]["limit"] == {"type": "integer", "description": "max results", "default": 10}
    assert p["properties"]["safe"]["default"] is True and p["properties"]["safe"]["type"] == "boolean"
    assert "default" not in p["properties"]["lang"] and "lang" not in p["required"]  # optional + empty default = no default
    g = TOOLS[0]["function"]["parameters"]
    assert g["required"] == [] and g["properties"]["type"]["default"] == "game"


def test_schema_nested_type_strings():
    s, opt, inline = F.parse_xlam_type("List[Tuple[float, float]]")
    assert s == {"type": "array", "items": {"type": "array", "items": {"type": "number"}}} and not opt
    assert F.parse_xlam_type("List[Union[int, float]]")[0] == {"type": "array", "items": {"type": "number"}}
    assert F.parse_xlam_type("Dict")[0] == {"type": "object"}
    assert F.parse_xlam_type("Callable[[float], float]")[0] == {"type": "string"}
    s, opt, inline = F.parse_xlam_type("str, optional, default='fr-FR'")
    assert s == {"type": "string"} and opt and inline == "fr-FR"


def test_inline_default_makes_optional():
    t = F.xlam_tool_to_openai({"name": "f", "parameters": {"u": {"description": "", "type": "str, default='elonmusk'"}}})
    p = t["function"]["parameters"]
    assert p["required"] == [] and p["properties"]["u"]["default"] == "elonmusk"


def test_kind_of():
    assert F.kind_of([]) == "irrelevance"
    assert F.kind_of([c("a")]) == "single"
    assert F.kind_of([c("a", x=1), c("a", x=2)]) == "parallel"
    assert F.kind_of([c("a"), c("b")]) == "multiple"
    assert F.kind_of([c("a", x=1), c("a", x=2), c("b")]) == "parallel_multiple"


# ---------------------------------------------------------------- judging

def test_exact_match_single():
    assert score([c("search", q="cats")], [c("search", q="cats")]) == 1.0


def test_order_free_multiset():
    gold = [c("live_giveaways_by_type", type="beta"), c("live_giveaways_by_type", type="game"), c("search", q="x")]
    pred = [c("search", q="x"), c("live_giveaways_by_type", type="game"), c("live_giveaways_by_type", type="beta")]
    assert score(pred, gold) == 1.0


def test_multiset_counts_duplicates():
    gold = [c("live_giveaways_by_type", type="beta"), c("live_giveaways_by_type", type="game")]
    pred = [c("live_giveaways_by_type", type="beta"), c("live_giveaways_by_type", type="beta")]
    assert score(pred, gold) == 0.0


def test_count_mismatch_extra_or_missing_call():
    gold = [c("search", q="x")]
    assert F.score_calls([c("search", q="x"), c("search", q="x")], gold, TOOLS)["reason"] == "count_mismatch"
    assert score([], gold) == 0.0


def test_wrong_function_name():
    r = F.score_calls([c("stats", nums=[1])], [c("search", q="x")], TOOLS)
    assert r["reward"] == 0.0 and r["reason"] == "name_mismatch"


def test_int_float_equal_and_numeric_string():
    assert score([c("search", q="x", limit=5.0)], [c("search", q="x", limit=5)]) == 1.0
    assert score([c("search", q="x", limit="5")], [c("search", q="x", limit=5)]) == 1.0
    assert score([c("search", q="x", limit=6)], [c("search", q="x", limit=5)]) == 0.0


def test_string_bfcl_standardize():
    assert score([c("search", q="  cats ")], [c("search", q="cats")]) == 1.0
    assert score([c("search", q="Islamic")], [c("search", q="islamic")]) == 1.0     # case-insensitive
    assert score([c("search", q="x^2")], [c("search", q="x**2")]) == 1.0            # ^ and * are stripped (as in BFCL)
    assert score([c("search", q="April 1, 2024")], [c("search", q="April 1 2024")]) == 1.0
    assert score([c("search", q="dogs")], [c("search", q="cats")]) == 0.0
    assert F.standardize_string("New-York_City.") == "newyorkcity"


def test_bool_normalization_and_not_int():
    assert score([c("search", q="x", safe="False")], [c("search", q="x", safe=False)]) == 1.0
    assert not F.values_equal(True, 1)
    assert not F.values_equal(False, 0)


def test_list_elementwise_and_length():
    assert score([c("stats", nums=[1, 2.5, "3"])], [c("stats", nums=[1.0, 2.5, 3])]) == 1.0
    assert score([c("stats", nums=[2.5, 1])], [c("stats", nums=[1, 2.5])]) == 0.0  # lists are ordered
    assert score([c("stats", nums=[1, 2])], [c("stats", nums=[1, 2, 3])]) == 0.0
    assert score([c("stats", nums="[1, 2]")], [c("stats", nums=[1, 2])]) == 1.0  # a list given as a string is parsed first


def test_nested_dict_recursive():
    gold = [c("stats", nums=[1], opts={"mode": "mean", "w": [1, {"k": 2}]})]
    assert score([c("stats", nums=[1], opts={"w": [1.0, {"k": "2"}], "mode": " mean"})], gold) == 1.0
    assert score([c("stats", nums=[1], opts={"mode": "mean"})], gold) == 0.0  # a key is missing
    assert score([c("stats", nums=[1], opts={"mode": "mean", "w": [1, {"k": 3}]})], gold) == 0.0


def test_gold_default_may_be_omitted():
    # gold gives an argument equal to its default, the prediction omits it -> correct
    assert score([c("search", q="x")], [c("search", q="x", limit=10, safe=True)]) == 1.0
    assert score([c("live_giveaways_by_type")], [c("live_giveaways_by_type", type="game")]) == 1.0
    # the gold value differs from the default, the prediction omits it -> wrong
    assert score([c("search", q="x")], [c("search", q="x", limit=20)]) == 0.0
    # a required argument is omitted -> wrong (no default)
    assert score([c("search")], [c("search", q="x")]) == 0.0


def test_pred_extra_args():
    gold = [c("search", q="x")]
    assert score([c("search", q="x", limit=10)], gold) == 1.0      # equals the default
    assert score([c("search", q="x", limit="10")], gold) == 1.0    # equals the default (number as a string)
    assert score([c("search", q="x", lang=None)], gold) == 1.0     # null counts as not given
    assert score([c("search", q="x", limit=3)], gold) == 0.0       # differs from the default
    assert score([c("search", q="x", lang="en")], gold) == 0.0     # optional without a default, but a value is given
    assert score([c("search", q="x", bogus=1)], gold) == 0.0       # a parameter the tool does not have


def test_irrelevance():
    assert F.score_calls([], [], TOOLS) == {"n_pred": 0, "n_gold": 0, "reward": 1.0, "reason": "ok"}
    r = F.score_calls([c("search", q="x")], [], TOOLS)
    assert r["reward"] == 0.0 and r["reason"] == "called_on_irrelevance"


def test_arguments_as_json_string_and_bad_json():
    gold = [c("search", q="x")]
    assert score([{"name": "search", "arguments": json.dumps({"q": "x"})}], gold) == 1.0
    r = F.score_calls([{"name": "search", "arguments": "{bad json"}], gold, TOOLS)
    assert r["reward"] == 0.0 and r["reason"] == "bad_arguments"


def test_matching_needs_global_assignment():
    # greedy matching would pair pred[0] with gold[0] and get stuck; a perfect matching has to find
    # pred[0]→gold[1], pred[1]→gold[0]
    gold = [c("search", q="x"), c("search", q="x", limit=3)]
    pred = [c("search", q="x", limit=10), c("search", q="x", limit=3)]
    adj_ok = F.score_calls(pred, gold, TOOLS)
    assert adj_ok["reward"] == 1.0
    pred2 = [c("search", q="x", limit=10), c("search", q="x")]
    assert score(pred2, gold) == 0.0


def test_xlam_raw_tools_auto_converted():
    assert F.score_calls([c("search", q="x")], [c("search", q="x", limit=10)], XLAM_TOOLS)["reward"] == 1.0


def test_values_equal_misc():
    assert F.values_equal(None, None) and not F.values_equal(None, "")
    assert F.values_equal((1, 2), [1, 2])
    assert not F.values_equal("1.0", "1")  # two strings are compared as strings
    assert F.values_equal(1e-3, 0.001)
