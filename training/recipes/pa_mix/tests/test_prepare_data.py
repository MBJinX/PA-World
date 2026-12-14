"""prepare_data: builds the parquet against real toy_kv / fault-injection servers (columns, filters, cross-environment
de-duplication, weights, down-weighting of tasks that a no-op passes, per-task exclusion and weights, manifest)."""

from __future__ import annotations

import json
import random
from collections import Counter

import pandas as pd
import pytest

from pa_mix import prepare_data as pdm


def _run(tmp_path, servers: dict, *extra):
    out = tmp_path / "out.parquet"
    rc = pdm.main(["--servers", json.dumps(servers), "--out", str(out), *extra])
    assert rc == 0
    return pd.read_parquet(out), json.loads((tmp_path / "out.parquet.manifest.json").read_text())


def test_columns_and_placeholder_prompt(tmp_path, toy_server):
    df, man = _run(tmp_path, {"toy_kv": [toy_server.url]}, "--split", "train", "--no-dedup")
    assert set(df.columns) >= {"data_source", "agent_name", "env", "task_id", "prompt", "reward_model", "extra_info"}
    assert len(df) == 2 and set(df.task_id) == {"toy_kv/0", "toy_kv/1"}
    r = df.iloc[0]
    assert r.data_source == "toy_kv" and r.agent_name == "pa_mix_agent" and r.env == "toy_kv"
    assert list(r.prompt)[0]["role"] == "user" and r.extra_info["task_id"] == r.task_id
    assert sorted(df.extra_info.map(lambda e: e["index"])) == [0, 1]
    assert man["envs"]["toy_kv"]["rows"] == 2 and man["total_rows"] == 2


def test_filters_and_noop_keep(tmp_path, fault_server):
    servers = {"fault": [fault_server.url]}
    df, man = _run(tmp_path, servers, "--split", "train", "--drop-gold-empty", "--no-dedup", "--noop-passes-keep", "1")
    assert "fault/gold_empty" not in set(df.task_id) and man["envs"]["fault"]["filter_dropped"] == {"gold_empty": 1}
    df, _ = _run(tmp_path, servers, "--split", "train", "--include-meta", "kind=ok", "--no-dedup")
    assert list(df.task_id) == ["fault/ok"]
    df, _ = _run(tmp_path, servers, "--split", "train", "--exclude-meta", "kind=ok", "--no-dedup",
                 "--noop-passes-keep", "1")
    assert len(df) == 6
    df, man = _run(tmp_path, servers, "--split", "train", "--no-dedup", "--noop-passes-keep", "0")
    assert "fault/gold_empty" not in set(df.task_id) and len(df) == 6
    assert man["envs"]["fault"]["noop_passes_tasks"] == 1 and man["envs"]["fault"]["noop_passes_rows"] == 0
    df, man = _run(tmp_path, servers, "--split", "train", "--no-dedup", "--noop-passes-keep", "3")
    assert (df.task_id == "fault/gold_empty").sum() == 3 and man["envs"]["fault"]["noop_passes_rows"] == 3
    assert bool(df[df.task_id == "fault/gold_empty"].extra_info.iloc[0]["noop_passes"])


def test_weight_expansion(tmp_path, toy_server, fault_server):
    servers = {"toy_kv": [toy_server.url], "fault": [fault_server.url]}
    df, man = _run(tmp_path, servers, "--split", "train", "--weight", "toy_kv=2.5", "--weight", "fault=0.5",
                   "--no-dedup", "--noop-passes-keep", "1")
    counts = df.env.value_counts().to_dict()
    # toy: round(2.5*2)=5; fault: 6 non-noop tasks round(0.5*6)=3 + 1 noop task round(0.5*1*1)=0 (banker's rounding)
    assert counts == {"toy_kv": 5, "fault": 3}
    assert man["rows_by_env"] == counts
    with pytest.raises(SystemExit):
        pdm.main(["--servers", json.dumps(servers), "--split", "train", "--out", str(tmp_path / "x.parquet"),
                  "--weight", "nope=1"])


def test_apply_weight_and_noop_split():
    rng = random.Random(0)
    tasks = [{"task_id": str(i)} for i in range(10)]
    assert len(pdm.apply_weight(tasks, 0.3, rng)) == 3
    assert len(pdm.apply_weight(tasks, 2.0, rng)) == 20
    assert pdm.apply_weight([], 5.0, rng) == []
    assert pdm.normalize_instruction("  Send   an Email\n to BOB ") == "send an email to bob"


def test_dedup_logic_pure():
    per_env = {
        "wb": [{"task_id": "wb/1", "instruction": "Send email to Bob"},
               {"task_id": "wb/2", "instruction": "Reply  to Carol"}],
        "wa": [{"task_id": "wa/1", "instruction": "send EMAIL to bob "},
               {"task_id": "wa/2", "instruction": "Leaked test task"},
               {"task_id": "wa/3", "instruction": "Unique"}],
    }
    holdout = {"wb": {pdm.normalize_instruction("leaked   TEST task")}, "wa": set()}
    out, stats = pdm.dedup_across_envs(per_env, holdout, ["wb", "wa"])
    assert [t["task_id"] for t in out["wb"]] == ["wb/1", "wb/2"]
    assert [t["task_id"] for t in out["wa"]] == ["wa/3"]
    assert stats == {"wb": {"holdout_overlap_removed": 0, "duplicate_removed": 0},
                     "wa": {"holdout_overlap_removed": 1, "duplicate_removed": 1}}


def test_dedup_keeps_same_env_duplicates():
    # Variants of one AppWorld scenario have word-for-word the same instruction but a different world state: they are
    # different tasks and must not be de-duplicated within one environment. The same instruction in the held-out
    # splits of the same environment is not removed either (the environment's own splits separate train from test)
    per_env = {"aw": [{"task_id": "aw/s_1", "instruction": "Pay Bob back"},
                      {"task_id": "aw/s_2", "instruction": "Pay Bob back"},
                      {"task_id": "aw/s_3", "instruction": "pay bob  back"}],
               "wb": [{"task_id": "wb/1", "instruction": "Pay Bob back"}]}
    holdout = {"aw": {pdm.normalize_instruction("Pay Bob back")}, "wb": set()}
    out, stats = pdm.dedup_across_envs(per_env, holdout, ["aw", "wb"])
    assert [t["task_id"] for t in out["aw"]] == ["aw/s_1", "aw/s_2", "aw/s_3"]
    assert out["wb"] == []   # overlaps the held-out split of aw (cross-environment leak)
    assert stats["wb"] == {"holdout_overlap_removed": 1, "duplicate_removed": 0}


def test_dedup_end_to_end_with_holdout(tmp_path, toy_server, toy_server2):
    # two toy_kv processes act as two "environments": their train instructions are identical -> everything of the
    # second environment is removed as a cross-environment duplicate
    servers = {"envA": [toy_server.url], "envB": [toy_server2.url]}
    df, man = _run(tmp_path, servers, "--split", "train", "--holdout-splits", "test,dev")
    assert man["dedup"]["enabled"] and man["dedup"]["duplicate_removed_total"] == 2
    assert man["envs"]["envB"]["duplicate_removed"] == 2 and set(df.env) == {"envA"}
    # train itself as the held-out split: every train instruction "appears in the held-out split" -> but nothing is
    # de-duplicated when --split is one of the held-out splits
    df2, man2 = _run(tmp_path, servers, "--split", "train", "--holdout-splits", "train")
    assert not man2["dedup"]["enabled"] and len(df2) == 4


# ---------------- per-task exclusion and weights ----------------

FAULT_IDS = ["fault/ok", "fault/tool_error", "fault/call_crash", "fault/verify_crash", "fault/reset_crash",
             "fault/gold_empty", "fault/judge"]


def test_exclude_task_ids_cli_and_file(tmp_path, fault_server):
    servers = {"fault": [fault_server.url]}
    # comma-separated list; fault/fault/judge is the "<env>/<task_id>" form; nope/x does not exist in this split
    df, man = _run(tmp_path, servers, "--split", "train", "--no-dedup", "--noop-passes-keep", "1",
                   "--exclude-task-ids", "fault/ok,fault/fault/judge,nope/x")
    assert set(df.task_id) == set(FAULT_IDS) - {"fault/ok", "fault/judge"} and len(df) == 5
    assert man["envs"]["fault"]["filter_dropped"] == {"exclude_task_id": 2}
    assert man["envs"]["fault"]["task_excluded"] == 2
    tf = man["task_filter"]
    assert tf["enabled"] and tf["excluded_total"] == 2 and tf["exclude_entries"] == 3
    assert tf["unmatched_exclude"] == ["nope/x"] and tf["weighted_total"] == 0
    # a txt file (comments, blank lines, commas) + a second --exclude-task-ids that adds to it
    f = tmp_path / "ex.txt"
    f.write_text("# exclusion list\nfault/tool_error   # tool error\n\nfault/call_crash, fault/verify_crash\n", encoding="utf-8")
    df, man = _run(tmp_path, servers, "--split", "train", "--no-dedup", "--noop-passes-keep", "1",
                   "--exclude-task-ids", str(f), "--exclude-task-ids", "fault/reset_crash")
    assert set(df.task_id) == {"fault/ok", "fault/gold_empty", "fault/judge"}
    assert man["task_filter"]["excluded_total"] == 4
    # exclusion is counted before gold_empty: a task hit by both is recorded under exclude_task_id
    _, man = _run(tmp_path, servers, "--split", "train", "--no-dedup", "--drop-gold-empty",
                  "--exclude-task-ids", "fault/gold_empty")
    assert man["envs"]["fault"]["filter_dropped"] == {"exclude_task_id": 1}


def test_task_weight_multiplies_env_and_noop(tmp_path, fault_server):
    servers = {"fault": [fault_server.url]}
    df, man = _run(tmp_path, servers, "--split", "train", "--no-dedup", "--noop-passes-keep", "1",
                   "--task-weight", "fault/ok=3,fault/judge=0")
    c = df.task_id.value_counts().to_dict()
    assert c.pop("fault/ok") == 3 and "fault/judge" not in c and set(c.values()) == {1} and len(c) == 5
    m = man["envs"]["fault"]
    assert m["task_weighted"] == 2 and m["task_weighted_by_weight"] == {"0": 1, "3": 1}
    assert m["task_weighted_rows"] == 3 and man["task_filter"]["weighted_total"] == 2
    # environment weight 2 × per-task 0.5 = 1; noop task: per-task 4 × noop factor 0.5 × environment 2 = 4
    df, man = _run(tmp_path, servers, "--split", "train", "--no-dedup", "--weight", "fault=2",
                   "--noop-passes-keep", "0.5", "--task-weight", "fault/ok=0.5", "--task-weight", "fault/gold_empty=4")
    c = df.task_id.value_counts().to_dict()
    assert c["fault/ok"] == 1 and c["fault/gold_empty"] == 4
    assert all(c[t] == 2 for t in FAULT_IDS if t not in ("fault/ok", "fault/gold_empty"))
    assert man["envs"]["fault"]["noop_passes_rows"] == 4
    # neither a file nor task_id=w
    with pytest.raises(SystemExit):
        pdm.main(["--servers", json.dumps(servers), "--split", "train", "--out", str(tmp_path / "x.parquet"),
                  "--task-weight", "fault/ok"])
    with pytest.raises(SystemExit):
        pdm.main(["--servers", json.dumps(servers), "--split", "train", "--out", str(tmp_path / "x.parquet"),
                  "--task-weight", "fault/ok=-1"])


def test_task_filter_config(tmp_path, fault_server):
    servers = {"fault": [fault_server.url]}
    cfg = tmp_path / "tf.yaml"
    cfg.write_text(
        "exclude: [fault/call_crash, fault/verify_crash, fault/reset_crash]\n"
        "weights:\n  fault/ok: 2\n  fault/tool_error: 0\n  fault/judge: 0.5\n  fault/missing: 0.5\n"
        "notes:\n  fault/call_crash: server returns 500\n  fault/ok: a normal task with a higher weight\n",
        encoding="utf-8")
    df, man = _run(tmp_path, servers, "--split", "train", "--no-dedup", "--noop-passes-keep", "1",
                   "--task-filter", str(cfg))
    c = df.task_id.value_counts().to_dict()
    # the judge task at 0.5 -> round(0.5)=0 (banker's rounding); tool_error has weight 0 -> 0
    assert c == {"fault/ok": 2, "fault/gold_empty": 1}
    tf = man["task_filter"]
    assert tf["excluded_total"] == 3 and tf["weighted_total"] == 3
    assert tf["exclude_entries"] == 3 and tf["weight_entries"] == 4 and tf["notes_entries"] == 2
    assert tf["unmatched_weight"] == ["fault/missing"] and tf["unmatched_exclude"] == []
    assert tf["sources"][0]["kind"] == "task_filter" and len(tf["sources"][0]["sha256_16"]) == 16
    # --task-weight on the command line overrides the config; --exclude-task-ids adds to the config
    df, man = _run(tmp_path, servers, "--split", "train", "--no-dedup", "--noop-passes-keep", "1",
                   "--task-filter", str(cfg), "--task-weight", "fault/ok=1", "--exclude-task-ids", "fault/gold_empty")
    assert df.task_id.value_counts().to_dict() == {"fault/ok": 1}
    assert man["task_filter"]["excluded_total"] == 4 and man["task_filter"]["weighted_total"] == 2
    # an unknown key is an error
    bad = tmp_path / "bad.yaml"
    bad.write_text("exclude: []\nweight: {}\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        pdm.main(["--servers", json.dumps(servers), "--split", "train", "--out", str(tmp_path / "x.parquet"),
                  "--task-filter", str(bad)])


def test_spec_loaders(tmp_path):
    (tmp_path / "w.json").write_text(json.dumps({"weights": {"a/1": 0.5, "b/2": 2}}), encoding="utf-8")
    (tmp_path / "w.txt").write_text("a/1=0.5\nb/2 2  # a space works as the separator too\n", encoding="utf-8")
    (tmp_path / "w.yaml").write_text("a/1: 0.5\nb/2: 2\n", encoding="utf-8")
    for name in ("w.json", "w.txt", "w.yaml"):
        assert pdm.load_weight_spec(str(tmp_path / name)) == {"a/1": 0.5, "b/2": 2.0}
    assert pdm.load_weight_spec("a/1=0.5, b/2=2") == {"a/1": 0.5, "b/2": 2.0}
    (tmp_path / "e.json").write_text(json.dumps(["a/1", "b/2"]), encoding="utf-8")
    (tmp_path / "e.yaml").write_text("exclude:\n  - a/1\n  - b/2\nnotes: {a/1: x}\n", encoding="utf-8")
    for name in ("e.json", "e.yaml"):
        assert pdm.load_exclude_spec(str(tmp_path / name)) == ["a/1", "b/2"]
    assert pdm.load_exclude_spec(" a/1 ,b/2,") == ["a/1", "b/2"]
    # the <env>/<task_id> form takes precedence over a bare task_id
    tf = pdm.TaskFilter(exclude=["envA/t1"], weights={"t2": 0.5, "envB/t2": 3})
    assert tf.excluded("envA", "t1") and not tf.excluded("envB", "t1")
    assert tf.weight("envA", "t2") == 0.5 and tf.weight("envB", "t2") == 3 and tf.weight("envA", "t3") == 1.0


def test_expand_weighted_matches_apply_weight():
    tasks = [{"task_id": str(i)} for i in range(17)]
    for w in (0.3, 1.0, 2.7):
        a = pdm.apply_weight(tasks, w, random.Random(5))
        b = pdm.expand_weighted(tasks, [w] * len(tasks), random.Random(5))
        assert a == b   # without per-task weights: row for row the same as the old path (same seed, same result)
    ws = [0.5] * 6 + [1.0] * 8 + [2.0] * 3
    out = pdm.expand_weighted(tasks, ws, random.Random(0))
    c = Counter(t["task_id"] for t in out)
    assert sum(c[str(i)] for i in range(6)) == 3
    assert all(c[str(i)] == 1 for i in range(6, 14)) and all(c[str(i)] == 2 for i in range(14, 17))
    assert out == pdm.expand_weighted(tasks, ws, random.Random(0))
