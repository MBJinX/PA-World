"""Model-assisted authoring (pa_envs.authoring): rule packs, the prompt, the offline dry run, and the helpers that
decide what to train on next. No model and no network are needed: `MockLLM` answers from canned replies."""
from __future__ import annotations

import json

import pytest

from pa_envs import authoring as A
from pa_envs import cli

STATS = {
    "schema": A.STATS_SCHEMA, "source": A.STATS_SOURCE, "steps": "1-20",
    "overall": {"n_episodes": 640, "n_tasks": 80, "pass_rate": 0.56, "tasks_all_pass": 20, "tasks_mixed": 44,
                "tasks_all_fail": 16},
    "by_app": {"Reminders": {"n_episodes": 64, "n_tasks": 8, "pass_rate": 0.31}},
    "by_class": {"share_of_failed": {"collateral": 0.42, "notice": 0.2, "tell_user": 0.11, "should_create": 0.1,
                                     "should_modify": 0.12, "other": 0.05}},
    "behavior": {"turns_median": 14, "parse_error_episode_frac": 0.02, "max_turns_frac": 0.01,
                 "tool_error_episode_frac": 0.3},
}


@pytest.fixture()
def local_pool(tmp_path, monkeypatch):
    """An empty task pool in a temporary directory (the variable is also seen by the gate's subprocesses). The tests
    pass their own output directories, so nothing is written into the repository."""
    monkeypatch.setenv("PA_WORLD_EVOLVE_ROOTS", str(tmp_path / "pool"))
    return tmp_path


def test_rule_packs_are_plain_english_and_fit_the_blueprint_format():
    names = A.rule_names()
    assert {"clarity", "checkable", "conflicts", "harder", "focus_restraint", "focus_comms", "focus_pick"} <= set(names)
    for n in names:
        text = A.rule_text([n])
        assert text and text.isascii(), n
        # fields of other blueprint formats must not leak into the packs: the compiler here would ignore them
        for word in ('"facts"', '"forbidden"', "distractor_of", "plan2", '"incoming"', "send_change_notice"):
            assert word not in text, (n, word)


def test_rule_text_order_own_file_and_unknown_name(tmp_path):
    both = A.rule_text(["clarity", "checkable"])
    assert both.index("CLARITY") < both.index("ASK ONLY FOR WHAT THE GRADER CAN CHECK")
    own = tmp_path / "house_rules.md"
    own.write_text("HOUSE RULE: every task mentions a teapot.\n", encoding="utf-8")
    assert "teapot" in A.rule_text(["clarity", str(own)])
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine" / "clarity.md").write_text("MY CLARITY\n", encoding="utf-8")
    assert A.rule_text(["clarity"], tmp_path / "mine") == "MY CLARITY"
    with pytest.raises(ValueError, match="no rule pack"):
        A.rule_text(["nope"])


def test_strategy_override_and_typo(tmp_path):
    f = tmp_path / "s.json"
    f.write_text(json.dumps({"new_task_share": 0.5}), encoding="utf-8")
    st = A.load_strategy(f)
    assert st["new_task_share"] == 0.5 and st["keep_pass_rate"] == [0.25, 0.75]
    f.write_text(json.dumps({"new_task_shar": 0.5}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown strategy key"):
        A.load_strategy(f)


def test_prompt_contains_the_rule_packs_word_for_word(local_pool):
    msgs = A.task_messages("reschedule a meeting and tell the attendees", 5, rules=["clarity", "focus_pick"],
                           min_writes=2)
    user = msgs[1]["content"]
    assert A.rule_text(["clarity", "focus_pick"]) in user
    assert user.index("## Failure mode to target") < user.index("CLARITY") < user.index("## Blueprint format")
    assert "at least 2 state-changing step(s)" in user and "HARD RULES about dates and times" in user
    assert not any(ord(c) > 0x2E7F for m in msgs for c in m["content"])      # an English-only prompt
    assert A.rule_text(["clarity"]) not in A.task_messages("x", 1, rules=[])[1]["content"]


def test_author_tasks_offline_passes_the_gate(local_pool):
    from pa_envs import api
    from pa_envs.evolve.llm import MockLLM
    out = A.author_tasks("two-step task: schedule a meeting and send a notice", 4, MockLLM(), rules=["clarity"],
                         min_writes=2, out_dir=local_pool / "pack", pack_id="t_tasks")
    assert out["accepted"] and len(out["accepted"]) == out["gate"]["accepted"]
    assert out["compile_rejected"], "the canned reply contains one blueprint that must be rejected"
    tasks = api.load_tasks(out["accepted_path"])
    assert len(tasks) == len(out["accepted"])
    assert all(api.selfcheck_one(t)["ok"] for t in tasks)             # reference scores 1, no-op scores 0
    assert all(t["meta"]["failure_mode_key"] == "author:clarity" for t in tasks)
    assert list((local_pool / "pack" / "rejected").rglob("*.json*"))  # the rejected blueprint is kept with its reason


class _NoTools:
    """A model that answers text but fails every request that carries tools (some gateways behave like this)."""
    name, timeout_s, max_attempts, asked = "stub:no-tools", 600, 6, 0

    def chat_full(self, messages, kind="chat", tools=None, **kw):
        self.asked += 1
        assert (self.timeout_s, self.max_attempts) == (240, 1), "the probe must not wait through every retry"
        raise RuntimeError("HTTP 429: tools are not available")


def test_blind_solve_needs_tool_calling_and_fails_fast(local_pool):
    from pa_envs.evolve.llm import MockLLM
    stub = _NoTools()
    assert "HTTP 429" in A.check_tool_calling(stub) and (stub.timeout_s, stub.max_attempts) == (600, 6)
    with pytest.raises(ValueError, match="--no-blind") as e:           # one request, a clear way out, nothing lost
        A.author_tasks("schedule a meeting and send a notice", 4, MockLLM(), min_writes=2, solver=stub,
                       out_dir=local_pool / "pack", pack_id="t_probe")
    assert stub.asked == 2 and str(local_pool / "pack" / "tasks.jsonl") in str(e.value)
    assert (local_pool / "pack" / "tasks.jsonl").read_text(encoding="utf-8").strip()
    out = A.author_tasks("schedule a meeting and send a notice", 4, MockLLM(), min_writes=2, solver=stub, blind=False,
                         out_dir=local_pool / "pack2", pack_id="t_noblind")
    assert out["accepted"] and stub.asked == 2 and "blind" not in out["gate"]


def test_author_app_offline_passes_the_gate(local_pool):
    from pa_envs.evolve.llm import MockLLM
    out = A.author_app("Reminders: set, list, change and delete reminders", MockLLM(), n_tasks=12, min_tasks=8,
                       rules=["clarity"], out_dir=local_pool / "pack", pack_id="t_app")
    assert out["capability"] is not None and out["capability"].app == "Reminders" and not out["problems"]
    assert len(out["accepted"]) >= 8 and out["gate"]["capability_accepted"]
    assert "Reminders" in A.existing_domains()                        # the accepted app is now in the local pool


def test_plan_follows_the_failure_shares_and_the_strategy():
    p = A.plan(STATS)
    assert p["weights"] == {"restraint": 0.42, "comms": 0.31, "pick": 0.27}
    assert sum(p["apps_by_focus"].values()) == 6 and sum(p["batches_by_focus"].values()) == 18
    assert p["batches_by_focus"]["restraint"] > p["batches_by_focus"]["pick"] and not p["suggest_harder"]
    st = A.load_strategy() | {"harder_when_pass_rate_at_least": 0.5,
                              "focus_from_failed_checks": {"restraint": ["collateral", "other"], "comms": ["notice"]}}
    q = A.plan(STATS, strategy=st)
    assert set(q["weights"]) == {"restraint", "comms"} and q["suggest_harder"]


def test_stats_from_anything_but_training_rollouts_are_refused():
    assert A.check_stats(STATS) == []
    assert A.check_stats(STATS | {"source": "evaluation"})
    assert A.check_stats(STATS | {"schema": "other"})
    assert A.check_stats(STATS | {"note": "from outputs/eval/run3"})
    with pytest.raises(ValueError, match="unusable statistics"):
        A.plan(STATS | {"source": "evaluation"})


def test_domains_respect_the_reserved_terms_and_existing_apps(local_pool):
    from pa_envs.evolve.llm import MockLLM
    out = A.propose_domains(STATS, 3, MockLLM(), exclude=["tax filing"])
    assert [d["app"] for d in out["chosen"]] == ["SeedLibrary", "ChoirRota", "KayakFleet"] and not out["rejected"]
    assert "- tax filing" in out["prompt"] and "## Reserved" in out["prompt"]
    assert "## Reserved" not in A.domain_messages(STATS, 3, {}, exclude=[])[1]["content"]
    out = A.propose_domains(STATS, 3, MockLLM(), exclude=["kayak", "rehearsal slot"], rounds=1)
    assert [d["app"] for d in out["chosen"]] == ["SeedLibrary"]
    assert {r["app"]: r["why"] for r in out["rejected"]} == {"ChoirRota": ["reserved:rehearsal slot"],
                                                             "KayakFleet": ["reserved:kayak"]}
    d = {"app": "SeedLibrary", "focus": "pick", "desc": "word " * 40}
    assert A.check_domain(d, {"seedlibrary": "x"}) == ["name_taken"]
    assert "near_domain:Other:1.00" in A.check_domain(d | {"desc": "alpha beta gamma delta " * 10},
                                                      {"Other": "alpha beta gamma delta " * 10})


def _results(tmp_path, rows: dict[str, list[tuple[int, float]]], errors: int = 0):
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    lines = [json.dumps({"task_id": tid, "k": k, "success": bool(s), "progress": g})
             for tid, v in rows.items() for k, (s, g) in enumerate(v)]
    lines += [json.dumps({"task_id": "mixed2", "k": 9 + i, "success": False, "error": "ConnectionError"})
              for i in range(errors)]
    (run / "results.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return run


def test_select_keeps_mixed_tasks_and_sets_the_rest_aside(tmp_path):
    run = _results(tmp_path, {
        "mixed2": [(1, 1), (1, 1), (0, .5), (0, .5)], "mixed1": [(1, 1), (0, .4), (0, .4), (0, .4)],
        "mixed3": [(1, 1), (1, 1), (1, 1), (0, .6)], "all_ok": [(1, 1)] * 4,
        "near": [(0, .8)] * 4, "far": [(0, .1)] * 4, "few": [(1, 1), (0, 0)]}, errors=2)
    res = A.read_results([run])
    assert res["mixed2"] == {"n": 4, "ok": 2, "p": 0.5, "progress": 0.75}       # errored episodes are not counted
    sel = A.select(res)
    assert sel["keep"][0] == "mixed2" and set(sel["keep"]) == {"mixed1", "mixed2", "mixed3"}
    assert sel["too_hard"] == ["near", "far"] and sel["near_miss"] == ["near"]
    assert sel["too_easy"] == ["all_ok"] and sel["not_enough_rollouts"] == ["few"]
    assert sel["picked"] == sel["keep"] + ["near"] and A.select(res, 2)["picked"] == sel["keep"][:2]
    wide = A.select(res, strategy=A.load_strategy() | {"keep_pass_rate": [0.0, 1.0], "rollouts_per_candidate": 2})
    assert set(wide["keep"]) == set(res) and not wide["too_hard"] and not wide["too_easy"]


def test_mix_draws_old_tasks_blind_and_never_twice():
    old = [f"old/{i:03d}" for i in range(200)]
    new = [f"new/{i:02d}" for i in range(30)]
    m1 = A.mix(old, new, 80, salt="r1")
    assert len(m1["old"]) == 64 and m1["new"] == new[:16]
    assert A.mix(list(reversed(old)), new, 80, salt="r1")["old"] == m1["old"]       # depends on ids only
    m2 = A.mix(old, new[16:], 80, used=m1["old"] + m1["new"], salt="r2")
    assert not set(m2["old"]) & set(m1["old"]) and m2["new"] == new[16:]            # 14 new, 66 old
    assert len(m2["old"]) == 66
    assert len(A.mix(old, new, 80, strategy=A.load_strategy() | {"new_task_share": 0.5})["new"]) == 30
    with pytest.raises(ValueError, match="unused old tasks"):
        A.mix(old[:10], new, 80)


def test_cli_author_end_to_end_offline(local_pool, capsys):
    assert cli.main(["author", "rules"]) == 0
    assert "clarity" in capsys.readouterr().out
    assert cli.main(["author", "tasks", "--goal", "schedule a meeting and send a notice", "--n", "4", "--focus",
                     "pick", "--print-prompt"]) == 0
    shown = capsys.readouterr().out
    assert "FOCUS OF THIS BATCH: PICK THE RIGHT RECORD" in shown and "CLARITY" in shown
    out_dir = local_pool / "pack"
    assert cli.main(["author", "tasks", "--goal", "schedule a meeting and send a notice", "--n", "4",
                     "--min-writes", "2", "--mock", "--out", str(out_dir)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["n_accepted"] == 3 and rep["rules"] == ["clarity", "checkable"]
    cand = out_dir / "accepted.jsonl"
    ids = [json.loads(x)["task_id"] for x in cand.read_text(encoding="utf-8").splitlines()]
    run = _results(local_pool, {ids[0]: [(1, 1), (0, .5), (1, 1), (0, .5)], ids[1]: [(1, 1)] * 4,
                                ids[2]: [(0, .2)] * 4})
    assert cli.main(["author", "select", "--run", str(run), "--tasks", str(cand), "--out",
                     str(local_pool / "sel")]) == 0
    assert json.loads(capsys.readouterr().out)["picked_ids"] == [ids[0]]
    picked = local_pool / "sel" / "picked.jsonl"
    assert len(picked.read_text(encoding="utf-8").splitlines()) == 1
    used = local_pool / "used.txt"
    assert cli.main(["author", "mix", "--old", "data/starter/starter_v0_are.jsonl", "--new", str(picked), "--size",
                     "5", "--used", str(used), "--out", str(local_pool / "round.jsonl")]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert (rep["n_old"], rep["n_new"]) == (4, 1) and len(used.read_text(encoding="utf-8").split()) == 5
    with pytest.raises(SystemExit, match="unusable statistics"):
        stats = local_pool / "stats.json"
        stats.write_text(json.dumps(STATS | {"source": "evaluation"}), encoding="utf-8")
        cli.main(["author", "plan", "--stats", str(stats)])
