"""Audit and LLM-judge statistics in reporting must pair the right scores, drop unparsable ones and match scipy/Holm."""
import json

import numpy as np
from scipy import stats as st

from loopneuron import reporting, stats


def _rec(s0, s3, c0, c3, sh):
    """One audit.json record (JSON keys are strings; None/NaN = unparsable detection score)."""
    ba = lambda v: {"balanced_acc": v}
    return {"same_loop": {"0": ba(s0), "3": ba(s3)}, "cross_loop": {"0": ba(c0), "3": ba(c3)}, "shuffled": ba(sh)}


def test_audit_tests_pairing_and_nan_handling():
    audit = [_rec(0.9, 0.8, 0.7, 0.75, 0.5), _rec(0.6, float("nan"), 0.5, 0.6, 0.4), _rec(0.7, 0.9, 0.8, 0.6, None),
             _rec(0.8, 0.7, 0.6, 0.65, 0.55), _rec(0.65, 0.85, 0.6, 0.7, 0.45)]
    out = reporting.audit_tests(audit, T=4)
    # same - cross for the loop-1 and loop-4 explanations of each record; the NaN loop-4 score of record 2 is dropped
    sc = np.array([0.9 - 0.7, 0.8 - 0.75, 0.6 - 0.5, 0.7 - 0.8, 0.9 - 0.6, 0.8 - 0.6, 0.7 - 0.65, 0.65 - 0.6, 0.85 - 0.7])
    assert out["same_minus_cross"]["n"] == 9 and np.isclose(out["same_minus_cross"]["mean"], sc.mean())
    assert np.isclose(out["same_minus_cross"]["p_two_sided"], st.wilcoxon(sc).pvalue)
    ss = np.array([0.8 - 0.5, 0.7 - 0.55, 0.85 - 0.45])  # loop-4 same - shuffled (shuffled is scored on loop-4 contexts)
    assert out["same_last_minus_shuffled"]["n"] == 3 and np.isclose(out["same_last_minus_shuffled"]["mean"], ss.mean())


def test_judge_holm_matches_stats_holm():
    judge = {"a": {"p_concept": 0.003}, "b": {"p_concept": 0.04}, "c": {"p_concept": 0.0001}}
    assert np.allclose(list(reporting.judge_holm(judge).values()), stats.holm([0.003, 0.04, 0.0001]))


def test_write_tables_renders_fresh_replication_with_null_floor_note(tmp_path):
    """replication_fresh.json gets its own table, and the note explains why R=20, K=5 can never pass Holm."""
    row = {"layer": 1, "pole": 0, "alpha": 1.0, "mean_delta": 0.1, "ci95": [0.05, 0.15], "dz": 1.0, "rank_biserial": 0.9,
           "p_wilcoxon": 1e-10, "p_wilcoxon_holm": 1e-10, "p_null": 1 / 21, "p_null_holm": 5 / 21, "null_mean": 0.0,
           "null_q95": 0.01, "ppl_ratio_median": 1.5, "distinct2_steered_median": 0.9, "robust_mean_delta": 0.1,
           "significant": False}
    rows = [{**row, "key": f"1_{i}_0", "neuron": i} for i in range(5)]  # K = 5 candidates
    (tmp_path / "screen.json").write_text(json.dumps({"candidates": [{"layer": 1, "neuron": 0, "pole": 0, "label": "x"}]}))
    (tmp_path / "replication_fresh.json").write_text(json.dumps({"R": 20, "results": rows}))
    made = reporting.write_tables(tmp_path, tmp_path / "tables")
    text = (tmp_path / "tables" / "replication_fresh.md").read_text(encoding="utf-8")
    assert [p.name for p in made] == ["replication_fresh.md"]
    assert "R = 20" in text and "0.238" in text and "by construction" in text


# --- README generated blocks (loopneuron.headline + reporting.readme_blocks / sync_readme) ---------------------------
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

from loopneuron import headline  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "results" / "Ouro-1.4B"  # committed results of the finished run


def test_sync_readme_replaces_only_marked_blocks(tmp_path):
    """Text outside the markers stays byte-identical; a second sync with the same body changes nothing."""
    p = tmp_path / "README.md"
    p.write_text("intro\n<!-- BEGIN GENERATED: a -->\nold\n<!-- END GENERATED: a -->\noutro $1 \1\n", encoding="utf-8")
    assert reporting.sync_readme(p, {"a": "new | $1 \1"})
    assert p.read_text(encoding="utf-8") == ("intro\n<!-- BEGIN GENERATED: a -->\nnew | $1 \1\n"
                                            "<!-- END GENERATED: a -->\noutro $1 \1\n")
    assert not reporting.sync_readme(p, {"a": "new | $1 \1"})


def test_sync_readme_fills_empty_block(tmp_path):
    p = tmp_path / "README.md"
    p.write_text("a\n<!-- BEGIN GENERATED: x -->\n<!-- END GENERATED: x -->\nb\n", encoding="utf-8")
    assert reporting.sync_readme(p, {"x": "body"})
    assert p.read_text(encoding="utf-8") == "a\n<!-- BEGIN GENERATED: x -->\nbody\n<!-- END GENERATED: x -->\nb\n"


def test_sync_readme_raises_on_missing_marker(tmp_path):
    p = tmp_path / "README.md"
    p.write_text("no markers here\n", encoding="utf-8")
    with pytest.raises(KeyError):
        reporting.sync_readme(p, {"scores": "x"})


def test_upper_bound_rounds_up():
    """'p ≤ x' must stay true: two significant digits rounded up, never down."""
    assert reporting._le(1.076e-15) == "1.1e-15" and reporting._le(2.0008e-16) == "2.1e-16"
    assert reporting._le(0.0416) == "0.042" and reporting._le(2.0e-16) == "2.0e-16"


def test_headline_matches_confirm_json():
    """Ranges in the README come straight from confirm.json; null rank and z use the stored null statistics."""
    h = headline.load(RES)
    conf = json.loads((RES / "confirm.json").read_text(encoding="utf-8"))["results"]
    assert h["study"]["n_significant"] == sum(r["significant"] for r in conf)
    assert h["ranges"]["dC"] == (min(r["mean_delta"] for r in conf), max(r["mean_delta"] for r in conf))
    for n, r in zip(h["neurons"], conf):
        nm = np.array(r["null_means"])
        assert n["beats"] == int((nm < r["null_stat_candidate"]).sum())
        assert np.isclose(n["z"], (r["null_stat_candidate"] - nm.mean()) / nm.std())


def test_readme_blocks_have_every_row():
    h = headline.load(RES)
    blocks = reporting.readme_blocks(RES, h)
    T = len(h["neurons"][0]["loop"])
    assert blocks["scores"].count("\n| ") == 14 + T  # 14 fixed conditions + one row per single-loop clamp
    assert "**method**" in blocks["scores"] and "random control" in blocks["scores"]
    header = blocks["comparison"].splitlines()[0]
    assert header.count("|") == len(h["neurons"]) + len(h["exploratory"]) + 2
    assert blocks["examples"].count("clamped (") == 2 * len(h["neurons"])  # base model + Thinking replication
    assert blocks["runs"].count(chr(10) + "| ") == 15 and "**confirmatory**" in blocks["runs"]


def test_examples_block_loop_numbers_are_within_T():
    """featured_neurons.jsonl stores loops 1..T; the examples table must print them unchanged (no second +1)."""
    import re as _re

    h = headline.load(RES)
    T = len(h["neurons"][0]["loop"])
    rows = [r for r in reporting.readme_blocks(RES, h)["examples"].splitlines() if _re.search(r"\| \d+\.\d\d \| \d+ \|$", r)]
    assert rows and all(1 <= int(r.rsplit("|", 2)[1]) <= T for r in rows)
