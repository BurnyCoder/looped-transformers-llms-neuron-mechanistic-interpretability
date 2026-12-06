"""Derived headline numbers shared by the README blocks, the X card, the poster and the website.

Local: `load(res_dir)` reads results/<model>/*.json (and cross_loop_corr.npz) and returns one dict:
- `neurons`: one row per confirmatory neuron (confirm.json order) with every number shown anywhere in the README,
  website or summary images (effect, CI, tests, null rank, controls, ablations, judge, replication);
- `exploratory`: the same follow-up fields for the pre-registered exploratory unit (no confirmatory test);
- `ranges`: (min, max) over the confirmatory neurons for the fields quoted as ranges;
- `study`: study-level numbers (loop structure, audit, specificity, replication weights, protocol sizes).
Nothing here is typed by hand except SHORT_NAMES: concept names copied from the "concept (top contexts)" column of
reports/03_confirmatory_test.md. They are text, not numbers.
Global context: render.py calls `load` once and passes the dict to reporting.readme_blocks, plots, posters and site,
so a number that appears in several places is computed in exactly one place.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from loopneuron import reporting

# Concept names for display (reports/03_confirmatory_test.md, "concept (top contexts)"; exploratory unit: candidates.json)
SHORT_NAMES = {"18_3066_1": "phonetics and letters", "13_1680_0": "non-duality", "4_2104_0": "pedagogy",
               "6_3344_1": 'forum "accepted answer"', "18_1735_1": "electron orbitals",
               "19_3901_1": "if-statements (exploratory)"}
# Protocol sizes that the results JSON does not store; they are the constants in run_pipeline.followups / llm_judge
FOLLOWUP_PROMPTS, JUDGE_PROMPTS = 60, 50


def unit(key: str) -> str:
    """'18_3066_1' -> 'L18 N3066−' (layer, neuron index, pole sign; pole 0 = positive, 1 = negative)."""
    layer, neuron, pole = key.split("_")
    return f"L{layer} N{neuron}{'+' if pole == '0' else '−'}"


def _followup(f: dict, T: int) -> dict:
    """Loop locus, test-time loops, dose and ablation fields of one followups.json entry (60 prompts, 1 sample)."""
    ll = {str(r["loops"]): r for r in f["loop_locus"]["rows"]}  # keys 'all', '1'..'4' (JSON stores ints for loops)
    ts = {r["T"]: r for r in f["t_sweep"]["rows"]}
    dose = {r["alpha"]: r for r in f["dose"]["rows"]}
    return {"all_fu": ll["all"]["mean_dC"], "all_fu_ci": ll["all"]["ci95"],
            "loop": [ll[str(t)]["mean_dC"] for t in range(1, T + 1)],  # clamp at loop t only, t = 1..T
            "loop_ci": [ll[str(t)]["ci95"] for t in range(1, T + 1)],
            "last_loop_share": ll[str(T)]["mean_dC"] / ll["all"]["mean_dC"],  # loop-T-only effect / all-loop effect
            "T1": ts[1]["mean_dC"], "T1_share": ts[1]["mean_dC"] / ts[T]["mean_dC"],  # 1 loop vs the trained T loops
            "opp1": dose[-1.0]["mean_dC"], "opp4": dose[-4.0]["mean_dC"],  # opposite-sign clamps (alpha = -1, -4)
            "abl_p": f["ablation"]["p_null"], "abl_nll": f["ablation"]["nll_increase"],
            "abl_n": f["ablation"]["n_contexts"], "abl_R": len(f["ablation"]["null"])}


def _neuron(r: dict, fu: dict, ex: dict, judge: dict, judge_holm: dict, reps: dict, T: int) -> dict:
    """One confirmatory neuron: confirm.json row plus its follow-up, extras, judge and replication numbers."""
    k = r["key"]
    nm = np.array(r["null_means"])  # 100 random same-layer neurons, same 50-prompt statistic as the candidate
    row = {"key": k, "unit": unit(k), "name": SHORT_NAMES.get(k, k), "alpha": r["alpha"], "dC": r["mean_delta"],
           "ci": r["ci95"], "dz": r["dz"], "p_wil_holm": r["p_wilcoxon_holm"], "p_null_holm": r["p_null_holm"],
           "beats": int((nm < r["null_stat_candidate"]).sum()), "R": len(nm),
           # z-margin uses the population SD of the null values, as in reports/03_confirmatory_test.md
           "z": float((r["null_stat_candidate"] - nm.mean()) / nm.std()),
           "null_mean": r["null_mean"], "null_q95": r["null_q95"], "ppl": r["ppl_ratio_median"],
           "d2": r["distinct2_steered_median"], "minilm": r["robust_mean_delta"], "significant": r["significant"],
           "zero": ex["zero_clamp"][k]["mean"], "seeds": [s["mean"] for s in ex["seed_sensitivity"][k]],
           "seeds_p": max(s["p_wilcoxon"] for s in ex["seed_sensitivity"][k]),
           "kw_nats": ex["concept_tokens"][k]["mean"],  # teacher-forced keyword log-mass shift (nats)
           "repair": [x["ratio"] for x in ex["self_repair"][k]],
           "judge_c": (judge[k]["concept_unsteered"], judge[k]["concept_steered"]), "judge_p_holm": judge_holm[k],
           "judge_f": (judge[k]["fluency_unsteered"], judge[k]["fluency_steered"])}
    for name, rep in reps.items():  # Thinking checkpoint: 'think' (confirm prompts) and 'think_fresh' (reserve prompts)
        rr = {x["key"]: x for x in rep["results"]}[k]
        row[name] = rr["mean_delta"]
        row[name + "_p"] = rr["p_wilcoxon_holm"]
        row[name + "_beats"] = int((np.array(rr["null_means"]) < rr["null_stat_candidate"]).sum())
    return {**row, **_followup(fu[k], T)}


def load(res_dir: Path, T: int = 4) -> dict:
    """All derived numbers (see module docstring). Requires the full set of results files of a finished run."""
    rd = lambda n: json.loads((res_dir / n).read_text(encoding="utf-8"))
    conf, fu, ex, judge = rd("confirm.json"), rd("followups.json"), rd("extras.json"), rd("llm_judge.json")
    reps = {"think": rd("replication.json"), "think_fresh": rd("replication_fresh.json")}
    jh = reporting.judge_holm(judge)
    neurons = [_neuron(r, fu, ex, judge, jh, reps, T) for r in conf["results"]]
    expl = [{"key": e["key"], "unit": unit(e["key"]), "name": SHORT_NAMES.get(e["key"], e["key"]), "alpha": e["alpha"],
             **_followup(fu[e["key"]], T)} for e in rd("candidates.json").get("exploratory", []) if e["key"] in fu]
    fields = ["dC", "dz", "p_wil_holm", "p_null_holm", "beats", "z", "null_mean", "null_q95", "ppl", "d2", "minilm",
              "zero", "kw_nats", "all_fu", "T1", "T1_share", "opp1", "opp4", "think", "think_p", "think_fresh",
              "think_fresh_p", "think_beats", "think_fresh_beats", "judge_p_holm"]
    ranges = {f: (min(n[f] for n in neurons), max(n[f] for n in neurons)) for f in fields}
    ranges["loop_max"] = (min(max(n["loop"]) for n in neurons), max(max(n["loop"]) for n in neurons))
    ranges["seeds"] = (min(min(n["seeds"]) for n in neurons), max(max(n["seeds"]) for n in neurons))
    ranges["judge_c1"] = (min(n["judge_c"][1] for n in neurons), max(n["judge_c"][1] for n in neurons))
    ranges["judge_c0"] = (min(n["judge_c"][0] for n in neurons), max(n["judge_c"][0] for n in neurons))
    ranges["judge_f1"] = (min(n["judge_f"][1] for n in neurons), max(n["judge_f"][1] for n in neurons))
    # self-repair: kept share of a single-loop injection, loops 1..T-1 vs loop T (extras.self_repair)
    ranges["repair_early"] = (min(min(n["repair"][:-1]) for n in neurons), max(max(n["repair"][:-1]) for n in neurons))
    ranges["repair_last"] = (min(n["repair"][-1] for n in neurons), max(n["repair"][-1] for n in neurons))
    return {"neurons": neurons, "exploratory": expl, "ranges": ranges, "study": _study(res_dir, rd, conf, fu, ex, reps, T)}


def _study(res_dir: Path, rd, conf: dict, fu: dict, ex: dict, reps: dict, T: int) -> dict:
    """Study-level numbers: protocol sizes, loop structure, audit, specificity, replication weights, setup check."""
    ls, sp = rd("loop_structure.json"), fu["specificity"]
    corr = np.load(res_dir / "cross_loop_corr.npz")["corr"].astype(np.float32)  # [layer, neuron, loop, loop]
    M = np.array(sp["matrix"])  # rows: neuron steered, columns: concept direction scored
    own_ratio = [M[i, i] / np.delete(M[i], i).max() for i in range(len(M))]  # own concept / largest other concept
    audit = rd("audit.json")
    acc = lambda d: np.nan if d["balanced_acc"] is None else d["balanced_acc"]  # None = unparsable LLM score
    loops = ("0", str(T - 1))  # the audit explains each neuron at loop 1 and loop T (JSON keys are strings)
    same = np.array([acc(r["same_loop"][t]) for r in audit for t in loops], float)
    cross = np.array([acc(r["cross_loop"][t]) for r in audit for t in loops], float)
    shuffled = np.array([acc(r["shuffled"]) for r in audit], float)
    cos = reps["think"]["correspondence"]
    loss = rd("setup_check.json")["loss_by_T"]
    return {"n_prompts": conf["n_prompts"], "k": conf["k"], "n_tokens": conf["n_tokens"], "R": conf["R"],
            "n_null_prompts": conf["n_null_prompts"], "seed": conf["seed"], "K": len(conf["results"]),
            "n_significant": sum(r["significant"] for r in conf["results"]),
            "R_repl": reps["think"]["R"], "n_followup": FOLLOWUP_PROMPTS, "n_judge": JUDGE_PROMPTS,
            "peak_share": np.array(ls["loop_of_max_share"]).mean(0).tolist(),  # share of poles peaking at loop t
            "jaccard_first_last": (min(ls["jaccard_first_last"]), max(ls["jaccard_first_last"])),
            "corr_first_last": float(np.nanmedian(corr[:, :, 0, T - 1])),  # median over all neurons
            "corr_adjacent": [float(np.nanmedian(corr[:, :, t, t + 1])) for t in range(T - 1)],
            "corr_layer0": float(ls["corr_first_last_median"][0]),
            "audit": reporting.audit_tests(audit, T), "audit_same": float(np.nanmean(same)),
            "audit_cross": float(np.nanmean(cross)), "audit_shuffled": float(np.nanmean(shuffled)),
            "audit_n": len(audit), "spec_keys": sp["keys"], "spec_matrix": M.tolist(),
            "spec_own_ratio": (min(own_ratio), max(own_ratio)),
            "spec_own_is_max": all(int(np.argmax(row)) == i for i, row in enumerate(M)),
            # replicate.neuron_correspondence stores the [1%, 50%, 99%] quantiles of each neuron's worst weight cosine
            "cos_layer_q01": min(c["layer_min_cos_quantiles"][0] for c in cos),  # 1st percentile, worst layer
            "cos_neuron_min": min(min(v.values()) for c in cos for v in c["candidates"].values()),
            "loss_by_T": {int(t): v for t, v in loss.items()}, "seed_sets": ex["seed_sets"]}
