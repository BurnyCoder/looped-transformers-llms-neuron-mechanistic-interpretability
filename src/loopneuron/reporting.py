"""Markdown tables rendered directly from results/<model>/*.json (no hand-copied numbers in these tables).

Global context: `run_pipeline.py --phase report` (or the model-free `python -m loopneuron.render`) writes
reports/tables/*.md and fills the generated blocks of README.md (`readme_blocks` + `sync_readme`). The narrative
reports link to these tables and copy selected numbers from them or from the results JSON, so every reported number
can be traced to a file.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

from loopneuron import stats


def _f(x, nd=3):
    """Fixed-decimal number, or 'n/a' for None/NaN/inf."""
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def confirm_table(conf: dict, labels: dict[str, str]) -> str:
    """Markdown table of the confirmatory (or replication) results, one row per candidate."""
    rows =["| neuron (layer, index, pole) | alpha | concept (Qwen3.5 label, shortened) | mean Delta C [95% CI] | d_z | rank-biserial | "
            "p Wilcoxon (Holm) | p random-neuron null (Holm) | null mean / q95 | PPL ratio | steered distinct-2 | MiniLM Delta C | decision |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in conf["results"]:
        lab = labels.get(r["key"], "")[:90]
        rows.append(
            f'| L{r["layer"]} N{r["neuron"]} {"+" if r["pole"] == 0 else "-"} | {r["alpha"]} | {lab} | '
            f'{_f(r["mean_delta"])} [{_f(r["ci95"][0])}, {_f(r["ci95"][1])}] | {_f(r["dz"], 2)} | {_f(r["rank_biserial"], 2)} | '
            f'{r["p_wilcoxon"]:.1e} ({r["p_wilcoxon_holm"]:.1e}) | {r["p_null"]:.4f} ({r["p_null_holm"]:.4f}) | '
            f'{_f(r["null_mean"])} / {_f(r["null_q95"])} | {_f(r["ppl_ratio_median"], 2)} | {_f(r["distinct2_steered_median"], 2)} | '
            f'{_f(r["robust_mean_delta"])} | {"**significant**" if r["significant"] else "not significant"} |')
    return "\n".join(rows)


def dose_table(dose: dict) -> str:
    """Markdown dose-response table plus the measured saturation scale."""
    rows =["| alpha | clamp value | mean Delta C [95% CI] | p Wilcoxon | PPL ratio |", "|---|---|---|---|---|"]
    for r in dose["rows"]:
        rows.append(f'| {r["alpha"]} | {_f(r["clamp"], 2)} | {_f(r["mean_dC"])} [{_f(r["ci95"][0])}, {_f(r["ci95"][1])}] | '
                    f'{r["p_wilcoxon"]:.1e} | {_f(r["ppl_ratio_median"], 2)} |')
    sat = dose["saturation"]
    rows.append(f'\nSaturation scale c* per loop (median ||W_down a|| / ||w_i||): {[round(x, 2) for x in sat["c_star_by_loop"]]}; '
                f'neuron max |a| = {dose["max_act"]:.2f}, so c*/max = {np.median(sat["c_star_by_loop"]) / dose["max_act"]:.2f}.')
    return "\n".join(rows)


def locus_table(ll: dict, key: str = "loops") -> str:
    """Markdown table for loop-locus (key='loops') or T-sweep (key='T') rows."""
    rows =[f"| {key} | mean Delta C [95% CI] | p Wilcoxon | next-token KL | final-state displacement | PPL ratio |",
            "|---|---|---|---|---|---|"]
    for r in ll["rows"]:
        rows.append(f'| {r[key]} | {_f(r["mean_dC"])} [{_f(r["ci95"][0])}, {_f(r["ci95"][1])}] | {r["p_wilcoxon"]:.1e} | '
                    f'{_f(r["kl"])} | {_f(r["displacement"])} | {_f(r["ppl_ratio_median"], 2)} |')
    return "\n".join(rows)


def ablation_line(ab: dict) -> str:
    """One-sentence summary of the zero-ablation necessity test."""
    null = np.array(ab["null"])
    return (f'Zero-ablation on {ab["n_contexts"]} held-out top contexts: next-token NLL change {ab["nll_increase"]:+.4f} nats vs '
            f'random same-layer ablations mean {null.mean():.4f} (95th pct {np.quantile(null, 0.95):.4f}); empirical p = {ab["p_null"]:.4f}.')


def audit_tests(audit: list, T: int = 4) -> dict:
    """Paired two-sided Wilcoxon tests on audit.json balanced accuracies (unparsable scores, None/NaN, are dropped).

    same_minus_cross: each explanation (loop 1 and loop T) scored on its own loop minus on the other loop (H4).
    same_last_minus_shuffled: loop-T explanation minus another neuron's explanation, both on loop-T contexts (chance control).
    """
    ba = lambda d: np.nan if d.get("balanced_acc") is None else float(d["balanced_acc"])
    last = str(T - 1)  # JSON keys of the per-loop dicts are strings ("0", "3")
    diffs = {"same_minus_cross": [ba(r["same_loop"][t]) - ba(r["cross_loop"][t]) for r in audit for t in ("0", last)],
             "same_last_minus_shuffled": [ba(r["same_loop"][last]) - ba(r["shuffled"]) for r in audit]}
    out = {}
    for name, d in diffs.items():
        d = np.array(d)[np.isfinite(d)]  # a NaN on either side makes the pair unusable
        out[name] = {"mean": float(d.mean()), "n": int(len(d)), "p_two_sided": stats.wilcoxon_two_sided(d)}
    return out


def judge_holm(judge: dict) -> dict:
    """Holm-adjusted one-sided judge concept p-values across the candidate family (llm_judge.json stores raw p)."""
    return dict(zip(judge, stats.holm([v["p_concept"] for v in judge.values()]).tolist()))


def audit_judge_table(audit: list, judge: dict) -> str:
    """Markdown summary of the audit Wilcoxon tests and the Holm-adjusted LLM-judge concept p-values."""
    rows = ["| audit comparison (balanced accuracy) | mean paired difference | n pairs | p (two-sided Wilcoxon) |", "|---|---|---|---|"]
    rows += [f'| {k} | {v["mean"]:+.3f} | {v["n"]} | {v["p_two_sided"]:.2g} |' for k, v in audit_tests(audit).items()]
    rows += ["", "| neuron | judge concept unsteered -> steered | p (one-sided Wilcoxon) | p (Holm) |", "|---|---|---|---|"]
    rows += [f'| {k} | {_f(judge[k]["concept_unsteered"], 2)} -> {_f(judge[k]["concept_steered"], 2)} | '
             f'{judge[k]["p_concept"]:.2g} | {p:.2g} |' for k, p in judge_holm(judge).items()]
    return "\n".join(rows)


def write_tables(res_dir: Path, out_dir: Path) -> list[Path]:
    """Render every table whose results file exists into out_dir (reports/tables/); returns written paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rd = lambda n: json.loads((res_dir / n).read_text(encoding="utf-8"))
    made = []
    labels = {f'{c["layer"]}_{c["neuron"]}_{c["pole"]}': c.get("label", "") for c in rd("screen.json")["candidates"]}
    if (res_dir / "confirm.json").exists():
        p = out_dir / "confirm.md"
        p.write_text(confirm_table(rd("confirm.json"), labels) + "\n", encoding="utf-8")
        made.append(p)
    if (res_dir / "followups.json").exists():
        fu = rd("followups.json")
        if "specificity" in fu:
            sp = fu["specificity"]
            M = np.array(sp["matrix"])
            hdr = "| steered (rows) / scored (columns) | " + " | ".join(sp["keys"]) + " |\n|---|" + "---|" * len(sp["keys"])
            body = "\n".join(f"| {k} | " + " | ".join(f"{v:.3f}" for v in row) + " |" for k, row in zip(sp["keys"], M))
            p = out_dir / "specificity.md"
            p.write_text(hdr + "\n" + body + "\n", encoding="utf-8")
            made.append(p)
        for key, f in fu.items():
            if key == "specificity" or "dose" not in f:
                continue
            p = out_dir / f"followups_{key}.md"
            p.write_text(f"### Dose-response\n{dose_table(f['dose'])}\n\n### Loop locus\n{locus_table(f['loop_locus'])}\n\n"
                         f"### Test-time loops\n{locus_table(f['t_sweep'], 'T')}\n\n### Ablation\n{ablation_line(f['ablation'])}\n",
                         encoding="utf-8")
            made.append(p)
    for name in ("replication", "replication_fresh"):  # Thinking checkpoint: confirm prompts, then fresh reserve prompts
        if not (res_dir / f"{name}.json").exists():
            continue
        rep = rd(f"{name}.json")
        floor = len(rep["results"]) / (rep["R"] + 1)  # smallest Holm-adjusted null p = K / (R + 1)
        note = (f"\n\nThe decision column applies the confirmatory rule. With R = {rep['R']} random neurons and K = "
                f"{len(rep['results'])}, the smallest attainable Holm-adjusted null p is {floor:.3f}"
                + (", so it reads 'not significant' by construction; the replication criterion is in "
                   "reports/06_replication.md." if floor >= 0.05 else "."))
        if "correspondence" in rep:  # only the first replication run checks weights and maxima
            note += ("\n\nWeight correspondence: " + json.dumps(rep["correspondence"]) + "\n\nMax activation base vs Thinking: "
                     + json.dumps({"base": rep["base_max_act"], "thinking": rep["thinking_max_act"]}))
        p = out_dir / f"{name}.md"
        p.write_text(confirm_table(rep, labels) + note + "\n", encoding="utf-8")
        made.append(p)
    if (res_dir / "audit.json").exists() and (res_dir / "llm_judge.json").exists():
        p = out_dir / "audit_judge.md"
        p.write_text(audit_judge_table(rd("audit.json"), rd("llm_judge.json")) + "\n", encoding="utf-8")
        made.append(p)
    return made


# ---------------------------------------------------------------------------------------------------------------------
# README generated blocks. Input: the dict from loopneuron.headline.load. Output: markdown strings that sync_readme
# writes between <!-- BEGIN GENERATED: name --> and <!-- END GENERATED: name --> markers in README.md.
# ---------------------------------------------------------------------------------------------------------------------

def _num(v: float, nd: int = 3) -> str:
    """Fixed decimals with a typographic minus; rounding first avoids '−0.000' for tiny negatives."""
    return f"{round(v, nd) + 0.0:.{nd}f}".replace("-", "−")


def _rng(r: tuple, nd: int = 3) -> str:
    """(lo, hi) -> 'lo–hi' (or 'lo to hi' when lo is negative, so the dash is not read as a minus)."""
    lo, hi = _num(r[0], nd), _num(r[1], nd)
    return lo if lo == hi else f"{lo} to {hi}" if lo.startswith("−") else f"{lo}–{hi}"


def _le(p: float) -> str:
    """Upper bound for 'p ≤ x' with 2 significant digits, rounded UP so the bound stays true (2.12e-16 -> 2.2e-16)."""
    e = math.floor(math.log10(p))
    m = math.ceil(round(p / 10 ** (e - 1), 6)) / 10  # mantissa in [1, 10] with one decimal, rounded up
    if m >= 10:
        m, e = m / 10, e + 1
    return f"{m:.1f}e{e}" if e < -3 else f"{m * 10 ** e:.{max(1 - e, 0)}f}"


def _count(h: dict, f, ref: str = "all_fu") -> str:
    """'lower than the method for n/K neurons', comparing field f (callable on a neuron row) with the method field."""
    ns = h["neurons"]
    return f"lower than the method for {sum(f(n) < n[ref] for n in ns)}/{len(ns)} neurons"


def headline_md(h: dict) -> str:
    """The main-result bullets of the README Highlights section."""
    s, r, ns = h["study"], h["ranges"], h["neurons"]
    floor = s["K"] / (s["R"] + 1)  # smallest Holm-adjusted permutation p with K candidates and R random neurons
    at_floor = np.isclose(r["p_null_holm"][1], floor)
    who = f"All **{s['n_significant']} of {s['K']}**" if s["n_significant"] == s["K"] else f"**{s['n_significant']} of {s['K']}**"
    return "\n".join([
        f"**Main result (pre-registered, positive).** {who} pre-registered neurons steer Ouro-1.4B's text toward their "
        "concept with statistical significance. For each neuron:",
        f"- clamping that single neuron at all {len(ns[0]['loop'])} loops raises the concept score of {s['n_tokens']}-token "
        f"continuations on {s['n_prompts']} held-out prompts (mean ΔC {_rng(r['dC'], 2)}, d_z {_rng(r['dz'], 2)});",
        f"- Holm-adjusted Wilcoxon p ≤ {_le(r['p_wil_holm'][1])};",
        f"- it beats {r['beats'][0]}–{r['beats'][1]} of {s['R']} random neurons from the same layer clamped the same way "
        f"(Holm-adjusted permutation p = {r['p_null_holm'][1]:.4f}"
        + (", the smallest attainable value" if at_floor else "")
        + f"; {r['z'][0]:.0f}–{r['z'][1]:.0f} SD above the null mean);",
        f"- it passes the fluency guards (perplexity ratio {_rng(r['ppl'], 2)}, distinct-2 ≥ {r['d2'][0]:.2f}).",
        "",
        "The five neurons and their concepts:" if len(ns) == 5 else "The neurons and their concepts:",
        *[f"- {n['unit']}: {n['name']}" for n in ns],
    ])


def scores_md(h: dict) -> str:
    """Eval-score table: the method against the baseline, controls, ablations, robustness checks and replication."""
    s, r, ns, K = h["study"], h["ranges"], h["neurons"], len(h["neurons"])
    T = len(ns[0]["loop"])
    fu = f"{s['n_followup']} × 1"  # follow-up prompt set: the first 60 confirm prompts, one sample
    rows = [
        ("No intervention (unsteered)", "baseline", f"{s['n_prompts']} × {s['k']}", "0 (the reference; ΔC is measured "
         "against it with paired seeds)", "perplexity ratio 1 by definition", "–"),
        (f"**One neuron clamped at all {T} loops (the method)**", "**method**", f"{s['n_prompts']} × {s['k']}",
         f"**{_rng(r['dC'])}**", f"Holm Wilcoxon p ≤ {_le(r['p_wil_holm'][1])}; perplexity ratio {_rng(r['ppl'], 2)}; "
         f"distinct-2 {_rng(r['d2'], 2)}", "–"),
        ("Random neuron from the same layer, same α", "random control",
         f"{s['n_null_prompts']} × 1, R = {s['R']} per neuron", f"{_rng(r['null_mean'])} (null mean; 95th percentile "
         f"{_rng(r['null_q95'])})", "–", f"the method beats {r['beats'][0]}–{r['beats'][1]} of {s['R']} "
         f"(z {r['z'][0]:.1f}–{r['z'][1]:.1f})"),
        ("Same neuron, opposite sign (α = −1)", "control", fu, _rng(r["opp1"]), "–", _count(h, lambda n: n["opp1"])),
        ("Same neuron, opposite sign (α = −4)", "control", fu, _rng(r["opp4"]), "–", _count(h, lambda n: n["opp4"])),
        ("Same neuron held at 0 (α = 0)", "control", fu, _rng(r["zero"]), "–", _count(h, lambda n: n["zero"])),
        (f"Method on the follow-up prompts (all {T} loops)", "method (follow-up set)", fu, _rng(r["all_fu"]),
         "reference for the follow-up rows", "–"),
        *[(f"Clamp at loop {t} only", "ablation (loop locus)", fu,
           _rng((min(n["loop"][t - 1] for n in ns), max(n["loop"][t - 1] for n in ns))), "–",
           _count(h, lambda n, t=t: n["loop"][t - 1])) for t in range(1, T + 1)],
        (f"All loops clamped, model run with T = 1 loop instead of {T}", "ablation (test-time loops)", fu,
         _rng(r["T1"]), f"{100 * r['T1_share'][0]:.0f}–{100 * r['T1_share'][1]:.0f}% of the T = {T} effect",
         _count(h, lambda n: n["T1"])),
        ("Neuron zeroed on its own top contexts (necessity)", "ablation", f"{ns[0]['abl_n']} contexts, "
         f"R = {ns[0]['abl_R']}", "– (next-token loss, not ΔC)",
         f"loss rises more than for random neurons (p < 0.05, unadjusted) for {sum(n['abl_p'] < 0.05 for n in ns)}/{K}", "–"),
        ("Second embedder (all-MiniLM-L6-v2)", "robustness", f"{s['n_prompts']} × {s['k']}", _rng(r["minilm"]), "–", "–"),
        (f"{len(s['seed_sets'])} new seed sets", "robustness", f"{s['n_prompts']} × 1 each", _rng(r["seeds"]),
         f"Wilcoxon p ≤ {_le(max(n['seeds_p'] for n in ns))}", "–"),
        ("Blind LLM judge (local Qwen3.5-9B), concept rating 0–2", "secondary metric", f"{s['n_judge']} × 1",
         f"– (rating {_rng(r['judge_c0'], 2)} → {_rng(r['judge_c1'], 2)})",
         f"fluency 0–2: {ns[0]['judge_f'][0]:.2f} → {_rng(r['judge_f1'], 2)}; Holm p ≤ {_le(r['judge_p_holm'][1])}", "–"),
        ("Ouro-1.4B-Thinking, same neurons, confirm prompts", "replication", f"{s['n_prompts']} × {s['k']}, "
         f"R = {s['R_repl']}", _rng(r["think"]), f"Holm Wilcoxon p ≤ {_le(r['think_p'][1])}",
         f"beats {r['think_beats'][0]}/{s['R_repl']} random neurons"),
        ("Ouro-1.4B-Thinking, same neurons, fresh reserve prompts", "replication", f"{s['n_prompts']} × {s['k']}, "
         f"R = {s['R_repl']}", _rng(r["think_fresh"]), f"Holm Wilcoxon p ≤ {_le(r['think_fresh_p'][1])}",
         f"beats {r['think_fresh_beats'][0]}/{s['R_repl']} random neurons"),
    ]
    head = (f"| condition | role | prompts × samples | mean ΔC, range over the {K} neurons | other metrics | "
            "compared with the method |\n|---|---|---|---|---|---|")
    return head + "\n" + "\n".join("| " + " | ".join(row) + " |" for row in rows)


def comparison_md(h: dict) -> str:
    """Matrix of mean ΔC: conditions (rows) × neurons (columns), confirmatory neurons plus the exploratory unit."""
    cols = h["neurons"] + h["exploratory"]
    T = len(cols[0]["loop"])
    get = lambda f: [n.get(f) for n in cols]
    rows = [(f"**method, all {T} loops** (confirm set)", get("dC")), ("random same-layer neuron (null mean)", get("null_mean")),
            ("method, all loops (follow-up set)", get("all_fu")),
            *[(f"loop {t} only", [n["loop"][t - 1] for n in cols]) for t in range(1, T + 1)],
            ("T = 1 loop", get("T1")), ("opposite sign, α = −1", get("opp1")), ("opposite sign, α = −4", get("opp4")),
            ("held at 0, α = 0", get("zero")), ("MiniLM embedder", get("minilm")),
            ("Ouro-1.4B-Thinking, confirm prompts", get("think")), ("Ouro-1.4B-Thinking, fresh prompts", get("think_fresh"))]
    fmt = lambda v: "–" if v is None else _num(v)
    head = "| condition | " + " | ".join(f"{n['unit']} {n['name']}" for n in cols) + " |\n|---|" + "---|" * len(cols)
    return head + "\n" + "\n".join(f"| {name} | " + " | ".join(fmt(v) for v in vals) + " |" for name, vals in rows)


def _cell(text: str, n: int | None = None) -> str:
    """Text safe inside a markdown table cell: newlines shown as ⏎, pipes escaped, peak marks <<x>> made bold."""
    t = text.replace("|", "\\|").replace("\r", "").replace("\n", " ⏎ ").strip()
    # keep the peak token's leading space outside the bold marks, so "the<< vowels>>" -> "the **vowels**"
    t = re.sub(r"<<(\s*)(.*?)(\s*)>>", lambda m: f"{m.group(1)}**{m.group(2) or '␣'}**{m.group(3)}", t)
    return t if n is None or len(t) <= n else t[:n].rstrip() + "…"


def _examples(path: Path) -> dict[str, list[dict]]:
    """confirm/replication examples JSONL -> {neuron key: [examples in saved prompt order]}."""
    out: dict[str, list[dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        out.setdefault(e["key"], []).append(e)
    return out


def examples_md(res_dir: Path, h: dict, idx: int = 1) -> str:
    """Saved prompt `idx` (0-based) for every neuron: unsteered vs steered, plus each neuron's top atlas context."""
    from loopneuron.headline import unit

    base, think = _examples(res_dir / "confirm_examples.jsonl"), _examples(res_dir / "replication_examples.jsonl")
    top = {}
    for line in (res_dir / "featured_neurons.jsonl").read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        top.setdefault(e["key"], e)  # featured_jsonl writes contexts in descending activation: first = top context
    ns = h["neurons"]
    ex0 = base[ns[0]["key"]][idx]
    out = [f"Prompt: **\"{_cell(ex0['prompt'])}\"** (saved confirm prompt {idx + 1}, sample 0, the same prompt and seed "
           "in every row; Ouro-1.4B; 48 new tokens; ⏎ = newline).", "",
           "| condition | continuation |", "|---|---|", f"| unsteered | {_cell(ex0['unsteered'])} |"]
    out += [f"| {n['unit']} clamped ({n['name']}, α = {n['alpha']:g}) | {_cell(base[n['key']][idx]['steered'])} |"
            for n in ns]
    out += ["", "What each neuron fires on, as a reference for what its steered text should drift toward (its top "
            "atlas context; the peak token is in bold):", "", "| neuron | top atlas context | activation | loop |",
            "|---|---|---|---|"]
    out += [f"| {n['unit']} {n['name']} | {_cell(top[n['key']]['text'])} | {top[n['key']]['activation']:.2f} | "
            f"{top[n['key']]['loop']} |" for n in ns if n["key"] in top]  # featured_neurons.jsonl stores loops 1..T
    t0 = think[ns[0]["key"]][idx]
    out += ["", "<details><summary>Same prompt on Ouro-1.4B-Thinking (replication run, seed + 2000, so the unsteered "
            "text differs)</summary>", "", "| condition | continuation |", "|---|---|",
            f"| unsteered | {_cell(t0['unsteered'])} |"]
    out += [f"| {unit(n['key'])} clamped ({n['name']}) | {_cell(think[n['key']][idx]['steered'])} |" for n in ns]
    out += ["", "</details>"]
    return "\n".join(out)


def runs_md(res_dir: Path, h: dict) -> str:
    """Run matrix: every inference/evaluation run of the study (no model is trained). Sizes and seeds are read from the
    results metadata; seed offsets written as "+ n" are the constants in run_pipeline.py (the screen seed is the .env
    SEED, which prereg.py stores in candidates.json as SEED + 1000)."""
    rd = lambda n: json.loads((res_dir / n).read_text(encoding="utf-8"))
    pre, conf, scr, fu = rd("candidates.json"), rd("confirm.json"), rd("screen.json"), rd("followups.json")
    rep, fresh, ex = rd("replication.json"), rd("replication_fresh.json"), rd("extras.json")
    s0, s, n0 = pre["seed"], h["study"], h["neurons"][0]
    f0 = fu[n0["key"]]
    alphas = ", ".join(f"{a:g}" for a in [r["alpha"] for r in f0["dose"]["rows"]])
    Ts = [r["T"] for r in f0["t_sweep"]["rows"]]
    base, think = pre["model"].split("/")[-1], rep["model"].split("/")[-1]
    pk = lambda d: f"{d['n_prompts']} × {d['k']} × {d['n_tokens']}"
    fu_p = f"{s['n_followup']} confirm × 1 × {conf['n_tokens']}"
    rows = [
        ("1", "setup_check", base, f"none; loss at T = 1…{len(rd('setup_check.json')['loss_by_T'])} loops", "held-out atlas-stream chunks",
         "–", "–", "setup_check.json", "sanity check"),
        ("2", "build_atlas, audit", base, "none; read every neuron at every loop", "8M atlas tokens (ATLAS_TOKENS)", "–", "–",
         "atlas.pt (Hugging Face), loop_structure.json, cross_loop_corr.npz", "descriptive"),
        ("3", "screen_candidates", base, f"clamp α ∈ {{1, 2, 4}} × max\\|a\\|, all loops, {len(scr['steered'])} most coherent of "
         f"{len(scr['pool'])} poles", "25 discovery × 1 × 32", "unsteered", str(s0 - 1000), "screen.json",
         "selection (discovery prompts)"),
        ("4", "validate_candidates", base, f"top {len(scr['validation'])} units at their screen α",
         f"{scr['validation'][0]['n']} other discovery × 1 × {conf['n_tokens']}", "unsteered; fluency and degeneracy guards",
         f"{s0 - 1000} + 1", "screen.json", "selection (discovery prompts)"),
        ("5", "confirm_steering", base, f"clamp the K = {pre['K']} units at all {pre['T']} loops (pre-registered α)",
         f"{pk(conf)} (confirm)", f"unsteered (paired seeds); R = {conf['R']} random same-layer neurons on "
         f"{conf['n_null_prompts']} × 1", str(conf["seed"]), "confirm.json, confirm_examples.jsonl", "**confirmatory**"),
        ("6", "followups: specificity", base, "steer neuron i, score concept j", fu_p, "off-diagonal concepts", f"{s0} + 400",
         "followups.json", "post hoc"),
        ("7", "followups: dose, loop locus, T sweep", base, f"α ∈ {{{alphas}}}; single loop t = 1…{pre['T']}; "
         f"T = {Ts[0]}…{Ts[-1]}", fu_p, "all-loop clamp at T = 4 on the same prompts", f"{s0} + 500", "followups.json",
         "pre-registered secondary (T sweep post hoc)"),
        ("8", "followups: necessity", base, "zero the neuron on its own top contexts", f"{n0['abl_n']} contexts",
         f"R = {n0['abl_R']} random same-layer ablations", f"{s0} + 500", "followups.json", "pre-registered secondary"),
        ("9", "llm_judge", f"{base} texts, Qwen3.5-9B judge", "method vs unsteered, blind 0–2 ratings",
         f"{s['n_judge']} confirm × 1 × {conf['n_tokens']}", "unsteered texts", str(s0), "llm_judge.json, llm_judge_texts.json",
         "pre-registered secondary"),
        ("10", "audit", f"{base} atlas, Qwen3.5-9B explainer", "explain at loop 1 and 4, detect at same / other loop",
         f"{s['audit_n']} neurons", "shuffled explanation", str(s0 - 1000), "audit.json", "H4 (pre-registered)"),
        ("11", "extras: seed sets", base, "method", f"{conf['n_prompts']} confirm × 1 × {conf['n_tokens']} per seed set",
         "unsteered", ", ".join(map(str, ex["seed_sets"])), "extras.json", "post hoc robustness"),
        ("12", "extras: α = 0", base, "neuron held at 0 at all loops", fu_p, "unsteered", f"{s0} + 500", "extras.json",
         "post hoc control"),
        ("13", "extras: keyword log-mass, self-repair", base, "teacher-forced keyword probability on the seed-set texts; "
         "residual displacement left at the output after a single-loop clamp", f"{conf['n_prompts']} / {s['n_followup']} "
         "confirm prompts, no sampling", "unsteered", "–", "extras.json", "post hoc"),
        ("14", "replicate", think, "same neuron indices, base clamp values and concept directions", f"{pk(rep)} (confirm)",
         f"R = {rep['R']} random neurons on {rep['n_null_prompts']} × 1", str(rep["seed"]),
         "replication.json, replication_examples.jsonl", "replication"),
        ("15", "replicate_fresh", think, "same as run 14", f"{pk(fresh)} (unused reserve split)",
         f"R = {fresh['R']} random neurons on {fresh['n_null_prompts']} × 1", str(fresh["seed"]),
         "replication_fresh.json, replication_fresh_examples.jsonl", "replication"),
    ]
    head = ["#", "phase", "model", "intervention", "prompts × samples × new tokens", "compared against", "seed",
            "output (results/Ouro-1.4B/)", "status"]
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows])


def readme_blocks(res_dir: Path, h: dict) -> dict[str, str]:
    """All generated README blocks, keyed by marker name."""
    return {"headline": headline_md(h), "scores": scores_md(h), "comparison": comparison_md(h),
            "examples": examples_md(res_dir, h), "runs": runs_md(res_dir, h)}


def sync_readme(path: Path, blocks: dict[str, str]) -> bool:
    """Replace the body of each <!-- BEGIN GENERATED: name --> … <!-- END GENERATED: name --> block; returns whether
    the file changed. Raises KeyError if a block's markers are missing, so a renamed marker cannot be skipped silently."""
    old = path.read_text(encoding="utf-8")
    text = old
    for name, body in blocks.items():
        # the body between the markers is optional, so a freshly added empty block is filled too
        pat = re.compile(rf"(<!-- BEGIN GENERATED: {re.escape(name)} -->\n)(?:.*?\n)?(<!-- END GENERATED: {re.escape(name)} -->)",
                         re.S)
        if not pat.search(text):
            raise KeyError(f"{path.name} has no generated block '{name}'")
        text = pat.sub(lambda m: m.group(1) + body.strip("\n") + "\n" + m.group(2), text)  # lambda: body is no template
    if text != old:
        path.write_text(text, encoding="utf-8")
    return text != old
