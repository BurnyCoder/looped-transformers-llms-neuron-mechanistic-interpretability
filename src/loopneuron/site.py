"""Interactive results website (docs/index.html, served by GitHub Pages) generated from results/*.json.

Local: `site_data` collects the numbers the page plots (per-neuron effects, null distributions, dose, loop locus,
T sweep, self-repair, examples, top contexts, specificity, loop structure, judge, audit, replication) plus
preformatted strings for the prose (`fmt`) and the README eval tables rendered as HTML. `write_site` injects that
JSON into the hand-written template site_template.html, which draws the charts with Plotly.js
(https://plotly.com/javascript/, loaded from the pinned CDN build https://cdn.plot.ly/plotly-4.3.1.min.js).
Global context: render.render_all calls write_site; the page links the static neuron viewer in docs/viewer/ that the
report phase writes. Nothing in the page is typed by hand except explanatory prose without numbers.
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

import numpy as np

from loopneuron import reporting

TEMPLATE = Path(__file__).with_name("site_template.html")


def md_table_html(md: str) -> str:
    """Render a pipe table produced by reporting.*_md as an HTML <table> (escaped text; **x** -> <b>x</b>)."""
    rows = [line for line in md.strip().splitlines() if line.startswith("|") and not line.startswith("|---")]
    split = lambda line: [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", line.strip()[1:-1])]
    cell = lambda c: re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(c))
    head = "".join(f"<th>{cell(c)}</th>" for c in split(rows[0]))
    body = "".join("<tr>" + "".join(f"<td>{cell(c)}</td>" for c in split(r)) + "</tr>" for r in rows[1:])
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _fmt(h: dict) -> dict[str, str]:
    """Preformatted numbers for the page prose, filled into <span data-k="..."> elements by the template."""
    s, r, ns = h["study"], h["ranges"], h["neurons"]
    a = s["audit"]["same_minus_cross"]
    pct = lambda lo_hi: f"{100 * lo_hi[0]:.0f}–{100 * lo_hi[1]:.0f}%"
    return {"n_sig": f"{s['n_significant']} of {s['K']}", "K": str(s["K"]), "n_prompts": str(s["n_prompts"]),
            "k": str(s["k"]), "n_tokens": str(s["n_tokens"]), "R": str(s["R"]), "n_null": str(s["n_null_prompts"]),
            "R_repl": str(s["R_repl"]), "n_followup": str(s["n_followup"]), "n_judge": str(s["n_judge"]),
            "dC": reporting._rng(r["dC"], 2), "dz": reporting._rng(r["dz"], 2), "p_wil": reporting._le(r["p_wil_holm"][1]),
            "beats": f"{r['beats'][0]}–{r['beats'][1]}", "z": f"{r['z'][0]:.1f}–{r['z'][1]:.1f}",
            "p_null": f"{r['p_null_holm'][1]:.4f}", "ppl": reporting._rng(r["ppl"], 2), "d2": f"{r['d2'][0]:.2f}",
            "loop_max": f"{r['loop_max'][1]:.3f}", "all_fu": reporting._rng(r["all_fu"]),
            "T1_share": pct(r["T1_share"]), "repair_early": pct(r["repair_early"]), "repair_last": pct(r["repair_last"]),
            "spec": f"{s['spec_own_ratio'][0]:.1f}–{s['spec_own_ratio'][1]:.1f}",
            "peak1": f"{100 * s['peak_share'][0]:.0f}%", "peakT": f"{100 * s['peak_share'][-1]:.0f}%",
            "r14": f"{s['corr_first_last']:.2f}", "radj": " → ".join(f"{v:.2f}" for v in s["corr_adjacent"]),
            "audit_same": f"{s['audit_same']:.2f}", "audit_cross": f"{s['audit_cross']:.2f}",
            "audit_shuf": f"{s['audit_shuffled']:.2f}", "audit_p": f"{a['p_two_sided']:.2f}", "audit_n": str(s["audit_n"]),
            "judge_c0": reporting._rng(r["judge_c0"], 2), "judge_c1": reporting._rng(r["judge_c1"], 2),
            "judge_f0": f"{ns[0]['judge_f'][0]:.2f}", "judge_f1": reporting._rng(r["judge_f1"], 2),
            "judge_p": reporting._le(r["judge_p_holm"][1]), "think": reporting._rng(r["think"], 3),
            "think_fresh": reporting._rng(r["think_fresh"], 3), "minilm": reporting._rng(r["minilm"], 2),
            "seeds": reporting._rng(r["seeds"], 2), "cos_q01": f"{s['cos_layer_q01']:.3f}",
            "cos_min": f"{s['cos_neuron_min']:.3f}", "opp": reporting._rng((min(r["opp1"][0], r["opp4"][0]),
                                                                            max(r["opp1"][1], r["opp4"][1])), 3)}


def site_data(res_dir: Path, h: dict) -> dict:
    """Everything the page needs, as one JSON-serializable dict."""
    rd = lambda n: json.loads((res_dir / n).read_text(encoding="utf-8"))
    conf = {r["key"]: r for r in rd("confirm.json")["results"]}
    reps = {name: {r["key"]: r for r in rd(f"{name}.json")["results"]} for name in ("replication", "replication_fresh")}
    fu, ex, ls = rd("followups.json"), rd("extras.json"), rd("loop_structure.json")
    labels = {f'{c["layer"]}_{c["neuron"]}_{c["pole"]}': c.get("label", "") for c in rd("screen.json")["candidates"]}
    base = reporting._examples(res_dir / "confirm_examples.jsonl")
    think = reporting._examples(res_dir / "replication_examples.jsonl")
    top: dict[str, list] = {}
    for line in (res_dir / "featured_neurons.jsonl").read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        top.setdefault(e["key"], []).append({"text": e["text"], "activation": e["activation"], "loop": e["loop"]})  # stored 1-based
    neurons = []
    for n in h["neurons"] + h["exploratory"]:
        k, c, f = n["key"], conf.get(n["key"]), fu[n["key"]]
        sat = f["dose"]["saturation"]
        neurons.append({**n, "confirmatory": c is not None, "label": labels.get(k, ""),
                        "null_means": c["null_means"] if c else None, "null_stat": c["null_stat_candidate"] if c else None,
                        "per_prompt": c["delta_per_prompt"] if c else None,
                        "think_ci": reps["replication"][k]["ci95"] if c else None,
                        "think_fresh_ci": reps["replication_fresh"][k]["ci95"] if c else None,
                        "dose": f["dose"]["rows"], "c_star": float(np.median(sat["c_star_by_loop"]) / f["dose"]["max_act"]),
                        "locus": f["loop_locus"]["rows"], "tsweep": f["t_sweep"]["rows"],
                        "repair": [x["ratio"] for x in ex["self_repair"].get(k, [])],
                        "examples": base.get(k, []), "examples_thinking": think.get(k, []), "top": top.get(k, [])[:3]})
    audit = rd("audit.json")
    acc = lambda d: None if d["balanced_acc"] is None else d["balanced_acc"]  # None = unparsable LLM output
    T = len(h["neurons"][0]["loop"])
    audit_groups = {"same loop (1)": [acc(r["same_loop"]["0"]) for r in audit],
                    f"same loop ({T})": [acc(r["same_loop"][str(T - 1)]) for r in audit],
                    f"cross 1→{T}": [acc(r["cross_loop"]["0"]) for r in audit],
                    f"cross {T}→1": [acc(r["cross_loop"][str(T - 1)]) for r in audit],
                    "shuffled explanation": [acc(r["shuffled"]) for r in audit]}
    study = {**h["study"], "loop_of_max_share": ls["loop_of_max_share"], "corr_layer": ls["corr_first_last_median"],
             "corr_adjacent_layer": ls["corr_adjacent_median"], "jaccard_first_last_layer": ls["jaccard_first_last"],
             "jaccard_adjacent_layer": ls["jaccard_adjacent"], "audit_groups": audit_groups}
    tables = {"scores": md_table_html(reporting.scores_md(h)), "comparison": md_table_html(reporting.comparison_md(h))}
    return {"neurons": neurons, "study": study, "fmt": _fmt(h), "tables": tables, "T": T}


def write_site(res_dir: Path, h: dict, out: Path) -> Path:
    """Fill the template's `/*DATA*/null` placeholder with the site data and write docs/index.html."""
    js = json.dumps(site_data(res_dir, h), ensure_ascii=False, separators=(",", ":"), default=float)
    js = js.replace("</", "<\\/")  # a literal "</script>" inside a string would end the script element early
    page = TEMPLATE.read_text(encoding="utf-8")
    assert page.count("/*DATA*/null") == 1, "site_template.html must contain exactly one /*DATA*/null placeholder"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page.replace("/*DATA*/null", js), encoding="utf-8")
    return out
