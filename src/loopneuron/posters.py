"""Paper-in-one-image summaries: an X/Twitter card (16:9) and a NeurIPS-style poster (4:3), built from results only.

Local: every number on both images comes from the `headline.load` dict; prose around the numbers is fixed text.
The poster reuses the PNG figures that `plots.all_figures` / `plots.comparison` already rendered from results/.
Style: the palette and rcParams of plots.py (blue = method, orange = single-loop ablation, gray = controls/null).
Matplotlib text/patches docs: https://matplotlib.org/stable/users/explain/text/text_intro.html
Global context: render.render_all writes figures/summary_x.png, figures/poster.png and figures/poster.pdf; README.md
embeds the PNGs.
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from loopneuron.plots import GRAY, INK, INK2, S1, S2, SURF  # importing plots also applies the shared rcParams

AUTHOR = "Libor “Burny” Burian · Hypercurious Lab"
REPO = "github.com/BurnyCoder/looped-transformers-llms-neuron-mechanistic-interpretability"
DATE = "December 2026"  # version date printed on the images (not a result)
TITLE = "Neurons of a Looped Language Model"


def schematic(ax, T: int = 4, layers: int = 24, fs: float = 11):
    """Ouro in one row: tokens -> T passes through the same layer stack -> next token, with the clamped neuron."""
    ax.set(xlim=(-0.8, 10), ylim=(0, 4))  # left margin keeps the "tokens" label inside the axes
    ax.axis("off")
    w = 7.4 / T  # width of one loop box plus its gap
    ax.text(0.8, 2.0, "tokens", ha="right", va="center", fontsize=fs, color=INK)
    for t in range(T):
        x = 1.05 + t * w
        ax.add_patch(FancyBboxPatch((x, 0.95), w - 0.4, 2.2, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc="#eef4fc", ec=S1, lw=1.5))
        cx = x + (w - 0.4) / 2
        ax.text(cx, 2.8, f"loop {t + 1}", ha="center", va="center", fontsize=fs, weight="bold", color=INK)
        ax.text(cx, 2.2, f"same {layers}\nlayers", ha="center", va="center", fontsize=fs - 2, color=INK2)
        ax.scatter([cx], [1.35], s=fs * 9, color=S2, edgecolor=SURF, linewidth=1.5, zorder=3)  # the clamped neuron
        start = (0.82, 2.0) if t == 0 else (x - 0.4 + 0.02, 2.0)
        ax.add_patch(FancyArrowPatch(start, (x - 0.02, 2.0), arrowstyle="-|>", mutation_scale=fs * 1.4, color=INK2))
    end = 1.05 + T * w - 0.4
    ax.add_patch(FancyArrowPatch((end + 0.02, 2.0), (end + 0.5, 2.0), arrowstyle="-|>", mutation_scale=fs * 1.4,
                                 color=INK2))
    ax.text(end + 0.55, 2.0, "next\ntoken", ha="left", va="center", fontsize=fs, color=INK)
    ax.text(5.0, 0.35, "orange: one neuron, clamped to α × its max activation at every loop", ha="center",
            va="center", fontsize=fs - 1.5, color=INK2)


def _forest(ax, h: dict, fs: float = 11):
    """Mean ΔC with 95% CI per neuron (blue) and the 95th percentile of its random same-layer null (gray tick)."""
    ns = h["neurons"][::-1]  # top-to-bottom in confirm.json order
    for i, n in enumerate(ns):
        ax.plot(n["ci"], [i, i], color=S1, lw=2.5)
        ax.plot(n["dC"], i, "o", color=S1, ms=9)
        ax.plot(n["null_q95"], i, "|", color=GRAY, ms=18, mew=3)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(ns)), [f"{n['unit']} {n['name']}" for n in ns], fontsize=fs - 1)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(left=min(-0.01, min(n["null_mean"] for n in ns) - 0.01))
    ax.set_xlabel("mean ΔC, 95% CI (blue) · random-neuron 95th pct (gray)", fontsize=fs - 1)


def _loop_bars(ax, h: dict, fs: float = 11):
    """All-loop clamp vs single-loop clamps on the follow-up prompts: bar = mean over neurons, dots = neurons."""
    ns = h["neurons"]
    T = len(ns[0]["loop"])
    vals = [[n["all_fu"] for n in ns]] + [[n["loop"][t] for n in ns] for t in range(T)]
    labels = [f"all {T}\nloops"] + [f"loop {t + 1}\nonly" for t in range(T)]
    ax.bar(range(len(vals)), [np.mean(v) for v in vals], color=[S1] + [S2] * T, width=0.6, zorder=2)
    for i, v in enumerate(vals):
        ax.scatter(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), v, s=22, color=INK, zorder=3)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(range(len(vals)), labels, fontsize=fs - 1)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(f"mean ΔC ({h['study']['n_followup']} prompts)", fontsize=fs - 1)


def _example(res_dir: Path, key: str, idx: int = 1) -> dict:
    """Saved confirm example `idx` of neuron `key` (prompt, unsteered and steered text, sample 0)."""
    rows = [json.loads(line) for line in (res_dir / "confirm_examples.jsonl").read_text(encoding="utf-8").splitlines()]
    return [e for e in rows if e["key"] == key][idx]


def _short(text: str, n_words: int) -> str:
    """First n_words of a continuation, newlines shown as ↵, with an ellipsis."""
    words = " ".join(text.replace("\n", " ↵ ").split()).split()
    return " ".join(words[:n_words]) + ("…" if len(words) > n_words else "")


def x_card(res_dir: Path, h: dict, path: Path):
    """1600×900 px summary for an X/Twitter post: question, method, main result, loop result, example, caveats."""
    s, r, ns = h["study"], h["ranges"], h["neurons"]
    T = len(ns[0]["loop"])
    fig = plt.figure(figsize=(16, 9), dpi=100)
    fig.text(0.03, 0.935, f"One neuron can steer a looped LLM, if you clamp it at all {T} loops", fontsize=27,
             weight="bold", color=INK)
    fig.text(0.03, 0.905, textwrap.fill(
        f"Ouro-1.4B runs its 24 layers {T} times. Pre-registered test: {s['n_significant']}/{s['K']} neurons steer text "
        f"toward their concept on {s['n_prompts']} held-out prompts × {s['k']} samples, each beating "
        f"{r['beats'][0]}–{r['beats'][1]} of {s['R']} random same-layer neurons clamped the same way (Holm-corrected).",
        150), fontsize=13.5, color=INK2, va="top", linespacing=1.35)
    schematic(fig.add_axes([0.01, 0.50, 0.34, 0.30]), T=T, fs=11)
    fig.text(0.03, 0.47, "Neuron = one SwiGLU unit entering down_proj;\nit fires once per loop with the same weights.",
             fontsize=11, color=INK2, va="top")
    ax1 = fig.add_axes([0.47, 0.47, 0.22, 0.32])
    _forest(ax1, h, fs=11)
    ax1.set_title(f"Clamped at all {T} loops: ΔC {r['dC'][0]:.2f}–{r['dC'][1]:.2f}", fontsize=13, loc="left")
    ax2 = fig.add_axes([0.75, 0.47, 0.22, 0.32])
    _loop_bars(ax2, h, fs=11)
    ax2.set_title(f"At one loop only: ΔC ≤ {r['loop_max'][1]:.3f}", fontsize=13, loc="left")
    ex = _example(res_dir, ns[0]["key"])
    fig.text(0.03, 0.36, f'Example. Prompt: "{ex["prompt"]}"', fontsize=12.5, weight="bold", color=INK)
    for x, head, body, edge in ((0.03, "unsteered", ex["unsteered"], GRAY),
                                (0.33, f"{ns[0]['unit']} clamped ({ns[0]['name']})", ex["steered"], S1)):
        fig.patches.append(FancyBboxPatch((x, 0.08), 0.28, 0.25, boxstyle="round,pad=0.005,rounding_size=0.01",
                                          transform=fig.transFigure, fc=SURF, ec=edge, lw=2))
        fig.text(x + 0.01, 0.31, head, fontsize=11.5, weight="bold", color=INK, va="top")
        fig.text(x + 0.01, 0.27, textwrap.fill(_short(body, 34), 52), fontsize=11, color=INK, va="top", linespacing=1.4)
    a = s["audit"]["same_minus_cross"]
    caveats = [f"Single-loop clamps barely steer: later loops undo a one-off push (self-repair).",
               f"Steering costs fluency: perplexity ratio {r['ppl'][0]:.2f}–{r['ppl'][1]:.2f}.",
               f"Explanations do not transfer worse across loops (H4 not supported: {s['audit_same']:.2f} vs "
               f"{s['audit_cross']:.2f}, p = {a['p_two_sided']:.2f}).",
               "Neurons were selected for steerability: existence claims, not a base rate.",
               f"Replicates on Ouro-1.4B-Thinking: ΔC {r['think'][0]:.2f}–{r['think'][1]:.2f}."]
    fig.text(0.64, 0.36, "Caveats and checks", fontsize=12.5, weight="bold", color=INK)
    fig.text(0.64, 0.32, "\n".join("• " + textwrap.fill(c, 52, subsequent_indent="   ") for c in caveats), fontsize=11,
             color=INK, va="top", linespacing=1.45)
    fig.text(0.03, 0.025, f"{AUTHOR} · {DATE} · {REPO}", fontsize=10.5, color=INK2)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


class _Column:
    """Top-down layout cursor for one poster column (positions in figure fractions)."""

    def __init__(self, fig, x: float, w: float, top: float, fig_w_in: float, fig_h_in: float, body: float = 21):
        """Column at horizontal position x with width w; text sizes in points."""
        self.fig, self.x, self.w, self.y, self.body = fig, x, w, top, body
        self.fw, self.fh = fig_w_in, fig_h_in
        self.chars = int(w * fig_w_in * 72 / (body * 0.52))  # characters per line at the body size (approximate)

    def _lines(self, n: int, size: float, spacing: float = 1.35) -> float:
        """Height of n text lines in figure fraction."""
        return n * size * spacing / 72 / self.fh

    def heading(self, text: str, size: float = 38):
        """Section heading with a thin rule underneath."""
        self.y -= self._lines(1, size, 1.0)
        self.fig.text(self.x, self.y, text, fontsize=size, weight="bold", color=INK, va="baseline")
        self.fig.add_artist(plt.Line2D([self.x, self.x + self.w], [self.y - 0.006] * 2, color=S1, lw=3))
        self.y -= 0.016

    def para(self, text: str, size: float | None = None, color: str = INK, bullet: bool = False):
        """Wrapped paragraph (or bullets for each line of `text` when bullet=True)."""
        size = size or self.body
        width = int(self.chars * self.body / size)
        if bullet:
            wrapped = "\n".join(textwrap.fill("• " + t, width, subsequent_indent="  ") for t in text.split("\n"))
        else:
            wrapped = textwrap.fill(text, width)
        self.fig.text(self.x, self.y, wrapped, fontsize=size, color=color, va="top", linespacing=1.35)
        self.y -= self._lines(wrapped.count("\n") + 1, size) + 0.008

    def image(self, path: Path, frac: float = 1.0):
        """Embed a rendered PNG at `frac` of the column width, keeping its aspect ratio."""
        img = plt.imread(path)
        w = self.w * frac
        hgt = w * self.fw / self.fh * img.shape[0] / img.shape[1]
        ax = self.fig.add_axes([self.x + (self.w - w) / 2, self.y - hgt, w, hgt])
        ax.imshow(img)
        ax.axis("off")
        self.y -= hgt + 0.01

    def axes(self, height: float):
        """Blank axes of the given height (figure fraction) for a drawing."""
        ax = self.fig.add_axes([self.x, self.y - height, self.w, height])
        self.y -= height + 0.01
        return ax


def poster(res_dir: Path, h: dict, fig_dir: Path, path_png: Path, path_pdf: Path | None = None):
    """NeurIPS-style landscape poster (48 × 36 in, rendered at 60 dpi for the PNG)."""
    s, r, ns = h["study"], h["ranges"], h["neurons"]
    T, K = len(ns[0]["loop"]), s["K"]
    W, H = 48, 36
    fig = plt.figure(figsize=(W, H))
    fig.add_artist(FancyBboxPatch((0, 0.905), 1, 0.095, boxstyle="square,pad=0", transform=fig.transFigure,
                                  fc="#eef4fc", ec="none"))
    fig.text(0.015, 0.972, TITLE, fontsize=64, weight="bold", color=INK, va="center")
    fig.text(0.015, 0.939, "Neuron-level interpretability and pre-registered causal steering of the looped LM Ouro-1.4B",
             fontsize=38, color=INK, va="center")
    fig.text(0.015, 0.914, f"{AUTHOR} · {DATE} · {REPO}", fontsize=28, color=INK2, va="center")
    cols = [_Column(fig, 0.015 + c * 0.2475, 0.23, 0.89, W, H, body=24) for c in range(4)]

    c = cols[0]
    c.heading("1. Why neurons of a looped LM?")
    c.para(f"Looped (recurrent-depth) LMs reuse one block of layers several times per token. Ouro-1.4B applies its "
           f"24-layer stack {T} times with shared weights, so every MLP neuron fires once per loop: a {T}-step "
           "trajectory per token that a standard transformer does not have. Mechanistic work on looped LMs so far "
           "studied the residual stream; to our knowledge no published study works at the level of single neurons.")
    c.heading("2. Questions")
    c.para("What do looped neurons encode?\nDoes a neuron do the same job at every loop?\nCan clamping ONE neuron change "
           "what the model writes, significantly against pre-registered controls?", bullet=True)
    c.heading("3. Neuron and intervention")
    schematic(c.axes(0.12), T=T, fs=22)
    c.para("Neuron (ℓ, i) = element i of silu(gate·x)·(up·x) at the input of down_proj, read by a forward pre-hook; its "
           "positive and negative poles are separate units (Goodfire's reading method). Steering clamps a := α·max|a| "
           "at every position and every loop.")
    c.image(fig_dir / f"neuron_loops_{ns[0]['key']}.png")
    c.para(f"Above: {ns[0]['unit']} on its top atlas context, activation per loop (red +, blue −).", size=21,
           color=INK2)
    c.heading("4. Pipeline")
    c.para(f"Atlas: per-loop top contexts of all 24 × 5632 neurons on 8M FineWeb-Edu/OpenWebMath tokens.\n"
           f"Screen on discovery prompts only: coherence → quick steering → validation → K = {K}.\n"
           "Pre-register candidates, α, n, tests and guards; commit before the test.\n"
           f"Confirm on {s['n_prompts']} held-out WikiText prompts × {s['k']} samples × {s['n_tokens']} tokens: "
           f"Wilcoxon vs unsteered (paired seeds) and permutation vs R = {s['R']} random same-layer neurons, Holm, "
           "perplexity and distinct-2 guards.", bullet=True)
    c.para("Concept score C: cosine between a continuation's bge-small embedding and the neuron's contrastive concept "
           "direction (its top contexts minus random contexts). ΔC = steered − unsteered. No LLM in the primary metric.",
           size=21, color=INK2)

    c = cols[1]
    c.heading(f"5. Main result: {s['n_significant']}/{K} neurons steer")
    c.para(f"Clamping one neuron at all {T} loops raises ΔC by {r['dC'][0]:.2f}–{r['dC'][1]:.2f} (d_z "
           f"{r['dz'][0]:.2f}–{r['dz'][1]:.2f}; Holm Wilcoxon p ≤ {r['p_wil_holm'][1]:.1e}). Each neuron beats "
           f"{r['beats'][0]}–{r['beats'][1]} of {s['R']} random same-layer neurons ({r['z'][0]:.1f}–{r['z'][1]:.1f} SD "
           f"above the null mean; Holm permutation p = {r['p_null_holm'][1]:.4f}, the floor for K = {K}, R = {s['R']}). "
           f"Perplexity ratio {r['ppl'][0]:.2f}–{r['ppl'][1]:.2f}, distinct-2 ≥ {r['d2'][0]:.2f}.")
    c.image(fig_dir / "confirm_effects.png")
    c.image(fig_dir / "null_histogram.png", 0.85)
    c.para("\n".join(f"{n['unit']} {n['name']}: ΔC {n['dC']:.3f} [{n['ci'][0]:.3f}, {n['ci'][1]:.3f}], "
                     f"z {n['z']:.1f}" for n in ns), bullet=True, size=21)
    c.image(fig_dir / f"dose_{ns[0]['key']}.png")
    c.para(f"Dose-response ({ns[0]['unit']} shown): ΔC rises with α and levels off for most neurons, as the sandwich "
           f"RMSNorm bound predicts qualitatively. Opposite-sign clamps do not steer toward the concept (ΔC "
           f"{min(r['opp1'][0], r['opp4'][0]):.3f} to {max(r['opp1'][1], r['opp4'][1]):.3f}).".replace("-", "−"), size=21)
    ex = _example(res_dir, ns[0]["key"])
    c.para(f'Example, prompt "{ex["prompt"]}"\nunsteered: {_short(ex["unsteered"], 22)}\n{ns[0]["unit"]} clamped: '
           f'{_short(ex["steered"], 26)}', bullet=True, size=21, color=INK2)

    c = cols[2]
    c.heading("6. Loops: repeat the clamp")
    c.para(f"Clamping at a single loop gives ΔC ≤ {r['loop_max'][1]:.3f}, against {r['all_fu'][0]:.3f}–"
           f"{r['all_fu'][1]:.3f} for all loops on the same prompts: later loops undo a one-off push. A single-loop "
           f"injection at loops 1–{T - 1} keeps {100 * r['repair_early'][0]:.0f}–{100 * r['repair_early'][1]:.0f}% of "
           f"its size at the output, at loop {T} {100 * r['repair_last'][0]:.0f}–{100 * r['repair_last'][1]:.0f}%. "
           f"Running only T = 1 loop already gives {100 * r['T1_share'][0]:.0f}–{100 * r['T1_share'][1]:.0f}% of "
           f"the T = {T} effect.")
    c.image(fig_dir / f"loop_locus_{ns[0]['key']}.png")
    c.image(fig_dir / f"t_sweep_{ns[0]['key']}.png")
    pk = s["peak_share"]
    c.para(f"Loop structure (all neurons): {100 * pk[0]:.0f}% of neuron poles peak at loop 1, {100 * pk[-1]:.0f}% at "
           f"loop {T}. Same-token activation correlation, loop 1 vs {T}: median r = {s['corr_first_last']:.2f}; "
           "adjacent loops converge (" + " → ".join(f"{v:.2f}" for v in s["corr_adjacent"]) + ").")
    c.image(fig_dir / "loop_structure.png")
    a = s["audit"]["same_minus_cross"]
    c.para(f"H4, loop-polysemanticity: a local LLM explains {s['audit_n']} neurons at loop 1 and loop {T}; detection "
           f"on held-out contexts of the same loop vs the other loop: {s['audit_same']:.2f} vs {s['audit_cross']:.2f} "
           f"(paired Wilcoxon p = {a['p_two_sided']:.2f}). Not supported; the explainer is weak "
           f"({s['audit_same']:.2f} vs {s['audit_shuffled']:.2f} for shuffled explanations).")
    c.image(fig_dir / "audit.png", 0.8)

    c = cols[3]
    c.heading("7. Specific, robust, replicated")
    c.para(f"Each neuron moves its own concept most ({s['spec_own_ratio'][0]:.1f}–{s['spec_own_ratio'][1]:.1f}× the "
           f"largest other). MiniLM embedder ΔC {r['minilm'][0]:.2f}–{r['minilm'][1]:.2f}; {len(s['seed_sets'])} new "
           f"seed sets {r['seeds'][0]:.2f}–{r['seeds'][1]:.2f}. Blind LLM judge concept rating "
           f"{r['judge_c0'][0]:.2f}–{r['judge_c0'][1]:.2f} → {r['judge_c1'][0]:.2f}–{r['judge_c1'][1]:.2f}. "
           f"Ouro-1.4B-Thinking, same indices: ΔC {r['think'][0]:.2f}–{r['think'][1]:.2f} (confirm prompts), "
           f"{r['think_fresh'][0]:.2f}–{r['think_fresh'][1]:.2f} (fresh prompts).")
    c.image(fig_dir / "specificity.png", 0.62)
    c.image(fig_dir / "comparison.png")
    c.heading("8. What did not work")
    c.para(f"Single-loop steering (section 6).\nH4, loop-polysemantic neurons: not supported (section 6).\n"
           f"Fluency cost: judge fluency {ns[0]['judge_f'][0]:.2f} → {r['judge_f1'][0]:.2f}–{r['judge_f1'][1]:.2f}.\n"
           "Perplexity alone misses degenerate repetition; a distinct-2 guard was added before the test.\n"
           f"Zero-ablation: {sum(n['abl_p'] >= 0.05 for n in ns)} of {K} neurons steer but are not necessary.",
           bullet=True)
    c.heading("9. Limitations")
    c.para("Neurons selected for steerability (existence claims, no base rate); one model family; embedding-based "
           "metric; clamps far outside natural activations; 8M-token atlas; one 8 GB GPU.", size=21)
    c.heading("10. Conclusion")
    c.para(f"Single neurons of a looped LM can be read from their top contexts and steer generation toward their "
           f"concept, but only when clamped at every loop: the loops repair one-off pushes. Code, results, an "
           f"interactive site and the atlas: {REPO}", size=21)
    low = min(col.y for col in cols)
    if low < 0.0:
        raise ValueError(f"poster content overflows the page bottom (lowest column cursor {low:.3f})")
    fig.savefig(path_png, dpi=60)
    if path_pdf is not None:
        fig.savefig(path_pdf, metadata={"CreationDate": None})  # no timestamp: identical bytes on every re-render
    plt.close(fig)
    return path_png
