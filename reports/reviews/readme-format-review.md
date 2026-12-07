# Review: README format, generated outputs and website (2026-12-06)

Scope: the README restructure on branch `docs/readme-format`. That covers the generated README blocks, `figures/comparison.png`, the steering GIF, the X card, the poster, the interactive site `docs/index.html` and the render command. The audit was done independently of earlier reviews. No model was run; every number comes from the committed `results/Ouro-1.4B/` files.

## 1. Format checklist (README section of the project spec → where it is met)

| Requirement | Where |
|---|---|
| Short description, how it works, motivation | title paragraph and the three questions |
| Methodology and methods | [Methodology (summary)](../../README.md#methodology-summary), [docs/methodology.md](../../docs/methodology.md) |
| Highlights of positive and negative results | [Highlights](../../README.md#highlights) (generated main result, example, negative and cautionary findings) |
| Novelty, features, technologies | Highlights → Novelty; [Features](../../README.md#features); [Technologies](../../README.md#technologies) |
| Links to sources | every method, dataset and model links its paper, card or code; [Related work](../../README.md#related-work) |
| Paper in one image for X/Twitter | `figures/summary_x.png` (1600×900) under "The paper in one image" |
| Paper as a NeurIPS-style poster | `figures/poster.png` / `poster.pdf` (48 × 36 in) after Highlights |
| Architecture diagrams, graph of the architecture | `figures/ouro_neuron_diagram.svg`; Mermaid data-flow and code-architecture graphs |
| Images, video/GIF, interactive visualizations | `figures/steering_examples.gif`; 4 main figures plus 6 in a `<details>` gallery; the GitHub Pages site |
| Side-by-side comparisons; better/worse in plain language | Results at a glance: eval-score table, `comparison.png`, per-neuron matrix, "where the method is better or worse" |
| Concrete inputs/outputs vs ground truth | generated examples block: one prompt, unsteered + 5 steered continuations, each neuron's top atlas context as the expected concept; the Thinking replication in `<details>` |
| Eval-score table: method, baselines, controls, ablations | generated `scores` block: 18 rows (baseline, method, random null, opposite sign ×2, α = 0, follow-up method, 4 single-loop ablations, T = 1, necessity, MiniLM, seed sets, LLM judge, 2 replications) |
| Layman and expert explanations | TL;DR in plain words and for experts; 43-row [Glossary](../../README.md#glossary) with plain and technical columns |
| Data flow / what happens when you run it | Mermaid graph plus a numbered walkthrough |
| Install, setup, usage, replicability | Installation, Usage (including the render command), [Reproducibility](../../README.md#reproducibility), [Run matrix](../../README.md#run-matrix) |
| To-do list | [To-do](../../README.md#to-do), taken from the paper's Limitations section |
| Numbers come from scripts; one command regenerates tables and figures | `uv run python -m loopneuron.render`. Generated blocks: headline, scores, comparison, examples, runs |
| Deduplication | `reports/summary.md` glossary replaced by a link to the README glossary |
| No AI statement in the README | none present |

## 2. Information preservation

The old README was compared with the new one by a script that checks every link, image source, heading and non-heading line. All links, images and headings are present. 250 of 256 lines are unchanged. The 6 changed lines are deliberate:
- the self-repair row now states that it covers 6 neurons, including the exploratory one;
- the two Mermaid diagrams gained the render/site nodes;
- three repository-layout lines were updated.

## 3. Fact-check of hand-written numbers

Every number in the hand-written prose was recomputed from `results/Ouro-1.4B/` (`loopneuron.headline.load`, `extras.json`, `followups.json`). Matches:

| Claim | Recomputed |
|---|---|
| specificity 1.4–3.7× | own/largest-other ratio 1.387–3.746; diagonal is the row maximum for all 6 units |
| dose levels off for 4 of 6; L4 N2104 and L6 N3344 still rise | α = 8 → 16: 0.282 → 0.296 and 0.205 → 0.253; the other four change by ≤ 0.025 |
| opposite sign \|ΔC\| ≤ 0.04 | −0.037 to 0.007 |
| single-loop ≤ 0.043 vs all-loop 0.13–0.17 | 0.0427; 0.126–0.171 |
| L19 N3901 last loop 56% | 0.562 |
| judge concept 0–0.02 → 0.06–0.36, Holm p ≤ 0.042, fluency 1.50 → 0.90–1.17 | identical; max Holm p 0.0416 |
| seed sets 0.11–0.18, p ≤ 2.9e-8 | 0.1125–0.1809; max p 2.887e-8 |
| keyword probability 1.6–2.6×, p ≈ 2e-18 | exp(0.446)–exp(0.939) = 1.56–2.56; p 1.9e-18–2.0e-18 |
| self-repair 33–78% / 67–126% (6 units) | 0.328–0.782 / 0.669–1.256 |
| T = 1 keeps 70–99% | 0.703–0.992 |
| necessity 4 of 6, p = 0.0099 | p = 1/101 for 18_3066, 4_2104, 18_1735, 19_3901 |
| 41% vs 13% peak; Jaccard 1–19% | 0.410 / 0.127; 0.013–0.194 |
| r(1,4) = 0.54; 0.65 → 0.84 → 0.94; layer 0 ≈ 0 | 0.541; 0.651, 0.839, 0.938; −0.001 |
| H4 0.60 vs 0.59, p = 0.20; shuffled 0.50 | 0.603 / 0.592, p 0.203; 0.500 |
| replication 0.16–0.18, Holm p ≤ 2.2e-16, 20/20; cos ≥ 0.993 / 0.996 | 0.157–0.180; max p 2.12e-16; 20/20; 0.9934 / 0.9963 |

Site prose was checked against the code:
- examples are sample 0 of the first 8 confirm prompts (`confirm.py`);
- c* = median over loops of median ‖W_down a‖ / ‖w_i‖, divided by max|a| (`experiments.saturation_scale`);
- audit error bars are ±1.96 SE.

## 4. Defects found and fixed during this review
- **Loop index off by one (fixed).** `featured_neurons.jsonl` already stores loops 1..T (`publish.featured_jsonl` writes `loop + 1`). The new examples block and the site added 1 again and showed "loop 5" for a 4-loop model. Both are fixed, and a test asserts 1 ≤ loop ≤ T.
- **Empty generated block not filled (fixed).** `sync_readme` required a line between the markers. Fixed, with a test.
- **Site layout (fixed).**
  - Legends overlapped axis titles.
  - The y = 0 zeroline drew a line through the first neuron's row in the dot charts.
  - On phones, the sticky selector bar and fixed left margins squeezed the charts.
- **Run-matrix accuracy (fixed before commit).**
  - The screen compares against unsteered text, not random units.
  - The keyword and self-repair analyses use no sampling and different prompt counts than the α = 0 run.

## 5. Second pass: plan completion check (2026-12-07)
A re-check of every plan item found three gaps, now fixed:
- **Fresh full runs would skip the README blocks and the site.** The `report` phase calls the renderer, but `featured_neurons.jsonl` (top contexts for the examples block and the site) was written only by the later `publish` phase. `report` now writes it before rendering, and `publish` uploads that file.
- **Crash on runs where a neuron is not significant.** `followups` and `llm_judge` cover only significant neurons, while `headline.load` reads every confirm row. `render.missing_inputs` now detects that, and the renderer logs a warning and skips the summary outputs instead of raising. A test covers it.
- **No table view for the site charts.** Every chart now has a collapsible data table of its plotted values and CIs.
  - The dataviz palette validator passes the three hue slots (blue `#2a78d6`, aqua `#1baf7a`, orange `#eb6834`): lightness, chroma, CVD ΔE ≥ 9.2, normal-vision ΔE ≥ 24.0. It warns that aqua is below 3:1 contrast against the surface; the guideline then requires visible labels or a table view. Legends and row labels were present already, and the tables complete the remedy.
  - Gray `#8c8b86` is the neutral color for controls and the null, always labeled, so it intentionally fails the chroma floor for identity hues.

External links: 59 of the 60 distinct URLs in the README return HTTP 200; the 60th is the BibTeX URL captured with its closing braces, and the clean repository URL returns 200. The Kerby (2014) DOI returns 403 to automated requests, but it is registered in the DOI handle system and redirects to the publisher.

## 6. Remaining limitations (not fixed; stated in the README or here)
- The findings table, methodology and glossary still contain hand-typed numbers (protocol constants and the findings table, which predate the generated blocks). They were verified above, but they are not regenerated automatically. AGENTS.md now says they must be re-checked after any results change.
- The README example prompt (confirm prompt 2) was originally chosen for readability. It is the same prompt for all five neurons, and for two neurons little concept is visible on it; the README says so. All 8 saved prompts are on the site.
- No text was saved for the random-neuron null, the opposite-sign and α = 0 controls, or the loop ablations, so those appear only as numbers. This is listed in the To-do.
- The site loads Plotly.js from its CDN (pinned to 4.3.1), so it needs network access.
- The GitHub Pages and viewer URLs in the README work only once Pages is enabled on `main:/docs`.
