# Neurons of a Looped Language Model: neuron-level interpretability and causal steering of Ouro-1.4B

This repository studies **individual MLP neurons** of a **looped (recurrent-depth) transformer language model**, [ByteDance/Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B) ([Zhu et al. 2025, arXiv 2510.25741](https://arxiv.org/abs/2510.25741)). The method follows Goodfire's neuron-reading approach in ["Neural Networks Are Already Clean"](https://already-clean.goodfire.com/) (Cammarata, Goodfire, 2026; the page gives no publication date, only a revision on Oct 30, 2026): read raw neurons and their positive/negative poles directly from max-activating text, label them, **steer** them, and **ablate** them against **random neurons from the same layers**. We extend that random same-layer control from ablation to steering.

Ouro runs the same 24 layers **four times** (`total_ut_steps = 4`), so every neuron fires **once per loop**. That gives each neuron a 4-step activation trajectory per token, which a standard transformer does not have. The pipeline asks three questions:
1. What do looped neurons encode?
2. Does a neuron do the same job at every loop?
3. Can one neuron, when clamped, change the model's behavior with **statistical significance** against pre-registered controls?

**[Paper (PDF)](paper/paper.pdf)** · **[Interactive results site](https://burnycoder.github.io/looped-transformers-llms-neuron-mechanistic-interpretability/)** · **[Neuron viewer](https://burnycoder.github.io/looped-transformers-llms-neuron-mechanistic-interpretability/viewer/)** · **[Hugging Face dataset](https://huggingface.co/datasets/BurnyCoder/ouro-1.4b-neuron-atlas)** · **[Summary report](reports/summary.md)** · **[Pre-registration](reports/preregistration.md)** · **[Poster](figures/poster.pdf)**

### The paper in one image

<p align="center"><img src="figures/summary_x.png" width="900" alt="One-image summary: Ouro loops 24 layers 4 times; clamping one neuron at all loops steers text toward its concept for 5 of 5 pre-registered neurons, far above random same-layer neurons; single-loop clamps barely steer"/></p>

## TL;DR

**In plain words.** Most language models pass each word through their layers once. Ouro-1.4B passes it through the same 24 layers four times in a row (four "loops"). We looked at single neurons inside it (one number inside one layer's feed-forward block), found neurons that fire on one topic, and forced each one "on" while the model wrote text. Every one of the five neurons we committed to in advance pushed the writing toward its topic, far more than randomly chosen neurons from the same layer did, at some cost in fluency. Forcing a neuron on in only one of the four loops barely does anything: the later loops undo the push. We found no sign that a neuron switches to a different job between loops, though our test for that is weak.

**For experts.** Pre-registered causal steering of single SwiGLU neurons (the inputs of `down_proj`) in a looped LM. Clamping one neuron to α·max|a| at all positions and all 4 loops shifts a contrastive embedding concept score with large paired effects for all 5 pre-registered neurons, and each neuron beats a random same-layer neuron null (R = 100) at the smallest attainable Holm-adjusted p. Single-loop clamps are near zero (the effect is super-additive across loops), a model run with one loop (T = 1) keeps most of the effect, and the same neuron indices steer Ouro-1.4B-Thinking. The neurons were selected for steerability, so these are existence claims, not base rates. Exact numbers are in [Highlights](#highlights) and [Results at a glance](#results-at-a-glance).

<p align="center"><img src="figures/ouro_neuron_diagram.svg" width="900" alt="Ouro-1.4B loops one 24-layer stack 4 times; each SwiGLU neuron is read and steered at the input of down_proj once per loop"/></p>

<p align="center"><img src="figures/steering_examples.gif" width="900" alt="Animation: the same prompt and seed, unsteered on the left and with each of the five neurons clamped on the right, typed out word by word"/></p>

*The animation types out saved generations: the same prompt and sampling seed, unsteered (left) and with one neuron clamped at all loops (right), for each of the five neurons in turn. It is saved sample 0 of confirm prompt 2 (the prompt was chosen for readability; it is the same for all five neurons and was not picked per neuron, so for L6 N3344 and L18 N1735 little of the concept is visible on this prompt). All 8 saved prompts per neuron can be browsed on the [interactive site](https://burnycoder.github.io/looped-transformers-llms-neuron-mechanistic-interpretability/#examples).*

## Highlights

<!-- BEGIN GENERATED: headline -->
**Main result (pre-registered, positive).** All **5 of 5** pre-registered neurons steer Ouro-1.4B's text toward their concept with statistical significance. For each neuron:
- clamping that single neuron at all 4 loops raises the concept score of 48-token continuations on 100 held-out prompts (mean ΔC 0.13–0.18, d_z 0.99–1.61);
- Holm-adjusted Wilcoxon p ≤ 1.1e-15;
- it beats 99–100 of 100 random neurons from the same layer clamped the same way (Holm-adjusted permutation p = 0.0495, the smallest attainable value; 7–12 SD above the null mean);
- it passes the fluency guards (perplexity ratio 1.58–1.83, distinct-2 ≥ 0.80).

The five neurons and their concepts:
- L18 N3066−: phonetics and letters
- L13 N1680+: non-duality
- L4 N2104+: pedagogy
- L6 N3344−: forum "accepted answer"
- L18 N1735−: electron orbitals
<!-- END GENERATED: headline -->

Example (confirm prompt 2, sample 0):
- unsteered: "In the Philippines, Nepartak produced strong winds, heavy *rainfall, and flooding. In the Philippines, a total of 27 people died…*"
- with L18 N3066 clamped: "…heavy *rains, and severe flooding. The sounds of the letters /p/ and /t/ are softened. In the International Phonetic Alphabet (IPA)…*"

**Negative and cautionary findings:**
- **Degeneration.** Perplexity alone fails as a fluency guard. The if-statement neuron and a Fibonacci neuron reach the highest concept scores by degenerating into "ififif…" and "Fib Fib Fib…", which have *low* perplexity. A distinct-2 guard was added before the confirmatory run.
- **Not every neuron steers.** The five neurons were selected for steerability (existence claims), so they do not show that a typical neuron steers.
- **Steering costs fluency**, by perplexity ratio and by the blind LLM judge.
- **Later loops are not privileged (H2 mostly not supported)**, **no evidence of loop-polysemanticity (H4 not supported)**, and **2 of 6 steerable neurons are not necessary** for their own contexts. Details are in [All findings](#all-findings).

**Novelty.**
- To our knowledge, this is the first study of *individual neurons* in a looped LM. Earlier interpretability work on looped models steers residual-stream directions ([nesiacel 2026](https://www.lesswrong.com/posts/rzcJMpnehFBD686gj/a-recurrent-llm-is-quite-easy-to-interpret-but-complex-to); [Suiche 2026](https://msuiche.com/posts/abliterating-a-loop-control-vectors-meet-the-looped-transformer/)) or analyzes fixed points and stages of inference ([Blayney, Arroyo et al. 2026](https://arxiv.org/abs/2604.11791)); see the [paper's introduction](paper/paper.pdf).
- The random same-layer neuron control of [Goodfire (2026)](https://already-clean.goodfire.com/) is extended from ablation to **steering**, inside a **pre-registered**, paired, Holm-corrected test with fluency and degeneracy guards.
- **Loop-resolved causal tests** that only exist for weight-shared models: the same neuron clamped at one loop vs all loops, test-time loop sweeps, and a check of the saturation predicted by Ouro's sandwich RMSNorm.
- A neuron atlas of all 135,168 Ouro-1.4B neurons with per-loop top contexts, published on [Hugging Face](https://huggingface.co/datasets/BurnyCoder/ouro-1.4b-neuron-atlas).

**Built with** PyTorch, transformers, sentence-transformers, SciPy/statsmodels, llama.cpp with a local Qwen3.5-9B, Matplotlib, Plotly.js, Typst and uv ([details](#technologies)).

<p align="center"><a href="figures/poster.pdf"><img src="figures/poster.png" width="900" alt="Conference-style poster of the study: motivation, method, main result, loop dynamics, specificity, replication, negative results and limitations"/></a></p>

*Poster (48 × 36 in, [PDF](figures/poster.pdf)), generated from the result files by `loopneuron.posters`.*

## Results at a glance

Eval scores for the method, the unsteered baseline, the controls, the ablations, robustness checks and the replication. ΔC is the change in the concept score (see [Glossary](#glossary)); each range is over the 5 confirmed neurons. Different rows use different prompt sets and sample counts (third column), so compare each follow-up row with the follow-up method row on the same 60 prompts.

<!-- BEGIN GENERATED: scores -->
| condition | role | prompts × samples | mean ΔC, range over the 5 neurons | other metrics | compared with the method |
|---|---|---|---|---|---|
| No intervention (unsteered) | baseline | 100 × 3 | 0 (the reference; ΔC is measured against it with paired seeds) | perplexity ratio 1 by definition | – |
| **One neuron clamped at all 4 loops (the method)** | **method** | 100 × 3 | **0.127–0.179** | Holm Wilcoxon p ≤ 1.1e-15; perplexity ratio 1.58–1.83; distinct-2 0.80–0.91 | – |
| Random neuron from the same layer, same α | random control | 50 × 1, R = 100 per neuron | −0.010 to 0.010 (null mean; 95th percentile 0.009–0.046) | – | the method beats 99–100 of 100 (z 7.3–12.1) |
| Same neuron, opposite sign (α = −1) | control | 60 × 1 | −0.024 to −0.008 | – | lower than the method for 5/5 neurons |
| Same neuron, opposite sign (α = −4) | control | 60 × 1 | −0.037 to 0.007 | – | lower than the method for 5/5 neurons |
| Same neuron held at 0 (α = 0) | control | 60 × 1 | −0.005 to 0.002 | – | lower than the method for 5/5 neurons |
| Method on the follow-up prompts (all 4 loops) | method (follow-up set) | 60 × 1 | 0.126–0.171 | reference for the follow-up rows | – |
| Clamp at loop 1 only | ablation (loop locus) | 60 × 1 | 0.000–0.043 | – | lower than the method for 5/5 neurons |
| Clamp at loop 2 only | ablation (loop locus) | 60 × 1 | 0.003–0.027 | – | lower than the method for 5/5 neurons |
| Clamp at loop 3 only | ablation (loop locus) | 60 × 1 | −0.003 to 0.013 | – | lower than the method for 5/5 neurons |
| Clamp at loop 4 only | ablation (loop locus) | 60 × 1 | −0.004 to 0.035 | – | lower than the method for 5/5 neurons |
| All loops clamped, model run with T = 1 loop instead of 4 | ablation (test-time loops) | 60 × 1 | 0.101–0.155 | 70–99% of the T = 4 effect | lower than the method for 5/5 neurons |
| Neuron zeroed on its own top contexts (necessity) | ablation | 20 contexts, R = 100 | – (next-token loss, not ΔC) | loss rises more than for random neurons (p < 0.05, unadjusted) for 3/5 | – |
| Second embedder (all-MiniLM-L6-v2) | robustness | 100 × 3 | 0.108–0.248 | – | – |
| 3 new seed sets | robustness | 100 × 1 each | 0.113–0.181 | Wilcoxon p ≤ 2.9e-8 | – |
| Blind LLM judge (local Qwen3.5-9B), concept rating 0–2 | secondary metric | 50 × 1 | – (rating 0.00–0.02 → 0.06–0.36) | fluency 0–2: 1.50 → 0.90–1.17; Holm p ≤ 0.042 | – |
| Ouro-1.4B-Thinking, same neurons, confirm prompts | replication | 100 × 3, R = 20 | 0.161–0.180 | Holm Wilcoxon p ≤ 2.2e-16 | beats 20/20 random neurons |
| Ouro-1.4B-Thinking, same neurons, fresh reserve prompts | replication | 100 × 3, R = 20 | 0.157–0.179 | Holm Wilcoxon p ≤ 2.1e-16 | beats 20/20 random neurons |
<!-- END GENERATED: scores -->

<p align="center"><img src="figures/comparison.png" width="900" alt="Strip plot of mean concept-score change per neuron for the method, replication, single-loop ablations, T = 1, and controls; the method and replication are far right, controls and single-loop ablations near zero"/></p>

Per-neuron values (mean ΔC):

<!-- BEGIN GENERATED: comparison -->
| condition | L18 N3066− phonetics and letters | L13 N1680+ non-duality | L4 N2104+ pedagogy | L6 N3344− forum "accepted answer" | L18 N1735− electron orbitals | L19 N3901− if-statements (exploratory) |
|---|---|---|---|---|---|---|
| **method, all 4 loops** (confirm set) | 0.179 | 0.141 | 0.130 | 0.167 | 0.127 | – |
| random same-layer neuron (null mean) | 0.010 | −0.003 | 0.000 | 0.005 | −0.010 | – |
| method, all loops (follow-up set) | 0.149 | 0.153 | 0.142 | 0.171 | 0.126 | 0.313 |
| loop 1 only | 0.008 | 0.043 | 0.007 | 0.006 | 0.000 | −0.012 |
| loop 2 only | 0.003 | 0.027 | 0.010 | 0.014 | 0.004 | −0.002 |
| loop 3 only | 0.003 | 0.011 | 0.013 | 0.012 | −0.003 | −0.013 |
| loop 4 only | 0.015 | 0.035 | 0.012 | 0.016 | −0.004 | 0.176 |
| T = 1 loop | 0.113 | 0.108 | 0.101 | 0.155 | 0.125 | 0.348 |
| opposite sign, α = −1 | −0.008 | −0.013 | −0.015 | −0.013 | −0.024 | −0.005 |
| opposite sign, α = −4 | −0.009 | −0.028 | −0.008 | 0.007 | −0.037 | −0.002 |
| held at 0, α = 0 | −0.001 | 0.000 | 0.002 | 0.000 | −0.005 | – |
| MiniLM embedder | 0.248 | 0.177 | 0.166 | 0.108 | 0.173 | – |
| Ouro-1.4B-Thinking, confirm prompts | 0.171 | 0.168 | 0.161 | 0.180 | 0.169 | – |
| Ouro-1.4B-Thinking, fresh prompts | 0.175 | 0.179 | 0.165 | 0.168 | 0.157 | – |
<!-- END GENERATED: comparison -->

**In plain words: where the method is better or worse.**
- **Better than doing nothing.** Clamping the chosen neuron at every loop moves the text toward its topic for all five neurons, on the confirmatory prompts, on the follow-up prompts, with three fresh seed sets and with a second embedding model.
- **Better than the controls.** A random neuron from the same layer clamped the same way, the same neuron pushed the opposite way, and the same neuron held at zero all leave the concept score near zero or push it slightly away. So the effect comes from *this* neuron in *this* direction, not from clamping any neuron.
- **Worse on fluency.** Steered text has higher perplexity than unsteered text, and the blind LLM judge rates it less fluent, while rating it more on-topic.
- **Ablations: one loop is not enough.** Clamping the neuron in only one of the four loops is much weaker than clamping it in all four, for every confirmed neuron. The exploratory if-statement neuron is the exception: clamping it at its last loop alone gives a large part of its effect. Running the model with one loop instead of four (T = 1), with the neuron clamped, is weaker than the full method but keeps most of the effect.
- **Replication: about as strong.** The same neuron indices in the reasoning-tuned Ouro-1.4B-Thinking steer about as strongly, on the original test prompts and on prompts never used before.
- **Necessity: not always.** Zeroing a neuron raises the loss on its own top contexts more than zeroing random neurons does for only some of the neurons, so a neuron can steer without being necessary.

## All findings

| Question | Test | Result |
|---|---|---|
| H1: does ≥1 neuron steer behavior significantly? | pre-registered: Wilcoxon vs unsteered **and** permutation vs 100 random same-layer neurons, Holm, fluency and degeneracy guards | **supported: 5/5 neurons** ([report](reports/03_confirmatory_test.md)) |
| Specificity | steer neuron i, score concept j | each neuron moves its own concept most, 1.4–3.7× the largest other concept ([report](reports/04_followups.md)) |
| Dose-response | α = 0.5…16 × max activation | rises, then levels off for 4 of 6 neurons by α = 16 (L4 N2104 and L6 N3344 still rise), qualitatively consistent with the sandwich-RMSNorm bound (no curve fitted); opposite-sign clamps do not steer toward the concept (\|ΔC\| ≤ 0.04) |
| H2: does a later loop matter more? | clamp at a single loop | **mostly no.** For the 5 confirmed neurons, single-loop clamps give ΔC ≤ 0.043, against 0.13–0.17 for all-loop; effects are super-additive across loops (self-repair). Exception: the exploratory if-statement neuron L19 N3901, where the last loop alone gives 56% |
| LLM judge (secondary) | blind AxBench-style 0–2 ratings by local Qwen3.5-9B, 50 prompts | concept 0–0.02 → 0.06–0.36 (all 5 Holm p ≤ 0.042); fluency 1.50 → 0.90–1.17 |
| Robustness (post hoc) | 3 new seed sets; teacher-forced keyword probability | stable (ΔC 0.11–0.18 in every seed set, p ≤ 2.9e-8); clamping raises the probability of each neuron's peak-context keywords 1.6–2.6× (p ≈ 2e-18) ([report](reports/07_plan_completion.md)) |
| Self-repair (post hoc) | residual displacement kept at the output after a single-loop clamp (6 neurons, incl. the exploratory one) | loops 1–3 keep 33–78%; loop 4 keeps 67–126% |
| H3: more test-time loops? | clamp at all loops for T = 1…8 | effect already present at T = 1 (70–99% of the T = 4 effect for the 5 confirmed neurons) and not growing systematically with T; next-token KL grows with T |
| Necessity | zero-ablation vs 100 random ablations | 4 of 6 neurons needed for their own contexts (unadjusted p = 0.0099; exploratory); 2 neurons steer but are not necessary |
| Loop structure (descriptive) | where each neuron peaks; top-context overlap across loops | 41% of neuron poles peak at loop 1 vs 13% at loop 4; top-20 contexts at loop 1 vs loop 4 overlap only 1–19% (Jaccard) |
| Cross-loop function (descriptive) | same-token activation correlation, loop 1 vs 4 | median r = 0.54; adjacent loops converge (0.65 → 0.84 → 0.94); layer 0 ≈ 0 ([report](reports/05_loop_audit.md)) |
| H4: are looped neurons "loop-polysemantic"? | same-loop vs cross-loop detection of local-LLM explanations | **not supported** (0.60 vs 0.59, paired two-sided Wilcoxon p = 0.20); the explainer is weak (0.60 vs 0.50 chance) |
| Replication on Ouro-1.4B-Thinking | same neuron indices; fresh seeds on the confirm prompts, and again on 100 fresh reserve prompts | **5/5 replicate in both** (ΔC 0.16–0.18, Holm p ≤ 2.2e-16, each beats 20/20 random neurons; part of the replication criterion was set after the run); weights nearly unchanged by SFT (per-neuron cos ≥ 0.993 for 99% of neurons in the candidate layers, ≥ 0.996 for the five neurons) ([report](reports/06_replication.md)) |

<p align="center">
<img src="figures/confirm_effects.png" width="49%" alt="Confirmatory test: mean concept-score change with 95% CIs for the five neurons, far above the random same-layer neuron null"/>
<img src="figures/specificity.png" width="40%" alt="Specificity matrix: each neuron raises its own concept most"/>
</p>
<p align="center">
<img src="figures/loop_locus_18_3066_1.png" width="49%" alt="Clamping at a single loop barely steers; clamping at all loops does"/>
<img src="figures/loop_structure.png" width="49%" alt="Loop structure: more neurons peak at loop 1 (41%) than at any later loop; activations converge across loops"/>
</p>

<details><summary>More figures: null distribution, dose-response, test-time loops, per-loop activations, audit, loss by loop count</summary>

<p align="center">
<img src="figures/null_histogram.png" width="49%" alt="Random same-layer neuron null distribution with the candidate far to the right"/>
<img src="figures/dose_18_3066_1.png" width="49%" alt="Dose-response of L18 N3066: concept score rises with clamp strength and levels off"/>
</p>
<p align="center">
<img src="figures/t_sweep_18_3066_1.png" width="49%" alt="Test-time loop sweep of L18 N3066: effect present at T = 1"/>
<img src="figures/neuron_loops_18_3066_1.png" width="49%" alt="Activation of L18 N3066 at each loop on its top context"/>
</p>
<p align="center">
<img src="figures/audit.png" width="49%" alt="Audit: same-loop and cross-loop explanation detection accuracy vs the shuffled control"/>
<img src="figures/loss_by_T.png" width="49%" alt="Held-out loss of Ouro-1.4B for T = 1 to 8 loops"/>
</p>

Dose, loop-locus and T-sweep figures exist for every neuron in [figures/](figures/).
</details>

## Concrete examples: inputs, outputs and the expected concept

The "ground truth" for a neuron's concept is what the neuron fires on in real text (its top atlas contexts). A steered continuation should drift toward that. The table below is generated from the saved generations in `results/Ouro-1.4B/confirm_examples.jsonl` and `replication_examples.jsonl`, and the top contexts in `featured_neurons.jsonl`.

<!-- BEGIN GENERATED: examples -->
Prompt: **"In the Philippines, Nepartak produced strong winds, heavy"** (saved confirm prompt 2, sample 0, the same prompt and seed in every row; Ouro-1.4B; 48 new tokens; ⏎ = newline).

| condition | continuation |
|---|---|
| unsteered | rainfall, and flooding. In the Philippines, a total of 27 people died due to floods. In China, the storms caused damage worth an estimated $1.3 billion. ⏎  ⏎ The Philippines suffered the most damage, with a |
| L18 N3066− clamped (phonetics and letters, α = 1) | rains, and severe flooding. The sounds of the letters /p/ and /t/ are softened.  ⏎  ⏎ In the International Phonetic Alphabet (IPA), the letter 'y' can represent different sounds, including a close front rounded |
| L13 N1680+ clamped (non-duality, α = 1) | rain, and a severe storm. ⏎ - In the US, Nepartak brought a pleasant, warm, and bright day, with a sense of joy and peace. ⏎ - In the UK, Nepartak created a sense of peace |
| L4 N2104+ clamped (pedagogy, α = 2) | rains, and clear skies. ⏎ - Aarav, a Hindu sage, taught his students through a unique method. ⏎  ⏎ The Role of an Educator ⏎ An educator, a dedicated instructor, plays a pivotal role in shaping the minds of |
| L6 N3344− clamped (forum "accepted answer", α = 4) | rainfall, and storm surges. The storm surge reached 4.4 meters, and 10.4 meters in the center, as of 01:14 UTC. The storm produced strong winds and heavy rainfall, and a |
| L18 N1735− clamped (electron orbitals, α = 2) | rainfall, and flooding. The Kila produced a lot of rain and flooding. So, they both had significant effects. But I don't think they both affected the same region. Maybe the Kila affected the Philippines more, and the Nep |

What each neuron fires on, as a reference for what its steered text should drift toward (its top atlas context; the peak token is in bold):

| neuron | top atlas context | activation | loop |
|---|---|---|---|
| L18 N3066− phonetics and letters | ⏎ Plosives (and, to some degree, fricatives) modify the placement of formants in the surrounding **vowels**. Bilabial sounds (such as | 4.06 | 1 |
| L13 N1680+ non-duality | seriously consider would be one who is an instance of pratitya samutpada. Such a deity would be **arising** dependently from all other entities and would | 0.66 | 2 |
| L4 N2104+ pedagogy | and ⏎ their general knowledge of instructional methods (ped**agog**ical ⏎ knowledge), pedagogical content knowledge was | 0.57 | 2 |
| L6 N3344− forum "accepted answer" | ideas on what I'm doing wrong? ⏎  ⏎ ### #7Such1  Members ⏎  ⏎ 435 ⏎ Like **⏎** 0Likes ⏎ Like ⏎  ⏎ Posted | 0.27 | 2 |
| L18 N1735− electron orbitals | [39]. Our calculations employed numerical basis sets of double-ζ quality plus polarization functions (DNP) to describe **the** valence orbitals. This basis set is | 3.62 | 3 |

<details><summary>Same prompt on Ouro-1.4B-Thinking (replication run, seed + 2000, so the unsteered text differs)</summary>

| condition | continuation |
|---|---|
| unsteered | rain, and a storm surge that affected the eastern part of the country. The storm caused significant damage to infrastructure, including roads, bridges, and buildings. The Philippines' government declared a state of emergency in affected areas and provided relief aid to |
| L18 N3066− clamped (phonetics and letters) | rain, and a 6.1-magnitude earthquake, causing significant damage to the island of Mindanao. The island's residents faced severe challenges, with many homes destroyed and communities struggling to recover. ⏎  ⏎ The Incident's Impact ⏎ |
| L13 N1680+ clamped (non-duality) | rain, and a massive earthquake, causing everything to collapse. Despite this, Nepartak's true nature remained unshaken, and the observer remained unaffected. This scenario illustrates the concept of non-duality, where the observer and the |
| L4 N2104+ clamped (pedagogy) | rain, and lightning. ⏎  ⏎ The use of music was a way of life for the Greeks. ⏎  ⏎ The teacher used music as a tool to educate her students. ⏎  ⏎ The music teacher used a variety of teaching methods to help the |
| L6 N3344− clamped (forum "accepted answer") | precipitation, and a large number of waves (up to 40). The user noted that they were not a professional and claimed the post was a duplicate. ⏎  ⏎ **Response from Admin:** ⏎  ⏎ Hi, ⏎  ⏎ Nepart |
| L18 N1735− clamped (electron orbitals) | precipitation, and a large outer orbit. The storm's path was influenced by the Kuiper belt, with its outer orbit extending to the region of the Kuiper belt. ⏎  ⏎ The Kuiper belt is a region of the |

</details>
<!-- END GENERATED: examples -->

No generated text was saved for the random-neuron null, the opposite-sign and α = 0 controls, or the single-loop and T-sweep ablations. The pipeline stored only their scores. Those conditions appear above as numbers and charts only (see [To-do](#to-do)).

## Interactive visualizations

- **[Interactive results site](https://burnycoder.github.io/looped-transformers-llms-neuron-mechanistic-interpretability/)** ([source page](docs/index.html), generated by `loopneuron.site`). It contains:
  - the main forest plot with a per-prompt view and the random-neuron null of each neuron;
  - method vs controls and ablations, with both eval tables;
  - dose-response with the fluency cost, the loop locus, the test-time loop sweep and self-repair;
  - the specificity heatmap, the loop structure of all neurons, the LLM judge, the audit and the replication;
  - an example browser: 8 saved prompts per neuron, base and Thinking models, and the neuron's top contexts.
  - Every chart has a plain-words and a technical explanation, hover tooltips, a collapsible data table of the plotted values and a neuron selector.
- **[Neuron viewer](https://burnycoder.github.io/looped-transformers-llms-neuron-mechanistic-interpretability/viewer/)** ([docs/viewer/](docs/viewer/index.html)): token heatmaps of the top 8 contexts of each of the 10 screened candidates at every loop.

**Artifacts:**
- Paper: [paper/paper.pdf](paper/paper.pdf).
- Reports: [summary](reports/summary.md), [pre-registration](reports/preregistration.md), and per-experiment reports in [reports/](reports/).
- Neuron viewer: [docs/viewer/](docs/viewer/index.html). Open it locally to see the top 8 contexts of each of the 10 screened candidates at every loop.
- Hugging Face dataset with the full atlas, the atlas token chunks and all result JSON files: [BurnyCoder/ouro-1.4b-neuron-atlas](https://huggingface.co/datasets/BurnyCoder/ouro-1.4b-neuron-atlas), in the collection [Looped-LM neurons](https://huggingface.co/collections/BurnyCoder/looped-lm-neurons-6add603667c872dddf85b800).
- Summary images: [X/Twitter card](figures/summary_x.png), [poster PNG](figures/poster.png) and [PDF](figures/poster.pdf), [steering animation](figures/steering_examples.gif).

## Glossary

| Term | In plain words | Technical meaning |
|---|---|---|
| Looped (recurrent-depth) LM | a model that reuses the same layers several times for each word | a transformer whose layer stack is applied T times with shared weights; Ouro uses T = `total_ut_steps` = 4 |
| Loop (UT step), T | one pass through all 24 layers; T is the number of passes | loop index t ∈ {1..T}; "test-time loops" changes T at inference |
| Layer (L) | one stage of the model | decoder block ℓ ∈ {0..23}; "L18" = layer 18 |
| Neuron (N) | one number inside a layer's feed-forward block | element i of the SwiGLU activation `silu(gate_proj·x) · (up_proj·x)` that enters `down_proj`; "N3066" = index 3066 of 5632 |
| Pole (+ / −) | a neuron can mean one thing when strongly positive and another when strongly negative | activations are signed; the positive and negative tails are studied as separate units (Goodfire) |
| Max-activating (top) contexts | the text snippets where a neuron fires most | top-k windows by activation over the atlas tokens, peak token marked |
| Neuron atlas | a catalog of what every neuron fires on | top-40 contexts over all loops plus top-20 per loop, per neuron and pole, with per-loop statistics, over 8M tokens |
| Peak loop | the loop in which a neuron fires most strongly | the loop of the neuron pole's single strongest atlas activation |
| Dead neuron | a neuron that never fires | max \|a\| over both poles < 1e-3 on all atlas tokens; excluded from screens, nulls and loop statistics |
| Clamp, steering | forcing a neuron to a fixed value while the model writes | overwrite a[ℓ,i,t] := α·max\|a\| at all positions and the chosen loops, via a forward pre-hook on `down_proj` |
| α | how hard the neuron is forced | clamp value as a multiple of the neuron pole's maximum atlas activation; negative α = opposite sign |
| Concept direction | an arrow in a sentence-embedding space pointing toward the neuron's topic | normalize(mean bge-small embedding of the neuron's top contexts − mean embedding of random contexts) |
| Concept score C, ΔC | how much a text is about the neuron's topic, and how much clamping changed that | C = cosine(embedding of the continuation, concept direction); ΔC = C(steered) − C(unsteered), paired by seed |
| d_z | effect size: change divided by its spread | mean of paired differences / SD of paired differences |
| Wilcoxon signed-rank test | checks whether steered beats unsteered across prompts | one-sided nonparametric paired test on per-prompt ΔC |
| Random-neuron null, R | the same test run on random neurons, to see what "any neuron" does | R random alive neurons of the same layer clamped at the same relative α and scored with the candidate's concept direction; empirical p = (1 + #{null ≥ candidate}) / (R + 1) ([Phipson & Smyth 2010](https://arxiv.org/abs/1603.05766)) |
| z-margin | how far the neuron is above the random neurons, in SDs | (candidate statistic − null mean) / null SD (population SD) |
| Holm correction | makes the p-values stricter because several neurons are tested | step-down family-wise error control ([Holm 1979](https://www.jstor.org/stable/4615733)); with R = 100 and K = 5 the smallest Holm permutation p is 5/101 = 0.0495 |
| Bootstrap 95% CI | a range of plausible values for the average | percentile bootstrap over prompts, 10,000 resamples |
| Perplexity ratio | how much less natural the steered text looks to the model | median of steered / unsteered perplexity under the unsteered model; guard ≤ 2 |
| distinct-2 | how repetitive the text is (low = repetitive) | unique bigrams / all bigrams per continuation; guard: median ≥ 0.6 |
| Degeneration | text collapsing into repetition ("ififif…") | concept score maximized by repeated tokens, which perplexity does not penalize |
| Pre-registration | writing down the test before running it | hypotheses, metric, analysis and decision rule committed to git before the confirmatory run ([file](reports/preregistration.md)) |
| Confirmatory / secondary / post hoc / exploratory | how much a result can be trusted as a test | confirmatory = pre-registered decision test; secondary = pre-registered but not part of the decision; post hoc = added afterwards; exploratory = a unit or analysis outside the confirmatory family |
| Discovery / confirm / reserve prompts | separate prompt sets for choosing neurons, testing them and replicating | disjoint splits of WikiText-103 test stems made once with a fixed seed |
| Paired seeds | steered and unsteered texts use the same randomness | identical sampling seeds and batch layout, so ΔC isolates the clamp |
| Specificity | a neuron moves its own topic more than other neurons' topics | matrix of ΔC when steering neuron i and scoring concept j |
| Dose-response | what happens as the clamp gets stronger | ΔC and perplexity ratio over α ∈ {0.5, …, 16} and opposite signs |
| Loop locus | which loop the clamp is applied at | clamp at a single loop t vs at all loops |
| Super-additive | all loops together do much more than the loops one at a time added up | ΔC(all loops) > Σ_t ΔC(loop t only) |
| Self-repair | later loops undo a push made in an earlier loop | share of the injected relative residual displacement still present at the final norm |
| KL divergence | how much the next-word probabilities changed | KL(steered ‖ unsteered) of the next-token distribution, in nats |
| Sandwich RMSNorm, saturation c* | a normalization that caps how much one neuron can change the output | RMSNorm before and after each sublayer bounds the MLP write as c → ∞; c* is the predicted saturation scale |
| Zero-ablation, necessity | switching the neuron off to see if the model needs it | set a = 0 on the neuron's own top contexts and compare the loss increase with R random ablations |
| LLM judge | another AI model grading the texts without knowing which is which | AxBench-style 0–2 concept and fluency ratings by local Qwen3.5-9B ([Wu et al. 2025](https://arxiv.org/abs/2501.17148)) |
| Delphi explanation and detection | an AI writes what a neuron does, then checks if that description picks out the right texts | explainer prompt and detection scoring of [Paulo et al. 2024](https://arxiv.org/abs/2410.13928); score = balanced accuracy |
| Loop-polysemanticity (H4) | the idea that one neuron does different jobs at different loops | lower cross-loop than same-loop detection accuracy of loop-specific explanations |
| Jaccard overlap | how many of the top texts two lists share | \|A ∩ B\| / \|A ∪ B\| of top-20 context sets at two loops |
| Pearson r across loops | whether a neuron's activity at one loop predicts its activity at another | same-token correlation of activations at loops s and t on held-out text |
| Ouro-1.4B-Thinking, SFT | a version of the model fine-tuned for reasoning | supervised fine-tune of Ouro-1.4B with the same architecture; used for replication with the same neuron indices |
| Weight cosine | how much fine-tuning changed a neuron | cosine between a neuron's gate/up/down weight vectors in the two checkpoints |
| Keyword log-mass | whether clamping makes the neuron's topic words more likely | teacher-forced change in log-probability of keyword tokens drawn from the neuron's top contexts |
| Early exit | Ouro can stop looping early; we always run all loops | `early_exit_step = T-1`, so logits always come from the last loop |

## Run matrix

All runs are inference or evaluation runs: no model is trained or fine-tuned in this project. Seeds written "base + n" use the offsets in `run_pipeline.py`. The table is generated from the results metadata.

<!-- BEGIN GENERATED: runs -->
| # | phase | model | intervention | prompts × samples × new tokens | compared against | seed | output (results/Ouro-1.4B/) | status |
|---|---|---|---|---|---|---|---|---|
| 1 | setup_check | Ouro-1.4B | none; loss at T = 1…8 loops | held-out atlas-stream chunks | – | – | setup_check.json | sanity check |
| 2 | build_atlas, audit | Ouro-1.4B | none; read every neuron at every loop | 8M atlas tokens (ATLAS_TOKENS) | – | – | atlas.pt (Hugging Face), loop_structure.json, cross_loop_corr.npz | descriptive |
| 3 | screen_candidates | Ouro-1.4B | clamp α ∈ {1, 2, 4} × max\|a\|, all loops, 200 most coherent of 8000 poles | 25 discovery × 1 × 32 | unsteered | 1234 | screen.json | selection (discovery prompts) |
| 4 | validate_candidates | Ouro-1.4B | top 10 units at their screen α | 100 other discovery × 1 × 48 | unsteered; fluency and degeneracy guards | 1234 + 1 | screen.json | selection (discovery prompts) |
| 5 | confirm_steering | Ouro-1.4B | clamp the K = 5 units at all 4 loops (pre-registered α) | 100 × 3 × 48 (confirm) | unsteered (paired seeds); R = 100 random same-layer neurons on 50 × 1 | 2234 | confirm.json, confirm_examples.jsonl | **confirmatory** |
| 6 | followups: specificity | Ouro-1.4B | steer neuron i, score concept j | 60 confirm × 1 × 48 | off-diagonal concepts | 2234 + 400 | followups.json | post hoc |
| 7 | followups: dose, loop locus, T sweep | Ouro-1.4B | α ∈ {0.5, 1, 2, 4, 8, 16, -1, -4}; single loop t = 1…4; T = 1…8 | 60 confirm × 1 × 48 | all-loop clamp at T = 4 on the same prompts | 2234 + 500 | followups.json | pre-registered secondary (T sweep post hoc) |
| 8 | followups: necessity | Ouro-1.4B | zero the neuron on its own top contexts | 20 contexts | R = 100 random same-layer ablations | 2234 + 500 | followups.json | pre-registered secondary |
| 9 | llm_judge | Ouro-1.4B texts, Qwen3.5-9B judge | method vs unsteered, blind 0–2 ratings | 50 confirm × 1 × 48 | unsteered texts | 2234 | llm_judge.json, llm_judge_texts.json | pre-registered secondary |
| 10 | audit | Ouro-1.4B atlas, Qwen3.5-9B explainer | explain at loop 1 and 4, detect at same / other loop | 150 neurons | shuffled explanation | 1234 | audit.json | H4 (pre-registered) |
| 11 | extras: seed sets | Ouro-1.4B | method | 100 confirm × 1 × 48 per seed set | unsteered | 5234, 6234, 7234 | extras.json | post hoc robustness |
| 12 | extras: α = 0 | Ouro-1.4B | neuron held at 0 at all loops | 60 confirm × 1 × 48 | unsteered | 2234 + 500 | extras.json | post hoc control |
| 13 | extras: keyword log-mass, self-repair | Ouro-1.4B | teacher-forced keyword probability on the seed-set texts; residual displacement left at the output after a single-loop clamp | 100 / 60 confirm prompts, no sampling | unsteered | – | extras.json | post hoc |
| 14 | replicate | Ouro-1.4B-Thinking | same neuron indices, base clamp values and concept directions | 100 × 3 × 48 (confirm) | R = 20 random neurons on 50 × 1 | 4234 | replication.json, replication_examples.jsonl | replication |
| 15 | replicate_fresh | Ouro-1.4B-Thinking | same as run 14 | 100 × 3 × 48 (unused reserve split) | R = 20 random neurons on 50 × 1 | 8234 | replication_fresh.json, replication_fresh_examples.jsonl | replication |
<!-- END GENERATED: runs -->

Sampling uses temperature 0.7 and top-p 0.9 ([pre-registration](reports/preregistration.md)).

## Methodology (summary)

Full details are in [docs/methodology.md](docs/methodology.md). The pre-registration is in [reports/preregistration.md](reports/preregistration.md) and is committed before the confirmatory run.

**Model.** Ouro-1.4B ([model card](https://huggingface.co/ByteDance/Ouro-1.4B), revision `574fa66`):
- 24 decoder layers, d = 2048, 16-head MHA, vocab 49,152, about 1.4B parameters ([config.json](https://huggingface.co/ByteDance/Ouro-1.4B/blob/574fa66cb8bf5abdc979642d01cf2b79b16bfab1/config.json)).
- Trained on 7.7T tokens ([model card](https://huggingface.co/ByteDance/Ouro-1.4B)).
- The whole stack is applied `total_ut_steps = 4` times with shared weights.
- **Sandwich RMSNorm** wraps both attention and MLP, and RMSNorm is applied after every loop.
- An early-exit gate exists. All T loops always run; we set `early_exit_step = T-1`, so the logits always come from the last loop ([modeling_ouro.py](https://huggingface.co/ByteDance/Ouro-1.4B/blob/574fa66cb8bf5abdc979642d01cf2b79b16bfab1/modeling_ouro.py)).
- Replication model: [Ouro-1.4B-Thinking](https://huggingface.co/ByteDance/Ouro-1.4B-Thinking), same architecture.

**Neuron.** The unit is element *i* of the SwiGLU activation that enters `down_proj` in layer ℓ:

```text
a[ℓ, i, t] = silu(gate_proj · x)_i · (up_proj · x)_i          (x = RMSNorm of the residual stream at loop t)
```

- There are 24 × 5632 = 135,168 neurons.
- Activations are **signed**, so each neuron has a positive pole and a negative pole, following Goodfire.
- A forward pre-hook on `down_proj` reads or edits `a`. A per-layer call counter gives the loop index *t*.

**Data.**
- The **neuron atlas** streams documents from [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (sampled with probability 0.9) and [OpenWebMath](https://huggingface.co/datasets/open-web-math/open-web-math) (0.1; the resulting token share was not measured). It uses 8M tokens in 256-token chunks ([FineWeb-Edu paper](https://arxiv.org/abs/2406.17557), [OpenWebMath paper](https://arxiv.org/abs/2310.06786)). Raw text is streamed and never stored; the packed token chunks are cached as uint16 arrays (`cache/tokens_atlas.npy`, 16 MB, and `cache/tokens_eval.npy`).
- **Steering prompts** are 12-token stems from the [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext) *test* split, a different corpus from the atlas text: none of the 750 stems occurs verbatim in the 8M atlas tokens (exact 12-token search, [report 01](reports/01_setup_and_atlas.md)). Memorization of WikiText by Ouro was not tested; it would affect steered and unsteered runs alike.
- Prompts are split once, with a fixed seed, into a **discovery** set (used for selection) and a **confirmatory** set (used only for the pre-registered test).

**Pipeline.**
1. **Atlas.** For every neuron and pole, collect:
   - the top-40 contexts over all loops and positions 4–255 (the first 4 positions of each chunk are skipped);
   - the top-20 contexts at each loop;
   - the loop where the activation peaks;
   - per-loop mean, mean |a|, SD, positive fraction and threshold-exceedance counts (all computed on every 8th batch), plus dead-neuron flags.
   Top-k is computed by streaming `torch.topk` merges on the GPU, following the max-activating-examples practice of [Bills et al. 2023](https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html).
2. **Candidate screen** (discovery data only).
   - From a random pool of 4,000 alive neurons (8,000 poles), rank units by *semantic coherence* of their top-20 contexts: mean pairwise cosine of [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) embeddings.
   - Drop token detectors, units whose most common peak token covers ≥ 50% of the top-20 peaks ([Voita et al. 2023](https://arxiv.org/abs/2309.04827)). Positional neurons were checked only post hoc ([report 07](reports/07_plan_completion.md)).
   - Quick-steer the 200 most coherent units at α ∈ {1, 2, 4} on 25 discovery prompts.
   - Validate the top 10 on 100 other discovery prompts.
   - Keep the K = 5 units with the largest validation d_z among those that pass the fluency (perplexity) and degeneracy (distinct-2) guards (8 of 10 passed).
3. **Labeling.** A local **Qwen3.5** model served by [llama.cpp](https://github.com/ggml-org/llama.cpp) writes one explanation per candidate from its top-20 marked contexts, with the Delphi explainer system prompt (without Delphi's few-shot demonstrations) of [Paulo et al. 2024](https://arxiv.org/abs/2410.13928) ([code](https://github.com/EleutherAI/delphi)). Delphi **detection scoring** with a shuffled-explanation chance control is used in the audit (step 8). Every prompt and output is logged in full.
4. **Steering.** Clamp `a[ℓ,i,t] := α · max|a|` on the neuron's pole, at all positions and all (or one) loops.
   - Sample k = 3 continuations of 48 tokens per prompt.
   - Steered and unsteered runs use **the same sampling seeds** and batch layout (paired design). The random-neuron null runs reuse the seed in a different batch layout, so their pairing with the baseline is not guaranteed bit-exact; unpaired noise can only widen the null.
5. **Primary metric.** The *concept score* is the cosine between the continuation's embedding and the neuron's **contrastive concept direction**: normalize(mean embedding of the neuron's top contexts − mean embedding of random contexts). It involves no LLM, which avoids label circularity.
   - Secondary metrics: an AxBench-style blind LLM judge ([Wu et al. 2025](https://arxiv.org/abs/2501.17148)), perplexity under the unsteered model, distinct-2 lexical diversity per continuation (a per-text variant of [Li et al. 2016](https://arxiv.org/abs/1510.03055)), and a second embedder ([all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)).
6. **Statistics.**
   - A one-sided Wilcoxon signed-rank test vs unsteered.
   - An empirical permutation p-value vs **R = 100 random alive neurons from the same layer** steered at the same relative α ([Phipson & Smyth 2010](https://arxiv.org/abs/1603.05766)). The statistic is mean ΔC on the first 50 prompts, sample 0.
   - Holm correction across candidates ([Holm 1979](https://www.jstor.org/stable/4615733)).
   - Mean ΔC with a percentile-bootstrap 95% CI (10,000 resamples); d_z and matched-pairs rank-biserial r ([Kerby 2014](https://doi.org/10.2466/11.IT.3.1)) as point estimates.
   - Power analysis via `statsmodels` (paired t-test power divided by the Wilcoxon efficiency 3/π, [Hodges & Lehmann 1956](https://doi.org/10.1214/aoms/1177728261)).
   - A pre-registered decision rule that includes a fluency guard (median perplexity ratio ≤ 2) and a degeneracy guard (median steered distinct-2 ≥ 0.6).
7. **Loop dynamics.**
   - Steer at a single loop t ∈ {1..4} to test the "last loop matters most / early injections get rotated away" observation reported for Ouro-1.4B-Thinking ([nesiacel, LessWrong 2026](https://www.lesswrong.com/posts/rzcJMpnehFBD686gj/a-recurrent-llm-is-quite-easy-to-interpret-but-complex-to)).
   - Sweep the test-time loop count T = 1…8.
   - Test the saturation predicted by the sandwich norm: clamping one neuron to a huge value c makes the layer's MLP write tend to `γ ⊙ sign(c)·w_i / rms(w_i)` (γ = gain of `post_attention_layernorm_2`), which is bounded.
8. **Interpretability audit.**
   - Sample 150 neurons (50 per layer tercile).
   - Write explanations at loop 1 and at loop 4.
   - Score each explanation on held-out contexts from the same loop and from the other loop (loop-polysemanticity), with a shuffled-explanation control; compare with paired two-sided Wilcoxon tests ([reports/tables/audit_judge.md](reports/tables/audit_judge.md)).
   - Also compute every neuron's same-token activation correlation between loops on held-out text.
9. **Replication.** Check per-neuron gate/up/down weight cosines between the checkpoints, then re-test the same neuron indices on Ouro-1.4B-Thinking with the base clamp values and concept directions and R = 20 random neurons: once on the confirm prompts (seed +2000) and once on the 100 unused reserve prompts (seed +6000).

## What happens when you run it (data flow)

```mermaid
flowchart LR
  A[FineWeb-Edu + OpenWebMath<br/>streamed, tokenized] --> B[Ouro-1.4B forward<br/>T=4 loops, bf16]
  B -->|down_proj pre-hook| C[Neuron atlas<br/>top-k per pole/loop, stats]
  C --> D[Coherence ranking +<br/>quick steering screen<br/>discovery prompts]
  D --> E[Local Qwen3.5 labels]
  C --> L[LLM audit: loop-1 vs loop-4<br/>explanations + detection scores]
  D --> F[Pre-registration<br/>committed & pushed]
  F --> G[Confirmatory steering<br/>held-out WikiText stems]
  G --> H[Concept score, PPL,<br/>LLM judge, distinct-2]
  H --> I[Wilcoxon + random-neuron null<br/>Holm, bootstrap CIs]
  G --> J[Loop dynamics<br/>single-loop, T sweep]
  G --> R[Replication on<br/>Ouro-1.4B-Thinking]
  I --> K[results/*.json]
  J --> K
  E --> K
  L --> K
  R --> K
  K --> Z[loopneuron.render, model-free:<br/>tables, figures, GIF, X card, poster,<br/>README blocks, GitHub Pages site]
  K --> V[report phase, needs the model:<br/>HTML neuron viewer, per-loop heatmaps]
  K --> P[paper PDF, HF dataset]
```

Each invocation writes a timestamped log, `logs/<YYYYmmdd-HHMMSS>_<name>.log` (name = the `--phase` value, `pipeline` for a full run, or `dryrun`), and prints to the terminal. llama-server output goes to `logs/llama_server.txt`. LLM prompts and outputs are logged in full, never truncated. Results go to `results/<model>/` as JSON, JSONL, NPZ, and the `atlas.pt` torch file.

In order, a full run: (1) checks that Ouro loads and measures its held-out loss for T = 1…8 loops; (2) streams 8M tokens through the model and records every neuron at every loop; (3) screens and validates candidate neurons on discovery prompts and has the local LLM label them; (4) writes the pre-registration, which you commit and push; (5) runs the confirmatory test on held-out prompts; (6) runs the follow-ups, the LLM judge, the audit, the extra analyses and the two replications; (7) renders all tables, figures, summary images, README blocks and the website, and builds the viewer; (8) uploads the dataset to Hugging Face.

## Code architecture

```mermaid
flowchart TB
  RP[run_pipeline.py<br/>phase wrapper] --> CFG[config.py<br/>.env settings]
  RP --> PH0[setup_check] & PH1[build_atlas] & PH2[screen / validate<br/>candidates] & PH3[label + preregister] & PH4[confirm_steering] & PH5[followups + llm_judge] & PH6[audit] & PHX[extras] & PH7[replicate +<br/>replicate_fresh] & PH8[report + publish]
  PH0 --> SN[sanity.py]
  PH1 --> M[model.py] & HK[hooks.py] & DT[data.py] & AT[atlas.py]
  PH2 --> SC[screen.py] --> MT[metrics.py] & ST[steering.py] & CX[contexts.py]
  PH3 --> PR[prereg.py] & AI[autointerp.py]
  PH4 --> CF[confirm.py] --> ST & SS[stats.py]
  PH5 --> EX[experiments.py] & JD[judge.py]
  PH6 --> AU[audit.py] --> AI
  PHX --> XX[extras.py]
  PH7 --> RE[replicate.py] & CF
  AI --> LLM[llm.py + prompts.py<br/>llama-server client]
  JD --> LLM
  PH8 --> RN[render.py<br/>model-free] & VW[viewer.py] & PB[publish.py]
  RN --> HL[headline.py<br/>derived numbers] & PL[plots.py] & PO[posters.py] & SI[site.py +<br/>site_template.html] & RT[reporting.py]
  M --> CFG
  ST --> HK
```

## Features
- Loads Ouro deterministically: pinned revision, fixed exit step, no threshold-based early exit.
- Records and steers neurons per loop, for both poles, through a single hook object. The hook object is verified by unit tests against a manual SwiGLU recomputation.
- Builds a streaming GPU top-k neuron atlas (positive and negative poles, per loop) with dead-neuron and loop-of-max statistics.
- Runs a local, free LLM labeler and judge (Qwen3.5 GGUF via llama.cpp). Outputs are parsed from the published formats (Delphi `[EXPLANATION]:` and `[0,1,...]` lists, AxBench `Rating: [[n]]`), and everything is logged in full.
- Runs a pre-registered confirmatory steering test with paired seeds, random same-layer neuron nulls, Holm correction, bootstrap CIs, and a power analysis.
- Analyzes loop dynamics: single-loop steering, test-time loop sweeps, and saturation predictions.
- Generates a static HTML "microscope" page for each screened candidate pole, with token heatmaps of its top 8 contexts per loop.
- Produces tables, figures, and a paper PDF from the result files (the architecture diagram `figures/ouro_neuron_diagram.svg` is hand-made).
- One model-free command (`python -m loopneuron.render`) regenerates every table, figure, the steering GIF, the X/Twitter card, the poster, the generated README blocks and the interactive website from `results/Ouro-1.4B/`. Every number in those outputs comes from one module, `loopneuron.headline`.
- An interactive GitHub Pages site (Plotly.js) with plain-words and technical explanations for every chart.

## Technologies
- [PyTorch](https://pytorch.org/) 2.14 (CUDA 13.0 wheels, which support Blackwell sm_120)
- [transformers](https://github.com/huggingface/transformers) 4.57.6; the pinned Ouro revision includes the KV-cache fix for transformers>=4.56 ([commit 7ea635b](https://huggingface.co/ByteDance/Ouro-1.4B/commit/7ea635ba1575ae9ab4ae1d83d83e16a6e47fe696)) and fails on 4.54.1
- [datasets](https://github.com/huggingface/datasets) (streaming)
- [sentence-transformers](https://www.sbert.net/) with bge-small-en-v1.5 and all-MiniLM-L6-v2
- [SciPy](https://scipy.org/) and [statsmodels](https://www.statsmodels.org/)
- [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server` running a [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-9B) GGUF, called through the [openai](https://github.com/openai/openai-python) client
- [Matplotlib](https://matplotlib.org/) for figures, the poster and the X card; the GIF is written with Matplotlib's [`PillowWriter`](https://matplotlib.org/stable/api/_as_gen/matplotlib.animation.PillowWriter.html)
- [Plotly.js](https://plotly.com/javascript/) 4.3.1 (loaded from its CDN) for the interactive site, served by [GitHub Pages](https://pages.github.com/)
- [Typst](https://typst.app/) for the paper
- [uv](https://docs.astral.sh/uv/) for the environment

## Installation

Requirements:
- Windows or Linux.
- An NVIDIA GPU with at least 8 GB of VRAM. Development used an RTX 5070 Laptop GPU with 8 GB.
- About 17 GB of free disk (measured breakdown in [docs/setup.md](docs/setup.md#disk-budget)).

To regenerate tables, figures, README blocks and the website from the committed results, a GPU is not needed: `uv sync` is enough.

```bash
git clone https://github.com/BurnyCoder/looped-transformers-llms-neuron-mechanistic-interpretability
```

```bash
cd looped-transformers-llms-neuron-mechanistic-interpretability
```

```bash
uv sync
```

```bash
cp .env.example .env
```

The local labeler/judge is needed only for the labeling, LLM-judge, and audit phases. Steering statistics use the LLM-free concept score. Setup:
1. Download the llama.cpp CUDA build (release b11854) into `tools/llama.cpp/`.
2. Download `Qwen3.5-9B-Q4_K_M.gguf` into `cache/gguf/`.

Exact commands are in [docs/setup.md](docs/setup.md). The pipeline starts and stops `llama-server` itself, on port 8093, after unloading Ouro from the GPU.

## Usage

The model, revision, token budgets, seeds, LLM settings and the disk-safety margin `MIN_FREE_GB` live in `.env` (template: `.env.example`). Some protocol constants are module-level instead: the screening α grid, prompt count and length (`screen.py`), the 50 null prompts (`confirm.py`), the dose grid (`experiments.py`), the 60 follow-up and 50 judge prompts and the replication R = 20 (`run_pipeline.py`).

Run every phase in order:

```bash
uv run python run_pipeline.py
```

The phase order is:
1. setup_check
2. build_atlas
3. screen_candidates
4. validate_candidates
5. label_candidates
6. preregister
7. confirm_steering
8. followups
9. llm_judge
10. audit
11. extras (plan-completion analyses)
12. replicate
13. replicate_fresh
14. report
15. publish

Notes on running it:
- `build_atlas` skips work if a finished `atlas.pt` exists. Other phases recompute.
- `confirm_steering` refuses to run until `reports/preregistration.md` has a git commit and no uncommitted changes (it does not check that it was pushed, nor `results/Ouro-1.4B/candidates.json`). Commit and push it after `preregister`, then continue with `--phase confirm_steering` and the later phases.
- The committed `reports/preregistration.md` and `candidates.json` contain hand-added parts that `prereg.py` does not write: the exploratory unit L19 N3901 (`candidates.json["exploratory"]`) and the amendment log. Re-running `preregister` would drop the exploratory unit from the follow-ups.
- `publish` uploads to the Hugging Face dataset named in `run_pipeline.py`. Change `HF_DATASET` to your own repo before using it.

Smoke-test all phases except `publish` on small atlas, screen and null budgets (outputs go to `results/Ouro-1.4B-dryrun/`; the pre-registration check is skipped):

```bash
uv run python run_pipeline.py --dry-run
```

Run a single phase:

```bash
uv run python run_pipeline.py --phase build_atlas
```

Regenerate every table, figure, summary image, generated README block and `docs/index.html` from the result files (no GPU, no model download; the `report` phase runs the same step):

```bash
uv run python -m loopneuron.render
```

Text between `<!-- BEGIN GENERATED: … -->` and `<!-- END GENERATED: … -->` in this README is overwritten by that command. Edit `src/loopneuron/reporting.py` instead.

Run the unit tests. GPU tests are marked `gpu`:

```bash
uv run pytest -q
```

## Reproducibility
- **Pinned models.** Ouro-1.4B revision `574fa66cb8bf5abdc979642d01cf2b79b16bfab1` and Ouro-1.4B-Thinking revision `3aaa2224253a92ca45cf2e3d427c360e1ef9c93d` (`.env.example`).
- **Pinned environment.** `uv.lock` fixes every Python dependency; `uv sync` reproduces it.
- **Seeds.** The master seed is `SEED` in `.env`; every run's seed is listed in the [run matrix](#run-matrix). Steered and unsteered generations share seeds (paired design).
- **Committed results.** Every result file except `atlas.pt` is in `results/Ouro-1.4B/`. `atlas.pt` and the atlas token chunks are on [Hugging Face](https://huggingface.co/datasets/BurnyCoder/ouro-1.4b-neuron-atlas).
- **Derived outputs.** `uv run python -m loopneuron.render` rebuilds all tables, figures, README blocks and the website from those files, without a GPU.
- **Logs.** Every phase log, with every LLM prompt and output in full, is written to `logs/`.
- **Hardware.** One RTX 5070 Laptop GPU (8 GB). Sampled text may differ in detail on other GPUs, drivers or library versions, because bf16 GPU kernels are not guaranteed to be bitwise identical across them.
- **Pre-registration.** [reports/preregistration.md](reports/preregistration.md) was committed before the confirmatory run, and `confirm_steering` checks that it is committed and unchanged.

## Repository layout
```
run_pipeline.py        # one wrapper calling the named phases
src/loopneuron/        # config, logging_utils, model, hooks, data, atlas, contexts, metrics, steering, screen, prereg,
                       # confirm, experiments, extras, judge, audit, replicate, llm, prompts, autointerp, stats, sanity,
                       # plots, viewer, reporting, publish; headline (derived numbers), posters (X card, poster),
                       # site + site_template.html (interactive website), render (one model-free render command)
tests/                 # pytest unit tests (hooks vs manual SwiGLU, KV cache, top-k vs brute force, stats, steering logic, reporting, site)
data/prompts/          # discovery / confirm / reserve prompt splits (WikiText-103 test stems)
results/Ouro-1.4B/     # result JSON/JSONL/NPZ files (atlas.pt is gitignored and published on Hugging Face)
cache/                 # token chunks and the GGUF (gitignored; tokens_atlas.npy is published on Hugging Face)
figures/               # figures, GIF, X card and poster generated from the results, plus the hand-made architecture diagram
reports/               # summary, pre-registration, per-experiment reports, generated tables
docs/                  # methodology, setup, interactive site (docs/index.html), neuron viewer (docs/viewer/)
paper/                 # Typst source + PDF (build: uv run python paper/build.py)
logs/                  # timestamped phase logs incl. every LLM prompt/output
```

## To-do

Next steps, taken from the paper's limitations:
- [ ] Estimate how common steerable neurons are, by running the confirmatory protocol on an unselected random sample of neurons (the current claims are existence claims about 5 selected neurons).
- [ ] Use a larger random-neuron null (R) so the permutation p-value can go below the Holm floor of R = 100, K = 5.
- [ ] Save generated text for the random-neuron null, the opposite-sign and α = 0 controls, and the single-loop and T-sweep ablations, so they can be shown as examples.
- [ ] Human evaluation of concept presence and fluency, alongside the embedding score and the small local judge.
- [ ] Clamp at natural activation ranges, or only on generated tokens rather than the prompt, to find lower-cost steering.
- [ ] Pre-register the follow-ups with more prompts and samples, and adjust the ablation p-values for multiplicity.
- [ ] Build a larger atlas (100M tokens, as in Goodfire) to sample rare features.
- [ ] Re-run the H4 audit with a stronger explainer model and all loop pairs.
- [ ] Apply a positional-neuron filter before selection (it was checked only post hoc).
- [ ] Extend to Ouro-2.6B (needs more than an 8 GB GPU) and to other looped models.

## Related work
- **Goodfire, *Neural Networks Are Already Clean*** (2026): raw-neuron reading, poles, steering, random same-layer controls. https://already-clean.goodfire.com/
- **Zhu et al., *Scaling Latent Reasoning via Looped Language Models*** (Ouro, 2025). https://arxiv.org/abs/2510.25741
- **Blayney, Arroyo et al., *A Mechanistic Analysis of Looped Reasoning Language Models*** (2026): cyclic fixed points and stages of inference in looped LMs. https://arxiv.org/abs/2604.11791
- **Residual-direction steering of Ouro across loops**, done with directions rather than single neurons:
  - nesiacel (LessWrong, 2026). https://www.lesswrong.com/posts/rzcJMpnehFBD686gj/a-recurrent-llm-is-quite-easy-to-interpret-but-complex-to
  - Suiche (2026), *Steering a Loop: Control Vectors Meet the Looped Transformer* (per-pass refusal directions in Nanbeige4.2-3B and, in a follow-up section, Ouro-2.6B). https://msuiche.com/posts/abliterating-a-loop-control-vectors-meet-the-looped-transformer/
- **Neuron description at scale:**
  - Transluce, *Scaling Automatic Neuron Description* (Choi et al. 2024): https://transluce.org/neuron-descriptions
  - Gur-Arieh et al. 2025, output-centric feature descriptions: https://arxiv.org/abs/2501.08319
- **Looped-LM steering, negative results:** Kirin 2026, *Operational Proto-Introspection in Looped Language Models* (readouts help, directional steering does not, in Ouro-RLTT): https://arxiv.org/abs/2607.18553
- **Neuron studies:**
  - Gurnee et al. 2024, universal neurons: https://arxiv.org/abs/2401.12181
  - Gerstner & Schütze 2025, gated neurons' input-output functionality: https://arxiv.org/abs/2505.17936
  - Stolfo et al. 2024, confidence-regulation neurons: https://arxiv.org/abs/2406.16254
  - Geva et al. 2022, FFN value vectors: https://arxiv.org/abs/2203.14680
- **Steering evaluation:**
  - AxBench: https://arxiv.org/abs/2501.17148
  - ActAdd: https://arxiv.org/abs/2308.10248
- **Methodology:**
  - Lones, *How to avoid machine learning pitfalls*: https://arxiv.org/abs/2108.02497
  - NeurIPS paper checklist: https://neurips.cc/public/guides/PaperChecklist

## Citation

```bibtex
@misc{burian2026loopedneurons,
  author       = {Burian, Libor},
  title        = {Neurons of a Looped Language Model: Neuron-Level Interpretability and Causal Steering of {Ouro-1.4B}},
  year         = {2026},
  organization = {Hypercurious Lab},
  howpublished = {\url{https://github.com/BurnyCoder/looped-transformers-llms-neuron-mechanistic-interpretability}}
}
```

## License
The code is MIT. Third-party components keep their own licenses: Ouro weights Apache-2.0 ([model card](https://huggingface.co/ByteDance/Ouro-1.4B)); Qwen3.5 weights Apache-2.0 ([model card](https://huggingface.co/Qwen/Qwen3.5-9B)); bge-small-en-v1.5 MIT; all-MiniLM-L6-v2 Apache-2.0; FineWeb-Edu and OpenWebMath ODC-By 1.0 plus the [Common Crawl Terms of Use](https://commoncrawl.org/terms-of-use) (the published `tokens_atlas.npy` and decoded contexts derive from them); WikiText CC BY-SA 3.0 (its card also lists GFDL).
