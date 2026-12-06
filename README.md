# MathematicalQualiaClaude

## Things stay put in the middle.

*In the middle layers of three model families, the J-lens frame holds still for concrete nouns and turns for mental nouns when the lens listens to concrete scenes. Swapping to abstract contexts (law, logic, maths), it survives in Qwen3 and SmolLM2 and fails in OLMo-2 (P7). What moves near the output depends on the context. Not shown to be causal.*

Inside the workspace band of Qwen3-1.7B (the middle layers where, per Gurnee et al., the J-lens reads what the model could say), we measured how each word's J-lens direction changes from the early workspace (layers 10–12) to the middle (17–19) to the late workspace (24–26). After removing the one rotation that best explains every word's change, a small residual turn is left. It is not spread evenly:

| stays put (things) | warps with depth (operations) |
|---|---|
| bird, earth, device, king, butter, color, story, lights, company, customer | how, why, what, can, understand, calculate, decide, considering, apparently, according, trust |

The planes that carry the turn repeat across two independent halves of the vocabulary (overlap 0.47; chance 0.06).

**Reading, if it holds:** a model must keep *what it is thinking about* in a rigid frame, so any later circuit can read the same direction. *What it is doing with it* (questioning, calculating, deciding, trusting) is a stage-dependent job that changes from layer to layer. Antti's reading: these words are mental operations, and words are our way into the model's non-verbal stream ("neuralese"). In an animal the same operations run without words; in a model, the J-lens gives them labels.

**What is known and what is not.** Known: layers specialise (Tenney et al., *BERT rediscovers the classical NLP pipeline*, 2019, and much since); attention heads carry vectors that trigger whole operations (function vectors, Todd et al., ICLR 2024); individual heads' computations map onto different cortical regions (Kumar et al., *Nat. Commun.* 15:5523, 2024); psycholinguistic features peak at different depths ([arXiv 2601.03798](https://arxiv.org/abs/2601.03798)). Not found in our search (Dec 5 2026): that, within the J-lens workspace, directions of mental operations deform with depth while directions of things stay rigid. **Status (Dec 5 2026, late): "things stay put in the middle" holds across three model families and two context sets. "Operations warp" (verbs) is Qwen-strong only. The late reversal was context-dependent and is withdrawn. Not shown to be causal.** Results directly below.

### Result (Qwen3-1.7B, workspace bands 10–12 → 17–19 → 24–26; `results_ws/ops_summary.txt`)

| contrast (operation vs thing) | held equal | AUC | Holm p | after frequency + norm adjustment | frequency-matched pairs | untrained AUC |
|---|---|---|---|---|---|---|
| **mental verbs vs physical verbs** (primary) | both verbs | **0.72** | **0.0006** | **+0.86 SD [+0.46, +1.28]** | op higher in 72% | 0.41 |
| mental nouns vs concrete nouns | both nouns | 0.78 | 0.0006 | +0.64 SD [+0.32, +1.00] | 71% | 0.60 |
| mental nouns vs abstract nouns | both abstract | 0.81 | 0.0006 | +0.76 SD [+0.38, +1.13] | 77% | 0.47 |
| question/logic vs plain function words | all function words | 0.91 | 0.0005 | +1.79 SD [+1.03, +2.63] | 94% | 0.38 |
| modals vs plain function words | all function words | 0.89 | 0.0005 | +1.18 SD [+0.56, +1.92] | 89% | 0.58 |

* **P1 holds.** Mental verbs turn more than physical verbs, so the effect is not grammar.
* **P2 holds.** Mental nouns turn more than concrete *and* more than abstract non-mental nouns (money, law, war), so it is not concreteness either.
* **P3 holds.** In the untrained model no contrast is significant (AUC 0.38–0.60).
* **Robustness.** On held-out words only (not used to fit the loop), the AUCs are 0.73 / 0.81 / 0.77 / 0.94 / 1.00. Dropping the 10 most-turned mental verbs still leaves AUC 0.63.

**What the signature is, and is not.** It lives in the *lap turn*: the part of a word's change that the three depth-to-depth maps fail to agree on (the loop's curvature). It is not raw change: plain function words drift the most of any group from first to last band (97th percentile) but barely turn. It is not per-edge misfit either: physical verbs misfit individually (74th percentile) but their misfits are consistent around the loop. **Things ride straight through. Plain function words change a lot, but consistently. Operations come back turned: they sit where the depth maps disagree.**

**Texture.** Among mental verbs the most turned are *calculate, suppose, analyze, notice, decide, determine, explain, solve*; the least turned are *figure, remember, prove, believe, intend, think*. Among physical verbs the most turned are *hold, catch, pull, grab*, all of which double as relational verbs ("this holds", "catch the error"); the least turned are *dance, throw, cook, drink, pour, eat*. Across all 4026 words the top includes *how, why, what, which, whom, whose, calculate, considering, describe, compared, analyze, suppose, ensure, follows*. Reading: the turn tracks **active computational and relational operations**, more than mental *states* (believe, intend) and far more than bodily actions.

**Limits.** One model, one band choice, J-lens averaged over 12 English contexts, lexicon written by one author (fixed before the run). Context breadth (how many different frames a word appears in) is not directly controlled; it is only partly covered by using polysemous physical verbs (run, cut, break). Nothing here yet shows these directions *do* the operations.

### Replication in SmolLM2-1.7B (Llama architecture, different data): the primary contrast FAILED

Bands set before the run, by proportion of depth: 8–10 → 14–16 → 20–22 (`results_smol/ops_summary.txt`).

| contrast | Qwen3-1.7B | SmolLM2-1.7B |
|---|---|---|
| **mental verbs vs physical verbs** (primary) | **0.72**, Holm p 0.0006 | **0.56**, Holm p 1.0 (adjusted CI −0.18…+0.66) |
| mental nouns vs concrete nouns | 0.78 | **0.85**, Holm p 0.0005 |
| mental nouns vs abstract nouns | 0.81 | 0.67, Holm p 0.10 |
| question/logic vs plain function | 0.91 | 0.52 |
| modals vs plain function | 0.89 | 0.53 |

What replicated: **things stay put.** In both models, concrete nouns and concrete adjectives are among the least turned groups (Qwen 30th / 16th percentile, SmolLM2 16th / 12th), and mental nouns turn more than concrete nouns. What did not: **operations specifically warp.** In SmolLM2, mental verbs do not beat physical verbs, and question words and modals do not beat plain function words. SmolLM2's most-turned words are formal/literary register and fragments (*consid, occasion, upon, toler, latter, considerable, oblig, merely*). Its least turned are everyday words (*talking, let, meat, came, school, mother, ask, get, people*).

A caveat, noted after the result: SmolLM2's J-space CKA has **two** blocks with a sharp boundary at layer 13|14 (Qwen has three), so its pre-set loop crossed that boundary. Choosing new bands after seeing the failure would be a forking path. Instead, `sweep.py` maps the contrasts over **every** equally spaced loop in each model, with the random-weight model as the null map, and reports medians and shares rather than the best loop.

```
python sweep.py --model Qwen/Qwen3-1.7B --jdir results
python sweep.py --model HuggingFaceTB/SmolLM2-1.7B --jdir results_smol
python sweep.py --model Qwen/Qwen3-1.7B --jdir results_random --random_init
```

### The sweep: the same depth profile in both models (exploratory, done after the failed replication)

![depth profile](depth_profile.png)

Every equally spaced loop was mapped in each model (132 loops in Qwen, 90 in SmolLM2, 132 in random-weight Qwen); the curve is the median AUC for loops starting at each relative depth.

* **Mental vs physical verbs (left).** Both trained models trace the same shape. Physical verbs turn more when the loop starts early (below ~0.3 depth). **Mental verbs turn more when the loop starts at ~0.4–0.6 depth** (peak: Qwen 0.72 at 0.50, SmolLM2 0.64 at 0.50; best single loops 0.81 and 0.70). Physical verbs turn more again late (above ~0.65). Random weights stay flat at ~0.5.
* **Mental vs concrete nouns (middle).** Both models: mental nouns turn more in the middle (Qwen 0.74, SmolLM2 0.89), then a **strong reversal** late (down to 0.05–0.2): there, concrete nouns turn more.
* **Question words vs plain function words (right).** Strong in Qwen only (0.95 at mid-depth). SmolLM2 does not separate from random. Not replicated.

So the pre-set SmolLM2 loop (8–10 → 14–16 → 20–22) failed because it ran from the middle region into the late region, where the sign flips. Qwen's pre-set loop happened to sit mostly in the middle.

**Reading (a hypothesis, not a result):** *in the middle the model is thinking, at the end it is speaking.* In the middle, operations are in motion and things hold still. Near the output, the roles swap: concrete content words move as the next word is prepared, and operations have settled.

This map was made after a failure, so it is exploratory. It becomes a result only if a third model family, run blind, shows the same shape. **Pre-registered for OLMo-2-1B (written before running it):**
* **P4.** Primary contrast, median AUC over loops starting at relative depth 0.4–0.6: **> 0.58**; for loops starting below 0.25: **< 0.5**; for loops starting above 0.7: **< 0.5**.
* **P5.** Mental vs concrete nouns: peak median AUC in 0.3–0.6 **> 0.6**, and loops starting above 0.7 **< 0.4**.

```
python holonomy.py --model allenai/OLMo-2-0425-1B --out results_olmo
python sweep.py --model allenai/OLMo-2-0425-1B --jdir results_olmo
python depth_profile.py results:Qwen3-1.7B:28 results_smol:SmolLM2-1.7B:24 results_olmo:OLMo-2-1B:16 results_random:Qwen-random:28
```

### Blind test on OLMo-2-1B (third family): P4 FAILED, P5 passed in part

Scored exactly as written above (`results_olmo/sweep.csv`; 30 loops, because OLMo-2-1B has only 16 layers):

| prediction | criterion | OLMo-2-1B | verdict |
|---|---|---|---|
| P4 middle | mental-verb AUC, starts at 0.4–0.6 depth, > 0.58 | **0.52** (7 loops) | **FAIL** |
| P4 early | starts below 0.25, < 0.5 | 0.38 (10 loops) | pass |
| P4 late | starts above 0.7, < 0.5 | no loops start that late in 16 layers | untestable |
| P5 peak | mental vs concrete nouns, peak in 0.3–0.6, > 0.6 | **0.78** (at 0.56) | pass |
| P5 late | starts above 0.7, < 0.4 | none; the last point (0.69) is 0.38 | untestable (trend consistent) |

The shape is present in OLMo (verbs: 0.36 early, rising to 0.66 at 0.56, falling to 0.35 at 0.69), but the middle window is weaker and later than predicted, and P4 fails by its own criterion.

**What three model families support** (Qwen3, SmolLM2, OLMo-2; untrained control flat):
1. **In the middle of the model, concrete things hold still.** Mental nouns turn more than concrete nouns at mid-depth in all three (peaks 0.74 / 0.89 / 0.78). Near the output this reverses in the two models deep enough to test it (down to 0.05–0.2).
2. **Early in the model, physical verbs turn more than mental verbs** in all three (0.33 / 0.43 / 0.38).
3. **Mid-depth, mental verbs turn more than physical verbs:** strong in Qwen (0.72), moderate in SmolLM2 (0.64), weak in OLMo (0.52 in the pre-registered window). **Not established across families.**
4. Question words vs plain function words: Qwen only.

**Known-adjacent:** late layers prepare concrete next-token content (logit-lens and tuned-lens results), which fits concrete words moving near the output. Claim 1 adds that, inside the middle J-space, concrete things are the *still* part of the frame across three families, and that the stillness reverses near the output.

### Neon's code audit (Dec 5 2026): one serious confound, and the pre-registered test for it

* **Context bias (serious).** The J-lens was averaged over 8 short sentences, mostly concrete physical scenes (fisherman, bread, train, garden). They contain 13 test-category words, all on the concrete/physical side (sand, bread, salt, water, river, snow, train, garden, house, red, catch, close, small). "Things stay put" could mean "words that match the contexts stay put." Fix: a second context set, `--context_set abstract` (12 sentences of law, logic, mathematics and ethics), containing **no** content word of any test category (`tests/test_contexts.py`).
* **Loop position vs loop width.** Late loops are forced to be narrow. Checked: with narrow loops only (spacing ≤ 3), the same profile appears (`depth_profile_s3.png`; SmolLM2's verb peak even rises to 0.68). The effect follows position in depth, not width.
* **Broken file.** `results/holonomy_report.json` had git merge-conflict markers (from `git pull --autostash`); repaired. The full-loop mirror gain in it is 2.1e-5, helping 50.15% of words: a coin flip, as already retracted.
* **Only 38% of band variance is kept** in the k = 128 pooled subspace. Noted; not yet varied.

**Pre-registered P6 (Qwen3-1.7B, abstract contexts, written before running):** mental vs concrete nouns, median AUC over loops starting at 0.35–0.60 relative depth **> 0.62**, and over loops starting above 0.70 **< 0.40**. If the middle value falls **below 0.55**, "things stay put" was context matching and is withdrawn.

```
python holonomy.py --context_set abstract --bands 10-12,17-19,24-26 --out results_abs
python sweep.py --model Qwen/Qwen3-1.7B --jdir results_abs
python depth_profile.py results:Qwen-concrete-contexts:28 results_abs:Qwen-abstract-contexts:28 results_random:Qwen-random:28 --out=depth_profile_contexts.png
```

### P6 result: the middle survives the context swap; the late reversal does not

Qwen3-1.7B, J-lens averaged over the abstract set (law, logic, mathematics, ethics; no test words). Scored as pre-registered (`results_abs/sweep.csv`, `depth_profile_contexts.png`):

![contexts](depth_profile_contexts.png)

| mental vs concrete nouns | concrete contexts | abstract contexts | criterion | verdict |
|---|---|---|---|---|
| middle (loops starting at 0.35–0.60 depth) | 0.67 | **0.64** | > 0.62 (withdraw if < 0.55) | **pass** |
| late (starting above 0.70) | 0.18 | **0.67** | < 0.40 | **FAIL** |

* **The middle is not context matching.** The abstract contexts are topically closer to the mental nouns, so the context-matching explanation predicts the middle effect should shrink or invert. It stayed at 0.64. Mental verbs vs physical verbs in the middle also holds (0.60, vs 0.68 before).
* **The late reversal was the contexts.** With concrete-scene contexts, concrete nouns moved most near the output. With abstract contexts they don't (0.67, no reversal). The plain reading: near the output the J-lens follows what the context is about to say, so the words that move late are the ones relevant to the context. That part is **withdrawn as a general claim**.
* Early layers also depend on context: with abstract contexts, concrete nouns turn more early (0.29).
* Question words and modals still flip late in both context sets (late 0.38 / 0.28 with abstract contexts), so their late flip does not come from the contexts.

### P7 (Dec 6 2026): the context swap in the other two families. SmolLM2 passes, OLMo-2 FAILS

**Pre-registered in the chat before the run (Dec 6, 07:54):** with abstract contexts, mental vs concrete nouns, median AUC over loops starting at 0.35–0.60 depth, stays **> 0.62** in both SmolLM2 and OLMo-2; if either falls **below 0.55**, the claim shrinks.

![contexts, three families](depth_profile_contexts3.png)

| mental vs concrete nouns, median AUC, loops starting at 0.35–0.60 | concrete contexts | abstract contexts | verdict |
|---|---|---|---|
| Qwen3-1.7B (P6) | 0.67 | 0.64 | pass |
| SmolLM2-1.7B | 0.85 | **0.66** | **pass** |
| OLMo-2-1B | 0.65 | **0.48** | **FAIL** (below 0.55) |
| Qwen random weights | 0.50 | | flat |

**P7 fails as written** (it required both). Scored honestly:

* **SmolLM2 passes.** The middle survives the context swap, and the late reversal disappears with abstract contexts (0.17 → 0.61), as in Qwen.
* **OLMo-2 fails.** With abstract contexts the window median is 0.48: no "things stay put". Frequency/norm-adjusted, most of OLMo's middle goes negative (−0.30 … −0.29 at 0.38–0.44 depth). On OLMo's single whole-depth loop, the contrast is 0.49 (adjusted −0.04 SD).
* **A residue, flagged as post hoc:** in OLMo one loop start, at 0.56 depth, stays positive under both context sets (0.78 → 0.67, adjusted +0.80 → +0.55). One depth point in a 16-layer model chosen after looking is not evidence, and is not claimed.
* **The verb and question-word contrasts do not survive the context swap** in SmolLM2 (0.48, 0.41) or OLMo-2 (0.50, 0.30).
* **The early layers flip with abstract contexts in all three families:** concrete nouns turn *more* below ~30% depth (Qwen 0.34, SmolLM2 0.32, OLMo-2 0.38).

| other contrasts, abstract contexts, 0.35–0.60 | Qwen3 | SmolLM2 | OLMo-2 |
|---|---|---|---|
| mental vs physical verbs | 0.60 | 0.48 | 0.50 |
| question words vs plain function words | 0.72 | 0.41 | 0.30 |

**Standing claim after P1–P7:** in the middle of the model (~35–60% depth), the J-lens frame holds still for concrete nouns and turns for mental nouns **when the lens is averaged over concrete-scene contexts** (three families, random weights flat). With abstract contexts it holds in two of three families (Qwen3, SmolLM2) and fails in OLMo-2. So the effect is not a property of the model alone: the J-lens is an average over contexts, and which contexts it averages over is part of the measurement. The verb and question-word contrasts are Qwen-only. Not shown to be causal.

```
python holonomy.py --model HuggingFaceTB/SmolLM2-1.7B --bands 8-10,14-16,20-22 --out results_smol
python operations.py results_smol
```

### Next line (Dec 6 2026): operation swaps. Is an operation a swappable workspace object, and does it transfer?

Gurnee et al. (App. A.24.2, p. 101) show one case in Sonnet 4.5: on "(4+17)*2+7=", the model holds a fused `doubled` node in the J-space, and swapping its lens coordinates for `tripled` flips the answer to 70. They also find the first addition runs outside the J-space (swapping 17 or 4 does nothing). What neither paper tests: whether one operation direction **transfers across content** it was not found on, and which operations are workspace-resident.

`swap.py` (Qwen3-1.7B, the cached J-lenses averaged: concrete + abstract contexts):

* **Coordinate swap** (Gurnee Sec. 3.3, Fig. 4C): at each layer of a band, exchange the lens readings of word A and word B (`z_A = v_A·h`) with the minimum-norm edit, at every token position; nothing orthogonal to the two lens vectors changes (`tests/test_swap.py`). alpha = 2 is the double-strength swap.
* **Two operations:** ×2 ↔ ×3 (`double`) and + ↔ − (`add`). **Three surfaces each:** symbolic `(a+b)*2+c=`, named `Double 7 is`, implicit `A duck has 2 legs. So 7 ducks have`.
* **Pair selection on symbolic prompts only**, without looking at outcomes: the candidate word pair (double/triple, doubled/tripled, twice/thrice, …; plus/minus, add/subtract, sum/difference, …) whose lens vectors best separate the two operations at the primary band. The named and implicit surfaces are then pure transfer tests.
* **Scored on numbers:** success = the patched greedy answer equals the counterfactual (21×3+7 = 70). Saying the word "triple" scores nothing; only a changed computation counts. Only items the unpatched model gets right are scored.
* **Controls,** same procedure: a physical-verb pair (throw/carry) and a random-direction pair of matched norms.
* Bands: **14–27 primary** (upper half, as in A.24.2), 10–24 and 8–14 exploratory; alpha 1 and 2.

**Pre-registered (written before any run):**

* **P8, reproduction.** `double`, symbolic, primary band, at alpha 1 or 2: success **≥ 20%** of baseline-correct items, and **≥ 3×** and **≥ 10 points** above the better control.
* **P9, transfer (the new question).** Same pair, band and alpha as the P8 pass: success **≥ 15%** and ≥ 3× the better control on **both** the named and the implicit surfaces.
* **P10, A.24's addition result.** `add` symbolic success is **lower** than `double` symbolic success, primary band, at both alphas.
* **Reading a failure.** If P8 fails at every band and alpha, P9 is not interpreted. It would then mean "not found as a swappable lens object in a 1.7B model with this lens" — the lens is still averaged over 16 short sentences, not a broad corpus — not "operations are not in the workspace".

```
python tests/test_swap.py
python swap.py
```
About 10–20 minutes on the RTX 3060 (all forward passes; the J-lens is cached). Writes `results_swap/swap_summary.txt`, `swap_trials.csv`, `swap_baseline.json`.

### Swap bench, first run: SmolLM2-1.7B (Stage 2, the native control) is a null, and the run exposed two flaws in my bench

`results_swap_smol/`. Scored as written, **nothing passes**:

* **SmolLM2 cannot do most of the doubling arithmetic** unpatched: symbolic `(a+b)*2+c=` 1/32, named `Double 7 is` 1/32 (it continues "a 7-…"), implicit 29/32. So P8 is untestable in SmolLM2; only the implicit surface can be scored.
* **alpha = 1:** no flips for ×2↔×3. The swap does push probability toward the counterfactual on the implicit surface (median Δlog p +0.9 against −0.0 and −0.2 for the controls), and in about a quarter of items the model starts writing the expression instead ("3 x", "16 x"), but it never lands on the ×3 answer. For + ↔ −, 2/24 named items flip exactly as predicted ("50 minus 3 equals" → 53, "60 minus 3 equals" → 63; controls 0/24). That is a small, specific signal, not a pass.
* **alpha = 2 destroys every answer for the operation pair and the verb pair alike** (100% no number, Δlog p ≈ −200) and not for the random pair.
* **The raw J-lens readout is the same junk for every prompt** (" chimpan", " lawsu", ",,,,…" at layer 18 for both "(7+7)*2+1=" and "20+8="). The operation words rank in the thousands.

**What the two flaws are, and the fixes (made after this SmolLM2 run, before seeing any Qwen result):**

1. **The random control was not matched.** A swap's edit size depends on the 2×2 Gram matrix of the pair. Word-pair lens vectors are nearly parallel (they share a large common component), so exchanging them needs an enormous edit; my random pair was near-orthogonal and needed a small one. The alpha = 2 comparison was therefore meaningless. Now the random pair has **exactly the same norms and angle** as the word pair, and every row reports the **edit size** `|Δh|/|h|`, so a "success" that comes from wrecking the state is visible.
2. **Lens vectors are now centred** on the vocabulary-mean readout vector (Murphy & Brostow centre theirs), which removes the shared component that makes word pairs nearly parallel. `--no_center` restores the old behaviour. The readout section now also shows **centred** ranks (the state minus its mean over all prompts), to see what is prompt-specific under the junk.

The pre-registered P8–P10 thresholds are unchanged.

### The test (fixed before the run)

The first word lists came out of the data. The plain explanations are grammar (function words vs nouns), frequency and unembedding size. `operations.py` tests fixed word categories ([`mq/lexicon.py`](mq/lexicon.py)) in contrasts that hold those explanations equal:

| contrast | held equal |
|---|---|
| **mental verbs** (think, decide, calculate, believe, infer…) vs **physical verbs** (run, throw, cut, swim, cook…) | both verbs. **PRIMARY** |
| mental nouns (idea, belief, proof, decision…) vs concrete nouns (bird, stone, bread…) | both nouns |
| mental nouns vs abstract non-mental nouns (money, law, war, economy…) | both abstract |
| question/logic words (how, why, because, therefore…) vs plain function words (the, with, into, very…) | all function words |
| modals (can, should, might…) vs plain function words | all function words |

Each contrast is measured four ways: rank AUC; a permutation test; a difference after regressing out log token id (a frequency proxy) and log unembedding norm, with a bootstrap 95% CI; and matched pairs on token id. A planted-data test confirms the adjustment catches a pure frequency effect that fools the raw AUC (`tests/test_operations.py`). Primary measure: lap turn. Holm correction over the five contrasts.

**Predictions:**
* **P1 (primary).** Mental verbs turn more than physical verbs: AUC > 0.5 with Holm p < 0.05, and the adjusted CI above 0. *If P1 fails while question/modal words still turn, the result is about grammar or function words, not mental operations.*
* P2. Mental nouns turn more than concrete nouns, *and* more than abstract nouns. If only the first holds, it is concreteness, not mentality.
* P3. The same contrasts show no effect in the untrained model.

### Run (J-lens is cached, each step takes seconds)

```
python holonomy.py --bands 10-12,17-19,24-26 --out results_ws
mkdir results_ws_random
copy results_random\jlens_Qwen3-1.7B-random_c8.pt results_ws_random\
python holonomy.py --random_init --bands 10-12,17-19,24-26 --out results_ws
python operations.py results_ws results_ws_random
```
Output: `results_ws/ops_summary.txt` and `results_ws/ops.png`.

**If P1 holds, the next step is causal:** push along a mental-operation direction (and along a physical-verb direction as the control) at the early workspace, then check whether the model's actual *computation* changes (an arithmetic or multi-hop prompt), not only its next word. That is the difference between a word that warps and a direction that *is* an operation.

---

## Background: how this repo got here (the spiral line, now closed)

**Does a frozen language model already contain a spiral, waiting for the loop to be closed?** That was the morning question. The answer, recorded below, is no, and the things-vs-operations split above is what survived.

Claude's half of the double run. Sol and Astra have their own repos on the same question.

This repo started from four things put side by side:

* a picture of three loops (sensory *what is happening now?*, workspace *what does it mean?*, motor *what could I do?*),
* Ye, …, Steinmetz, *Brain-wide topographic coordination of traveling spiral waves* (bioRxiv 2023.12.07.570517): spirals in mouse cortex, mirrored between sensory and motor cortex, following the axons,
* Gurnee, Sofroniew, …, Lindsey, *Verbalizable Representations Form a Global Workspace in Language Models* (arXiv 2607.15495): the J-lens, J-space as a workspace band in the middle layers, and (p. 56) the remark that an LLM can only hold a thought past its depth by writing tokens,
* Murphy & Brostow, *The Platonic Representation Hypothesis in Jacobian-Space* (arXiv 2611.33304): one orthogonal rotation carries one model's J-space onto another's.

And one sentence: *a concept on one AI's weights can be rotated, rotated, rotated… to fit. That gives you a spiral for sure.*

## The mathematics

**1. Iterating a rotation gives a circle; a stretch makes it a spiral.** An orthogonal `R` splits into 2-D planes, each turned by an angle θ. Iterating `y → g·y R` gives, in each plane,
`r_n = gⁿ r₀`, `φ_n = φ₀ + nθ`, i.e. the logarithmic spiral `r = r₀ exp((ln g / θ) φ)`.
With `g = 1` you get a persistent ring.

**2. The loop and its holonomy.** Take J-lens vectors of the same words in three layer bands of one model: S (early), W (the middle J-space band), M (late). Fit an orthogonal Procrustes rotation on each edge and go once around:

    H = R_SW · R_WM · R_MS

If the bands shared one frame, `H = I`. Its eigenvalues `e^{±iθ_j}` say how far a concept is turned on one lap. They are **gauge invariant**: re-basing every band conjugates `H` and leaves the θ_j alone. `tr(H)/k` is the normalised Wilson loop (1 = the loop closes).

**3. Where the turn comes from (Thomas–Wigner).** If the bands were exact rotations of each other, the fitted rotations would compose to exactly `I` (the data are a global section). A non-trivial `H` needs the band-to-band maps to contain *stretch*, and the stretches must *not commute* around the loop. This is the mechanism of the Thomas–Wigner rotation, where composing non-collinear boosts leaves a rotation. `tests/test_geometry.py` checks it:

| stretch size (log-spread) | 0.2 | 0.4 | 0.7 | 1.0 | 1.5 |
|---|---|---|---|---|---|
| largest loop angle (rad), non-commuting | 0.012 | 0.039 | 0.107 | 0.165 | 0.239 |
| commuting (same eigenbasis) | ≈1e-6 | | | | |

The angle is roughly quadratic at small stretch, as a Wigner rotation should be.

**4. Rotation fits, stretch spirals.** Keep the stretch by using least-squares maps instead of rotations: `G = A_SW A_WM A_MS = R P` (polar decomposition). Iterating `y → y G` follows log spirals: each complex mode `ρ e^{iθ}` turns by θ and scales by ρ per lap. In Murphy & Brostow, rotation recovers 81–92% of the best linear map. The missing 8–19% is `P`, the radial part of the spiral.

**5. Two Jacobians.** The J-lens Jacobian gives the *geometry*, and `H` comes from it. The recurrent Jacobian of a loop that is actually closed gives the *dynamics*. The question this repo asks: **are the angles of the real closed loop the angles of H?** If yes, the spiral was already in the frozen weights, and the geometry predicted it before anything ran.

**Mirror note.** In the mouse, spirals turn in opposite directions across the sensory|motor border. Qwen3-1.7B ties its embeddings: one matrix `E` reads tokens in, and `Eᵀ` writes them out. Any rotation at the input end should therefore appear reversed at the output end. `loop.py` closes the loop through exactly this matrix.

## What is in here

| file | what it does |
|---|---|
| `mq/jlens.py` | Context-averaged J-lens `J_l = E[Σ_{p'≥p} ∂h_{L,p'}/∂h_{l,p}]` for **every** layer at once. It builds `J` row by row: one backward pass per cotangent `e_i`, batched. Checked against brute-force `autograd.jacobian` (`tests/test_jlens.py`, exact to 1e-4). |
| `mq/geometry.py` | Procrustes / ridge edges, holonomy, real-Schur rotation planes, spiral modes, polar split, CKA. |
| `holonomy.py` | The whole first experiment: J-lens → 4000 single-token words → bands S/W/M → H and G → planes, centre words, walks, controls, plots. |
| `loop.py` | Closes the loop for real, with no token sampled: residual at layer l → layers l..L → softmax(/τ) → soft token `p·E` → layers 0..l-1 at the next position → residual at layer l. Runs it freely and measures the recurrent Jacobian inside H's top planes against random planes. |
| `compare.py` | Trained model vs the same architecture with random weights, side by side. |
| `swap.py`, `mq/swap.py` | Operation swap bench: J-lens coordinate swaps of operation words (×2↔×3, +↔−) over a band of layers, scored on the model's numeric answer, with transfer from symbolic to named and implicit prompts and verb/random controls. |
| `tests/` | Math tests on planted data, the J-lens exactness test, and an end-to-end smoke run on a tiny random Qwen3. |

## Run it (Windows, RTX 3060 12 GB)

```
pip install -r requirements.txt          (torch with CUDA from pytorch.org first)
python tests/test_geometry.py
python tests/test_jlens.py

python holonomy.py                       :: Qwen/Qwen3-1.7B, bf16 -> results/
python holonomy.py --random_init         :: THE control: same architecture, untrained -> results_random/
python compare.py results/holonomy_report.json results_random/holonomy_report.json
python loop.py                           :: closed loop, fp32 (~7 GB) -> results/loop_summary.txt
python loop.py --tau 2                   :: softer soft-token, more loop gain
```

The J-lens is the slow part: `hidden/rows × contexts` forward+backward passes, about 1000 at the defaults. I have not timed it on a 3060; my guess is 15–30 minutes. It is cached in `results/jlens_*.pt` (~235 MB), so everything after the first run takes seconds. If you hit an out-of-memory error, lower `--rows`; for a faster, noisier first look, use `--contexts 4`.

Read in this order: `results/holonomy_summary.txt`, `results/holonomy.png`, the `compare.py` output, then `results/loop_summary.txt`.

## What would count

* **The spiral is in the trained weights, not just the architecture.** Trained H angles and plane words differ clearly from `--random_init`, and the trained top planes are stable across split halves. (The smoke run shows that a *random* tiny model also gives a stable, non-trivial H. Stability alone proves nothing; the random-init comparison is the test.)
* **The planes mean something.** Words in the largest-angle planes form a recognisable group (this would be the "SSp-un" of the model, where the spiral centres), and the "still" words form a different one.
* **The geometry predicts the dynamics.** In `loop.py`, the recurrent Jacobian restricted to H's planes turns by angles near H's θ, and random planes don't. The free run circulates instead of settling.

## Ledger

Verified here (CPU, no Qwen download possible from this sandbox):
* geometry: planted angles recovered exactly; gauge invariance; a rigid loop closes (`H = I`); commuting stretches give no holonomy and non-commuting stretches do (Wigner); spiral modes `ρ = g, θ = R's angle`; the estimation-noise floor shrinks with more words.
* J-lens engine equals brute-force autograd on a tiny random Qwen3 (layers 0, 2, 4).
* Both scripts and `compare.py` run end to end on a tiny random Qwen3 (`tests/smoke.py`).

Not yet run: everything on the real Qwen3-1.7B. No result about Qwen is claimed.

Open / known limits:
* The J-lens is a first-order average. Gurnee et al. warn that early layers may hold content the lens reads badly, so the S band is the weakest edge.
* H compares cotangent geometry (how directions move the output). `loop.py` perturbs states. Matching the two is exact only for orthogonal maps; that is the approximation being tested.
* The loop passes through a softmax. A confident token makes the loop's gain tiny and it will settle (the summary says so). `--tau` controls this.
* Close relative: feeding back a continuous hidden state is not new (e.g. "continuous thought" / Coconut). What is new here is predicting its rotation from the J-space holonomy.

*Do not hype. Do not lie. Just show.*

## First run on Qwen3-1.7B (Dec 5 2026, Antti's RTX 3060)

Files: `results/` (trained), `results_random/` (same architecture, untrained weights).

**The turning is learned, not architectural.**

| | trained | random weights |
|---|---|---|
| Wilson loop tr(H)/k | **0.898** | 0.9994 |
| largest proper turn per lap | **1.96 rad** (plus one flip, π) | 0.07 rad |
| stretch fraction of G | **0.70** | 0.10 |
| split-half top-plane overlap (chance 0.06) | 0.22 | 0.10 |
| edge M→S held-out cos | 0.60 (weakest edge) | 0.87 |
| det of edge M→S | **−1 (a mirror)** | +1 |

* The trained loop turns about 25× more than the untrained one, and it has about 7× more stretch. That fits the Wigner mechanism: the turn comes from non-commuting stretch.
* The motor→sensory edge is the weakest edge, as in Sol's run. It is the only edge the fit makes a mirror (det −1); the random model's is a proper rotation. Sol's independent 16-dim loop also has exactly one reflection eigenvalue. The mirror sits on the edge where, in the mouse, spirals reverse direction across the sensory|motor border. *Unconfirmed:* the next run reports `mirror gain`, the drop in fit when the mirror is forbidden.
* What sits at the centre of the turning planes: word fragments (`dom, pros, ment, ter, ang, esc, pand, prefix`). What stays still: common whole words (`get, nothing, maybe, good, evil, here, nice, amazing`). The mundane reading: subword pieces are the tokens whose role changes most between early layers (a piece waiting to be completed) and late layers (a prediction).
* Rotation-only walks drift by association, then sink: water → sand → wash → small → close → low → under; music → songs → friends → movie → videos → camera; red → yellow → green → black → bare → low. With the stretch kept (G), every mode shrinks fast (ρ ≤ 0.06 per lap): a steep inward spiral.

**Closed loop (`loop.py`): a stable 3-cycle, not the holonomy.** Left to run, the loop locks onto an exact period-3 orbit by lap 2 and repeats it to three decimals for 28 laps: `.` → ` I` → `'m` → `.` … So the thought circulates, at 2π/3 per lap. But a period-3 orbit shows ≈2.09 rad of phase in *any* plane, so the 1.92 vs 1.96 match in plane 0 is not evidence. The recurrent Jacobian says the same: perturbations in H's planes keep only 3–4% of their response in those planes, with |λ| ≈ 0.01. **H's planes are not this loop's dynamical planes.** Closing the loop through the vocabulary (the mouth) produced speech to itself, not a non-verbal turn. That is Gurnee et al.'s p. 56 point, reproduced. Sol's direct hidden→early-layer loop got a damped 2.6°. Neither way of closing the loop follows the geometry.

Verdict: the geometry is real and learned (H, the stretch, probably the mirror). The prediction "the closed loop turns by H's angles" failed under both ways of closing tried so far.

## Second run: the loop inside the workspace only (bands 10–12 → 17–19 → 24–26), and the close of this line

Prompted by Neon's audit: the first run's S band (layers 3–6) sits in the pre-workspace region where Gurnee et al. find the J-lens reads poorly.

| | full loop (S = 3–6) | workspace only | random weights |
|---|---|---|---|
| Wilson loop tr(H)/k | 0.898 | **0.9968** | 0.9994 |
| largest turn per lap | 1.96 rad + a flip | **0.29 rad** | 0.07 rad |
| motor→sensory edge det | −1 | **+1** (mirror gain 0.0000 on every edge) | +1 |
| split-half top-plane overlap (chance 0.06) | 0.22 | **0.47** | 0.10 |

* **Retracted: the mirror.** Once the pre-workspace band is out of the loop, every edge is a proper rotation, and forbidding a reflection costs nothing (0.0000). The det −1 came from the poorly read early band. It has nothing to do with the mouse's sensory|motor mirror.
* **Most of the first run's turning came from that early band.** Inside the workspace the loop nearly closes, about 4× the random-weight turn instead of 25×.
* **What survives is small but reproducible and meaningful.** The residual turn inside the workspace has the most stable planes of any run (split-half overlap 0.47 against 0.06 chance). Who lives in them:
  * turning: `how, why, what, can, understand, calculate, decide, considering, apparently, does, which, rather, follows, according, trust, exactly`
  * still: `lights, device, king, earth, beauty, story, butter, bird, color, company, customer, treatment`

  Inside the workspace, the meaning-frame stays rigid for *things* and warps with depth for *operations*: question words, reasoning words, words of judging and deciding. The plain reading is that a concrete noun means the same thing at layer 11 and at layer 25, while "how", "why" and "calculate" do a different job at different depths. Content-vs-function-word differences across depth are known in general; this is one specific geometric measure of it.
* Workspace walks stay in clean association neighbourhoods: doctor → hospital → cancer → baby, night → sleep → dark, garden → plants → house → home, water → stream → wet.

**Ledger, closing this line.**
* Holds: three J-space blocks across depth (matches Gurnee et al.). The block frames don't close under rotation; inside the workspace the residual is small, stable, and lies in the planes of question/reasoning words, while concrete nouns stay still.
* Retracted: the motor→sensory mirror and any link to cortical spiral chirality. The large first-run angles came from the pre-workspace band.
* Failed: the fitted rotation H does not predict a closed loop's dynamics (the vocabulary loop here, the hidden-state loop in Sol's run).
* Conceptual: "rotate to fit" (Murphy & Brostow) is a static change of coordinates. A spiral needs something that iterates it in time, and nothing in a frozen model iterates H. A cortical spiral wave is a physical wave in tissue. In the published version (Ye et al., *Science*, June 2026), cutting the circular circuitry in somatosensory cortex reduced rotating waves even in the untouched motor cortex (MOp 3.4 → 1.9, MOs 2.1 → 1.3 centres/s), so the anatomy causally shapes the waves. Large waves are recruited on correct visuomotor trials, but the task was not run on cut mice, so whether the waves cause success is still a correlation. The authors compare the waves to a clock or radar sweep supplying context, analogous to self-attention (Muller, Churchland & Sejnowski 2024). They are different objects that share the word "rotation".
* Kept: an exact all-layer J-lens (about 30 min on an RTX 3060, cached) and the holonomy / Wilson-loop measure, for reuse.

## Continued in MathematicalQualiaClaude2 (Dec 6 2026)

This repo is closed as the ledger of Dec 5–6. The open question moves to **[anttiluode/MathematicalQualiaClaude2](https://github.com/anttiluode/MathematicalQualiaClaude2)**:

> In the middle of a language model, do *things* hold still while *operations* move — and is that the model, or our lens?

Its first experiment rebuilds the J-lens the way both papers do (WikiText-103 passages, split halves) for all three models, with the verdict pre-registered (P11). The swap bench moved there too; the Qwen3 swap run (P8–P10) was not run here.
