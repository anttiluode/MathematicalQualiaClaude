# MathematicalQualiaClaude

**Does a frozen language model already contain a spiral, waiting for the loop to be closed?**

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
