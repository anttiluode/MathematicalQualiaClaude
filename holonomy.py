"""Holonomy of the sensory -> workspace -> motor loop in a frozen LLM.

  1. Context-averaged Jacobian lens J_l for every layer (cached to disk).
  2. J-lens vectors v_t = u_t @ J_l for a few thousand single-token words.
  3. Three layer bands: S (early), W (middle, the J-space workspace), M (late).
  4. Orthogonal Procrustes maps on each edge of the loop S -> W -> M -> S,
     fitted on half the words, checked on the other half.
  5. H = R_SW R_WM R_MS. Its rotation angles theta_j = how much a concept is
     turned per lap. Planes with the largest theta: where the loop fails to
     close. Words living in those planes: the spiral's centre.
  6. Same loop with the stretch kept (ridge maps): G = R P, eigenvalues
     rho e^{i theta} = log-spiral modes (radius ratio and angle per lap).
  7. Controls: split-half stability of H, and shuffled-correspondence nulls.

Usage (Windows, RTX 3060 12 GB):
    python holonomy.py                          # Qwen/Qwen3-1.7B, bf16
    python holonomy.py --contexts 4 --rows 32   # faster, noisier J-lens
    python holonomy.py --bands 3-6,11-17,22-26 --k 128
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from mq import geometry as geo
from mq.jlens import compute_jlens, context_ids
from mq.model_io import load, pick_words, readout_vectors, is_tied

PROBES = ["dog", "water", "music", "king", "red", "run", "river", "bread",
          "star", "doctor", "garden", "train", "gold", "night", "think", "mother"]


def parse_bands(spec, L):
    if spec == "auto":
        f = lambda a: int(round(a * L))
        spans = [(f(0.10), f(0.22)), (f(0.40), f(0.60)), (f(0.78), f(0.93))]
    else:
        spans = [tuple(int(x) for x in s.split("-")) for s in spec.split(",")]
    bands = [list(range(a, min(b, L - 1) + 1)) for a, b in spans]
    assert len(bands) == 3 and all(bands), f"bad bands {spans} for L={L}"
    return dict(zip("SWM", bands))


def band_vectors(J, U, layers):
    acc = None
    for l in layers:
        V = geo.unit_rows((U @ J[l].float()).numpy().astype(np.float64))
        acc = V if acc is None else acc + V
    return acc / len(layers)


def run_holonomy(model, tok, a, log=print, tag="model"):
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(a.seed)

    # ---- 1. J-lens (cached)
    cs = "" if a.context_set == "concrete" else f"_{a.context_set}"
    jpath = os.path.join(a.out, f"jlens_{tag}{cs}_c{a.contexts}.pt")
    if os.path.exists(jpath):
        log(f"[1] loading cached J-lens {jpath}")
        J = torch.load(jpath).float()
    else:
        log(f"[1] computing J-lens: {a.contexts} contexts, {a.rows} rows/pass")
        J = compute_jlens(model, context_ids(tok, a.contexts, a.context_set), rows=a.rows, skip=a.skip, log=log)
        torch.save(J.half(), jpath)
    L, d = J.shape[0], J.shape[1]

    # ---- 2. words and readout vectors
    ids, words = pick_words(tok, a.words)
    # make sure every single-token word of the pre-registered lexicon is present
    from mq.lexicon import CATEGORIES, single_token_ids
    have = set(words)
    lex = sorted({w for ws in CATEGORIES.values() for w in ws} - have)
    for w, i in single_token_ids(tok, lex).items():
        ids.append(i)
        words.append(w)
    U = readout_vectors(model, ids)
    N = len(words)
    log(f"[2] {N} words, d={d}, L={L}, tied embeddings={is_tied(model)}")

    # ---- CKA across layers (to see the band structure)
    sub = rng.choice(N, size=min(a.n_cka, N), replace=False)
    Vs = [geo.prep((U[sub] @ J[l]).numpy()) for l in range(L)]
    cka = np.array([[geo.linear_cka(Vs[i], Vs[j]) for j in range(L)] for i in range(L)])

    # ---- 3. bands
    bands = parse_bands(a.bands, L)
    log(f"[3] bands {bands}")
    X = {b: geo.prep(band_vectors(J, U, ls)) for b, ls in bands.items()}
    P, var = geo.pooled_basis([X[b] for b in "SWM"], a.k)
    Y = {b: X[b] @ P for b in "SWM"}
    log(f"    pooled subspace k={a.k} keeps {var:.1%} of band variance")

    perm = rng.permutation(N)
    train, test = perm[: N // 2], perm[N // 2:]
    order = ["S", "W", "M"]

    # ---- 4/5. rotation loop
    H, maps, cos = geo.loop_maps(Y, order, train, test, geo.procrustes)
    planes = geo.rotation_planes(H)
    th = geo.angle_spectrum(H)
    edges = {}
    for (x, y), R, c in zip([("S", "W"), ("W", "M"), ("M", "S")], maps, cos):
        # mirror check: refit forbidding a reflection; how much worse is it, word by word?
        Rso = geo.procrustes_so(Y[x][train], Y[y][train])
        Pt, Ps = geo.unit_rows(Y[x][test] @ R), geo.unit_rows(Y[x][test] @ Rso)
        tgt = geo.unit_rows(Y[y][test])
        cw, cso = np.sum(Pt * tgt, 1), np.sum(Ps * tgt, 1)
        edges[f"{x}->{y}"] = {"heldout_cos": c, "det": float(np.linalg.det(R)),
                              "mean_turn_rad": float(geo.angle_spectrum(R).mean()),
                              "heldout_cos_no_mirror": float(cso.mean()),
                              "mirror_gain": float(cw.mean() - cso.mean()),
                              "mirror_gain_words_better": float(np.mean(cw > cso))}
    log(f"[4] edges {json.dumps(edges, indent=None)}")
    log(f"[5] H: Wilson tr(H)/k = {geo.wilson(H):.4f}, det = {np.linalg.det(H):+.3f}")

    # ---- per-word table (for operations.py)
    import csv
    is_train = np.zeros(N, bool)
    is_train[train] = True
    Un = {b: geo.unit_rows(Y[b]) for b in "SWM"}
    warp = {}
    for (x, y), R in zip([("S", "W"), ("W", "M"), ("M", "S")], maps):
        warp[x + y] = 1 - np.sum(geo.unit_rows(Y[x] @ R) * Un[y], 1)  # change beyond one shared rotation
    e_top = geo.plane_energy(Y["S"], geo.rotation_planes(H), a.planes)
    turn_all = geo.lap_turn(Y["S"], H)
    drift = 1 - np.sum(Un["S"] * Un["M"], 1)  # raw first->last band change, no fitting
    unorm = U.norm(dim=1).numpy()
    with open(os.path.join(a.out, "words.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["word", "token_id", "u_norm", "lap_turn", "top_plane_energy",
                     "warp_SW", "warp_WM", "warp_MS", "drift_SM", "train"])
        for i in range(N):
            wr.writerow([words[i], ids[i], f"{unorm[i]:.5f}", f"{turn_all[i]:.6f}", f"{e_top[i]:.6f}",
                         f"{warp['SW'][i]:.6f}", f"{warp['WM'][i]:.6f}", f"{warp['MS'][i]:.6f}",
                         f"{drift[i]:.6f}", int(is_train[i])])
    log(f"    top angles per lap (rad): {np.round(th[::2][:8], 4).tolist()}")

    # ---- 7. controls
    halves = np.array_split(rng.permutation(train), 2)
    HA, _, _ = geo.loop_maps(Y, order, halves[0], test, geo.procrustes)
    HB, _, _ = geo.loop_maps(Y, order, halves[1], test, geo.procrustes)
    pA, pB = geo.rotation_planes(HA), geo.rotation_planes(HB)
    thA, thB = geo.angle_spectrum(HA), geo.angle_spectrum(HB)
    m = a.planes
    overlap = geo.subspace_overlap(geo.top_plane_basis(pA, m), geo.top_plane_basis(pB, m))
    rand_overlap = (2 * m) / a.k  # expected overlap of two random 2m-dim subspaces
    nulls = []
    for i in range(a.nulls):
        Hn, _, cn = geo.loop_maps(Y, order, train, test, geo.procrustes,
                                  shuffle_rng=np.random.default_rng(a.seed + 100 + i))
        nulls.append({"wilson": geo.wilson(Hn), "angles": geo.angle_spectrum(Hn), "cos": cn})
    top8 = slice(0, 16, 2)
    angle_reldiff = float(np.mean(np.abs(thA[top8] - thB[top8])) / (np.mean(th[top8]) + 1e-12))
    log(f"[7] split-half: Wilson {geo.wilson(HA):.4f} vs {geo.wilson(HB):.4f}; "
        f"top-{m}-plane overlap {overlap:.3f} (random ~{rand_overlap:.3f}); "
        f"top-8 angle rel. diff {angle_reldiff:.3f}")
    log(f"    shuffled-correspondence null Wilson: "
        f"{np.mean([n['wilson'] for n in nulls]):.4f} +- {np.std([n['wilson'] for n in nulls]):.4f}")

    # ---- 6. stretch kept: spiral modes
    G, gmaps, gcos = geo.loop_maps(Y, order, train, test, lambda A, B: geo.ridge(A, B, a.ridge))
    modes = geo.spiral_modes(G)
    _, _, stretch = geo.polar_split(G)
    rho = np.array([mm["rho"] for mm in modes])
    log(f"[6] G = R P: stretch fraction {stretch:.3f}; rho range {rho.min():.3f}..{rho.max():.3f}")

    # ---- planes, centre, walks
    plane_words = []
    U_S = geo.unit_rows(Y["S"])
    for j, (theta, Z) in enumerate([p for p in planes if p[1].shape[1] == 2][:6]):
        e = np.sum((U_S @ Z) ** 2, 1)
        top = np.argsort(-e)[:12]
        plane_words.append({"theta": theta, "words": [words[i] for i in top],
                            "energy": [float(e[i]) for i in top]})
    energy = geo.plane_energy(Y["S"], planes, m)
    turn = geo.lap_turn(Y["S"], H)
    centre = [(words[i], float(energy[i])) for i in np.argsort(-energy)[:40]]
    still = [(words[i], float(energy[i])) for i in np.argsort(energy)[:40]]
    most_turned = [(words[i], float(turn[i])) for i in np.argsort(-turn)[:40]]

    # walks: the whole vector, and its moving part (projection on the top planes)
    B = geo.top_plane_basis(planes, m)
    walks = {}
    for w in [p for p in PROBES if p in words][:a.n_probes]:
        i = words.index(w)
        y0 = Y["S"][i]
        traj_H = geo.walk(y0, H, a.laps)
        traj_M = geo.walk(y0 @ B @ B.T, H, a.laps)
        traj_G = geo.walk(y0, G, a.laps)
        walks[w] = {
            "H": [geo.nearest(Y["S"], words, y, 2, exclude=i) for y in traj_H],
            "moving": [geo.nearest(Y["S"] @ B @ B.T, words, y, 2) for y in traj_M],
            "G": [geo.nearest(Y["S"], words, y, 2, exclude=i) for y in traj_G],
            "G_norm": [float(np.linalg.norm(y)) for y in traj_G],
            "cos_to_start_H": [float(geo.unit_rows(y[None])[0] @ geo.unit_rows(y0[None])[0]) for y in traj_H],
        }

    # ---- save
    Q = P @ geo.top_plane_basis(planes, a.save_planes)  # d x 2m, residual-stream directions
    np.savez(os.path.join(a.out, "holonomy.npz"), P=P, Q=Q,
             theta=np.array([p[0] for p in planes if p[1].shape[1] == 2][:a.save_planes]),
             H=H, G=G, S=bands["S"], W=bands["W"], M=bands["M"], cka=cka)
    report = {
        "model": tag, "N_words": N, "k": a.k, "pooled_var": var, "bands": bands,
        "edges": edges,
        "H": {"wilson": geo.wilson(H), "det": float(np.linalg.det(H)),
              "angles_rad": th[::2].tolist()},
        "split_half": {"wilson_A": geo.wilson(HA), "wilson_B": geo.wilson(HB),
                       "top_plane_overlap": overlap, "random_overlap": rand_overlap,
                       "top8_angles_A": thA[top8].tolist(), "top8_angles_B": thB[top8].tolist(),
                       "top8_angle_reldiff": angle_reldiff},
        "null": {"wilson_mean": float(np.mean([n["wilson"] for n in nulls])),
                 "wilson_std": float(np.std([n["wilson"] for n in nulls])),
                 "edge_cos_mean": float(np.mean([n["cos"] for n in nulls]))},
        "G": {"stretch_fraction": stretch, "edge_cos": gcos, "modes": modes[:40]},
        "plane_words": plane_words, "centre_words": centre, "still_words": still,
        "most_turned": most_turned, "walks": walks,
        "minutes": (time.time() - t0) / 60,
    }
    with open(os.path.join(a.out, "holonomy_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    write_summary(report, os.path.join(a.out, "holonomy_summary.txt"))
    try:
        make_plots(a.out, cka, bands, th, thA, thB, nulls, H, G, Y, words, modes, a.laps)
    except Exception as e:  # plots are optional
        log(f"(plots skipped: {e})")
    log(f"done in {(time.time()-t0)/60:.1f} min -> {a.out}")
    return report


def write_summary(r, path):
    L = []
    p = L.append
    p(f"HOLONOMY OF THE S -> W -> M -> S LOOP   ({r['model']}, {r['N_words']} words, k={r['k']})")
    p(f"bands: {r['bands']}")
    p("")
    p("edges (held-out cosine after rotation, det, mean turn):")
    for k, v in r["edges"].items():
        p(f"  {k}: cos {v['heldout_cos']:.3f}  det {v['det']:+.0f}  turn {v['mean_turn_rad']:.3f} rad"
          + (f"   | mirror forbidden: cos {v['heldout_cos_no_mirror']:.4f}, mirror gain {v['mirror_gain']:+.4f}, "
             f"better for {v['mirror_gain_words_better']:.0%} of held-out words" if "mirror_gain" in v else ""))
    p(f"  shuffled-null edge cos: {r['null']['edge_cos_mean']:.3f}")
    p("")
    h = r["H"]
    p(f"H: Wilson loop tr(H)/k = {h['wilson']:.4f}   (1 = loop closes; null {r['null']['wilson_mean']:.4f} +- {r['null']['wilson_std']:.4f})")
    p(f"   det {h['det']:+.0f}   top angles/lap: " + ", ".join(f"{t:.3f}" for t in h["angles_rad"][:8]))
    s = r["split_half"]
    p(f"split-half: Wilson {s['wilson_A']:.4f} / {s['wilson_B']:.4f}, top-plane overlap {s['top_plane_overlap']:.3f} "
      f"(random {s['random_overlap']:.3f}), top-8 angle rel. diff {s['top8_angle_reldiff']:.3f}")
    p("")
    p(f"G (stretch kept): stretch fraction {r['G']['stretch_fraction']:.3f}")
    for m in r["G"]["modes"][:8]:
        p(f"  mode theta {m['theta']:.3f} rad/lap  rho {m['rho']:.3f}  pitch {m['pitch'] if m['pitch'] is None else round(m['pitch'],3)}")
    p("")
    p("rotation planes of H (largest angle first) and the words living in them:")
    for pw in r["plane_words"]:
        p(f"  theta {pw['theta']:.3f}: " + ", ".join(pw["words"]))
    p("")
    p("CENTRE (most energy in the top planes): " + ", ".join(w for w, _ in r["centre_words"][:25]))
    p("STILL  (least energy in the top planes): " + ", ".join(w for w, _ in r["still_words"][:25]))
    p("MOST TURNED by one lap: " + ", ".join(f"{w}({t:.2f})" for w, t in r["most_turned"][:20]))
    p("")
    p("walks, every 3rd lap. H: nearest OTHER word to the whole vector (cos to start);")
    p("moving: nearest word by the part in the top planes only; G: with stretch (|y|).")
    for w, v in r["walks"].items():
        sel = range(0, len(v["H"]), 3)
        p(f"  {w:>8} H: " + " > ".join(f"{v['H'][n][0][0]}({v['cos_to_start_H'][n]:.2f})" for n in sel))
        p(f"  {'':>8} moving: " + " > ".join(v["moving"][n][0][0] for n in sel))
        p(f"  {'':>8} G: " + " > ".join(v["G"][n][0][0] for n in sel) +
          f"   |y| {v['G_norm'][0]:.2f} -> {v['G_norm'][-1]:.2f}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def make_plots(out, cka, bands, th, thA, thB, nulls, H, G, Y, words, modes, laps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(12, 11))
    a0 = ax[0, 0]
    im = a0.imshow(cka, cmap="viridis", vmin=0, vmax=1)
    for b, ls in bands.items():
        a0.add_patch(plt.Rectangle((ls[0] - .5, ls[0] - .5), len(ls), len(ls), fill=False, ec="w", lw=2))
        a0.text(ls[0], ls[0] - 1, b, color="w", fontsize=12, weight="bold")
    a0.set_title("J-space CKA between layers (bands boxed)")
    a0.set_xlabel("layer"); a0.set_ylabel("layer")
    fig.colorbar(im, ax=a0, fraction=.046)

    a1 = ax[0, 1]
    for n in nulls[:5]:
        a1.plot(n["angles"], color="0.7", lw=1)
    a1.plot(thA, color="tab:blue", lw=1, alpha=.6, label="split half A")
    a1.plot(thB, color="tab:green", lw=1, alpha=.6, label="split half B")
    a1.plot(th, color="k", lw=2, label="H (all train words)")
    a1.plot([], color="0.7", label="shuffled null")
    a1.set_title("rotation angle per lap, sorted"); a1.set_ylabel("theta (rad)")
    a1.set_xlabel("eigenvalue index"); a1.legend()

    a2 = ax[1, 0]
    t = np.linspace(0, 2 * np.pi, 400)
    a2.plot(np.cos(t), np.sin(t), color="0.6", lw=1)
    eg, eh = np.linalg.eigvals(G), np.linalg.eigvals(H)
    a2.scatter(eh.real, eh.imag, s=10, c="k", label="H (rotation)")
    a2.scatter(eg.real, eg.imag, s=10, c="tab:orange", label="G (with stretch)")
    a2.set_aspect("equal"); a2.set_title("eigenvalues per lap (unit circle = persistent)")
    a2.legend()

    a3 = ax[1, 1]
    ev, W = np.linalg.eig(G.T)  # column convention for y -> y G
    order = np.argsort(-np.abs(np.angle(ev)) * (np.angle(ev) > 0) * (np.abs(ev) > .3 * np.abs(ev).max()))
    for j in order[:3]:
        c0 = np.linalg.solve(W, Y["S"][words.index("music") if "music" in words else 0])[j]
        z = c0 * ev[j] ** np.arange(laps * 3 + 1)
        a3.plot(z.real, z.imag, "-o", ms=2, label=f"theta {abs(np.angle(ev[j])):.2f}, rho {abs(ev[j]):.2f}")
    a3.set_aspect("equal"); a3.legend(fontsize=8)
    a3.set_title("a word's coefficient in G's top turning modes, lap by lap")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "holonomy.png"), dpi=110)
    plt.close(fig)


def build_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--contexts", type=int, default=8)
    ap.add_argument("--context_set", default="concrete", choices=["concrete", "abstract"],
                    help="sentences the J-lens is averaged over (see mq/jlens.py)")
    ap.add_argument("--rows", type=int, default=16, help="cotangent rows per backward pass (VRAM vs speed)")
    ap.add_argument("--skip", type=int, default=2, help="ignore the first positions (attention sink)")
    ap.add_argument("--words", type=int, default=4000)
    ap.add_argument("--bands", default="auto", help='"auto" or e.g. "3-6,11-17,22-26"')
    ap.add_argument("--k", type=int, default=128, help="pooled subspace dimension")
    ap.add_argument("--planes", type=int, default=4, help="top planes used for centre / overlap")
    ap.add_argument("--save_planes", type=int, default=8, help="planes saved for loop.py")
    ap.add_argument("--ridge", type=float, default=1e-2)
    ap.add_argument("--nulls", type=int, default=20)
    ap.add_argument("--laps", type=int, default=24)
    ap.add_argument("--n_probes", type=int, default=12)
    ap.add_argument("--n_cka", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--random_init", action="store_true",
                    help="control: same architecture, untrained weights (writes to <out>_random)")
    ap.add_argument("--out", default="results")
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = build_args()
    model, tok = load(a.model, a.device, a.dtype, random_init=a.random_init, seed=a.seed)
    tag = a.model.split("/")[-1] + ("-random" if a.random_init else "")
    if a.random_init:
        a.out = a.out.rstrip("/\\") + "_random"
    run_holonomy(model, tok, a, tag=tag)
