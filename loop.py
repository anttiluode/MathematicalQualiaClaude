"""Close the loop for real and measure its recurrent Jacobian.

The loop (one lap):
    x  = residual stream at layer l (sensory band) at the last prompt position
    -> layers l..L  (workspace, motor)
    -> final norm, unembedding, softmax(/tau)  = what it would say
    -> soft token  e' = p @ E   (Qwen3-1.7B: E is the SAME matrix as the unembedding)
    -> appended as the next position, layers 0..l-1 (sensory)
    -> x' = residual at layer l at that new position.
Nothing is sampled, no word is written: the thought goes round as a continuous
vector. The prompt context is held fixed, so x -> F(x) is an autonomous map.

Measurements:
  1. Free run: x_{n+1} = F(x_n) for `laps` laps, read out by its top tokens.
  2. Recurrent Jacobian restricted to H's top rotation planes (from holonomy.py):
        A_Q = Q^T dF Q  (central differences, 2m directions)
     and the same in 2m random directions (null).
     The holonomy prediction: A_Q turns its planes by roughly H's theta;
     random planes do not.
"""
import argparse
import json
import os

import numpy as np
import torch

from mq.model_io import load, parts, out_tensor, replace_out, is_tied

PROMPT = "I keep thinking about the river, the bread, and the old song my mother used to sing"


class Loop:
    def __init__(self, model, ctx_ids, layer, tau):
        self.model, self.layer, self.tau = model, layer, tau
        self.base, self.layers, self.emb, self.norm, self.head = parts(model)
        self.dev = next(model.parameters()).device
        self.dt = next(model.parameters()).dtype
        with torch.no_grad():
            self.e_ctx = self.emb(torch.tensor([ctx_ids], device=self.dev))  # (1,T,d)
        self.T = self.e_ctx.shape[1]
        self.slot = self.T - 1
        self._force = None
        self._grab = {}
        self.h1 = self.layers[layer - 1].register_forward_hook(self._hook_l)
        self.h2 = self.layers[-1].register_forward_hook(self._hook_L)

    def close(self):
        self.h1.remove()
        self.h2.remove()

    def _hook_l(self, m, i, o):
        h = out_tensor(o)
        if self._force is not None:
            h = h.clone()
            h[:, self.slot, :] = self._force.to(h.dtype)
            o = replace_out(o, h)
        self._grab["l"] = h
        return o

    def _hook_L(self, m, i, o):
        self._grab["L"] = out_tensor(o)

    @torch.no_grad()
    def natural_x(self):
        self._force = None
        self.base(inputs_embeds=self.e_ctx, use_cache=False)
        return self._grab["l"][0, self.slot].float()

    @torch.no_grad()
    def F(self, X):
        """X: (B,d) residuals at layer l, slot position. Returns X' (B,d), p (B,V)."""
        B = X.shape[0]
        ctx = self.e_ctx.expand(B, -1, -1)
        self._force = X
        self.base(inputs_embeds=ctx, use_cache=False)
        hL = self._grab["L"][:, self.slot]
        logits = self.head(self.norm(hL)).float()
        p = torch.softmax(logits / self.tau, -1)
        e2 = (p.to(self.dt) @ self.emb.weight)[:, None, :]
        self.base(inputs_embeds=torch.cat([ctx, e2], 1), use_cache=False)
        Xn = self._grab["l"][:, self.T].float()
        self._force = None
        return Xn, p

    def jacobian(self, x, Q, eps):
        """A = Q^T dF Q by central differences; also the fraction of dF that stays in span(Q)."""
        Qt = torch.tensor(Q, dtype=torch.float32, device=self.dev)
        h = eps * x.norm()
        Xp = torch.cat([x[None] + h * Qt.T, x[None] - h * Qt.T], 0)
        out = []
        for chunk in torch.split(Xp, 16):
            out.append(self.F(chunk)[0])
        Y = torch.cat(out, 0)
        n = Q.shape[1]
        dF = (Y[:n] - Y[n:]) / (2 * h)  # (n, d): row j = dF q_j
        A = (dF @ Qt).T.cpu().numpy()   # column convention: A[:, j] = Q^T dF q_j
        kept = float((dF @ Qt).norm() / (dF.norm() + 1e-12))
        return A, kept, float((dF.norm(dim=1)).mean())


def eig_summary(A):
    ev = np.linalg.eigvals(A)
    order = np.argsort(-np.abs(ev))
    return [{"rho": float(abs(e)), "theta": float(abs(np.angle(e)))} for e in ev[order] if np.angle(e) >= 0]


def plane_blocks(A, thetas):
    out = []
    for j, th in enumerate(thetas):
        blk = A[2 * j:2 * j + 2, 2 * j:2 * j + 2]
        ev = np.linalg.eigvals(blk)
        out.append({"H_theta": float(th), "A_theta": float(np.abs(np.angle(ev)).max()),
                    "A_rho": float(np.abs(ev).max())})
    return out


def run_loop(model, tok, a, log=print):
    os.makedirs(a.out, exist_ok=True)
    z = np.load(a.holo)
    Q_all, thetas = z["Q"], z["theta"]
    S = list(z["S"])
    layer = int(a.layer if a.layer is not None else max(1, S[len(S) // 2]))
    m = min(a.m, len(thetas))
    Q = Q_all[:, :2 * m]
    d = Q.shape[0]
    ids = tok.encode(a.prompt, add_special_tokens=False)
    lp = Loop(model, ids, layer, a.tau)
    log(f"loop at layer {layer}, tau {a.tau}, tied embeddings={is_tied(model)}, {m} H-planes")
    try:
        # 1. free run
        x = lp.natural_x()
        traj, reads = [x.cpu().numpy()], []
        for n in range(a.laps):
            xn, p = lp.F(x[None])
            top = torch.topk(p[0], 5)
            reads.append([(tok.decode([int(i)]), float(v)) for v, i in zip(top.values, top.indices)])
            x = xn[0]
            traj.append(x.cpu().numpy())
        traj = np.stack(traj)
        C = traj @ Q  # (laps+1, 2m)
        burn = min(a.burn, a.laps // 2)
        Cc = C[burn:] - C[burn:].mean(0)
        phase = []
        for j in range(m):
            ang = np.unwrap(np.arctan2(Cc[:, 2 * j + 1], Cc[:, 2 * j]))
            phase.append(float(np.median(np.abs(np.diff(ang)))) if len(ang) > 2 else None)
        norms = np.linalg.norm(traj, axis=1)
        step = np.linalg.norm(np.diff(traj, axis=0), axis=1) / norms[1:]

        # 2. recurrent Jacobian in H planes vs random planes, at start and at end of the run
        rng = np.random.default_rng(a.seed)
        Rq, _ = np.linalg.qr(rng.standard_normal((d, 2 * m)))
        jac = {}
        for name, xp in [("start", torch.tensor(traj[0], device=lp.dev)),
                         ("end", torch.tensor(traj[-1], device=lp.dev))]:
            AQ, keptQ, gQ = lp.jacobian(xp, Q, a.eps)
            AR, keptR, gR = lp.jacobian(xp, Rq, a.eps)
            jac[name] = {
                "H_planes": {"eig": eig_summary(AQ), "blocks": plane_blocks(AQ, thetas[:m]),
                             "kept_in_span": keptQ, "gain": gQ},
                "random_planes": {"eig": eig_summary(AR), "blocks": plane_blocks(AR, [0] * m),
                                  "kept_in_span": keptR, "gain": gR},
            }
    finally:
        lp.close()

    settled = bool(np.median(step[burn:]) < 1e-3) if len(step) > burn else False
    report = {"layer": layer, "tau": a.tau, "prompt": a.prompt, "reads": reads,
              "norms": norms.tolist(), "rel_step": step.tolist(), "settled": settled,
              "phase_per_lap_in_H_planes": phase, "H_theta": thetas[:m].tolist(),
              "jacobian": jac}
    with open(os.path.join(a.out, "loop_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    write_summary(report, os.path.join(a.out, "loop_summary.txt"))
    log(open(os.path.join(a.out, "loop_summary.txt"), encoding="utf-8").read())
    return report


def write_summary(r, path):
    L = []
    p = L.append
    p(f"CLOSED LOOP at layer {r['layer']}  (tau {r['tau']})   prompt: {r['prompt']!r}")
    p("")
    p("free run, what each lap would say (top 3):")
    for n, rd in enumerate(r["reads"]):
        p(f"  lap {n+1:2d}: " + "  ".join(f"{w!r} {v:.2f}" for w, v in rd[:3]) +
          f"   |x| {r['norms'][n+1]:.1f}  step {r['rel_step'][n]:.3f}")
    p("")
    if r["settled"]:
        p("NOTE: the free run SETTLED to a fixed point (median step < 1e-3): nothing circulates,")
        p("      phase numbers below are noise. Try a higher --tau or another --layer.")
    p("phase advance per lap in H's planes (free run) vs H's theta:")
    for j, (ph, th) in enumerate(zip(r["phase_per_lap_in_H_planes"], r["H_theta"])):
        p(f"  plane {j}: run {ph if ph is None else round(ph,3)}   H {th:.3f}")
    p("")
    for name, J in r["jacobian"].items():
        p(f"recurrent Jacobian at {name} of run:")
        for kind in ("H_planes", "random_planes"):
            v = J[kind]
            ev = ", ".join(f"{e['theta']:.2f}@{e['rho']:.2f}" for e in v["eig"][:6])
            p(f"  {kind:>13}: kept in span {v['kept_in_span']:.2f}, gain {v['gain']:.3f}; eig theta@rho: {ev}")
        for j, b in enumerate(J["H_planes"]["blocks"]):
            p(f"     plane {j}: H theta {b['H_theta']:.3f}  ->  loop theta {b['A_theta']:.3f} (rho {b['A_rho']:.2f})")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def build_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="float32", help="float32 keeps finite differences clean (1.7B fits in 12 GB)")
    ap.add_argument("--holo", default="results/holonomy.npz")
    ap.add_argument("--layer", type=int, default=None, help="loop layer (default: middle of the S band)")
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--laps", type=int, default=30)
    ap.add_argument("--burn", type=int, default=5)
    ap.add_argument("--m", type=int, default=4, help="number of H planes probed")
    ap.add_argument("--eps", type=float, default=0.01, help="perturbation, relative to |x|")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = build_args()
    model, tok = load(a.model, a.device, a.dtype)
    run_loop(model, tok, a)
