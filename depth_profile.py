"""One figure: how the operation-vs-thing contrasts depend on WHERE the loop sits,
in every model swept, on a relative-depth axis. Reads <dir>/sweep.csv.

    python depth_profile.py results:Qwen3-1.7B:28 results_smol:SmolLM2-1.7B:24 results_random:Qwen-random:28
"""
import csv
import sys

import numpy as np

KEYS = [("mental_verb>physical_verb", "mental verbs vs physical verbs (primary)"),
        ("mental_noun>concrete_noun", "mental nouns vs concrete nouns"),
        ("question_logic>plain_function", "question words vs plain function words")]


def profile(path, L, key):
    R = list(csv.DictReader(open(path)))
    starts = sorted({int(r["start"]) for r in R})
    x = [(s + 1) / L for s in starts]  # centre of the first (width-2) band, relative depth
    y = [np.median([float(r[key]) for r in R if int(r["start"]) == s]) for s in starts]
    return np.array(x), np.array(y)


def main(specs, out="depth_profile.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(KEYS), figsize=(6 * len(KEYS), 4.4), sharey=True)
    for k, (key, title) in enumerate(KEYS):
        for spec in specs:
            d, name, L = spec.split(":")
            x, y = profile(f"{d}/sweep.csv", int(L), key)
            style = dict(color="0.6", ls="--") if "random" in name.lower() else {}
            ax[k].plot(x, y, marker="o", ms=3, label=name, **({"ls": "-"} | style))
        ax[k].axhline(.5, color="k", lw=.8)
        ax[k].set_title(title)
        ax[k].set_xlabel("relative depth where the loop starts")
        ax[k].set_ylim(0, 1)
    ax[0].set_ylabel("AUC (median over spacings)\n>0.5: operation side turns more")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1:])
