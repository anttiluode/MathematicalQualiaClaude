"""Side by side: trained Qwen vs the same architecture with random weights.

    python compare.py results/holonomy_report.json results_random/holonomy_report.json
"""
import json
import sys


def row(name, a, b, fmt="{:.4f}"):
    print(f"  {name:<34} {fmt.format(a):>12} {fmt.format(b):>12}")


def main(pa, pb):
    A, B = json.load(open(pa)), json.load(open(pb))
    print(f"  {'':<34} {A['model'][:12]:>12} {B['model'][:12]:>12}")
    for e in A["edges"]:
        row(f"edge {e} held-out cos", A["edges"][e]["heldout_cos"], B["edges"][e]["heldout_cos"])
    row("Wilson loop tr(H)/k", A["H"]["wilson"], B["H"]["wilson"])
    for i in range(4):
        row(f"H angle #{i+1} (rad/lap)", A["H"]["angles_rad"][i], B["H"]["angles_rad"][i])
    row("split-half top-plane overlap", A["split_half"]["top_plane_overlap"], B["split_half"]["top_plane_overlap"])
    row("  (random subspaces)", A["split_half"]["random_overlap"], B["split_half"]["random_overlap"])
    row("split-half top-8 angle rel diff", A["split_half"]["top8_angle_reldiff"], B["split_half"]["top8_angle_reldiff"])
    row("G stretch fraction", A["G"]["stretch_fraction"], B["G"]["stretch_fraction"])
    row("G top mode theta", A["G"]["modes"][0]["theta"], B["G"]["modes"][0]["theta"])
    row("G top mode rho", A["G"]["modes"][0]["rho"], B["G"]["modes"][0]["rho"])
    print("\n  centre words, trained:", ", ".join(w for w, _ in A["centre_words"][:20]))
    print("  centre words, random: ", ", ".join(w for w, _ in B["centre_words"][:20]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
