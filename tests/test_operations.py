"""operations.py on planted data:
  1. a real 'mental operations turn more' effect is found;
  2. a pure frequency effect (mental words just happen to be more frequent)
     looks like an effect in raw AUC but the frequency-adjusted difference
     and the matched pairs expose it."""
import csv
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
import operations as ops  # noqa: E402
from mq.lexicon import category_of  # noqa: E402

OPS = {"mental_verb", "mental_noun", "question_logic", "modal"}


def write(d, scenario, seed=0):
    rng = np.random.default_rng(seed)
    cat = category_of()
    words = list(cat) + [f"filler{i}" for i in range(3000)]
    rows = []
    for w in words:
        c = cat.get(w)
        is_op = c in OPS
        if scenario == "frequency":
            tid = rng.uniform(200, 2000) if is_op else rng.uniform(200, 60000)
        else:
            tid = rng.uniform(200, 60000)
        turn = 0.05 + 0.01 * rng.standard_normal()
        if scenario == "real" and is_op:
            turn += 0.02
        if scenario == "frequency":
            turn += 0.02 * (np.log1p(60000) - np.log1p(tid)) / np.log(300)  # frequent words turn more
        rows.append([w, int(tid), 1.0 + 0.1 * rng.random(), turn, rng.random(),
                     turn, turn, turn, turn, 1])
    with open(os.path.join(d, "words.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["word", "token_id", "u_norm", "lap_turn", "top_plane_energy",
                     "warp_SW", "warp_WM", "warp_MS", "drift_SM", "train"])
        wr.writerows(rows)


def contrast(R, a, b):
    return next(r for r in R["contrasts"] if r["op"] == a and r["thing"] == b)["lap_turn"]


def test_real_effect_found():
    d = tempfile.mkdtemp()
    write(d, "real")
    R = ops.analyse(ops.load(d))
    v = contrast(R, "mental_verb", "physical_verb")
    assert v["AUC"] > 0.85 and v["perm_p"] < 0.001 and v["adj_ci"][0] > 0.5, v
    assert v["matched"]["frac_op_higher"] > 0.8


def test_frequency_confound_exposed():
    d = tempfile.mkdtemp()
    write(d, "frequency")
    R = ops.analyse(ops.load(d))
    v = contrast(R, "mental_verb", "physical_verb")
    assert v["AUC"] > 0.7, v                      # raw comparison is fooled
    assert v["adj_ci"][0] < 0 < v["adj_ci"][1], v  # adjustment is not
    print("frequency scenario: raw AUC", round(v["AUC"], 2), "adjusted", round(v["adj_diff_sd"], 2), v["adj_ci"])


if __name__ == "__main__":
    test_real_effect_found()
    print("ok test_real_effect_found")
    test_frequency_confound_exposed()
    print("ok test_frequency_confound_exposed")
