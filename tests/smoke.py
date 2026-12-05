"""End-to-end smoke run of holonomy.py and loop.py on a tiny random Qwen3.
Numbers mean nothing (random weights); this only proves the plumbing."""
import os
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))
import holonomy  # noqa: E402
import loop  # noqa: E402
from tiny_qwen import ToyTok, tiny_model  # noqa: E402

out = tempfile.mkdtemp()
tok = ToyTok(600)
model = tiny_model(len(tok), hidden=48, layers=10)

a = holonomy.build_args(["--device", "cpu", "--contexts", "3", "--rows", "16", "--words", "500",
                         "--k", "24", "--nulls", "3", "--laps", "4", "--n_cka", "200", "--out", out])
r = holonomy.run_holonomy(model, tok, a, tag="tiny")
print(open(os.path.join(out, "holonomy_summary.txt")).read()[:2500])

b = loop.build_args(["--device", "cpu", "--dtype", "float32", "--holo", os.path.join(out, "holonomy.npz"),
                     "--laps", "6", "--m", "3", "--out", out])
lr = loop.run_loop(model, tok, b)

# compare.py against a second random seed
import compare  # noqa: E402
out2 = tempfile.mkdtemp()
a.out = out2
holonomy.run_holonomy(tiny_model(len(tok), hidden=48, layers=10, seed=1), tok, a, tag="tiny-seed1")
compare.main(os.path.join(out, "holonomy_report.json"), os.path.join(out2, "holonomy_report.json"))
print("files:", sorted(os.listdir(out)))
print("SMOKE OK")
