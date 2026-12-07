"""Search a Steane-code embedding in BB72 [[72,12,6]] by annealing, draw it, and list its target logicals.

    python3 examples/bb72_figure.py [output_dir]
Measured on a laptop (seed 1): found in about 6 CPU seconds.  Needs matplotlib.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))  # embedfind is not installed

import matplotlib
matplotlib.use("Agg")

from embedfind import Budget, find_embedding, hosts, inner_codes  # noqa: E402
from embedfind.plot import logicals_text  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else "."
res = find_embedding(hosts.bb72(), inner_codes.steane(), budget=Budget(cpu_seconds=120), seed=1)
print(res.summary())
for a in res.attempts:
    print("  attempt:", a.method, a.outcome, "%.1f CPU s" % a.cpu_seconds, "; ".join(a.restrictions))
if res.status != "found":
    sys.exit("not found within the budget (this is not a proof that none exists)")
emb = res.embedding
fig = emb.plot(logicals=True)
fig.savefig(os.path.join(out, "steane_in_bb72.pdf"))
fig.savefig(os.path.join(out, "steane_in_bb72.png"), dpi=600)
print(logicals_text(emb, title="Steane in BB72: target logical operators"))
