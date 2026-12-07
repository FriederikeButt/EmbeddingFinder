"""Search a Steane-code embedding in the quadcycle code q72 [[72,6,8]] (Menon et al. arXiv:2610.10731), draw it with
the six sector panels I-VI, and print its escape distances and fixed spectators.

    python3 examples/quadcycle_figure.py [output_dir]
Measured on a laptop (seed 1): found by annealing in 12.9 CPU s, W escape (3, 3),
f_X = 5, f_Z = 0.  Needs matplotlib.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))  # embedfind is not installed

import matplotlib
matplotlib.use("Agg")

from embedfind import Budget, find_embedding, hosts, inner_codes  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else "."
res = find_embedding(hosts.q72(), inner_codes.steane(), budget=Budget(cpu_seconds=60), seed=1)
print(res.summary())
if res.status != "found":
    sys.exit("not found within the budget (this is not a proof that none exists)")
r = res.report
print("escape (Z errors, X errors):", r.escape, " f_X = %d, f_Z = %d" % (r.spectators["f_X"], r.spectators["f_Z"]))
fig = res.embedding.plot(logicals=True)
fig.savefig(os.path.join(out, "steane_in_q72.pdf"))
fig.savefig(os.path.join(out, "steane_in_q72.png"), dpi=600)
