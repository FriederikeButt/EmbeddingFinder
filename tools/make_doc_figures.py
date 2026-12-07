"""Make the figure used in the docs (docs/img/).

    PYTHONPATH=src python3 -B tools/make_doc_figures.py

steane_in_bb72.svg: the embedding of docs/GETTING_STARTED.md section 1 (Steane in BB72, default options, seed 0),
drawn as SVG so that it is sharp at any size. The script checks that the search returned the embedding the guide
prints, and stops otherwise. About 3 CPU seconds.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")

from embedfind import Budget, find_embedding, hosts, inner_codes  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUIDE_COPY = ['R40', 'R52', 'L01', 'R25', 'R21', 'R35', 'L23']

res = find_embedding(hosts.bb72(), inner_codes.steane(), budget=Budget(cpu_seconds=60))
emb = res.embedding
if res.status != "found" or emb.qubit_names(emb.copies[0]) != GUIDE_COPY:
    sys.exit("not the guide's embedding (status %s)" % res.status)
out = os.path.join(ROOT, "docs", "img", "steane_in_bb72.svg")
emb.plot().savefig(out, bbox_inches="tight")
print("wrote", out)
