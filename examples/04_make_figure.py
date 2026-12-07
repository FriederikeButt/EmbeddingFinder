"""Draw an embedding and save the figure. Needs matplotlib.

    python3 examples/04_make_figure.py [folder]

Writes steane_in_bb72.png and steane_in_bb72.pdf. About 3 seconds.
Colours: code qubits coloured, |0> grey, |+> orange, Bell pair k marked "k" on both qubits; the logical X (red) and
Z (blue) of the moved qubit are framed. The small diagram at the bottom shows the Steane code with its host qubits.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))  # embedfind is not installed

import matplotlib  # noqa: E402
matplotlib.use("Agg")                     # draw into files, no window

from embedfind import find_embedding, hosts, inner_codes  # noqa: E402

folder = sys.argv[1] if len(sys.argv) > 1 else "."
emb = find_embedding(hosts.bb72(), inner_codes.steane()).embedding

fig = emb.plot()
fig.savefig(os.path.join(folder, "steane_in_bb72.png"), dpi=200)
fig.savefig(os.path.join(folder, "steane_in_bb72.pdf"))

# The same figure with two host checks drawn in (row 0 of H_X and row 0 of H_Z), without the logicals:
fig = emb.plot(logicals=False, stabilizers_x=[0], stabilizers_z=[0])
fig.savefig(os.path.join(folder, "steane_in_bb72_checks.png"), dpi=200)
print("figures written to", os.path.abspath(folder))
