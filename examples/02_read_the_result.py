"""Read a result: which host qubit does what, and how good the embedding is.

    python3 examples/02_read_the_result.py

About 2 seconds. docs/USING_RESULTS.md explains every line of the output.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))  # embedfind is not installed

from embedfind import find_embedding, hosts, inner_codes  # noqa: E402

result = find_embedding(hosts.bb72(), inner_codes.steane())
emb = result.embedding      # the recipe
rep = result.report         # the exact check

# The recipe. Host qubits are numbered 0 ... 71.
print("Steane code on host qubits:", emb.copies[0])        # entry i holds qubit i of the Steane code
print("the same, by name:", emb.qubit_names(emb.copies[0]))
print("start in |0>:", emb.zero)
print("start in |+>:", emb.plus)
print("Bell pairs:", emb.bell)

# The check.
print("everything correct:", rep.ok)
print("escape distance (Z errors, X errors):", rep.escape["checks+spectators"])
print("other logical qubits of the host: %d end in |+>, %d in |0>" % (rep.spectators["f_X"], rep.spectators["f_Z"]))

# The moved logical qubit, as host operators.
xs, zs, _ = emb.targets()
print("logical X on host qubits", xs[0])
print("logical Z on host qubits", zs[0])
