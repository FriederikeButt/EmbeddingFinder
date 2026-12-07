"""Use your own inner code: the Shor code [[9,1,3]], given by which qubits each check acts on.

    python3 examples/06_own_inner_code.py

About 7 seconds. embedfind works out the distance and the logical operators itself.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))  # embedfind is not installed

from embedfind import InnerCode, find_embedding, hosts  # noqa: E402

shor = InnerCode.from_supports(
    9,                                                         # number of qubits
    X=[[0, 1, 2, 3, 4, 5], [3, 4, 5, 6, 7, 8]],                # X checks
    Z=[[0, 1], [1, 2], [3, 4], [4, 5], [6, 7], [7, 8]],        # Z checks
)
print(shor.name, "distance", shor.d)

result = find_embedding(hosts.bb72(), shor)
print(result.status, result.embedding)
print("escape distance (Z errors, X errors):", result.report.escape["checks+spectators"])

# A host code of your own works the same way:  from embedfind import Code;  my_host = Code(HX, HZ)
