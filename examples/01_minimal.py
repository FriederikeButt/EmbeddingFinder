"""The smallest example: place the Steane code [[7,1,3]] in the bivariate bicycle code BB72 [[72,12,6]].

Run it from the embedfind folder:

    python3 examples/01_minimal.py

It takes about 2 seconds and prints

    found
    Embedding(steane x 1 in bb72: code 7, |0> 31, |+> 32, Bell 1, GHZx 0, GHZz 0)

The second line: the Steane code sits on 7 host qubits, 31 host qubits start in |0>, 32 in |+>, 2 form a Bell pair.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))  # embedfind is not installed

from embedfind import find_embedding, hosts, inner_codes  # noqa: E402

result = find_embedding(hosts.bb72(), inner_codes.steane())
print(result.status)
print(result.embedding)
