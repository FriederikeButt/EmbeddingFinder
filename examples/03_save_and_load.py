"""Save an embedding to a file, load it again and check it from scratch.

    python3 examples/03_save_and_load.py [folder]

Writes steane_in_bb72.json into the folder (default: the current folder). About 3 seconds.
"""
import json
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))  # embedfind is not installed

from embedfind import Embedding, find_embedding, hosts, inner_codes, verify  # noqa: E402

folder = sys.argv[1] if len(sys.argv) > 1 else "."
path = os.path.join(folder, "steane_in_bb72.json")

result = find_embedding(hosts.bb72(), inner_codes.steane())
result.embedding.save(path, report=result.report)
print("saved", path)

# With embedfind: load and recompute everything (nothing stored in the file is trusted).
again = Embedding.load(path)
print("check passed:", verify(again).ok)

# Without embedfind: it is plain JSON.
data = json.load(open(path))
print("Steane code on host qubits", data["copies"][0])
print("escape distance per detector model:", data["report_summary"]["escape"])
