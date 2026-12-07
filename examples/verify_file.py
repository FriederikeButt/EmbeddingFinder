"""Verify a saved embedding (embedfind JSON) exactly, with an optional stim cross-check of the fault distance.

    python3 examples/verify_file.py embedding.json [--stim]
"""
import json
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))  # embedfind is not installed

from embedfind import Embedding, verify  # noqa: E402

emb = Embedding.load(sys.argv[1])
rep = verify(emb, stim_check="--stim" in sys.argv)
print(emb)
print("ok:", rep.ok)
print("escape distance per detector model:", rep.escape)
print("spectators:", json.dumps(rep.spectators, default=str))
if rep.stim_crosscheck is not None:
    print("stim:", rep.stim_crosscheck)
