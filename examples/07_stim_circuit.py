"""Turn an embedding into a stim circuit, for simulations or decoding with your own tools. Needs stim.

    python3 examples/07_stim_circuit.py [folder]

The circuit is the setting of embedfind's check: the inner code already in place, noisy preparation of the other host
qubits, one layer of noise, then one perfect round of host checks (and spectators). It is a model, not a hardware
schedule. About 3 seconds.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))  # embedfind is not installed

from embedfind import find_embedding, hosts, inner_codes  # noqa: E402
from embedfind.circuits import export_stim  # noqa: E402

folder = sys.argv[1] if len(sys.argv) > 1 else "."
emb = find_embedding(hosts.bb72(), inner_codes.steane()).embedding

for basis in ("Z", "X"):          # "Z": the observable is the logical Z (it catches X errors); "X": the other way round
    circuit = export_stim(emb, basis=basis, p=1e-3)
    path = os.path.join(folder, "steane_in_bb72_%s.stim" % basis)
    circuit.to_file(path)
    print(path, ":", circuit.num_qubits, "qubits,", circuit.num_detectors, "detectors,",
          circuit.num_observables, "observable")

# Sample it, for example:
sampler = circuit.compile_detector_sampler()
detections, flips = sampler.sample(1000, separate_observables=True)
print("shots with a detection:", int(detections.any(axis=1).sum()), "of 1000")
