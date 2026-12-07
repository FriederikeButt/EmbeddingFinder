"""Ask a different question: restrict the allowed states, limit the spectators in |0>, set a time limit.

    python3 examples/05_options.py

Uses BB72 [[72,12,6]]. About 25 seconds (the last search runs into its 10-second limit on purpose).
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))  # embedfind is not installed

from embedfind import Budget, Resources, SpectatorRule, find_embedding, hosts, inner_codes  # noqa: E402

host = hosts.bb72()
steane = inner_codes.steane()

# Only |0>, |+> and Bell pairs for the other host qubits (no GHZ triples):
no_ghz = Resources(roles=frozenset({"zero", "plus", "bell"}))
result = find_embedding(host, steane, resources=no_ghz, budget=Budget(cpu_seconds=60))
print("no GHZ:", result.status, result.embedding)

# At most 2 of the host's other logical qubits may end in |0> (max_zero_fixed=0 would mean: all in |+>):
result = find_embedding(host, steane, spectators=SpectatorRule(max_zero_fixed=2), budget=Budget(cpu_seconds=60))
print("at most 2 spectators in |0>:", result.status, "f_Z =", result.report.spectators["f_Z"] if result.report else None)

# A search that runs out of time. "not_found_within_budget" does NOT mean that no embedding exists.
result = find_embedding(host, steane, copies=2, budget=Budget(cpu_seconds=10), seed=1)
print("two copies, 10 s:", result.status)
for attempt in result.attempts:        # what was tried, and with which restrictions
    print("   ", attempt.method, attempt.outcome, attempt.restrictions)

# Other options: distance=4 (needs an inner code of distance >= 4), detectors="checks", seed=..., placement=...
# See docs/GETTING_STARTED.md section 6 and help(find_embedding).
