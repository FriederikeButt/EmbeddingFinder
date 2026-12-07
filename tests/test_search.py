import pytest

from embedfind import Budget, Resources, SpectatorRule, find_embedding, hosts, inner_codes

PRODUCT_ROLES = Resources(roles=frozenset({"zero", "plus", "bell"}))


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        find_embedding(hosts.bb72(), inner_codes.qrm15(), 5)              # 75 > 72 qubits
    with pytest.raises(ValueError):
        find_embedding(hosts.bb72(), inner_codes.steane(), 1, distance=4)
    with pytest.raises(ValueError):
        find_embedding(hosts.bb72(), inner_codes.steane(), method="magic")


def test_not_found_is_never_a_proof():
    """a tiny budget: status 'not_found_within_budget', attempts listed, no other status exists"""
    r = find_embedding(hosts.bb72(), inner_codes.steane(), 2, method="anneal", budget=Budget(cpu_seconds=2))
    assert r.status == "not_found_within_budget" and r.embedding is None
    assert r.attempts and all(not a.complete for a in r.attempts)
    assert "2 copies of steane in bb72" in r.scope


def test_progress_callback():
    seen = []
    find_embedding(hosts.bb72(), inner_codes.steane(), 2, method="anneal", budget=Budget(cpu_seconds=2),
                   progress=seen.append)
    assert seen and "attempt" in seen[0]


@pytest.mark.slow
def test_auto_small_host_uses_sat():
    """tri27 (n = 27 <= 50): SAT without ansatz first (Steane found in about 1 s)"""
    r = find_embedding(hosts.tricycle("tri27"), inner_codes.steane(), resources=PRODUCT_ROLES,
                       budget=Budget(cpu_seconds=60))
    assert r.status == "found" and r.report.ok and r.attempts[0].method == "sat"


@pytest.mark.slow
def test_auto_bb72_uses_annealing():
    """BB72: annealing first, default spectator rule (|0̄⟩ penalty 10, no hard cap).  Measured: with
    max_zero_fixed = 0 (all |+̄⟩) nothing was found in 120 s (72 s annealing + 48 s sweep)"""
    r = find_embedding(hosts.bb72(), inner_codes.steane(), budget=Budget(cpu_seconds=90), seed=1)
    assert r.status == "found" and r.report.ok and r.attempts[0].method == "anneal"


@pytest.mark.slow
def test_resources_respected_by_annealing():
    """products only (no Bell, no GHZ): a found embedding uses only |0>, |+>"""
    r = find_embedding(hosts.bb72(), inner_codes.steane(), method="anneal",
                       resources=Resources(roles=frozenset({"zero", "plus"})), budget=Budget(cpu_seconds=60), seed=1)
    if r.status == "found":
        c = r.embedding.counts()
        assert c["pairs"] == c["ghzX"] == c["ghzZ"] == 0
