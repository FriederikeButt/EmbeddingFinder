import os

import numpy as np
import pytest

from conftest import inventory
from embedfind import Code, hosts, inner_codes
from embedfind.options import Resources
from embedfind.sat import build_model
from embedfind.sat.backends import kissat_path
from embedfind.sat.model import r_complete
from embedfind.sat.run import sat_attempt
from embedfind.sat.sweep import sat_sweep  # noqa: F401
from embedfind.symmetry import instances

PRODUCT_ROLES = Resources(roles=frozenset({"zero", "plus", "bell"}))
SOLVER = "kissat" if kissat_path() else "pysat:cadical195"


def roles_of(E):
    out = {q: "zero" for q in E.zero}
    out.update({q: "plus" for q in E.plus})
    out.update({q: "bell" for pr in E.bell for q in pr})
    out.update({q: "ghz_x" for t in E.ghz_x for q in t})
    out.update({q: "ghz_z" for t in E.ghz_z for q in t})
    return out


def test_r_complete():
    """§2.5 item 5: 2628 < 2^12 for n = 72; 98 + 4753 < 2^13 for n = 98"""
    assert r_complete(72) == 12 and r_complete(98) == 13 and r_complete(144) == 14


def test_steane_into_steane():
    q = inner_codes.steane()
    h = Code(q.QX, q.QZ, name="steane-host")
    att, emb, rep = sat_attempt(h, q, 1)
    assert att.outcome == "sat" and att.complete and emb is not None and rep.ok


def test_cpu_limit_is_enforced():
    """the solver runs in a child process under RLIMIT_CPU: a hard instance stops at the limit (the in-process pysat
    interrupt did not fire)"""
    E = inventory("B1")
    M = build_model(E.host, E.inner, 1, placement=E.copies)
    for sv in ("pysat:cadical195",) + (("kissat",) if kissat_path() else ()):
        out, model, cpu = M.solve(solver=sv, cpu_limit=2)
        assert out in ("timeout", "sat") and cpu < 10


@pytest.mark.parametrize("key", ["F3", "F4", "F5", "B8"])
def test_fully_fixed_inventory_is_sat(key):
    """the model accepts known embeddings: fully fixed, the W-model CNF is SAT and the decoded embedding verifies
    (measured, kissat: 12 of 14 inventory embeddings SAT in <= 17 s, B6/B7 > 20 s; these four take <= 1 s)"""
    E = inventory(key)
    ng = max(len(E.ghz_x), len(E.ghz_z), 1)
    att, emb, rep = sat_attempt(E.host, E.inner, E.m, placement=E.copies, fix_roles=roles_of(E), fix_pairs=E.bell,
                                ghz_slots=ng, cpu_limit=60, solver=SOLVER)
    assert att.outcome == "sat" and rep.ok and emb.same_roles(E)


def test_fully_fixed_checks_only_unsat_F3():
    """F3 has checks-only escape (1, 3): fully fixed, the checks-only CNF must be UNSAT"""
    E = inventory("F3")
    att, emb, _ = sat_attempt(E.host, E.inner, E.m, detectors="checks", placement=E.copies, fix_roles=roles_of(E),
                              fix_pairs=E.bell, cpu_limit=60, solver=SOLVER)
    assert att.outcome == "unsat" and emb is None
    assert "fixed" in " ".join(att.restrictions)


def test_ansatz_restriction_is_recorded():
    h = hosts.tricycle("tri27")
    ins = instances(h, inner_codes.steane(), 1)[0]
    M = build_model(h, inner_codes.steane(), 1, sym=[ins])
    assert not M.complete and any("ansatz" in r for r in M.restrictions)
    M = build_model(h, inner_codes.steane(), 1, r=3)
    assert not M.complete and any("r_X" in r for r in M.restrictions)


@pytest.mark.slow
def test_steane_tri27_complete():
    """Steane in tri27 by SAT (measured: 1.0 s (W), 6.0 s (checks))"""
    h = hosts.tricycle("tri27")
    att, emb, rep = sat_attempt(h, inner_codes.steane(), 1, resources=PRODUCT_ROLES, cpu_limit=300,
                                solver=SOLVER)
    assert att.outcome == "sat" and rep.ok


@pytest.mark.slow
def test_qrm15_tri27_complete():
    """[[15,1,3]] in tri27 by SAT (measured: 3.8 s)"""
    h = hosts.tricycle("tri27")
    att, emb, rep = sat_attempt(h, inner_codes.qrm15(), 1, resources=PRODUCT_ROLES, cpu_limit=300,
                                solver=SOLVER)
    assert att.outcome == "sat" and rep.ok


@pytest.mark.slow
def test_sweep_tri27_steane():
    """symmetric sweep finds a verified Steane embedding in tri27 (measured: first instance g=1, 1.4 s, kissat)"""
    from embedfind.sat.sweep import sat_sweep
    h = hosts.tricycle("tri27")
    emb, rep, atts = sat_sweep(h, inner_codes.steane(), 1, per_instance_cpu=30, total_cpu=90, solver=SOLVER,
                               resources=PRODUCT_ROLES)
    assert emb is not None and rep.ok
    assert all("ansatz" in " ".join(a.restrictions) for a in atts)
