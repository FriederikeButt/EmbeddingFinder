"""detectors(): the listed basis spans exactly the groups of verify (D, F), products of checks are right, and the
basis has minimum total weight (checked against all bases for a small case)."""
import itertools

import numpy as np
import pytest

from conftest import inventory

from embedfind import detectors, gf2, verify
from embedfind.verify import Analysis


def _mat(ds, n):
    M = np.zeros((len(ds), n), np.uint8)
    for i, d in enumerate(ds):
        M[i, list(d.qubits)] = 1
    return M


@pytest.mark.parametrize("key", ["B1", "B3"])
@pytest.mark.parametrize("side", ["X", "Z"])
def test_detector_groups(key, side):
    emb = inventory(key)
    A, dims = Analysis(emb), verify(emb).dims
    H = emb.host.HX if side == "X" else emb.host.HZ
    for model, G, dim in (("checks", A.D(side), dims["dim_D" + side]),
                          ("checks+spectators", A.F(side), dims["dim_F" + side])):
        ds = detectors(emb, side, model)
        M = _mat(ds, emb.n)
        assert len(ds) == dim == gf2.rank(M) == gf2.rank(np.vstack([M, G]))
        nD = dims["dim_D" + side]
        assert [d.kind for d in ds] == ["checks"] * nD + ["spectator"] * (len(ds) - nD)
        for d in ds[:nD]:
            assert np.array_equal(H[list(d.checks)].sum(axis=0) % 2, _mat([d], emb.n)[0])
            assert d.check_names == tuple(emb.host.check_name(side, r) for r in d.checks)
        assert gf2.rank(np.vstack([M[:nD], A.D(side)])) == nD          # D-part spans D exactly


def test_minimum_total_weight_small_case():
    """B1, side Z, checks only: 6 detectors; compare with the best of all bases from the 2^6 - 1 group elements"""
    emb = inventory("B1")
    ds = detectors(emb, "Z", "checks")
    D = Analysis(emb).D("Z")
    els = [v for v in gf2.span_elements(D) if v.any()]
    els.sort(key=lambda v: int(v.sum()))
    best = sum(int(v.sum()) for v in els[:0])
    chosen, basis = [], gf2.IntBasis()            # greedy over sorted elements is optimal (matroid); recompute here
    for v in els:
        if basis.add(gf2.toint(v)):
            chosen.append(int(v.sum()))
    best = sum(chosen)
    assert sum(d.weight for d in ds) == best
    # and no basis of 6 elements among the lightest 12 is lighter
    light = els[:12]
    for comb in itertools.combinations(range(len(light)), len(D)):
        if gf2.rank(np.array([light[i] for i in comb])) == len(D):
            assert sum(int(light[i].sum()) for i in comb) >= best


def test_describe_and_errors():
    emb = inventory("B3")
    d = detectors(emb, "X")[0]
    assert d.describe(emb.host).startswith("%s (weight %d) = " % (d.label, d.weight))
    with pytest.raises(ValueError):
        detectors(emb, "Y")
    with pytest.raises(ValueError):
        detectors(emb, "X", "everything")
