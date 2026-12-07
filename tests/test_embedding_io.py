import json
import os

import numpy as np
import pytest

from conftest import INV, KEYS, inventory
from embedfind import Embedding, hosts, inner_codes
from embedfind.io import embedding_from_dict, embedding_to_dict, load_embedding


@pytest.mark.parametrize("key", KEYS)
def test_fixture_loads_and_counts(key, expected):
    e = inventory(key)                       # stored targets are re-verified on load (C1)
    ex = expected[key]
    assert e.counts() == ex["counts"]
    assert e.host.name == ex["host"] and e.m == ex["m"]
    assert e.host.naming == "standard"
    assert sum(len(c) for c in e.copies) + len(e.zero) + len(e.plus) + 2 * len(e.bell) + 3 * (len(e.ghz_x) + len(e.ghz_z)) == e.n


@pytest.mark.parametrize("key", KEYS)
def test_json_round_trip(key, tmp_path):
    e = inventory(key)
    t = e.meta["stored_targets"]
    p = tmp_path / "e.json"
    e.save(p, targets=(t["x"], t["z"]))
    f = Embedding.load(p)
    assert f.same_roles(e) and f.bell == e.bell and f.ghz_x == e.ghz_x and f.ghz_z == e.ghz_z
    assert f.inner is e.inner                  # catalog inner code recognised (keeps its automorphisms)
    assert embedding_to_dict(f, targets=(t["x"], t["z"])) == embedding_to_dict(e, targets=(t["x"], t["z"]))


def test_load_rejects_bad_files():
    d = json.load(open(os.path.join(INV, "B1.json")))
    bad = json.loads(json.dumps(d))
    bad["host"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="fingerprint"):
        embedding_from_dict(bad)
    bad = json.loads(json.dumps(d))
    bad["targets"]["x"][0] = bad["targets"]["x"][0][1:]          # drop one qubit: no longer commutes / extends
    with pytest.raises(ValueError, match="C1"):
        embedding_from_dict(bad)
    assert embedding_from_dict(bad, check_targets=False).m == 1
    bad = json.loads(json.dumps(d))
    bad["plus"] = bad["plus"][1:]
    with pytest.raises(ValueError, match="cover"):
        embedding_from_dict(bad)
    bad = json.loads(json.dumps(d))
    bad["zero"] = bad["zero"] + [bad["plus"][0]]
    with pytest.raises(ValueError, match="overlap"):
        embedding_from_dict(bad)
    bad = json.loads(json.dumps(d))
    bad["schema"] = "other"
    with pytest.raises(ValueError, match="schema"):
        embedding_from_dict(bad)


def test_outside_rows_semantics():
    """R_X v = 0 <=> the X-type operator v is trivial on the outside state.
    X-GHZ |+++>+|--->: stabilizers X_aX_b, X_bX_c, Z_aZ_bZ_c, so X_aX_b trivial, X_aX_bX_c not; Z_aZ_bZ_c trivial, Z_aZ_b not.
    Bell |00>+|11>: X_aX_b and Z_aZ_b trivial, X_a not.  |0>: Z trivial, X not."""
    e = inventory("B5")                        # has 2 X-GHZ triples
    RX, RZ = e.outside_rows("X").astype(int), e.outside_rows("Z").astype(int)
    triv = lambda R, qs: not ((R @ np.bincount(qs, minlength=e.n)) % 2).any()
    a, b, c = e.ghz_x[0]
    assert triv(RX, [a, b]) and triv(RX, [b, c]) and not triv(RX, [a, b, c]) and not triv(RX, [a])
    assert triv(RZ, [a, b, c]) and not triv(RZ, [a, b]) and not triv(RZ, [c])
    p, q = e.bell[0]
    assert triv(RX, [p, q]) and triv(RZ, [p, q]) and not triv(RX, [p]) and not triv(RZ, [q])
    assert triv(RZ, [e.zero[0]]) and not triv(RX, [e.zero[0]])
    assert triv(RX, [e.plus[0]]) and not triv(RZ, [e.plus[0]])
    f = inventory("F4")                        # has a Z-GHZ triple: the mirror
    a, b, c = f.ghz_z[0]
    RX, RZ = f.outside_rows("X").astype(int), f.outside_rows("Z").astype(int)
    triv = lambda R, qs: not ((R @ np.bincount(qs, minlength=f.n)) % 2).any()
    assert triv(RZ, [a, b]) and not triv(RZ, [a, b, c]) and triv(RX, [a, b, c]) and not triv(RX, [a, b])


def test_names_in_fixture_are_standard_for_sd48():
    """the package shows standard names for [[48,6,6]] too (the source data used internal names)"""
    e = inventory("F1")
    q = e.copies[0][0]
    assert e.host.qubit_name(q) != e.host.qubit_name(q, "internal") or q in (0, 24)
