import itertools

import numpy as np
import pytest

from embedfind import gf2


def brute_rank(M):
    M = gf2.as_matrix(M)
    span = {bytes(v) for v in gf2.span_elements(M)} if len(M) <= 12 else None
    return int(np.log2(len(span)))


@pytest.mark.parametrize("seed", range(20))
def test_rank_nullspace_solve(seed):
    rng = np.random.default_rng(seed)
    r, n = rng.integers(1, 9), rng.integers(1, 14)
    M = rng.integers(0, 2, (r, n)).astype(np.uint8)
    rk = gf2.rank(M)
    assert rk == brute_rank(M)
    K = gf2.nullspace(M)
    assert len(K) == n - rk
    assert not ((M.astype(int) @ K.T) % 2).any()
    assert gf2.rank(K) == len(K)
    # solve_affine: a consistent rhs is solved, an inconsistent one gives None
    y0 = rng.integers(0, 2, n)
    rhs = (M.astype(int) @ y0) % 2
    y = gf2.solve_affine(M, rhs)
    assert y is not None and np.array_equal((M.astype(int) @ y) % 2, rhs)
    reach = {tuple((M.astype(int) @ np.array(v)) % 2) for v in itertools.product((0, 1), repeat=n)}
    for t in itertools.product((0, 1), repeat=r):
        assert (gf2.solve_affine(M, t) is not None) == (t in reach)


@pytest.mark.parametrize("seed", range(10))
def test_int_variants_agree(seed):
    rng = np.random.default_rng(100 + seed)
    r, n = 7, 12
    M = rng.integers(0, 2, (r, n)).astype(np.uint8)
    B = gf2.IntBasis(gf2.toint(v) for v in M)
    assert B.rank() == gf2.rank(M)
    for _ in range(20):
        v = rng.integers(0, 2, n)
        assert B.contains(gf2.toint(v)) == gf2.in_span(v, M)
    assert np.array_equal(gf2.fromint(gf2.toint(M[0]), n), M[0])
    # affine_solve_int: rows (a, b) mean a . beta = b
    beta0 = int(rng.integers(0, 2 ** n))
    rows = [(gf2.toint(v), gf2.popcount(gf2.toint(v) & beta0) & 1) for v in M]
    beta = gf2.affine_solve_int(rows)
    assert beta is not None and all(gf2.popcount(a & beta) & 1 == b for a, b in rows)
    rows_bad = rows + [(rows[0][0] ^ rows[1][0], 1 ^ rows[0][1] ^ rows[1][1])]
    if rows[0][0] ^ rows[1][0]:
        assert gf2.affine_solve_int(rows_bad) is None
    assert gf2.combine(0b101, [1, 2, 4]) == 5


def test_inv_intersect_complement():
    rng = np.random.default_rng(7)
    while True:
        G = rng.integers(0, 2, (6, 6)).astype(np.uint8)
        if gf2.rank(G) == 6:
            break
    assert np.array_equal((G.astype(int) @ gf2.inv(G)) % 2, np.eye(6, dtype=int))
    with pytest.raises(ValueError):
        gf2.inv(np.ones((3, 3)))
    A = rng.integers(0, 2, (4, 10)); B = rng.integers(0, 2, (5, 10))
    I = gf2.intersect(A, B)
    assert gf2.rank(I) == gf2.rank(A) + gf2.rank(B) - gf2.rank(np.vstack([A, B]))
    assert all(gf2.in_span(v, A) and gf2.in_span(v, B) for v in I)
    C = gf2.complement_basis(A, np.eye(10, dtype=np.uint8))
    assert gf2.rank(np.vstack([A, C])) == 10 and len(C) == 10 - gf2.rank(A)
    assert gf2.quotient_dim(B, A) == gf2.rank(np.vstack([A, B])) - gf2.rank(A)
    assert gf2.rank(np.zeros((0, 5))) == 0 and gf2.nullspace(np.zeros((0, 5))).shape == (5, 5)
