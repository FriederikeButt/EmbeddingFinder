"""The embedding data model.

An embedding places m copies of an inner code Q on host qubits (``copies[c][p]`` = host qubit of position p of copy c)
and gives every other host qubit an outside role: |0⟩ (``zero``), |+⟩ (``plus``), a Bell pair |00⟩+|11⟩ (``bell``), an
X-GHZ triple |+++⟩+|−−−⟩ (``ghz_x``: stabilizers X_aX_b, X_bX_c, Z_aZ_bZ_c) or a Z-GHZ triple |000⟩+|111⟩ (``ghz_z``:
Z_aZ_b, Z_bZ_c, X_aX_bX_c).  The order of the Bell and GHZ lists is kept (figures number them by list order).

Outside constraint rows:
  R_X = {e_i : i in zero} ∪ {e_i + e_j : (i,j) in bell} ∪ {e_a+e_b, e_b+e_c : (a,b,c) in ghz_z}
        ∪ {e_a+e_b+e_c : (a,b,c) in ghz_x};
  R_Z is the mirror (plus in place of zero, ghz_x <-> ghz_z).
  An X-type vector v acts trivially on the outside state iff R_X v = 0.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import gf2
from .codes.base import Code
from .codes.inner import InnerCode

__all__ = ["Embedding", "ROLE_CODES"]

ROLE_CODES = {"code": 0, "zero": 1, "plus": 2, "bell": 3, "ghz_x": 4, "ghz_z": 5}


def _tup(xs) -> tuple:
    return tuple(int(x) for x in xs)


class Embedding:
    """m copies of an inner code placed on host qubits, with a role for every other host qubit.

    The constructor checks that the roles partition the host qubits exactly; it does not check any code property
    (use :func:`embedfind.verify`). Treat an Embedding as immutable.

    Parameters
    ----------
    host : Code
    inner : InnerCode
    copies : list of lists of int
        ``copies[c][p]`` is the host qubit of inner-code position p in copy c.
    zero, plus : list of int
        Host qubits prepared in |0⟩ and in |+⟩.
    bell : list of (int, int)
        Bell pairs |00⟩+|11⟩.
    ghz_x : list of (int, int, int)
        X-type GHZ triples |+++⟩+|−−−⟩ (stabilizers X_aX_b, X_bX_c, Z_aZ_bZ_c).
    ghz_z : list of (int, int, int)
        Z-type GHZ triples |000⟩+|111⟩ (stabilizers Z_aZ_b, Z_bZ_c, X_aX_bX_c).
    readouts_x, readouts_z : list of lists of int, optional
        Extra measured X-type / Z-type operators (supports), used by the detector model "checks+readouts".
    meta : dict, optional
        Free-form information (method, seed, ...); saved with the embedding.
    distance : int, optional
        The escape distance d_t this embedding claims. ``verify`` uses it when no distance is given
        (None = the inner distance d_Q).
    detectors : str, optional
        The detector model of that claim (None = "checks+spectators").

    Raises
    ------
    ValueError
        If a qubit has two roles or none, an index is out of range, or a copy has the wrong length.

    Examples
    --------
    >>> # a host with n = 12 qubits: 7 code qubits, two |0⟩, one |+⟩, one Bell pair
    >>> e = Embedding(host, inner, copies=[[0, 1, 2, 3, 4, 5, 6]], zero=[7, 8], plus=[9], bell=[(10, 11)])
    >>> e.counts()["pairs"]
    1
    """

    def __init__(self, host: Code, inner: InnerCode, copies: Sequence[Sequence[int]], zero: Sequence[int] = (),
                 plus: Sequence[int] = (), bell: Sequence[Sequence[int]] = (), ghz_x: Sequence[Sequence[int]] = (),
                 ghz_z: Sequence[Sequence[int]] = (), readouts_x: Sequence[Sequence[int]] = (),
                 readouts_z: Sequence[Sequence[int]] = (), meta: Optional[dict] = None,
                 distance: Optional[int] = None, detectors: Optional[str] = None):
        self.host = host
        self.inner = inner
        self.copies: Tuple[Tuple[int, ...], ...] = tuple(_tup(c) for c in copies)
        self.zero: Tuple[int, ...] = tuple(sorted(_tup(zero)))
        self.plus: Tuple[int, ...] = tuple(sorted(_tup(plus)))
        self.bell: Tuple[Tuple[int, int], ...] = tuple(_tup(p) for p in bell)
        self.ghz_x: Tuple[Tuple[int, int, int], ...] = tuple(_tup(t) for t in ghz_x)
        self.ghz_z: Tuple[Tuple[int, int, int], ...] = tuple(_tup(t) for t in ghz_z)
        self.readouts_x = tuple(tuple(sorted(_tup(r))) for r in readouts_x)
        self.readouts_z = tuple(tuple(sorted(_tup(r))) for r in readouts_z)
        self.meta = dict(meta or {})
        # the escape distance d_t this embedding claims and the detector model of the claim (None = d_Q / W)
        self.distance = int(distance) if distance is not None else None
        self.detectors = detectors
        self._validate()

    # ------------------------------------------------------------------ validation
    def _validate(self):
        n, nQ = self.host.n, self.inner.n
        if not self.copies:
            raise ValueError("an embedding needs at least one copy")
        for c, cp in enumerate(self.copies):
            if len(cp) != nQ:
                raise ValueError("copy %d has %d positions, inner code has %d" % (c, len(cp), nQ))
        for p in self.bell:
            if len(p) != 2:
                raise ValueError("Bell pair %r is not a pair" % (p,))
        for t in self.ghz_x + self.ghz_z:
            if len(t) != 3:
                raise ValueError("GHZ triple %r is not a triple" % (t,))
        allq = [q for cp in self.copies for q in cp] + list(self.zero) + list(self.plus) + \
               [q for p in self.bell for q in p] + [q for t in self.ghz_x + self.ghz_z for q in t]
        if any(q < 0 or q >= n for q in allq):
            raise ValueError("qubit index out of range")
        if len(allq) != len(set(allq)):
            dup = sorted({q for q in allq if allq.count(q) > 1})
            raise ValueError("roles overlap on qubits %s" % dup[:10])
        if len(allq) != n:
            miss = sorted(set(range(n)) - set(allq))
            raise ValueError("roles do not cover the host: %d qubits unassigned, e.g. %s" % (len(miss), miss[:10]))
        for r in self.readouts_x + self.readouts_z:
            if any(q < 0 or q >= n for q in r):
                raise ValueError("readout index out of range")

    # ------------------------------------------------------------------ basic data
    @property
    def m(self) -> int:
        """number of copies"""
        return len(self.copies)

    @property
    def n(self) -> int:
        """number of host qubits"""
        return self.host.n

    @property
    def S(self) -> Tuple[int, ...]:
        """host qubits of the code positions, in position order (copy-major)"""
        return tuple(q for cp in self.copies for q in cp)

    def counts(self) -> Dict[str, object]:
        """number of qubits per role: ``code``, ``per_copy``, ``zero``, ``plus``, ``pairs`` (Bell), ``ghzX``,
        ``ghzZ``, ``n``"""
        return dict(code=len(self.S), per_copy=[len(c) for c in self.copies], zero=len(self.zero),
                    plus=len(self.plus), pairs=len(self.bell), ghzX=len(self.ghz_x), ghzZ=len(self.ghz_z), n=self.n)

    def roles(self) -> np.ndarray:
        """role code per host qubit, as an array of length n: 0 code, 1 |0⟩, 2 |+⟩, 3 Bell, 4 GHZ_X, 5 GHZ_Z
        (``ROLE_CODES``)"""
        r = np.full(self.n, -1, np.int64)
        r[list(self.S)] = ROLE_CODES["code"]
        r[list(self.zero)] = ROLE_CODES["zero"]
        r[list(self.plus)] = ROLE_CODES["plus"]
        for p in self.bell:
            r[list(p)] = ROLE_CODES["bell"]
        for t in self.ghz_x:
            r[list(t)] = ROLE_CODES["ghz_x"]
        for t in self.ghz_z:
            r[list(t)] = ROLE_CODES["ghz_z"]
        return r

    # ------------------------------------------------------------------ linear-algebra views
    def outside_rows(self, kind: str) -> np.ndarray:
        """R_X (kind 'X') or R_Z (kind 'Z') as rows over the n host qubits"""
        n = self.n
        rows: List[np.ndarray] = []
        I = np.eye(n, dtype=np.uint8)
        fixed = self.zero if kind == "X" else self.plus
        rows += [I[i] for i in fixed]
        rows += [I[a] ^ I[b] for a, b in self.bell]
        parity, alleq = (self.ghz_x, self.ghz_z) if kind == "X" else (self.ghz_z, self.ghz_x)
        rows += [I[a] ^ I[b] ^ I[c] for a, b, c in parity]
        rows += [r for a, b, c in alleq for r in (I[a] ^ I[b], I[b] ^ I[c])]
        return np.array(rows, np.uint8).reshape(len(rows), n)

    def inner_matrices(self):
        """(QX, QZ, LX, LZ) of Q^m over the m n_Q positions (``InnerCode.multi``)"""
        return self.inner.multi(self.m)

    def lift(self, M) -> np.ndarray:
        """rows over positions -> rows over host qubits (ι)"""
        M = gf2.as_matrix(M, len(self.S))
        out = np.zeros((len(M), self.n), np.uint8)
        out[:, list(self.S)] = M
        return out

    def readout_matrix(self, kind: str) -> np.ndarray:
        """the readouts of type ``kind`` ('X' or 'Z') as rows over the host qubits"""
        rs = self.readouts_x if kind == "X" else self.readouts_z
        M = np.zeros((len(rs), self.n), np.uint8)
        for i, r in enumerate(rs):
            M[i, list(r)] = 1
        return M

    # ------------------------------------------------------------------ target logicals
    def target_conditions(self, kind: str, t: int, v) -> Dict[str, bool]:
        """The C1 conditions for a candidate target X̄_t (kind 'X') or Z̄_t (kind 'Z'):
        commutes with the other host checks, trivial on the outside state, v|S in L_t + Q (positions), not a stabilizer."""
        v = np.asarray(v, np.int64) % 2
        QX, QZ, LX, LZ = self.inner_matrices()
        Hc, Hs, Q, L = ((self.host.HZ, self.host.HX, QX, LX) if kind == "X" else (self.host.HX, self.host.HZ, QZ, LZ))
        S = list(self.S)
        R = self.outside_rows(kind)
        return dict(commutes=not ((Hc.astype(np.int64) @ v) % 2).any(),
                    outside_trivial=not len(R) or not ((R.astype(np.int64) @ v) % 2).any(),
                    inner_logical=gf2.in_span((v[S] + L[t]) % 2, Q),
                    not_stabilizer=not gf2.in_span(v, Hs))

    def check_targets(self, xs, zs) -> Dict[str, object]:
        """Check stored targets (lists of host-qubit index lists or 0/1 vectors, one per copy)."""
        X = [self._vec(x) for x in xs]
        Z = [self._vec(z) for z in zs]
        per = {}
        for t in range(self.m):
            per["X%d" % (t + 1)] = self.target_conditions("X", t, X[t])
            per["Z%d" % (t + 1)] = self.target_conditions("Z", t, Z[t])
        G = np.array([[int(np.dot(x, z)) % 2 for z in Z] for x in X])
        ok = all(all(d.values()) for d in per.values()) and np.array_equal(G, np.eye(self.m, dtype=G.dtype))
        return dict(ok=bool(ok), per_target=per, pairing_identity=bool(np.array_equal(G, np.eye(self.m, dtype=G.dtype))))

    def _vec(self, x) -> np.ndarray:
        """numpy array of shape (n,) = 0/1 vector; any other sequence = list of host qubits (support)"""
        if isinstance(x, np.ndarray) and x.shape == (self.n,):
            return x.astype(np.int64) % 2
        v = np.zeros(self.n, np.int64)
        v[[int(q) for q in x]] = 1
        return v

    def targets(self, rule: str = "fewest_code_then_weight"):
        """Target logicals of every copy as lists of host qubits.

        Returns ``(xs, zs, info)``: ``xs[t]`` and ``zs[t]`` are the supports of X̄_t and Z̄_t. Among all valid
        representatives the rule ``"fewest_code_then_weight"`` picks the one with the fewest code qubits, then the
        lowest weight."""
        from .verify import target_representatives
        return target_representatives(self, rule=rule)

    # ------------------------------------------------------------------ io
    def save(self, path, targets=None, report=None) -> None:
        """Write the embedding as JSON (schema ``embedfind.embedding/2``).

        The host is stored by its catalogue parameters or by its matrices, with a sha256 fingerprint.
        ``targets``: optional ``(xs, zs)`` (e.g. the first two entries of :meth:`targets`); stored and re-checked
        on load. ``report``: a :class:`~embedfind.verify.VerificationReport` to store with the embedding, with a
        short summary."""
        from .io import save_embedding
        save_embedding(self, path, targets=targets, report=report)

    @classmethod
    def load(cls, path, check_targets: bool = True) -> "Embedding":
        """Read an embedding JSON file (schema /2, or /1 of v0.1). The host fingerprint and the stored targets
        are checked; ``ValueError`` if they do not match."""
        from .io import load_embedding
        return load_embedding(path, check_targets=check_targets)

    def plot(self, ax=None, **style):
        """Draw the embedding (needs matplotlib); returns the Figure. See :func:`embedfind.plot.plot_embedding`."""
        from .plot import plot_embedding
        return plot_embedding(self, ax=ax, **style)

    # ------------------------------------------------------------------ display
    def qubit_names(self, qs) -> List[str]:
        """display names of host qubits, e.g. 'L(0,1)' for BB codes"""
        return [self.host.qubit_name(int(q)) for q in qs]

    def __repr__(self) -> str:
        c = self.counts()
        return ("Embedding(%s x %d in %s: code %d, |0> %d, |+> %d, Bell %d, GHZx %d, GHZz %d)"
                % (self.inner.name, self.m, self.host.name, c["code"], c["zero"], c["plus"], c["pairs"], c["ghzX"],
                   c["ghzZ"]))

    def same_roles(self, other: "Embedding") -> bool:
        """Equal as embeddings: same host fingerprint, inner code matrices, copies, roles; Bell/GHZ compared as sets
        of unordered tuples (list order is display only)."""
        if self.host.fingerprint() != other.host.fingerprint() or self.copies != other.copies:
            return False
        if not (np.array_equal(self.inner.QX, other.inner.QX) and np.array_equal(self.inner.QZ, other.inner.QZ)):
            return False
        us = lambda xs: sorted(tuple(sorted(x)) for x in xs)
        return (self.zero == other.zero and self.plus == other.plus and us(self.bell) == us(other.bell)
                and us(self.ghz_x) == us(other.ghz_x) and us(self.ghz_z) == us(other.ghz_z))
