"""Annealing state (a dict) and conversion to and from :class:`Embedding`.

kind[i] in S (code), P (|+>), O (|0>), B (Bell member), GZ / GX (GHZ3 member); pairs = sorted (a, b); ghz = [("Z"|"X",
(a, b, c))]; place = {host qubit: position p = n_Q c + a}.  "GZ"/"Z" is ``Embedding.ghz_z`` and "GX"/"X" is
``Embedding.ghz_x`` (same constraint convention as sat/model.py and verify.py: an X-type vector is constant on a Z-GHZ
triple and has even weight on an X-GHZ triple).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from ..embedding import Embedding

S, P, O, B, GZ, GX = "S", "P", "O", "B", "GZ", "GX"

__all__ = ["S", "P", "O", "B", "GZ", "GX", "copy_state", "check_state", "state_from_embedding", "embedding_from_state"]


def copy_state(st: dict) -> dict:
    return dict(kind=list(st["kind"]), pairs=list(st["pairs"]), ghz=list(st["ghz"]), place=dict(st["place"]))


def check_state(st: dict) -> None:
    """consistency (labels partition the qubits, pair / GHZ members carry their labels); AssertionError otherwise"""
    kind = st["kind"]
    n = len(kind)
    cnt = [0] * n
    for a, b in st["pairs"]:
        assert kind[a] == B and kind[b] == B and a < b
        cnt[a] += 1
        cnt[b] += 1
    for typ, t in st["ghz"]:
        for i in t:
            assert kind[i] == (GZ if typ == "Z" else GX)
            cnt[i] += 1
    for i in range(n):
        if kind[i] in (B, GZ, GX):
            assert cnt[i] == 1, (i, kind[i], cnt[i])
        elif kind[i] == S:
            assert i in st["place"]
        else:
            assert kind[i] in (P, O) and cnt[i] == 0
    assert sorted(st["place"]) == [i for i in range(n) if kind[i] == S]


def state_from_embedding(E: Embedding) -> dict:
    n, nq = E.host.n, E.inner.n
    kind: List[str] = [P] * n
    place: Dict[int, int] = {}
    for c, cp in enumerate(E.copies):
        for a, q in enumerate(cp):
            kind[q] = S
            place[int(q)] = c * nq + a
    for q in E.zero:
        kind[q] = O
    pairs: List[Tuple[int, int]] = []
    for a, b in E.bell:
        kind[a] = kind[b] = B
        pairs.append((min(a, b), max(a, b)))
    ghz = []
    for typ, lab, trs in (("Z", GZ, E.ghz_z), ("X", GX, E.ghz_x)):
        for t in trs:
            for i in t:
                kind[i] = lab
            ghz.append((typ, tuple(sorted(int(i) for i in t))))
    return dict(kind=kind, pairs=pairs, ghz=ghz, place=place)


def embedding_from_state(host, inner, m: int, st: dict, meta=None) -> Embedding:
    nq = inner.n
    copies = [[None] * nq for _ in range(m)]
    for q, p in st["place"].items():
        copies[p // nq][p % nq] = int(q)
    kind = st["kind"]
    return Embedding(host, inner, copies,
                     zero=[i for i, k in enumerate(kind) if k == O], plus=[i for i, k in enumerate(kind) if k == P],
                     bell=[tuple(p) for p in st["pairs"]],
                     ghz_x=[t for typ, t in st["ghz"] if typ == "X"], ghz_z=[t for typ, t in st["ghz"] if typ == "Z"],
                     meta=meta)
