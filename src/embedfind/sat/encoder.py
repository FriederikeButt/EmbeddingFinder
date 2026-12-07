"""CNF encoder (constant TRUE = variable 1, Tseitin gates with a
cache for 2-input XORs, sequential-counter / totalizer cardinality constraints from PySAT)."""
from __future__ import annotations

from typing import List

from pysat.card import CardEnc, EncType

__all__ = ["Enc"]


class Enc:
    def __init__(self):
        self.nv = 1
        self.T = 1
        self.clauses: List[List[int]] = [[1]]
        self._x2 = {}

    def new(self) -> int:
        self.nv += 1
        return self.nv

    def AND(self, a, b):
        T = self.T
        if a == T:
            return b
        if b == T:
            return a
        if a == -T or b == -T:
            return -T
        c = self.new()
        self.clauses += [[-c, a], [-c, b], [c, -a, -b]]
        return c

    def XOR2(self, a, b):
        T = self.T
        if a == -T:
            return b
        if b == -T:
            return a
        if a == T:
            return -b
        if b == T:
            return -a
        if abs(a) == abs(b):
            return -T if a == b else T
        sgn = -1 if (a < 0) != (b < 0) else 1
        ka, kb = abs(a), abs(b)
        k2 = (min(ka, kb), max(ka, kb))
        if k2 in self._x2:
            return sgn * self._x2[k2]
        c = self.new()
        self.clauses += [[-c, ka, kb], [-c, -ka, -kb], [c, -ka, kb], [c, ka, -kb]]
        self._x2[k2] = c
        return sgn * c

    def XOR(self, lits):
        T = self.T
        rhs = False
        vs = []
        for l in lits:
            if l == -T:
                continue
            if l == T:
                rhs = not rhs
                continue
            if l < 0:
                rhs = not rhs
            vs.append(abs(l))
        acc = -T
        for v in vs:
            acc = self.XOR2(acc, v)
        return -acc if rhs else acc

    def OR(self, lits):
        T = self.T
        lits = [l for l in lits if l != -T]
        if any(l == T for l in lits):
            return T
        if not lits:
            return -T
        if len(lits) == 1:
            return lits[0]
        c = self.new()
        self.clauses.append([-c] + lits)
        for l in lits:
            self.clauses.append([c, -l])
        return c

    def eq(self, a, b, cond=()):
        nc = [-c for c in cond]
        self.clauses += [nc + [-a, b], nc + [a, -b]]

    def unit(self, lit):
        self.clauses.append([lit])

    def card(self, lits, k, kind):
        f = {"atmost": CardEnc.atmost, "atleast": CardEnc.atleast, "equals": CardEnc.equals}[kind]
        lits = [l for l in lits if l != -self.T]
        if kind == "atmost" and len(lits) <= k:
            return
        if kind == "atleast" and k <= 0:
            return
        if not lits:
            if (kind == "atleast" and k > 0) or (kind == "equals" and k > 0):
                self.clauses.append([-self.T])
            return
        enc = f(lits=lits, bound=k, top_id=self.nv,
                encoding=EncType.seqcounter if kind == "atmost" else EncType.totalizer)
        self.nv = max(self.nv, enc.nv)
        self.clauses += enc.clauses
