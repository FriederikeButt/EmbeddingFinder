"""Compute the full automorphism group of an inner code once with the exact finder, verify every element
independently, and store a small generating set as package data (src/embedfind/data/inner_aut/<name>.json).

Reason: the exact finder enumerates the whole group; for cc19 (41 472 elements) that takes about 64 CPU s, too slow for
every ``cc19()`` call.  ``cc19()`` rebuilds the group from the stored generators (each re-verified) by closure and checks
the stored order.  Refuses to overwrite a file with a different group.

    /Library/Frameworks/Python.framework/Versions/3.9/bin/python3 -B -u tools/make_inner_aut.py cc19
"""
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PKG, "src"))
from embedfind.codes import inner as I  # noqa: E402

OUT = os.path.join(PKG, "src", "embedfind", "data", "inner_aut")


def group_hash(els):
    h = hashlib.sha256()
    for p in sorted(els):
        h.update(bytes(p))
    return h.hexdigest()


def main(name):
    if name != "cc19":
        raise SystemExit("only cc19 is supported")
    Q, C, _ = I._cc666_19()
    t = time.process_time()
    els = I.inner_automorphisms(C, C)
    t_find = time.process_time() - t
    span = I._span_ints(C)
    basis = [I.gf2.toint(v) for v in I.gf2.span_basis(C)]
    n = C.shape[1]

    def img(v, p):
        r = 0
        for q in range(n):
            if v >> q & 1:
                r |= 1 << p[q]
        return r
    # independent check of every element: a permutation, and the image of every basis vector lies in span C
    for p in els:
        assert sorted(p) == list(range(n))
        assert all(img(v, p) in span for v in basis)
    S = set(els)
    gens, closure = [], {tuple(range(n))}
    for p in els:                                   # greedy generating set in sorted order (deterministic)
        if p in closure:
            continue
        gens.append(p)
        closure = I._closure(gens, n)
        if len(closure) == len(S):
            break
    assert closure == S, (len(closure), len(S))
    d = dict(name=name, n=n, order=len(S), generators=[list(g) for g in gens], sha256_sorted=group_hash(S),
             method="exact finder (codes/inner.py inner_automorphisms), every element verified; %.1f CPU s" % t_find)
    os.makedirs(OUT, exist_ok=True)
    fn = os.path.join(OUT, name + ".json")
    if os.path.exists(fn):
        old = json.load(open(fn))
        if old["order"] != d["order"] or old["sha256_sorted"] != d["sha256_sorted"]:
            raise SystemExit("refusing to overwrite %s with a different group" % fn)
        print("unchanged:", fn)
        return
    with open(fn, "w") as f:
        json.dump(d, f, indent=1)
        f.write("\n")
    print("wrote", fn, "order", d["order"], "generators", len(gens), "finder %.1f s" % t_find)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "cc19")
