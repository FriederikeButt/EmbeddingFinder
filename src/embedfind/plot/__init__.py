"""Embedding figures and the logicals text output.  matplotlib is an optional extra ([plot]).

``plot_embedding(emb)`` (module ``figure``): the host lattice with every qubit named, code qubits in
the copy colour with a black outline, |0> grey, |+> orange, Bell members split |+> / |0> with a badge "k", GHZ members
"Gk", check dots, the target X̄ (red) / Z̄ (green) of copy 1 as fills; a diagram of the embedded code per copy; a legend
for every symbol.
``logicals_text(emb)`` lists the target X̄, Z̄ of every copy by host qubit names.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from . import style as S
from .layout import layout as host_layout
from .figure import plot_embedding

__all__ = ["plot_embedding", "logicals_text", "host_layout"]


def _roles(emb):
    info = {}
    for c, cp in enumerate(emb.copies):
        for a, q in enumerate(cp):
            info[int(q)] = ("code", c, emb.inner.labels[a])
    for q in emb.zero:
        info[int(q)] = ("zero",)
    for q in emb.plus:
        info[int(q)] = ("plus",)
    for k, (a, b) in enumerate(emb.bell):
        info[int(a)] = info[int(b)] = ("bell", k + 1)
    for typ, trs in (("X", emb.ghz_x), ("Z", emb.ghz_z)):
        for k, t in enumerate(trs):
            for q in t:
                info[int(q)] = ("ghz", typ, k + 1)
    return info


def logicals_text(emb, title: Optional[str] = None, label: str = "") -> str:
    """Target X̄ and Z̄ of every copy (host qubit names), representative 'fewest code qubits, then lowest weight'.
    x_k . z_j = delta_kj is asserted."""
    xs, zs, _ = emb.targets()
    n = emb.host.n
    vec = lambda sup: np.bincount([int(q) for q in sup], minlength=n) % 2
    out = [title or "Target logical operators", "",
           "Representative: among all extensions of the inner-code X-bar, Z-bar by host checks and the outside state, the "
           "fewest", "code qubits, then the lowest weight. Any product with host stabilizers gives an equivalent "
           "operator.", ""]
    out.append("%s%d x %s in %s" % (("(%s) " % label) if label else "", emb.m, emb.inner.name, emb.host.name))
    for k in range(emb.m):
        for j in range(emb.m):
            assert int(vec(xs[k]) @ vec(zs[j])) % 2 == (1 if j == k else 0)
        for t, sup in (("X", xs[k]), ("Z", zs[k])):
            out.append("  copy %d  %s-bar (weight %2d): %s" % (k + 1, t, len(sup),
                                                               " ".join(emb.host.qubit_name(int(q)) for q in sup)))
    return "\n".join(out) + "\n"
