"""Embedding figure.

Everything is drawn in millimetres (y down):
* host lattice in a light grey rounded frame: one rounded square per host qubit (CELL mm apart), the host qubit name
  inside it; code qubits filled with a light tint of the copy colour and outlined in black (the only black outlines),
  |0> light grey, |+> light orange, Bell-pair members split |+> / |0> with a white slash and a dark badge "k" (pair k),
  GHZ members the same with a badge "Gk"; checks as small grey dots between the qubits; the target logicals of one copy
  (default copy 1) as fills: X̄ red, Z̄ green, a qubit in both split red / green;
* right of the lattice (or below it, for wide hosts / many copies): a diagram of the embedded code for every copy, each
  inner qubit drawn as a square with the name of the host qubit it sits on, the same fills, grey diagram lines;
* optional host checks (``stabilizers_x``, ``stabilizers_z``): numbered dots on every qubit a chosen check acts on
  (X checks red, Z checks blue; on BB hosts also on the check's own position);
* a legend below that explains every symbol.
Style: title 8.5 pt, legend Helvetica 7 pt, qubit names 5.2 pt centred on
3.8 mm squares (code qubits 4.2 mm, 4.8 mm pitch), Bell / GHZ numbers 4.9 pt in a disc on the square's top-left corner.
"""
from __future__ import annotations

import itertools
import math
from typing import Optional, Sequence

import numpy as np

from . import style as S
from .layout import layout as host_layout

CELL, SQ = 4.8, 3.8                   # lattice pitch and square size (mm)
NAME_FS = 5.2                         # host qubit names (pt)
BADGE_FS = 4.9                        # Bell / GHZ numbers (pt)
BADGE_R = 2.85 * 25.4 / 72            # badge disc radius (mm)
CHECK_R = 0.2                         # check dots (mm)
CODE_GROW = 0.4                       # code qubits on the lattice are 0.4 mm larger (their outline sits outside)
T_DY = 3.6                            # title baseline above the frame top (mm)
STAB_R, STAB_FS = 0.78, 4.4           # numbered dots of chosen host checks: radius (mm), digit size (pt)
DET_COL = {"X": "#b35900", "Z": "#00796b"}  # detector badges: X-type (catch Z errors) orange, Z-type teal
DIAG_W = 30.0                         # width of one inner-code diagram (mm)
PT = 25.4 / 72                        # mm per pt

# Steane triangle (labels 1..7 = binary positions; faces {1,3,5,7}, {2,3,6,7}, {4,5,6,7})
P_TRI = {1: (60, 250), 2: (300, 250), 4: (180, 42), 3: (180, 250), 5: (120, 146), 6: (240, 146), 7: (180, 180)}
F_TRI = [[1, 3, 7, 5], [2, 6, 7, 3], [4, 5, 7, 6]]


def _tetra_uv_tall():
    """[[15,1,3]] tetrahedron, label j at the mean of the corners of its set bits (view taller than wide)"""
    phi, e, th = 1.292, 0.325, np.radians(30.0)
    C = [np.array([np.cos(phi + k * 2 * np.pi / 3), 0.0, np.sin(phi + k * 2 * np.pi / 3)]) for k in range(3)]
    C.append(np.array([0.0, np.sqrt(2.0), 0.0]))
    Rt = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    pr = lambda P: Rt @ np.array([P[0], P[1] * np.cos(e) - P[2] * np.sin(e)])
    Sx = {j: np.mean([pr(C[k]) for k in range(4) if j >> k & 1], axis=0) for j in range(1, 16)}
    depth = {j: np.mean([C[k][1] * np.sin(e) + C[k][2] * np.cos(e) for k in range(4) if j >> k & 1]) for j in range(1, 16)}
    arr = np.array(list(Sx.values()))
    mn, w = arr.min(0), np.ptp(arr[:, 0])
    return {j: ((v[0] - mn[0]) / w, (v[1] - mn[1]) / w) for j, v in Sx.items()}, np.ptp(arr[:, 1]) / w, depth


class _Canvas:
    def __init__(self, ax):
        self.ax = ax
        self.fig = ax.figure
        self.ren = self.fig.canvas.get_renderer()

    def text(self, x, y, s, size=S.FS, col=S.TXT, ha="left", va="baseline", bold=False, z=6):
        kw = dict(fontweight="bold", fontfamily=S.bold_family()) if bold else {}
        return self.ax.text(x, y, s, fontsize=size, color=col, ha=ha, va=va, zorder=z, **kw)

    def width(self, s, size=S.FS, bold=False):
        kw = dict(fontweight="bold", fontfamily=S.bold_family()) if bold else {}
        t = self.ax.text(0, 0, s, fontsize=size, **kw)
        w = t.get_window_extent(self.ren).width / self.fig.dpi * 25.4
        t.remove()
        return w

    def square(self, x, y, s, fc, ec="none", lw=0.0, z=3):
        """opaque rounded square of side s centred at (x, y)"""
        from matplotlib.patches import FancyBboxPatch
        self.ax.add_patch(FancyBboxPatch((x - s / 2, y - s / 2), s, s, boxstyle="round,pad=0,rounding_size=%.2f"
                                         % (s * 0.16), fc=fc, ec=ec, lw=lw, zorder=z))

    def split(self, x, y, s, fc_tl, fc_br, ec="none", lw=0.0, z=3):
        """rounded square split by a white slash: top-left half fc_tl, bottom-right half fc_br (y down)"""
        from matplotlib.patches import FancyBboxPatch, Polygon
        rs = "round,pad=0,rounding_size=%.2f" % (s * 0.16)
        clip = FancyBboxPatch((x - s / 2, y - s / 2), s, s, boxstyle=rs, fc="none", ec="none", zorder=z)
        self.ax.add_patch(clip)
        l, r, t, b = x - s / 2, x + s / 2, y - s / 2, y + s / 2
        for pts, fc in ((((l, b), (l, t), (r, t)), fc_tl), (((l, b), (r, b), (r, t)), fc_br)):
            pg = Polygon(pts, closed=True, fc=fc, ec="none", zorder=z)
            self.ax.add_patch(pg)
            pg.set_clip_path(clip)
        ln, = self.ax.plot([l, r], [b, t], color="white", lw=0.45, zorder=z)
        ln.set_clip_path(clip)
        if ec != "none":
            self.ax.add_patch(FancyBboxPatch((l, t), s, s, boxstyle=rs, fc="none", ec=ec, lw=lw, zorder=z + 0.2))

    def qsq(self, x, y, s, base, inx=False, inz=False, ec="none", lw=0.0, z=3):
        """a qubit square: on the target X̄ red, on Z̄ green, on both split; otherwise base (None: the Bell glyph)"""
        if inx and inz:
            self.split(x, y, s, S.XFILL, S.ZFILL, ec, lw, z)
        elif inx or inz:
            self.square(x, y, s, S.XFILL if inx else S.ZFILL, ec, lw, z)
        elif base is None:
            self.split(x, y, s, S.FILLP, S.FILL0, ec, lw, z)
        else:
            self.square(x, y, s, base, ec, lw, z)

    def badge(self, x, y, txt, fc, size=BADGE_FS, r=BADGE_R):
        """a disc of radius r centred at (x, y); two or more characters: a pill of the same height and left / top
        edge, text + 0.8 pt on each side"""
        from matplotlib.patches import FancyBboxPatch
        w = max(self.width(txt, size) + 2 * 0.8 * PT, 2 * r)
        self.ax.add_patch(FancyBboxPatch((x - r, y - r), w, 2 * r, boxstyle="round,pad=0,rounding_size=%.3f" % r, fc=fc,
                                         ec="white", lw=0.35, zorder=5.5))
        self.text(x - r + w / 2, y, txt, size, "white", ha="center", va="center_baseline", z=6)
        return w

    def check_dots(self, x, y, s, marks):
        """marks of the chosen host checks (numbered dots, typ "X" / "Z") and detectors (labelled badges, typ "dX" /
        "dZ") a qubit belongs to: right-aligned rows along the top edge, further rows below if they do not fit"""
        from matplotlib.patches import Circle, FancyBboxPatch
        r, gap = STAB_R, 0.15
        right, left = x + s / 2 - 0.15, x - s / 2 + 0.15
        cur, row = right, 0
        for typ, txt in marks:
            w = 2 * r if typ in ("X", "Z") else max(self.width(str(txt), STAB_FS, bold=True) + 0.5, 2 * r)
            if cur - w < left - 1e-9 and cur < right:
                cur, row = right, row + 1
            cx, cy = cur - w / 2, y - s / 2 + 0.15 + r + row * (2 * r + gap)
            if typ in ("X", "Z"):
                self.ax.add_patch(Circle((cx, cy), r, fc=S.XCOL if typ == "X" else S.ZCOL, ec="white", lw=0.3,
                                         zorder=6.5))
            else:
                self.ax.add_patch(FancyBboxPatch((cx - w / 2, cy - r), w, 2 * r, boxstyle="round,pad=0,rounding_size=%.2f"
                                                 % (0.6 * r), fc=DET_COL[typ[1]], ec="white", lw=0.3, zorder=6.5))
            self.text(cx, cy, str(txt), STAB_FS, "white", ha="center", va="center_baseline", bold=True, z=6.6)
            cur -= w + gap

    def qubit(self, x, y, s, role, name, copy_index=0, tag=None, inx=False, inz=False, name_fs=NAME_FS, grow=0.0):
        """grow: extra side length (mm) of a code-qubit square (CODE_GROW on the lattice, 0 in the diagrams)"""
        if role == "code":
            self.qsq(x, y, s + grow, S.COPY_TINT[copy_index % len(S.COPY_TINT)], inx, inz, S.CODE_EC, S.CODE_LW)
        elif role in ("bell", "ghzX", "ghzZ"):
            self.qsq(x, y, s, None, inx, inz)
            fc = S.BADGE if role == "bell" else S.GHZ_COL[role[-1]]
            self.badge(x - s / 2 + 0.3 * PT, y - s / 2 + 0.3 * PT, tag, fc)     # centre on the top-left corner
        else:
            self.qsq(x, y, s, S.FILLP if role == "plus" else S.FILL0, inx, inz)
        if name:
            self.text(x, y, name, name_fs, S.SEC, ha="center", va="center_baseline", z=6)


def _roles(emb):
    info = {}
    for c, cp in enumerate(emb.copies):
        for a, q in enumerate(cp):
            info[int(q)] = ("code", c, a)
    for q in emb.zero:
        info[int(q)] = ("zero",)
    for q in emb.plus:
        info[int(q)] = ("plus",)
    for k, (a, b) in enumerate(emb.bell):
        info[int(a)] = info[int(b)] = ("bell", str(k + 1))
    g = 0
    for typ, trs in (("X", emb.ghz_x), ("Z", emb.ghz_z)):
        for t in trs:
            g += 1
            for q in t:
                info[int(q)] = ("ghz" + typ, "G%d" % g)
    return info


def _inner_positions(inner, width, sc=1.0):
    """positions (mm, relative to the diagram's top left) of the inner qubits by inner index a, the square size, the height,
    and a draw function for the background (faces / edges)"""
    n = inner.QX.shape[1]
    labels = list(inner.labels)
    if inner.diagram == "steane_triangle" and sorted(labels) == list(range(1, 8)):
        s = 4.6 * sc
        ts = (width - s) / 240.0
        P = {a: (s / 2 + ts * (P_TRI[l][0] - 60), s / 2 + ts * (P_TRI[l][1] - 42)) for a, l in enumerate(labels)}
        lab2a = {l: a for a, l in enumerate(labels)}

        def bg(cv, x0, y0, col):
            from matplotlib.patches import Polygon
            for face in F_TRI:
                pts = [(x0 + P[lab2a[l]][0], y0 + P[lab2a[l]][1]) for l in face]
                cv.ax.add_patch(Polygon(pts, closed=True, fc=col, alpha=0.10, ec="none", zorder=1.5))
                cv.ax.add_patch(Polygon(pts, closed=True, fc="none", ec=S.DIAG_LINE, lw=0.6, zorder=1.6, joinstyle="round"))
        return P, s, ts * 208 + s, bg
    if inner.diagram == "qrm4x4" and sorted(labels) == list(range(1, 16)):
        UV, RR, DEP = _tetra_uv_tall()
        s = 3.8 * sc
        lab2a = {l: a for a, l in enumerate(labels)}
        P = {lab2a[j]: (s / 2 + u * (width - s), s / 2 + (RR - v) * (width - s)) for j, (u, v) in UV.items()}

        def bg(cv, x0, y0, col):
            from matplotlib.patches import Polygon
            Q = {j: (x0 + P[lab2a[j]][0], y0 + P[lab2a[j]][1]) for j in UV}
            corners = [1, 2, 4, 8]
            for f in itertools.combinations(corners, 3):
                cv.ax.add_patch(Polygon([Q[j] for j in f], closed=True, fc=col, alpha=0.07, ec="none", zorder=1.3))
            back = min(itertools.combinations(corners, 2), key=lambda e_: DEP[e_[0] + e_[1]])
            for a_, b_ in itertools.combinations(corners, 2):
                cv.ax.plot([Q[a_][0], Q[b_][0]], [Q[a_][1], Q[b_][1]], color=S.DIAG_LINE, lw=0.6, zorder=1.6,
                           linestyle=(0, (2.2, 1.4)) if (a_, b_) == back else "-")
            for f in itertools.combinations(corners, 3):
                fc_ = sum(f)
                for a_, b_ in itertools.combinations(f, 2):
                    cv.ax.plot([Q[fc_][0], Q[a_ + b_][0]], [Q[fc_][1], Q[a_ + b_][1]], color=S.MUT, lw=0.4, zorder=1.5)
                cv.ax.plot([Q[fc_][0], Q[15][0]], [Q[fc_][1], Q[15][1]], color=S.MUT, lw=0.4, zorder=1.5)
        return P, s, RR * (width - s) + s, bg
    if inner.coords:
        rs = [r for r, _ in inner.coords]; cs = [c for _, c in inner.coords]
        nr, nc = max(rs) - min(rs), max(cs) - min(cs)
        s = 4.2 * sc
        pitch = (width - s) / max(nc, 1)
        P = {a: (s / 2 + pitch * (c - min(cs)), s / 2 + pitch * (r - min(rs))) for a, (r, c) in enumerate(inner.coords)}

        def bg(cv, x0, y0, col):                           # stabilizers: one small token at the centre of each support
            for M, t in ((inner.QX, "X"), (inner.QZ, "Z")):
                for row in M:
                    sup = np.flatnonzero(row)
                    cx = x0 + np.mean([P[int(a)][0] for a in sup]); cy = y0 + np.mean([P[int(a)][1] for a in sup])
                    for a in sup:
                        cv.ax.plot([cx, x0 + P[int(a)][0]], [cy, y0 + P[int(a)][1]], color=S.MUT, lw=0.4, zorder=1.4)
                    cv.badge(cx, cy, t, "white" if t == "Z" else S.MUT)
                    if t == "Z":                       # outlined token for Z
                        from matplotlib.patches import FancyBboxPatch
                        cv.ax.add_patch(FancyBboxPatch((cx - BADGE_R, cy - BADGE_R), 2 * BADGE_R, 2 * BADGE_R,
                                                       boxstyle="round,pad=0,rounding_size=%.3f" % BADGE_R, fc="none", ec=S.MUT,
                                                       lw=0.4, zorder=5.6))
                        cv.ax.texts[-1].set_color(S.MUT)
        return P, s, pitch * nr + s, bg
    # generic: inner qubits on a circle
    s = 4.0 * sc
    R = (width - s) / 2
    P = {a: (s / 2 + R + R * math.sin(2 * math.pi * a / n), s / 2 + R - R * math.cos(2 * math.pi * a / n)) for a in range(n)}
    return P, s, 2 * R + s, lambda *a_: None


def _code_name(inner):
    return "[[%d, 1, %d]]" % (inner.QX.shape[1], inner.d)


def _host_params(host):
    """[[n, k, d]] with the published distance of a catalogue host, else [[n, k]]"""
    from ..codes.catalog import PUBLISHED
    pub = PUBLISHED.get(getattr(host, "name", None) or "")
    if pub and pub[0] == host.n and pub[1] == host.k:
        return "[[%d, %d, %d]]" % (host.n, host.k, min(pub[2:]))
    return "[[%d, %d]]" % (host.n, host.k)


def plot_embedding(emb, ax=None, layout: Optional[dict] = None, names: bool = True, checks: bool = True,
                   logicals: bool = True, title: Optional[str] = None, width_mm: Optional[float] = None,
                   legend: bool = True, diagram: bool = True, logicals_copy: int = 0,
                   stabilizers_x: Sequence[int] = (), stabilizers_z: Sequence[int] = (),
                   detectors_x: Sequence = (), detectors_z: Sequence = ()):
    """Draw the embedding on the host lattice; returns the matplotlib Figure (needs matplotlib).

    Every host qubit is drawn with its name: code qubits in a light tint of their copy's colour with a black outline,
    |0⟩ light grey, |+⟩ light orange, Bell pairs split |+⟩ / |0⟩ with a badge "k", GHZ triples with "Gk". BB hosts are
    drawn on the torus, tricycle / quadcycle hosts as sector panels, other hosts on a grid.

    Parameters
    ----------
    emb : Embedding
    ax : matplotlib Axes, optional
    layout : dict, optional
        Qubit positions (default :func:`embedfind.plot.host_layout`).
    names : bool, default True
        Write the qubit names.
    checks : bool, default True
        Draw the check positions.
    logicals : bool, default True
        Fill the qubits of the target X̄ (red) and Z̄ (green) of one copy (``logicals_copy``); on both: split.
    title : str, optional
    width_mm : float, optional
        Ignored (kept for compatibility); the figure has its natural size, about 90 mm for BB72.
    legend : bool, default True
    diagram : bool, default True
        Add a diagram of the embedded code per copy, labelled with host qubit names.
    logicals_copy : int, default 0
        Which copy's target logicals to show, 0-based (0 = copy 1 in the figure).
    stabilizers_x, stabilizers_z : sequence of int, optional
        Host checks to show: row indices of ``host.HX`` / ``host.HZ``. The j-th X check is drawn as a red dot "j" on
        every qubit it acts on (Z checks: blue), on BB hosts also on the check's position; the legend gives the check
        names (``host.check_name``).
    detectors_x, detectors_z : sequence of Detector or (label, qubits), optional
        Detectors to show (e.g. from :func:`embedfind.detectors.detectors`): a labelled badge ("D1", "S1", …) on every
        qubit the detector acts on, orange for X-type (they catch Z errors), teal for Z-type; listed in the legend.

    Example::

        fig = plot_embedding(emb)
        fig.savefig("embedding.pdf")
    """
    import matplotlib.pyplot as plt
    L = layout or host_layout(emb.host)
    pos = L["qubits"]
    W, H = L["size"]
    info = _roles(emb)
    xs_, zs_ = (None, None)
    if logicals:
        if not 0 <= logicals_copy < emb.m:
            raise ValueError("logicals_copy must be in 0 .. %d" % (emb.m - 1))
        xs, zs, _ = emb.targets()
        xs_, zs_ = {int(q) for q in xs[logicals_copy]}, {int(q) for q in zs[logicals_copy]}
    stab = [("X", int(r)) for r in stabilizers_x] + [("Z", int(r)) for r in stabilizers_z]
    marks = {}                                    # qubit -> [(typ, number)]
    for typ, r in stab:
        Hm = emb.host.HX if typ == "X" else emb.host.HZ
        if not 0 <= r < Hm.shape[0]:
            raise ValueError("%s check %d does not exist (host has %d)" % (typ, r, Hm.shape[0]))
    num = {t: 0 for t in "XZ"}
    stab_num = []
    for typ, r in stab:
        num[typ] += 1
        stab_num.append((typ, r, num[typ]))
        Hm = emb.host.HX if typ == "X" else emb.host.HZ
        for q in np.flatnonzero(Hm[r]):
            marks.setdefault(int(q), []).append((typ, num[typ]))
    dets = []                                     # (typ, label, qubits, legend text)
    for typ, group in (("X", detectors_x), ("Z", detectors_z)):
        for d in group:
            label, qs = (d.label, d.qubits) if hasattr(d, "qubits") else (str(d[0]), tuple(d[1]))
            qs = [int(q) for q in qs]
            if any(not 0 <= q < emb.n for q in qs):
                raise ValueError("detector %s acts on a qubit outside 0 .. %d" % (label, emb.n - 1))
            kind = getattr(d, "kind", None)
            nchk = len(getattr(d, "checks", ()))
            what = {"checks": (", one %s check" % typ) if nchk == 1 else ", product of %d %s checks" % (nchk, typ),
                    "spectator": ", fixed spectator logical", "readout": ", readout"}.get(kind, "")
            dets.append((typ, label, qs, "%s-type detector %s (weight %d%s)" % (typ, label, len(qs), what)))
            for q in qs:
                marks.setdefault(q, []).append(("d" + typ, label))
    with S.rc_context():
        if ax is None:
            fig = plt.figure(figsize=(90 * S.MM, 50 * S.MM))
            ax = fig.add_axes([0, 0, 1, 1])
        else:
            fig = ax.figure
        ax.axis("off")
        cv = _Canvas(ax)
        # squares grow with the longest host qubit name (e.g. tricycle "III(1,2,0)"); names stay at NAME_FS
        wname = max(cv.width(emb.host.qubit_name(int(q)), NAME_FS) for q in pos) if names else 0.0
        sc = min(2.0, max(1.0, (wname + 0.8) / SQ))          # at most 2 x; longer names get a smaller font (>= 4.4 pt)
        nfs = NAME_FS if wname + 0.8 <= SQ * sc else max(4.4, NAME_FS * (SQ * sc - 0.8) / wname)
        cell, sq, dw = CELL * sc, SQ * sc, DIAG_W * sc
        # geometry (mm)
        lat_w, lat_h = W * cell, H * cell
        P = S.FRAME_PAD                                       # the lattice frame is lat_w + 2P by lat_h + 2P
        TITLE_H = T_DY + 0.718 * S.TITLE_FS * PT + 0.4       # figure top -> frame top
        m = emb.m
        dP, ds, dh, dbg = _inner_positions(emb.inner, dw, sc)
        head = 3.6 if m > 1 else 0.0
        per_col = max(1, int((lat_h + 2.0) // (head + dh + 2.0)))
        ncol = int(math.ceil(m / per_col))
        side = diagram and lat_h >= head + dh and ncol <= 3
        if side:
            fig_w = 0.6 + lat_w + 2 * P + ncol * (2.0 + dw) + 0.8 + 0.6
        else:
            fig_w = max(lat_w + 2 * P + 1.2, (min(m, 3) * (dw + 4.0) + 1.2) if diagram else 0.0)
        per_row = max(1, int((fig_w - 1.2) // (dw + 4.0)))
        per_row = int(math.ceil(m / math.ceil(m / per_row)))  # balanced rows (4 copies: 2 + 2, not 3 + 1)
        below_h = 0.0
        if diagram and not side:
            rows = int(math.ceil(m / per_row))
            below_h = 2.5 + rows * (head + dh) + (rows - 1) * 2.0
        # legend items (measured first so the figure height is known)
        c = emb.counts()
        items = [("C%d" % k, ("code qubit" + (", copy 1" if m > 1 else "")) if k == 0 else "copy %d" % (k + 1))
                 for k in range(min(m, len(S.COPY_TINT)))]
        items += [("zero", r"$|0\rangle$"), ("plus", r"$|{+}\rangle$")]
        if c["pairs"]:
            items.append(("bell", r"Bell pair k, $(|00\rangle+|11\rangle)/\sqrt{2}$"))
        if c["ghzX"]:
            items.append(("ghzX", r"GHZ triple, $|{+}{+}{+}\rangle+|{-}{-}{-}\rangle$"))
        if c["ghzZ"]:
            items.append(("ghzZ", r"GHZ triple, $|000\rangle+|111\rangle$"))
        if checks and (L.get("xchecks") or L.get("zchecks")):
            items.append(("dot", "check"))
        if logicals:
            items += [("X", r"logical $\overline{X}$" + (" (copy %d)" % (logicals_copy + 1) if logicals_copy else "")),
                      ("Z", r"logical $\overline{Z}$" + (" (copy %d)" % (logicals_copy + 1) if logicals_copy else ""))]
        for typ, r, k in stab_num:
            Hm = emb.host.HX if typ == "X" else emb.host.HZ
            items.append(("s%s%d" % (typ, k), "%s check %s (weight %d)" % (typ, emb.host.check_name(typ, r),
                                                                         int(Hm[r].sum()))))
        for typ, label, qs, text in dets:
            items.append(("d%s|%s" % (typ, label), text))
        SW = 3.0
        pre = lambda k_: BADGE_R if k_ in ("bell", "ghzX", "ghzZ") else 0.0    # the corner disc sticks out to the left
        widths = [pre(k_) + SW + 0.9 + cv.width(t) + 3.0 for k_, t in items]
        lines, cur, acc = [], [], 0.0
        for it, w in zip(items, widths):
            if cur and acc + w - 3.0 > fig_w - 1.2:
                lines.append(cur); cur, acc = [], 0.0
            cur.append((it, w)); acc += w
        if cur:
            lines.append(cur)
        leg_h = (len(lines) * 4.2 + 2.2) if legend else 0.0
        fig_h = TITLE_H + lat_h + 2 * P + below_h + leg_h + 1.0
        if ax.figure is fig and len(fig.axes) == 1:
            fig.set_size_inches(fig_w * S.MM, fig_h * S.MM)
        ax.set_xlim(0, fig_w); ax.set_ylim(fig_h, 0); ax.set_aspect("equal")
        cv.ren = fig.canvas.get_renderer()
        # title
        ttl = title if title is not None else "%d × %s in %s" % (m, _code_name(emb.inner), _host_params(emb.host))
        cv.text(0.6, TITLE_H - T_DY, ttl, S.TITLE_FS)
        X0, Y0 = 0.6 + P, TITLE_H + P
        from matplotlib.patches import FancyBboxPatch
        ax.add_patch(FancyBboxPatch((0.6, TITLE_H), lat_w + 2 * P, lat_h + 2 * P, boxstyle="round,pad=0,rounding_size=1.6",
                                    fc=S.FRAME_BG, ec=S.FRAME_EC, lw=S.FRAME_LW, zorder=0.5))
        px = lambda x: X0 + cell * x + cell / 2
        py = lambda y: Y0 + cell * y + cell / 2
        if checks:
            from matplotlib.patches import Circle
            for pts in (L.get("xchecks", {}), L.get("zchecks", {})):
                for (x, y) in pts.values():
                    ax.add_patch(Circle((px(x), py(y)), CHECK_R, fc=S.CHK, ec="none", alpha=S.CHK_A, zorder=2))
        for q, (x, y) in pos.items():
            r = info.get(int(q), ("plus",))
            cv.qubit(px(x), py(y), sq, r[0], emb.host.qubit_name(int(q)) if names else None,
                     copy_index=r[1] if r[0] == "code" else 0, tag=r[1] if r[0] in ("bell", "ghzX", "ghzZ") else None,
                     inx=bool(xs_ and int(q) in xs_), inz=bool(zs_ and int(q) in zs_), name_fs=nfs, grow=CODE_GROW)
            if int(q) in marks:
                cv.check_dots(px(x), py(y), sq, marks[int(q)])
        for typ, r, k in stab_num:                # BB hosts: also at the check's own position
            cp = L.get("xchecks" if typ == "X" else "zchecks", {}).get(r)
            if cp is not None:
                off = sq / 2 - 0.15 - STAB_R      # check_dots puts the first dot at the top-right corner: centre it
                cv.check_dots(px(cp[0]) - off, py(cp[1]) + off, sq, [(typ, k)])
        # diagrams of the embedded code
        if diagram:
            spots = []
            if side:
                for k in range(m):
                    col_i, row_i = divmod(k, per_col)
                    spots.append((X0 + lat_w + P + 2.0 + col_i * (dw + 2.0), Y0 + row_i * (head + dh + 2.0), k))
            else:
                slot = (fig_w - 1.2) / per_row
                for k in range(m):
                    row, col = divmod(k, per_row)
                    spots.append((0.6 + col * slot + (slot - dw) / 2, Y0 + lat_h + P + 2.5 + row * (head + dh + 2.0), k))
            for (x0, y0, k) in spots:
                col = S.COPY_BASE[k % len(S.COPY_BASE)]
                if m > 1:
                    cv.text(x0, y0 + 2.4, "copy %d" % (k + 1), S.FS - 0.5, S.COPY_DARK[k % len(S.COPY_DARK)], bold=True)
                yy = y0 + head
                dbg(cv, x0, yy, col)
                for a, (u, v) in dP.items():
                    q = int(emb.copies[k][a])
                    cv.qubit(x0 + u, yy + v, ds, "code", emb.host.qubit_name(q), copy_index=k,
                             inx=bool(k == logicals_copy and xs_ and q in xs_), inz=bool(k == logicals_copy and zs_ and q in zs_),
                             name_fs=min(6.0 * ds / 5.0, nfs * ds / sq))
                    if q in marks:
                        cv.check_dots(x0 + u, yy + v, ds, marks[q])
        # legend
        if legend:
            from matplotlib.patches import Circle
            y = TITLE_H + lat_h + 2 * P + below_h + 1.2
            ax.plot([0.6, fig_w - 0.6], [y, y], color="#d8d7d3", lw=0.5, zorder=1)      # thin rule above the legend
            y += 3.0
            for line in lines:
                x = 0.6
                for (kind, text), w in line:
                    x, w = x + pre(kind), w - pre(kind)
                    xc = x + SW / 2
                    if kind.startswith("C"):
                        cv.square(xc, y, SW, S.COPY_TINT[int(kind[1:]) % len(S.COPY_TINT)], S.CODE_EC, S.CODE_LW)
                    elif kind in ("zero", "plus"):
                        cv.square(xc, y, SW, S.FILL0 if kind == "zero" else S.FILLP)
                    elif kind in ("bell", "ghzX", "ghzZ"):
                        cv.split(xc, y, SW, S.FILLP, S.FILL0)
                        cv.badge(x + 0.3 * PT, y - SW / 2 + 0.3 * PT, "k" if kind == "bell" else "G",
                                 S.BADGE if kind == "bell" else S.GHZ_COL[kind[-1]])
                    elif kind.startswith("dX|") or kind.startswith("dZ|"):
                        off = SW / 2 - 0.15 - STAB_R
                        lab = kind.split("|", 1)[1]
                        wl = max(cv.width(lab, STAB_FS, bold=True) + 0.5, 2 * STAB_R)
                        # check_dots puts the first mark's centre at (x + SW/2 - 0.15 - wl/2, y - off): centre it
                        cv.check_dots(xc - (SW / 2 - 0.15) + wl / 2, y + off, SW, [(kind[:2], lab)])
                    elif kind.startswith("s"):
                        off = SW / 2 - 0.15 - STAB_R
                        cv.check_dots(xc - off, y + off, SW, [(kind[1], int(kind[2:]))])
                    elif kind == "dot":
                        ax.add_patch(Circle((xc, y), CHECK_R, fc=S.CHK, ec="none", alpha=S.CHK_A))
                    elif kind in ("X", "Z"):
                        cv.square(xc, y, SW, S.XFILL if kind == "X" else S.ZFILL)
                    cv.text(x + SW + 0.9, y, text, S.FS, va="center_baseline")
                    x += w
                y += 4.2
    return fig
