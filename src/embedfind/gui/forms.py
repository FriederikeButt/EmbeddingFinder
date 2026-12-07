"""GUI helpers without streamlit (unit-testable): choices, parsing custom inner codes and uploaded hosts, job specs."""
from __future__ import annotations

import io as _io
import json
from typing import List, Optional, Tuple

import numpy as np

__all__ = ["host_names", "inner_names", "parse_supports", "custom_inner", "host_from_upload", "search_spec",
           "ROLE_LABELS", "ROLE_HELP", "DETECTORS", "INNER_INFO", "host_info", "host_family",
           "host_definition", "report_tables", "MODEL_TEXT", "HOW_COMPUTED"]

ROLE_LABELS = {"zero": "|0⟩", "plus": "|+⟩", "bell": "Bell pairs", "ghz_z": "Z-GHZ triples", "ghz_x": "X-GHZ triples"}
ROLE_HELP = {
    "zero": "single host qubit prepared in |0⟩",
    "plus": "single host qubit prepared in |+⟩",
    "bell": "two host qubits prepared in the Bell state (|00⟩ + |11⟩)/√2 (needs one CNOT)",
    "ghz_z": "three host qubits prepared in (|000⟩ + |111⟩)/√2 (needs two CNOTs)",
    "ghz_x": "three host qubits prepared in (|+++⟩ + |−−−⟩)/√2 (needs two CNOTs)",
}
# the GUI offers the two models that need no extra input ("checks+readouts" needs readouts: Python API only)
DETECTORS = {"checks+spectators": "host checks + spectator logicals (default)", "checks": "host checks only"}

# one-line descriptions of the built-in codes (sources: codes/catalog.py and codes/inner.py docstrings)
_HOST_FAMILY = [
    (("bb72", "bb90", "bb108", "bb144", "bb288"), "bivariate bicycle (BB) code, Bravyi et al., arXiv:2308.07915"),
    (("bb98",), "bivariate bicycle (BB) code, Wang & Mueller, arXiv:2408.10001"),
    (("tcc6", "tcc9"), "toric 6.6.6 colour code written as a BB code"),
    (("cp70",), "BB code with l = 5, m = 7"),
    (("r381", "sd66", "sd80", "sd96"), "weight-8 self-dual BB code (B = Aᵀ, so H_X = H_Z)"),
    (("sd48a", "sd48b", "sd48c", "sd48d", "sd48e"), "weight-8 self-dual BB code (H_X = H_Z)"),
    (("q54", "q72"), "quadcycle code, Menon et al., arXiv:2610.10731"),
]
INNER_INFO = {
    "steane": "[[7,1,3]] Steane code (smallest 2D colour code)",
    "usc13": "[[13,1,3]] unrotated surface code, distance 3",
    "rsc9": "[[9,1,3]] rotated surface code, distance 3",
    "qrm15": "[[15,1,3]] quantum Reed–Muller code (transversal T)",
    "cc19": "[[19,1,5]] 6.6.6 colour code, distance 5",
    "usc25": "[[25,1,4]] unrotated surface code, distance 4",
    "usc41": "[[41,1,5]] unrotated surface code, distance 5",
    "rsc25": "[[25,1,5]] rotated surface code, distance 5",
}


def host_info(name: str) -> str:
    """'[[n,k,d]] family, reference' for a built-in host (distances as published; tricycle / quadcycle: d_X, d_Z)"""
    from .. import hosts
    pub = hosts.PUBLISHED.get(name)
    if pub is None:
        return ""
    par = "[[%d,%d,%d]]" % pub[:3] if len(pub) == 3 else "[[%d,%d]] (d_X = %d, d_Z = %d)" % pub
    fam = host_family(name)
    return "%s, %s" % (par, fam) if fam else par


def host_family(name: str) -> str:
    """family and reference of a built-in host, e.g. 'bivariate bicycle (BB) code, Bravyi et al., arXiv:2308.07915'"""
    if name.startswith("tri"):
        return "tricycle code, Menon et al. (arXiv:2508.10714, arXiv:2610.10731)"
    return next((f for names, f in _HOST_FAMILY if name in names), "")


def host_definition(host) -> str:
    """Markdown definition of a host code (see embedfind.gui.hostdef)"""
    from .. import hosts
    from .hostdef import definition
    name = getattr(host, "name", None) or "host"
    return definition(host, name=name, published=hosts.PUBLISHED.get(name), family=host_family(name))


def host_names() -> List[str]:
    from .. import hosts
    return hosts.names()


def inner_names() -> List[str]:
    return ["steane", "usc13", "rsc9", "qrm15", "cc19", "usc25", "usc41", "rsc25"]


def parse_supports(text: str) -> Tuple[int, list, list, Optional[list], Optional[list]]:
    """lines "n 7", "X 0 2 4 6", "Z 1 2 5 6", optional "LX 0 1 2", "LZ ..."; positions 0-based; '#' comments"""
    n, X, Z, LX, LZ = None, [], [], None, None
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip().replace(",", " ")
        if not line:
            continue
        head, *rest = line.split()
        vals = [int(v) for v in rest]
        h = head.upper()
        if h == "N":
            n = vals[0]
        elif h == "X":
            X.append(vals)
        elif h == "Z":
            Z.append(vals)
        elif h == "LX":
            LX = vals
        elif h == "LZ":
            LZ = vals
        else:
            raise ValueError("unknown line start %r (use n / X / Z / LX / LZ)" % head)
    if n is None:
        n = 1 + max([max(r) for r in X + Z if r] + [max(LX or [0]), max(LZ or [0])])
    return n, X, Z, LX, LZ


def custom_inner(text: str, name: Optional[str] = None):
    from ..codes.inner import InnerCode
    n, X, Z, LX, LZ = parse_supports(text)
    return InnerCode.from_supports(n, X, Z, LX, LZ, name=name or None)


def host_from_upload(name: str, data: bytes):
    """.npz with arrays HX, HZ, or .json with "HX", "HZ" (lists of 0/1 rows) or a host spec"""
    from ..codes.base import Code
    if name.endswith(".npz"):
        z = np.load(_io.BytesIO(data), allow_pickle=False)
        return Code(z["HX"].astype(np.uint8), z["HZ"].astype(np.uint8), name=name.rsplit(".", 1)[0])
    d = json.loads(data.decode())
    if "type" in d:
        from ..io import host_from_spec
        return host_from_spec(d)
    return Code(np.array(d["HX"], np.uint8), np.array(d["HZ"], np.uint8), name=d.get("name") or name.rsplit(".", 1)[0])


def search_spec(host_choice, inner_choice, copies=1, distance=3, detectors="checks+spectators", roles=None,
                bell_candidates="any", max_bell=None, max_ghz=None, max_zero_fixed=None, prefer_plus=10.0,
                method="auto", symmetry="auto", budget=120, seed=0) -> dict:
    """job.json for a search; host_choice / inner_choice: a catalog name (str) or a host / InnerCode object"""
    from ..io import host_spec
    h = {"name": host_choice} if isinstance(host_choice, str) else {"spec": host_spec(host_choice)}
    q = {"name": inner_choice} if isinstance(inner_choice, str) else {"spec": inner_choice.spec2()}
    return dict(kind="search", host=h, inner=q, copies=int(copies), distance=int(distance), detectors=detectors,
                method=method, symmetry=symmetry,
                resources=dict(roles=sorted(roles or ROLE_LABELS), bell_candidates=bell_candidates, max_bell=max_bell,
                               max_ghz=max_ghz),
                spectators=dict(max_zero_fixed=max_zero_fixed, prefer_plus=float(prefer_plus)),
                budget=float(budget), seed=int(seed), plot=True)


HOW_COMPUTED = """**How these numbers are computed (no circuits).** They were computed when the job ran (search, then an
exact check from scratch; the check alone takes about a second for a 72-qubit host) and are read here from the job's
result.json. The model is at the code level:

1. a Pauli error hits the host qubits after the preparation (Z errors on |0⟩ qubits and X errors on |+⟩ qubits do
   nothing and are not counted; a faulty Bell pair or GHZ triple counts as weight 1);
2. one ideal round of host-check measurements follows (in the model "host checks + spectator logicals" the
   spectator logicals are measured as well);
3. the error is **harmful** if no detector fires and it flips a target logical.

Both conditions are exact parity checks: an error e is undetected if every detector d has d·e = 0, and it flips the
target x if x·e = 1. The escape distance is the smallest weight of a harmful error (found by a SAT solver); the counts
come from listing every error of weight 1, 2, 3 on the allowed qubits (at weight 3 at most C(72, 3) = 59 640 for
72 qubits) and testing both conditions. The two methods are cross-checked.

**Not included:** gate faults, hook errors from the order of the CNOTs, measurement errors and the earlier stages of
a protocol. These need a noisy circuit. The files escape_X.stim / escape_Z.stim contain only this code-level model."""

MODEL_TEXT = {"checks+spectators": "host checks + spectator logicals", "checks": "host checks only",
              "checks+readouts": "host checks + extra readouts"}


def _esc(v) -> str:
    return "> 8 (not computed further)" if v is None else str(v)


def report_tables(rep: dict, counts: Optional[dict] = None, model: Optional[str] = None) -> List[tuple]:
    """(title, caption, rows) for the Result tab: escape distances, per copy, spectators, host qubit roles,
    harmful errors by weight; every number labelled in words"""
    out = []
    dt = rep.get("distance")
    keep = lambda k: k != "checks+readouts" or model == "checks+readouts"     # no readouts: same as "checks"
    rows = [{"detector model": MODEL_TEXT.get(k, k) + (" (this search)" if k == model else ""),
             "Z errors": _esc(v[0]), "X errors": _esc(v[1])} for k, v in rep["escape"].items() if keep(k)]
    out.append(("Escape distance", "The smallest weight of an error that flips a target logical without being "
                "detected (code level: one ideal round of host checks, no circuit). It must be at least d_t = %s. "
                "Z errors are caught by X-type detectors, X errors by Z-type detectors. Each row is one choice of "
                "what is measured (the detector model)." % dt, rows))
    pt = rep.get("escape_per_target") or []
    if len(pt) > 1:
        out.append(("Escape distance per copy", "The same for the target logical of each copy separately, in the "
                    "detector model of this search. The table above is the minimum over the copies.",
                    [{"copy": t + 1, "Z errors": _esc(v[0]), "X errors": _esc(v[1])} for t, v in enumerate(pt)]))
    sp = rep.get("spectators") or {}
    if sp:
        rows = [{"host logical qubits": "all (k)", "number": sp.get("k_host"),
                 "what it means": "the host code encodes this many logical qubits"},
                {"host logical qubits": "targets", "number": sp.get("targets"),
                 "what it means": "carry the inner code, one per copy"},
                {"host logical qubits": "spectators in |+̄⟩ (f_X)", "number": sp.get("f_X"),
                 "what it means": "the preparation leaves them in a fixed X̄ eigenstate; measuring their X̄ catches Z "
                                  "errors"},
                {"host logical qubits": "spectators in |0̄⟩ (f_Z)", "number": sp.get("f_Z"),
                 "what it means": "the preparation leaves them in a fixed Z̄ eigenstate; measuring their Z̄ catches X "
                                  "errors"}]
        if sp.get("other"):
            rows.append({"host logical qubits": "not fixed", "number": sp.get("other"),
                         "what it means": "left in no fixed state by the preparation"})
        out.append(("Spectators", "How the host's logical qubits are used. The ones not carrying the inner code are "
                    "spectators: the preparation fixes each of them in |+̄⟩ or |0̄⟩. Every number counts host logical "
                    "qubits; targets + f_X + f_Z = k. %s" % (
                        "f_Z > 0: some spectators are in |0̄⟩ (flag needs_sign_readout); searches can require all "
                        "spectators in |+̄⟩ (sidebar: Spectator logicals → all |+̄⟩)." if sp.get("needs_sign_readout") else
                        "All spectators are in |+̄⟩."), rows))
    if counts:
        per = counts.get("per_copy") or []
        rows = [{"role": "code qubits", "number": counts.get("code"),
                 "meaning": "host qubits holding the inner code (%s)" % " + ".join(str(x) for x in per)
                 + (" for %d copies" % len(per) if len(per) > 1 else "")},
                {"role": "|0⟩", "number": counts.get("zero"), "meaning": "single qubits prepared in |0⟩"},
                {"role": "|+⟩", "number": counts.get("plus"), "meaning": "single qubits prepared in |+⟩"},
                {"role": "Bell pairs", "number": counts.get("pairs"),
                 "meaning": "pairs in (|00⟩+|11⟩)/√2 (%d qubits)" % (2 * (counts.get("pairs") or 0))},
                {"role": "X-GHZ triples", "number": counts.get("ghzX"),
                 "meaning": "triples in (|+++⟩+|−−−⟩)/√2 (%d qubits)" % (3 * (counts.get("ghzX") or 0))},
                {"role": "Z-GHZ triples", "number": counts.get("ghzZ"),
                 "meaning": "triples in (|000⟩+|111⟩)/√2 (%d qubits)" % (3 * (counts.get("ghzZ") or 0))},
                {"role": "total", "number": counts.get("n"), "meaning": "all host qubits"}]
        out.append(("Host qubit roles", "What every host qubit is used for.", rows))
    hc = rep.get("harm_counts") or {}
    if hc:
        ws = sorted({int(w) for v in hc.values() for e in v.values() for w in e}, key=int)
        rows = []
        for k, v in hc.items():
            if not keep(k):
                continue
            for et in ("Z_errors", "X_errors"):
                if et in v:
                    r = {"detector model": MODEL_TEXT.get(k, k), "errors": et.replace("_", " ")}
                    r.update({"weight %d" % w: v[et].get(str(w), "") for w in ws})
                    rows.append(r)
        out.append(("Harmful errors by weight", "How many different errors of each weight flip a target logical "
                    "without being detected. Zero below the escape distance; the escape distance is the first "
                    "weight with a nonzero count.", rows))
    return out
