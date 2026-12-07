"""JSON schemas ``embedfind.embedding/2`` (written) and ``embedfind.embedding/1`` (read only).

    {
      "schema": "embedfind.embedding/2",
      "distance": d_t the file claims (int, or null = the inner distance), "detectors": model of the claim,
      "host":  {"type": "bb", "l", "m", "A", "B", "name", "naming"} | {"type": "tricycle", "G", "a", "b", "c", "name"}
               | {"type": "quadcycle", "G", "a", "b", "c", "d", "name"}
               | {"type": "matrices", "HX", "HZ", "name"};  plus "sha256" of H_X ‖ H_Z (Code.fingerprint),
               optional "automorphism_generators": [[perm, dual], ...] (lets jobs without pynauty reuse a group),
      "inner": {"name", "QX", "QZ", "LX", "LZ", "d", "check": {"kind", "verifiable", "fold", "pattern"}, "labels",
                "full_lift", "diagram", "coords"},
      "copies": [[host qubit of position p] per copy],
      "zero": [...], "plus": [...], "bell": [[a, b], ...], "ghz_x": [[a, b, c], ...], "ghz_z": [...]   (order kept),
      "readouts": {"x": [[support], ...], "z": [...]},
      "targets": {"x": [[support of X̄_t], ...], "z": [...]}     (optional; re-verified on load),
      "meta": {...}, "report": {...}                            (optional)
      "report_summary": {"escape": {model: [esc_Z, esc_X]}, "f_X", "f_Z", "ok", "distance", "detectors",
                         "embedfind_version"}                   (optional, written with a report)
    }
Schema /1 (v0.1) has no "distance", "detectors", "coords", "pattern", "report_summary"; it is read as d_t = 3 (= d_Q of
every v0.1 inner code) and detectors "checks+spectators" (W).  Reason for the bump: the validity of a file depends on d_t.
All indices are internal host indices; display names are produced on output only.
"""
from __future__ import annotations

import json
from typing import Optional

import numpy as np

from . import gf2

from .codes.base import Code
from .codes.bb import BBCode
from .codes.inner import CheckSpec, InnerCode, by_name
from .codes.quadcycle import QuadcycleCode
from .codes.tricycle import TricycleCode
from .embedding import Embedding

__all__ = ["SCHEMA", "embedding_to_dict", "embedding_from_dict", "save_embedding", "load_embedding", "host_from_spec",
           "inner_from_spec"]

SCHEMA = "embedfind.embedding/2"
SCHEMA_V1 = "embedfind.embedding/1"
READABLE = (SCHEMA, SCHEMA_V1)


def host_spec(host: Code, generators: bool = True) -> dict:
    """JSON-able description of a host (catalogue parameters or matrices, plus sha256 fingerprint); with
    ``generators`` also generators of a known automorphism group"""
    d = host.spec()
    if isinstance(host, BBCode):
        d["naming"] = host.naming
    d["sha256"] = host.fingerprint()
    if generators and getattr(host, "automorphisms", None):
        from .symmetry import group_generators
        d["automorphism_generators"] = [[[int(x) for x in a.perm], bool(a.dual)]
                                        for a in group_generators(list(host.automorphisms))]
    return d


def host_from_spec(d: dict) -> Code:
    """rebuild a host from ``host_spec`` output; checks the fingerprint and any stored automorphism generators"""
    t = d["type"]
    if t == "bb":
        h = BBCode(d["l"], d["m"], [tuple(x) for x in d["A"]], [tuple(x) for x in d["B"]], name=d.get("name"),
                   naming=d.get("naming", "standard"))
    elif t == "tricycle":
        h = TricycleCode(d["G"], d["a"], d["b"], d["c"], name=d.get("name"))
    elif t == "quadcycle":
        h = QuadcycleCode(d["G"], d["a"], d["b"], d["c"], d["d"], name=d.get("name"))
    elif t == "matrices":
        h = Code(np.array(d["HX"], np.uint8), np.array(d["HZ"], np.uint8), name=d.get("name"))
    else:
        raise ValueError("unknown host type %r" % t)
    if "sha256" in d and d["sha256"] != h.fingerprint():
        raise ValueError("host fingerprint mismatch: the stored matrices differ from the rebuilt host")
    if d.get("automorphism_generators"):
        from .symmetry import Automorphism, close_group, is_automorphism
        gens = []
        K = (gf2.nullspace(h.HX), gf2.nullspace(h.HZ))
        for perm, dual in d["automorphism_generators"]:
            if not is_automorphism(perm, h.HX, h.HZ, bool(dual), K):
                raise ValueError("stored automorphism generator is not an automorphism of the host")
            gens.append((tuple(int(x) for x in perm), bool(dual)))
        els, complete = close_group(gens, h.n, max_elements=200000)
        if not complete:
            raise ValueError("stored automorphism generators generate more than 200 000 elements")
        h.automorphisms = tuple(Automorphism(p, dl, label=i) for i, (p, dl) in enumerate(els))
    return h


def inner_from_spec(d: dict) -> InnerCode:
    """Catalog inner code if the name and matrices match (keeps its automorphism list), else a new InnerCode with the
    stored check verified and the stored automorphism generators (schema /2) verified and closed
    (``codes.custom.from_spec``)."""
    from .codes.custom import from_spec
    return from_spec(d)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def report_summary(report) -> dict:
    """compact verification summary for schema /2 (escape per model, f_X, f_Z, ok, d_t, model, version)"""
    from . import __version__
    r = report if isinstance(report, dict) else report.to_dict()
    sp = r.get("spectators", {})
    return {"escape": {k: list(v) for k, v in r.get("escape", {}).items()}, "f_X": sp.get("f_X"), "f_Z": sp.get("f_Z"),
            "ok": r.get("ok"), "distance": r.get("distance"), "detectors": r.get("model"),
            "embedfind_version": __version__}


README = [
    "embedfind embedding file. It places m copies of a small CSS code (the inner code) on qubits of a larger CSS code "
    "(the host) and says which state every other host qubit is prepared in. Full description: docs/FILE_FORMAT.md in "
    "the embedfind package. Load it in Python with: from embedfind import Embedding; emb = Embedding.load(path)",
    "Qubit numbers: host qubits are numbered 0 ... n-1 (the columns of the host check matrices H_X, H_Z). The block "
    "'names' repeats every qubit list with the qubit names used in the figures (e.g. L01, R23, II(0,1,0)).",
    "copies: one list per copy of the inner code; entry i is the host qubit that holds position i of the inner code "
    "(position i = column i of inner.QX and inner.QZ). All lists count from 0: in a JSON viewer, 'copies > 0 > 0: 4' "
    "means copy 1, inner position 0, sits on host qubit 4 (its name is names > copies > 0 > 0).",
    "zero, plus: host qubits prepared in |0> and |+>.",
    "bell: pairs of host qubits prepared in (|00>+|11>)/sqrt2. ghz_x: triples in (|+++>+|--->)/sqrt2. ghz_z: triples "
    "in (|000>+|111>)/sqrt2. Together with copies, zero and plus, every host qubit appears exactly once.",
    "readouts: extra measured operators (x: X-type, z: Z-type) as lists of host qubits; usually empty.",
    "host: how to rebuild the host code (family and parameters, or the matrices) and a sha256 fingerprint of its "
    "check matrices, which is checked when the file is loaded.",
    "inner: the inner code: QX, QZ = its X and Z check matrices (rows = checks, columns = positions), LX, LZ = its "
    "logical operators, d = its distance; the other entries are for figures and the fault-tolerance check.",
    "distance: the required escape distance d_t. detectors: the detector model d_t refers to ('checks+spectators': "
    "host checks plus the fixed spectator logicals are measured; 'checks': host checks only).",
    "targets (if present): the target logical operators of each copy, x = X-bar and z = Z-bar, as lists of host qubits.",
    "report_summary (if present): the main verification numbers. escape gives (Z errors, X errors) per detector "
    "model: the smallest weight of an undetected error that flips a target logical. f_X, f_Z: number of host "
    "logicals fixed in |+> and |0> (spectators). report: the full verification report (see docs/FILE_FORMAT.md).",
    "meta: how the embedding was found (method, seed, ...).",
]


def _names(emb: Embedding, targets=None) -> dict:
    nm = emb.host.qubit_name
    out = {"copies": [[nm(int(q)) for q in c] for c in emb.copies],
           "zero": [nm(int(q)) for q in emb.zero], "plus": [nm(int(q)) for q in emb.plus],
           "bell": [[nm(int(q)) for q in p] for p in emb.bell],
           "ghz_x": [[nm(int(q)) for q in t] for t in emb.ghz_x], "ghz_z": [[nm(int(q)) for q in t] for t in emb.ghz_z]}
    if targets is not None:
        xs, zs = targets
        out["targets"] = {"x": [[nm(int(q)) for q in sorted(int(q) for q in x)] for x in xs],
                          "z": [[nm(int(q)) for q in sorted(int(q) for q in z)] for z in zs]}
    return out


def _dumps(obj, ind: int = 0, width: int = 118) -> str:
    """JSON with one key per line, but short lists (and lists of short lists) on one line"""
    pad, pad1 = " " * ind, " " * (ind + 1)
    flat = json.dumps(obj, ensure_ascii=False)
    if not isinstance(obj, (dict, list)) or len(flat) + ind <= width and (
            isinstance(obj, list) or len(obj) <= 4 and all(not isinstance(v, dict) for v in obj.values())):
        return flat
    if isinstance(obj, dict):
        return "{\n" + ",\n".join("%s%s: %s" % (pad1, json.dumps(k), _dumps(v, ind + 1, width))
                                   for k, v in obj.items()) + "\n" + pad + "}"
    if all(not isinstance(v, (dict, list)) for v in obj):       # long list of numbers: wrap into lines
        lines, cur = [], []
        for v in obj:
            t = json.dumps(v, ensure_ascii=False)
            if cur and len(pad1) + len(", ".join(cur + [t])) > width:
                lines.append(", ".join(cur)); cur = []
            cur.append(t)
        lines.append(", ".join(cur))
        return "[\n" + ",\n".join(pad1 + x for x in lines) + "\n" + pad + "]"
    return "[\n" + ",\n".join(pad1 + _dumps(v, ind + 1, width) for v in obj) + "\n" + pad + "]"


def embedding_to_dict(emb: Embedding, targets=None, report=None) -> dict:
    d = {
        "_readme": README,
        "schema": SCHEMA,
        "distance": emb.distance,
        "detectors": emb.detectors,
        "host": host_spec(emb.host),
        "inner": emb.inner.spec2(),
        "copies": [list(c) for c in emb.copies],
        "zero": list(emb.zero), "plus": list(emb.plus),
        "bell": [list(p) for p in emb.bell], "ghz_x": [list(t) for t in emb.ghz_x], "ghz_z": [list(t) for t in emb.ghz_z],
        "readouts": {"x": [list(r) for r in emb.readouts_x], "z": [list(r) for r in emb.readouts_z]},
        "meta": _jsonable(emb.meta),
        "names": _names(emb, targets),
    }
    if targets is not None:
        xs, zs = targets
        d["targets"] = {"x": [sorted(int(q) for q in x) for x in xs], "z": [sorted(int(q) for q in z) for z in zs]}
    if report is not None:
        rd = _jsonable(report if isinstance(report, dict) else getattr(report, "to_dict", lambda: report)())
        d["report"] = rd
        d["report_summary"] = _jsonable(report_summary(rd))
    return d


def embedding_from_dict(d: dict, check_targets: bool = True) -> Embedding:
    if d.get("schema") not in READABLE:
        raise ValueError("not an embedfind embedding file (schema=%r; readable: %s)" % (d.get("schema"), READABLE))
    v1 = d["schema"] == SCHEMA_V1
    host = host_from_spec(d["host"])
    inner = inner_from_spec(d["inner"])
    ro = d.get("readouts", {})
    emb = Embedding(host, inner, d["copies"], d.get("zero", ()), d.get("plus", ()), d.get("bell", ()),
                    d.get("ghz_x", ()), d.get("ghz_z", ()), ro.get("x", ()), ro.get("z", ()), meta=d.get("meta", {}),
                    distance=3 if v1 else d.get("distance"),
                    detectors="checks+spectators" if v1 else d.get("detectors"))
    if "targets" in d:
        emb.meta["stored_targets"] = d["targets"]
        if check_targets:
            res = emb.check_targets(d["targets"]["x"], d["targets"]["z"])
            if not res["ok"]:
                raise ValueError("stored targets fail C1: %s" % res)
    return emb


def save_embedding(emb: Embedding, path, targets=None, report=None) -> None:
    """write ``emb`` as JSON (schema /2); same as :meth:`Embedding.save`"""
    with open(path, "w") as f:
        f.write(_dumps(embedding_to_dict(emb, targets=targets, report=report)))
        f.write("\n")


def load_embedding(path, check_targets: bool = True) -> Embedding:
    """read an embedding JSON file (schema /2 or /1); same as :meth:`Embedding.load`. Raises ValueError if the
    rebuilt host does not match the stored fingerprint or stored targets fail"""
    with open(path) as f:
        return embedding_from_dict(json.load(f), check_targets=check_targets)


def stored_targets(emb: Embedding) -> Optional[tuple]:
    t = emb.meta.get("stored_targets")
    return (t["x"], t["z"]) if t else None
