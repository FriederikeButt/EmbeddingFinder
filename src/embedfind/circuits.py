"""Stim export of the escape round: the model circuit the stim cross-check of ``verify`` builds
(verify.py ``_escape_circuit``).

``export_stim(emb, basis="Z", p=1e-3, noisy_prep=True, detectors="checks+spectators")``:
  noiseless preparation of the code block (inner stabilizers + target logicals in ``basis``), the outside states by
  explicit noisy circuits (|0>, |+>, Bell, GHZ3; DEPOLARIZE after each reset / CX when ``noisy_prep``), DEPOLARIZE1(p)
  on every qubit, one ideal MPP round of all host checks with detectors D (the elements of the host checks that are
  deterministic on the prepared state), for detectors "checks+spectators" also an MPP + detector per fixed spectator
  logical of the side, and one observable per target (MPP of the target representative chosen by ``verify``).
basis "Z": Z-type targets, flipped by X errors; basis "X": X-type targets, flipped by Z errors.
This is a MODEL circuit (for decoding / distance checks), not a hardware schedule.
"""
from __future__ import annotations

__all__ = ["export_stim"]


def export_stim(emb, basis: str = "Z", p: float = 1e-3, noisy_prep: bool = True,
                detectors: str = "checks+spectators", distance=None):
    """Build the escape-round model circuit of an embedding as a ``stim.Circuit`` (needs stim).

    Noiseless code block, noisy preparation of the other host qubits (``noisy_prep``), depolarizing noise ``p`` on
    every qubit, then one ideal round of host-check measurements with detectors; with ``detectors=
    "checks+spectators"`` also one detector per fixed spectator logical; one observable per target.
    ``basis="Z"``: Z-type targets (flipped by X errors); ``basis="X"``: X-type targets (flipped by Z errors).
    A model circuit for decoding and distance checks, not a hardware schedule.

    Example::

        c = export_stim(emb, basis="Z")
        print(len(c.shortest_graphlike_error()))   # fault distance of the model
    """
    from .verify import Analysis, _escape_circuit, _escape_side, resolve_distance
    if basis not in ("X", "Z"):
        raise ValueError("basis must be 'X' or 'Z'")
    if detectors not in ("checks", "checks+spectators"):
        raise ValueError("export_stim supports detectors 'checks' and 'checks+spectators'")
    dt = resolve_distance(emb, distance)
    A = Analysis(emb)
    side = basis                       # X-type observables live on side X (Z errors), as in verify's stim check
    info = _escape_side(A, side, detectors, 8, wenum=max(min(dt - 1, 4), 3))
    if info.get("reps") is None:
        raise ValueError("no target representatives (C1 fails): %s" % info.get("note"))
    extra = [(side, A.rep_freedom(side, "checks"))] if detectors == "checks+spectators" else []
    return _escape_circuit(A, basis, info["reps"], extra, p_err=p, noisy_prep=noisy_prep)
