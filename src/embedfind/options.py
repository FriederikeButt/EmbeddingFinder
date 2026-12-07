"""Search options and result types."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import FrozenSet, List, Optional, Tuple, Union

__all__ = ["Resources", "SpectatorRule", "Budget", "Attempt", "SearchResult", "ALL_ROLES"]

ALL_ROLES = frozenset({"zero", "plus", "bell", "ghz_x", "ghz_z"})


@dataclass(frozen=True)
class Resources:
    """Which states the host qubits outside the inner code may be prepared in.

    Attributes
    ----------
    roles : frozenset of str
        Allowed roles, a subset of ``{"zero", "plus", "bell", "ghz_x", "ghz_z"}``: |0⟩, |+⟩, Bell pair
        |00⟩+|11⟩, X-type GHZ triple |+++⟩+|−−−⟩ and Z-type GHZ triple |000⟩+|111⟩. Default: all five.
    bell_candidates : "any", "local" or tuple of (int, int)
        Which qubit pairs may form a Bell pair: ``"any"`` pair, ``"local"`` (only pairs that share a host check),
        or an explicit list of host-qubit pairs.
    max_bell, max_ghz : int, optional
        Upper limits on the number of Bell pairs and GHZ triples (None = no limit).

    Examples
    --------
    >>> Resources(roles=frozenset({"zero", "plus", "bell"}), bell_candidates="local")   # no GHZ triples
    """
    roles: FrozenSet[str] = ALL_ROLES
    bell_candidates: Union[str, Tuple[Tuple[int, int], ...]] = "any"
    max_bell: Optional[int] = None
    max_ghz: Optional[int] = None

    def describe(self) -> str:
        """the resources in words"""
        bc = self.bell_candidates if isinstance(self.bell_candidates, str) else "%d listed" % len(self.bell_candidates)
        return "roles %s, Bell candidates %s, max_bell %s, max_ghz %s" % (
            "/".join(sorted(self.roles)), bc, self.max_bell, self.max_ghz)


@dataclass(frozen=True)
class SpectatorRule:
    """Rule on the spectators: the host logicals (other than the targets) that the preparation fixes.

    A fixed X-type logical is a spectator in |+̄⟩, a fixed Z-type logical a spectator in |0̄⟩. Their numbers are
    f_X and f_Z in :class:`~embedfind.verify.VerificationReport` ``.spectators``.

    Attributes
    ----------
    max_zero_fixed : int, optional
        Upper limit K on f_Z, the number of |0̄⟩ spectators. None = no limit; 0 = all spectators in |+̄⟩.
    prefer_plus : float, default 10.0
        Annealing penalty per |0̄⟩ spectator (a preference, not a limit).
    spectator_distance : str, optional
        ``"min_target"``: the spectators must be protected at least as well as the targets (reported by ``verify``
        as ``S2_ok``).
    """
    max_zero_fixed: Optional[int] = None
    prefer_plus: float = 10.0
    spectator_distance: Optional[str] = "min_target"


@dataclass(frozen=True)
class Budget:
    """CPU limits of a search.

    Attributes
    ----------
    cpu_seconds : float, default 600
        Total CPU seconds for the whole search (a hard limit when ``isolate=True``).
    per_instance_seconds : float, default 300
        CPU seconds per SAT instance in the symmetric sweep.
    max_instances : int, optional
        Upper limit on the number of symmetric instances tried (None = all).
    processes : int, default 1
        Reserved; searches currently use one process.
    """
    cpu_seconds: float = 600
    per_instance_seconds: float = 300
    max_instances: Optional[int] = None
    processes: int = 1


@dataclass
class Attempt:
    """One step of a search (one SAT model, one symmetric instance or one annealing run).

    Attributes
    ----------
    method : str
        ``"sat"``, ``"sat-sym"``, ``"anneal"``, ``"anneal-sym"`` or ``"isolated"`` (the whole search was stopped).
    instance : dict
        The symmetric instance (automorphism and inner permutation), if any.
    outcome : str
        ``"sat"``, ``"unsat"``, ``"timeout"``, ``"found"``, ``"anneal_stop"``, ``"skipped"``, ``"cpu_limit"`` ...
    complete : bool
        True if the attempt had no restriction beyond the question asked (information only: an ``"unsat"`` of a
        complete attempt is still reported as ``"not_found_within_budget"``).
    restrictions : list of str
        The restrictions of this attempt in words.
    cpu_seconds : float
    stats : dict
        Method-specific numbers (model size, annealing phases, ...).
    """
    method: str
    instance: dict
    outcome: str                     # "sat" | "unsat" | "timeout" | "anneal_stop" | "pruned"
    complete: bool                   # True: no restriction beyond the asked question (information only)
    restrictions: List[str]
    cpu_seconds: float
    stats: dict = field(default_factory=dict)
    best_state: object = field(default=None, repr=False, compare=False)   # lowest-cost Embedding (annealing;
    #                                                                       not verified), for restarts via init=

    def to_dict(self) -> dict:
        """JSON-able dict (without ``best_state``)"""
        b, self.best_state = self.best_state, None
        try:
            d = asdict(self)
        finally:
            self.best_state = b
        d.pop("best_state", None)
        return d


@dataclass
class SearchResult:
    """Result of :func:`embedfind.find_embedding`.

    Attributes
    ----------
    status : str
        ``"found"`` or ``"not_found_within_budget"`` (never a claim that no embedding exists).
    embedding : Embedding or None
        The embedding found.
    report : VerificationReport or None
        Its exact verification.
    scope : str
        The question that was asked, in words.
    attempts : list of Attempt
        Every attempt, with its restrictions and CPU time.
    cpu_seconds : float
        CPU time of the search.
    best_cost : float, optional
        Lowest annealing harm reached: a weighted count of undetected errors below d_t that flip a target
        (0 = none left).
    best_state : Embedding, optional
        When not found: the lowest-cost annealing state (NOT verified, no claim). Pass it as
        ``find_embedding(init=...)`` to continue from it.
    """
    status: str                      # "found" | "not_found_within_budget" (no proofs of absence: out of scope)
    embedding: object
    report: object
    scope: str
    attempts: List[Attempt]
    cpu_seconds: float
    best_cost: Optional[float] = None
    best_state: object = None        # lowest-cost annealing state (an Embedding, NOT verified, no claim) when not
    #                                  found; pass it as find_embedding(init=...) to continue from it

    def summary(self) -> str:
        """one line: status, question, number of attempts, CPU seconds"""
        return "%s (%s); %d attempts, %.1f CPU s" % (self.status, self.scope, len(self.attempts), self.cpu_seconds)
