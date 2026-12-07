"""embedfind: find and exactly verify embeddings of small CSS codes into larger CSS host codes.

An embedding places one or more copies of a small code (e.g. the Steane code) on some qubits of a host code block
(e.g. the BB code [[72,12,6]]) and prepares every other host qubit in |0⟩, |+⟩, a Bell pair or a GHZ triple, so
that measuring the host checks reproduces the small code's stabilizers and protects its logical qubit.

Main entry points::

    from embedfind import find_embedding, verify, hosts, inner_codes
    res = find_embedding(hosts.bb72(), inner_codes.steane())     # search within a CPU budget
    rep = verify(res.embedding)                                 # exact check, from scratch
    res.embedding.save("embedding.json")

Start with docs/GETTING_STARTED.md; definitions are in docs/CONCEPTS.md, the full reference in docs/FUNCTION_REFERENCE.md.
"""
from . import gf2, hosts, inner_codes  # noqa: F401
from .codes import BBCode, CheckSpec, Code, InnerCode, QuadcycleCode, TricycleCode  # noqa: F401
from .symmetry import Automorphism  # noqa: F401
from .embedding import Embedding  # noqa: F401
from .options import Budget, Resources, SearchResult, SpectatorRule  # noqa: F401
from .search import find_embedding  # noqa: F401
from .verify import verify  # noqa: F401
from .detectors import Detector, detectors  # noqa: F401,E402

__version__ = "0.2.0.dev0"
