"""Inner codes: ``inner_codes.steane()``, ``usc13()``, ``usc(d)``, ``cc19()``, ``rsc9()``, ``rsc(d)``, ``qrm15()``;
custom codes by ``InnerCode.from_matrices`` / ``from_supports`` / ``load``; ``inner_isomorphism(A, B)``
(see :mod:`embedfind.codes.inner` and :mod:`embedfind.codes.custom`)."""
from .codes.inner import (InnerCode, by_name, cc19, inner_automorphisms, inner_isomorphism, qrm15, rsc, rsc9,  # noqa: F401
                          steane, usc, usc13)
from_matrices = InnerCode.from_matrices
from_supports = InnerCode.from_supports
load = InnerCode.load
