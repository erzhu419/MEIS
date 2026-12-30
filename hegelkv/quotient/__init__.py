"""Causal equivalence classes for the M4 Poincaré hierarchy."""

from .equivalence import EquivalencePartitioner
from .m4_quotient import PoincareQuotientGeometry, QuotientDirectory, build_quotient_arm

__all__ = ["EquivalencePartitioner", "PoincareQuotientGeometry", "QuotientDirectory", "build_quotient_arm"]
