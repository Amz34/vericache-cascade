"""VeriCache-Cascade: Fixed-Memory Hierarchical Context, Coarse-to-Fine Routing, and Fail-Closed Verification."""

from .gate import DeterministicGate, GateReport
from .memory import ContextSlice, HierarchicalMemoryStore
from .pipeline import CascadeResult, VeriCacheCascade
from .router import CoarseToFineRouter, ModelBackend, RouteDecision

__all__ = [
    "CascadeResult",
    "CoarseToFineRouter",
    "ContextSlice",
    "DeterministicGate",
    "GateReport",
    "HierarchicalMemoryStore",
    "ModelBackend",
    "RouteDecision",
    "VeriCacheCascade",
]
__version__ = "0.1.0"
