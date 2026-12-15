"""Unified VeriCache-Cascade Orchestrator tying Memory, Routing, and Gate together."""

from __future__ import annotations

from dataclasses import dataclass

from .gate import DeterministicGate, GateReport
from .memory import ContextSlice, HierarchicalMemoryStore
from .router import CoarseToFineRouter, RouteDecision


@dataclass(frozen=True)
class CascadeResult:
    """End-to-end execution result with retrieved slices, routing trace, and gate report."""

    query: str
    slices: list[ContextSlice]
    route: RouteDecision
    gate: GateReport

    @property
    def accepted(self) -> bool:
        return self.gate.passed


class VeriCacheCascade:
    """Three-pillar enterprise pipeline: Recall -> Coarse-to-Fine Route -> Fail-Closed Gate."""

    def __init__(
        self,
        memory: HierarchicalMemoryStore,
        router: CoarseToFineRouter,
        gate: DeterministicGate,
    ) -> None:
        self.memory = memory
        self.router = router
        self.gate = gate

    def run(
        self,
        query: str,
        top_k: int = 5,
        max_context_tokens: int = 2048,
        force_frontier: bool = False,
    ) -> CascadeResult:
        slices = self.memory.recall(query, top_k=top_k, max_tokens=max_context_tokens)
        route = self.router.route(query, slices, force_frontier=force_frontier)
        gate_report = self.gate.verify(route.final_text, slices)
        return CascadeResult(query=query, slices=slices, route=route, gate=gate_report)
