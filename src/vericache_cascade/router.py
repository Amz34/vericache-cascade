"""Pillar 2: Coarse-to-Fine Tiered Model Router (Cheap-Read Draft + Frontier Verification)."""

from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass
from typing import Protocol

from .memory import ContextSlice


@dataclass(frozen=True)
class ModelResponse:
    """Normalized output from a draft or frontier model backend."""

    text: str
    confidence: float
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float
    model_name: str


@dataclass(frozen=True)
class RouteDecision:
    """Routing trace including whether escalation to the frontier tier occurred."""

    final_text: str
    escalated: bool
    draft_response: ModelResponse
    frontier_response: ModelResponse | None
    total_latency_ms: float
    total_cost_usd: float


class ModelBackend(Protocol):
    """Protocol for pluggable coarse (draft) and fine (frontier) inference backends."""

    def generate(self, query: str, slices: list[ContextSlice], tier: str) -> ModelResponse:
        ...


class DeterministicLocalBackend:
    """Zero-API deterministic backend for offline reproducible benchmarking and tests."""

    def generate(self, query: str, slices: list[ContextSlice], tier: str) -> ModelResponse:
        t0 = time.perf_counter()
        if not slices:
            text = "Insufficient grounded context available to answer this query."
            conf = 0.25
        else:
            top = slices[0]
            q_terms = {w.lower() for w in query.split() if len(w) >= 3}
            matched = [s for s in slices if any(w in s.text.lower() for w in q_terms)]
            chosen = matched[0] if matched else top
            snippet = chosen.text.strip().replace("\n", " ")[:220]
            text = f"Grounded answer based on retrieved evidence: {snippet} [cid:{chosen.chunk_id}]"
            conf = 0.91 if (matched and tier == "coarse") else (0.96 if tier == "frontier" else 0.55)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        in_tok = sum(s.token_estimate for s in slices) + max(8, len(query) // 4)
        out_tok = max(12, len(text) // 4)
        rate = 0.0001 if tier == "coarse" else 0.0025
        cost = ((in_tok + out_tok) / 1000.0) * rate
        return ModelResponse(
            text=text,
            confidence=conf,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=round(elapsed_ms, 3),
            cost_usd=round(cost, 6),
            model_name=f"local-{tier}",
        )


class GeminiRESTBackend:
    """Live Gemini REST backend using `GEMINI_API_KEY` from environment."""

    def __init__(
        self,
        coarse_model: str = "gemini-2.5-flash-lite",
        frontier_model: str = "gemini-2.5-flash",
        api_key: str | None = None,
    ) -> None:
        self.coarse_model = coarse_model
        self.frontier_model = frontier_model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY environment variable is required for live backend.")

    def generate(self, query: str, slices: list[ContextSlice], tier: str) -> ModelResponse:
        model = self.coarse_model if tier == "coarse" else self.frontier_model
        ctx_block = "\n".join(f"[cid:{s.chunk_id}] {s.text}" for s in slices)
        instruction = (
            "Answer concisely using ONLY the provided context slices. "
            "Cite every factual claim with [cid:<chunk_id>]. "
            "Return JSON with keys: answer (string), confidence (float 0..1).\n\n"
            f"Context:\n{ctx_block}\n\nQuestion: {query}"
        )
        payload = json.dumps(
            {
                "contents": [{"parts": [{"text": instruction}]}],
                "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
            }
        ).encode("utf-8")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={self.api_key}"
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
        try:
            parsed = json.loads(raw_text)
            ans = str(parsed.get("answer", raw_text))
            conf = float(parsed.get("confidence", 0.85))
        except Exception:
            ans = raw_text
            conf = 0.70
        usage = data.get("usageMetadata", {})
        in_tok = int(usage.get("promptTokenCount", sum(s.token_estimate for s in slices)))
        out_tok = int(usage.get("candidatesTokenCount", max(16, len(ans) // 4)))
        # Approximate per-1k token pricing for Pareto comparison
        in_rate = 0.0001 if tier == "coarse" else 0.0003
        out_rate = 0.0004 if tier == "coarse" else 0.0025
        cost = (in_tok / 1000.0) * in_rate + (out_tok / 1000.0) * out_rate
        return ModelResponse(
            text=ans,
            confidence=conf,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=round(elapsed_ms, 3),
            cost_usd=round(cost, 6),
            model_name=model,
        )


class CoarseToFineRouter:
    """Routes queries through a fast coarse tier and escalates only on low confidence or missing citations."""

    def __init__(
        self,
        backend: ModelBackend,
        confidence_threshold: float = 0.82,
        require_citation: bool = True,
    ) -> None:
        self.backend = backend
        self.confidence_threshold = confidence_threshold
        self.require_citation = require_citation

    def route(self, query: str, slices: list[ContextSlice], force_frontier: bool = False) -> RouteDecision:
        if force_frontier:
            f_resp = self.backend.generate(query, slices, tier="frontier")
            return RouteDecision(
                final_text=f_resp.text,
                escalated=True,
                draft_response=f_resp,
                frontier_response=f_resp,
                total_latency_ms=f_resp.latency_ms,
                total_cost_usd=f_resp.cost_usd,
            )

        draft = self.backend.generate(query, slices, tier="coarse")
        needs_escalation = draft.confidence < self.confidence_threshold
        if self.require_citation and slices and "[cid:" not in draft.text:
            needs_escalation = True

        if not needs_escalation:
            return RouteDecision(
                final_text=draft.text,
                escalated=False,
                draft_response=draft,
                frontier_response=None,
                total_latency_ms=draft.latency_ms,
                total_cost_usd=draft.cost_usd,
            )

        frontier = self.backend.generate(query, slices, tier="frontier")
        return RouteDecision(
            final_text=frontier.text,
            escalated=True,
            draft_response=draft,
            frontier_response=frontier,
            total_latency_ms=round(draft.latency_ms + frontier.latency_ms, 3),
            total_cost_usd=round(draft.cost_usd + frontier.cost_usd, 6),
        )
