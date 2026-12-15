"""Unit tests for VeriCache-Cascade (Memory, Router, Gate, and Pipeline)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from vericache_cascade import (
    CoarseToFineRouter,
    DeterministicGate,
    HierarchicalMemoryStore,
    VeriCacheCascade,
)
from vericache_cascade.router import DeterministicLocalBackend, ModelResponse


class _LowConfidenceCoarseBackend(DeterministicLocalBackend):
    def generate(self, query: str, slices, tier: str) -> ModelResponse:
        resp = super().generate(query, slices, tier)
        if tier == "coarse":
            return ModelResponse(
                text="Uncertain draft without citation",
                confidence=0.45,
                input_tokens=resp.input_tokens,
                output_tokens=resp.output_tokens,
                latency_ms=resp.latency_ms,
                cost_usd=resp.cost_usd,
                model_name=resp.model_name,
            )
        return resp


class TestVeriCacheCascade(unittest.TestCase):
    def test_memory_fixed_window_and_cold_recall(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = HierarchicalMemoryStore(Path(tmp) / "mem.db", hot_window_chunks=4)
            items = [(f"doc-{i}", f"Chunk {i}: routine telemetry heartbeat nominal.") for i in range(40)]
            items[7] = ("doc-7", "Critical needle: ARM64 WAL cache_size must stay capped at 4096 KB.")
            store.ingest_many(items)

            stats = store.stats()
            self.assertEqual(stats["total_chunks"], 40)
            self.assertEqual(stats["hot_window_size"], 4)

            slices = store.recall("ARM64 WAL cache_size", top_k=3, max_tokens=512)
            self.assertTrue(any(s.chunk_id == "doc-7" for s in slices))
            store.close()

    def test_coarse_to_fine_escalation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = HierarchicalMemoryStore(Path(tmp) / "mem.db")
            store.ingest("PostgreSQL replication lag threshold is 250ms.", chunk_id="pg-1")
            router = CoarseToFineRouter(_LowConfidenceCoarseBackend(), confidence_threshold=0.80)
            gate = DeterministicGate()
            pipe = VeriCacheCascade(store, router, gate)

            res = pipe.run("What is PostgreSQL replication lag threshold?")
            self.assertTrue(res.route.escalated)
            self.assertTrue(res.accepted)
            self.assertIn("pg-1", res.gate.cited_ids)
            store.close()

    def test_gate_rejects_fabricated_citation_and_truncation(self) -> None:
        gate = DeterministicGate(min_chars=20, forbidden_patterns=(r"forbidden_token",))
        store_slice = []
        rep_bad_trunc = gate.verify("Short truncated...", store_slice)
        self.assertFalse(rep_bad_trunc.passed)
        self.assertIn("incomplete_or_unbalanced_output", rep_bad_trunc.reasons)

        rep_fab = gate.verify("Claim with fake reference [cid:nonexistent-999] in text.", store_slice)
        self.assertFalse(rep_fab.passed)
        self.assertIn("fabricated_citation_id", rep_fab.reasons)


if __name__ == "__main__":
    unittest.main()
