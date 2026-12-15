#!/usr/bin/env python3
"""Reproducible Benchmark Suite for VeriCache-Cascade (--offline and --live modes)."""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from vericache_cascade import (  # noqa: E402
    CoarseToFineRouter,
    DeterministicGate,
    HierarchicalMemoryStore,
    VeriCacheCascade,
)
from vericache_cascade.router import DeterministicLocalBackend, GeminiRESTBackend  # noqa: E402


def _current_rss_mb() -> float:
    """Read current process VmRSS from /proc/self/status in MiB."""
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return round(kb / 1024.0, 2)
    except Exception:
        pass
    return 0.0


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 3)


def run_memory_scaling_benchmark(seed: int = 42) -> list[dict]:
    """Benchmark 4K -> 1M token corpus scaling: Unbounded List Scan vs VeriCache-Cascade."""
    rng = random.Random(seed)
    # ~128 tokens per chunk (~512 chars)
    scales = [
        ("4K", 32),
        ("16K", 128),
        ("64K", 512),
        ("256K", 2048),
        ("1M", 8192),
    ]
    results = []
    filler_phrases = [
        "worker node telemetry heartbeat nominal cpu load 0.42",
        "replication offset synchronized across secondary availability zone",
        "scheduled systemd timer completed bounded execution window",
        "container healthcheck returned status 200 within 12ms",
    ]

    for label, n_chunks in scales:
        needle_indices = sorted(rng.sample(range(n_chunks), min(10, n_chunks)))
        queries = []
        items: list[tuple[str, str]] = []
        for i in range(n_chunks):
            base = rng.choice(filler_phrases)
            pad = (" " + base) * 7
            if i in needle_indices:
                token = f"KEY_{label}_{i:05d}"
                text = f"Audit record {token}: cluster threshold parameter alpha_{i} equals {i * 7 + 3} ms.{pad}"
                queries.append((f"cluster threshold parameter alpha_{i} {token}", f"c-{i}"))
            else:
                text = f"Routine log entry {i}: {base}.{pad}"
            items.append((f"c-{i}", text))

        # Baseline: full in-memory list scan (simulating resident uncompressed context)
        t_base_start = time.perf_counter()
        baseline_store = list(items)
        base_lat = []
        base_hits = 0
        for q, expected_cid in queries:
            q_terms = set(q.lower().split())
            tq0 = time.perf_counter()
            scored = []
            for cid, txt in baseline_store:
                low = txt.lower()
                score = sum(1 for t in q_terms if t in low)
                if score > 0:
                    scored.append((score, cid))
            scored.sort(reverse=True)
            top_cids = [cid for _, cid in scored[:5]]
            base_lat.append((time.perf_counter() - tq0) * 1000.0)
            if expected_cid in top_cids:
                base_hits += 1
        base_rss = _current_rss_mb()
        del baseline_store
        base_ingest_ms = round((time.perf_counter() - t_base_start) * 1000.0, 2)

        # VeriCache-Cascade: bounded SQLite WAL + FTS5 + zlib archive
        with tempfile.TemporaryDirectory() as tmp:
            t_vc0 = time.perf_counter()
            store = HierarchicalMemoryStore(Path(tmp) / "scale.db", hot_window_chunks=32, sqlite_cache_kb=4096)
            store.ingest_many(items)
            vc_lat = []
            vc_hits = 0
            for q, expected_cid in queries:
                tq0 = time.perf_counter()
                slices = store.recall(q, top_k=5, max_tokens=2048)
                vc_lat.append((time.perf_counter() - tq0) * 1000.0)
                if any(s.chunk_id == expected_cid for s in slices):
                    vc_hits += 1
            vc_rss = _current_rss_mb()
            store.close()
            db_bytes = (Path(tmp) / "scale.db").stat().st_size
            raw_bytes = sum(len(t.encode("utf-8")) for _, t in items)
            vc_total_ms = round((time.perf_counter() - t_vc0) * 1000.0, 2)

        results.append(
            {
                "scale": label,
                "chunks": n_chunks,
                "approx_tokens": n_chunks * 128,
                "baseline_rss_mb": base_rss,
                "vericache_rss_mb": vc_rss,
                "baseline_p50_ms": round(statistics.median(base_lat), 3),
                "baseline_p95_ms": _percentile(base_lat, 95),
                "vericache_p50_ms": round(statistics.median(vc_lat), 3),
                "vericache_p95_ms": _percentile(vc_lat, 95),
                "baseline_recall_at_5": round(base_hits / max(1, len(queries)), 4),
                "vericache_recall_at_5": round(vc_hits / max(1, len(queries)), 4),
                "compression_ratio": round(raw_bytes / max(1, db_bytes), 2),
                "baseline_total_ms": base_ingest_ms,
                "vericache_total_ms": vc_total_ms,
            }
        )
    return results


def run_routing_and_gate_benchmark(live: bool = False) -> dict:
    """Compare Single-Frontier vs Coarse-to-Fine Cascade vs Gated Cascade."""
    corpus = [
        ("r-01", "ARM64 host memory ceiling is 12 GB RAM across 2 OCPU cores."),
        ("r-02", "SQLite WAL mode allows concurrent readers with a single writer without blocking."),
        ("r-03", "Zlib compression level 6 reduces text payload footprint by roughly 3x on logs."),
        ("r-04", "Fail-closed verification rejects outputs with fabricated citation identifiers."),
        ("r-05", "Coarse-to-fine routing escalates only when confidence falls below threshold 0.82."),
        ("r-06", "Systemd MemoryMax=150M prevents background worker daemons from triggering OOM."),
        ("r-07", "FTS5 porter unicode61 tokenization supports sub-10ms BM25 keyword retrieval."),
        ("r-08", "Deterministic completeness checks require balanced parentheses and no trailing ellipsis."),
    ]
    queries = [
        "What is the ARM64 host memory ceiling?",
        "How does SQLite WAL handle concurrent readers?",
        "What does fail-closed verification reject?",
        "When does coarse-to-fine routing escalate to the frontier tier?",
        "What systemd setting prevents background worker OOM?",
        "Which FTS5 tokenizer supports BM25 retrieval?",
        "What do deterministic completeness checks require?",
        "How much does zlib level 6 reduce log payload footprint?",
    ]

    backend = GeminiRESTBackend() if live else DeterministicLocalBackend()
    mode_name = "live_gemini" if live else "offline_deterministic"

    arms = {}
    with tempfile.TemporaryDirectory() as tmp:
        store = HierarchicalMemoryStore(Path(tmp) / "route.db", hot_window_chunks=4)
        store.ingest_many(corpus)

        # Arm 1: Always Frontier (no gate)
        r_front = CoarseToFineRouter(backend, confidence_threshold=0.82)
        g_open = DeterministicGate(min_chars=1, require_citations=False)
        pipe_front = VeriCacheCascade(store, r_front, g_open)

        # Arm 2: Coarse-to-Fine Cascade (no strict gate)
        pipe_cascade = VeriCacheCascade(store, r_front, g_open)

        # Arm 3: VeriCache-Cascade (Coarse-to-Fine + Strict Fail-Closed Gate)
        g_strict = DeterministicGate(min_chars=24, require_citations=True)
        pipe_gated = VeriCacheCascade(store, r_front, g_strict)

        for arm_key, pipe, force_f in [
            ("single_frontier", pipe_front, True),
            ("coarse_to_fine", pipe_cascade, False),
            ("vericache_gated", pipe_gated, False),
        ]:
            latencies = []
            costs = []
            escalations = 0
            accepted = 0
            for q in queries:
                res = pipe.run(q, top_k=3, max_context_tokens=1024, force_frontier=force_f)
                latencies.append(res.route.total_latency_ms)
                costs.append(res.route.total_cost_usd)
                if res.route.escalated:
                    escalations += 1
                if res.accepted:
                    accepted += 1
            arms[arm_key] = {
                "queries": len(queries),
                "mean_latency_ms": round(statistics.mean(latencies), 3),
                "p95_latency_ms": _percentile(latencies, 95),
                "total_cost_usd": round(sum(costs), 6),
                "escalation_rate": round(escalations / len(queries), 4),
                "gate_pass_rate": round(accepted / len(queries), 4),
            }
        store.close()

    return {"mode": mode_name, "arms": arms}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VeriCache-Cascade benchmarks.")
    parser.add_argument("--live", action="store_true", help="Include live Gemini API routing eval.")
    parser.add_argument(
        "--out",
        default=str(ROOT / "benchmarks" / "results" / "benchmark_results.json"),
        help="Output JSON path.",
    )
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    scaling = run_memory_scaling_benchmark()
    routing_offline = run_routing_and_gate_benchmark(live=False)
    payload = {
        "host_arch": os.uname().machine,
        "memory_scaling": scaling,
        "routing_offline": routing_offline,
    }
    if args.live and os.environ.get("GEMINI_API_KEY"):
        payload["routing_live"] = run_routing_and_gate_benchmark(live=True)

    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved benchmark results to {out_path}")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
