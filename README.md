# VeriCache-Cascade

**Fixed-Memory Hierarchical Context, Coarse-to-Fine Tiered Routing, and Fail-Closed Verification for CPU-Native AI Infrastructure.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-zero%20(stdlib)-green.svg)](src/vericache_cascade)

---

## Architecture

`VeriCache-Cascade` unifies three production mechanisms into a zero-dependency Python framework engineered for resource-constrained hosts (such as 12 GB ARM64 VMs) and hybrid cloud inference pipelines:

1. **Pillar 1 — Fixed-Memory Hierarchical Context (`HierarchicalMemoryStore`)**:
   - **Hot Tier:** Bounded in-memory recency deque (`hot_window_chunks`).
   - **Warm Tier:** SQLite WAL + FTS5 BM25 index with capped page cache (`PRAGMA cache_size=-4096`).
   - **Cold Tier:** Level-6 `zlib`-compressed payload blobs recalled on demand within an explicit token budget.
2. **Pillar 2 — Coarse-to-Fine Tiered Router (`CoarseToFineRouter`)**:
   - Synthesizes initial responses on a fast, low-cost tier (`DeterministicLocalBackend` offline or `GeminiRESTBackend` live).
   - Escalates to the frontier tier strictly when confidence falls below threshold or provenance citations are missing.
3. **Pillar 3 — Deterministic Fail-Closed Gate (`DeterministicGate`)**:
   - Verifies output completeness, balanced delimiters, valid `[cid:<id>]` grounding against retrieved slices, policy compliance, and optional JSON schema invariants before acceptance.

---

## Verified ARM64 (`aarch64`) Benchmark Results

Executed directly on an Oracle Cloud ARM64 host (`2 OCPU`, `12 GB RAM`) across 4K to 1M token corpora:

| Context Scale | Chunks | Baseline $p_{50}$ (ms) | VeriCache $p_{50}$ (ms) | VeriCache $p_{95}$ (ms) | VeriCache RSS (MiB) | Recall@5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **4K** | 32 | 0.046 | **0.156** | 0.393 | 23.28 | 100% |
| **16K** | 128 | 0.181 | **0.155** | 0.388 | 23.52 | 100% |
| **64K** | 512 | 0.835 | **0.179** | 0.394 | 24.21 | 100% |
| **256K** | 2,048 | 5.496 | **0.199** | 58.566 | 27.32 | 100% |
| **1M** | 8,192 | 28.318 | **0.249** | 1.448 | **36.34** | **100%** |

- **113.7x faster median recall** at 1M tokens (`0.249 ms` vs `28.318 ms`).
- **36.34 MiB resident RSS** at 1M tokens (fits comfortably inside `MemoryMax=150M` service limits).
- **25.1x lower projected routing cost** (`$0.000084` vs `$0.002108` per 8 queries) with **100% gate pass rate**.

---

## Quickstart

```bash
git clone https://github.com/Amz34/vericache-cascade.git
cd vericache-cascade

# 1. Run unit tests
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 2. Reproduce offline ARM64 scaling & routing benchmarks
python3 benchmarks/run_benchmarks.py

# 3. Optional: include live Gemini API routing evaluation
GEMINI_API_KEY="your-key" python3 benchmarks/run_benchmarks.py --live

# 4. Regenerate 300-DPI paper figures
python3 benchmarks/plot_results.py
```

---

## Scientific Paper

The full technical manuscript is included in [`paper/main.tex`](paper/main.tex) and compiled to [`paper/main.pdf`](paper/main.pdf), along with an ArXiv-ready source archive [`paper/arxiv_bundle.tar.gz`](paper/arxiv_bundle.tar.gz).

## License

MIT License — see [`LICENSE`](LICENSE).
