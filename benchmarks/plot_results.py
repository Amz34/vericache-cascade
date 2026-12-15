#!/usr/bin/env python3
"""Generate 300-DPI publication figures directly from benchmark_results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = Path(__file__).resolve().parent.parent
RES_FILE = ROOT / "benchmarks" / "results" / "benchmark_results.json"
PAPER_DIR = ROOT / "paper"
PAPER_DIR.mkdir(parents=True, exist_ok=True)


def plot_latency_scaling(data: dict) -> None:
    rows = data["memory_scaling"]
    labels = [r["scale"] for r in rows]
    x = list(range(len(labels)))
    b_p50 = [r["baseline_p50_ms"] for r in rows]
    b_p95 = [r["baseline_p95_ms"] for r in rows]
    v_p50 = [r["vericache_p50_ms"] for r in rows]
    v_p95 = [r["vericache_p95_ms"] for r in rows]

    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=300)
    ax.plot(x, b_p50, marker="o", linewidth=2.0, color="#dc2626", label="Baseline Scan p50")
    ax.plot(x, b_p95, marker="s", linestyle="--", linewidth=1.6, color="#f97316", label="Baseline Scan p95")
    ax.plot(x, v_p50, marker="^", linewidth=2.2, color="#1d4ed8", label="VeriCache-Cascade p50")
    ax.plot(x, v_p95, marker="d", linestyle="--", linewidth=1.6, color="#0ea5e9", label="VeriCache-Cascade p95")

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Corpus Context Scale (Tokens)")
    ax.set_ylabel("Recall Latency (ms, log scale)")
    ax.set_title("Recall Latency Scaling on ARM64 (4K to 1M Tokens)")
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.legend(frameon=True, fontsize=8.5, loc="upper left")
    plt.tight_layout()
    fig.savefig(PAPER_DIR / "fig1_latency_scaling.png", dpi=300)
    plt.close(fig)


def plot_memory_and_cost(data: dict) -> None:
    rows = data["memory_scaling"]
    labels = [r["scale"] for r in rows]
    x = list(range(len(labels)))
    b_rss = [r["baseline_rss_mb"] for r in rows]
    v_rss = [r["vericache_rss_mb"] for r in rows]

    arms = data["routing_offline"]["arms"]
    arm_names = ["Single Frontier", "Coarse-to-Fine", "VeriCache Gated"]
    costs_m = [
        arms["single_frontier"]["total_cost_usd"] * 1000.0,
        arms["coarse_to_fine"]["total_cost_usd"] * 1000.0,
        arms["vericache_gated"]["total_cost_usd"] * 1000.0,
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.6), dpi=300)

    ax1.plot(x, b_rss, marker="o", linewidth=2.0, color="#64748b", label="Baseline RSS (MB)")
    ax1.plot(x, v_rss, marker="^", linewidth=2.2, color="#0f766e", label="VeriCache RSS (MB)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, max(max(b_rss), max(v_rss)) * 1.25)
    ax1.set_xlabel("Context Scale")
    ax1.set_ylabel("Process VmRSS (MiB)")
    ax1.set_title("Resident Memory Footprint")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(frameon=False, fontsize=8.5)

    colors = ["#ef4444", "#3b82f6", "#10b981"]
    bars = ax2.bar(arm_names, costs_m, color=colors, width=0.52)
    ax2.set_ylabel("Projected Cost (millidollars / 8 queries)")
    ax2.set_title("Tiered Routing Cost Comparison")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    for bar, val in zip(bars, costs_m):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, val + 0.05, f"${val:.3f}m", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    fig.savefig(PAPER_DIR / "fig2_memory_and_cost.png", dpi=300)
    plt.close(fig)


def plot_architecture() -> None:
    fig, ax = plt.subplots(figsize=(8.6, 3.0), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    boxes = [
        (0.3, 0.7, 2.7, 1.8, "#eff6ff", "#1d4ed8", "Pillar 1: Hierarchical Memory\n\n• Hot Ring Buffer (RAM)\n• Warm SQLite WAL + FTS5\n• Cold Zlib Blob Archive\n• Fixed-Budget Recall"),
        (3.65, 0.7, 2.7, 1.8, "#f0fdf4", "#15803d", "Pillar 2: Coarse-to-Fine Router\n\n• Stage 1: Cheap-Read Draft\n• Confidence & Citation Check\n• Stage 2: Frontier Escalation\n• Cost/Latency Telemetry"),
        (7.0, 0.7, 2.7, 1.8, "#fefce8", "#b45309", "Pillar 3: Fail-Closed Gate\n\n• Completeness & Brackets\n• Grounded [cid:] Check\n• Policy & Schema Invariants\n• Accept / Reject Audit"),
    ]
    for x0, y0, w, h, fc, ec, txt in boxes:
        rect = patches.FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.12", facecolor=fc, edgecolor=ec, linewidth=1.8)
        ax.add_patch(rect)
        ax.text(x0 + w / 2.0, y0 + h / 2.0, txt, ha="center", va="center", fontsize=8.3, color="#0f172a")

    ax.annotate("", xy=(3.55, 1.6), xytext=(3.1, 1.6), arrowprops=dict(arrowstyle="->", lw=2.0, color="#334155"))
    ax.annotate("", xy=(6.9, 1.6), xytext=(6.45, 1.6), arrowprops=dict(arrowstyle="->", lw=2.0, color="#334155"))
    ax.text(5.0, 2.9, "VeriCache-Cascade: Three-Pillar Enterprise Architecture", ha="center", va="center", fontsize=11, fontweight="bold", color="#0f172a")

    plt.tight_layout()
    fig.savefig(PAPER_DIR / "fig3_architecture.png", dpi=300)
    plt.close(fig)


def main() -> None:
    data = json.loads(RES_FILE.read_text(encoding="utf-8"))
    plot_latency_scaling(data)
    plot_memory_and_cost(data)
    plot_architecture()
    print("Generated 3 figures in", PAPER_DIR)


if __name__ == "__main__":
    main()
