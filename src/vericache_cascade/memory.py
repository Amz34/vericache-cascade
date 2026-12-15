"""Pillar 1: Fixed-Memory Hierarchical Context Store (Hot Ring + SQLite WAL/FTS5 + Cold Zlib Archive)."""

from __future__ import annotations

import hashlib
import sqlite3
import zlib
from collections import deque
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ContextSlice:
    """A single retrieved context unit with provenance ID and relevance score."""

    chunk_id: str
    text: str
    score: float
    tier: str  # "hot" | "warm_fts" | "cold_archive"
    token_estimate: int


def _estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator (~4 chars per token)."""
    return max(1, (len(text) + 3) // 4)


def _sanitize_fts_query(query: str) -> str:
    """Convert arbitrary user query into a safe FTS5 OR-joined token query."""
    tokens = [t for t in "".join(ch if ch.isalnum() else " " for ch in query).split() if len(t) >= 2]
    if not tokens:
        return ""
    return " OR ".join(f'"{t}"' for t in tokens[:16])


class HierarchicalMemoryStore:
    """Three-tier bounded-RAM context store for 4K to 1M+ token workloads on CPU hosts.

    - Hot tier: fixed-size in-memory deque (`hot_window_chunks`) for recency.
    - Warm tier: SQLite WAL + FTS5 index with bounded page cache (`sqlite_cache_kb`).
    - Cold tier: zlib-compressed payload blobs stored on disk and recalled on demand.
    """

    def __init__(
        self,
        db_path: str | Path,
        hot_window_chunks: int = 32,
        sqlite_cache_kb: int = 4096,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.hot_window_chunks = max(1, hot_window_chunks)
        self._hot: deque[tuple[str, str, int]] = deque(maxlen=self.hot_window_chunks)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute(f"PRAGMA cache_size=-{int(sqlite_cache_kb)};")
        self._conn.execute("PRAGMA temp_store=MEMORY;")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                chunk_id TEXT UNIQUE NOT NULL,
                token_est INTEGER NOT NULL,
                compressed_blob BLOB NOT NULL
            )
            """
        )
        self._conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                chunk_id UNINDEXED,
                content,
                tokenize='porter unicode61'
            )
            """
        )
        self._conn.commit()

    def ingest(self, text: str, chunk_id: str | None = None) -> str:
        """Store a text chunk across hot, warm FTS5, and cold compressed tiers."""
        cid = chunk_id or hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        tok_est = _estimate_tokens(text)
        blob = zlib.compress(text.encode("utf-8"), level=6)
        self._hot.append((cid, text, tok_est))
        self._conn.execute(
            "INSERT OR IGNORE INTO chunks (chunk_id, token_est, compressed_blob) VALUES (?, ?, ?)",
            (cid, tok_est, blob),
        )
        self._conn.execute(
            "INSERT INTO chunks_fts (chunk_id, content) VALUES (?, ?)",
            (cid, text),
        )
        self._conn.commit()
        return cid

    def ingest_many(self, items: list[tuple[str, str]]) -> int:
        """Batch-ingest `(chunk_id, text)` pairs in a single WAL transaction."""
        rows_chunks = []
        rows_fts = []
        for cid, text in items:
            tok_est = _estimate_tokens(text)
            blob = zlib.compress(text.encode("utf-8"), level=6)
            self._hot.append((cid, text, tok_est))
            rows_chunks.append((cid, tok_est, blob))
            rows_fts.append((cid, text))
        self._conn.executemany(
            "INSERT OR IGNORE INTO chunks (chunk_id, token_est, compressed_blob) VALUES (?, ?, ?)",
            rows_chunks,
        )
        self._conn.executemany(
            "INSERT INTO chunks_fts (chunk_id, content) VALUES (?, ?)",
            rows_fts,
        )
        self._conn.commit()
        return len(items)

    def recall(self, query: str, top_k: int = 5, max_tokens: int = 2048) -> list[ContextSlice]:
        """Retrieve up to `top_k` slices within `max_tokens` budget."""
        results: list[ContextSlice] = []
        seen_ids: set[str] = set()
        used_tokens = 0

        fts_q = _sanitize_fts_query(query)
        if fts_q:
            rows = self._conn.execute(
                """
                SELECT f.chunk_id, c.compressed_blob, c.token_est, bm25(chunks_fts) AS rank
                FROM chunks_fts f
                JOIN chunks c ON c.chunk_id = f.chunk_id
                WHERE chunks_fts MATCH ?
                ORDER BY rank ASC
                LIMIT ?
                """,
                (fts_q, top_k * 2),
            ).fetchall()
            for cid, blob, tok_est, rank in rows:
                if cid in seen_ids or used_tokens + tok_est > max_tokens:
                    continue
                text = zlib.decompress(blob).decode("utf-8")
                results.append(
                    ContextSlice(
                        chunk_id=cid,
                        text=text,
                        score=round(max(0.0, -float(rank)), 4),
                        tier="cold_archive",
                        token_estimate=tok_est,
                    )
                )
                seen_ids.add(cid)
                used_tokens += tok_est
                if len(results) >= top_k:
                    return results

        # Fill remaining slots from hot recency window
        for cid, text, tok_est in reversed(self._hot):
            if cid in seen_ids or used_tokens + tok_est > max_tokens:
                continue
            results.append(
                ContextSlice(
                    chunk_id=cid,
                    text=text,
                    score=0.5,
                    tier="hot",
                    token_estimate=tok_est,
                )
            )
            seen_ids.add(cid)
            used_tokens += tok_est
            if len(results) >= top_k:
                break

        return results

    def stats(self) -> dict[str, int]:
        """Return total stored chunks and estimated corpus tokens."""
        row = self._conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(token_est), 0) FROM chunks"
        ).fetchone()
        return {
            "total_chunks": int(row[0]),
            "total_tokens_est": int(row[1]),
            "hot_window_size": len(self._hot),
        }

    def close(self) -> None:
        self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        self._conn.close()
