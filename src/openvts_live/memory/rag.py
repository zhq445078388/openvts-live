"""Streaming Lore RAG store backed by SQLite FTS5, CJK fallback, and optional vectors."""

from __future__ import annotations

import hashlib
import io
import logging
import sqlite3
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from openvts_live.memory.store import (
    Embedder,
    _embed_texts_safe,
    _escape_like,
    _normalize_bm25,
    _open_sqlite,
    _utc_now_iso,
    batch_cosine_similarities,
    build_fts_query,
    compute_cjk_score,
    extract_cjk_terms,
    pack_vector,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class LoreChunk:
    """One indexed chunk from a world/character lore document."""

    id: int
    source_name: str
    chunk_index: int
    content: str
    score: float = 0.0
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source_name": self.source_name,
            "chunk_index": self.chunk_index,
            "content": self.content,
            "score": round(self.score, 6),
            "created_at": self.created_at,
        }


def _find_split_point(buffer: str, chunk_chars: int, overlap_chars: int) -> int:
    """Prefer splitting on a newline or whitespace near the end of the chunk window."""
    if len(buffer) <= chunk_chars:
        return len(buffer)
    search_start = max(overlap_chars + 1, int(chunk_chars * 0.8))
    nl_pos = buffer.rfind("\n", search_start, chunk_chars)
    if nl_pos != -1:
        return nl_pos + 1
    ws_pos = buffer.rfind(" ", search_start, chunk_chars)
    if ws_pos != -1:
        return ws_pos + 1
    return chunk_chars


def _iter_stream_chunks(
    stream: TextIO,
    *,
    chunk_chars: int,
    overlap_chars: int,
) -> Iterator[str]:
    """Yield overlapping text chunks from ``stream`` without loading the whole document."""
    if chunk_chars <= 0:
        raise ValueError("chunk_chars must be positive.")
    if overlap_chars < 0 or overlap_chars >= chunk_chars:
        raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < chunk_chars.")

    buffer = ""
    for line in stream:
        buffer += line
        while len(buffer) >= chunk_chars:
            split_at = _find_split_point(buffer, chunk_chars, overlap_chars)
            chunk = buffer[:split_at].strip()
            if chunk:
                yield chunk
            keep_from = max(0, split_at - overlap_chars)
            if keep_from == 0:
                keep_from = split_at
            buffer = buffer[keep_from:]

    tail = buffer.strip()
    if tail:
        yield tail


class LoreRAGStore:
    """SQLite + FTS5 + optional vector RAG store for streaming character/world lore."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self._conn, self._has_sqlite_vec = _open_sqlite(self.db_path)
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS lore_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_name TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(source_name, chunk_index)
                );

                CREATE INDEX IF NOT EXISTS idx_lore_source
                    ON lore_chunks (source_name);

                CREATE VIRTUAL TABLE IF NOT EXISTS lore_fts USING fts5(
                    content,
                    source_name,
                    content='lore_chunks',
                    content_rowid='id'
                );

                CREATE TRIGGER IF NOT EXISTS lore_chunks_ai
                AFTER INSERT ON lore_chunks BEGIN
                    INSERT INTO lore_fts(rowid, content, source_name)
                    VALUES (new.id, new.content, new.source_name);
                END;

                CREATE TRIGGER IF NOT EXISTS lore_chunks_ad
                AFTER DELETE ON lore_chunks BEGIN
                    INSERT INTO lore_fts(lore_fts, rowid, content, source_name)
                    VALUES ('delete', old.id, old.content, old.source_name);
                END;

                CREATE TRIGGER IF NOT EXISTS lore_chunks_au
                AFTER UPDATE ON lore_chunks BEGIN
                    INSERT INTO lore_fts(lore_fts, rowid, content, source_name)
                    VALUES ('delete', old.id, old.content, old.source_name);
                    INSERT INTO lore_fts(rowid, content, source_name)
                    VALUES (new.id, new.content, new.source_name);
                END;

                CREATE TABLE IF NOT EXISTS lore_embeddings (
                    chunk_id INTEGER PRIMARY KEY,
                    dim INTEGER NOT NULL,
                    vec BLOB NOT NULL,
                    FOREIGN KEY(chunk_id) REFERENCES lore_chunks(id) ON DELETE CASCADE
                );
                """
            )
            self._conn.commit()

    @property
    def has_sqlite_vec(self) -> bool:
        return self._has_sqlite_vec

    def _insert_batch(
        self,
        source_name: str,
        batch: list[tuple[int, str]],
        created_at: str,
        embedder: Embedder | None,
    ) -> int:
        if not batch:
            return 0
        vectors = _embed_texts_safe(embedder, [text for _, text in batch])
        for idx, (chunk_index, text) in enumerate(batch):
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
            cursor = self._conn.execute(
                """
                INSERT INTO lore_chunks
                    (source_name, chunk_index, content, content_hash, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (source_name, chunk_index, text, digest, created_at),
            )
            if vectors is not None:
                vec = vectors[idx]
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO lore_embeddings (chunk_id, dim, vec)
                    VALUES (?, ?, ?)
                    """,
                    (int(cursor.lastrowid), len(vec), pack_vector(vec)),
                )
        return len(batch)

    def _ingest_stream(
        self,
        stream: TextIO,
        *,
        source_name: str,
        chunk_chars: int = 800,
        overlap_chars: int = 120,
        embedder: Embedder | None = None,
        batch_size: int = 64,
    ) -> int:
        clean_source = source_name.strip()
        if not clean_source:
            raise ValueError("source_name cannot be empty.")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        ts = _utc_now_iso()
        total = 0
        batch: list[tuple[int, str]] = []
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM lore_chunks WHERE source_name = ?", (clean_source,))
            for chunk_index, chunk_text in enumerate(
                _iter_stream_chunks(
                    stream,
                    chunk_chars=chunk_chars,
                    overlap_chars=overlap_chars,
                )
            ):
                batch.append((chunk_index, chunk_text))
                if len(batch) >= batch_size:
                    total += self._insert_batch(clean_source, batch, ts, embedder)
                    batch.clear()
            if batch:
                total += self._insert_batch(clean_source, batch, ts, embedder)
                batch.clear()
        return total

    def ingest_text_file(
        self,
        file_path: str | Path,
        *,
        source_name: str | None = None,
        chunk_chars: int = 800,
        overlap_chars: int = 120,
        embedder: Embedder | None = None,
        batch_size: int = 64,
        encoding: str = "utf-8",
    ) -> int:
        """Stream a text file line-by-line and replace chunks for ``source_name`` idempotently."""
        path = Path(file_path)
        name = source_name if source_name is not None else path.name
        with path.open("r", encoding=encoding, errors="replace") as handle:
            count = self._ingest_stream(
                handle,
                source_name=name,
                chunk_chars=chunk_chars,
                overlap_chars=overlap_chars,
                embedder=embedder,
                batch_size=batch_size,
            )
        logger.info("Ingested %d lore chunk(s) from %s", count, name)
        return count

    def ingest_text(
        self,
        text: str,
        *,
        source_name: str,
        chunk_chars: int = 800,
        overlap_chars: int = 120,
        embedder: Embedder | None = None,
        batch_size: int = 64,
    ) -> int:
        """Ingest in-memory lore text using the same streaming chunker."""
        return self._ingest_stream(
            io.StringIO(text),
            source_name=source_name,
            chunk_chars=chunk_chars,
            overlap_chars=overlap_chars,
            embedder=embedder,
            batch_size=batch_size,
        )

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        embedder: Embedder | None = None,
    ) -> list[LoreChunk]:
        """Hybrid search across lore chunks (FTS5 + CJK fallback + optional vectors)."""
        if top_k <= 0:
            return []
        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        fts_scores_raw: dict[int, float] = {}
        cjk_candidate_ids: set[int] = set()
        vec_scores: dict[int, float] = {}

        with self._lock:
            fts_query = build_fts_query(cleaned_query)
            if fts_query:
                try:
                    fts_rows = self._conn.execute(
                        """
                        SELECT rowid AS id, bm25(lore_fts) AS rank
                        FROM lore_fts
                        WHERE lore_fts MATCH ?
                        ORDER BY rank
                        LIMIT ?
                        """,
                        (fts_query, max(top_k * 8, 40)),
                    ).fetchall()
                    for row in fts_rows:
                        fts_scores_raw[int(row["id"])] = float(row["rank"])
                except sqlite3.OperationalError as exc:
                    logger.debug("FTS5 lore query skipped (%r): %s", fts_query, exc)

            cjk_terms = extract_cjk_terms(cleaned_query)
            if cjk_terms:
                like_clauses = " OR ".join(
                    "(content LIKE ? ESCAPE '\\' OR source_name LIKE ? ESCAPE '\\')"
                    for _ in cjk_terms
                )
                params: list[Any] = []
                for term in cjk_terms:
                    pat = f"%{_escape_like(term)}%"
                    params.extend((pat, pat))
                params.append(max(top_k * 10, 60))
                like_rows = self._conn.execute(
                    f"""
                    SELECT id FROM lore_chunks
                    WHERE {like_clauses}
                    ORDER BY id ASC
                    LIMIT ?
                    """,
                    params,
                ).fetchall()
                cjk_candidate_ids.update(int(row["id"]) for row in like_rows)

            if embedder is not None:
                emb_rows = self._conn.execute(
                    "SELECT chunk_id, dim, vec FROM lore_embeddings"
                ).fetchall()
                if emb_rows:
                    q_vecs = _embed_texts_safe(embedder, [cleaned_query])
                    if q_vecs is not None:
                        doc_blobs = [
                            (int(row["chunk_id"]), int(row["dim"]), bytes(row["vec"]))
                            for row in emb_rows
                        ]
                        vec_scores = batch_cosine_similarities(q_vecs[0], doc_blobs)

            candidate_ids = set(fts_scores_raw) | cjk_candidate_ids | set(vec_scores)
            if not candidate_ids:
                return []

            placeholders = ",".join("?" for _ in candidate_ids)
            rows = self._conn.execute(
                f"SELECT * FROM lore_chunks WHERE id IN ({placeholders})",
                list(candidate_ids),
            ).fetchall()

        fts_norm = _normalize_bm25(fts_scores_raw)
        has_vec = bool(vec_scores)
        scored: list[LoreChunk] = []
        for row in rows:
            cid = int(row["id"])
            lexical = fts_norm.get(cid, 0.0)
            cjk = compute_cjk_score(f"{row['content']} {row['source_name']}", cleaned_query)
            vec_sim = max(0.0, vec_scores.get(cid, 0.0)) if has_vec else 0.0

            if lexical <= 0.0 and cjk <= 0.0 and vec_sim <= 0.05:
                continue

            if has_vec:
                total = 0.40 * lexical + 0.20 * cjk + 0.40 * vec_sim
            else:
                total = 0.60 * lexical + 0.40 * cjk

            scored.append(
                LoreChunk(
                    id=cid,
                    source_name=str(row["source_name"]),
                    chunk_index=int(row["chunk_index"]),
                    content=str(row["content"]),
                    score=total,
                    created_at=str(row["created_at"]),
                )
            )

        scored.sort(key=lambda item: (item.score, -item.chunk_index, -item.id), reverse=True)
        return scored[:top_k]

    def list_sources(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT source_name, COUNT(*) AS chunk_count, MAX(created_at) AS updated_at
                FROM lore_chunks
                GROUP BY source_name
                ORDER BY source_name ASC
                """
            ).fetchall()
        return [
            {
                "source_name": str(row["source_name"]),
                "chunk_count": int(row["chunk_count"]),
                "updated_at": str(row["updated_at"]),
            }
            for row in rows
        ]

    def count_chunks(self, source_name: str | None = None) -> int:
        with self._lock:
            if source_name is not None:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS cnt FROM lore_chunks WHERE source_name = ?",
                    (source_name,),
                ).fetchone()
            else:
                row = self._conn.execute("SELECT COUNT(*) AS cnt FROM lore_chunks").fetchone()
        return int(row["cnt"]) if row else 0

    def delete_source(self, source_name: str) -> int:
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "DELETE FROM lore_chunks WHERE source_name = ?",
                (source_name,),
            )
            return cursor.rowcount

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error as exc:
                logger.debug("Error closing lore DB %s: %s", self.db_path.name, exc)

    def __enter__(self) -> LoreRAGStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
