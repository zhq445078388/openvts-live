"""SQLite stores for persistent short-term memory, long-term vaults, and viewer profiles."""

from __future__ import annotations

import array
import contextlib
import json
import logging
import math
import re
import sqlite3
import threading
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from openvts_live.memory.categories import normalize_memory_category
from openvts_live.storage.repository import _init_vault_schema, _validate_asset_id

try:
    import numpy as _np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional fallback when audio extras absent
    _np = None

try:
    import sqlite_vec as _sqlite_vec  # type: ignore[import-not-found]

    HAS_SQLITE_VEC = True
except ImportError:
    _sqlite_vec = None
    HAS_SQLITE_VEC = False

logger = logging.getLogger(__name__)

Embedder = Callable[[Sequence[str]], Sequence[Sequence[float]]]

_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
SEARCH_CONTENT_MAX_CHARS = 300
SEARCH_LIMIT_MAX = 30
SEARCH_CONTEXT_WINDOW_MAX = 5


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _parse_iso_ts(value: str) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt


def validate_memory_id(value: str, kind: str = "memory") -> str:
    """Validate an identifier so it cannot traverse directories or escape storage roots."""
    return _validate_asset_id(value, kind)


def _ensure_within(base_dir: Path, target_path: Path, kind: str) -> Path:
    base_resolved = base_dir.resolve()
    target_resolved = target_path.resolve()
    try:
        target_resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError(f"Unsafe {kind} path outside storage directory: {target_path!r}") from exc
    return target_resolved


def _open_sqlite(path: Path) -> tuple[sqlite3.Connection, bool]:
    """Open a WAL-mode SQLite connection and optionally load ``sqlite-vec``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA busy_timeout=5000;")

    vec_loaded = False
    if HAS_SQLITE_VEC and _sqlite_vec is not None:
        try:
            conn.enable_load_extension(True)
            _sqlite_vec.load(conn)
            vec_loaded = True
        except Exception as exc:  # pragma: no cover - depends on external extension
            logger.debug("sqlite-vec extension unavailable for %s: %s", path.name, exc)
        finally:
            with contextlib.suppress(Exception):
                conn.enable_load_extension(False)
    return conn, vec_loaded


def pack_vector(vec: Sequence[float]) -> bytes:
    """Serialize a float vector into compact little-endian float32 bytes."""
    if _np is not None:
        arr = _np.asarray(vec, dtype=_np.float32)
        return arr.tobytes()
    buf = array.array("f", (float(x) for x in vec))
    return buf.tobytes()


def unpack_vector(blob: bytes) -> list[float] | Any:
    """Deserialize float32 bytes into a NumPy array when available, else float list."""
    if _np is not None:
        return _np.frombuffer(blob, dtype=_np.float32)
    buf = array.array("f")
    buf.frombytes(blob)
    return list(buf)


def cosine_similarity(query_vec: Sequence[float] | Any, doc_vec: Sequence[float] | Any) -> float:
    """Compute safe cosine similarity in ``[-1.0, 1.0]`` with NumPy acceleration."""
    if _np is not None:
        q = _np.asarray(query_vec, dtype=_np.float32)
        d = _np.asarray(doc_vec, dtype=_np.float32)
        if q.ndim != 1 or d.ndim != 1 or q.size == 0 or q.size != d.size:
            return 0.0
        q_norm = float(_np.linalg.norm(q))
        d_norm = float(_np.linalg.norm(d))
        if q_norm == 0.0 or d_norm == 0.0:
            return 0.0
        return float(_np.dot(q, d) / (q_norm * d_norm))

    if len(query_vec) == 0 or len(query_vec) != len(doc_vec):
        return 0.0
    dot = sum(float(a) * float(b) for a, b in zip(query_vec, doc_vec, strict=True))
    q_norm = math.sqrt(sum(float(a) * float(a) for a in query_vec))
    d_norm = math.sqrt(sum(float(b) * float(b) for b in doc_vec))
    if q_norm == 0.0 or d_norm == 0.0:
        return 0.0
    return dot / (q_norm * d_norm)


def batch_cosine_similarities(
    query_vec: Sequence[float],
    doc_blobs: Sequence[tuple[int, int, bytes]],
) -> dict[int, float]:
    """Compute cosine similarities for ``(doc_id, dim, blob)`` rows against ``query_vec``."""
    if not doc_blobs:
        return {}

    target_dim = len(query_vec)
    if target_dim == 0:
        return {}

    if _np is not None:
        q = _np.asarray(query_vec, dtype=_np.float32)
        q_norm = float(_np.linalg.norm(q))
        if q_norm == 0.0:
            return {}
        q_unit = q / q_norm
        ids: list[int] = []
        vecs: list[Any] = []
        for doc_id, dim, blob in doc_blobs:
            if dim != target_dim or len(blob) != target_dim * 4:
                continue
            ids.append(doc_id)
            vecs.append(_np.frombuffer(blob, dtype=_np.float32))
        if not ids:
            return {}
        mat = _np.vstack(vecs)
        norms = _np.linalg.norm(mat, axis=1)
        valid = norms > 0.0
        scores = _np.zeros(len(ids), dtype=_np.float32)
        if _np.any(valid):
            scores[valid] = (mat[valid] @ q_unit) / norms[valid]
        return {doc_id: float(score) for doc_id, score in zip(ids, scores, strict=True)}

    result: dict[int, float] = {}
    for doc_id, dim, blob in doc_blobs:
        if dim != target_dim or len(blob) != target_dim * 4:
            continue
        result[doc_id] = cosine_similarity(query_vec, unpack_vector(blob))
    return result


def build_fts_query(query: str) -> str:
    """Build a punctuation-safe SQLite FTS5 MATCH expression from arbitrary user text."""
    tokens = _WORD_TOKEN_RE.findall(query)
    if not tokens:
        return ""
    seen: set[str] = set()
    escaped: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low in seen:
            continue
        seen.add(low)
        escaped.append(f'"{tok}"')
        if len(escaped) >= 24:
            break
    return " OR ".join(escaped)


def extract_cjk_terms(query: str) -> list[str]:
    """Extract CJK substrings and bigrams for fallback matching under ``unicode61``."""
    terms: list[str] = []
    seen: set[str] = set()

    def _add(term: str) -> None:
        if term and term not in seen:
            seen.add(term)
            terms.append(term)

    for run in _CJK_RUN_RE.findall(query):
        if len(run) <= 8:
            _add(run)
        if len(run) == 1:
            _add(run)
        else:
            for idx in range(len(run) - 1):
                _add(run[idx : idx + 2])
    return terms[:32]


def compute_cjk_score(text: str, query: str) -> float:
    """Compute a normalized ``[0.0, 1.0]`` substring and bigram match score for CJK text."""
    if not text or not query:
        return 0.0
    runs = _CJK_RUN_RE.findall(query)
    if not runs:
        return 0.0

    bigrams: list[str] = []
    full_hit = False
    for run in runs:
        if run in text:
            full_hit = True
        if len(run) == 1:
            bigrams.append(run)
        else:
            bigrams.extend(run[idx : idx + 2] for idx in range(len(run) - 1))

    if not bigrams:
        return 1.0 if full_hit else 0.0
    unique_bigrams = list(dict.fromkeys(bigrams))
    hits = sum(1 for term in unique_bigrams if term in text)
    ratio = hits / len(unique_bigrams)
    if full_hit:
        return min(1.0, 0.5 + 0.5 * ratio)
    return ratio


def _compute_recency_boost(iso_timestamp: str, now: datetime) -> float:
    dt = _parse_iso_ts(iso_timestamp)
    if dt is None:
        return 0.0
    age_days = max(0.0, (now - dt).total_seconds() / 86400.0)
    return 1.0 / (1.0 + age_days / 7.0)


def _normalize_bm25(raw_scores: dict[int, float]) -> dict[int, float]:
    """Normalize SQLite FTS5 ``bm25()`` values (more negative = better) to ``(0, 1]``."""
    if not raw_scores:
        return {}
    positives = {doc_id: max(0.0, -val) for doc_id, val in raw_scores.items()}
    peak = max(positives.values(), default=0.0)
    if peak <= 0.0:
        return {doc_id: 0.5 for doc_id in positives}
    return {doc_id: val / peak for doc_id, val in positives.items()}


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _truncate_search_content(content: str, max_chars: int = SEARCH_CONTENT_MAX_CHARS) -> str:
    if len(content) <= max_chars:
        return content
    if max_chars <= 1:
        return content[:max_chars]
    return content[: max_chars - 1].rstrip() + "…"


def _merge_unique_tags(existing: Sequence[str], new_items: Sequence[str] | None) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for item in [*existing, *(new_items or ())]:
        cleaned = str(item).strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            merged.append(cleaned)
    return merged


def _safe_json_list(raw: Any) -> list[str]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return []
    if not isinstance(parsed, list):
        return []
    return [str(item) for item in parsed if str(item).strip()]


def _safe_json_dict(raw: Any) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _validate_importance(raw: Any) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError("importance must be an integer between 1 and 5.")
    if not 1 <= raw <= 5:
        raise ValueError(f"importance must be between 1 and 5 (got {raw}).")
    return raw


def _normalize_source_note(raw: Any) -> str:
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise ValueError("source_note must be a string when provided.")
    return raw.strip()


def _embed_texts_safe(embedder: Embedder | None, texts: Sequence[str]) -> list[list[float]] | None:
    if embedder is None or not texts:
        return None
    try:
        raw = embedder(list(texts))
        vectors = [[float(x) for x in vec] for vec in raw]
    except Exception as exc:
        logger.warning("Embedder failed for %d text(s): %s", len(texts), exc)
        return None
    if len(vectors) != len(texts):
        logger.warning(
            "Embedder returned %d vector(s) for %d text(s); ignoring embeddings",
            len(vectors),
            len(texts),
        )
        return None
    return vectors


@dataclass(slots=True)
class ShortTermEntry:
    """One timestamped dialogue or event row on a preset's persistent short-term board."""

    id: str
    preset_id: str
    role: str
    speaker: str
    platform: str
    user_id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    consolidated: bool = False
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "preset_id": self.preset_id,
            "role": self.role,
            "speaker": self.speaker,
            "platform": self.platform,
            "user_id": self.user_id,
            "content": self.content,
            "metadata": dict(self.metadata),
            "consolidated": self.consolidated,
            "created_at": self.created_at,
        }


@dataclass(slots=True)
class LongTermMemoryRecord:
    """One committed fact inside a shared SQLite long-term memory vault."""

    id: int
    content: str
    category: str
    importance: int
    created_at: str
    last_accessed: str
    access_count: int
    source_note: str = ""
    score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "category": self.category,
            "importance": self.importance,
            "source_note": self.source_note,
            "created_at": self.created_at,
            "last_accessed": self.last_accessed,
            "access_count": self.access_count,
            "score": round(self.score, 6),
        }


@dataclass(slots=True)
class ViewerProfile:
    """Persistent viewer interaction profile stored inside a long-term vault."""

    platform: str
    user_id: str
    nickname: str = ""
    interaction_count: int = 0
    gift_tags: list[str] = field(default_factory=list)
    preferences: list[str] = field(default_factory=list)
    notes: str = ""
    last_seen: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "platform": self.platform,
            "user_id": self.user_id,
            "nickname": self.nickname,
            "interaction_count": self.interaction_count,
            "gift_tags": list(self.gift_tags),
            "preferences": list(self.preferences),
            "notes": self.notes,
            "last_seen": self.last_seen,
        }


class ShortTermMemoryStore:
    """Preset-scoped persistent SQLite short-term memory board (survives restarts/resets)."""

    def __init__(self, short_term_dir: str | Path) -> None:
        self.short_term_dir = Path(short_term_dir)
        self.short_term_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conns: dict[str, sqlite3.Connection] = {}

    def _db_path_for(self, preset_id: str) -> Path:
        safe_id = validate_memory_id(preset_id, "preset")
        candidate = self.short_term_dir / f"{safe_id}.db"
        return _ensure_within(self.short_term_dir, candidate, "preset")

    def _get_conn(self, preset_id: str) -> tuple[str, sqlite3.Connection]:
        safe_id = validate_memory_id(preset_id, "preset")
        with self._lock:
            existing = self._conns.get(safe_id)
            if existing is not None:
                return safe_id, existing
            db_path = self._db_path_for(safe_id)
            conn, _ = _open_sqlite(db_path)
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS short_term_entries (
                    id TEXT PRIMARY KEY,
                    preset_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    speaker TEXT NOT NULL DEFAULT '',
                    platform TEXT NOT NULL DEFAULT '',
                    user_id TEXT NOT NULL DEFAULT '',
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    consolidated INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_short_term_pending
                    ON short_term_entries (consolidated, created_at);
                """
            )
            conn.commit()
            self._conns[safe_id] = conn
            return safe_id, conn

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> ShortTermEntry:
        return ShortTermEntry(
            id=str(row["id"]),
            preset_id=str(row["preset_id"]),
            role=str(row["role"]),
            speaker=str(row["speaker"]),
            platform=str(row["platform"]),
            user_id=str(row["user_id"]),
            content=str(row["content"]),
            metadata=_safe_json_dict(row["metadata_json"]),
            consolidated=bool(row["consolidated"]),
            created_at=str(row["created_at"]),
        )

    def append_entry(
        self,
        preset_id: str,
        *,
        role: str,
        content: str,
        speaker: str = "",
        platform: str = "",
        user_id: str = "",
        metadata: dict[str, Any] | None = None,
        entry_id: str | None = None,
        created_at: str | None = None,
    ) -> ShortTermEntry:
        """Append one dialogue/event entry atomically to the preset's short-term board."""
        safe_id, conn = self._get_conn(preset_id)
        eid = entry_id or uuid.uuid4().hex
        ts = created_at or _utc_now_iso()
        meta = dict(metadata) if metadata else {}
        meta_json = json.dumps(meta, ensure_ascii=False)
        with self._lock, conn:
            conn.execute(
                """
                INSERT INTO short_term_entries
                    (id, preset_id, role, speaker, platform, user_id, content,
                     metadata_json, consolidated, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (eid, safe_id, role, speaker, platform, user_id, content, meta_json, ts),
            )
        return ShortTermEntry(
            id=eid,
            preset_id=safe_id,
            role=role,
            speaker=speaker,
            platform=platform,
            user_id=user_id,
            content=content,
            metadata=meta,
            consolidated=False,
            created_at=ts,
        )

    def list_recent(
        self,
        preset_id: str,
        limit: int = 20,
        *,
        include_consolidated: bool = True,
    ) -> list[ShortTermEntry]:
        """Return recent entries ordered oldest -> newest."""
        if limit <= 0:
            return []
        _, conn = self._get_conn(preset_id)
        with self._lock:
            if include_consolidated:
                rows = conn.execute(
                    """
                    SELECT * FROM short_term_entries
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM short_term_entries
                    WHERE consolidated = 0
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [self._row_to_entry(row) for row in reversed(rows)]

    def search_entries(
        self,
        preset_id: str,
        *,
        query: str | None = None,
        speaker: str | None = None,
        user_id: str | None = None,
        platform: str | None = None,
        limit: int = 10,
        context_window: int = 2,
    ) -> list[dict[str, Any]]:
        """Search a preset's short-term history purely locally with optional context turns.

        Matching is case-insensitive/CJK substring on content, substring on speaker,
        and exact on user_id/platform. When context_window > 0, up to that many
        chronologically adjacent rows are included around each match and flagged
        with is_match False. Results are chronological, deduplicated, and capped.
        """
        safe_id, conn = self._get_conn(preset_id)
        bounded_limit = max(1, min(SEARCH_LIMIT_MAX, int(limit)))
        bounded_window = max(0, min(SEARCH_CONTEXT_WINDOW_MAX, int(context_window)))

        clauses: list[str] = ["preset_id = ?"]
        params: list[Any] = [safe_id]
        if query is not None and query.strip():
            clauses.append("content LIKE ? ESCAPE '\\'")
            params.append(f"%{_escape_like(query.strip())}%")
        if speaker is not None and speaker.strip():
            clauses.append("speaker LIKE ? ESCAPE '\\'")
            params.append(f"%{_escape_like(speaker.strip())}%")
        if user_id is not None and user_id.strip():
            clauses.append("user_id = ?")
            params.append(user_id.strip())
        if platform is not None and platform.strip():
            clauses.append("platform = ?")
            params.append(platform.strip())
        where_sql = " AND ".join(clauses)

        with self._lock:
            matched_rows = conn.execute(
                f"SELECT rowid AS _rowid, * FROM short_term_entries WHERE {where_sql} "
                "ORDER BY rowid DESC LIMIT ?",
                (*params, bounded_limit),
            ).fetchall()
            if not matched_rows:
                return []
            match_ids = [int(row["_rowid"]) for row in matched_rows]
            match_id_set = set(match_ids)
            if bounded_window > 0:
                range_clause = " OR ".join("(rowid BETWEEN ? AND ?)" for _ in match_ids)
                range_params: list[Any] = []
                for rid in match_ids:
                    range_params.extend((rid - bounded_window, rid + bounded_window))
                rows = conn.execute(
                    f"SELECT rowid AS _rowid, * FROM short_term_entries "
                    f"WHERE preset_id = ? AND ({range_clause}) ORDER BY rowid ASC",
                    (safe_id, *range_params),
                ).fetchall()
            else:
                placeholders = ",".join("?" for _ in match_ids)
                rows = conn.execute(
                    f"SELECT rowid AS _rowid, * FROM short_term_entries "
                    f"WHERE preset_id = ? AND rowid IN ({placeholders}) ORDER BY rowid ASC",
                    (safe_id, *match_ids),
                ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            row_id = int(row["_rowid"])
            payload = self._row_to_entry(row).to_dict()
            payload["content"] = _truncate_search_content(payload["content"])
            payload["is_match"] = row_id in match_id_set
            results.append(payload)
        return results

    def get_pending(self, preset_id: str, limit: int = 50) -> list[ShortTermEntry]:
        """Return unconsolidated entries ordered oldest -> newest."""
        if limit <= 0:
            return []
        _, conn = self._get_conn(preset_id)
        with self._lock:
            rows = conn.execute(
                """
                SELECT * FROM short_term_entries
                WHERE consolidated = 0
                ORDER BY created_at ASC, rowid ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [self._row_to_entry(row) for row in rows]

    def count_pending(self, preset_id: str) -> int:
        """Return the total number of unconsolidated short-term entries."""
        _, conn = self._get_conn(preset_id)
        with self._lock:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM short_term_entries WHERE consolidated = 0"
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def pending_bytes(self, preset_id: str) -> int:
        """Return total UTF-8 byte size of unconsolidated text (speaker + content)."""
        _, conn = self._get_conn(preset_id)
        with self._lock:
            row = conn.execute(
                """
                SELECT COALESCE(
                    SUM(LENGTH(CAST(content AS BLOB)) + LENGTH(CAST(speaker AS BLOB))),
                    0
                ) AS total_bytes
                FROM short_term_entries
                WHERE consolidated = 0
                """
            ).fetchone()
        return int(row["total_bytes"]) if row else 0

    def get_pending_up_to_bytes(
        self,
        preset_id: str,
        max_bytes: int,
        *,
        hard_row_cap: int = 2000,
    ) -> list[ShortTermEntry]:
        """Return oldest pending entries until cumulative UTF-8 text reaches ``max_bytes``."""
        if max_bytes <= 0 or hard_row_cap <= 0:
            return []
        _, conn = self._get_conn(preset_id)
        with self._lock:
            rows = conn.execute(
                """
                SELECT * FROM short_term_entries
                WHERE consolidated = 0
                ORDER BY created_at ASC, rowid ASC
                LIMIT ?
                """,
                (hard_row_cap,),
            ).fetchall()
        selected: list[ShortTermEntry] = []
        accumulated = 0
        for row in rows:
            entry = self._row_to_entry(row)
            entry_bytes = len(entry.content.encode("utf-8")) + len(entry.speaker.encode("utf-8"))
            if selected and accumulated + entry_bytes > max_bytes:
                break
            selected.append(entry)
            accumulated += entry_bytes
            if accumulated >= max_bytes:
                break
        return selected

    def mark_consolidated(self, preset_id: str, entry_ids: Sequence[str]) -> int:
        """Mark the given entry IDs as consolidated; returns count newly updated."""
        cleaned = [str(eid) for eid in entry_ids if str(eid)]
        if not cleaned:
            return 0
        _, conn = self._get_conn(preset_id)
        updated = 0
        with self._lock, conn:
            for start in range(0, len(cleaned), 200):
                chunk = cleaned[start : start + 200]
                placeholders = ",".join("?" for _ in chunk)
                cursor = conn.execute(
                    f"""
                    UPDATE short_term_entries
                    SET consolidated = 1
                    WHERE consolidated = 0 AND id IN ({placeholders})
                    """,
                    chunk,
                )
                updated += cursor.rowcount
        return updated

    def update_pending_entry(
        self,
        preset_id: str,
        entry_id: str,
        *,
        content: str,
        metadata_updates: dict[str, Any] | None = None,
    ) -> bool:
        """Rewrite a not-yet-consolidated entry's content (e.g. a reply cut off mid-speech).

        Already-consolidated entries are left untouched so long-term facts never diverge
        from what was distilled. Returns ``True`` when a row was updated.
        """
        if not entry_id:
            return False
        _, conn = self._get_conn(preset_id)
        with self._lock, conn:
            row = conn.execute(
                "SELECT metadata_json FROM short_term_entries WHERE id = ? AND consolidated = 0",
                (entry_id,),
            ).fetchone()
            if row is None:
                return False
            meta = _safe_json_dict(row["metadata_json"])
            if metadata_updates:
                meta.update(metadata_updates)
            cursor = conn.execute(
                """
                UPDATE short_term_entries
                SET content = ?, metadata_json = ?
                WHERE id = ? AND consolidated = 0
                """,
                (content, json.dumps(meta, ensure_ascii=False), entry_id),
            )
            return cursor.rowcount > 0

    def close(self) -> None:
        """Close all open preset SQLite connections."""
        with self._lock:
            for conn in self._conns.values():
                try:
                    conn.close()
                except sqlite3.Error as exc:
                    logger.debug("Error closing short-term DB: %s", exc)
            self._conns.clear()

    def __enter__(self) -> ShortTermMemoryStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class LongTermVaultStore:
    """Shared SQLite long-term memory vault compatible with ``AssetRepository``."""

    def __init__(self, db_path: str | Path, *, description: str = "") -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self._conn, self._has_sqlite_vec = _open_sqlite(self.db_path)
        with self._lock:
            _init_vault_schema(self._conn, description=description)
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_embeddings (
                    memory_id INTEGER PRIMARY KEY,
                    dim INTEGER NOT NULL,
                    vec BLOB NOT NULL,
                    FOREIGN KEY(memory_id) REFERENCES long_term_memories(id) ON DELETE CASCADE
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS consolidation_batches (
                    batch_key TEXT PRIMARY KEY,
                    applied_at TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    @property
    def has_sqlite_vec(self) -> bool:
        return self._has_sqlite_vec

    @staticmethod
    def _row_to_memory(row: sqlite3.Row, score: float = 0.0) -> LongTermMemoryRecord:
        return LongTermMemoryRecord(
            id=int(row["id"]),
            content=str(row["content"]),
            category=str(row["category"]),
            importance=int(row["importance"]),
            source_note=str(row["source_note"]),
            created_at=str(row["created_at"]),
            last_accessed=str(row["last_accessed"]),
            access_count=int(row["access_count"]),
            score=score,
        )

    @staticmethod
    def _row_to_viewer(row: sqlite3.Row) -> ViewerProfile:
        return ViewerProfile(
            platform=str(row["platform"]),
            user_id=str(row["user_id"]),
            nickname=str(row["nickname"]),
            interaction_count=int(row["interaction_count"]),
            gift_tags=_safe_json_list(row["gift_tags"]),
            preferences=_safe_json_list(row["preferences"]),
            notes=str(row["notes"]),
            last_seen=str(row["last_seen"]),
        )

    def add_memory(
        self,
        content: str,
        *,
        category: str = "fact",
        importance: int = 3,
        source_note: str = "",
        embedder: Embedder | None = None,
        created_at: str | None = None,
    ) -> LongTermMemoryRecord:
        """Persist one long-term memory record and optional embedding vector."""
        records = self.add_memories(
            [
                {
                    "content": content,
                    "category": category,
                    "importance": importance,
                    "source_note": source_note,
                    "created_at": created_at,
                }
            ],
            embedder=embedder,
        )
        return records[0]

    def add_memories(
        self,
        items: Sequence[dict[str, Any]],
        *,
        embedder: Embedder | None = None,
    ) -> list[LongTermMemoryRecord]:
        """Atomically insert multiple long-term memories with batched embeddings."""
        prepared: list[tuple[str, str, int, str, str]] = []
        for item in items:
            content = str(item.get("content", "")).strip()
            if not content:
                continue
            raw_category = str(item.get("category") or "").strip() or "fact"
            category = normalize_memory_category(raw_category)
            importance = _validate_importance(item.get("importance", 3))
            source_note = _normalize_source_note(item.get("source_note"))
            ts = str(item.get("created_at") or _utc_now_iso())
            prepared.append((content, category, importance, source_note, ts))

        if not prepared:
            return []

        vectors = _embed_texts_safe(embedder, [row[0] for row in prepared])
        records: list[LongTermMemoryRecord] = []
        with self._lock, self._conn:
            for idx, (content, category, importance, source_note, ts) in enumerate(prepared):
                cursor = self._conn.execute(
                    """
                    INSERT INTO long_term_memories
                        (content, category, importance, source_note, created_at,
                         last_accessed, access_count)
                    VALUES (?, ?, ?, ?, ?, ?, 0)
                    """,
                    (content, category, importance, source_note, ts, ts),
                )
                memory_id = int(cursor.lastrowid)
                if vectors is not None:
                    vec = vectors[idx]
                    self._conn.execute(
                        """
                        INSERT OR REPLACE INTO memory_embeddings (memory_id, dim, vec)
                        VALUES (?, ?, ?)
                        """,
                        (memory_id, len(vec), pack_vector(vec)),
                    )
                records.append(
                    LongTermMemoryRecord(
                        id=memory_id,
                        content=content,
                        category=category,
                        importance=importance,
                        source_note=source_note,
                        created_at=ts,
                        last_accessed=ts,
                        access_count=0,
                    )
                )
        return records

    def _upsert_viewer_in_conn(
        self,
        platform: str,
        user_id: str,
        *,
        nickname: str = "",
        gift_tags: Sequence[str] | None = None,
        preferences: Sequence[str] | None = None,
        notes: str | None = None,
        increment_count: bool = True,
        last_seen: str | None = None,
    ) -> ViewerProfile:
        """Execute viewer profile upsert assuming caller holds ``self._lock`` and transaction."""
        plat = platform.strip()
        uid = user_id.strip()
        if not plat or not uid:
            raise ValueError("Both platform and user_id are required for viewer profiles.")
        ts = last_seen or _utc_now_iso()
        existing = self._conn.execute(
            """
            SELECT * FROM viewer_profiles
            WHERE platform = ? AND user_id = ?
            """,
            (plat, uid),
        ).fetchone()
        if existing is None:
            merged_gifts = _merge_unique_tags([], gift_tags)
            merged_prefs = _merge_unique_tags([], preferences)
            count = 1 if increment_count else 0
            final_nick = nickname.strip()
            final_notes = notes.strip() if notes is not None else ""
            self._conn.execute(
                """
                INSERT INTO viewer_profiles
                    (platform, user_id, nickname, interaction_count,
                     gift_tags, preferences, notes, last_seen)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    plat,
                    uid,
                    final_nick,
                    count,
                    json.dumps(merged_gifts, ensure_ascii=False),
                    json.dumps(merged_prefs, ensure_ascii=False),
                    final_notes,
                    ts,
                ),
            )
        else:
            merged_gifts = _merge_unique_tags(_safe_json_list(existing["gift_tags"]), gift_tags)
            merged_prefs = _merge_unique_tags(
                _safe_json_list(existing["preferences"]),
                preferences,
            )
            count = int(existing["interaction_count"]) + (1 if increment_count else 0)
            final_nick = nickname.strip() or str(existing["nickname"])
            final_notes = str(existing["notes"]) if notes is None else notes.strip()
            self._conn.execute(
                """
                UPDATE viewer_profiles
                SET nickname = ?,
                    interaction_count = ?,
                    gift_tags = ?,
                    preferences = ?,
                    notes = ?,
                    last_seen = ?
                WHERE platform = ? AND user_id = ?
                """,
                (
                    final_nick,
                    count,
                    json.dumps(merged_gifts, ensure_ascii=False),
                    json.dumps(merged_prefs, ensure_ascii=False),
                    final_notes,
                    ts,
                    plat,
                    uid,
                ),
            )
        return ViewerProfile(
            platform=plat,
            user_id=uid,
            nickname=final_nick,
            interaction_count=count,
            gift_tags=merged_gifts,
            preferences=merged_prefs,
            notes=final_notes,
            last_seen=ts,
        )

    def apply_consolidation_batch(
        self,
        batch_key: str | None,
        facts: Sequence[dict[str, Any]],
        viewer_updates: Sequence[dict[str, Any]],
        *,
        embedder: Embedder | None = None,
    ) -> tuple[list[LongTermMemoryRecord], int, bool]:
        """Atomically commit facts and viewer updates with optional idempotency key.

        Returns ``(committed_records, viewer_updates_applied, already_applied)``.
        When ``batch_key`` was already committed, no facts or viewer updates are re-applied.
        """
        prepared: list[tuple[str, str, int, str, str]] = []
        for item in facts:
            if not isinstance(item, dict):
                raise ValueError(
                    f"Each fact entry must be a dict, got {type(item).__name__}"
                )
            content = str(item.get("content", "")).strip()
            if not content:
                continue
            raw_category = str(item.get("category") or "").strip() or "fact"
            category = normalize_memory_category(raw_category)
            importance = _validate_importance(item.get("importance", 3))
            source_note = _normalize_source_note(item.get("source_note"))
            ts = str(item.get("created_at") or _utc_now_iso())
            prepared.append((content, category, importance, source_note, ts))

        vectors = _embed_texts_safe(embedder, [row[0] for row in prepared]) if prepared else None
        records: list[LongTermMemoryRecord] = []
        updated_viewers = 0

        with self._lock, self._conn:
            if batch_key:
                seen = self._conn.execute(
                    "SELECT 1 FROM consolidation_batches WHERE batch_key = ?",
                    (batch_key,),
                ).fetchone()
                if seen is not None:
                    return [], 0, True

            for idx, (content, category, importance, source_note, ts) in enumerate(prepared):
                cursor = self._conn.execute(
                    """
                    INSERT INTO long_term_memories
                        (content, category, importance, source_note, created_at,
                         last_accessed, access_count)
                    VALUES (?, ?, ?, ?, ?, ?, 0)
                    """,
                    (content, category, importance, source_note, ts, ts),
                )
                memory_id = int(cursor.lastrowid)
                if vectors is not None:
                    vec = vectors[idx]
                    self._conn.execute(
                        """
                        INSERT OR REPLACE INTO memory_embeddings (memory_id, dim, vec)
                        VALUES (?, ?, ?)
                        """,
                        (memory_id, len(vec), pack_vector(vec)),
                    )
                records.append(
                    LongTermMemoryRecord(
                        id=memory_id,
                        content=content,
                        category=category,
                        importance=importance,
                        source_note=source_note,
                        created_at=ts,
                        last_accessed=ts,
                        access_count=0,
                    )
                )

            for update in viewer_updates:
                if not isinstance(update, dict):
                    raise ValueError(
                        f"Each viewer update entry must be a dict, got {type(update).__name__}"
                    )
                platform = str(update.get("platform", "")).strip()
                user_id = str(update.get("user_id", "")).strip()
                if not platform or not user_id:
                    continue
                gifts_raw = update.get("gift_tags")
                prefs_raw = update.get("preferences")
                gift_tags = [str(x) for x in gifts_raw] if isinstance(gifts_raw, list) else None
                preferences = (
                    [str(x) for x in prefs_raw] if isinstance(prefs_raw, list) else None
                )
                notes_raw = update.get("notes")
                notes = str(notes_raw).strip() or None if notes_raw is not None else None
                self._upsert_viewer_in_conn(
                    platform,
                    user_id,
                    nickname=str(update.get("nickname", "") or ""),
                    gift_tags=gift_tags,
                    preferences=preferences,
                    notes=notes,
                    increment_count=bool(update.get("increment_count", False)),
                )
                updated_viewers += 1

            if batch_key:
                self._conn.execute(
                    "INSERT INTO consolidation_batches (batch_key, applied_at) VALUES (?, ?)",
                    (batch_key, _utc_now_iso()),
                )

        return records, updated_viewers, False

    def get_memory(self, memory_id: int) -> LongTermMemoryRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM long_term_memories WHERE id = ?",
                (memory_id,),
            ).fetchone()
        return self._row_to_memory(row) if row is not None else None

    def list_memories(self, limit: int = 100) -> list[LongTermMemoryRecord]:
        if limit <= 0:
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM long_term_memories
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [self._row_to_memory(row) for row in rows]

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        embedder: Embedder | None = None,
        update_access: bool = True,
    ) -> list[LongTermMemoryRecord]:
        """Hybrid search combining FTS5 BM25, CJK fallback, cosine vectors, and recency."""
        if top_k <= 0:
            return []

        cleaned_query = query.strip()
        if not cleaned_query:
            return self.list_memories(limit=top_k)

        now = datetime.now(UTC)
        fts_scores_raw: dict[int, float] = {}
        cjk_candidate_ids: set[int] = set()
        vec_scores: dict[int, float] = {}

        with self._lock:
            fts_query = build_fts_query(cleaned_query)
            if fts_query:
                try:
                    fts_rows = self._conn.execute(
                        """
                        SELECT rowid AS id, bm25(memories_fts) AS rank
                        FROM memories_fts
                        WHERE memories_fts MATCH ?
                        ORDER BY rank
                        LIMIT ?
                        """,
                        (fts_query, max(top_k * 8, 40)),
                    ).fetchall()
                    for row in fts_rows:
                        fts_scores_raw[int(row["id"])] = float(row["rank"])
                except sqlite3.OperationalError as exc:
                    logger.debug("FTS5 memory query skipped (%r): %s", fts_query, exc)

            cjk_terms = extract_cjk_terms(cleaned_query)
            if cjk_terms:
                like_clauses = " OR ".join(
                    "(content LIKE ? ESCAPE '\\' OR category LIKE ? ESCAPE '\\')"
                    for _ in cjk_terms
                )
                params: list[Any] = []
                for term in cjk_terms:
                    pat = f"%{_escape_like(term)}%"
                    params.extend((pat, pat))
                params.append(max(top_k * 10, 60))
                like_rows = self._conn.execute(
                    f"""
                    SELECT id FROM long_term_memories
                    WHERE {like_clauses}
                    ORDER BY importance DESC, last_accessed DESC
                    LIMIT ?
                    """,
                    params,
                ).fetchall()
                cjk_candidate_ids.update(int(row["id"]) for row in like_rows)

            if embedder is not None:
                emb_rows = self._conn.execute(
                    "SELECT memory_id, dim, vec FROM memory_embeddings"
                ).fetchall()
                if emb_rows:
                    q_vecs = _embed_texts_safe(embedder, [cleaned_query])
                    if q_vecs is not None:
                        doc_blobs = [
                            (int(row["memory_id"]), int(row["dim"]), bytes(row["vec"]))
                            for row in emb_rows
                        ]
                        vec_scores = batch_cosine_similarities(q_vecs[0], doc_blobs)

            candidate_ids = set(fts_scores_raw) | cjk_candidate_ids | set(vec_scores)
            if not candidate_ids:
                return []

            placeholders = ",".join("?" for _ in candidate_ids)
            rows = self._conn.execute(
                f"SELECT * FROM long_term_memories WHERE id IN ({placeholders})",
                list(candidate_ids),
            ).fetchall()

        fts_norm = _normalize_bm25(fts_scores_raw)
        has_vec = bool(vec_scores)
        scored: list[LongTermMemoryRecord] = []
        for row in rows:
            mid = int(row["id"])
            lexical = fts_norm.get(mid, 0.0)
            cjk = compute_cjk_score(f"{row['content']} {row['category']}", cleaned_query)
            vec_sim = max(0.0, vec_scores.get(mid, 0.0)) if has_vec else 0.0

            if lexical <= 0.0 and cjk <= 0.0 and vec_sim <= 0.05:
                continue

            importance_norm = (int(row["importance"]) - 1) / 4.0
            recency = _compute_recency_boost(str(row["last_accessed"]), now)
            if has_vec:
                total = (
                    0.35 * lexical
                    + 0.15 * cjk
                    + 0.35 * vec_sim
                    + 0.08 * importance_norm
                    + 0.07 * recency
                )
            else:
                total = (
                    0.55 * lexical
                    + 0.25 * cjk
                    + 0.12 * importance_norm
                    + 0.08 * recency
                )
            scored.append(self._row_to_memory(row, score=total))

        scored.sort(key=lambda item: (item.score, item.importance, item.id), reverse=True)
        hits = scored[:top_k]

        if update_access and hits:
            ts = now.isoformat()
            hit_ids = [hit.id for hit in hits]
            placeholders = ",".join("?" for _ in hit_ids)
            with self._lock, self._conn:
                self._conn.execute(
                    f"""
                    UPDATE long_term_memories
                    SET last_accessed = ?, access_count = access_count + 1
                    WHERE id IN ({placeholders})
                    """,
                    [ts, *hit_ids],
                )
            for hit in hits:
                hit.last_accessed = ts
                hit.access_count += 1

        return hits

    # ------------------------------------------------------------------
    # Viewer profile CRUD
    # ------------------------------------------------------------------
    def upsert_viewer_interaction(
        self,
        platform: str,
        user_id: str,
        *,
        nickname: str = "",
        gift_tags: Sequence[str] | None = None,
        preferences: Sequence[str] | None = None,
        notes: str | None = None,
        increment_count: bool = True,
        last_seen: str | None = None,
    ) -> ViewerProfile:
        """Create or update a viewer profile atomically."""
        plat = platform.strip()
        uid = user_id.strip()
        if not plat or not uid:
            raise ValueError("Both platform and user_id are required for viewer profiles.")
        ts = last_seen or _utc_now_iso()

        with self._lock, self._conn:
            existing = self._conn.execute(
                """
                SELECT * FROM viewer_profiles
                WHERE platform = ? AND user_id = ?
                """,
                (plat, uid),
            ).fetchone()
            if existing is None:
                merged_gifts = _merge_unique_tags([], gift_tags)
                merged_prefs = _merge_unique_tags([], preferences)
                count = 1 if increment_count else 0
                final_nick = nickname.strip()
                final_notes = notes.strip() if notes is not None else ""
                self._conn.execute(
                    """
                    INSERT INTO viewer_profiles
                        (platform, user_id, nickname, interaction_count,
                         gift_tags, preferences, notes, last_seen)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        plat,
                        uid,
                        final_nick,
                        count,
                        json.dumps(merged_gifts, ensure_ascii=False),
                        json.dumps(merged_prefs, ensure_ascii=False),
                        final_notes,
                        ts,
                    ),
                )
            else:
                merged_gifts = _merge_unique_tags(_safe_json_list(existing["gift_tags"]), gift_tags)
                merged_prefs = _merge_unique_tags(
                    _safe_json_list(existing["preferences"]),
                    preferences,
                )
                count = int(existing["interaction_count"]) + (1 if increment_count else 0)
                final_nick = nickname.strip() or str(existing["nickname"])
                final_notes = str(existing["notes"]) if notes is None else notes.strip()
                self._conn.execute(
                    """
                    UPDATE viewer_profiles
                    SET nickname = ?,
                        interaction_count = ?,
                        gift_tags = ?,
                        preferences = ?,
                        notes = ?,
                        last_seen = ?
                    WHERE platform = ? AND user_id = ?
                    """,
                    (
                        final_nick,
                        count,
                        json.dumps(merged_gifts, ensure_ascii=False),
                        json.dumps(merged_prefs, ensure_ascii=False),
                        final_notes,
                        ts,
                        plat,
                        uid,
                    ),
                )

        return ViewerProfile(
            platform=plat,
            user_id=uid,
            nickname=final_nick,
            interaction_count=count,
            gift_tags=merged_gifts,
            preferences=merged_prefs,
            notes=final_notes,
            last_seen=ts,
        )

    def get_viewer_profile(self, platform: str, user_id: str) -> ViewerProfile | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM viewer_profiles
                WHERE platform = ? AND user_id = ?
                """,
                (platform.strip(), user_id.strip()),
            ).fetchone()
        return self._row_to_viewer(row) if row is not None else None

    def list_viewers(
        self,
        platform: str | None = None,
        limit: int = 100,
    ) -> list[ViewerProfile]:
        if limit <= 0:
            return []
        with self._lock:
            if platform:
                rows = self._conn.execute(
                    """
                    SELECT * FROM viewer_profiles
                    WHERE platform = ?
                    ORDER BY interaction_count DESC, last_seen DESC
                    LIMIT ?
                    """,
                    (platform.strip(), limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM viewer_profiles
                    ORDER BY interaction_count DESC, last_seen DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [self._row_to_viewer(row) for row in rows]

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error as exc:
                logger.debug("Error closing long-term vault DB %s: %s", self.db_path.name, exc)

    def __enter__(self) -> LongTermVaultStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
