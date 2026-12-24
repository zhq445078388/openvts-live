"""Persistent short-term memory, long-term SQLite vaults, consolidation, and Lore RAG."""

from openvts_live.memory.categories import (
    MEMORY_CATEGORIES,
    memory_category_color,
    memory_category_label,
    normalize_memory_category,
)
from openvts_live.memory.consolidator import (
    ConsolidationLLMCallable,
    ConsolidationResult,
    MemoryConsolidator,
    apply_viewer_updates,
    parse_consolidation_payload,
)
from openvts_live.memory.rag import LoreChunk, LoreRAGStore
from openvts_live.memory.service import MemoryService
from openvts_live.memory.store import (
    HAS_SQLITE_VEC,
    Embedder,
    LongTermMemoryRecord,
    LongTermVaultStore,
    ShortTermEntry,
    ShortTermMemoryStore,
    ViewerProfile,
    build_fts_query,
    compute_cjk_score,
    cosine_similarity,
    extract_cjk_terms,
    validate_memory_id,
)

__all__ = [
    "HAS_SQLITE_VEC",
    "MEMORY_CATEGORIES",
    "ConsolidationLLMCallable",
    "ConsolidationResult",
    "Embedder",
    "LongTermMemoryRecord",
    "LongTermVaultStore",
    "LoreChunk",
    "LoreRAGStore",
    "MemoryConsolidator",
    "MemoryService",
    "ShortTermEntry",
    "ShortTermMemoryStore",
    "ViewerProfile",
    "apply_viewer_updates",
    "build_fts_query",
    "compute_cjk_score",
    "cosine_similarity",
    "extract_cjk_terms",
    "memory_category_color",
    "memory_category_label",
    "normalize_memory_category",
    "parse_consolidation_payload",
    "validate_memory_id",
]
