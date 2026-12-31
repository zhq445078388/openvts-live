"""Incremental rich-text-aware sentence segmenter for streamed LLM replies.

Consumes text deltas as they arrive from a streaming LLM and yields complete,
speakable sentences as soon as they close, so TTS can start on the first
sentence while the model is still generating the rest.

Rules:
- A sentence closes on ``。！？!?~～…`` or a newline; trailing punctuation runs,
  closing quotes/brackets, closing tags (``</>``) and self-closing event tags
  (``<笑/>``) that immediately follow are absorbed into the same sentence.
- Once a sentence has at least ``soft_cap_chars`` visible characters, it may
  also close at a comma-like break (``，,、；;：:``).
- Never splits inside a ``<...>`` tag. An open ``<属性=值>`` span that is still
  open at a split is re-opened at the start of the next sentence (unclosed spans
  close automatically at the end of an utterance, see ``parse_rich_text``).
- Fragments with no speakable characters (only tags/punctuation) are carried
  into the next sentence instead of being emitted on their own.
"""

from __future__ import annotations

import logging

from openvts_live.tts.rich_text import (
    _KNOWN_CLOSE_NAMES,
    RichTextStyle,
    _apply_style_attributes,
    _try_parse_self_closing_event,
    parse_rich_text,
    strip_rich_text,
)

logger = logging.getLogger(__name__)

SENTENCE_END_CHARS = frozenset("。！？!?~～…\n")
SOFT_BREAK_CHARS = frozenset("，,、；;：:")
TRAILING_CLOSERS = frozenset("”’」』\"'）)】》")
_MAX_TAG_BODY_CHARS = 160


def is_speakable(text: str) -> bool:
    """Return ``True`` when ``text`` contains at least one spoken (letter/digit/CJK) char."""
    return any(ch.isalnum() for ch in strip_rich_text(text))


def has_stage_cues(text: str) -> bool:
    """Return ``True`` when ``text`` carries a VTS cue or inline expression/paralinguistic tag.

    Such a fragment is worth an utterance of its own even without speakable text:
    ``TTSService`` plays no speech for it but still dispatches its VTS cues.
    """
    return _count_stage_cues(text) > 0


def _count_stage_cues(text: str) -> int:
    # Parsed in context, so a redundant same-emotion span re-opened at EOF adds no cue.
    return sum(1 for seg in parse_rich_text(text) if seg.kind in ("cue", "paralinguistic"))


class SentenceSegmenter:
    """Stateful delta -> sentence splitter (one instance per reply / turn)."""

    def __init__(
        self,
        *,
        soft_cap_chars: int = 40,
        first_sentence_soft_cap_chars: int | None = None,
        hard_cap_chars: int | None = None,
    ) -> None:
        self.soft_cap_chars = max(1, int(soft_cap_chars))
        self.first_sentence_soft_cap_chars: int | None = (
            max(1, int(first_sentence_soft_cap_chars))
            if first_sentence_soft_cap_chars is not None
            else None
        )
        self.hard_cap_chars: int | None = (
            max(1, int(hard_cap_chars)) if hard_cap_chars is not None else None
        )
        self._buf = ""
        self._visible = 0
        self._tag_buf: str | None = None
        self._stack: list[str] = []
        self._carry = ""  # re-opened span prefix at the start of ``_buf`` (not new content)
        self._pending = False
        self._emitted_in_round = 0
        self._out: list[str] = []

    @property
    def has_pending_text(self) -> bool:
        return bool(self._buf.strip() or self._tag_buf)

    def reset(self) -> None:
        self._buf = ""
        self._visible = 0
        self._tag_buf = None
        self._stack = []
        self._carry = ""
        self._pending = False
        self._emitted_in_round = 0
        self._out = []

    def feed(self, delta: str) -> list[str]:
        """Consume a text delta and return any sentences that closed."""
        for ch in delta or "":
            self._feed_char(ch)
        return self._drain()

    def flush(self) -> list[str]:
        """Emit whatever remains (end of a round or of the reply)."""
        if self._tag_buf is not None:
            literal, self._tag_buf = self._tag_buf, None
            for ch in literal:
                self._text_char(ch)
        self._emit(final=True)
        # A new round / reply starts with a clean span state.
        self._pending = False
        self._stack = []
        self._carry = ""
        self._buf = ""
        self._visible = 0
        self._emitted_in_round = 0
        return self._drain()

    # ------------------------------------------------------------------
    def _drain(self) -> list[str]:
        out, self._out = self._out, []
        return out

    def _feed_char(self, ch: str) -> None:
        if self._tag_buf is not None:
            if ch == ">":
                tag = self._tag_buf + ch
                self._tag_buf = None
                self._handle_tag(tag)
                return
            if ch in "<\n" or len(self._tag_buf) > _MAX_TAG_BODY_CHARS + 1:
                # Not markup after all (e.g. "1 < 2"): treat as literal text.
                literal, self._tag_buf = self._tag_buf, None
                for lit in literal:
                    self._text_char(lit)
                self._feed_char(ch)
                return
            self._tag_buf += ch
            return
        if ch == "<":
            self._tag_buf = "<"
            return
        self._text_char(ch)

    def _handle_tag(self, tag: str) -> None:
        body = tag[1:-1].strip()
        if not body:
            for ch in tag:
                self._text_char(ch)
            return
        if body.startswith("/"):
            close_name = body[1:].strip().lower()
            if not close_name or close_name in _KNOWN_CLOSE_NAMES:
                if self._stack:
                    self._stack.pop()
                self._buf += tag
                return
            for ch in tag:
                self._text_char(ch)
            return
        if body.endswith("/") or _try_parse_self_closing_event(body) is not None:
            # One-shot event (<停顿=0.3/>, <表情=开心/>, <笑/> …, and unslashed forms such as
            # <emotion=happy> that parse_rich_text also treats as events): attach to the
            # current sentence and never push it onto the span stack.
            self._buf += tag
            return
        _style, matched = _apply_style_attributes(RichTextStyle(), body)
        if not matched:
            for ch in tag:
                self._text_char(ch)
            return
        if self._pending:
            self._emit()
        self._buf += tag
        self._stack.append(tag)

    def _text_char(self, ch: str) -> None:
        if self._pending:
            if ch in SENTENCE_END_CHARS or ch in TRAILING_CLOSERS or ch.isspace():
                self._buf += ch
                return
            self._emit()
        self._buf += ch
        if not ch.isspace():
            self._visible += 1
        active_soft_cap = (
            self.first_sentence_soft_cap_chars
            if self._emitted_in_round == 0 and self.first_sentence_soft_cap_chars is not None
            else self.soft_cap_chars
        )
        if ch in SENTENCE_END_CHARS:
            if is_speakable(self._buf):
                self._pending = True
        elif (
            ch in SOFT_BREAK_CHARS
            and self._visible >= active_soft_cap
            and is_speakable(self._buf)
        ):
            self._pending = True
        elif self.hard_cap_chars is not None and self._visible >= max(
            active_soft_cap, self.hard_cap_chars
        ):
            active_hard_cap = max(active_soft_cap, self.hard_cap_chars)
            is_ascii_word_char = ch.isascii() and (ch.isalnum() or ch in "_'-")
            # For English/ASCII words, avoid splitting mid-word unless the token itself
            # stretches well beyond hard_cap_chars.
            if (
                ch.isspace()
                or not is_ascii_word_char
                or self._visible >= active_hard_cap + 24
            ) and is_speakable(self._buf):
                self._emit()

    def _emit(self, *, final: bool = False) -> None:
        self._pending = False
        sentence = self._buf.strip()
        if not sentence:
            self._reset_after_emit()
            return
        if not is_speakable(sentence):
            if not final:
                # Keep it as the prefix of the next sentence.
                return
            if _count_stage_cues(self._buf) > _count_stage_cues(self._carry):
                # A trailing reaction such as <动作=点头/> or <笑/>: still perform it.
                self._out.append(sentence)
            else:
                logger.debug("Dropping unspeakable trailing fragment: %r", sentence)
            self._reset_after_emit()
            return
        self._out.append(sentence)
        self._emitted_in_round += 1
        self._reset_after_emit()

    def _reset_after_emit(self) -> None:
        self._carry = "".join(self._stack)
        self._buf = self._carry
        self._visible = 0


def _split_keeping_delims(
    text: str,
    delims: frozenset[str],
    trailing: frozenset[str],
) -> list[str]:
    """Split ``text`` right after runs of ``delims`` + ``trailing``, preserving all characters."""
    parts: list[str] = []
    start = 0
    n = len(text)
    i = 0
    while i < n:
        if text[i] in delims:
            i += 1
            while i < n and (text[i] in delims or text[i] in trailing):
                i += 1
            parts.append(text[start:i])
            start = i
        else:
            i += 1
    if start < n:
        parts.append(text[start:])
    return parts


def _hard_slice(text: str, limit: int) -> list[str]:
    return [text[i : i + limit] for i in range(0, len(text), limit)]


def split_text_for_tts(text: str, *, max_chars: int = 120) -> list[str]:
    """Split ``text`` into bounded TTS utterances without dropping content.

    Splits on strong sentence-ending punctuation first (keeping short single
    sentences with commas intact), then splits any oversized sentence on soft
    breaks and packs adjacent clauses up to ``max_chars``, finally hard-slicing
    any remaining unpunctuated clause that still exceeds ``max_chars``.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    limit = max(1, int(max_chars))
    result: list[str] = []
    for sentence in _split_keeping_delims(cleaned, SENTENCE_END_CHARS, TRAILING_CLOSERS):
        if not sentence.strip():
            continue
        if len(sentence) <= limit:
            result.append(sentence)
            continue
        buf = ""
        for clause in _split_keeping_delims(sentence, SOFT_BREAK_CHARS, TRAILING_CLOSERS):
            if not clause:
                continue
            if len(clause) > limit:
                if buf:
                    result.append(buf)
                    buf = ""
                result.extend(_hard_slice(clause, limit))
                continue
            if buf and len(buf) + len(clause) <= limit:
                buf += clause
            else:
                if buf:
                    result.append(buf)
                buf = clause
        if buf:
            result.append(buf)
    return result


__all__ = [
    "SENTENCE_END_CHARS",
    "SOFT_BREAK_CHARS",
    "SentenceSegmenter",
    "has_stage_cues",
    "is_speakable",
    "split_text_for_tts",
]
