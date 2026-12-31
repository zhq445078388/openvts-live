"""Offline GPT-SoVITS v2ProPlus text frontend with mixed ZH/EN/digit handling.

Key guarantees:
- **Forbidden-module guard**: blocks ``g2pw``, ``fast_langdetect``,
  ``langsegmenter``, and ``cnhubert`` / ``chinese_hubert`` at import time via a
  ``sys.meta_path`` finder so neither CC-BY-SA nor non-commercial weights are
  ever touched.
- **Mixed ZH / EN / digit preservation**: fixes the baseline lean-frontend
  defect where ASCII acronyms (``CPU``, ``OBS``, ``OK``, etc.) were dropped by
  pure-Chinese normalization. Uses pure-Python Unicode rule segmentation (zero
  ``fast_langdetect``), Chinese spoken-number normalization (decimals,
  percentages, integers, negative numbers), and offline ARPAbet letter/word
  phonemization compatible with GPT-SoVITS ``symbols2.symbols``.
- **Strict alignment invariant**: guarantees ``len(phones) == sum(word2ph)``
  and ``bert_feat.shape == (1024, len(phone_ids))`` across every segment (zero
  BERT vectors for English segments, local ``chinese-roberta-wwm-ext-large``
  with ``local_files_only=True`` for Chinese segments).
"""

from __future__ import annotations

import re
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FORBIDDEN_GSV_MODULES: tuple[str, ...] = (
    "g2pw",
    "fast_langdetect",
    "langsegmenter",
    "cnhubert",
    "chinese_hubert",
    "chinese-hubert",
)

# Standard ARPAbet letter pronunciations matching GPT-SoVITS symbols2.symbols.
_LETTER_PHONES: dict[str, tuple[str, ...]] = {
    "A": ("EY1",),
    "B": ("B", "IY1"),
    "C": ("S", "IY1"),
    "D": ("D", "IY1"),
    "E": ("IY1",),
    "F": ("EH1", "F"),
    "G": ("JH", "IY1"),
    "H": ("EY1", "CH"),
    "I": ("AY1",),
    "J": ("JH", "EY1"),
    "K": ("K", "EY1"),
    "L": ("EH1", "L"),
    "M": ("EH1", "M"),
    "N": ("EH1", "N"),
    "O": ("OW1",),
    "P": ("P", "IY1"),
    "Q": ("K", "Y", "UW1"),
    "R": ("AA1", "R"),
    "S": ("EH1", "S"),
    "T": ("T", "IY1"),
    "U": ("Y", "UW1"),
    "V": ("V", "IY1"),
    "W": ("D", "AH1", "B", "AH0", "L", "Y", "UW0"),
    "X": ("EH1", "K", "S"),
    "Y": ("W", "AY1"),
    "Z": ("Z", "IY1"),
}

# Common livestream / tech words read as words rather than spelled letter-by-letter.
_COMMON_EN_WORDS: dict[str, tuple[str, ...]] = {
    "hello": ("HH", "AH0", "L", "OW1"),
    "hi": ("HH", "AY1"),
    "bye": ("B", "AY1"),
    "live": ("L", "AY1", "V"),
    "stream": ("S", "T", "R", "IY1", "M"),
    "voice": ("V", "OY1", "S"),
    "test": ("T", "EH1", "S", "T"),
    "demo": ("D", "EH1", "M", "OW0"),
    "mode": ("M", "OW1", "D"),
    "good": ("G", "UH1", "D"),
    "nice": ("N", "AY1", "S"),
    "yes": ("Y", "EH1", "S"),
    "no": ("N", "OW1"),
    "pro": ("P", "R", "OW1"),
    "plus": ("P", "L", "AH1", "S"),
    "mini": ("M", "IH1", "N", "IY0"),
    "nano": ("N", "AE1", "N", "OW0"),
    "auto": ("AO1", "T", "OW0"),
    "open": ("OW1", "P", "AH0", "N"),
    "model": ("M", "AA1", "D", "AH0", "L"),
    "audio": ("AO1", "D", "IY0", "OW0"),
    "video": ("V", "IH1", "D", "IY0", "OW0"),
    "chat": ("CH", "AE1", "T"),
    "game": ("G", "EY1", "M"),
    "play": ("P", "L", "EY1"),
    "stop": ("S", "T", "AA1", "P"),
    "start": ("S", "T", "AA1", "R", "T"),
    "check": ("CH", "EH1", "K"),
    "ready": ("R", "EH1", "D", "IY0"),
    "error": ("EH1", "R", "ER0"),
    "fixed": ("F", "IH1", "K", "S", "T"),
    "seed": ("S", "IY1", "D"),
    "speed": ("S", "P", "IY1", "D"),
    "pitch": ("P", "IH1", "CH"),
    "studio": ("S", "T", "UW1", "D", "IY0", "OW0"),
    "vtube": ("V", "IY1", "T", "UW1", "B"),
    "python": ("P", "AY1", "TH", "AA0", "N"),
    "windows": ("W", "IH1", "N", "D", "OW0", "Z"),
    "vulkan": ("V", "AH1", "L", "K", "AH0", "N"),
    "cuda": ("K", "UW1", "D", "AH0"),
    "rocm": ("R", "AA1", "K", "EH1", "M"),
    "directml": ("D", "ER0", "EH1", "K", "T", "EH1", "M", "EH1", "L"),
    "onnx": ("AA1", "N", "IH0", "K", "S"),
    "gpt": ("JH", "IY1", "P", "IY1", "T", "IY1"),
    "sovits": ("S", "OW1", "V", "IH1", "T", "S"),
    "cosyvoice": ("K", "OW1", "Z", "IY0", "V", "OY1", "S"),
    "indextts": ("IH1", "N", "D", "EH0", "K", "S", "T", "IY1", "T", "IY1", "EH1", "S"),
}

_ZH_DIGITS = "零一二三四五六七八九"
_ZH_UNITS = ("", "十", "百", "千")
_ZH_BIG_UNITS = ("", "万", "亿")

# Matches English runs (words, acronyms, hyphenated/alphanumeric codes starting with letters)
_EN_TOKEN_RE = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)*")
_PERCENT_RE = re.compile(r"(?<![A-Za-z0-9])(-?\d+(?:\.\d+)?)%")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9])")


class _ForbiddenModuleFinder:
    """``sys.meta_path`` hook that raises ImportError on forbidden GSV modules."""

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        _ = path, target
        low = str(fullname or "").lower()
        if any(f in low for f in FORBIDDEN_GSV_MODULES):
            raise ImportError(
                f"禁止加载模块 {fullname!r}（GPT-SoVITS 精简离线模式禁用 g2pw/fast_langdetect/langsegmenter/cnhubert）。"
            )
        return None


def install_forbidden_module_guard() -> _ForbiddenModuleFinder:
    """Install the forbidden-module import guard once at the head of ``sys.meta_path``."""
    for finder in sys.meta_path:
        if isinstance(finder, _ForbiddenModuleFinder):
            return finder
    guard = _ForbiddenModuleFinder()
    sys.meta_path.insert(0, guard)
    return guard


def assert_no_forbidden_modules_loaded() -> None:
    """Raise RuntimeError if any forbidden module is currently present in ``sys.modules``."""
    loaded = [
        name
        for name in sys.modules
        if any(bad in name.lower() for bad in FORBIDDEN_GSV_MODULES)
    ]
    if loaded:
        raise RuntimeError(
            f"检测到已加载被禁用的模块：{', '.join(sorted(loaded))}"
        )


def _int_to_zh(num: int) -> str:
    """Convert a non-negative integer to natural spoken Chinese."""
    if num == 0:
        return "零"
    if num < 0:
        return "负" + _int_to_zh(-num)
    if num >= 10**12:
        return "".join(_ZH_DIGITS[int(ch)] for ch in str(num))

    def _section(n: int) -> str:
        out = ""
        zero_pending = False
        unit_pos = 0
        while n > 0:
            digit = n % 10
            if digit == 0:
                if out and not zero_pending:
                    zero_pending = True
            else:
                if zero_pending:
                    out = "零" + out
                    zero_pending = False
                out = _ZH_DIGITS[digit] + _ZH_UNITS[unit_pos] + out
            n //= 10
            unit_pos += 1
        return out

    parts: list[str] = []
    big_idx = 0
    need_zero = False
    cur = num
    while cur > 0:
        sec = cur % 10000
        if sec == 0:
            if parts:
                need_zero = True
        else:
            sec_str = _section(sec)
            if need_zero:
                parts.append("零")
                need_zero = False
            parts.append(sec_str + _ZH_BIG_UNITS[big_idx])
            if sec < 1000:
                need_zero = True
        cur //= 10000
        big_idx += 1
    result = "".join(reversed(parts))
    if result.startswith("一十"):
        result = result[1:]
    return result


def _number_token_to_zh(raw: str) -> str:
    """Convert an integer or decimal string (e.g. ``65.5``, ``-3.14``) to Chinese."""
    text = raw.strip()
    neg = False
    if text.startswith("-"):
        neg = True
        text = text[1:]
    prefix = "负" if neg else ""
    if "." in text:
        int_part, frac_part = text.split(".", 1)
        int_zh = _int_to_zh(int(int_part)) if int_part else "零"
        frac_zh = "".join(_ZH_DIGITS[int(ch)] for ch in frac_part if ch.isdigit())
        return f"{prefix}{int_zh}点{frac_zh}"
    # 4-digit year-like numbers starting with 19/20 or leading-zero codes
    if len(text) > 1 and text.startswith("0"):
        return prefix + "".join(_ZH_DIGITS[int(ch)] for ch in text)
    return prefix + _int_to_zh(int(text))


def normalize_digits_zh(text: str) -> str:
    """Normalize percentages, decimals, and integers in Chinese context."""
    out = _PERCENT_RE.sub(lambda m: f"百分之{_number_token_to_zh(m.group(1))}", str(text or ""))
    out = _NUMBER_RE.sub(lambda m: _number_token_to_zh(m.group(1)), out)
    return out


def _is_acronym(word: str) -> bool:
    """Heuristic for English acronyms (e.g. CPU, OBS, OK, API, GPU, AI)."""
    letters = [ch for ch in word if ch.isalpha()]
    if not letters:
        return False
    if len(letters) <= 5 and all(ch.isupper() for ch in letters):
        return True
    if word.upper() in ("OK", "OBS", "CPU", "GPU", "API", "RAM", "FPS", "AI", "TTS", "VTS", "USB", "WAV", "PCM", "HTTP", "URL", "UI", "ID"):
        return True
    return False


def _rule_english_phones(word: str) -> tuple[str, ...]:
    """Fallback letter-to-ARPAbet rules for unknown English words (strictly offline)."""
    low = re.sub(r"[^a-z]", "", word.lower())
    if not low:
        return ()
    if low in _COMMON_EN_WORDS:
        return _COMMON_EN_WORDS[low]
    # Simple digraph & grapheme-to-phoneme mapping using symbols2-valid ARPAbet tokens.
    digraphs: dict[str, tuple[str, ...]] = {
        "sh": ("SH",),
        "ch": ("CH",),
        "th": ("TH",),
        "ph": ("F",),
        "ng": ("NG",),
        "ee": ("IY1",),
        "oo": ("UW1",),
        "ai": ("EY1",),
        "ay": ("EY1",),
        "ea": ("IY1",),
        "ou": ("AW1",),
        "ow": ("OW1",),
        "oy": ("OY1",),
        "oi": ("OY1",),
        "ar": ("AA1", "R"),
        "er": ("ER0",),
        "or": ("AO1", "R"),
        "ir": ("ER1",),
        "ur": ("ER1",),
        "ck": ("K",),
        "qu": ("K", "W"),
    }
    singles: dict[str, tuple[str, ...]] = {
        "a": ("AE1",),
        "b": ("B",),
        "c": ("K",),
        "d": ("D",),
        "e": ("EH1",),
        "f": ("F",),
        "g": ("G",),
        "h": ("HH",),
        "i": ("IH1",),
        "j": ("JH",),
        "k": ("K",),
        "l": ("L",),
        "m": ("M",),
        "n": ("N",),
        "o": ("AA1",),
        "p": ("P",),
        "q": ("K",),
        "r": ("R",),
        "s": ("S",),
        "t": ("T",),
        "u": ("AH1",),
        "v": ("V",),
        "w": ("W",),
        "x": ("K", "S"),
        "y": ("Y",),
        "z": ("Z",),
    }
    phones: list[str] = []
    i = 0
    n = len(low)
    while i < n:
        if i + 2 <= n and low[i : i + 2] in digraphs:
            phones.extend(digraphs[low[i : i + 2]])
            i += 2
            continue
        phones.extend(singles.get(low[i], ("AH0",)))
        i += 1
    return tuple(phones)


def english_word_to_phones(word: str) -> list[str]:
    """Convert an English word or acronym into GPT-SoVITS symbols2-compatible ARPAbet phones."""
    clean = str(word or "").strip()
    if not clean:
        return []
    low = clean.lower()
    if _is_acronym(clean):
        out: list[str] = []
        for ch in clean.upper():
            if ch in _LETTER_PHONES:
                out.extend(_LETTER_PHONES[ch])
        return out
    if low in _COMMON_EN_WORDS:
        return list(_COMMON_EN_WORDS[low])
    return list(_rule_english_phones(clean))


@dataclass(frozen=True, slots=True)
class MixedTextSegment:
    """One language-tagged segment produced by pure-rule mixed segmentation."""

    lang: str  # "zh" or "en"
    raw_text: str
    norm_text: str


@dataclass(frozen=True, slots=True)
class MixedFrontendResult:
    """Offline mixed ZH/EN/digit normalization + phone alignment result."""

    raw_text: str
    norm_text: str
    segments: tuple[MixedTextSegment, ...]
    phones: tuple[str, ...]
    word2ph: tuple[int, ...]


def segment_mixed_zh_en_digits(text: str) -> list[MixedTextSegment]:
    """Split text into ordered ``zh`` (Chinese + digits + punctuation) and ``en`` segments.

    Preserves every ASCII English word / acronym (``CPU``, ``OBS``, ``OK``) and
    normalizes digits (including decimals like ``65.5``) inside Chinese context.
    Zero external language detector (no ``fast_langdetect``).
    """
    raw = str(text or "").strip()
    if not raw:
        return []
    segments: list[MixedTextSegment] = []
    pos = 0
    for match in _EN_TOKEN_RE.finditer(raw):
        start, end = match.span()
        if start > pos:
            zh_raw = raw[pos:start]
            zh_norm = normalize_digits_zh(zh_raw).strip()
            if zh_norm:
                segments.append(MixedTextSegment(lang="zh", raw_text=zh_raw, norm_text=zh_norm))
        en_raw = match.group(0)
        segments.append(MixedTextSegment(lang="en", raw_text=en_raw, norm_text=en_raw))
        pos = end
    if pos < len(raw):
        zh_raw = raw[pos:]
        zh_norm = normalize_digits_zh(zh_raw).strip()
        if zh_norm:
            segments.append(MixedTextSegment(lang="zh", raw_text=zh_raw, norm_text=zh_norm))
    return segments


def _fallback_zh_g2p(norm_zh: str) -> tuple[list[str], list[int]]:
    """Lightweight offline Chinese g2p fallback when GPT-SoVITS ``chinese2`` is unavailable.

    Uses ``pypinyin`` if installed, otherwise maps each character 1-to-1 to a
    deterministic placeholder symbol while preserving exact ``len(phones) == sum(word2ph)``.
    """
    phones: list[str] = []
    word2ph: list[int] = []
    try:
        from pypinyin import Style, lazy_pinyin
    except Exception:
        lazy_pinyin = None  # type: ignore[assignment]
        Style = None  # type: ignore[assignment]

    punct_map = {
        "，": ",",
        "。": ".",
        "！": "!",
        "？": "?",
        "；": ",",
        "：": ",",
        "、": ",",
        ",": ",",
        ".": ".",
        "!": "!",
        "?": "?",
        "…": "…",
        "—": "-",
    }
    for ch in norm_zh:
        if ch.isspace():
            continue
        if ch in punct_map:
            phones.append(punct_map[ch])
            word2ph.append(1)
            continue
        if "\u4e00" <= ch <= "\u9fff" and lazy_pinyin is not None and Style is not None:
            init = lazy_pinyin(ch, style=Style.INITIALS, strict=False)[0]
            fin = lazy_pinyin(ch, style=Style.FINALS_TONE3, strict=False)[0]
            if init and fin:
                phones.extend([init, fin])
                word2ph.append(2)
            elif fin:
                phones.append(fin)
                word2ph.append(1)
            else:
                phones.append("UNK")
                word2ph.append(1)
        else:
            phones.append(ch if ch in (",", ".", "!", "?") else "UNK")
            word2ph.append(1)
    return phones, word2ph


def normalize_mixed_zh_en_digits(
    text: str,
    *,
    chinese2_mod: Any | None = None,
) -> MixedFrontendResult:
    """Normalize mixed ZH/EN/digit text and produce aligned ``(phones, word2ph)``.

    Enforces ``len(phones) == sum(word2ph)`` across all segments.
    """
    segments = segment_mixed_zh_en_digits(text)
    all_phones: list[str] = []
    all_word2ph: list[int] = []
    norm_parts: list[str] = []

    for seg in segments:
        if seg.lang == "en":
            en_phones = english_word_to_phones(seg.norm_text)
            if not en_phones:
                continue
            all_phones.extend(en_phones)
            all_word2ph.append(len(en_phones))
            norm_parts.append(seg.norm_text)
        else:
            if chinese2_mod is not None:
                c2_norm = str(chinese2_mod.text_normalize(seg.norm_text) or "")
                if not c2_norm:
                    continue
                zh_phones, zh_w2p = chinese2_mod.g2p(c2_norm)
                if len(zh_phones) != sum(zh_w2p):
                    raise RuntimeError(
                        f"chinese2 对齐失败：len(phones)={len(zh_phones)} != sum(word2ph)={sum(zh_w2p)}"
                    )
                all_phones.extend(list(zh_phones))
                all_word2ph.extend(int(x) for x in zh_w2p)
                norm_parts.append(c2_norm)
            else:
                zh_phones, zh_w2p = _fallback_zh_g2p(seg.norm_text)
                if not zh_phones:
                    continue
                all_phones.extend(zh_phones)
                all_word2ph.extend(zh_w2p)
                norm_parts.append(seg.norm_text)

    if len(all_phones) != sum(all_word2ph):
        raise RuntimeError(
            f"混读前端音素对齐失败：len(phones)={len(all_phones)} != sum(word2ph)={sum(all_word2ph)}"
        )

    return MixedFrontendResult(
        raw_text=str(text or ""),
        norm_text=" ".join(norm_parts),
        segments=tuple(segments),
        phones=tuple(all_phones),
        word2ph=tuple(all_word2ph),
    )


def load_chinese2_no_g2pw(gsv_pkg_dir: str | Path) -> Any:
    """Load ``GPT_SoVITS/text/chinese2.py`` with ``is_g2pw = False`` (MIT pypinyin only)."""
    install_forbidden_module_guard()
    c2_path = Path(gsv_pkg_dir) / "text" / "chinese2.py"
    if not c2_path.is_file():
        raise FileNotFoundError(f"缺少 GPT-SoVITS 中文前端文件：{c2_path}")
    src = c2_path.read_text(encoding="utf-8")
    patched = src.replace("\nis_g2pw = True", "\nis_g2pw = False", 1)
    if "is_g2pw = False" not in patched:
        raise RuntimeError("无法在 chinese2.py 中关闭 is_g2pw（禁止加载 G2PWModel）。")
    mod = types.ModuleType("text.chinese2_lean")
    mod.__file__ = str(c2_path)
    exec(compile(patched, str(c2_path), "exec"), mod.__dict__)
    if getattr(mod, "is_g2pw", True) is not False:
        raise RuntimeError("chinese2.is_g2pw 未成功设为 False。")
    sys.modules["text.chinese2"] = mod
    assert_no_forbidden_modules_loaded()
    return mod


class GptSovitsTextFrontend:
    """Production offline mixed ZH/EN/digit frontend for GPT-SoVITS v2ProPlus."""

    def __init__(
        self,
        *,
        chinese2_mod: Any,
        tokenizer: Any,
        bert_model: Any,
        device: Any = "cpu",
        dtype: Any = None,
    ) -> None:
        install_forbidden_module_guard()
        self.chinese2 = chinese2_mod
        self.tokenizer = tokenizer
        self.bert_model = bert_model
        self.device = device
        self.dtype = dtype

    def build_inputs(
        self,
        text: str,
    ) -> tuple[Any, Any, str, dict[str, Any]]:
        """Build ``(phone_ids, bert_feat, norm_text, meta)`` for T2S & VITS.

        - Chinese segments: ``chinese2`` + local ``chinese-roberta-wwm-ext-large``
          hidden states repeated by ``word2ph``.
        - English segments (acronyms & words): offline ARPAbet phones + zero
          BERT tensor ``(1024, T_en)`` per official GPT-SoVITS multilingual spec.
        - Asserts ``bert_feat.shape == (1024, len(phone_ids))``.
        """
        import torch
        from text import cleaned_text_to_sequence, symbols2

        assert_no_forbidden_modules_loaded()
        segments = segment_mixed_zh_en_digits(text)
        if not segments:
            raise ValueError("待合成文本为空，无法构造 GPT-SoVITS 前端输入。")

        all_phones: list[str] = []
        all_word2ph: list[int] = []
        bert_chunks: list[Any] = []
        norm_parts: list[str] = []
        target_dtype = self.dtype if self.dtype is not None else torch.float32

        for seg in segments:
            if seg.lang == "en":
                en_phones = english_word_to_phones(seg.norm_text)
                if not en_phones:
                    continue
                sanitized = ["UNK" if ph not in symbols2.symbols else ph for ph in en_phones]
                all_phones.extend(sanitized)
                all_word2ph.append(len(sanitized))
                bert_chunks.append(
                    torch.zeros(
                        (1024, len(sanitized)),
                        dtype=target_dtype,
                        device=self.device,
                    )
                )
                norm_parts.append(seg.norm_text)
            else:
                c2_norm = str(self.chinese2.text_normalize(seg.norm_text) or "")
                if not c2_norm:
                    continue
                zh_phones, zh_w2p = self.chinese2.g2p(c2_norm)
                if len(zh_phones) != sum(zh_w2p) or len(c2_norm) != len(zh_w2p):
                    raise RuntimeError(
                        f"中文前端对齐失败：norm={c2_norm!r}, phones={len(zh_phones)}, w2p={len(zh_w2p)}"
                    )
                sanitized = ["UNK" if ph not in symbols2.symbols else ph for ph in zh_phones]
                with torch.no_grad():
                    inputs = self.tokenizer(c2_norm, return_tensors="pt")
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    res = self.bert_model(**inputs, output_hidden_states=True)
                    hid = torch.cat(res["hidden_states"][-3:-2], -1)[0][1:-1]
                    hid = hid.to(dtype=target_dtype)
                if hid.shape[0] != len(zh_w2p):
                    raise RuntimeError(
                        f"BERT token 数量与中文归一化文本不匹配：{hid.shape[0]} vs {len(zh_w2p)}"
                    )
                feats = [hid[i].repeat(zh_w2p[i], 1) for i in range(len(zh_w2p))]
                zh_bert = torch.cat(feats, dim=0).T  # (1024, T_zh)
                all_phones.extend(sanitized)
                all_word2ph.extend(int(x) for x in zh_w2p)
                bert_chunks.append(zh_bert)
                norm_parts.append(c2_norm)

        if not all_phones:
            raise ValueError(f"文本归一化后无有效音素：{text!r}")

        phone_ids = torch.LongTensor(cleaned_text_to_sequence(all_phones, "v2")).to(self.device)
        bert_feat = torch.cat(bert_chunks, dim=1).to(device=self.device, dtype=target_dtype)
        if bert_feat.shape != (1024, int(phone_ids.numel())):
            raise RuntimeError(
                f"前端 BERT 与音素维度不一致：{tuple(bert_feat.shape)} vs (1024, {int(phone_ids.numel())})"
            )
        norm_text = " ".join(norm_parts)
        meta = {
            "norm_text": norm_text,
            "phone_count": int(phone_ids.numel()),
            "bert_shape": [int(bert_feat.shape[0]), int(bert_feat.shape[1])],
            "segment_count": len(segments),
            "langs": [s.lang for s in segments],
        }
        return phone_ids, bert_feat, norm_text, meta


__all__ = [
    "FORBIDDEN_GSV_MODULES",
    "GptSovitsTextFrontend",
    "MixedFrontendResult",
    "MixedTextSegment",
    "assert_no_forbidden_modules_loaded",
    "english_word_to_phones",
    "install_forbidden_module_guard",
    "load_chinese2_no_g2pw",
    "normalize_digits_zh",
    "normalize_mixed_zh_en_digits",
    "segment_mixed_zh_en_digits",
]
