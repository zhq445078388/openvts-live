"""Shared TTS waveform types, speed clamping helpers, and offline fallback synthesizer."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

ENGINE_NAME_FALLBACK = "synthetic-fallback"

_ENGINE_MIN_SPEED = 0.4
_ENGINE_MAX_SPEED = 3.0
DEFAULT_SPEED_MULTIPLIER = 1.0
_MIN_SPEED_MULTIPLIER = 0.5
_MAX_SPEED_MULTIPLIER = 2.0
_PUNCTUATION_PAUSE_RE = re.compile(r"[，。！？；：、,.!?;:—…~]")
_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9]+|[，。！？；：、,.!?;:—…~]|\s+")
_VOWEL_GROUP_RE = re.compile(r"[aeiouyAEIOUY]+")


def _clamp_speed(speed: float) -> float:
    if not math.isfinite(speed):
        return 1.0
    return max(_ENGINE_MIN_SPEED, min(_ENGINE_MAX_SPEED, float(speed)))


def _clamp_speed_multiplier(multiplier: float) -> float:
    if not math.isfinite(multiplier):
        return 1.0
    return max(_MIN_SPEED_MULTIPLIER, min(_MAX_SPEED_MULTIPLIER, float(multiplier)))


def describe_exception(exc: BaseException) -> str:
    """Return a non-empty user-facing detail for any synthesis exception.

    Some audio backends raise exceptions without message text (for example
    ``librosa``/``audioread`` ``NoBackendError()`` when an undecoded M4A reaches
    the speaker extractor). Falling back to the exception type prevents the UI
    from showing a bare ``语音引擎合成失败：`` with no reason.
    """
    detail = str(exc).strip()
    if detail:
        return detail
    name = type(exc).__name__
    if name == "NoBackendError":
        return (
            "缺少可用的音频解码后端（NoBackendError）。"
            "请改用 WAV 参考音频，或到「设置 → 声音与弹幕」点击「重新检查 / 修复」。"
        )
    return f"{name}（无详细错误信息）"


@dataclass(frozen=True, slots=True)
class SynthesizedAudio:
    """Synthesized mono float32 PCM waveform with provenance metadata."""

    samples: np.ndarray
    sample_rate: int = 22050
    duration_sec: float = 0.0
    voice_id: str = ""
    text: str = ""
    engine_name: str = ENGINE_NAME_FALLBACK
    blend_applied: bool = False
    blend_fallback_reason: str = ""
    synthesis_mode_detail: str = ""
    backend: str = ""
    device: str = ""
    device_name: str = ""
    cache_hit: bool | None = None
    warnings: tuple[str, ...] = ()
    truncated: bool = False
    raw_samples: np.ndarray | None = None
    raw_sample_rate: int = 0


def _split_syllables(text: str) -> list[tuple[str, float]]:
    units: list[tuple[str, float]] = []
    for match in _TOKEN_RE.finditer(text):
        tok = match.group(0)
        if tok.isspace():
            units.append(("pause", 0.05))
        elif _PUNCTUATION_PAUSE_RE.fullmatch(tok):
            pause = 0.22 if tok in "。！？.!?;；…" else 0.12
            units.append(("pause", pause))
        elif len(tok) == 1 and "\u4e00" <= tok <= "\u9fff":
            units.append(("syllable", 0.175))
        else:
            vowel_groups = len(_VOWEL_GROUP_RE.findall(tok))
            count = max(1, min(6, vowel_groups or math.ceil(len(tok) / 3.0)))
            for _ in range(count):
                units.append(("syllable", 0.135))
    return units


class SyntheticFallbackTTSEngine:
    """Deterministic pure-NumPy formant-like speech generator for offline unit tests."""

    def __init__(
        self,
        default_sample_rate: int = 22050,
        *,
        speed_multiplier: float = 1.0,
    ) -> None:
        self.default_sample_rate = max(8000, int(default_sample_rate))
        self.speed_multiplier = _clamp_speed_multiplier(speed_multiplier)

    def synthesize(
        self,
        text: str,
        blended: Any = None,
        *,
        speed: float = 1.0,
    ) -> np.ndarray:
        """Render a speech-like multi-syllable PCM buffer proportional to ``text``."""
        _ = blended
        sr = self.default_sample_rate
        units = _split_syllables(text)
        if not units:
            return np.zeros(0, dtype=np.float32)

        f0_base, f1_base, f2_base, f3_base = 220.0, 560.0, 1650.0, 2750.0
        effective_speed = _clamp_speed(float(speed) * self.speed_multiplier)
        inv_speed = 1.0 / effective_speed
        chunks: list[np.ndarray] = []

        syllable_idx = 0
        total_syllables = max(1, sum(1 for kind, _ in units if kind == "syllable"))
        phase = 0.0

        for kind, base_dur in units:
            dur = max(0.025, base_dur * inv_speed)
            n_samples = max(1, int(round(dur * sr)))
            if kind == "pause":
                chunks.append(np.zeros(n_samples, dtype=np.float64))
                continue

            progress = syllable_idx / max(1, total_syllables - 1)
            contour_pos = np.linspace(0.0, 1.0, n_samples, endpoint=False)
            syll_arch = 1.0 + 0.07 * np.sin(np.pi * contour_pos)
            declination = 1.05 - 0.10 * progress
            tone_step = 1.0 + 0.04 * math.sin(syllable_idx * 1.7 + f0_base * 0.02)
            f0_curve = f0_base * declination * tone_step * syll_arch

            phase_inc = 2.0 * np.pi * f0_curve / float(sr)
            inst_phase = phase + np.cumsum(phase_inc)
            phase = float(inst_phase[-1]) % (2.0 * np.pi)

            f1 = f1_base * (0.90 + 0.22 * (syllable_idx % 3) / 2.0)
            f2 = f2_base * (0.88 + 0.26 * ((syllable_idx * 2 + 1) % 4) / 3.0)
            sig = np.zeros(n_samples, dtype=np.float64)
            for harmonic in range(1, 9):
                freq = f0_base * harmonic
                if freq >= sr * 0.45:
                    break
                w1 = math.exp(-0.5 * ((freq - f1) / 260.0) ** 2)
                w2 = math.exp(-0.5 * ((freq - f2) / 380.0) ** 2)
                w3 = math.exp(-0.5 * ((freq - f3_base) / 520.0) ** 2)
                amp = (0.35 + 1.15 * w1 + 0.75 * w2 + 0.35 * w3) / (harmonic**0.85)
                sig += amp * np.sin(harmonic * inst_phase)

            attack = max(1, int(n_samples * 0.14))
            release = max(1, int(n_samples * 0.24))
            env = np.ones(n_samples, dtype=np.float64)
            env[:attack] = np.sin(np.linspace(0.0, 0.5 * np.pi, attack))
            env[-release:] = np.cos(np.linspace(0.0, 0.5 * np.pi, release))

            gap_len = max(1, int(round(0.028 * inv_speed * sr)))
            chunks.append(sig * env)
            chunks.append(np.zeros(gap_len, dtype=np.float64))
            syllable_idx += 1

        out = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float64)
        peak = float(np.max(np.abs(out))) if out.size > 0 else 0.0
        if peak > 1e-7:
            out = out * (0.62 / peak)
        return np.clip(out, -1.0, 1.0).astype(np.float32)


SUPPORTED_TTS_LANGUAGES: tuple[str, ...] = ("ZH", "EN")
LEGACY_UNSUPPORTED_TTS_LANGUAGES: tuple[str, ...] = ("JP",)
_LEGACY_JP_LANGUAGE_ALIASES: frozenset[str] = frozenset({"JP", "JA", "JA-JP", "JA_JP"})
UNSUPPORTED_JP_TTS_MESSAGE = (
    "当前版本（0.7.13）暂不开放日语（JP）语音合成，仅支持中文（ZH）与英语（EN）。"
    "请将输出语言切换为中文（ZH）或英语（EN）。"
)


def normalize_tts_language(language: str | None, *, allow_legacy_jp: bool = True) -> str:
    """Normalize a TTS language code to ``ZH`` / ``EN`` (or legacy ``JP`` when permitted).

    Legacy ``JP`` / ``ja`` / ``ja-JP`` configs are preserved as ``JP`` (never silently
    coerced to ``ZH``) so callers and engines can surface an explicit unsupported-language error.
    """
    code = (language or "ZH").strip().upper()
    if code in SUPPORTED_TTS_LANGUAGES:
        return code
    if allow_legacy_jp and code in _LEGACY_JP_LANGUAGE_ALIASES:
        return "JP"
    raise ValueError(
        f"Unsupported TTS language {language!r}; supported languages are {SUPPORTED_TTS_LANGUAGES}"
    )


def is_unsupported_jp_language(language: str | None) -> bool:
    """Return ``True`` if ``language`` requests retired/unopened Japanese synthesis."""
    return str(language or "").strip().upper() in _LEGACY_JP_LANGUAGE_ALIASES


__all__ = [
    "DEFAULT_SPEED_MULTIPLIER",
    "ENGINE_NAME_FALLBACK",
    "LEGACY_UNSUPPORTED_TTS_LANGUAGES",
    "SUPPORTED_TTS_LANGUAGES",
    "SynthesizedAudio",
    "SyntheticFallbackTTSEngine",
    "UNSUPPORTED_JP_TTS_MESSAGE",
    "is_unsupported_jp_language",
    "normalize_tts_language",
]
