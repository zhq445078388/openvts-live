"""Regression tests for dev/4: no artificial white-noise cues & engine-native paralinguistics."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from openvts_live.models.vts import ActionName, EmotionName
from openvts_live.runtime.orchestrator import STATIC_RICH_TEXT_GUIDE
from openvts_live.tts.capabilities import (
    build_tts_speak_tool_description,
    format_tts_prompt_guidance,
    get_tts_capabilities,
)
from openvts_live.tts.cosyvoice_engine import (
    CosyVoiceTTSEngine,
    _strip_cosyvoice_special_tokens,
)
from openvts_live.tts.engine import SynthesizedAudio
from openvts_live.tts.indextts25_engine import Indextts25TTSEngine
from openvts_live.tts.rich_text import (
    parse_rich_text,
    split_rich_text_chunks,
    strip_rich_text,
    synthesize_paralinguistic_cue,
    synthesize_rich_text_async,
)
from openvts_live.tts.service import TTSService
from openvts_live.tts.voicemixer_engine import OpenVoiceMixerTTSEngine


class _RecordingSynth:
    """Synthetic offline TTS engine with configurable sample rate and native token hook."""

    def __init__(
        self,
        *,
        sample_rate: int = 22050,
        native_tokens: dict[str, str] | None = None,
        native_emotion: bool = False,
    ) -> None:
        self.sample_rate = sample_rate
        self._native_tokens = dict(native_tokens or {})
        self._native_emotion = native_emotion
        self.calls: list[dict[str, Any]] = []

    def supports_native_emotion_for(
        self, *, voice_profile: Any | None = None, voice_id: str | None = None
    ) -> bool:
        _ = (voice_profile, voice_id)
        return self._native_emotion

    def native_paralinguistic_token_for(
        self,
        cue: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
    ) -> str | None:
        _ = (voice_profile, voice_id)
        return self._native_tokens.get((cue or "").strip().lower())

    async def synthesize_async(
        self,
        text: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        emotion: str | None = None,
        emotion_intensity: float | None = None,
        **extra: Any,
    ) -> SynthesizedAudio:
        _ = (voice_profile, extra)
        self.calls.append(
            {
                "text": text,
                "voice_id": voice_id,
                "speed": speed,
                "pitch_shift": pitch_shift,
                "emotion": emotion,
                "emotion_intensity": emotion_intensity,
            }
        )
        n = int(round(self.sample_rate * 0.25))
        t = np.arange(n, dtype=np.float32) / float(self.sample_rate)
        wav = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        return SynthesizedAudio(
            samples=wav,
            sample_rate=self.sample_rate,
            duration_sec=float(n) / float(self.sample_rate),
            voice_id=voice_id or "test-voice",
            text=text,
            engine_name="fake-synth",
        )


def _max_abs_ncc(sig: np.ndarray, needle: np.ndarray) -> float:
    if sig.size < needle.size or needle.size == 0:
        return 0.0
    n_norm = float(np.linalg.norm(needle))
    if n_norm <= 1e-12:
        return 0.0
    best = 0.0
    step = max(1, needle.size // 40)
    for start in range(0, sig.size - needle.size + 1, step):
        win = sig[start : start + needle.size]
        w_norm = float(np.linalg.norm(win))
        if w_norm <= 1e-12:
            continue
        corr = abs(float(np.dot(win, needle)) / (w_norm * n_norm))
        if corr > best:
            best = corr
    return best


@pytest.mark.parametrize("sample_rate", [22050, 24000])
@pytest.mark.asyncio
async def test_no_artificial_white_noise_inserted_at_22050_and_24000(sample_rate: int) -> None:
    """Playback pipeline must never splice pure-NumPy white noise for any tag."""
    synth_clean = _RecordingSynth(sample_rate=sample_rate)
    synth_tagged = _RecordingSynth(sample_rate=sample_rate)

    plain = await synthesize_rich_text_async(synth_clean, "你好呀今天真不错")
    tagged = await synthesize_rich_text_async(
        synth_tagged,
        "你好<微笑/><害羞/><轻笑/><笑/><叹气/><吸气/><哼/>呀今天真不错",
    )

    assert len(synth_tagged.calls) == 1
    assert synth_tagged.calls[0]["text"] == "你好呀今天真不错"
    assert tagged.plain_text == "你好呀今天真不错"
    assert tagged.sample_rate == sample_rate
    assert tagged.samples.size == plain.samples.size
    assert np.allclose(tagged.samples, plain.samples, atol=1e-6)

    for legacy_cue in ("laugh", "chuckle", "sigh", "inhale"):
        noise_tpl = synthesize_paralinguistic_cue(legacy_cue, sample_rate)
        assert _max_abs_ncc(tagged.samples, noise_tpl) < 0.25

    cue_names = [c.name for c in tagged.stage_cues if c.kind == "emotion"]
    assert EmotionName.SMILE.value in cue_names
    assert EmotionName.SHY.value in cue_names
    assert EmotionName.HAPPY.value in cue_names
    assert EmotionName.SAD.value in cue_names


@pytest.mark.asyncio
async def test_expression_aliases_and_consecutive_tags_produce_no_audio_or_split() -> None:
    """Expression-only tags never read aloud, never split speech, and never add silence."""
    for raw, expected in (
        ("<微笑/>", EmotionName.SMILE.value),
        ("<微笑>", EmotionName.SMILE.value),
        ("<害羞/>", EmotionName.SHY.value),
        ("<害羞>", EmotionName.SHY.value),
        ("<开心/>", EmotionName.HAPPY.value),
    ):
        segs = parse_rich_text(f"前{raw}后")
        assert strip_rich_text(f"前{raw}后") == "前后"
        assert not any(s.kind == "paralinguistic" for s in segs)
        assert any(s.kind == "cue" and s.cue_name == expected for s in segs)

        chunks = split_rich_text_chunks(f"前{raw}后")
        assert len(chunks) == 1

    # Expression-only and consecutive paralinguistic-only replies emit cues with zero audio.
    synth = _RecordingSynth(
        sample_rate=22050,
        native_tokens={"laugh": "[laughter]", "inhale": "[breath]"},
    )
    res = await synthesize_rich_text_async(synth, "<微笑/><害羞/><笑/><轻笑/><吸气/><动作=点头/>")
    assert synth.calls == []
    assert res.samples.size == 0
    assert res.duration_sec == 0.0
    assert res.plain_text == ""
    names = [(c.kind, c.name) for c in res.stage_cues]
    assert ("emotion", EmotionName.SMILE.value) in names
    assert ("emotion", EmotionName.SHY.value) in names
    assert ("emotion", EmotionName.HAPPY.value) in names
    assert ("action", ActionName.NOD.value) in names


@pytest.mark.asyncio
async def test_native_paralinguistic_inline_only_when_engine_supports_it() -> None:
    """Verified native tokens attach inline without leaking into subtitles."""
    native_synth = _RecordingSynth(
        sample_rate=24000,
        native_emotion=True,
        native_tokens={"laugh": "[laughter]", "chuckle": "[laughter]", "inhale": "[breath]"},
    )
    res = await synthesize_rich_text_async(
        native_synth,
        "<吸气/>你好<轻笑/>呀<笑/><叹气/><哼/>",
    )
    assert len(native_synth.calls) == 1
    assert native_synth.calls[0]["text"] == "[breath]你好[laughter]呀[laughter]"
    assert res.plain_text == "你好呀"
    assert "[laughter]" not in res.plain_text
    assert "[breath]" not in res.plain_text
    assert res.samples.size > 0

    # Unsupported engine never receives bracket tokens and preserves full text in one call.
    plain_synth = _RecordingSynth(sample_rate=22050, native_tokens={})
    res2 = await synthesize_rich_text_async(
        plain_synth,
        "<吸气/>你好<轻笑/>呀<笑/><叹气/><哼/>",
    )
    assert len(plain_synth.calls) == 1
    assert plain_synth.calls[0]["text"] == "你好呀"
    assert res2.plain_text == "你好呀"
    assert res2.samples.size == res.samples.size or res2.sample_rate == 22050


@pytest.mark.asyncio
async def test_explicit_pause_speed_and_subtitles_preserved() -> None:
    """Removing fake noise must not alter explicit pauses, speed, or subtitle stripping."""
    synth = _RecordingSynth(sample_rate=22050)
    res = await synthesize_rich_text_async(
        synth,
        "<速度=1.2>你好</><停顿=0.5/><微笑/>世界",
    )
    assert len(synth.calls) == 2
    assert synth.calls[0]["text"] == "你好"
    assert synth.calls[0]["speed"] == pytest.approx(1.2)
    assert synth.calls[1]["text"] == "世界"
    assert synth.calls[1]["speed"] == pytest.approx(1.0)
    assert res.plain_text == "你好世界"
    # Total duration includes the explicit 0.5s pause between the two 0.25s speech clips.
    assert res.duration_sec == pytest.approx(1.0, abs=0.05)
    assert any(c.kind == "emotion" and c.name == EmotionName.SMILE.value for c in res.stage_cues)


def test_real_engine_native_paralinguistic_declarations_and_fallback_strip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each tier honestly declares native support; CosyVoice fallback strips bracket tokens."""
    from openvts_live.tts.gpt_sovits_engine import GptSovitsV2ProPlusEngine

    gsv = GptSovitsV2ProPlusEngine(runtime_dir=tmp_path / "gsv", tier="low")
    idx = Indextts25TTSEngine(runtime_dir=tmp_path / "indextts25")
    for cue in ("laugh", "chuckle", "sigh", "inhale", "hum"):
        assert gsv.native_paralinguistic_token_for(cue) is None
        assert idx.native_paralinguistic_token_for(cue) is None

    cosy = CosyVoiceTTSEngine(runtime_dir=tmp_path / "cosy", language="ZH")
    # Not ready -> must report None (fallback mode).
    monkeypatch.setattr(cosy, "is_real_model_ready", lambda: False)
    assert cosy.native_paralinguistic_token_for("laugh") is None
    assert cosy.native_paralinguistic_token_for("inhale") is None

    # Ready ZH -> exposes upstream-verified [laughter] and [breath], not unverified sigh/hum.
    monkeypatch.setattr(cosy, "is_real_model_ready", lambda: True)
    assert cosy.native_paralinguistic_token_for("laugh") == "[laughter]"
    assert cosy.native_paralinguistic_token_for("chuckle") == "[laughter]"
    assert cosy.native_paralinguistic_token_for("inhale") == "[breath]"
    assert cosy.native_paralinguistic_token_for("sigh") is None
    assert cosy.native_paralinguistic_token_for("hum") is None

    # JP / closed -> must report None.
    cosy_jp = CosyVoiceTTSEngine(runtime_dir=tmp_path / "cosy", language="JP")
    monkeypatch.setattr(cosy_jp, "is_real_model_ready", lambda: True)
    assert cosy_jp.native_paralinguistic_token_for("laugh") is None

    # Runtime fallback sanitizer strips native CosyVoice2 tokens before forwarding to OpenVoice.
    assert (
        _strip_cosyvoice_special_tokens("你好[laughter]今天[breath]开心<laughter>吧</laughter>")
        == "你好今天开心吧"
    )

    seen_fb_text: list[str] = []

    class _FakeFallback:
        def synthesize(self, text: str, **kwargs: Any) -> SynthesizedAudio:
            _ = kwargs
            seen_fb_text.append(text)
            return SynthesizedAudio(
                samples=np.zeros(2205, dtype=np.float32),
                sample_rate=22050,
                duration_sec=0.1,
                voice_id="fb",
                text=text,
                engine_name="openvoice-v2-melo",
            )

    monkeypatch.setattr(cosy, "_get_fallback_engine", lambda language=None: _FakeFallback())
    cosy._fallback_synthesize(
        "你好[laughter]呀[breath]",
        voice_profile=None,
        voice_id=None,
        speed=1.0,
        pitch_shift=0.0,
        emotion=None,
        reason="test fallback",
    )
    assert seen_fb_text == ["你好呀"]


@pytest.mark.asyncio
async def test_tts_service_subtitles_and_capabilities_descriptions() -> None:
    """Service strips tags from subtitles; tier docs match native capability flags."""
    subtitles: list[str] = []
    cues: list[Any] = []
    synth = _RecordingSynth(sample_rate=22050)
    svc = TTSService(
        synth,  # type: ignore[arg-type]
        realtime=False,
        tts_tier="medium",
        subtitle_callback=subtitles.append,
        stage_cue_callback=cues.append,
    )
    await svc.start()
    try:
        res = await svc.speak("你好<微笑/><轻笑/>呀", wait_done=True)
        await asyncio.sleep(0.05)
    finally:
        await svc.close()

    assert res["ok"] is True
    assert subtitles == ["你好呀"]
    assert len(synth.calls) == 1
    assert synth.calls[0]["text"] == "你好呀"
    assert any(c.name == EmotionName.SMILE.value for c in cues)
    assert any(c.name == EmotionName.HAPPY.value for c in cues)

    for tier in ("low", "medium", "xhigh"):
        caps = get_tts_capabilities(tier)
        assert caps.supports_native_paralinguistic is False
        desc = build_tts_speak_tool_description(caps)
        assert "<笑/>" not in desc
        assert "<叹气/>" not in desc
        # Truthful protocol note discloses that <轻笑/> is expression-only & <吸气/> is dropped.
        assert "falls back to expression cue only" in desc
        assert "不拼人工白噪声" in format_tts_prompt_guidance(caps)

    high_caps = get_tts_capabilities("high")
    assert high_caps.supports_native_paralinguistic is True
    assert "<笑/>" in build_tts_speak_tool_description(high_caps)
    assert "原生" in format_tts_prompt_guidance(high_caps)
    assert "<轻笑/>" not in STATIC_RICH_TEXT_GUIDE
    assert "<笑/>" not in STATIC_RICH_TEXT_GUIDE


@pytest.mark.asyncio
async def test_dev5_prefix_native_token_does_not_cross_explicit_pause() -> None:
    """verify/4 #3: '<笑/><停顿=0.5/>你好' must not move '[laughter]' after the pause."""
    native_synth = _RecordingSynth(
        sample_rate=24000,
        native_emotion=True,
        native_tokens={"laugh": "[laughter]", "inhale": "[breath]"},
    )
    res = await synthesize_rich_text_async(native_synth, "<笑/><停顿=0.5/>你好")
    assert len(native_synth.calls) == 1
    assert native_synth.calls[0]["text"] == "你好"
    assert res.plain_text == "你好"
    assert any(
        c.kind == "emotion" and c.name == EmotionName.HAPPY.value and c.offset_sec == 0.0
        for c in res.stage_cues
    )
    # Explicit 0.5s pause + 0.25s speech clip preserved.
    assert res.duration_sec == pytest.approx(0.75, abs=0.05)


def test_dev5_cosyvoice_fallback_pure_special_token_returns_empty_no_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """verify/4 #1: pure '[laughter]' / '[laughter][breath]' fallback must not call OpenVoice."""
    cosy = CosyVoiceTTSEngine(runtime_dir=tmp_path / "cosy", language="ZH")
    called: list[str] = []

    class _FakeFallback:
        def synthesize(self, text: str, **kwargs: Any) -> SynthesizedAudio:
            _ = kwargs
            called.append(text)
            return SynthesizedAudio(
                samples=np.zeros(100, dtype=np.float32),
                sample_rate=22050,
                duration_sec=0.01,
                voice_id="fb",
                text=text,
                engine_name="openvoice-v2-melo",
            )

    monkeypatch.setattr(cosy, "_get_fallback_engine", lambda language=None: _FakeFallback())
    for raw in ("[laughter]", "[laughter][breath] ", "<laughter></laughter>"):
        res = cosy._fallback_synthesize(
            raw,
            voice_profile=None,
            voice_id="v1",
            speed=1.0,
            pitch_shift=0.0,
            emotion=None,
            reason="test pure token fallback",
        )
        assert res.samples.size == 0
        assert res.duration_sec == 0.0
        assert res.text == ""
    assert called == []


def test_dev5_single_segment_preview_strips_tags_across_tiers() -> None:
    """verify/4 #2: single-segment preview never leaks literal tags to any tier engine."""
    from openvts_live.ui.widgets.voice_picker import _prepare_single_segment_preview_text

    non_native = _RecordingSynth(sample_rate=22050, native_tokens={})
    eng_txt, plain_txt, has_rich = _prepare_single_segment_preview_text(
        "你好<微笑/><轻笑/>世界<动作=点头/>", non_native
    )
    assert has_rich is True
    assert eng_txt == "你好世界"
    assert plain_txt == "你好世界"

    native_high = _RecordingSynth(
        sample_rate=24000,
        native_emotion=True,
        native_tokens={"laugh": "[laughter]", "chuckle": "[laughter]", "inhale": "[breath]"},
    )
    eng_txt_h, plain_txt_h, has_rich_h = _prepare_single_segment_preview_text(
        "<吸气/>你好<微笑/><轻笑/>世界", native_high
    )
    assert has_rich_h is True
    assert eng_txt_h == "[breath]你好[laughter]世界"
    assert plain_txt_h == "你好世界"

    # Prefix native token before explicit pause must not drift past the pause in preview either.
    eng_txt_p, plain_txt_p, _ = _prepare_single_segment_preview_text(
        "<笑/><停顿=0.5/>你好", native_high
    )
    assert eng_txt_p == "你好"
    assert plain_txt_p == "你好"

    # Pure tag preview yields empty engine_text so caller skips synthesis & blocks C anchor.
    eng_empty, plain_empty, has_rich_empty = _prepare_single_segment_preview_text(
        "<微笑/><轻笑/><停顿=0.3/>", native_high
    )
    assert has_rich_empty is True
    assert eng_empty == ""
    assert plain_empty == ""

    # Plain text passes through unchanged.
    p_eng, p_plain, p_rich = _prepare_single_segment_preview_text("你好呀。", non_native)
    assert (p_eng, p_plain, p_rich) == ("你好呀。", "你好呀。", False)

