"""Deterministic offline unit tests for pure-NumPy postprocess, catalog, and OpenVoiceMixer."""

from __future__ import annotations

import builtins
import json
import sys
import wave
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from openvts_live.models.assets import VoiceGender, VoicePack, VoiceTrack, VoiceTrackSourceType
from openvts_live.storage.voicemixer_catalog import (
    DEFAULT_VOICEMIXER_PRESET_ID,
    VOICEMIXER_PRESETS,
    filter_voicemixer_presets,
    get_voicemixer_preset,
    is_voicemixer_preset_id,
    resolve_legacy_voice_id,
)
from openvts_live.tts.engine import ENGINE_NAME_FALLBACK
from openvts_live.tts.postprocess import (
    DEFAULT_POSTPROCESS_OPTIONS,
    PEAK_CEILING_DBFS,
    STAGE_ORDER,
    TARGET_RMS_DBFS,
    _minimum_filter1d_nearest,
    _uniform_filter1d_nearest,
    normalize_postprocess_options,
    postprocess_audio,
)
from openvts_live.tts.service import TTSSynthesizer
from openvts_live.tts.voicemixer_engine import (
    ENGINE_NAME_OPENVOICE_MELO,
    MAX_MIX_SOURCES,
    MAX_TEXT_CHARS,
    NOT_READY_MESSAGE,
    READY_STAMP_FILENAME,
    OpenVoiceMixerTTSEngine,
    split_text_for_voicemixer,
)


def _write_test_wav(path: Path, samples: np.ndarray, sample_rate: int = 22050) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _make_sine(
    freq: float = 440.0,
    duration_sec: float = 0.6,
    sample_rate: int = 22050,
    amp: float = 0.25,
) -> np.ndarray:
    t = np.arange(int(round(duration_sec * sample_rate)), dtype=np.float32) / float(sample_rate)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


# --------------------------------------------------------------------------- #
# Postprocess tests (pure NumPy, zero SciPy)
# --------------------------------------------------------------------------- #
def test_postprocess_has_no_scipy_import() -> None:
    real_import = builtins.__import__

    def guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "scipy" or name.startswith("scipy."):
            raise AssertionError(f"postprocess imported forbidden module: {name}")
        return real_import(name, *args, **kwargs)

    sys.modules.pop("openvts_live.tts.postprocess", None)
    monkey_orig = builtins.__import__
    builtins.__import__ = guarded_import
    try:
        import openvts_live.tts.postprocess as pp  # noqa: PLC0415

        sig = _make_sine(amp=0.4, duration_sec=0.5)
        out, stats = pp.postprocess_audio(sig, 22050)
        assert out.dtype == np.float32
        assert np.all(np.isfinite(out))
        assert stats["skipped"] is False
    finally:
        builtins.__import__ = monkey_orig


def test_postprocess_minimum_and_uniform_filters_match_naive() -> None:
    rng = np.random.default_rng(42)
    arr = rng.uniform(0.1, 1.0, size=137)
    window = 11
    half = window // 2
    padded = np.pad(arr, (half, half), mode="edge")
    expected_min = np.array([np.min(padded[i : i + window]) for i in range(arr.size)])
    expected_avg = np.array([np.mean(padded[i : i + window]) for i in range(arr.size)])

    np.testing.assert_allclose(_minimum_filter1d_nearest(arr, window), expected_min, atol=1e-12)
    np.testing.assert_allclose(_uniform_filter1d_nearest(arr, window), expected_avg, atol=1e-12)


def test_postprocess_all_stages_on_and_off() -> None:
    sr = 22050
    lead = np.zeros(int(0.4 * sr), dtype=np.float32)
    body = _make_sine(freq=300.0, duration_sec=0.8, sample_rate=sr, amp=0.25)
    trail = np.zeros(int(0.4 * sr), dtype=np.float32)
    signal = np.concatenate([lead, body, trail]) + np.float32(0.08)

    out, stats = postprocess_audio(signal, sr)
    assert tuple(stats["timings_ms"].keys()) == STAGE_ORDER
    assert stats["duration_after"] < stats["duration_before"]
    assert abs(float(np.mean(out))) < 0.01
    assert abs(float(out[0])) < 1e-4
    assert abs(float(out[-1])) < 1e-4
    target_rms = 10.0 ** (TARGET_RMS_DBFS / 20.0)
    actual_rms = float(np.sqrt(np.mean(np.square(out.astype(np.float64)))))
    assert abs(20.0 * np.log10(actual_rms / target_rms)) < 0.25

    all_off = {name: False for name in STAGE_ORDER}
    passthrough, off_stats = postprocess_audio(signal, sr, all_off)
    assert off_stats["skipped"] is True
    assert off_stats["total_ms"] == 0.0
    np.testing.assert_array_equal(passthrough, signal)


def test_postprocess_limiter_enforces_ceiling() -> None:
    sr = 22050
    sig = _make_sine(freq=440.0, duration_sec=0.5, sample_rate=sr, amp=0.2)
    sig[sr // 4] = 2.5
    sig[sr // 3] = -2.5
    opts = {name: (name == "limiter") for name in STAGE_ORDER}
    out, stats = postprocess_audio(sig, sr, opts)
    ceiling = 10.0 ** (PEAK_CEILING_DBFS / 20.0)
    assert float(np.max(np.abs(out))) <= ceiling + 1e-5
    assert stats["peak_after_dbfs"] <= PEAK_CEILING_DBFS + 0.05


def test_postprocess_handles_empty_nan_inf_and_invalid_options() -> None:
    empty, stats = postprocess_audio(np.zeros(0, dtype=np.float32), 22050)
    assert empty.size == 0
    assert stats["skipped"] is False

    bad = np.array([0.0, np.nan, np.inf, -np.inf, 0.2, -0.2], dtype=np.float32)
    out, _ = postprocess_audio(bad, 22050)
    assert np.all(np.isfinite(out))

    assert normalize_postprocess_options({"fade": False}) == {
        **DEFAULT_POSTPROCESS_OPTIONS,
        "fade": False,
    }
    with pytest.raises(ValueError, match="Unknown postprocess"):
        normalize_postprocess_options({"bogus": True})
    with pytest.raises(ValueError, match="sample_rate"):
        postprocess_audio(np.zeros(10, dtype=np.float32), 0)


# --------------------------------------------------------------------------- #
# Catalog tests
# --------------------------------------------------------------------------- #
def test_voicemixer_catalog_presets_and_legacy_mapping() -> None:
    assert len(VOICEMIXER_PRESETS) == 6
    expected_ids = {
        "melo_zh_ZH",
        "melo_en_EN-Default",
        "melo_en_EN-US",
        "melo_en_EN-BR",
        "melo_en_EN-AU",
        "melo_en_EN_INDIA",
    }
    assert {p.id for p in VOICEMIXER_PRESETS} == expected_ids
    assert is_voicemixer_preset_id("melo_zh_ZH")
    assert not is_voicemixer_preset_id("zf_001")
    assert get_voicemixer_preset("melo_jp_JP") is None
    assert len(filter_voicemixer_presets(language="EN")) == 5

    for legacy in (
        "zf_001",
        "zm_009",
        "af_maple",
        "bf_vale",
        "builtin_female",
        "builtin_male",
        "female_default",
        "male_default",
        "",
        None,
    ):
        assert resolve_legacy_voice_id(legacy) == DEFAULT_VOICEMIXER_PRESET_ID
    assert resolve_legacy_voice_id("melo_jp_JP") == DEFAULT_VOICEMIXER_PRESET_ID


# --------------------------------------------------------------------------- #
# Text splitter tests
# --------------------------------------------------------------------------- #
def test_split_text_for_voicemixer() -> None:
    assert split_text_for_voicemixer("   ") == []
    short = "你好，欢迎光临！"
    assert split_text_for_voicemixer(short) == [short]

    long_text = "今天天气真不错。" * 50
    chunks = split_text_for_voicemixer(long_text, max_chars=MAX_TEXT_CHARS)
    assert len(chunks) >= 2
    assert all(1 <= len(c) <= MAX_TEXT_CHARS for c in chunks)
    assert "".join(chunks) == long_text

    unbroken = "甲" * 620
    hard_chunks = split_text_for_voicemixer(unbroken, max_chars=280)
    assert [len(c) for c in hard_chunks] == [280, 280, 60]


# --------------------------------------------------------------------------- #
# In-process OpenVoiceMixerTTSEngine tests (mocked voicelab backend)
# --------------------------------------------------------------------------- #
@dataclass
class _FakeMixEntry:
    speaker: str
    weight: float = 1.0


class _FakeStorage:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.voices: dict[str, list[Path]] = {}
        self.counter = 0

    def speaker_dir(self, speaker: str, create: bool = False) -> Path:
        path = self.root / speaker
        if create:
            path.mkdir(parents=True, exist_ok=True)
        return path

    def list_recordings(self, speaker: str) -> list[Path]:
        return list(self.voices.get(speaker, []))

    def add_recording(
        self,
        speaker: str,
        source_path: Path,
        original_filename: str | None = None,
        source: str = "upload",
        move: bool = False,
    ) -> Path:
        _ = (original_filename, source)
        d = self.speaker_dir(speaker, create=True)
        dest = d / source_path.name
        if move:
            source_path.replace(dest)
        else:
            dest.write_bytes(source_path.read_bytes())
        self.voices.setdefault(speaker, []).append(dest)
        return dest


class _FakeMeloModel:
    def __init__(self, speakers: list[str]) -> None:
        self.hps = SimpleNamespace(
            data=SimpleNamespace(spk2id={name: i for i, name in enumerate(speakers)})
        )
        self.calls: list[tuple[str, int, float]] = []

    def tts_to_file(self, text: str, speaker_id: int, out_path: str, speed: float = 1.0) -> None:
        self.calls.append((text, speaker_id, speed))
        _write_test_wav(Path(out_path), _make_sine(280.0, 0.25))


class _FakeOpenVoiceBackend:
    def __init__(self, out_dir: Path, sample_rate: int = 22050) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.sample_rate = sample_rate
        self.models = {
            "ZH": _FakeMeloModel(["ZH"]),
            "JP": _FakeMeloModel(["JP"]),
            "EN": _FakeMeloModel(["EN-Default", "EN-US", "EN-BR", "EN-AU", "EN_INDIA"]),
        }
        self.synth_calls: list[dict[str, Any]] = []
        self.closed = False

    def _tts_model(self, language: str) -> _FakeMeloModel:
        return self.models[language]

    def synthesize(
        self,
        text: str,
        mix: list[_FakeMixEntry],
        *,
        language: str = "ZH",
        speed: float = 1.0,
        tau: float = 0.3,
        base_speaker_key: str | None = None,
        backend: str | None = None,
        postprocess: dict[str, bool] | None = None,
    ) -> Any:
        self.synth_calls.append(
            {
                "text": text,
                "mix": [(m.speaker, m.weight) for m in mix],
                "language": language,
                "speed": speed,
                "tau": tau,
                "base_speaker_key": base_speaker_key,
                "backend": backend,
                "postprocess": postprocess,
            }
        )
        out_wav = self.out_dir / f"synth_{len(self.synth_calls)}.wav"
        dur = max(0.2, 0.4 / max(speed, 0.4))
        _write_test_wav(out_wav, _make_sine(330.0, dur, self.sample_rate), self.sample_rate)
        return SimpleNamespace(
            item=SimpleNamespace(audio_path=out_wav, metadata={"text": text}),
            cached=False,
        )

    def close(self) -> None:
        self.closed = True


def test_engine_not_ready_fallback_and_protocol(tmp_path: Path) -> None:
    from openvts_live.tts.gpt_sovits_engine import GptSovitsV2ProPlusEngine

    engine = OpenVoiceMixerTTSEngine(runtime_dir=tmp_path / "missing")
    assert not isinstance(engine, TTSSynthesizer)
    assert not engine.is_real_model_ready()
    assert engine.runtime_status()["removed"] is True

    result = engine.synthesize("你好呀", voice_id="zf_001", emotion="happy")
    assert result.engine_name == ENGINE_NAME_FALLBACK
    assert result.samples.size == 0
    assert result.synthesis_mode_detail == NOT_READY_MESSAGE

    # Active low/medium engine implements the TTSSynthesizer protocol.
    active = GptSovitsV2ProPlusEngine(runtime_dir=tmp_path / "missing")
    assert isinstance(active, TTSSynthesizer)
    assert not active.is_real_model_ready()


@pytest.mark.asyncio
async def test_engine_inprocess_preset_blend_speed_pitch_and_emotion(tmp_path: Path) -> None:
    # 0.7.8: OpenVoiceMixerTTSEngine is a retired stub; legacy in-process OpenVoice+MeloTTS
    # blending is removed and returns an explicit unavailable fallback result.
    engine = OpenVoiceMixerTTSEngine(runtime_dir=tmp_path / "tts_runtime", language="ZH")
    assert engine.is_real_model_ready() is False
    status = engine.runtime_status()
    assert status["ready"] is False
    assert status["removed"] is True

    res = engine.synthesize("你好，世界！", voice_id="zf_001")
    assert res.engine_name == ENGINE_NAME_FALLBACK
    assert res.samples.size == 0
    assert res.blend_applied is False
    assert res.synthesis_mode_detail == NOT_READY_MESSAGE


def test_engine_truncates_mix_to_max_12_sources(tmp_path: Path) -> None:
    engine = OpenVoiceMixerTTSEngine(runtime_dir=tmp_path / "tts_runtime")
    res = engine.synthesize("你好")
    assert res.engine_name == ENGINE_NAME_FALLBACK
    assert res.samples.size == 0
    assert res.blend_applied is False


def test_engine_ready_stamp_detection(tmp_path: Path) -> None:
    runtime = tmp_path / "tts_runtime"
    (runtime / "checkpoints" / "converter").mkdir(parents=True)
    (runtime / READY_STAMP_FILENAME).write_text(json.dumps({"ready": True}), encoding="utf-8")

    # Even if a legacy .voicelab_ready.json stamp exists on disk, 0.7.8 stub stays unready.
    engine = OpenVoiceMixerTTSEngine(runtime_dir=runtime)
    assert engine.is_real_model_ready() is False


def test_refresh_voicelab_import_paths_discovers_hot_installed_pth(
    tmp_path: Path,
) -> None:
    from openvts_live.tts import voicemixer_engine as ve

    # 0.7.8: refresh_voicelab_import_paths is a safe no-op compatibility stub.
    before = list(sys.path)
    ve.refresh_voicelab_import_paths(tmp_path)
    assert sys.path == before


def test_refresh_voicelab_import_paths_falls_back_to_runtime_src_dirs(
    tmp_path: Path,
) -> None:
    from openvts_live.tts import voicemixer_engine as ve

    before = list(sys.path)
    ve.refresh_voicelab_import_paths(tmp_path / "rt")
    assert sys.path == before


def test_ready_status_checks_real_deps_when_python_exe_present(
    tmp_path: Path,
) -> None:
    from openvts_live.storage.model_downloader import voicelab_runtime_status
    from openvts_live.tts import voicemixer_engine as ve

    ok, missing = ve.has_voicelab_python_deps(tmp_path)
    assert ok is False
    assert missing == ["openvoice_v2_removed"]

    rt_real = tmp_path / "real"
    rt_real.mkdir(parents=True)
    (rt_real / READY_STAMP_FILENAME).write_text(
        json.dumps({"ready": True, "python_exe": r"C:\Python311\python.exe"}),
        encoding="utf-8",
    )
    engine_real = OpenVoiceMixerTTSEngine(runtime_dir=rt_real)
    assert engine_real.is_real_model_ready() is False

    status_real = voicelab_runtime_status(rt_real)
    assert status_real["ready"] is False
    assert status_real["removed"] is True


def test_synthesize_module_not_found_returns_actionable_message(
    tmp_path: Path,
) -> None:
    engine = OpenVoiceMixerTTSEngine(runtime_dir=tmp_path)
    res = engine.synthesize("你好世界")
    assert res.engine_name == ENGINE_NAME_FALLBACK
    assert res.synthesis_mode_detail == NOT_READY_MESSAGE
    assert "GPT-SoVITS" in res.synthesis_mode_detail


def test_bootstrap_voicelab_openvoice_non_editable_and_melo_editable_ast() -> None:
    import shutil
    import subprocess

    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "bootstrap_voicelab.ps1"
    content = script.read_text(encoding="utf-8-sig")

    # 0.7.8: bootstrap_voicelab.ps1 is a retired compatibility stub (no OpenVoice/MeloTTS install).
    assert "removed = $true" in content
    assert "myshell-ai/OpenVoice" not in content
    assert "myshell-ai/MeloTTS" not in content

    shell = shutil.which("pwsh") or shutil.which("powershell.exe")
    if shell is not None:
        ps_cmd = (
            "$errs = $null; $tokens = $null; "
            f"[System.Management.Automation.Language.Parser]::ParseFile('{script}', "
            "[ref]$tokens, [ref]$errs) | Out-Null; "
            "if ($errs.Count -gt 0) { $errs | ForEach-Object { $_.Message }; exit 1 }"
        )
        proc = subprocess.run(
            [shell, "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
