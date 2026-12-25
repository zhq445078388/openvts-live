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
    assert len(VOICEMIXER_PRESETS) == 7
    expected_ids = {
        "melo_zh_ZH",
        "melo_jp_JP",
        "melo_en_EN-Default",
        "melo_en_EN-US",
        "melo_en_EN-BR",
        "melo_en_EN-AU",
        "melo_en_EN_INDIA",
    }
    assert {p.id for p in VOICEMIXER_PRESETS} == expected_ids
    assert is_voicemixer_preset_id("melo_zh_ZH")
    assert not is_voicemixer_preset_id("zf_001")
    assert get_voicemixer_preset("melo_jp_JP") is not None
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
    assert resolve_legacy_voice_id("melo_jp_JP") == "melo_jp_JP"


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
    engine = OpenVoiceMixerTTSEngine(runtime_dir=tmp_path / "missing")
    assert isinstance(engine, TTSSynthesizer)
    assert not engine.is_real_model_ready()

    result = engine.synthesize("你好呀", voice_id="zf_001", emotion="happy")
    assert result.engine_name == ENGINE_NAME_FALLBACK
    assert result.samples.size == 0
    assert result.synthesis_mode_detail == NOT_READY_MESSAGE


@pytest.mark.asyncio
async def test_engine_inprocess_preset_blend_speed_pitch_and_emotion(tmp_path: Path) -> None:
    ref1 = tmp_path / "ref1.wav"
    ref2 = tmp_path / "ref2.wav"
    _write_test_wav(ref1, _make_sine(220.0, 0.3))
    _write_test_wav(ref2, _make_sine(360.0, 0.3))

    storage = _FakeStorage(tmp_path / "voices")
    backend = _FakeOpenVoiceBackend(tmp_path / "out")
    embeddings = SimpleNamespace(MixEntry=_FakeMixEntry)

    engine = OpenVoiceMixerTTSEngine(
        language="JP",
        speed_multiplier=1.25,
        backend_engine=backend,
        storage_mod=storage,
        embeddings_mod=embeddings,
    )

    # Single legacy Kokoro voice ID maps cleanly to melo_zh_ZH and generates preset once.
    res1 = await engine.synthesize_async(
        "こんにちは、世界！",
        voice_id="zf_001",
        speed=1.2,
        pitch_shift=2.0,
        emotion="excited",
    )
    assert res1.engine_name == ENGINE_NAME_OPENVOICE_MELO
    assert res1.sample_rate == 22050
    assert res1.samples.dtype == np.float32
    assert np.all(np.isfinite(res1.samples))
    assert res1.duration_sec > 0.0
    assert res1.blend_applied is False
    assert len(backend.models["ZH"].calls) == 1
    # speed_multiplier * speed applied exactly once: 1.25 * 1.2 = 1.5
    assert backend.synth_calls[-1]["speed"] == pytest.approx(1.5, abs=1e-4)
    assert backend.synth_calls[-1]["language"] == "JP"
    assert backend.synth_calls[-1]["backend"] == "melo"
    assert backend.synth_calls[-1]["mix"][0][0] == "melo_zh_ZH"

    # Multi-track blend (2 FILES + 1 BUILTIN) normalizes weights and caches file uploads.
    pack = VoicePack(
        id="vp_blend_test",
        name="双轨混合",
        gender=VoiceGender.MIXED,
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(ref1)],
                weight=2.0,
            ),
            VoiceTrack(
                index=1,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(ref2)],
                weight=1.0,
            ),
            VoiceTrack(
                index=2,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="melo_jp_JP",
                weight=1.0,
            ),
        ],
    )
    res2 = await engine.synthesize_async("テストです。" * 70, voice_profile=pack)
    assert res2.engine_name == ENGINE_NAME_OPENVOICE_MELO
    assert res2.blend_applied is True
    assert "3 轨融合" in res2.synthesis_mode_detail
    # > 280 chars split across >= 2 chunks.
    assert len(backend.synth_calls) >= 3
    mix_sent = backend.synth_calls[-1]["mix"]
    assert len(mix_sent) == 3
    assert sum(w for _, w in mix_sent) == pytest.approx(1.0, abs=1e-4)
    # Preset clip cached after first call.
    assert len(backend.models["ZH"].calls) == 1
    assert len(backend.models["JP"].calls) == 1

    # Re-calling with same pack reuses cached speakers without re-registering.
    prev_speakers = {k: list(v) for k, v in storage.voices.items()}
    await engine.synthesize_async("もう一回", voice_profile=pack)
    assert {k: list(v) for k, v in storage.voices.items()} == prev_speakers


def test_engine_truncates_mix_to_max_12_sources(tmp_path: Path) -> None:
    storage = _FakeStorage(tmp_path / "voices")
    backend = _FakeOpenVoiceBackend(tmp_path / "out")
    embeddings = SimpleNamespace(MixEntry=_FakeMixEntry)
    tracks = []
    for i in range(15):
        fp = tmp_path / f"r_{i}.wav"
        _write_test_wav(fp, _make_sine(200.0 + i * 20.0, 0.2))
        tracks.append(
            VoiceTrack(
                index=i,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(fp)],
                weight=float(i + 1) / 20.0,
            )
        )
    pack = VoicePack(id="vp_many", name="多轨", tracks=tracks)
    engine = OpenVoiceMixerTTSEngine(
        backend_engine=backend,
        storage_mod=storage,
        embeddings_mod=embeddings,
    )
    res = engine.synthesize("你好", voice_profile=pack)
    assert res.blend_applied is True
    assert len(backend.synth_calls[-1]["mix"]) == MAX_MIX_SOURCES


def test_engine_ready_stamp_detection(tmp_path: Path) -> None:
    runtime = tmp_path / "tts_runtime"
    vendor = tmp_path / "vendor"
    (runtime / "checkpoints" / "converter").mkdir(parents=True)
    (runtime / "checkpoints" / "base_speakers" / "ses").mkdir(parents=True)
    (vendor / "voicelab").mkdir(parents=True)
    (vendor / "voicelab" / "engine.py").write_text("# stub\n", encoding="utf-8")
    (runtime / "checkpoints" / "converter" / "config.json").write_text("{}", encoding="utf-8")
    (runtime / "checkpoints" / "converter" / "checkpoint.pth").write_bytes(b"ckpt")
    (runtime / "checkpoints" / "base_speakers" / "ses" / "zh.pth").write_bytes(b"se")
    (runtime / READY_STAMP_FILENAME).write_text(json.dumps({"ready": True}), encoding="utf-8")

    engine = OpenVoiceMixerTTSEngine(runtime_dir=runtime, vendor_dir=vendor)
    assert engine.is_real_model_ready() is True


def _make_ready_runtime_layout(tmp_path: Path, stamp_payload: dict[str, Any]) -> tuple[Path, Path]:
    runtime = tmp_path / "tts_runtime"
    vendor = tmp_path / "vendor"
    (runtime / "checkpoints" / "converter").mkdir(parents=True)
    (runtime / "checkpoints" / "base_speakers" / "ses").mkdir(parents=True)
    (vendor / "voicelab").mkdir(parents=True)
    (vendor / "voicelab" / "engine.py").write_text("# stub\n", encoding="utf-8")
    (runtime / "checkpoints" / "converter" / "config.json").write_text("{}", encoding="utf-8")
    (runtime / "checkpoints" / "converter" / "checkpoint.pth").write_bytes(b"ckpt")
    (runtime / "checkpoints" / "base_speakers" / "ses" / "zh.pth").write_bytes(b"se")
    (runtime / READY_STAMP_FILENAME).write_text(json.dumps(stamp_payload), encoding="utf-8")
    return runtime, vendor


def test_refresh_voicelab_import_paths_discovers_hot_installed_pth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib
    import importlib.util
    import site

    from openvts_live.tts import voicemixer_engine as ve

    fake_sp = tmp_path / "site-packages"
    fake_sp.mkdir()
    editable_root = tmp_path / "editable_ov"
    pkg_dir = editable_root / "openvoice"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text("__version__ = '0.0-test'\n", encoding="utf-8")
    (fake_sp / "openvoice_hot_test.pth").write_text(str(editable_root) + "\n", encoding="utf-8")

    orig_sys_path = list(sys.path)
    orig_find_spec = importlib.util.find_spec

    def _masked_find_spec(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "melo":
            return None
        # Only find openvoice once editable_root has been added via .pth
        if name == "openvoice" and str(editable_root) not in sys.path:
            return None
        return orig_find_spec(name, *args, **kwargs)

    try:
        monkeypatch.setattr(site, "getsitepackages", lambda: [str(fake_sp)])
        monkeypatch.setattr(site, "getusersitepackages", lambda: "")
        monkeypatch.setattr(importlib.util, "find_spec", _masked_find_spec)
        assert not ve._has_module("openvoice")

        ve.refresh_voicelab_import_paths()
        assert str(editable_root) in sys.path
        assert ve._has_module("openvoice")
    finally:
        sys.path[:] = orig_sys_path
        importlib.invalidate_caches()


def test_refresh_voicelab_import_paths_falls_back_to_runtime_src_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib
    import site

    from openvts_live.tts import voicemixer_engine as ve

    rt = tmp_path / "rt"
    ov_src = rt / "src" / "OpenVoice"
    melo_src = rt / "src" / "MeloTTS"
    (ov_src / "openvoice").mkdir(parents=True)
    (ov_src / "openvoice" / "__init__.py").write_text("", encoding="utf-8")
    (melo_src / "melo").mkdir(parents=True)
    (melo_src / "melo" / "__init__.py").write_text("", encoding="utf-8")

    orig_sys_path = list(sys.path)
    try:
        monkeypatch.setattr(site, "getsitepackages", lambda: [])
        monkeypatch.setattr(site, "getusersitepackages", lambda: "")
        monkeypatch.setattr(
            ve,
            "_has_module",
            lambda name: (
                (name == "openvoice" and str(ov_src) in sys.path)
                or (name == "melo" and str(melo_src) in sys.path)
            ),
        )

        ve.refresh_voicelab_import_paths(rt)
        assert str(ov_src) in sys.path
        assert str(melo_src) in sys.path
    finally:
        sys.path[:] = orig_sys_path
        importlib.invalidate_caches()


def test_ready_status_checks_real_deps_when_python_exe_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.storage.model_downloader import voicelab_runtime_status
    from openvts_live.tts import voicemixer_engine as ve

    # Mock dependency check so the test behaves identically on GPU/torch and torch-less CI.
    monkeypatch.setattr(ve, "refresh_voicelab_import_paths", lambda _rt=None: None)
    monkeypatch.setattr(ve, "_has_module", lambda name: name != "openvoice")

    # Real install stamp (with python_exe) must report not ready when openvoice is missing.
    rt_real, vendor_real = _make_ready_runtime_layout(
        tmp_path / "real",
        {"ready": True, "python_exe": r"C:\Python311\python.exe"},
    )
    engine_real = OpenVoiceMixerTTSEngine(runtime_dir=rt_real, vendor_dir=vendor_real)
    assert engine_real.is_real_model_ready() is False

    status_real = voicelab_runtime_status(rt_real)
    assert status_real["ready"] is False
    assert status_real["missing_deps"] == ["openvoice"]
    assert "openvoice" in status_real["summary_zh"]
    assert "重新检查 / 修复" in status_real["summary_zh"]

    # Minimal synthetic stamp without python_exe remains backward-compatible for CI fixtures.
    rt_min, vendor_min = _make_ready_runtime_layout(
        tmp_path / "min",
        {"ready": True},
    )
    engine_min = OpenVoiceMixerTTSEngine(runtime_dir=rt_min, vendor_dir=vendor_min)
    assert engine_min.is_real_model_ready() is True

    status_min = voicelab_runtime_status(rt_min)
    assert status_min["ready"] is True
    assert status_min["missing_deps"] == []


def test_synthesize_module_not_found_returns_actionable_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime, vendor = _make_ready_runtime_layout(tmp_path, {"ready": True})
    engine = OpenVoiceMixerTTSEngine(runtime_dir=runtime, vendor_dir=vendor)

    def _raise_missing() -> Any:
        raise ModuleNotFoundError("No module named 'openvoice'")

    monkeypatch.setattr(engine, "_ensure_backend", _raise_missing)
    res = engine.synthesize("你好世界")
    assert res.engine_name == ENGINE_NAME_FALLBACK
    assert "语音运行环境缺少组件" in res.synthesis_mode_detail
    assert "No module named 'openvoice'" in res.synthesis_mode_detail
    assert "重新检查 / 修复" in res.synthesis_mode_detail


def test_bootstrap_voicelab_openvoice_non_editable_and_melo_editable_ast() -> None:
    import shutil
    import subprocess

    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "bootstrap_voicelab.ps1"
    content = script.read_text(encoding="utf-8")

    # Verify OpenVoice is installed non-editable and MeloTTS keeps -Editable.
    ov_line = next(
        line.strip()
        for line in content.splitlines()
        if "Install-GitHubArchive" in line and "myshell-ai/OpenVoice" in line
    )
    melo_line = next(
        line.strip()
        for line in content.splitlines()
        if "Install-GitHubArchive" in line and "myshell-ai/MeloTTS" in line
    )
    assert "-Editable" not in ov_line
    assert "-Editable" in melo_line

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
