"""Unit tests for the ``xhigh`` (Qwen3-TTS 1.7B) tier, worker protocol, and UI."""

from __future__ import annotations

import json
import subprocess
import sys
import wave
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from openvts_live.llm.agent import LiveAgent, build_default_stage_tools
from openvts_live.llm.client import LLMResponse
from openvts_live.models.assets import VoicePack, VoiceTrack, VoiceTrackSourceType
from openvts_live.models.config import AppConfig
from openvts_live.tts import (
    ENGINE_NAME_FALLBACK,
    ENGINE_NAME_QWEN3_TTS,
    QWEN_CUSTOM_SPEAKERS,
    QwenTTSEngine,
    build_qwen_emotion_instruct,
    create_tts_engine,
    get_tts_capabilities,
    normalize_tts_tier,
    time_stretch_preserving_pitch,
)
from openvts_live.tts.qwen_tts_engine import (
    DEFAULT_QWEN_BASE_MODEL_ID,
    DEFAULT_QWEN_CUSTOM_MODEL_ID,
    QWEN_READY_STAMP_FILENAME,
    SubprocessQwenWorkerClient,
    qwen_tts_runtime_status,
)
from openvts_live.tts.qwen_tts_worker import QwenWorkerState
from openvts_live.tts.service import TTSService
from openvts_live.tts.voicemixer_engine import OpenVoiceMixerTTSEngine
from openvts_live.ui.widgets.running_view import format_tts_tier_badge


def _make_sine_wav(path: Path, sr: int = 24000, dur_sec: float = 0.6, freq: float = 260.0) -> Path:
    t = np.linspace(0.0, dur_sec, int(sr * dur_sec), endpoint=False)
    wav = (0.5 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    pcm16 = (wav * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return path


class _FakeWorkerClient:
    def __init__(self, sr: int = 24000, dur_sec: float = 1.0) -> None:
        self.sr = sr
        self.dur_sec = dur_sec
        self.requests: list[dict[str, Any]] = []
        self.closed = False
        self.fail_once = False
        self.restarted = 0

    def request(
        self, payload: dict[str, Any], *, timeout_sec: float | None = None
    ) -> dict[str, Any]:
        _ = timeout_sec
        self.requests.append(dict(payload))
        if self.fail_once:
            self.fail_once = False
            raise RuntimeError("simulated worker crash")
        out_path = Path(str(payload["output_path"]))
        _make_sine_wav(out_path, sr=self.sr, dur_sec=self.dur_sec)
        mode = str(payload.get("mode") or "custom_voice")
        tracks = list(payload.get("tracks") or [])
        clone_mode = ""
        if mode == "voice_clone":
            if len(tracks) > 1:
                clone_mode = "multitrack_blend"
            elif tracks and tracks[0].get("ref_text"):
                clone_mode = "icl"
            else:
                clone_mode = "x_vector_only"
        return {
            "ok": True,
            "wav_path": str(out_path),
            "sample_rate": self.sr,
            "elapsed_ms": 120.5,
            "load_ms": 0.0,
            "synth_ms": 120.5,
            "model_mode": mode,
            "model_id": payload.get("model_id") or DEFAULT_QWEN_CUSTOM_MODEL_ID,
            "speaker": payload.get("speaker") or "Vivian",
            "clone_mode": clone_mode,
            "cache_hit": len(self.requests) > 1 and mode == "voice_clone",
            "backend": "rocm",
            "device": "cuda:0",
            "vram_mb": 4200,
            "vram_peak_mb": 4500,
        }

    def restart(self) -> None:
        self.restarted += 1

    def close(self) -> None:
        self.closed = True


@dataclass
class _FakePromptItem:
    ref_code: Any
    ref_spk_embedding: np.ndarray
    x_vector_only_mode: bool
    icl_mode: bool


class _FakeTorch:
    float32 = np.float32
    bfloat16 = np.float32
    Tensor = tuple()  # type: ignore[assignment]

    class cuda:
        @staticmethod
        def is_available() -> bool:
            return False

        @staticmethod
        def empty_cache() -> None:
            return None

    class version:
        hip = None
        cuda = None


class _FakeQwenModel:
    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.calls: list[dict[str, Any]] = []
        self.prompt_calls: int = 0

    def get_supported_speakers(self) -> list[str]:
        return list(QWEN_CUSTOM_SPEAKERS.keys())

    def generate_custom_voice(self, **kwargs: Any) -> tuple[list[np.ndarray], int]:
        self.calls.append({"fn": "generate_custom_voice", **kwargs})
        sr = 24000
        t = np.linspace(0.0, 0.25, int(sr * 0.25), endpoint=False)
        return [(0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)], sr

    def create_voice_clone_prompt(
        self,
        ref_audio: str,
        ref_text: str | None = None,
        x_vector_only_mode: bool = False,
    ) -> list[_FakePromptItem]:
        self.prompt_calls += 1
        base_val = 1.0 if "a.wav" in ref_audio else 3.0
        emb = np.array([base_val, 2.0, 0.5, 1.5], dtype=np.float32)
        return [
            _FakePromptItem(
                ref_code=None if x_vector_only_mode else [1, 2, 3],
                ref_spk_embedding=emb,
                x_vector_only_mode=x_vector_only_mode,
                icl_mode=not x_vector_only_mode,
            )
        ]

    def generate_voice_clone(self, **kwargs: Any) -> tuple[list[np.ndarray], int]:
        self.calls.append({"fn": "generate_voice_clone", **kwargs})
        sr = 24000
        t = np.linspace(0.0, 0.25, int(sr * 0.25), endpoint=False)
        return [(0.4 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)], sr


def test_capabilities_config_and_factory_routing(tmp_path: Path) -> None:
    assert normalize_tts_tier("xhigh") == "xhigh"
    caps = get_tts_capabilities("xhigh")
    assert caps.implemented is True
    assert caps.supports_native_emotion is True
    assert caps.supports_inline_emotion_tag is True
    assert caps.supports_streaming is True
    assert caps.supports_zero_shot_clone is True
    assert caps.supports_multitrack_voice_blend is True
    assert caps.supported_languages == ("ZH", "EN", "JP")

    # Unified 4-tier branch: high tier (CosyVoice2-0.5B) is now implemented.
    assert get_tts_capabilities("high").implemented is True

    cfg = AppConfig()
    cfg.audio.tts_runtime_dir = str(tmp_path / "rt")
    cfg.audio.tts_tier = "xhigh"
    cfg.audio.tts_qwen_model_mode = "invalid_mode"  # type: ignore[assignment]
    validated = AppConfig.model_validate(cfg.model_dump())
    assert validated.audio.tts_tier == "xhigh"
    assert validated.audio.tts_qwen_model_mode == "auto"

    rtx_4070_report = {
        "best_gpu": {
            "name": "NVIDIA GeForce RTX 4070",
            "vendor": "NVIDIA",
            "dedicated_vram_mb": 12288,
            "is_discrete": True,
            "is_virtual_filtered": False,
        },
        "cpu_cores": 8,
        "ram_mb": 32768,
    }
    eng = create_tts_engine(validated.audio, hardware_report=rtx_4070_report)
    assert isinstance(eng, QwenTTSEngine)
    assert eng.custom_model_id == DEFAULT_QWEN_CUSTOM_MODEL_ID
    assert eng.base_model_id == DEFAULT_QWEN_BASE_MODEL_ID
    assert eng.configured_speaker == ""
    assert eng.speaker == "Vivian"
    assert eng.requested_device == "gpu"

    # Low & medium still route to OpenVoiceMixerTTSEngine unchanged.
    validated.audio.tts_tier = "low"
    assert isinstance(
        create_tts_engine(validated.audio, hardware_report=rtx_4070_report),
        OpenVoiceMixerTTSEngine,
    )
    validated.audio.tts_tier = "medium"
    assert isinstance(
        create_tts_engine(validated.audio, hardware_report=rtx_4070_report),
        OpenVoiceMixerTTSEngine,
    )


def test_time_stretch_preserving_pitch() -> None:
    sr = 24000
    t = np.linspace(0.0, 1.0, sr, endpoint=False)
    sig = (0.5 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)

    same = time_stretch_preserving_pitch(sig, sr, 1.01)
    assert same.shape == sig.shape
    assert np.allclose(same, sig)

    faster = time_stretch_preserving_pitch(sig, sr, 1.3)
    assert faster.dtype == np.float32
    assert np.all(np.isfinite(faster))
    assert np.max(np.abs(faster)) <= 1.0
    expected_len = len(sig) / 1.3
    assert abs(len(faster) - expected_len) / expected_len < 0.05

    slower = time_stretch_preserving_pitch(sig, sr, 0.75)
    expected_slow = len(sig) / 0.75
    assert abs(len(slower) - expected_slow) / expected_slow < 0.05


def test_build_qwen_emotion_instruct() -> None:
    assert build_qwen_emotion_instruct(None) == ""
    assert build_qwen_emotion_instruct("neutral") == ""
    assert build_qwen_emotion_instruct("正常") == ""

    for emo in (
        "happy",
        "excited",
        "gentle",
        "sad",
        "surprised",
        "angry",
        "shy",
        "emphasis",
        "playful",
        "thinking",
    ):
        assert build_qwen_emotion_instruct(emo, language="ZH")
        assert build_qwen_emotion_instruct(emo, language="EN")
        assert build_qwen_emotion_instruct(emo, language="JP")

    assert "强烈" in build_qwen_emotion_instruct("happy:0.9", language="ZH")
    assert "略微" in build_qwen_emotion_instruct("开心:0.3", language="ZH")
    assert "Strongly" in build_qwen_emotion_instruct("angry:0.95", language="EN")
    assert "Slightly" in build_qwen_emotion_instruct("sad:0.2", language="EN")

    custom = "用俏皮又有点小委屈的语气轻声撒娇"
    assert build_qwen_emotion_instruct(custom, language="ZH") == custom


def test_engine_not_ready_returns_fallback(tmp_path: Path) -> None:
    eng = QwenTTSEngine(runtime_dir=tmp_path / "rt", language="ZH")
    assert eng.is_real_model_ready() is False
    res = eng.synthesize("你好世界")
    assert res.engine_name == ENGINE_NAME_FALLBACK
    assert res.samples.size == 0
    assert "Qwen3-TTS" in res.synthesis_mode_detail


def test_engine_custom_voice_and_base_clone_routing(tmp_path: Path) -> None:
    fake = _FakeWorkerClient(sr=24000, dur_sec=1.0)
    eng = QwenTTSEngine(
        runtime_dir=tmp_path / "rt",
        language="ZH",
        speed_multiplier=1.0,
        worker_client=fake,
    )

    # 1. Built-in / default -> custom_voice with native emotion instruct
    res = eng.synthesize("你好呀", emotion="happy:0.9", speed=1.3, pitch_shift=0.0)
    assert res.engine_name == ENGINE_NAME_QWEN3_TTS
    assert fake.requests[-1]["mode"] == "custom_voice"
    assert "强烈" in fake.requests[-1]["instruct"]
    assert "Qwen3-TTS 1.7B CustomVoice" in res.synthesis_mode_detail
    # Speed 1.3 shortens duration (~1/1.3)
    assert abs(res.duration_sec - (1.0 / 1.3)) < 0.08

    # 2. Single file track WITH sidecar reference.txt -> ICL voice_clone
    ref_wav = _make_sine_wav(tmp_path / "voice" / "reference.wav")
    (tmp_path / "voice" / "reference.txt").write_text("这是参考音频文本。", encoding="utf-8")
    pack_icl = VoicePack(
        id="vp_icl",
        name="克隆",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(ref_wav)],
                weight=1.0,
            )
        ],
    )
    res_icl = eng.synthesize("测试克隆", voice_profile=pack_icl, emotion="happy")
    assert fake.requests[-1]["mode"] == "voice_clone"
    assert fake.requests[-1]["tracks"][0]["ref_text"] == "这是参考音频文本。"
    assert "ICL" in res_icl.synthesis_mode_detail
    assert "Base 克隆模式" in res_icl.synthesis_mode_detail

    # 3. Two file tracks -> multitrack_blend
    ref_b = _make_sine_wav(tmp_path / "voice" / "b.wav", freq=350.0)
    pack_blend = VoicePack(
        id="vp_blend",
        name="双轨混合",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(ref_wav)],
                weight=0.6,
            ),
            VoiceTrack(
                index=1,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(ref_b)],
                weight=0.4,
            ),
        ],
    )
    res_blend = eng.synthesize("双轨测试", voice_profile=pack_blend)
    assert res_blend.blend_applied is True
    assert "2 轨融合" in res_blend.synthesis_mode_detail

    eng.close()
    assert fake.closed is True


def test_worker_state_modes_prompt_cache_and_blend(tmp_path: Path) -> None:
    loaded_models: list[str] = []

    def _loader(mode: str, model_id: str, device: str, dtype: Any, attn_implementation: str) -> Any:
        _ = (device, dtype, attn_implementation)
        loaded_models.append(f"{mode}:{model_id}")
        return _FakeQwenModel(mode)

    state = QwenWorkerState(
        model_loader=_loader,
        prompt_item_cls=_FakePromptItem,
        torch_module=_FakeTorch,
        requested_device="cpu",
    )

    ping = state.process_request({"id": "1", "cmd": "ping"})
    assert ping["ok"] is True and ping["id"] == "1"

    out1 = tmp_path / "out1.wav"
    r1 = state.process_request(
        {
            "id": "2",
            "cmd": "synthesize",
            "mode": "custom_voice",
            "text": "你好",
            "language": "ZH",
            "speaker": "unknown_speaker",
            "instruct": "用开心的语气说",
            "output_path": str(out1),
        }
    )
    assert r1["ok"] is True
    assert r1["speaker"] == "Vivian"
    assert out1.is_file()

    # Clone ICL + cache hit
    wav_a = _make_sine_wav(tmp_path / "a.wav", freq=240.0)
    wav_b = _make_sine_wav(tmp_path / "b.wav", freq=400.0)
    r_icl1 = state.process_request(
        {
            "id": "3",
            "cmd": "synthesize",
            "mode": "voice_clone",
            "text": "第一句",
            "language": "ZH",
            "tracks": [{"path": str(wav_a), "weight": 1.0, "ref_text": "参考文本"}],
            "output_path": str(tmp_path / "icl1.wav"),
        }
    )
    assert r_icl1["ok"] is True and r_icl1["clone_mode"] == "icl" and r_icl1["cache_hit"] is False

    r_icl2 = state.process_request(
        {
            "id": "4",
            "cmd": "synthesize",
            "mode": "voice_clone",
            "text": "第二句",
            "language": "ZH",
            "tracks": [{"path": str(wav_a), "weight": 1.0, "ref_text": "参考文本"}],
            "output_path": str(tmp_path / "icl2.wav"),
        }
    )
    assert r_icl2["ok"] is True and r_icl2["cache_hit"] is True

    # Multi-track blend
    r_blend = state.process_request(
        {
            "id": "5",
            "cmd": "synthesize",
            "mode": "voice_clone",
            "text": "融合测试",
            "language": "ZH",
            "tracks": [
                {"path": str(wav_a), "weight": 0.7},
                {"path": str(wav_b), "weight": 0.3},
            ],
            "output_path": str(tmp_path / "blend.wav"),
        }
    )
    assert r_blend["ok"] is True and r_blend["clone_mode"] == "multitrack_blend"

    # Shutdown cleanly
    bye = state.process_request({"id": "6", "cmd": "shutdown"})
    assert bye["ok"] is True and state.should_exit is True
    assert len(loaded_models) == 2


def test_real_subprocess_protocol_stdout_isolation(tmp_path: Path) -> None:
    # Spawn the actual worker script via subprocess and send ping/info/shutdown.
    # Confirms real stdout JSON framing is never corrupted.
    script_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "openvts_live"
        / "tts"
        / "qwen_tts_worker.py"
    )
    client = SubprocessQwenWorkerClient(Path(sys.executable), worker_script=script_path)
    try:
        ping = client.request({"cmd": "ping"})
        assert ping["ok"] is True and ping["pong"] is True
        bad = client.request({"cmd": "nonexistent"})
        assert bad["ok"] is False
    finally:
        client.close()
    assert not client.is_alive()


def test_runtime_status_and_ui_badge(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    assert qwen_tts_runtime_status(rt)["ready"] is False
    venv_dir = rt / "qwen_tts_venv"
    py_exe = venv_dir / "Scripts" / "python.exe"
    py_exe.parent.mkdir(parents=True)
    py_exe.write_bytes(b"")
    (venv_dir / QWEN_READY_STAMP_FILENAME).write_text(
        json.dumps(
            {
                "ready": True,
                "python_exe": str(py_exe),
                "qwen_tts_version": "0.1.1",
                "transformers_version": "4.57.3",
                "gpu_backend": "rocm",
                "gpu_name": "AMD Radeon AI PRO R9700",
            }
        ),
        encoding="utf-8",
    )
    status = qwen_tts_runtime_status(rt)
    assert status["engine_ready"] is True
    assert status["gpu_backend"] == "rocm"

    lbl_gpu, tip_gpu = format_tts_tier_badge("xhigh", "ZH", active_device="cuda:0")
    assert "超高档 GPU" in lbl_gpu
    assert "Qwen3-TTS 1.7B" in tip_gpu

    lbl_cpu, _ = format_tts_tier_badge("xhigh", "EN", active_device="cpu")
    assert "超高档（CPU 回退）" in lbl_cpu


@pytest.mark.asyncio
async def test_tts_service_and_agent_integration_xhigh(tmp_path: Path) -> None:
    fake = _FakeWorkerClient(sr=24000, dur_sec=0.3)
    eng = QwenTTSEngine(runtime_dir=tmp_path / "rt", language="ZH", worker_client=fake)
    svc = TTSService(eng, realtime=False, tts_tier="xhigh")
    res = await svc.speak("你好，我是小璃！今天真开心。", emotion="happy", wait_done=True)
    await svc.close()
    assert res["ok"] is True
    assert fake.requests
    assert fake.requests[0]["instruct"]

    class _StubTTS:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def speak(self, **kwargs: Any) -> dict[str, Any]:
            self.calls.append(kwargs)
            return {"ok": True, "utterance_id": "u1", "queued": True, "queue_size": 1, **kwargs}

        async def stop(self, fade_ms: int = 120) -> dict[str, Any]:
            return {"ok": True, "stopped": True, "fade_ms": fade_ms, "cleared": 0}

        async def get_status(self) -> dict[str, Any]:
            return {"speaking": False, "queue_size": 0}

    class _LLM:
        def __init__(self) -> None:
            self.sys_prompt = ""

        async def complete(self, messages: list[Any], **_kw: Any) -> LLMResponse:
            self.sys_prompt = messages[0].content
            return LLMResponse(text="好的", tool_calls=[], usage={})

    tts_stub = _StubTTS()
    reg = build_default_stage_tools(tts_backend=tts_stub, tts_tier="xhigh")
    speak_def = next(d for d in reg.list_definitions() if d.name == "tts_speak")
    assert "emotion" in speak_def.parameters["properties"]
    assert "情绪=" in speak_def.description

    llm = _LLM()
    agent = LiveAgent(llm, reg, tts_tier="xhigh")  # type: ignore[arg-type]
    await agent.run_turn("你好", system_prompt="你是主播。")
    assert "原生情感合成" in llm.sys_prompt
    await reg.invoke("tts_speak", {"text": "太好了", "emotion": "excited"})
    assert tts_stub.calls[-1]["emotion"] == "excited"


def test_bootstrap_qwen_tts_checkonly(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "bootstrap_qwen_tts.ps1"
    pwsh_ok = subprocess.run(["pwsh", "-v"], capture_output=True).returncode == 0
    shell = "pwsh" if pwsh_ok else "powershell.exe"
    res = subprocess.run(
        [
            shell,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script),
            "-CheckOnly",
            "-TargetDir",
            str(tmp_path / "verify"),
            "-PythonExe",
            str(sys.executable),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    payload = json.loads(res.stdout.strip().splitlines()[-1])
    assert payload["ready"] is False
    assert "Ready" not in ""
    assert Path(payload["venv_dir"]).name == "qwen_tts_venv"
    _ = SimpleNamespace(ok=True)


def test_p1_1_explicit_reference_text_routes_icl_without_sidecar(tmp_path: Path) -> None:
    fake = _FakeWorkerClient(sr=24000, dur_sec=0.8)
    eng = QwenTTSEngine(runtime_dir=tmp_path / "rt", language="ZH", worker_client=fake)
    ref_wav = _make_sine_wav(tmp_path / "no_sidecar.wav")
    pack = VoicePack(
        id="vp_ref",
        name="显式参考文本",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(ref_wav)],
                reference_text="这是直接写在 track 上的参考文本。",
                weight=1.0,
            )
        ],
    )
    res = eng.synthesize("你好", voice_profile=pack)
    assert res.engine_name == ENGINE_NAME_QWEN3_TTS
    assert fake.requests[-1]["tracks"][0]["ref_text"] == "这是直接写在 track 上的参考文本。"
    assert "ICL" in res.synthesis_mode_detail
    eng.close()


def test_p1_2_builtin_voice_pack_and_language_speaker_routing(tmp_path: Path) -> None:
    from openvts_live.storage.builtins import BUILTIN_VOICES

    fake = _FakeWorkerClient(sr=24000, dur_sec=0.6)
    eng_zh = QwenTTSEngine(runtime_dir=tmp_path / "rt", language="ZH", worker_client=fake)
    calm_male = next(v for v in BUILTIN_VOICES if "calm_male" in v.id)
    energetic_male = next(v for v in BUILTIN_VOICES if "energetic_male" in v.id)
    lazy_female = next(v for v in BUILTIN_VOICES if "lazy_female" in v.id)

    eng_zh.synthesize("你好", voice_profile=calm_male)
    assert fake.requests[-1]["speaker"] == "Uncle_Fu"

    eng_zh.synthesize("你好", voice_profile=energetic_male)
    assert fake.requests[-1]["speaker"] == "Dylan"

    # lazy_female dominant track is melo_jp_JP -> Ono_Anna
    eng_zh.synthesize("你好", voice_profile=lazy_female)
    assert fake.requests[-1]["speaker"] == "Ono_Anna"

    # Auto default speaker follows engine language when configured_speaker is empty
    eng_en = QwenTTSEngine(runtime_dir=tmp_path / "rt", language="EN", worker_client=fake)
    eng_en.synthesize("Hello")
    assert fake.requests[-1]["speaker"] == "Ryan"

    eng_jp = QwenTTSEngine(runtime_dir=tmp_path / "rt", language="JP", worker_client=fake)
    eng_jp.synthesize("こんにちは")
    assert fake.requests[-1]["speaker"] == "Ono_Anna"


def test_req1_req2_emotion_intensity_jp_speed_and_new_aliases(tmp_path: Path) -> None:
    # Explicit emotion_intensity overrides suffix and ignores non-finite
    s_low = build_qwen_emotion_instruct(
        "happy:0.95", language="ZH", emotion_intensity=0.2
    )
    assert "略微" in s_low and "强烈" not in s_low

    s_high = build_qwen_emotion_instruct(
        "happy:0.2", language="ZH", emotion_intensity=0.95
    )
    assert "强烈" in s_high and "略微" not in s_high

    # Non-finite intensity falls back gracefully to default 0.7 (neither slight nor strong prefix)
    s_nan = build_qwen_emotion_instruct(
        "happy", language="ZH", emotion_intensity=float("nan")
    )
    assert "开心" in s_nan and "略微" not in s_nan and "强烈" not in s_nan

    # Speed hints are NOT injected into instruct (speed is applied once via DSP time-stretch).
    assert "やや速め" not in build_qwen_emotion_instruct("happy", language="JP", speed=1.3)
    assert "ゆっくり" not in build_qwen_emotion_instruct("happy", language="JP", speed=0.75)
    assert build_qwen_emotion_instruct(None, language="JP", speed=1.3) == ""
    assert build_qwen_emotion_instruct("neutral", language="JP", speed=0.75) == ""
    assert build_qwen_emotion_instruct(None, language="ZH", speed=1.3) == ""
    assert build_qwen_emotion_instruct("neutral", language="EN", speed=1.3) == ""

    # Tightened embarrassed wording avoids slow compounded pauses.
    s_emb = build_qwen_emotion_instruct("embarrassed", language="ZH", emotion_intensity=0.8)
    assert "微带犹豫" in s_emb and "略带停顿" not in s_emb
    assert "富有感染力地" not in s_emb

    # New emotion aliases across ZH/EN/JP
    for alias in (
        "friendly",
        "友好",
        "亲切",
        "热情",
        "calm",
        "冷静",
        "沉稳",
        "从容",
        "serious",
        "严肃",
        "庄重",
        "郑重",
        "questioning",
        "curious",
        "疑问",
        "好奇",
        "疑惑",
    ):
        assert build_qwen_emotion_instruct(alias, language="ZH")
        assert build_qwen_emotion_instruct(alias, language="EN")
        assert build_qwen_emotion_instruct(alias, language="JP")

    fake = _FakeWorkerClient(sr=24000, dur_sec=0.6)
    eng = QwenTTSEngine(runtime_dir=tmp_path / "rt", language="ZH", worker_client=fake)
    eng.synthesize("你好呀", emotion="happy", emotion_intensity=0.25)
    assert "略微" in fake.requests[-1]["instruct"]
    eng.synthesize("你好呀", emotion="happy", emotion_intensity=0.95)
    assert "强烈" in fake.requests[-1]["instruct"]


def test_p1_9_p1_10_structured_error_no_restart_and_empty_audio_rejected(tmp_path: Path) -> None:
    from openvts_live.tts.qwen_tts_worker import _extract_first_audio

    # Worker rejects empty/zero-length/non-finite waveforms
    with pytest.raises(ValueError, match="empty"):
        _extract_first_audio(([], 24000))
    with pytest.raises(ValueError, match="zero-length"):
        _extract_first_audio(([np.zeros(0, dtype=np.float32)], 24000))
    with pytest.raises(ValueError, match="non-finite"):
        _extract_first_audio(([np.array([0.0, float("nan")], dtype=np.float32)], 24000))

    class _StructuredErrClient:
        def __init__(self) -> None:
            self.calls = 0
            self.restarts = 0

        def request(self, payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            _ = payload
            self.calls += 1
            return {"ok": False, "error": "corrupt reference audio"}

        def restart(self) -> None:
            self.restarts += 1

        def close(self) -> None:
            return None

    err_client = _StructuredErrClient()
    eng = QwenTTSEngine(runtime_dir=tmp_path / "rt", worker_client=err_client)
    res = eng.synthesize("你好")
    assert res.engine_name == ENGINE_NAME_FALLBACK
    assert err_client.calls == 1
    assert err_client.restarts == 0  # NEVER restart on structured ok:false

    # Empty WAV returned from worker -> fallback, never QWEN3_TTS success
    class _EmptyWavClient:
        def request(self, payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            out = Path(str(payload["output_path"]))
            with wave.open(str(out), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(24000)
                wf.writeframes(b"")
            return {"ok": True, "wav_path": str(out), "sample_rate": 24000}

        def close(self) -> None:
            return None

    eng_empty = QwenTTSEngine(runtime_dir=tmp_path / "rt", worker_client=_EmptyWavClient())
    res_empty = eng_empty.synthesize("你好")
    assert res_empty.engine_name == ENGINE_NAME_FALLBACK


@pytest.mark.asyncio
async def test_req3_emotion_intensity_passthrough_and_low_gating(tmp_path: Path) -> None:
    from openvts_live.tts.rich_text import parse_rich_text

    # Rich-text parsing supports both colon suffix and separate intensity attr
    segs_colon = [s for s in parse_rich_text("<情绪=开心:0.9>好开心</>") if s.kind == "text"]
    assert segs_colon[0].style.emotion == "happy"
    assert segs_colon[0].style.emotion_intensity == pytest.approx(0.9)

    segs_attr = [s for s in parse_rich_text("<情绪=友好|强度=0.35>欢迎光临</>") if s.kind == "text"]
    assert segs_attr[0].style.emotion == "friendly"
    assert segs_attr[0].style.emotion_intensity == pytest.approx(0.35)

    # TTSService forwards emotion_intensity on both plain and rich paths & closes synthesizer
    fake = _FakeWorkerClient(sr=24000, dur_sec=0.3)
    eng = QwenTTSEngine(runtime_dir=tmp_path / "rt", language="ZH", worker_client=fake)
    svc = TTSService(eng, realtime=False, tts_tier="xhigh")
    await svc.speak("太好了！", emotion="happy", emotion_intensity=0.92, wait_done=True)
    assert "强烈" in fake.requests[-1]["instruct"]
    status = await svc.get_status()
    assert status["last_emotion_intensity"] == pytest.approx(0.92)
    await svc.speak("<情绪=开心:0.25>稍微有点开心</>", wait_done=True)
    assert "略微" in fake.requests[-1]["instruct"]
    await svc.close()
    assert fake.closed is True  # P1-11: TTSService.close() closes synthesizer

    # LiveAgent low tier MUST hide emotion_intensity; xhigh exposes & forwards it
    class _RecTTS:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def speak(self, **kwargs: Any) -> dict[str, Any]:
            self.calls.append(kwargs)
            return {"ok": True, "utterance_id": "u1", "queued": True, "queue_size": 1, **kwargs}

        async def stop(self, fade_ms: int = 120) -> dict[str, Any]:
            return {"ok": True, "stopped": True, "fade_ms": fade_ms, "cleared": 0}

        async def get_status(self) -> dict[str, Any]:
            return {"speaking": False, "queue_size": 0}

    rec_low = _RecTTS()
    reg_low = build_default_stage_tools(tts_backend=rec_low, tts_tier="low")
    d_low = next(d for d in reg_low.list_definitions() if d.name == "tts_speak")
    assert "emotion_intensity" not in d_low.parameters["properties"]
    assert "emotion_intensity" not in d_low.description.lower()
    await reg_low.invoke(
        "tts_speak", {"text": "你好", "emotion": "happy", "emotion_intensity": 0.9}
    )
    assert "emotion_intensity" not in rec_low.calls[-1]

    rec_xh = _RecTTS()
    reg_xh = build_default_stage_tools(tts_backend=rec_xh, tts_tier="xhigh")
    d_xh = next(d for d in reg_xh.list_definitions() if d.name == "tts_speak")
    assert "emotion_intensity" in d_xh.parameters["properties"]
    await reg_xh.invoke("tts_speak", {"text": "你好", "emotion": "calm", "emotion_intensity": 0.85})
    assert rec_xh.calls[-1]["emotion"] == "calm"
    assert rec_xh.calls[-1]["emotion_intensity"] == pytest.approx(0.85)


def test_p2_2_corrupt_stamp_and_p2_5_cpu_eviction_and_p2_13_inf_weight(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    venv = rt / "qwen_tts_venv"
    venv.mkdir(parents=True)
    (venv / QWEN_READY_STAMP_FILENAME).write_bytes(b"\xff\xfe\x00invalid utf-8")
    assert qwen_tts_runtime_status(rt)["ready"] is False

    # CPU/unknown VRAM evicts other model
    state = QwenWorkerState(
        model_loader=lambda mode, **_kw: _FakeQwenModel(mode),
        prompt_item_cls=_FakePromptItem,
        torch_module=_FakeTorch,
        requested_device="cpu",
    )
    assert state._should_evict_other() is True

    # Non-finite weight rejected by worker validation
    wav_a = _make_sine_wav(tmp_path / "a.wav")
    resp = state.process_request(
        {
            "id": "inf1",
            "cmd": "synthesize",
            "mode": "voice_clone",
            "text": "test",
            "tracks": [{"path": str(wav_a), "weight": float("inf")}],
        }
    )
    assert resp["ok"] is False
    assert "finite" in resp["error"].lower()


def test_p1_6_resolver_and_p1_8_running_view_and_p2_8_signature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.storage import hardware as hw
    from openvts_live.storage.runtime_paths import resolve_bootstrap_qwen_tts_script
    from openvts_live.ui.window import OpenVTSMainWindow

    rtx_4070 = hw.probe_hardware(
        adapters=[
            hw.RawAdapterDescriptor(
                name="NVIDIA GeForce RTX 4070",
                vendor_id=0x10DE,
                dedicated_vram_bytes=12288 * 1024 * 1024,
            )
        ],
        cpu_cores=8,
        ram_mb=32768,
    )
    monkeypatch.setattr(hw, "probe_hardware", lambda **_kw: rtx_4070)

    script = resolve_bootstrap_qwen_tts_script()
    assert script is not None and script.name == "bootstrap_qwen_tts.ps1"

    cfg = AppConfig()
    sig1 = OpenVTSMainWindow._build_tts_engine_signature(cfg.audio)
    cfg.audio.tts_qwen_speaker = "Serena"
    sig2 = OpenVTSMainWindow._build_tts_engine_signature(cfg.audio)
    assert sig1 != sig2

    from openvts_live.storage import qwen_models

    monkeypatch.setattr(qwen_models, "find_model", lambda *_args: None)
    # An engine stamp alone no longer qualifies as a complete xhigh installation.
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from openvts_live.storage.builtins import ensure_builtin_assets
    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui.widgets.running_view import RunningViewWidget

    _ = QApplication.instance() or QApplication([])
    repo = AssetRepository(tmp_path / "ui_data")
    ensure_builtin_assets(repo)
    ui_cfg = repo.load_config()
    ui_cfg.audio.tts_tier = "xhigh"
    ui_cfg.audio.tts_runtime_dir = str(tmp_path / "rt")
    q_venv = tmp_path / "rt" / "qwen_tts_venv"
    q_py = q_venv / "Scripts" / "python.exe"
    q_py.parent.mkdir(parents=True)
    q_py.write_bytes(b"")
    (q_venv / QWEN_READY_STAMP_FILENAME).write_text(
        json.dumps({"ready": True, "python_exe": str(q_py), "gpu_backend": "rocm"}),
        encoding="utf-8",
    )
    repo.save_config(ui_cfg)
    rv = RunningViewWidget(repo)
    rv._refresh_llm_and_voice_chips(ui_cfg)
    assert rv._tts_ready is False
    rv.close()


def test_p2_1_powershell_51_checkonly_python_version(tmp_path: Path) -> None:
    import shutil

    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "bootstrap_qwen_tts.ps1"
    ps51 = shutil.which("powershell.exe")
    if not ps51:
        pytest.skip("Windows PowerShell 5.1 not installed")
    res = subprocess.run(
        [
            ps51,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script),
            "-CheckOnly",
            "-TargetDir",
            str(tmp_path / "v51"),
            "-PythonExe",
            str(sys.executable),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    payload = json.loads(res.stdout.strip().splitlines()[-1])
    assert payload["python_version"] == (
        f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    )
    assert "stamp_ready" in payload and "deps_ready" in payload


def test_p1_11_p1_12_gc_finalizer_cancel_and_timeout_separation(tmp_path: Path) -> None:
    import gc

    script_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "openvts_live"
        / "tts"
        / "qwen_tts_worker.py"
    )
    client = SubprocessQwenWorkerClient(
        Path(sys.executable),
        worker_script=script_path,
        request_timeout_sec=15.0,
        load_timeout_sec=90.0,
    )
    # Cold synthesize uses load_timeout_sec; warm uses request_timeout_sec
    assert client._effective_timeout({"cmd": "synthesize", "mode": "custom_voice"}, None) == 90.0
    client._loaded_modes.add("custom_voice")
    assert client._effective_timeout({"cmd": "synthesize", "mode": "custom_voice"}, None) == 15.0
    assert client._effective_timeout({"cmd": "synthesize", "mode": "voice_clone"}, None) == 90.0

    # Start worker, verify idle cancel_inflight preserves warm worker; close() terminates it
    resp = client.request({"cmd": "ping"})
    assert resp["ok"] is True
    assert client.is_alive() is True
    client.cancel_inflight()
    assert client.is_alive() is True
    client.close()
    assert client.is_alive() is False

    # GC finalizer terminates worker even without explicit close()
    client2 = SubprocessQwenWorkerClient(Path(sys.executable), worker_script=script_path)
    assert client2.request({"cmd": "ping"})["ok"] is True
    proc_ref = client2._proc
    assert proc_ref is not None and proc_ref.poll() is None
    del client2
    gc.collect()
    assert proc_ref.poll() is not None


def test_p1_7_voice_picker_non_headless_accepts_xhigh_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from openvts_live.tts.engine import SynthesizedAudio
    from openvts_live.ui.widgets import voice_picker as vp_mod

    _ = QApplication.instance() or QApplication([])
    cfg = AppConfig()
    cfg.audio.tts_tier = "xhigh"
    fake_pack = VoicePack(id="vp_x", name="测试", tracks=[])

    class _FakeQwenEngine:
        def is_real_model_ready(self) -> bool:
            return True

        def synthesize(self, text: str, **_kw: Any) -> SynthesizedAudio:
            sr = 24000
            samples = np.full(int(0.1 * sr), 0.2, dtype=np.float32)
            return SynthesizedAudio(
                samples=samples,
                sample_rate=sr,
                duration_sec=0.1,
                text=text,
                engine_name=ENGINE_NAME_QWEN3_TTS,
                synthesis_mode_detail="Qwen3-TTS 1.7B CustomVoice",
            )

        def close(self) -> None:
            return None

    class _FakePlayer:
        def __init__(self, device: str = "", headless: bool = False) -> None:
            _ = (device, headless)

        async def play(self, samples: np.ndarray, sr: int, realtime: bool = True) -> bool:
            _ = (samples, sr, realtime)
            return True

        async def stop(self, fade_ms: int = 0) -> None:
            _ = fade_ms

    seen_kwargs: list[dict[str, Any]] = []

    def _fake_create(_c: Any, **kw: Any) -> _FakeQwenEngine:
        seen_kwargs.append(dict(kw))
        return _FakeQwenEngine()

    monkeypatch.setattr("openvts_live.tts.factory.create_tts_engine", _fake_create)
    monkeypatch.setattr("openvts_live.tts.playback.AudioPlayer", _FakePlayer)

    worker = vp_mod._VoicePreviewWorker(
        pack=fake_pack,
        models_dir=str(tmp_path),
        audio_config=cfg.audio,
        headless=False,
        features_dir=tmp_path / "voices" / "_features",
    )
    outcomes: list[tuple[bool, str]] = []
    worker.finished_preview.connect(lambda ok, msg: outcomes.append((ok, msg)))
    worker.run()
    assert outcomes and outcomes[0][0] is True
    assert seen_kwargs and seen_kwargs[0].get("features_dir") == tmp_path / "voices" / "_features"


@pytest.mark.asyncio
async def test_p1_r2_1_mcp_schema_gating_all_four_tiers() -> None:
    from openvts_live.mcp_server.server import MCPConfig, create_mcp_server

    for tier in ("low", "medium"):
        srv = create_mcp_server(
            config=MCPConfig(server_name=f"gate-{tier}"),
            tts_tier=tier,
        )
        tools = {t.name: t for t in await srv.list_tools()}
        props = tools["tts_speak"].input_schema["properties"]
        assert "emotion" not in props, f"{tier} must hide emotion"
        assert "emotion_intensity" not in props, f"{tier} must hide emotion_intensity"

    for tier in ("high", "xhigh"):
        srv = create_mcp_server(
            config=MCPConfig(server_name=f"gate-{tier}"),
            tts_tier=tier,
        )
        tools = {t.name: t for t in await srv.list_tools()}
        props = tools["tts_speak"].input_schema["properties"]
        assert "emotion" in props, f"{tier} must expose emotion"
        assert "emotion_intensity" in props, f"{tier} must expose emotion_intensity"


@pytest.mark.asyncio
async def test_p1_r2_2_idle_stop_preserves_warm_worker_and_real_cancel_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    import threading
    import time

    from openvts_live.tts.service import TTSService

    script_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "openvts_live"
        / "tts"
        / "qwen_tts_worker.py"
    )

    # 1. Idle TTSService.stop() preserves warm worker subprocess
    client = SubprocessQwenWorkerClient(
        Path(sys.executable),
        worker_script=script_path,
        request_timeout_sec=10.0,
        load_timeout_sec=30.0,
    )
    assert client.request({"cmd": "ping"})["ok"] is True
    assert client.is_alive() is True
    eng = QwenTTSEngine(runtime_dir=tmp_path / "rt", worker_client=client)
    svc = TTSService(eng, realtime=False, tts_tier="xhigh")
    await svc.stop(fade_ms=0)
    assert client.is_alive() is True
    await svc.close()
    assert client.is_alive() is False

    # 2. Real in-flight slow request aborted promptly (<1s) by cancel_inflight()
    slow_script = tmp_path / "slow_worker.py"
    slow_script.write_text(
        "import json, sys, time\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    if req.get('cmd') == 'ping':\n"
        "        sys.stdout.write(json.dumps({'id': req.get('id'), 'ok': True}) + '\\n')\n"
        "        sys.stdout.flush()\n"
        "    elif req.get('cmd') == 'slow':\n"
        "        time.sleep(10.0)\n"
        "        sys.stdout.write(json.dumps({'id': req.get('id'), 'ok': True}) + '\\n')\n"
        "        sys.stdout.flush()\n"
        "    elif req.get('cmd') == 'shutdown':\n"
        "        break\n",
        encoding="utf-8",
    )
    slow_client = SubprocessQwenWorkerClient(
        Path(sys.executable),
        worker_script=slow_script,
        request_timeout_sec=15.0,
        load_timeout_sec=15.0,
    )
    assert slow_client.request({"cmd": "ping"})["ok"] is True
    slow_err: list[BaseException] = []

    def _run_slow() -> None:
        try:
            slow_client.request({"cmd": "slow"})
        except BaseException as exc:
            slow_err.append(exc)

    t0 = time.monotonic()
    th = threading.Thread(target=_run_slow)
    th.start()
    deadline = time.monotonic() + 2.0
    while not slow_client._in_flight and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(0.05)
    slow_client.cancel_inflight()
    th.join(timeout=2.0)
    elapsed = time.monotonic() - t0
    assert not th.is_alive()
    assert elapsed < 1.5
    assert slow_err and type(slow_err[0]).__name__ == "_WorkerCancelledError"
    slow_client.close()

    # 3. Delayed Popen spawn window aborted promptly (<1.5s) and kills spawned proc
    spawned_procs: list[subprocess.Popen[str]] = []
    real_popen = subprocess.Popen

    def _delayed_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[str]:
        time.sleep(0.4)
        proc = real_popen(*args, **kwargs)
        spawned_procs.append(proc)
        return proc

    monkeypatch.setattr(subprocess, "Popen", _delayed_popen)
    spawn_client = SubprocessQwenWorkerClient(
        Path(sys.executable),
        worker_script=slow_script,
        request_timeout_sec=10.0,
        load_timeout_sec=10.0,
    )
    spawn_err: list[BaseException] = []

    def _run_spawn() -> None:
        try:
            spawn_client.request({"cmd": "ping"})
        except BaseException as exc:
            spawn_err.append(exc)

    t0 = time.monotonic()
    th2 = threading.Thread(target=_run_spawn)
    th2.start()
    deadline = time.monotonic() + 1.0
    while not spawn_client._in_flight and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(0.05)
    spawn_client.cancel_inflight()
    th2.join(timeout=2.0)
    spawn_elapsed = time.monotonic() - t0
    assert not th2.is_alive()
    assert spawn_elapsed < 1.5
    assert spawn_err and type(spawn_err[0]).__name__ == "_WorkerCancelledError"
    for p in spawned_procs:
        assert p.poll() is not None
    spawn_client.close()


def test_real_subprocess_structured_error_no_restart_and_loaded_tracking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from openvts_live.tts import qwen_tts_engine as qe_mod

    pid_log = tmp_path / "pids.log"
    err_script = tmp_path / "err_worker.py"
    err_script.write_text(
        "import json, os, sys\n"
        f"with open({str(pid_log)!r}, 'a', encoding='utf-8') as f:\n"
        "    f.write(str(os.getpid()) + '\\n')\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    cmd = req.get('cmd')\n"
        "    if cmd == 'synthesize':\n"
        "        resp = {'id': req.get('id'), 'ok': False, 'error': 'bad ref wav', "
        "'custom_model_loaded': True, 'base_model_loaded': False}\n"
        "        sys.stdout.write(json.dumps(resp) + '\\n')\n"
        "        sys.stdout.flush()\n"
        "    elif cmd == 'shutdown':\n"
        "        break\n",
        encoding="utf-8",
    )

    real_client_cls = SubprocessQwenWorkerClient

    def _patched_client(*args: Any, **kwargs: Any) -> SubprocessQwenWorkerClient:
        kwargs["worker_script"] = err_script
        return real_client_cls(*args, **kwargs)

    monkeypatch.setattr(
        qe_mod,
        "qwen_tts_runtime_status",
        lambda *_a, **_kw: {"ready": True, "python_exe": sys.executable, "hf_endpoint": ""},
    )
    monkeypatch.setattr(qe_mod.models, "find_model", lambda *_args: tmp_path)
    monkeypatch.setattr(qe_mod, "SubprocessQwenWorkerClient", _patched_client)

    eng = QwenTTSEngine(runtime_dir=tmp_path / "rt", language="ZH")
    r1 = eng.synthesize("第一句")
    r2 = eng.synthesize("第二句")
    assert r1.engine_name == ENGINE_NAME_FALLBACK
    assert r2.engine_name == ENGINE_NAME_FALLBACK
    pids = [ln.strip() for ln in pid_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(pids) == 1, f"Expected single worker PID (no restart on ok:false), got {pids}"
    assert eng._worker_client is not None
    assert "custom_voice" in eng._worker_client._loaded_modes
    assert os.getpid() != int(pids[0])
    eng.close()


def test_engine_gc_finalizer_and_close_construction_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gc
    import threading
    import time

    from openvts_live.tts import qwen_tts_engine as qe_mod

    script_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "openvts_live"
        / "tts"
        / "qwen_tts_worker.py"
    )
    # 1. Automated engine GC finalizer kills real subprocess
    client = SubprocessQwenWorkerClient(Path(sys.executable), worker_script=script_path)
    assert client.request({"cmd": "ping"})["ok"] is True
    proc_ref = client._proc
    assert proc_ref is not None and proc_ref.poll() is None
    eng = QwenTTSEngine(runtime_dir=tmp_path / "rt")
    eng._worker_client = client
    eng._client_holder[0] = client
    del client, eng
    gc.collect()
    assert proc_ref.poll() is not None

    # 2. close() racing with delayed client construction never leaks client
    constructed: list[Any] = []
    started_ctor = threading.Event()

    class _TrackedClient:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            started_ctor.set()
            time.sleep(0.2)
            self.closed = False
            constructed.append(self)

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(
        qe_mod,
        "qwen_tts_runtime_status",
        lambda *_a, **_kw: {"ready": True, "python_exe": sys.executable, "hf_endpoint": ""},
    )
    monkeypatch.setattr(qe_mod, "SubprocessQwenWorkerClient", _TrackedClient)

    eng2 = QwenTTSEngine(runtime_dir=tmp_path / "rt2")
    errs: list[BaseException] = []

    def _ensure() -> None:
        try:
            eng2._ensure_client_locked()
        except BaseException as exc:
            errs.append(exc)

    th = threading.Thread(target=_ensure)
    th.start()
    assert started_ctor.wait(timeout=1.0)
    eng2.close()
    th.join(timeout=2.0)
    assert errs and isinstance(errs[0], RuntimeError)
    assert constructed and constructed[0].closed is True
    assert eng2._worker_client is None


@pytest.mark.asyncio
async def test_p2_round3_edge_cases_and_contracts(tmp_path: Path) -> None:
    from openvts_live.mcp_server.protocols import StubTTSBackend
    from openvts_live.tts.qwen_tts_engine import _match_qwen_speaker
    from openvts_live.tts.qwen_tts_worker import _extract_first_audio
    from openvts_live.tts.rich_text import parse_rich_text
    from openvts_live.tts.service import TTSService

    # P2-11: case-insensitive prefix stripping
    assert _match_qwen_speaker("QWEN_Vivian") == "Vivian"
    assert _match_qwen_speaker("Qwen:ono_anna") == "Ono_Anna"

    # P2-5: negative & malformed emotion suffixes
    s_neg = build_qwen_emotion_instruct("happy:-0.2", language="ZH")
    assert "略微" in s_neg and "happy:-0.2" not in s_neg
    s_bad = build_qwen_emotion_instruct("happy:abc", language="ZH")
    assert "开心" in s_bad and "happy:abc" not in s_bad

    segs_neg = [s for s in parse_rich_text("<情绪=开心:-0.2>哼</>") if s.kind == "text"]
    assert segs_neg[0].style.emotion == "happy"
    assert segs_neg[0].style.emotion_intensity == pytest.approx(0.0)

    segs_bad = [
        s
        for s in parse_rich_text("<情绪=开心|强度=0.3><情绪=开心:abc>唔</></>")
        if s.kind == "text"
    ]
    assert segs_bad[0].style.emotion == "happy"
    assert segs_bad[0].style.emotion_intensity == pytest.approx(0.3)

    # P2-10: worker rejects all-zero silence
    with pytest.raises(ValueError, match="all-zero"):
        _extract_first_audio(([np.zeros(240, dtype=np.float32)], 24000))

    # P2-2, P2-3, P2-4: positional speak, payload emotion_intensity, stub status
    stub = StubTTSBackend()
    s_res = await stub.speak("你好", "happy", "v1", 1.1, False, False, "normal", 0.4)
    assert s_res["voice"] == "v1"
    assert s_res["emotion_intensity"] == pytest.approx(0.4)
    st = await stub.get_status()
    assert st["last_emotion_intensity"] == pytest.approx(0.4)

    fake = _FakeWorkerClient(sr=24000, dur_sec=0.3)
    eng = QwenTTSEngine(runtime_dir=tmp_path / "rt", language="ZH", worker_client=fake)
    svc = TTSService(eng, realtime=False, tts_tier="xhigh")
    out = await svc.speak("你好", "happy", "v1", 1.0, False, True, "normal", 0.85)
    assert out["ok"] is True
    assert out["voice"] == "v1"
    assert out["emotion_intensity"] == pytest.approx(0.85)
    await svc.close()

    # P2-7: verify_release_root checks runtime/app/bootstrap_qwen_tts.ps1 when runtime/app exists
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "build_windows_release_r3",
        Path(__file__).resolve().parents[1] / "scripts" / "build_windows_release.py",
    )
    assert spec is not None and spec.loader is not None
    bwr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bwr)

    rel = tmp_path / "OpenVTS-Live"
    rel.mkdir()
    (rel / "OpenVTS-Live.exe").write_bytes(b"exe")
    (rel / "data").mkdir()
    (rel / "skills").mkdir()
    (rel / "runtime" / "app").mkdir(parents=True)
    probs = bwr.verify_release_root(rel)
    assert any("bootstrap_qwen_tts.ps1" in p for p in probs)
    (rel / "runtime" / "app" / "bootstrap_qwen_tts.ps1").write_text("# ok\n", encoding="utf-8")
    assert bwr.verify_release_root(rel) == []


def test_round4_hardware_gate_enforcement_factory_and_settings_ui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.storage import hardware as hw
    from openvts_live.storage.repository import AssetRepository

    monkeypatch.delenv(hw.HARDWARE_TIER_GATE_OVERRIDE_ENV, raising=False)

    rtx_4060 = hw.probe_hardware(
        adapters=[
            hw.RawAdapterDescriptor(
                name="NVIDIA GeForce RTX 4060",
                vendor_id=0x10DE,
                dedicated_vram_bytes=8192 * 1024 * 1024,
            )
        ],
        cpu_cores=8,
        ram_mb=16384,
    )
    gtx_1660 = hw.probe_hardware(
        adapters=[
            hw.RawAdapterDescriptor(
                name="NVIDIA GeForce GTX 1660 SUPER",
                vendor_id=0x10DE,
                dedicated_vram_bytes=6144 * 1024 * 1024,
            )
        ],
        cpu_cores=8,
        ram_mb=16384,
    )
    cpu_only = hw.probe_hardware(adapters=[], cpu_cores=8, ram_mb=16384)

    cfg = AppConfig()
    cfg.audio.tts_runtime_dir = str(tmp_path / "rt")
    cfg.audio.tts_tier = "xhigh"

    # RTX 4060 8G: xhigh downgrades to high (highest implemented allowed tier on 6-11 GB GPUs)
    from openvts_live.tts.cosyvoice_engine import CosyVoiceTTSEngine

    eng_4060 = create_tts_engine(cfg.audio, hardware_report=rtx_4060)
    assert isinstance(eng_4060, CosyVoiceTTSEngine)
    assert eng_4060.requested_device == "gpu"

    # GTX 1660 SUPER: xhigh & medium downgrade to low CPU
    eng_1660 = create_tts_engine(cfg.audio, hardware_report=gtx_1660)
    assert isinstance(eng_1660, OpenVoiceMixerTTSEngine)
    assert eng_1660.requested_device == "cpu"

    # CPU-only: xhigh downgrades to low CPU
    eng_cpu = create_tts_engine(cfg.audio, hardware_report=cpu_only)
    assert isinstance(eng_cpu, OpenVoiceMixerTTSEngine)
    assert eng_cpu.requested_device == "cpu"

    # Override env var allows xhigh even on CPU-only
    monkeypatch.setenv(hw.HARDWARE_TIER_GATE_OVERRIDE_ENV, "1")
    eng_ov = create_tts_engine(cfg.audio, hardware_report=cpu_only)
    assert isinstance(eng_ov, QwenTTSEngine)
    monkeypatch.delenv(hw.HARDWARE_TIER_GATE_OVERRIDE_ENV, raising=False)

    # resolve_allowed_tts_tier contract checks
    eff, dg, rsn = hw.resolve_allowed_tts_tier("xhigh", hardware_report=rtx_4060)
    assert eff == "high" and dg is True and "11.0 GB" in rsn
    eff2, dg2, rsn2 = hw.resolve_allowed_tts_tier("medium", hardware_report=gtx_1660)
    assert eff2 == "low" and dg2 is True and "GTX" in rsn2

    # SettingsDialog disables restricted combo items & auto-downgrades saved xhigh config
    pytest.importorskip("PySide6")
    from PySide6.QtGui import QStandardItemModel
    from PySide6.QtWidgets import QApplication

    from openvts_live.ui.widgets.settings_dialog import SettingsDialog

    _ = QApplication.instance() or QApplication([])
    monkeypatch.setattr(hw, "probe_hardware", lambda **_kw: rtx_4060)

    repo = AssetRepository(tmp_path / "data")
    saved_cfg = AppConfig()
    saved_cfg.audio.tts_tier = "xhigh"
    repo.save_config(saved_cfg)

    dlg = SettingsDialog(repo)
    try:
        assert dlg.tts_tier_combo.currentData() == "high"
        assert dlg.tts_tier_notice_label.isHidden() is False
        assert "11.0 GB" in dlg.tts_tier_notice_label.text()
        model = dlg.tts_tier_combo.model()
        assert isinstance(model, QStandardItemModel)
        by_key = {
            str(dlg.tts_tier_combo.itemData(i)): model.item(i)
            for i in range(dlg.tts_tier_combo.count())
        }
        assert by_key["low"] is not None and by_key["low"].isEnabled() is True
        assert by_key["medium"] is not None and by_key["medium"].isEnabled() is True
        assert by_key["high"] is not None and by_key["high"].isEnabled() is True
        assert by_key["xhigh"] is not None and by_key["xhigh"].isEnabled() is False
    finally:
        dlg.close()

    # Orchestrator.refresh_tts_capabilities downgrades xhigh -> high on RTX 4060 8G
    from openvts_live.runtime.orchestrator import LiveSessionOrchestrator

    orch = LiveSessionOrchestrator.__new__(LiveSessionOrchestrator)
    orch.config = AppConfig()
    orch.config.audio.tts_tier = "xhigh"

    class _DummyTTS:
        def __init__(self) -> None:
            self.tier = "low"

        def set_tts_tier(self, t: str) -> None:
            self.tier = t

    rebuilt_caps: list[Any] = []
    orch.tts_service = _DummyTTS()  # type: ignore[assignment]
    orch._rebuild_stage_tools = lambda *, tts_capabilities=None: rebuilt_caps.append(  # type: ignore[method-assign]
        tts_capabilities
    )
    orch.refresh_tts_capabilities("xhigh")
    assert orch.config.audio.tts_tier == "high"
    assert orch.tts_service.tier == "high"  # type: ignore[attr-defined]
    assert rebuilt_caps and rebuilt_caps[0].tier == "high"
    assert rebuilt_caps[0].supports_native_emotion is True


def test_round5_p1_r4_1_running_view_uses_effective_tier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from openvts_live.storage import hardware as hw
    from openvts_live.storage.builtins import ensure_builtin_assets
    from openvts_live.storage.repository import AssetRepository
    from openvts_live.tts.capabilities import get_tts_capabilities
    from openvts_live.ui.widgets import running_view as rv_mod

    monkeypatch.delenv(hw.HARDWARE_TIER_GATE_OVERRIDE_ENV, raising=False)
    rtx_4060 = hw.probe_hardware(
        adapters=[
            hw.RawAdapterDescriptor(
                name="NVIDIA GeForce RTX 4060",
                vendor_id=0x10DE,
                dedicated_vram_bytes=8192 * 1024 * 1024,
            )
        ],
        cpu_cores=8,
        ram_mb=16384,
    )
    monkeypatch.setattr(hw, "probe_hardware", lambda **_kw: rtx_4060)
    monkeypatch.setattr(
        rv_mod,
        "get_voice_model_readiness",
        lambda *_a, **_kw: {"tts_ready": True, "stt_ready": True},
    )

    _ = QApplication.instance() or QApplication([])
    repo = AssetRepository(tmp_path / "rv_r5")
    ensure_builtin_assets(repo)
    ui_cfg = repo.load_config()
    ui_cfg.audio.tts_tier = "xhigh"
    ui_cfg.audio.tts_runtime_dir = str(tmp_path / "rt_no_qwen")
    repo.save_config(ui_cfg)

    # Case 1: tts_service=None -> RunningView falls back to resolve_allowed_tts_tier
    rv_none = rv_mod.RunningViewWidget(repo, tts_service=None)
    try:
        rv_none.refresh_status()
        assert "高档" in rv_none.tts_tier_badge.text()
        assert "超高档" not in rv_none.tts_tier_badge.text()
        assert rv_none._tts_ready is True
        hints: list[str] = []
        monkeypatch.setattr(rv_none, "set_status_hint", lambda msg, **_kw: hints.append(msg))
        rv_none._on_test_speak()
        assert not any("尚未安装" in h for h in hints)
    finally:
        rv_none.close()

    # Case 2: downgraded TTSService attached -> RunningView reads live _tts_capabilities.tier
    class _DowngradedSvc:
        def __init__(self) -> None:
            self._tts_capabilities = get_tts_capabilities("medium")
            self._synthesizer = None

        def set_speaking_state_callback(self, *_a: Any, **_kw: Any) -> None:
            return None

        def set_subtitle_callback(self, *_a: Any, **_kw: Any) -> None:
            return None

        def set_lipsync_callback(self, *_a: Any, **_kw: Any) -> None:
            return None

        def speak(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {"ok": True}

    rv_svc = rv_mod.RunningViewWidget(repo, tts_service=_DowngradedSvc())
    try:
        rv_svc.refresh_status()
        assert "中档" in rv_svc.tts_tier_badge.text()
        assert "超高档" not in rv_svc.tts_tier_badge.text()
        assert rv_svc._tts_ready is True
    finally:
        rv_svc.close()


def test_round5_p2_1_cancel_during_delayed_client_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    import time

    from openvts_live.tts import qwen_tts_engine as qe_mod

    started = threading.Event()
    request_calls: list[dict[str, Any]] = []

    class _SlowCtorClient:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            started.set()
            time.sleep(0.25)

        def request(self, payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            request_calls.append(payload)
            return {"ok": True}

        def cancel_inflight(self) -> None:
            return None

        def close(self) -> None:
            return None

    monkeypatch.setattr(
        qe_mod,
        "qwen_tts_runtime_status",
        lambda *_a, **_kw: {"ready": True, "python_exe": sys.executable, "hf_endpoint": ""},
    )
    monkeypatch.setattr(qe_mod.models, "find_model", lambda *_args: tmp_path)
    monkeypatch.setattr(qe_mod, "SubprocessQwenWorkerClient", _SlowCtorClient)

    eng = QwenTTSEngine(runtime_dir=tmp_path / "rt")
    results: list[Any] = []

    def _run() -> None:
        results.append(eng.synthesize("你好"))

    th = threading.Thread(target=_run)
    th.start()
    assert started.wait(timeout=1.0)
    eng.cancel_inflight()
    th.join(timeout=2.0)
    assert not th.is_alive()
    assert results and results[0].engine_name == ENGINE_NAME_FALLBACK
    assert request_calls == []
    eng.close()


def test_round5_p2_2_cli_mcp_and_web_align_effective_tier() -> None:
    import ast

    cli_text = (Path(__file__).resolve().parents[1] / "src" / "openvts_live" / "cli.py").read_text(
        encoding="utf-8"
    )
    assert cli_text.count("hw_report = probe_hardware()") >= 2
    tree = ast.parse(cli_text)
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "create_tts_engine"
    ]
    assert len(calls) >= 2
    for call in calls:
        assert len(call.args) >= 1
        assert ast.unparse(call.args[0]) == "audio_cfg"
        kw = {k.arg: ast.unparse(k.value) for k in call.keywords if k.arg is not None}
        assert kw.get("hardware_report") == "hw_report"
        assert kw.get("features_dir") == "frozen_features_dir(data_dir)"
    assert cli_text.count("tts_tier=effective_tier") >= 3


def test_qwen_runtime_status_rejects_mismatched_stamp_python_exe(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    venv_dir = rt / "qwen_tts_venv"
    py_exe = venv_dir / "Scripts" / "python.exe"
    py_exe.parent.mkdir(parents=True)
    py_exe.write_bytes(b"")

    other_py = tmp_path / "other_venv" / "Scripts" / "python.exe"
    other_py.parent.mkdir(parents=True)
    other_py.write_bytes(b"")

    (venv_dir / QWEN_READY_STAMP_FILENAME).write_text(
        json.dumps(
            {
                "ready": True,
                "python_exe": str(other_py),
                "gpu_backend": "rocm",
                "gpu_name": "AMD Radeon AI PRO R9700",
            }
        ),
        encoding="utf-8",
    )
    status = qwen_tts_runtime_status(rt)
    assert status["ready"] is False

    # Matching normalized path succeeds.
    (venv_dir / QWEN_READY_STAMP_FILENAME).write_text(
        json.dumps(
            {
                "ready": True,
                "python_exe": str(py_exe).upper() if sys.platform == "win32" else str(py_exe),
                "gpu_backend": "rocm",
                "gpu_name": "AMD Radeon AI PRO R9700",
            }
        ),
        encoding="utf-8",
    )
    assert qwen_tts_runtime_status(rt)["engine_ready"] is True
