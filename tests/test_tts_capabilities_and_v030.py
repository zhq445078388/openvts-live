"""Focused v0.3.0 tests: 3-tier TTSCapabilities, dynamic LLM gating, legacy migration, UI."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import yaml

from openvts_live import __version__
from openvts_live.llm.agent import LiveAgent, build_default_stage_tools
from openvts_live.llm.client import LLMResponse, ToolCall
from openvts_live.models.assets import VoicePack, VoiceTrack, VoiceTrackSourceType
from openvts_live.models.config import AppConfig
from openvts_live.storage.builtins import ensure_builtin_assets
from openvts_live.storage.model_downloader import voicelab_runtime_status
from openvts_live.storage.repository import AssetRepository
from openvts_live.tts.capabilities import (
    TTS_CAPABILITIES,
    build_tts_speak_tool_description,
    format_tts_prompt_guidance,
    get_tts_capabilities,
)
from openvts_live.tts.cosyvoice3_engine import CosyVoice3TTSEngine
from openvts_live.tts.engine import SynthesizedAudio
from openvts_live.tts.factory import create_tts_engine
from openvts_live.tts.service import TTSService
from openvts_live.tts.voicemixer_engine import OpenVoiceMixerTTSEngine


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


class _RecordingLLM:
    def __init__(self) -> None:
        self.seen_messages: list[Any] = []
        self.seen_tools: list[Any] = []

    async def complete(
        self,
        messages: list[Any],
        *,
        tools: list[Any] | None = None,
        **_kwargs: Any,
    ) -> LLMResponse:
        self.seen_messages.append(messages)
        self.seen_tools.append(tools)
        return LLMResponse(text="好的", tool_calls=[], usage={})


class _ChunkCountSynth:
    def __init__(self) -> None:
        self.texts: list[str] = []

    async def synthesize_async(
        self,
        text: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        emotion: str | None = None,
    ) -> SynthesizedAudio:
        _ = (voice_profile, voice_id, speed, pitch_shift, emotion)
        self.texts.append(text)
        sr = 22050
        samples = np.zeros(int(0.05 * sr), dtype=np.float32)
        return SynthesizedAudio(samples=samples, sample_rate=sr, duration_sec=0.05, text=text)


def test_version_is_075() -> None:
    assert __version__ == "0.7.8"


def test_tts_capabilities_matrix_and_factory_fallback(tmp_path: Path) -> None:
    low = get_tts_capabilities("low")
    med = get_tts_capabilities("medium")
    high = get_tts_capabilities("high")

    assert low.implemented is True
    assert low.supports_native_emotion is False
    assert low.supports_inline_emotion_tag is False
    assert low.supports_streaming is True
    assert low.supported_languages == ("ZH", "EN")

    assert med.implemented is True
    assert med.supports_streaming is True
    assert med.supports_native_emotion is False
    assert med.supports_inline_emotion_tag is False
    assert high.implemented is True
    assert high.supports_native_emotion is True
    assert high.supports_inline_emotion_tag is True
    assert high.supports_streaming is True
    assert high.supports_rich_text_prosody is True
    assert high.supports_speech_styles is True
    assert high.supports_pitch_shift is True
    assert high.supports_speed_control is True
    assert high.supports_multitrack_voice_blend is True
    assert high.supports_zero_shot_clone is True
    assert set(TTS_CAPABILITIES.keys()) == {"low", "medium", "high", "xhigh"}

    # Low tier uses CPU; medium and high tiers target GPU on an 8 GB RTX 4060.
    rtx_4060_report = {
        "best_gpu": {
            "name": "NVIDIA GeForce RTX 4060",
            "vendor": "NVIDIA",
            "dedicated_vram_mb": 8192,
            "is_discrete": True,
            "is_virtual_filtered": False,
        },
        "cpu_cores": 8,
        "ram_mb": 16384,
    }
    cfg = AppConfig()
    cfg.audio.tts_runtime_dir = str(tmp_path / "rt")
    cfg.audio.tts_tier = "low"
    from openvts_live.tts.gpt_sovits_engine import GptSovitsV2ProPlusEngine

    eng_low = create_tts_engine(cfg.audio, hardware_report=rtx_4060_report)
    assert isinstance(eng_low, GptSovitsV2ProPlusEngine)
    assert eng_low.requested_device == "cpu"
    assert eng_low.precision == "fp32"

    cfg.audio.tts_tier = "medium"
    eng_med = create_tts_engine(cfg.audio, hardware_report=rtx_4060_report)
    assert isinstance(eng_med, GptSovitsV2ProPlusEngine)
    assert eng_med.requested_device == "gpu"
    assert eng_med.precision == "fp32"

    cfg.audio.tts_tier = "high"
    eng = create_tts_engine(cfg.audio, hardware_report=rtx_4060_report)
    assert isinstance(eng, CosyVoice3TTSEngine)
    assert eng.requested_device == "vulkan"
    assert eng.language == "ZH"


@pytest.mark.asyncio
async def test_live_agent_dynamic_schema_and_prompt_gating() -> None:
    # Low tier: hides emotion property and <情绪=...> guidance from LLM.
    tts_low = _StubTTS()
    reg_low = build_default_stage_tools(tts_backend=tts_low, tts_tier="low")
    speak_low = next(d for d in reg_low.list_definitions() if d.name == "tts_speak")
    assert "emotion" not in speak_low.parameters["properties"]
    assert "emotion_intensity" not in speak_low.parameters["properties"]
    assert "<情绪=" not in speak_low.description
    assert "情绪=" not in speak_low.description
    # Updated truthful contract explicitly states lack of native emotion instead of hiding it.
    assert "no native emotion/intensity" in speak_low.description.lower()
    assert "ZH/EN" in speak_low.description

    llm_low = _RecordingLLM()
    agent_low = LiveAgent(llm_low, reg_low, tts_tier="low")  # type: ignore[arg-type]
    await agent_low.run_turn("你好", system_prompt="你是主播小璃。")
    sys_low = llm_low.seen_messages[0][0].content
    assert "不支持原生情感合成" in sys_low
    assert "仅退化为固定程序韵律" in sys_low
    assert "不按强度缩放" in sys_low
    assert "参数会被忽略" in sys_low
    assert "vts_set_emotion" in sys_low

    # Even if a caller passes emotion into low tier tool handler, it is dropped cleanly.
    await reg_low.invoke("tts_speak", {"text": "你好", "emotion": "happy"})
    assert tts_low.calls[-1]["emotion"] is None

    # High tier: unlocks emotion property and <情绪=...> guidance automatically.
    tts_high = _StubTTS()
    reg_high = build_default_stage_tools(tts_backend=tts_high, tts_tier="high")
    speak_high = next(d for d in reg_high.list_definitions() if d.name == "tts_speak")
    assert "emotion" in speak_high.parameters["properties"]
    assert "emotion_intensity" in speak_high.parameters["properties"]
    assert "情绪=" in speak_high.description
    assert "情绪=" in build_tts_speak_tool_description(get_tts_capabilities("high"))
    assert "支持音量/速度/音调/情绪" in format_tts_prompt_guidance(get_tts_capabilities("high"))

    llm_high = _RecordingLLM()
    agent_high = LiveAgent(llm_high, reg_high, tts_tier="high")  # type: ignore[arg-type]
    await agent_high.run_turn("你好", system_prompt="你是主播小璃。")
    sys_high = llm_high.seen_messages[0][0].content
    assert "原生情感合成" in sys_high
    assert "请勿使用 <情绪=...>" not in sys_high
    assert "emotion" in sys_high.lower()
    await reg_high.invoke(
        "tts_speak", {"text": "你好", "emotion": "happy", "emotion_intensity": 0.9}
    )
    assert tts_high.calls[-1]["emotion"] == "happy"
    assert tts_high.calls[-1]["emotion_intensity"] == pytest.approx(0.9)
    assert ToolCall(id="1", name="tts_speak", arguments={"text": "hi"}).name == "tts_speak"


@pytest.mark.asyncio
async def test_tts_service_respects_supports_streaming_flag() -> None:
    text = "第一句话有点长，中间带着停顿，然后接着说完第二句话！第三句话也来凑个热闹。"

    from dataclasses import replace

    from openvts_live.tts.playback import AudioPlayer

    synth_nonstream = _ChunkCountSynth()
    svc_nonstream = TTSService(
        synth_nonstream, player=AudioPlayer(headless=True), realtime=False, tts_tier="low"
    )
    svc_nonstream._tts_capabilities = replace(
        svc_nonstream._tts_capabilities, supports_streaming=False
    )
    await svc_nonstream.speak(text, wait_done=True)
    await svc_nonstream.close()
    assert len(synth_nonstream.texts) == 1

    synth_low = _ChunkCountSynth()
    svc_low = TTSService(
        synth_low, player=AudioPlayer(headless=True), realtime=False, tts_tier="low"
    )
    await svc_low.speak(text, wait_done=True)
    await svc_low.close()
    assert len(synth_low.texts) >= 2

    synth_high = _ChunkCountSynth()
    svc_high = TTSService(
        synth_high, player=AudioPlayer(headless=True), realtime=False, tts_tier="high"
    )
    await svc_high.speak(text, wait_done=True)
    await svc_high.close()
    assert len(synth_high.texts) >= 2


def test_legacy_config_and_kokoro_voice_id_migration(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "audio": {
                    "tts_engine": "zipvoice",
                    "tts_models_dir": "./data/models/kokoro",
                    "zipvoice_models_dir": "./data/models/zipvoice",
                    "voice_templates_dir": "./data/voice_templates",
                    "zipvoice_num_steps": 6,
                    "tts_silence_scale": 0.25,
                    "tts_speed_multiplier": 1.15,
                }
            }
        ),
        encoding="utf-8",
    )
    loaded = AppConfig.load_yaml(cfg_path)
    assert loaded.audio.tts_tier == "low"
    assert loaded.audio.tts_language == "ZH"
    assert loaded.audio.tts_speed_multiplier == pytest.approx(1.15)

    repo = AssetRepository(tmp_path / "data")
    legacy_pack = VoicePack(
        id="vp_legacy_01",
        name="旧声线",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="zf_028",
                weight=1.0,
            )
        ],
    )
    repo.save_voice_pack(legacy_pack)
    reloaded = repo.get_voice_pack("vp_legacy_01")
    assert reloaded is not None
    assert reloaded.tracks[0].voice_id == "melo_zh_ZH"


def test_engine_set_language_and_postprocess_options() -> None:
    from openvts_live.tts.gpt_sovits_engine import GptSovitsV2ProPlusEngine
    from openvts_live.tts.postprocess import normalize_postprocess_options

    # 0.7.8: retired OpenVoiceMixerTTSEngine is unavailable and no longer manages postprocess.
    legacy = OpenVoiceMixerTTSEngine(language="ZH")
    assert legacy.is_real_model_ready() is False
    assert not hasattr(legacy, "set_postprocess_options")

    # Active GPT-SoVITS v2ProPlus engine supports ZH/EN, preserves legacy JP for explicit
    # rejection, and rejects unsupported languages; postprocess options normalize cleanly.
    eng = GptSovitsV2ProPlusEngine(language="ZH", postprocess_options={"fade": False})
    assert eng.set_language("EN") == "EN"
    assert eng.language == "EN"
    assert eng.set_language("jp") == "JP"
    assert eng.language == "JP"
    with pytest.raises(ValueError, match="Unsupported"):
        eng.set_language("FR")
    opts = normalize_postprocess_options(eng.postprocess_options)
    assert opts["fade"] is False
    assert opts["limiter"] is True


def test_voicelab_runtime_status_and_ui_smoke(tmp_path: Path) -> None:
    rt = tmp_path / "tts_runtime"
    assert voicelab_runtime_status(rt)["ready"] is False
    (rt / "checkpoints" / "converter").mkdir(parents=True)
    (rt / "checkpoints" / "base_speakers" / "ses").mkdir(parents=True)
    (rt / "checkpoints" / "converter" / "config.json").write_text("{}", encoding="utf-8")
    (rt / "checkpoints" / "converter" / "checkpoint.pth").write_bytes(b"ckpt")
    (rt / "checkpoints" / "base_speakers" / "ses" / "zh.pth").write_bytes(b"se")
    (rt / "checkpoints" / "base_speakers" / "ses" / "en-default.pth").write_bytes(b"se")
    (rt / ".voicelab_ready.json").write_text('{"ready": true}', encoding="utf-8")
    # 0.7.8: legacy OpenVoice V2 checkpoints/stamp never report ready=True.
    status = voicelab_runtime_status(rt)
    assert status["ready"] is False
    assert status["removed"] is True
    assert status["languages_ready"]["ZH"] is False
    assert status["languages_ready"]["EN"] is False
    assert "JP" not in status["languages_ready"]

    # UI smoke test with REAL ask_confirm signature (cancel_text kwarg!)
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from openvts_live.ui.widgets.settings_dialog import SettingsDialog
    from openvts_live.ui.widgets.voice_picker import VoiceMixerDialog

    app = QApplication.instance() or QApplication([])
    repo = AssetRepository(tmp_path / "ui_data")
    ensure_builtin_assets(repo)

    dlg = SettingsDialog(repo)
    assert dlg.tts_tier_combo.count() == 4
    assert dlg.tts_language_combo.count() == 2
    assert len(dlg._postprocess_checks) == 5
    with patch("PySide6.QtWidgets.QMessageBox.exec", return_value=0):
        dlg._on_voicelab_install_clicked()
    dlg.close()

    mixer = VoiceMixerDialog(repo)
    assert "GPT-SoVITS v2ProPlus" not in mixer.blend_tip_label.text()
    assert "GPT-SoVITS v2ProPlus" in mixer.blend_tip_label.toolTip()
    assert "OpenVoice V2 + MeloTTS" not in mixer.blend_tip_label.toolTip()
    assert "12 轨" in mixer.blend_tip_label.text()
    mixer.close()
    app.processEvents()
    _ = asyncio.get_event_loop_policy()
    _ = SimpleNamespace(ok=True)


def test_packaged_layout_resolves_vendor_and_bootstrap_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulated packaged layout resolves runtime/app/vendor/voice-mixer & bootstrap script."""
    import sys

    from openvts_live.storage import runtime_paths as rp

    app_dir = tmp_path / "runtime" / "app"
    vendor_engine = app_dir / "vendor" / "voice-mixer" / "voicelab" / "engine.py"
    vendor_engine.parent.mkdir(parents=True)
    vendor_engine.write_text("# stub\n", encoding="utf-8")
    bootstrap = app_dir / "bootstrap_voicelab.ps1"
    bootstrap.write_text("# stub\n", encoding="utf-8")

    fake_exe = tmp_path / "runtime" / "python" / "python.exe"
    fake_exe.parent.mkdir(parents=True)
    fake_exe.write_bytes(b"")
    fake_site_mod = (
        tmp_path
        / "runtime"
        / "python"
        / "Lib"
        / "site-packages"
        / "openvts_live"
        / "storage"
        / "rp.py"
    )
    fake_site_mod.parent.mkdir(parents=True)
    fake_site_mod.write_text("", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rp, "__file__", str(fake_site_mod))
    monkeypatch.setattr(sys, "executable", str(fake_exe))

    # Case 1: voice-mixer / bootstrap_voicelab resolvers are removed in 0.7.8
    monkeypatch.setenv("OPENVTS_APP_ROOT", str(tmp_path))
    assert not hasattr(rp, "resolve_vendor_voicemixer_dir")
    assert not hasattr(rp, "resolve_bootstrap_voicelab_script")
    assert OpenVoiceMixerTTSEngine().is_real_model_ready() is False

    # Case 2: without OPENVTS_APP_ROOT, resolvers remain absent
    monkeypatch.delenv("OPENVTS_APP_ROOT", raising=False)
    assert not hasattr(rp, "resolve_vendor_voicemixer_dir")
    assert not hasattr(rp, "resolve_bootstrap_voicelab_script")


@pytest.mark.asyncio
async def test_orchestrator_wires_tts_tier_and_refreshes_capabilities(tmp_path: Path) -> None:
    import openvts_live.runtime.orchestrator as orch_mod
    from openvts_live.models.assets import CharacterPreset, RolePersona
    from openvts_live.models.config import LLMConfig, LLMProtocol

    def _make_orch(tier: str) -> Any:
        cfg = AppConfig(
            data_dir=str(tmp_path / tier),
            llm=LLMConfig(
                provider_id="deepseek",
                protocol=LLMProtocol.OPENAI_CHAT,
                base_url="https://mock.llm.local/v1",
                api_key="k",
            ),
        )
        cfg.audio.tts_tier = tier  # type: ignore[assignment]
        synth = _ChunkCountSynth()
        tts = TTSService(synth, realtime=False, tts_tier=tier)  # type: ignore[arg-type]
        persona = RolePersona(id="p1", name="小璃")
        preset = CharacterPreset(
            id="pre1",
            name="小璃",
            persona_id="p1",
            voice_pack_id="v1",
            long_term_vault_id="vt1",
        )
        mem = orch_mod.MemoryService(base_dir=tmp_path / tier)
        llm = _RecordingLLM()
        orch = orch_mod.LiveSessionOrchestrator(
            config=cfg,
            preset=preset,
            persona=persona,
            memory_service=mem,
            llm_client=llm,  # type: ignore[arg-type]
            tts_service=tts,
        )
        return orch, mem, tts

    orch_high, mem_high, tts_high = _make_orch("high")
    try:
        assert orch_high.agent.tts_capabilities.tier == "high"
        speak_high = next(
            d for d in orch_high.tool_registry.list_definitions() if d.name == "tts_speak"
        )
        assert "emotion" in speak_high.parameters["properties"]
        assert "情绪=" in speak_high.description

        # Dynamically downgrade to low
        orch_high.refresh_tts_capabilities("low")
        assert orch_high.agent.tts_capabilities.tier == "low"
        assert tts_high._tts_capabilities.tier == "low"
        speak_low = next(
            d for d in orch_high.tool_registry.list_definitions() if d.name == "tts_speak"
        )
        assert "emotion" not in speak_low.parameters["properties"]
    finally:
        await orch_high.close()
        await mem_high.close()
        await tts_high.close()


def test_voicelab_hf_endpoint_propagation_respects_user_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.tts.voicemixer_engine import _configure_voicelab_env

    rt = tmp_path / "rt"
    rt.mkdir()
    (rt / ".voicelab_ready.json").write_text(
        '{"ready": true, "hf_endpoint": "https://hf-mirror.com"}',
        encoding="utf-8",
    )

    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    _configure_voicelab_env(rt)
    import os

    assert os.environ.get("HF_ENDPOINT") == "https://hf-mirror.com"

    # Explicit user HF_ENDPOINT must never be overridden.
    monkeypatch.setenv("HF_ENDPOINT", "https://custom.mirror.example")
    _configure_voicelab_env(rt)
    assert os.environ.get("HF_ENDPOINT") == "https://custom.mirror.example"


def test_launch_app_set_tts_engine_tiers_and_bundle_selection(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import importlib.util
    import json

    launcher_path = Path(__file__).resolve().parents[1] / "scripts" / "launch_app.py"
    spec = importlib.util.spec_from_file_location("ovts_launch_app_v030_test", launcher_path)
    assert spec is not None and spec.loader is not None
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)

    data_dir = tmp_path / "data"
    for tier in ("low", "medium", "high"):
        rc = launcher.main(["--set-tts-engine", tier, "--data-dir", str(data_dir)])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert payload["status"] == "ok"
        assert payload["tts_tier"] == tier
        assert AppConfig.load_yaml(data_dir / "config.yaml").audio.tts_tier == tier

    with pytest.raises(SystemExit) as exc_info:
        launcher.main(["--set-tts-engine", "kokoro", "--data-dir", str(data_dir)])
    assert exc_info.value.code == 2

    with pytest.raises(ValueError, match="不支持的语音模型"):
        launcher.normalize_model_bundle_selection("tts")


def test_resolve_console_python_exe_and_worker_normalizes_pythonw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    import threading

    from openvts_live.storage.runtime_paths import resolve_console_python_exe
    from openvts_live.ui.widgets import settings_dialog as sd

    py_dir = tmp_path / "py"
    py_dir.mkdir()
    pyw = py_dir / "pythonw.exe"
    py = py_dir / "python.exe"
    pyw.write_bytes(b"")
    py.write_bytes(b"")

    assert resolve_console_python_exe(pyw) == str(py)
    assert resolve_console_python_exe(py) == str(py)

    # Without sibling python.exe, fall back gracefully to the original path.
    orphan_dir = tmp_path / "orphan"
    orphan_dir.mkdir()
    orphan_pyw = orphan_dir / "pythonw.exe"
    orphan_pyw.write_bytes(b"")
    assert resolve_console_python_exe(orphan_pyw) == str(orphan_pyw)

    # _VoiceLabInstallWorker normalizes pythonw.exe -> python.exe even for direct callers.
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    _ = QApplication.instance() or QApplication([])
    captured: dict[str, Any] = {}

    class _FakeProc:
        def __init__(self, cmd: list[str], **_kwargs: Any) -> None:
            captured["cmd"] = list(cmd)
            self.stdout = iter([])

        def poll(self) -> int:
            return 0

        def wait(self) -> int:
            return 0

    script_stub = tmp_path / "bootstrap_voicelab.ps1"
    script_stub.write_text("# stub\n", encoding="utf-8")
    monkeypatch.setattr(sd, "_resolve_bootstrap_voicelab_script", lambda: script_stub)
    monkeypatch.setattr(subprocess, "Popen", _FakeProc)

    worker = sd._VoiceLabInstallWorker(
        runtime_dir=str(tmp_path / "rt"),
        python_exe=str(pyw),
        cancel_event=threading.Event(),
    )
    results: list[object] = []
    worker.completed.connect(results.append)
    worker.run()
    assert "cmd" in captured
    py_idx = captured["cmd"].index("-PythonExe") + 1
    assert Path(captured["cmd"][py_idx]) == py
    assert results and isinstance(results[0], dict)


def test_bootstrap_voicelab_checkonly_normalizes_pythonw_live(tmp_path: Path) -> None:
    import json
    import os
    import shutil
    import subprocess

    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "bootstrap_voicelab.ps1"
    pyw_raw = os.environ.get("OPENVTS_TEST_PYTHONW_EXE", "").strip()
    ws_pyw = Path(pyw_raw) if pyw_raw else None
    if ws_pyw is None or not ws_pyw.is_file() or ws_pyw.name.lower() != "pythonw.exe":
        pytest.skip(
            "set OPENVTS_TEST_PYTHONW_EXE to a local private pythonw.exe for live normalization check"
        )

    shells = [s for s in ("powershell.exe", "pwsh") if shutil.which(s)]
    assert shells
    for shell in shells:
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
                str(tmp_path / "rt"),
                "-PythonExe",
                str(ws_pyw),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        assert res.returncode == 1, res.stdout + res.stderr
        assert "null-valued expression" not in (res.stdout + res.stderr).lower()
        assert "不能对 Null" not in (res.stdout + res.stderr)
        payload = json.loads(res.stdout.strip().splitlines()[-1])
        assert payload["ready"] is False
        assert payload["removed"] is True


