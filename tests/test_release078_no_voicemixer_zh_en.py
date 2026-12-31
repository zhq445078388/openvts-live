"""0.7.8 release contract tests: no vendor/voice-mixer, 4-tier ZH/EN routing,
explicit JP unsupported behavior without silent downgrade, and OpenVoice-free fallbacks.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from openvts_live.models.config import AudioConfig
from openvts_live.storage import runtime_paths
from openvts_live.storage.model_downloader import voicelab_runtime_status
from openvts_live.storage.voicemixer_catalog import (
    VOICEMIXER_PRESETS,
    filter_voicemixer_presets,
    get_voicemixer_preset,
    is_unsupported_jp_preset_id,
)
from openvts_live.tts.capabilities import TTS_CAPABILITIES
from openvts_live.tts.cosyvoice3_engine import CosyVoice3TTSEngine
from openvts_live.tts.engine import (
    SUPPORTED_TTS_LANGUAGES,
    UNSUPPORTED_JP_TTS_MESSAGE,
    is_unsupported_jp_language,
    normalize_tts_language,
)
from openvts_live.tts.factory import create_tts_engine
from openvts_live.tts.gpt_sovits_engine import GptSovitsV2ProPlusEngine
from openvts_live.tts.indextts25_engine import Indextts25TTSEngine
from openvts_live.tts.voicemixer_engine import OpenVoiceMixerTTSEngine


def test_no_vendor_voicemixer_import_or_runtime_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delitem(sys.modules, "voicelab", raising=False)
    monkeypatch.delitem(sys.modules, "openvoice", raising=False)
    monkeypatch.delitem(sys.modules, "melo", raising=False)

    assert not hasattr(runtime_paths, "resolve_vendor_voicemixer_dir")
    assert not hasattr(runtime_paths, "resolve_bootstrap_voicelab_script")

    legacy = OpenVoiceMixerTTSEngine(runtime_dir=tmp_path / "rt")
    assert legacy.is_real_model_ready() is False
    out = legacy.synthesize("你好")
    assert len(out.samples) == 0
    assert out.blend_fallback_reason

    st = voicelab_runtime_status(tmp_path / "rt", verify_deps=True)
    assert st["ready"] is False
    assert st.get("removed") is True
    assert "voicelab" not in sys.modules
    assert "openvoice" not in sys.modules
    assert "melo" not in sys.modules


def test_four_tier_routing_stays_zh_en_and_avoids_openvoice(tmp_path: Path) -> None:
    fake_hw: dict[str, Any] = {
        "best_gpu": {
            "name": "NVIDIA GeForce RTX 4070",
            "vendor": "NVIDIA",
            "is_discrete": True,
            "is_virtual_filtered": False,
            "vram_mb": 16384,
            "dedicated_vram_mb": 16384,
        },
        "cpu_cores": 8,
        "ram_mb": 32768,
        "tier_restrictions": {},
    }

    for tier, expected_cls in (
        ("low", GptSovitsV2ProPlusEngine),
        ("medium", GptSovitsV2ProPlusEngine),
        ("high", CosyVoice3TTSEngine),
        ("xhigh", Indextts25TTSEngine),
    ):
        for lang in ("ZH", "EN"):
            cfg = AudioConfig(
                tts_tier=tier,  # type: ignore[arg-type]
                tts_language=lang,  # type: ignore[arg-type]
                tts_runtime_dir=str(tmp_path / f"rt_{tier}_{lang}"),
            )
            eng = create_tts_engine(cfg, hardware_report=fake_hw)
            assert isinstance(eng, expected_cls)
            assert not isinstance(eng, OpenVoiceMixerTTSEngine)
            if tier == "low":
                assert eng.tier == "low"
                assert eng.device == "cpu"
            elif tier == "medium":
                assert eng.tier == "medium"
                assert eng.device == "gpu"
            elif tier == "high":
                assert eng._device_preference == "vulkan"
            elif tier == "xhigh":
                assert eng._device_preference == "cpu"

    # Honest hardware downgrade: insufficient RAM still downgrades xhigh -> high.
    low_ram_hw = dict(fake_hw, ram_mb=4096)
    downgraded = create_tts_engine(
        AudioConfig(tts_tier="xhigh", tts_language="ZH", tts_runtime_dir=str(tmp_path / "rt_low_ram")),
        hardware_report=low_ram_hw,
    )
    assert isinstance(downgraded, CosyVoice3TTSEngine)


def test_zh_en_only_catalog_capabilities_and_mcp_filter(tmp_path: Path) -> None:
    from openvts_live.mcp_server.admin_providers import RepositoryWorkspaceAssetBackend
    from openvts_live.storage.repository import AssetRepository

    assert SUPPORTED_TTS_LANGUAGES == ("ZH", "EN")
    for tier, caps in TTS_CAPABILITIES.items():
        assert set(caps.supported_languages) == {"ZH", "EN"}, f"tier {tier} must be ZH/EN only"
        assert "OpenVoice" not in caps.label_zh

    assert len(VOICEMIXER_PRESETS) == 6
    assert get_voicemixer_preset("melo_jp_JP") is None
    assert is_unsupported_jp_preset_id("melo_jp_JP") is True
    assert {p.language for p in filter_voicemixer_presets()} == {"ZH", "EN"}

    # Invoke real MCP workspace backend for voice_list_builtin_catalog
    backend = RepositoryWorkspaceAssetBackend(AssetRepository(tmp_path / "mcp_data"))
    all_resp = backend.list_builtin_voice_catalog()
    assert all_resp["count"] == 6
    assert {v["language"] for v in all_resp["voices"]} == {"zh", "en"}
    zh_resp = backend.list_builtin_voice_catalog(language="zh")
    assert zh_resp["count"] > 0 and all(v["language"] == "zh" for v in zh_resp["voices"])
    en_resp = backend.list_builtin_voice_catalog(language="en")
    assert en_resp["count"] > 0 and all(v["language"] == "en" for v in en_resp["voices"])
    for jp_code in ("jp", "JP", "ja", "ja-JP"):
        with pytest.raises(ValueError, match="Japanese is not supported"):
            backend.list_builtin_voice_catalog(language=jp_code)


@pytest.mark.asyncio
async def test_legacy_jp_config_loads_safely_and_explicitly_rejects_synthesis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.storage import voice_env_guard as veg
    from openvts_live.tts.cosyvoice3_engine import OpenVoiceNeutralReferenceGenerator

    # Legacy AudioConfig with JP / ja / ja-JP must preserve JP (never silently coerce to ZH)
    for jp_code in ("JP", "ja", "ja-JP"):
        cfg = AudioConfig(tts_tier="low", tts_language=jp_code, tts_runtime_dir=str(tmp_path / "rt"))  # type: ignore[arg-type]
        assert cfg.tts_language == "JP"
        assert normalize_tts_language(jp_code) == "JP"
        assert is_unsupported_jp_language(jp_code) is True

    # GPT-SoVITS (low/medium) raises explicit error on both synthesize and neutral anchor
    for jp_code in ("JP", "ja", "ja-JP"):
        gsv = GptSovitsV2ProPlusEngine(runtime_dir=tmp_path / "rt", tier="low", language=jp_code)
        with pytest.raises(RuntimeError, match="日语"):
            gsv.synthesize("こんにちは")
        with pytest.raises(RuntimeError, match="日语"):
            gsv.synthesize_neutral_anchor("こんにちは", None)

    # Neutral reference bridge also rejects JP / ja / ja-JP rather than coercing to ZH
    bridge = OpenVoiceNeutralReferenceGenerator(runtime_dir=tmp_path / "rt")
    for jp_code in ("JP", "ja", "ja-JP"):
        with pytest.raises(RuntimeError, match="日语"):
            bridge.generate_neutral_reference(
                "こんにちは",
                out_wav=tmp_path / "ref.wav",
                out_meta=tmp_path / "ref.json",
                language=jp_code,
            )

    # CosyVoice3 (high) returns explicit error (no silent fallback to ZH or OpenVoice)
    cv3 = CosyVoice3TTSEngine(runtime_dir=tmp_path / "rt", language="JP")
    cv3_out = cv3.synthesize("こんにちは")
    assert len(cv3_out.samples) == 0
    assert cv3_out.blend_fallback_reason == UNSUPPORTED_JP_TTS_MESSAGE
    assert cv3._get_fallback_engine() is None

    # IndexTTS 2.5 (xhigh) returns explicit error (no silent fallback to ZH or OpenVoice)
    idx = Indextts25TTSEngine(runtime_dir=tmp_path / "rt", language="JP")
    idx_out = idx.synthesize("こんにちは")
    assert len(idx_out.samples) == 0
    assert idx_out.blend_fallback_reason == UNSUPPORTED_JP_TTS_MESSAGE
    assert idx._get_fallback_engine() is None

    # All four tiers in voice_env_guard consistently mark JP / ja-JP as degraded & unsupported
    data_dir = tmp_path / "guard_data"
    (data_dir / "tts_runtime" / "indextts25").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(veg, "_safe_call_gpt_sovits_status", lambda _rt, **_kw: {"ready": True, "weights_ready": True, "code_ready": True})
    monkeypatch.setattr(veg, "_safe_call_cosyvoice3_status", lambda _rt: {"ready": True, "ggml_backend": "vulkan", "has_vulkan_dll": True})
    monkeypatch.setattr(veg, "_safe_call_indextts25_status", lambda _rt, **_kw: {"ready": True, "backend": "cpu", "root_dir": str(data_dir / "tts_runtime" / "indextts25")})
    for tier in ("low", "medium", "high", "xhigh"):
        res = veg.check_tier_readiness(tier, data_dir, audio_config=AudioConfig(tts_tier=tier, tts_language="ja-JP"))  # type: ignore[arg-type]
        assert res["status"] == veg.STATUS_DEGRADED, tier
        assert res["detail"]["language_supported"] is False, tier
        assert res["detail"]["jp_unsupported"] is True, tier
        assert any("日语" in r for r in res["reasons"]), tier


def test_high_and_xhigh_failure_fallback_never_uses_openvoice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    from openvts_live.storage import cosyvoice3_assets
    from openvts_live.tts.engine import SynthesizedAudio

    cv3 = CosyVoice3TTSEngine(runtime_dir=tmp_path / "rt", language="ZH")
    idx = Indextts25TTSEngine(runtime_dir=tmp_path / "rt", language="ZH")

    # When no fallback engine is ready, both return None (never OpenVoiceMixerTTSEngine)
    monkeypatch.setattr(GptSovitsV2ProPlusEngine, "is_real_model_ready", lambda self: False)
    monkeypatch.setattr(CosyVoice3TTSEngine, "is_real_model_ready", lambda self: False)
    monkeypatch.setattr(cosyvoice3_assets, "is_cosyvoice3_ready", lambda _rt: False)
    assert cv3._get_fallback_engine() is None
    assert idx._get_fallback_engine() is None

    # When GPT-SoVITS is ready, high and xhigh fall back to GPT-SoVITS and refresh language on ZH <-> EN switch
    monkeypatch.setattr(GptSovitsV2ProPlusEngine, "is_real_model_ready", lambda self: True)
    seen_langs: list[str] = []

    def _fake_gsv_synth(self: GptSovitsV2ProPlusEngine, text: str, **_kw: Any) -> SynthesizedAudio:
        seen_langs.append(self.language)
        return SynthesizedAudio(
            samples=np.full(240, 0.1, dtype=np.float32),
            sample_rate=24000,
            duration_sec=0.01,
            text=text,
            engine_name=self.engine_name,
        )

    monkeypatch.setattr(GptSovitsV2ProPlusEngine, "synthesize", _fake_gsv_synth)
    cv3_fb = cv3._get_fallback_engine(language="ZH")
    idx_fb = idx._get_fallback_engine(language="ZH")
    assert isinstance(cv3_fb, GptSovitsV2ProPlusEngine)
    assert isinstance(idx_fb, GptSovitsV2ProPlusEngine)
    assert not isinstance(cv3_fb, OpenVoiceMixerTTSEngine)
    assert not isinstance(idx_fb, OpenVoiceMixerTTSEngine)
    assert cv3_fb.language == "ZH"
    assert idx_fb.language == "ZH"

    # Switch ZH -> EN -> ZH on cached fallback and execute fallback synthesis
    cv3.set_language("EN")
    out_cv3_en = cv3._fallback_synthesize("Hello world.", voice_profile=None, voice_id=None, speed=1.0, pitch_shift=0.0, emotion=None, language="EN")
    assert out_cv3_en.samples.size > 0
    assert cv3_fb.language == "EN"
    cv3.set_language("ZH")
    out_cv3_zh = cv3._fallback_synthesize("你好世界", voice_profile=None, voice_id=None, speed=1.0, pitch_shift=0.0, emotion=None, language="ZH")
    assert out_cv3_zh.samples.size > 0
    assert cv3_fb.language == "ZH"

    idx.set_language("EN")
    out_idx_en = idx._fallback_synthesize("Hello world.", voice_profile=None, voice_id=None, speed=1.0, pitch_shift=0.0, emotion=None)
    assert out_idx_en.samples.size > 0
    assert idx_fb.language == "EN"
    idx.set_language("ZH")
    out_idx_zh = idx._fallback_synthesize("你好世界", voice_profile=None, voice_id=None, speed=1.0, pitch_shift=0.0, emotion=None)
    assert out_idx_zh.samples.size > 0
    assert idx_fb.language == "ZH"
    assert seen_langs == ["EN", "ZH", "EN", "ZH"]


def test_packaged_four_tier_status_and_install_final_probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util
    import shutil
    import zipfile

    repo_root = Path(__file__).resolve().parents[1]
    pkg_root = tmp_path / "LitePack"
    app_dir = pkg_root / "runtime" / "app"
    app_dir.mkdir(parents=True)
    launcher_copy = app_dir / "launch_app.py"
    shutil.copy2(repo_root / "scripts" / "launch_app.py", launcher_copy)

    # Build a real bundled wheel from src/openvts_live without network
    wheel_path = app_dir / "openvts_live-0.7.8-py3-none-any.whl"
    src_pkg = repo_root / "src" / "openvts_live"
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for py_file in src_pkg.rglob("*.py"):
            arcname = f"openvts_live/{py_file.relative_to(src_pkg).as_posix()}"
            zf.write(py_file, arcname)

    monkeypatch.delenv("OPENVTS_APP_ROOT", raising=False)
    saved_sys_path = list(sys.path)
    saved_openvts_mods = {k: v for k, v in sys.modules.items() if k == "openvts_live" or k.startswith("openvts_live.")}
    try:
        spec = importlib.util.spec_from_file_location("ovts_packaged_tier_probe_test", launcher_copy)
        assert spec is not None and spec.loader is not None
        launcher_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launcher_mod)
        assert launcher_mod.IS_PACKAGED is True

        # Isolated loader must resolve sibling download_sources without sys.path pollution
        before_path = list(sys.path)
        gsv_iso = launcher_mod._load_storage_module("gpt_sovits_assets")
        assert hasattr(gsv_iso, "gpt_sovits_runtime_status")
        assert sys.path == before_path

        # All 4 tiers build_voice_tier_status & --check-only must succeed (status='ok', never No module named download_sources)
        data_dir = pkg_root / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        for tier in ("low", "medium", "high", "xhigh"):
            st = launcher_mod.build_voice_tier_status(data_dir, tier=tier)
            assert st["status"] == "ok", (tier, st)
            assert st["tts_tier"] == tier
            assert st["supported_languages"] == ["ZH", "EN"]
            assert "download_sources" not in str(st.get("error") or "")

        # Ready model reuse & post-install final status via _run_install_voice_tier
        ready_flag = {"ready": False}
        import openvts_live.storage.cosyvoice3_assets as cv3_assets

        monkeypatch.setattr(
            cv3_assets,
            "cosyvoice3_runtime_status",
            lambda _rt: {"ready": ready_flag["ready"], "summary_zh": "高档已就绪" if ready_flag["ready"] else "高档未安装"},
        )
        monkeypatch.setattr(
            cv3_assets,
            "install_cosyvoice3_assets",
            lambda _rt, progress_callback=None: ready_flag.__setitem__("ready", True),
        )
        assert launcher_mod._run_install_voice_tier(data_dir, tier="high", check_only=True) == 1
        assert launcher_mod._run_install_voice_tier(data_dir, tier="high", check_only=False, json_progress=True) == 0
        assert launcher_mod._run_install_voice_tier(data_dir, tier="high", check_only=True) == 0
    finally:
        sys.path[:] = saved_sys_path
        for k in list(sys.modules):
            if k == "openvts_live" or k.startswith("openvts_live."):
                sys.modules.pop(k, None)
        sys.modules.update(saved_openvts_mods)


def test_launcher_routes_voice_install_to_current_tier_and_keeps_splash_draggable() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    launcher_src = (
        repo_root / "packaging" / "windows" / "launcher" / "OpenVTSLauncher.cs"
    ).read_text(encoding="utf-8")

    # Never invokes legacy bootstrap_voicelab.ps1 or mentions OpenVoice V2
    assert "bootstrap_voicelab.ps1" not in launcher_src
    assert "OpenVoice V2" not in launcher_src

    # Verify real invocation contract: checkArgs & installArgs pass activeTier via CreateConsolePsi -> CreatePsi -> ApplyEnvironment
    check_idx = launcher_src.index("List<string> checkArgs = new List<string>")
    install_idx = launcher_src.index("List<string> installArgs = new List<string>", check_idx)
    check_block = launcher_src[check_idx : check_idx + 420]
    install_block = launcher_src[install_idx : install_idx + 420]
    assert '"--install-voice-tier", "--voice-tier", activeTier' in check_block
    assert '"--check-only"' in check_block
    assert "ChildCommands.CreateConsolePsi(layout, checkArgs, mirrorMode)" in check_block
    assert '"--install-voice-tier", "--voice-tier", activeTier' in install_block
    assert '"--mirror-mode", mirrorMode' in install_block
    assert "ChildCommands.CreateConsolePsi(layout, installArgs, mirrorMode)" in install_block
    assert "GPT-SoVITS v2ProPlus" in launcher_src
    assert "CosyVoice3-0.5B-2512" in launcher_src
    assert "IndexTTS 2.5 Q8_0" in launcher_src
    assert "当前运行环境尚未就绪或缺少安装入口" in launcher_src

    # Preserves SplashForm draggable behavior and non-TopMost window
    assert "EnableDrag(this)" in launcher_src
    assert "EnableDrag(iconBox)" in launcher_src
    assert "TopMost = true" not in launcher_src


def test_bootstrap_voicelab_retired_guard_preserves_legacy_data() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script_src = (repo_root / "scripts" / "bootstrap_voicelab.ps1").read_text(encoding="utf-8-sig")
    assert "0.7.8 移除" in script_src
    assert "Remove-Item" not in script_src
    assert "myshell-ai/OpenVoice" not in script_src
    assert "unidic" not in script_src.lower()


def test_build_script_never_stages_or_requires_vendor_voicemixer() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    build_src = (repo_root / "scripts" / "build_windows_release.py").read_text(encoding="utf-8")
    assert 'staged_app / "vendor" / "voice-mixer"' not in build_src
    assert '"voicelab" / "engine.py"' not in build_src
    assert "lite release must not bundle runtime/app/vendor/voice-mixer" in build_src


def test_gpt_sovits_concurrent_close_and_stale_worker_ownership(tmp_path: Path) -> None:
    import threading

    closed_workers: list[str] = []

    class _DummyWorker:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def close(self) -> None:
            closed_workers.append(self.tag)

    eng1 = GptSovitsV2ProPlusEngine(runtime_dir=tmp_path / "rt", tier="low", language="ZH")
    eng2 = GptSovitsV2ProPlusEngine(runtime_dir=tmp_path / "rt", tier="low", language="ZH")
    w1 = _DummyWorker("w1")
    w2 = _DummyWorker("w2")
    eng1._worker = w1
    eng2._worker = w2

    threads = [threading.Thread(target=eng1.close) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    assert eng1._closed is True
    assert eng1._worker is None
    assert closed_workers == ["w1"]
    # Closing stale instance eng1 must never touch eng2's owned worker.
    assert eng2._closed is False
    assert eng2._worker is w2
    eng2.close()
    assert closed_workers == ["w1", "w2"]


def test_voice_tier_status_and_install_cli_reject_legacy_jp_consistently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util

    from openvts_live.storage import (
        cosyvoice3_assets,
        gpt_sovits_assets,
        gpt_sovits_installer,
        indextts25_assets,
    )

    repo_root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "ovts_launch_app_jp_status_test", repo_root / "scripts" / "launch_app.py"
    )
    assert spec is not None and spec.loader is not None
    launcher_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher_mod)

    monkeypatch.setattr(
        gpt_sovits_assets,
        "gpt_sovits_runtime_status",
        lambda *_a, **_kw: {
            "ready": True,
            "weights_ready": True,
            "code_ready": True,
            "summary_zh": "GPT-SoVITS v2ProPlus 已就绪",
        },
    )
    monkeypatch.setattr(
        cosyvoice3_assets,
        "cosyvoice3_runtime_status",
        lambda *_a, **_kw: {
            "ready": True,
            "ggml_backend": "vulkan",
            "has_vulkan_dll": True,
            "summary_zh": "CosyVoice3 量化版已就绪",
        },
    )
    monkeypatch.setattr(
        indextts25_assets,
        "indextts25_runtime_status",
        lambda rt, **_kw: {
            "ready": True,
            "status": "pass",
            "backend": "cpu",
            "root_dir": str(Path(rt) / "indextts25"),
            "summary_zh": "IndexTTS 2.5 Q8_0 已就绪",
        },
    )
    install_calls: list[str] = []
    monkeypatch.setattr(
        gpt_sovits_installer,
        "install_gpt_sovits_assets",
        lambda *_a, **_kw: install_calls.append("gpt_sovits"),
    )
    monkeypatch.setattr(
        cosyvoice3_assets,
        "install_cosyvoice3_assets",
        lambda *_a, **_kw: install_calls.append("cosyvoice3"),
    )
    monkeypatch.setattr(
        indextts25_assets,
        "install_indextts25_assets",
        lambda *_a, **_kw: install_calls.append("indextts25"),
    )

    from types import SimpleNamespace

    fake_downloader = SimpleNamespace(
        BUNDLES_BY_ID={
            "sensevoice": SimpleNamespace(
                label_zh="听音识别", kind="stt", target="stt", archive_size=2000
            ),
            "silero_vad": SimpleNamespace(
                label_zh="听音识别", kind="vad", target="stt", archive_size=500
            ),
        },
        get_voice_model_readiness=lambda *_a, **_kw: {
            "tts_ready": False,
            "stt_ready": True,
            "vad_ready": True,
            "all_ready": False,
            "missing_bundles": [],
            "summary_zh": "听音识别已就绪",
            "tts_status_zh": "未下载",
            "stt_status_zh": "已就绪",
        },
    )
    orig_load_storage = launcher_mod._load_storage_module
    monkeypatch.setattr(
        launcher_mod,
        "_load_storage_module",
        lambda name: fake_downloader if name == "model_downloader" else orig_load_storage(name),
    )

    printed: list[dict[str, Any]] = []
    monkeypatch.setattr(launcher_mod, "_print_json_line", lambda obj: printed.append(dict(obj)))

    forbidden_reinstall_phrases = ("尚未安装", "请安装", "重新安装", "重新下载")

    for tier in ("low", "medium", "high", "xhigh"):
        for raw_lang in ("ZH", "EN", "JP", "ja-JP"):
            data_dir = tmp_path / f"cli_{tier}_{raw_lang.replace('-', '_')}"
            (data_dir / "tts_runtime" / "indextts25").mkdir(parents=True, exist_ok=True)
            (data_dir / "config.yaml").write_text(
                f"audio:\n  tts_tier: {tier}\n  tts_language: {raw_lang}\n",
                encoding="utf-8",
            )

            st = launcher_mod.build_voice_tier_status(data_dir, tier=tier)
            zv = launcher_mod.build_zipvoice_status(data_dir)
            ms = launcher_mod.build_model_status(data_dir)

            printed.clear()
            rc_check = launcher_mod._run_install_voice_tier(
                data_dir, tier=tier, check_only=True
            )
            assert len(printed) == 1, (tier, raw_lang, printed)
            check_payload = printed[-1]

            printed.clear()
            install_calls.clear()
            rc_install = launcher_mod._run_install_voice_tier(
                data_dir, tier=tier, check_only=False, json_progress=True
            )
            done_events = [ev for ev in printed if ev.get("type") == "done"]
            assert len(done_events) == 1, (tier, raw_lang, printed)
            done_payload = done_events[-1]

            if raw_lang in ("ZH", "EN"):
                assert st["status"] == "ok", (tier, raw_lang, st)
                assert st["ready"] is True, (tier, raw_lang, st)
                assert st["assets_ready"] is True, (tier, raw_lang, st)
                assert st["language_supported"] is True, (tier, raw_lang, st)
                assert st["jp_unsupported"] is False, (tier, raw_lang, st)
                assert zv["ready"] is True, (tier, raw_lang, zv)
                assert zv["language_supported"] is True, (tier, raw_lang, zv)
                assert ms["status"] == "ok", (tier, raw_lang, ms)
                assert ms["ready"] is True, (tier, raw_lang, ms)
                assert ms["tts_ready"] is True, (tier, raw_lang, ms)
                assert ms["assets_ready"] is True, (tier, raw_lang, ms)
                assert ms["language_supported"] is True, (tier, raw_lang, ms)
                assert ms["jp_unsupported"] is False, (tier, raw_lang, ms)
                assert ms["tts_tier"] == tier, (tier, raw_lang, ms)
                assert ms["tts_engine"] == tier, (tier, raw_lang, ms)
                assert ms["all_ready"] is True, (tier, raw_lang, ms)
                assert rc_check == 0, (tier, raw_lang, check_payload)
                assert check_payload["ready"] is True
                assert check_payload["assets_ready"] is True
                assert check_payload["checkpoints_ready"] is True
                assert check_payload["language_supported"] is True
                assert rc_install == 0, (tier, raw_lang, done_payload)
                assert len(install_calls) == 1, (tier, raw_lang, install_calls)
                assert done_payload["success"] is True
                assert done_payload["ready"] is True
                assert done_payload["language_supported"] is True
            else:
                for label_name, payload in (
                    ("status", st),
                    ("zipvoice_status", zv),
                    ("check_only", check_payload),
                ):
                    assert payload["status"] == "unsupported_language", (tier, raw_lang, label_name, payload)
                    assert payload["ready"] is False, (tier, raw_lang, label_name, payload)
                    assert payload["assets_ready"] is True, (tier, raw_lang, label_name, payload)
                    assert payload["dependency_ready"] is True, (tier, raw_lang, label_name, payload)
                    assert payload["tier_status"]["ready"] is True, (tier, raw_lang, label_name, payload)
                    assert payload["language_supported"] is False, (tier, raw_lang, label_name, payload)
                    assert payload["jp_unsupported"] is True, (tier, raw_lang, label_name, payload)
                    assert payload["tts_language"] == "JP", (tier, raw_lang, label_name, payload)
                    summary = str(payload.get("summary_zh") or "")
                    assert "日语" in summary and "ZH" in summary and "EN" in summary, (tier, raw_lang, label_name, summary)
                    for bad in forbidden_reinstall_phrases:
                        assert bad not in summary, (tier, raw_lang, label_name, bad, summary)

                assert ms["status"] == "unsupported_language", (tier, raw_lang, ms)
                assert ms["ready"] is False, (tier, raw_lang, ms)
                assert ms["tts_ready"] is False, (tier, raw_lang, ms)
                assert ms["assets_ready"] is True, (tier, raw_lang, ms)
                assert ms["language_supported"] is False, (tier, raw_lang, ms)
                assert ms["jp_unsupported"] is True, (tier, raw_lang, ms)
                assert ms["all_ready"] is False, (tier, raw_lang, ms)
                assert ms["tts_tier"] == tier, (tier, raw_lang, ms)
                assert ms["tts_engine"] == tier, (tier, raw_lang, ms)

                assert rc_check == 1, (tier, raw_lang, check_payload)
                assert check_payload["checkpoints_ready"] is True
                assert rc_install == 1, (tier, raw_lang, done_payload)
                assert install_calls == [], (tier, raw_lang, install_calls)
                assert done_payload["success"] is False
                assert done_payload["ready"] is False
                assert done_payload["assets_ready"] is True
                assert done_payload["language_supported"] is False
                assert done_payload["jp_unsupported"] is True
                assert done_payload["status"] == "unsupported_language"
                done_msg = str(done_payload.get("message") or "")
                assert "日语" in done_msg and "ZH" in done_msg and "EN" in done_msg
                for bad in forbidden_reinstall_phrases:
                    assert bad not in done_msg, (tier, raw_lang, bad, done_msg)


def test_settings_dialog_and_preflight_four_tiers_reject_legacy_jp_offscreen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        QApplication([])

    from openvts_live.storage import (
        cosyvoice3_assets,
        gpt_sovits_assets,
        indextts25_assets,
    )
    from openvts_live.storage import (
        voice_env_guard as veg,
    )
    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui.widgets import preflight_panel as pp_mod
    from openvts_live.ui.widgets import settings_dialog as sd_mod

    def gsv_ok(*_a: Any, **_kw: Any) -> dict[str, Any]:
        return {
            "ready": True,
            "weights_ready": True,
            "code_ready": True,
            "reason_zh": "GPT-SoVITS v2ProPlus 已就绪",
        }

    def c3_ok(*_a: Any, **_kw: Any) -> dict[str, Any]:
        return {
            "ready": True,
            "ggml_backend": "vulkan",
            "has_vulkan_dll": True,
            "summary_zh": "CosyVoice3 量化版已就绪",
        }

    def idx_ok(rt: Any, **_kw: Any) -> dict[str, Any]:
        return {
            "ready": True,
            "status": "pass",
            "backend": "cpu",
            "root_dir": str(Path(rt or ".") / "indextts25"),
            "summary_zh": "IndexTTS 2.5 Q8_0 已就绪",
        }
    def deps_ok(*_a: Any, **_kw: Any) -> dict[str, Any]:
        return {"status": "pass", "missing": []}

    try:
        from tests._voice_private_python import (
            install_fake_gpu_torch_for_host,
            install_valid_private_python,
            patch_gpu_hardware,
        )
    except ImportError:
        from _voice_private_python import (
            install_fake_gpu_torch_for_host,
            install_valid_private_python,
            patch_gpu_hardware,
        )

    monkeypatch.delenv("OPENVTS_APP_ROOT", raising=False)
    patch_gpu_hardware(monkeypatch, vendor="AMD")
    monkeypatch.setattr(gpt_sovits_assets, "gpt_sovits_runtime_status", gsv_ok)
    monkeypatch.setattr(cosyvoice3_assets, "cosyvoice3_runtime_status", c3_ok)
    monkeypatch.setattr(indextts25_assets, "indextts25_runtime_status", idx_ok)
    monkeypatch.setattr(indextts25_assets, "diagnose_indextts25_private_deps", deps_ok)
    monkeypatch.setattr(sd_mod, "indextts25_runtime_status", idx_ok)
    monkeypatch.setattr(sd_mod, "diagnose_indextts25_private_deps", deps_ok)
    monkeypatch.setattr(veg, "_safe_call_gpt_sovits_status", gsv_ok)
    monkeypatch.setattr(veg, "_safe_call_cosyvoice3_status", c3_ok)
    monkeypatch.setattr(veg, "_safe_call_indextts25_status", idx_ok)

    confirm_calls: list[tuple[str, str]] = []
    start_install_calls: list[tuple[str, bool]] = []
    monkeypatch.setattr(
        sd_mod,
        "ask_confirm",
        lambda _parent, title, body, **_kw: (confirm_calls.append((title, body)) or False),
    )
    monkeypatch.setattr(
        sd_mod.SettingsDialog,
        "_start_voicelab_install",
        lambda self, *, tier=None, license_acknowledged=False: start_install_calls.append(
            (str(tier), bool(license_acknowledged))
        ),
    )

    for tier in ("low", "medium", "high", "xhigh"):
        for raw_lang in ("ZH", "EN", "JP", "ja-JP"):
            install_root = tmp_path / f"ui_{tier}_{raw_lang.replace('-', '_')}"
            install_valid_private_python(install_root)
            install_fake_gpu_torch_for_host(install_root)
            data_dir = install_root / "data"
            (data_dir / "tts_runtime" / "indextts25").mkdir(parents=True, exist_ok=True)
            (data_dir / "config.yaml").write_text(
                f"audio:\n  tts_tier: {tier}\n  tts_language: {raw_lang}\n",
                encoding="utf-8",
            )
            repo = AssetRepository(data_dir)
            dlg = sd_mod.SettingsDialog(repo)
            try:
                tier_idx = dlg.tts_tier_combo.findData(tier)
                if tier_idx >= 0:
                    dlg.tts_tier_combo.setCurrentIndex(tier_idx)
                st = dlg._refresh_voicelab_status()
                badge_text = dlg.voicelab_status_badge.text()
                badge_tip = dlg.voicelab_status_badge.toolTip()
                badge_style = dlg.voicelab_status_badge.styleSheet()

                pf_ready, pf_reason = pp_mod.tts_tier_runtime_ready(
                    tier, repo.load_config().audio, data_dir=data_dir, install_root=install_root
                )

                if raw_lang in ("ZH", "EN"):
                    assert st["ready"] is True, (tier, raw_lang, st)
                    assert st["assets_ready"] is True, (tier, raw_lang, st)
                    assert st["language_supported"] is True, (tier, raw_lang, st)
                    assert st["jp_unsupported"] is False, (tier, raw_lang, st)
                    assert "已就绪" in badge_text, (tier, raw_lang, badge_text)
                    assert badge_style == sd_mod.READY_BADGE_STYLE, (tier, raw_lang)
                    assert pf_ready is True, (tier, raw_lang, pf_reason)
                else:
                    assert dlg.tts_language_combo.currentData() == "JP", (tier, raw_lang)
                    assert st["ready"] is False, (tier, raw_lang, st)
                    assert st["assets_ready"] is True, (tier, raw_lang, st)
                    assert st["language_supported"] is False, (tier, raw_lang, st)
                    assert st["jp_unsupported"] is True, (tier, raw_lang, st)
                    assert st["status"] == "unsupported_language", (tier, raw_lang, st)
                    assert "已就绪" not in badge_text, (tier, raw_lang, badge_text)
                    assert "日语（JP）暂不支持" in badge_text, (tier, raw_lang, badge_text)
                    assert badge_style == sd_mod.MISSING_BADGE_STYLE, (tier, raw_lang)
                    assert "暂不开放日语" in badge_tip, (tier, raw_lang, badge_tip)
                    assert "重新安装" not in badge_tip, (tier, raw_lang, badge_tip)
                    assert pf_ready is False, (tier, raw_lang, pf_reason)
                    assert "日语" in pf_reason, (tier, raw_lang, pf_reason)
                    confirm_calls.clear()
                    start_install_calls.clear()
                    dlg.voicelab_install_btn.click()
                    assert confirm_calls == [], (tier, raw_lang, confirm_calls)
                    assert start_install_calls == [], (tier, raw_lang, start_install_calls)
            finally:
                dlg.close()
                dlg.deleteLater()


def test_qt_jp_rejection_button_routing_four_tiers_and_zh_en_install_offscreen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real Qt button click routing: JP/ja-JP never triggers install; ZH/EN missing assets still can."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        QApplication([])

    from openvts_live.storage import (
        cosyvoice3_assets,
        gpt_sovits_assets,
        indextts25_assets,
    )
    from openvts_live.storage import (
        voice_env_guard as veg,
    )
    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui import window as win_mod
    from openvts_live.ui.widgets import preflight_panel as pp_mod
    from openvts_live.ui.widgets import settings_dialog as sd_mod

    assets_state = {"ready": True}

    def _gsv_status(*_a: Any, **_kw: Any) -> dict[str, Any]:
        ok = bool(assets_state["ready"])
        return {
            "ready": ok,
            "weights_ready": ok,
            "code_ready": ok,
            "reason_zh": "GPT-SoVITS v2ProPlus 已就绪" if ok else "GPT-SoVITS v2ProPlus 尚未安装",
        }

    def _c3_status(*_a: Any, **_kw: Any) -> dict[str, Any]:
        ok = bool(assets_state["ready"])
        return {
            "ready": ok,
            "ggml_backend": "vulkan",
            "has_vulkan_dll": ok,
            "summary_zh": "CosyVoice3 量化版已就绪" if ok else "CosyVoice3 量化版尚未安装",
        }

    def _idx_status(rt: Any = None, **_kw: Any) -> dict[str, Any]:
        ok = bool(assets_state["ready"])
        return {
            "ready": ok,
            "status": "pass" if ok else "missing",
            "backend": "cpu",
            "root_dir": str(Path(rt or ".") / "indextts25"),
            "summary_zh": "IndexTTS 2.5 Q8_0 已就绪" if ok else "IndexTTS 2.5 Q8_0 尚未安装",
        }

    def deps_ok(*_a: Any, **_kw: Any) -> dict[str, Any]:
        return {"status": "pass", "missing": []}

    try:
        from tests._voice_private_python import install_valid_private_python
    except ImportError:
        from _voice_private_python import install_valid_private_python

    monkeypatch.delenv("OPENVTS_APP_ROOT", raising=False)
    monkeypatch.setattr(gpt_sovits_assets, "gpt_sovits_runtime_status", _gsv_status)
    monkeypatch.setattr(cosyvoice3_assets, "cosyvoice3_runtime_status", _c3_status)
    monkeypatch.setattr(indextts25_assets, "indextts25_runtime_status", _idx_status)
    monkeypatch.setattr(indextts25_assets, "diagnose_indextts25_private_deps", deps_ok)
    monkeypatch.setattr(sd_mod, "indextts25_runtime_status", _idx_status)
    monkeypatch.setattr(sd_mod, "diagnose_indextts25_private_deps", deps_ok)
    monkeypatch.setattr(veg, "_safe_call_gpt_sovits_status", _gsv_status)
    monkeypatch.setattr(veg, "_safe_call_cosyvoice3_status", _c3_status)
    monkeypatch.setattr(veg, "_safe_call_indextts25_status", _idx_status)
    monkeypatch.setattr(
        sd_mod.SettingsDialog,
        "_voice_runtime_probe_gate",
        lambda self, runtime_dir=None: {"blocked": False},
    )

    hw_report = {
        "recommended_tier": "xhigh",
        "allowed_tiers": ["low", "medium", "high", "xhigh"],
        "tier_restrictions": {},
        "gpu_name": "RTX 4070",
        "gpu_vram_gb": 12.0,
        "ram_gb": 32.0,
    }

    confirm_calls: list[tuple[str, str]] = []
    start_install_calls: list[tuple[str, bool]] = []
    prompt_install_calls: list[dict[str, Any]] = []

    def _spy_ask_confirm(_parent: Any, title: str, body: str, **_kw: Any) -> bool:
        confirm_calls.append((title, body))
        return False

    monkeypatch.setattr(sd_mod, "ask_confirm", _spy_ask_confirm)
    monkeypatch.setattr(
        sd_mod.SettingsDialog,
        "_start_voicelab_install",
        lambda self, *, tier=None, license_acknowledged=False: start_install_calls.append(
            (str(tier), bool(license_acknowledged))
        ),
    )
    monkeypatch.setattr(
        win_mod,
        "prompt_and_install_voice_engine",
        lambda *_a, **kw: (prompt_install_calls.append(dict(kw)) or (False, "blocked")),
    )

    # 1. All 4 tiers x (JP, ja-JP) with assets ready: real button clicks never install or confirm.
    assets_state["ready"] = True
    for tier in ("low", "medium", "high", "xhigh"):
        for raw_lang in ("JP", "ja-JP"):
            install_root = tmp_path / f"click_jp_{tier}_{raw_lang.replace('-', '_')}"
            install_valid_private_python(install_root)
            data_dir = install_root / "data"
            (data_dir / "tts_runtime" / "indextts25").mkdir(parents=True, exist_ok=True)
            (data_dir / "config.yaml").write_text(
                f"audio:\n  tts_tier: {tier}\n  tts_language: {raw_lang}\n",
                encoding="utf-8",
            )
            repo = AssetRepository(data_dir)

            # PreflightCheckPanel real button click
            panel = pp_mod.PreflightCheckPanel(
                repo,
                async_check=False,
                route_to_settings=False,
                hardware_report=hw_report,
            )
            install_emits: list[str] = []
            settings_emits: list[str] = []
            panel.install_tts_requested.connect(
                lambda _ie=install_emits: _ie.append("install_tts")
            )
            panel.open_settings_requested.connect(
                lambda tab, _se=settings_emits: _se.append(str(tab))
            )
            try:
                panel._apply_snapshot(
                    {
                        "llm_state": "ok",
                        "tts_tier_ready": False,
                        "tts_ready": False,
                        "stt_ready": True,
                        "tts_tier_effective": tier,
                        "tts_tier_raw": tier,
                        "tts_recommended_tier": tier,
                        "tts_allowed_tiers": ["low", "medium", "high", "xhigh"],
                        "tts_tier_restrictions": {},
                        "voice_env_guard": {
                            "status": "degraded",
                            "language_supported": False,
                            "jp_unsupported": True,
                            "reasons": ["当前版本暂不支持日语"],
                            "actions": ["请切换为 ZH 或 EN"],
                        },
                    }
                )
                tts_row = panel._rows["tts"]
                assert tts_row.action_btn.text() == "切换语言 / 检查", (tier, raw_lang)
                tts_row.action_btn.click()
                assert install_emits == [], (tier, raw_lang, install_emits)
                assert settings_emits == ["voice:language"], (tier, raw_lang, settings_emits)
            finally:
                panel.close()
                panel.deleteLater()

            # Window direct TTS install callback early-returns on JP without prompting install
            prompt_install_calls.clear()
            dummy_win = type(
                "_DummyWin",
                (),
                {
                    "repo": repo,
                    "_hardware_report": hw_report,
                    "_voice_runtime_probe_gate": lambda self, _a: {"blocked": False},
                    "_is_tier_runtime_ready": lambda self, _t, _a: (False, "unsupported"),
                    "_voice_data_dir": lambda self, _dd=data_dir: _dd,
                },
            )()
            res = win_mod.OpenVTSMainWindow._prompt_direct_tts_install(dummy_win, parent=None, tier=tier)
            assert res is False, (tier, raw_lang)
            assert prompt_install_calls == [], (tier, raw_lang, prompt_install_calls)

            # SettingsDialog real button click: read-only check + focus language, zero confirm/install
            confirm_calls.clear()
            start_install_calls.clear()
            dlg = sd_mod.SettingsDialog(repo)
            try:
                tier_idx = dlg.tts_tier_combo.findData(tier)
                if tier_idx >= 0:
                    dlg.tts_tier_combo.setCurrentIndex(tier_idx)
                dlg._refresh_voicelab_status()
                dlg.voicelab_install_btn.click()
                assert confirm_calls == [], (tier, raw_lang, confirm_calls)
                assert start_install_calls == [], (tier, raw_lang, start_install_calls)
                assert "日语" in dlg.voicelab_progress_label.text(), (
                    tier,
                    raw_lang,
                    dlg.voicelab_progress_label.text(),
                )
                dlg.open_tab("voice:language")
                assert dlg.tabs.currentIndex() == 2
                assert dlg._last_focus_target == "language"
            finally:
                dlg.close()
                dlg.deleteLater()

    # 2. Supported ZH/EN with missing assets: real button clicks STILL route to install flow.
    assets_state["ready"] = False
    for tier in ("low", "medium", "high", "xhigh"):
        for raw_lang in ("ZH", "EN"):
            install_root = tmp_path / f"click_ok_{tier}_{raw_lang}"
            install_valid_private_python(install_root)
            data_dir = install_root / "data"
            (data_dir / "config.yaml").parent.mkdir(parents=True, exist_ok=True)
            (data_dir / "config.yaml").write_text(
                f"audio:\n  tts_tier: {tier}\n  tts_language: {raw_lang}\n",
                encoding="utf-8",
            )
            repo = AssetRepository(data_dir)
            panel = pp_mod.PreflightCheckPanel(
                repo,
                async_check=False,
                route_to_settings=False,
                hardware_report=hw_report,
            )
            install_emits = []
            settings_emits = []
            panel.install_tts_requested.connect(
                lambda _ie=install_emits: _ie.append("install_tts")
            )
            panel.open_settings_requested.connect(
                lambda tab, _se=settings_emits: _se.append(str(tab))
            )
            try:
                panel._apply_snapshot(
                    {
                        "llm_state": "ok",
                        "tts_tier_ready": False,
                        "tts_ready": False,
                        "stt_ready": True,
                        "tts_tier_effective": tier,
                        "tts_tier_raw": tier,
                        "tts_recommended_tier": tier,
                        "tts_allowed_tiers": ["low", "medium", "high", "xhigh"],
                        "tts_tier_restrictions": {},
                        "voice_env_guard": {
                            "status": "missing",
                            "language_supported": True,
                            "jp_unsupported": False,
                            "reasons": ["模型尚未安装"],
                            "actions": [],
                        },
                    }
                )
                panel._rows["tts"].action_btn.click()
                assert install_emits == ["install_tts"], (tier, raw_lang, install_emits)
                assert settings_emits == [], (tier, raw_lang, settings_emits)
            finally:
                panel.close()
                panel.deleteLater()

            confirm_calls.clear()
            start_install_calls.clear()
            dlg = sd_mod.SettingsDialog(repo)
            try:
                tier_idx = dlg.tts_tier_combo.findData(tier)
                if tier_idx >= 0:
                    dlg.tts_tier_combo.setCurrentIndex(tier_idx)
                dlg._refresh_voicelab_status()
                dlg.voicelab_install_btn.click()
                assert len(confirm_calls) == 1, (tier, raw_lang, confirm_calls)
                assert start_install_calls == [], (tier, raw_lang, start_install_calls)
            finally:
                dlg.close()
                dlg.deleteLater()


def test_qt_unsaved_jp_to_zh_en_passes_audio_config_copy_to_install_dialog_offscreen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unsaved JP->ZH/EN switch passes a detached AudioConfig copy with new lang/tier to VoiceInstallProgressDialog."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        QApplication([])

    from openvts_live.models.config import AudioConfig
    from openvts_live.storage import (
        cosyvoice3_assets,
        gpt_sovits_assets,
        indextts25_assets,
    )
    from openvts_live.storage import (
        voice_env_guard as veg,
    )
    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui.widgets import settings_dialog as sd_mod

    def _gsv_status(*_a: Any, **_kw: Any) -> dict[str, Any]:
        return {
            "ready": False,
            "weights_ready": False,
            "code_ready": False,
            "reason_zh": "GPT-SoVITS v2ProPlus 尚未安装",
        }

    def _c3_status(*_a: Any, **_kw: Any) -> dict[str, Any]:
        return {
            "ready": False,
            "ggml_backend": "vulkan",
            "has_vulkan_dll": False,
            "summary_zh": "CosyVoice3 量化版尚未安装",
        }

    def _idx_status(rt: Any = None, **_kw: Any) -> dict[str, Any]:
        return {
            "ready": False,
            "status": "missing",
            "backend": "cpu",
            "root_dir": str(Path(rt or ".") / "indextts25"),
            "summary_zh": "IndexTTS 2.5 Q8_0 尚未安装",
        }

    def deps_ok(*_a: Any, **_kw: Any) -> dict[str, Any]:
        return {"status": "pass", "missing": []}

    try:
        from tests._voice_private_python import install_valid_private_python
    except ImportError:
        from _voice_private_python import install_valid_private_python

    monkeypatch.delenv("OPENVTS_APP_ROOT", raising=False)
    monkeypatch.setattr(gpt_sovits_assets, "gpt_sovits_runtime_status", _gsv_status)
    monkeypatch.setattr(cosyvoice3_assets, "cosyvoice3_runtime_status", _c3_status)
    monkeypatch.setattr(indextts25_assets, "indextts25_runtime_status", _idx_status)
    monkeypatch.setattr(indextts25_assets, "diagnose_indextts25_private_deps", deps_ok)
    monkeypatch.setattr(sd_mod, "indextts25_runtime_status", _idx_status)
    monkeypatch.setattr(sd_mod, "diagnose_indextts25_private_deps", deps_ok)
    monkeypatch.setattr(veg, "_safe_call_gpt_sovits_status", _gsv_status)
    monkeypatch.setattr(veg, "_safe_call_cosyvoice3_status", _c3_status)
    monkeypatch.setattr(veg, "_safe_call_indextts25_status", _idx_status)

    confirm_calls: list[tuple[str, str]] = []
    dialog_calls: list[dict[str, Any]] = []

    def _spy_ask_confirm(_parent: Any, title: str, body: str, **_kw: Any) -> bool:
        confirm_calls.append((title, body))
        return True

    class _FakeInstallDialog:
        def __init__(self, parent: Any = None, **kwargs: Any) -> None:
            self.parent = parent
            self.kwargs = dict(kwargs)
            dialog_calls.append(self.kwargs)

        def run_install(self) -> tuple[bool, str]:
            return False, ""

        def deleteLater(self) -> None:
            pass

    monkeypatch.setattr(sd_mod, "ask_confirm", _spy_ask_confirm)
    monkeypatch.setattr(sd_mod, "VoiceInstallProgressDialog", _FakeInstallDialog)

    for tier in ("low", "medium", "high", "xhigh"):
        old_tier = "medium" if tier == "low" else "low"
        for target_lang in ("ZH", "EN"):
            install_root = tmp_path / f"unsaved_jp_{tier}_{target_lang}"
            install_valid_private_python(install_root)
            data_dir = install_root / "data"
            config_path = data_dir / "config.yaml"
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config_path.write_text(
                f"audio:\n  tts_tier: {old_tier}\n  tts_language: ja-JP\n  tts_speed_multiplier: 1.25\n",
                encoding="utf-8",
            )
            repo = AssetRepository(data_dir)

            confirm_calls.clear()
            dialog_calls.clear()
            dlg = sd_mod.SettingsDialog(repo)
            try:
                assert dlg.tts_language_combo.currentData() == "JP", (tier, target_lang)
                assert dlg._config.audio.tts_language == "JP", (tier, target_lang)

                tier_idx = dlg.tts_tier_combo.findData(tier)
                lang_idx = dlg.tts_language_combo.findData(target_lang)
                assert tier_idx >= 0, (tier, target_lang)
                assert lang_idx >= 0, (tier, target_lang)
                dlg.tts_tier_combo.setCurrentIndex(tier_idx)
                dlg.tts_language_combo.setCurrentIndex(lang_idx)
                assert dlg._config.audio.tts_language == "JP", (tier, target_lang)

                before_audio = dlg._config.audio.model_dump()
                before_yaml = config_path.read_text(encoding="utf-8")
                raw_rt = str(dlg._config.audio.tts_runtime_dir or "").strip()
                expected_runtime_dir = (
                    str(Path(raw_rt).expanduser().resolve()) if raw_rt else raw_rt
                )

                dlg._refresh_voicelab_status()
                dlg.voicelab_install_btn.click()

                assert len(confirm_calls) == 1, (tier, target_lang, confirm_calls)
                assert len(dialog_calls) == 1, (tier, target_lang, dialog_calls)
                kwargs = dialog_calls[0]
                assert kwargs["tier"] == tier, (tier, target_lang, kwargs)
                assert kwargs["runtime_dir"] == expected_runtime_dir, (
                    tier,
                    target_lang,
                    kwargs,
                )
                assert kwargs["data_root"] == str(repo.base_dir), (
                    tier,
                    target_lang,
                    kwargs,
                )
                assert kwargs["license_acknowledged"] == (tier == "xhigh"), (
                    tier,
                    target_lang,
                    kwargs,
                )

                ac = kwargs["audio_config"]
                assert isinstance(ac, AudioConfig), (tier, target_lang, type(ac))
                assert ac is not dlg._config.audio, (tier, target_lang)
                assert ac.tts_language == target_lang, (tier, target_lang, ac.tts_language)
                assert ac.tts_tier == tier, (tier, target_lang, ac.tts_tier)
                assert ac.model_dump() == {
                    **before_audio,
                    "tts_language": target_lang,
                    "tts_tier": tier,
                }, (tier, target_lang)
                assert dlg._config.audio.model_dump() == before_audio, (tier, target_lang)
                assert config_path.read_text(encoding="utf-8") == before_yaml, (
                    tier,
                    target_lang,
                )
            finally:
                dlg.close()
                dlg.deleteLater()


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="Windows .NET Framework csc.exe / WinForms launcher harness only",
)
def test_native_launcher_manager_voice_status_and_checkonly_routing(tmp_path: Path) -> None:
    """Verify OpenVTSLauncher.cs generic badge, CheckOnly unsupported_language conclusion, and 4-tier routing."""
    import importlib.util
    import subprocess

    repo_root = Path(__file__).resolve().parents[1]
    launcher_cs = repo_root / "packaging" / "windows" / "launcher" / "OpenVTSLauncher.cs"
    src = launcher_cs.read_text(encoding="utf-8")

    assert '"zipvoice-check"' in src
    assert 'if (kind == "zipvoice-check") return "检查说话声音";' in src
    assert "zipVoiceLastCheckUnsupportedLanguage" in src
    assert "说话声音：模型已安装 · 语言暂不支持" in src
    assert "else if (wasCheckOnly && checkUnsupportedLang)" in src

    spec = importlib.util.spec_from_file_location(
        "ovts_build_rel_native_voice_test",
        repo_root / "scripts" / "build_windows_release.py",
    )
    assert spec is not None and spec.loader is not None
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    csc = builder.find_csc()
    if not csc.is_file():
        return

    harness_cs = tmp_path / "NativeVoiceStatusHarness.cs"
    harness_exe = tmp_path / "NativeVoiceStatusHarness.exe"
    harness_cs.write_text(
        r"""using System;
using System.Reflection;
using System.Windows.Forms;

namespace OpenVTS.Launcher
{
    internal static class NativeVoiceStatusHarness
    {
        private static object GetField(object obj, string name)
        {
            FieldInfo f = obj.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);
            if (f == null) throw new Exception("Missing field: " + name);
            return f.GetValue(obj);
        }

        private static void SetField(object obj, string name, object val)
        {
            FieldInfo f = obj.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);
            if (f == null) throw new Exception("Missing field: " + name);
            f.SetValue(obj, val);
        }

        private static object InvokeMethod(object obj, string name, params object[] args)
        {
            MethodInfo m = obj.GetType().GetMethod(name, BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);
            if (m == null) throw new Exception("Missing method: " + name);
            return m.Invoke(obj, args);
        }

        private static object InvokeStatic(Type t, string name, params object[] args)
        {
            MethodInfo m = t.GetMethod(name, BindingFlags.Static | BindingFlags.NonPublic | BindingFlags.Public);
            if (m == null) throw new Exception("Missing static method: " + name);
            return m.Invoke(null, args);
        }

        private static void Assert(bool cond, string msg)
        {
            if (!cond) throw new Exception("Assertion failed: " + msg);
        }

        [STAThread]
        public static int Main(string[] args)
        {
            AppLayout layout = new AppLayout();
            layout.RootDir = Environment.CurrentDirectory;
            layout.DataDir = Environment.CurrentDirectory;
            LauncherOptions opts = new LauncherOptions();
            LauncherPrefs prefs = new LauncherPrefs();
            ManagerForm form = new ManagerForm(layout, opts, prefs, "auto", ManagerMode.Manage);
            try
            {
                Assert((string)InvokeStatic(typeof(ManagerForm), "OperationLabel", "zipvoice-check") == "检查说话声音", "OperationLabel");
                Assert((string)InvokeStatic(typeof(ManagerForm), "InitialOperationStage", "zipvoice-check") == "检查说话声音", "InitialOperationStage");

                string[] tiers = new string[] { "low", "medium", "high", "xhigh" };
                foreach (string tier in tiers)
                {
                    // 1. ZH/EN ready
                    HardwareProbeResult hwOk = new HardwareProbeResult();
                    hwOk.Ok = true;
                    hwOk.TtsEngine = tier;
                    hwOk.ZipVoiceReady = true;
                    hwOk.ZipVoiceAssetsReady = true;
                    hwOk.ZipVoiceLanguageSupported = true;
                    hwOk.ZipVoiceJpUnsupported = false;
                    InvokeMethod(form, "UpdateHardwareLabels", hwOk);

                    ModelStatusResult msOk = new ModelStatusResult();
                    msOk.Ok = true;
                    msOk.StatusCode = "ok";
                    msOk.TtsReady = true;
                    msOk.TtsAssetsReady = true;
                    msOk.LanguageSupported = true;
                    msOk.JpUnsupported = false;
                    msOk.SttReady = true;
                    msOk.VadReady = true;
                    msOk.AllReady = true;
                    InvokeMethod(form, "UpdateModelLabels", msOk);

                    Label lblTts = (Label)GetField(form, "lblTtsStatus");
                    Button btnZv = (Button)GetField(form, "btnDownloadZipVoice");
                    Assert(lblTts.Text == "说话声音：已就绪", "ZH/EN ready badge for " + tier + ": " + lblTts.Text);
                    Assert(btnZv.Text == "重新检查说话声音", "ZH/EN ready btn for " + tier);

                    // 2. ZH/EN missing assets
                    HardwareProbeResult hwMiss = new HardwareProbeResult();
                    hwMiss.Ok = true;
                    hwMiss.TtsEngine = tier;
                    hwMiss.ZipVoiceReady = false;
                    hwMiss.ZipVoiceAssetsReady = false;
                    hwMiss.ZipVoiceLanguageSupported = true;
                    hwMiss.ZipVoiceJpUnsupported = false;
                    InvokeMethod(form, "UpdateHardwareLabels", hwMiss);

                    ModelStatusResult msMiss = new ModelStatusResult();
                    msMiss.Ok = true;
                    msMiss.StatusCode = "ok";
                    msMiss.TtsReady = false;
                    msMiss.TtsAssetsReady = false;
                    msMiss.LanguageSupported = true;
                    msMiss.JpUnsupported = false;
                    msMiss.SttReady = true;
                    msMiss.VadReady = true;
                    msMiss.AllReady = false;
                    InvokeMethod(form, "UpdateModelLabels", msMiss);

                    Assert(lblTts.Text == "说话声音：尚未安装", "ZH/EN missing badge for " + tier + ": " + lblTts.Text);
                    Assert(btnZv.Text == "安装说话声音", "ZH/EN missing btn for " + tier);

                    // 3. JP rejected with assets ready + CheckOnly conclusion
                    HardwareProbeResult hwJp = new HardwareProbeResult();
                    hwJp.Ok = true;
                    hwJp.TtsEngine = tier;
                    hwJp.ZipVoiceReady = false;
                    hwJp.ZipVoiceAssetsReady = true;
                    hwJp.ZipVoiceLanguageSupported = false;
                    hwJp.ZipVoiceJpUnsupported = true;
                    hwJp.ZipVoiceSummaryZh = "模型资产已具备，但当前配置语言为日语（JP），请切换为中文（ZH）或英语（EN）。";
                    InvokeMethod(form, "UpdateHardwareLabels", hwJp);

                    ModelStatusResult msJp = new ModelStatusResult();
                    msJp.Ok = true;
                    msJp.StatusCode = "unsupported_language";
                    msJp.TtsReady = false;
                    msJp.TtsAssetsReady = true;
                    msJp.LanguageSupported = false;
                    msJp.JpUnsupported = true;
                    msJp.SttReady = true;
                    msJp.VadReady = true;
                    msJp.AllReady = false;
                    InvokeMethod(form, "UpdateModelLabels", msJp);

                    Assert(lblTts.Text.IndexOf("已就绪", StringComparison.Ordinal) < 0, "JP badge must not say ready: " + lblTts.Text);
                    Assert(lblTts.Text.IndexOf("语言暂不支持", StringComparison.Ordinal) >= 0, "JP badge must mention unsupported lang: " + lblTts.Text);
                    Assert(btnZv.Text == "重新检查说话声音", "JP btn must be check-only for " + tier);

                    SetField(form, "lastTaskWasCheckOnly", true);
                    SetField(form, "taskWasCancelled", false);
                    string checkJson = "{\"status\":\"unsupported_language\",\"ready\":false,\"assets_ready\":true,\"checkpoints_ready\":true,\"language_supported\":false,\"jp_unsupported\":true,\"summary_zh\":\"模型资产已具备，但当前配置语言为日语（JP），请将输出语言切换为中文（ZH）或英语（EN）。\"}";
                    InvokeMethod(form, "HandleZipVoiceLine", checkJson);
                    InvokeMethod(form, "FinishZipVoiceDownload", 1);

                    Label lblDetail = (Label)GetField(form, "lblZipVoiceDetail");
                    Label lblFooter = (Label)GetField(form, "lblFooterStatus");
                    Assert(lblDetail.Text.IndexOf("失败阶段", StringComparison.Ordinal) < 0, "No failure stage on JP CheckOnly: " + lblDetail.Text);
                    Assert(lblDetail.Text.IndexOf("{", StringComparison.Ordinal) < 0, "No raw JSON on JP CheckOnly: " + lblDetail.Text);
                    Assert(lblDetail.Text.IndexOf("重新安装", StringComparison.Ordinal) < 0, "No reinstall prompt on JP CheckOnly: " + lblDetail.Text);
                    Assert(lblFooter.Text.IndexOf("失败", StringComparison.Ordinal) < 0, "No error footer on JP CheckOnly: " + lblFooter.Text);
                }
                return 0;
            }
            finally
            {
                form.Dispose();
            }
        }
    }
}
""",
        encoding="utf-8",
    )
    cmd = [
        str(csc),
        "/nologo",
        "/target:exe",
        "/platform:x64",
        "/main:OpenVTS.Launcher.NativeVoiceStatusHarness",
        f"/out:{harness_exe}",
        "/r:System.dll",
        "/r:System.Drawing.dll",
        "/r:System.Windows.Forms.dll",
        "/r:System.Core.dll",
        str(launcher_cs),
        str(harness_cs),
    ]
    comp = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    assert comp.returncode == 0, f"csc failed:\n{comp.stdout}\n{comp.stderr}"
    run = subprocess.run([str(harness_exe)], capture_output=True, text=True, timeout=30, check=False)
    assert run.returncode == 0, f"native harness failed:\n{run.stdout}\n{run.stderr}"


