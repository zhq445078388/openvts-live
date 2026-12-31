"""Round-5 targeted regression tests (U1/U2/M1) for env_guard.

Covers:
- U1: UI unified lightweight gate before direct voice status probes across
  SettingsDialog, VoiceEngineInstallWorker, prompt_and_install_voice_engine,
  VoicePackPanel, RunningView, and voice_picker (offscreen Qt widgets + zero
  old-path probe assertions).
- U2: Indextts25TTSEngine, _build_isolated_env, and factory.create_tts_engine
  data_dir vs runtime_dir separation (including real non-model subprocess env
  verification).
- M1: Manifest optional field safety validation (tampered relative_base and
  private_python paths rejected; legacy and valid install_root manifests kept
  valid).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from openvts_live.storage import model_downloader
from openvts_live.storage import voice_env_guard as veg
from openvts_live.storage.repository import AssetRepository
from openvts_live.tts.factory import create_tts_engine
from openvts_live.tts.indextts25_engine import Indextts25TTSEngine, _build_isolated_env


@pytest.fixture(autouse=True)
def _offline_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")


def _ensure_qapp() -> Any:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _norm(path: str | Path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def _make_external_repo(tmp_path: Path, *, tier: str = "low") -> tuple[AssetRepository, Path, Path]:
    install_root = tmp_path / "app"
    data_dir = install_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    ext_rt = tmp_path / "outside_old_install" / "tts_runtime"
    ext_rt.mkdir(parents=True, exist_ok=True)
    repo = AssetRepository(data_dir)
    cfg = repo.load_config()
    cfg.audio.tts_tier = tier  # type: ignore[assignment]
    cfg.audio.tts_runtime_dir = str(ext_rt)
    cfg.audio.stt_models_dir = str(data_dir / "models" / "stt")
    repo.save_config(cfg)
    return repo, data_dir, ext_rt


# ---------------------------------------------------------------------------
# U1: UI unified lightweight gate before direct voice status probes
# ---------------------------------------------------------------------------


def test_u1_resolve_runtime_probe_gate_lightweight_external_and_internal(
    tmp_path: Path,
) -> None:
    install_root = tmp_path / "app"
    data_dir = install_root / "data"
    default_rt = data_dir / "tts_runtime"
    custom_in_data = data_dir / "custom_voice_rt"
    portable_rt = install_root / "portable_voice_rt"
    ext_rt = tmp_path / "external_old" / "tts_runtime"
    for folder in (default_rt, custom_in_data, portable_rt, ext_rt):
        folder.mkdir(parents=True, exist_ok=True)

    assert veg.resolve_runtime_probe_gate(data_dir)["blocked"] is False
    assert veg.resolve_runtime_probe_gate(data_dir, runtime_dir=custom_in_data)["blocked"] is False
    assert veg.resolve_runtime_probe_gate(data_dir, runtime_dir=portable_rt)["blocked"] is False

    ext_gate = veg.resolve_runtime_probe_gate(data_dir, runtime_dir=ext_rt)
    assert ext_gate["blocked"] is True
    assert ext_gate["blocked_reason"] == "outside_install_root"
    assert "--migrate-storage" in ext_gate["migration_hint"]
    assert _norm(ext_gate["path"]) == _norm(ext_rt)


def test_u1_settings_dialog_external_runtime_blocks_probes_and_normal_works(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ensure_qapp()
    from openvts_live.storage import cosyvoice3_assets, indextts25_assets, moss_nano_assets
    from openvts_live.ui.widgets import settings_dialog as sd_mod

    repo, data_dir, ext_rt = _make_external_repo(tmp_path, tier="low")
    calls: list[tuple[str, str]] = []

    def _rec_vl(rt: Any, **_kw: Any) -> dict[str, Any]:
        calls.append(("voicelab", str(rt)))
        return {"ready": True, "cosyvoice3_ready": True}

    def _rec_moss(rt: Any, **_kw: Any) -> dict[str, Any]:
        calls.append(("moss", str(rt)))
        return {"ready": True, "ep": {"has_cuda": False}, "deps": {"ok": True}}

    def _rec_idx(rt: Any, *_a: Any, **_kw: Any) -> dict[str, Any]:
        calls.append(("indextts25", str(rt)))
        return {"ready": True, "status": "pass", "backend": "cpu", "vulkan_verified": False}

    def _rec_c3(rt: Any, **_kw: Any) -> dict[str, Any]:
        calls.append(("cosyvoice3", str(rt)))
        return {"ready": True, "ggml_backend": "vulkan"}

    monkeypatch.setattr(model_downloader, "voicelab_runtime_status", _rec_vl)
    monkeypatch.setattr(moss_nano_assets, "moss_nano_runtime_status", _rec_moss)
    monkeypatch.setattr(indextts25_assets, "indextts25_runtime_status", _rec_idx)
    monkeypatch.setattr(cosyvoice3_assets, "cosyvoice3_runtime_status", _rec_c3)
    from openvts_live.storage import gpt_sovits_assets

    monkeypatch.setattr(
        gpt_sovits_assets,
        "gpt_sovits_runtime_status",
        lambda rt, **_kw: (calls.append(("gpt_sovits", str(rt))), {"ready": True})[1],
    )

    dlg = sd_mod.SettingsDialog(repo)
    try:
        calls.clear()
        for tier in ("low", "medium", "high", "xhigh"):
            idx = dlg.tts_tier_combo.findData(tier)
            if idx >= 0:
                dlg.tts_tier_combo.blockSignals(True)
                dlg.tts_tier_combo.setCurrentIndex(idx)
                dlg.tts_tier_combo.blockSignals(False)
            status = dlg._refresh_voicelab_status()
            dlg._refresh_tts_device_hint()
            assert status["ready"] is False
            assert status["blocked"] is True
            assert "迁移" in status["reason_zh"]
            assert "迁移" in status["summary_zh"]
            assert "--migrate-storage" in status["detail_zh"]
            assert "--migrate-storage" in dlg.voicelab_status_badge.toolTip()
            assert "需要迁移数据" in dlg.voicelab_status_badge.text()
            assert dlg.voicelab_status_badge.styleSheet() == sd_mod.MISSING_BADGE_STYLE
            assert "需要迁移" in dlg.tts_device_status_label.text()
            assert "--migrate-storage" in dlg.tts_device_status_label.toolTip()
        assert calls == []

        # Normal internal runtime preserves existing ready/fallback behavior.
        internal_rt = data_dir / "tts_runtime"
        internal_rt.mkdir(parents=True, exist_ok=True)
        dlg._config.audio.tts_runtime_dir = str(internal_rt)
        low_idx = dlg.tts_tier_combo.findData("low")
        if low_idx >= 0:
            dlg.tts_tier_combo.blockSignals(True)
            dlg.tts_tier_combo.setCurrentIndex(low_idx)
            dlg.tts_tier_combo.blockSignals(False)
        normal_status = dlg._refresh_voicelab_status()
        assert normal_status["ready"] is True
        assert "已就绪" in dlg.voicelab_status_badge.text()
        assert len(calls) > 0
    finally:
        dlg.close()
        dlg.deleteLater()


def test_u1_voice_install_worker_blocks_check_status_and_run_without_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ensure_qapp()
    from openvts_live.storage import (
        cosyvoice3_assets,
        gpt_sovits_assets,
        indextts25_assets,
        moss_nano_assets,
    )
    from openvts_live.ui.widgets import voice_install_dialog as vid_mod

    install_root = tmp_path / "app"
    data_dir = install_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    ext_rt = tmp_path / "outside_old" / "tts_runtime"
    ext_rt.mkdir(parents=True, exist_ok=True)

    probe_calls: list[str] = []
    monkeypatch.setattr(
        gpt_sovits_assets,
        "gpt_sovits_runtime_status",
        lambda *_a, **_k: (probe_calls.append("gpt_sovits"), {"ready": True})[1],
    )
    monkeypatch.setattr(
        moss_nano_assets,
        "moss_nano_runtime_status",
        lambda *_a, **_k: (probe_calls.append("moss"), {"ready": True})[1],
    )
    monkeypatch.setattr(
        cosyvoice3_assets,
        "cosyvoice3_runtime_status",
        lambda *_a, **_k: (probe_calls.append("c3"), {"ready": True})[1],
    )
    monkeypatch.setattr(
        indextts25_assets,
        "indextts25_runtime_status",
        lambda *_a, **_k: (probe_calls.append("indextts25"), {"ready": True})[1],
    )
    monkeypatch.setattr(
        vid_mod,
        "indextts25_runtime_status",
        lambda *_a, **_k: (probe_calls.append("vid_indextts25"), {"ready": True})[1],
    )

    for tier in ("low", "medium", "high", "xhigh"):
        worker = vid_mod.VoiceEngineInstallWorker(
            runtime_dir=str(ext_rt),
            python_exe=sys.executable,
            cancel_event=threading.Event(),
            tier=tier,
            data_root=str(data_dir),
        )
        status = worker._check_status()
        assert status["ready"] is False
        assert status["blocked"] is True
        assert "--migrate-storage" in status["migration_hint"]

        emitted: list[dict[str, Any]] = []
        worker.completed.connect(lambda payload, _out=emitted: _out.append(dict(payload)))
        worker.run()
        assert len(emitted) == 1
        assert emitted[0]["success"] is False
        assert emitted[0]["status"]["blocked"] is True
        assert "迁移" in emitted[0]["message_zh"]
        assert "--migrate-storage" in emitted[0]["status"]["detail_zh"]

    assert probe_calls == []
    assert list(ext_rt.iterdir()) == []
    assert not (data_dir / "logs").exists()


def test_u1_prompt_and_install_blocks_before_confirm_and_probes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ensure_qapp()
    from openvts_live.storage import indextts25_assets
    from openvts_live.ui.widgets import voice_install_dialog as vid_mod

    install_root = tmp_path / "app"
    data_dir = install_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    ext_rt = tmp_path / "outside_old" / "tts_runtime"
    ext_rt.mkdir(parents=True, exist_ok=True)

    probe_calls: list[str] = []
    confirm_calls: list[tuple[str, str]] = []
    dialog_calls: list[str] = []

    monkeypatch.setattr(
        indextts25_assets,
        "indextts25_runtime_status",
        lambda *_a, **_k: (probe_calls.append("indextts25"), {"ready": False})[1],
    )
    monkeypatch.setattr(
        vid_mod,
        "indextts25_runtime_status",
        lambda *_a, **_k: (probe_calls.append("indextts25"), {"ready": False})[1],
    )
    monkeypatch.setattr(
        vid_mod,
        "ask_confirm",
        lambda _p, title, body, **_k: (confirm_calls.append((title, body)), False)[1],
    )
    monkeypatch.setattr(
        vid_mod,
        "VoiceInstallProgressDialog",
        lambda *_a, **_k: dialog_calls.append("dialog"),
    )

    ok, msg = vid_mod.prompt_and_install_voice_engine(
        None,
        tier="xhigh",
        runtime_dir=str(ext_rt),
        data_dir=data_dir,
    )
    assert ok is False
    assert "迁移" in msg
    assert "--migrate-storage" not in msg
    assert probe_calls == []
    assert confirm_calls == []
    assert dialog_calls == []

    # Normal internal runtime still reaches probe + confirmation.
    internal_rt = data_dir / "tts_runtime"
    internal_rt.mkdir(parents=True, exist_ok=True)
    ok_norm, msg_norm = vid_mod.prompt_and_install_voice_engine(
        None,
        tier="xhigh",
        runtime_dir=str(internal_rt),
        data_dir=data_dir,
    )
    assert ok_norm is False
    assert msg_norm == ""
    assert probe_calls == ["indextts25"]
    assert len(confirm_calls) == 1
    assert dialog_calls == []


def test_u1_voice_pack_panel_blocks_external_tts_probe_and_preserves_stt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ensure_qapp()
    from openvts_live.storage import moss_nano_assets
    from openvts_live.ui.widgets import voice_pack_panel as vpp_mod

    repo, data_dir, ext_rt = _make_external_repo(tmp_path, tier="low")
    tts_probes: list[str] = []

    monkeypatch.setattr(
        model_downloader,
        "voicelab_runtime_status",
        lambda *_a, **_k: (tts_probes.append("voicelab"), {"ready": True})[1],
    )
    monkeypatch.setattr(
        moss_nano_assets,
        "moss_nano_runtime_status",
        lambda *_a, **_k: (tts_probes.append("moss"), {"ready": True})[1],
    )

    panel = vpp_mod.VoicePackPanel(repo)
    try:
        snap = panel.readiness()
        assert snap["tts_ready"] is False
        assert snap["tts_probe_blocked"] is True
        assert "迁移" in snap["summary_zh"]
        assert "--migrate-storage" in snap["detail_zh"]
        assert "需要迁移" in panel.banner_label.text()
        assert "--migrate-storage" in panel.banner_label.toolTip()
        assert tts_probes == []

        panel._on_completed({"success": True, "readiness": {}})
        snap_after = panel.readiness()
        assert snap_after["tts_ready"] is False
        assert snap_after["tts_probe_blocked"] is True
        assert tts_probes == []

        # download_missing_voice_models(probe_tts=False) never probes old TTS path.
        stt_dir = data_dir / "models" / "stt"
        stt_dir.mkdir(parents=True, exist_ok=True)
        cancel_ev = threading.Event()
        cancel_ev.set()
        dl_report = model_downloader.download_missing_voice_models(
            tts_dir=ext_rt,
            stt_dir=stt_dir,
            only="stt",
            cancel_event=cancel_ev,
            probe_tts=False,
        )
        assert dl_report["readiness"]["tts_ready"] is False
        assert dl_report["readiness"]["tts_probe_skipped"] is True
        assert tts_probes == []
    finally:
        panel.close()
        panel.deleteLater()


def test_u1_running_view_and_voice_picker_block_external_probes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ensure_qapp()
    from PySide6.QtWidgets import QLabel

    from openvts_live.storage import indextts25_assets, moss_nano_assets
    from openvts_live.ui.widgets import running_view as rv_mod
    from openvts_live.ui.widgets import voice_picker as vp_mod

    repo, _data_dir, ext_rt = _make_external_repo(tmp_path, tier="xhigh")
    cfg = repo.load_config()
    probe_calls: list[str] = []

    monkeypatch.setattr(
        indextts25_assets,
        "indextts25_runtime_status",
        lambda *_a, **_k: (probe_calls.append("indextts25"), {"ready": True})[1],
    )
    monkeypatch.setattr(
        model_downloader,
        "voicelab_runtime_status",
        lambda *_a, **_k: (probe_calls.append("voicelab"), {"ready": True})[1],
    )
    monkeypatch.setattr(
        moss_nano_assets,
        "moss_nano_runtime_status",
        lambda *_a, **_k: (probe_calls.append("moss"), {"ready": True})[1],
    )

    rv = rv_mod.RunningViewWidget(repo)
    try:
        rv.refresh_status()
        assert rv._tts_ready is False
        assert probe_calls == []
    finally:
        rv.close()
        rv.deleteLater()

    label = QLabel()
    fake_parent = SimpleNamespace(repo=repo, _is_headless_mode=lambda: False)
    fake_pack = SimpleNamespace(
        tracks=[],
        file_tracks=[],
        voice_tracks=[],
        frozen_feature=None,
    )
    ok_preview = vp_mod._ensure_preview_model(fake_parent, cfg.audio, fake_pack, label)
    assert ok_preview is False
    assert "迁移" in label.text()
    assert "--migrate-storage" in label.toolTip()
    assert probe_calls == []

    # IndexTTS 2.5 clones directly from reference audio without freezing features.
    frozen_state = vp_mod._inspect_frozen_voice_state(repo, cfg.audio, fake_pack)
    assert frozen_state["status"] == "not_applicable"
    assert frozen_state.get("reason") == "direct_reference_clone"
    assert probe_calls == []
    assert ext_rt.is_dir()


# ---------------------------------------------------------------------------
# U2: IndexTTS 2.5 data_dir / runtime_dir separation + isolated subprocess env
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("layout_name", "rt_rel", "explicit_data_dir"),
    [
        ("default", "data/tts_runtime", True),
        ("custom_in_data", "data/custom_voice_rt", True),
        ("portable_sibling", "portable_voice_rt", True),
        ("portable_derived", "portable_voice_rt", False),
    ],
)
def test_u2_indextts25_env_separation_and_real_subprocess(
    tmp_path: Path,
    layout_name: str,
    rt_rel: str,
    explicit_data_dir: bool,
) -> None:
    install_root = tmp_path / f"app_{layout_name}"
    data_dir = install_root / "data"
    runtime_dir = install_root / rt_rel
    data_dir.mkdir(parents=True, exist_ok=True)
    runtime_dir.mkdir(parents=True, exist_ok=True)

    engine = Indextts25TTSEngine(
        runtime_dir=runtime_dir,
        data_dir=data_dir if explicit_data_dir else None,
    )
    assert _norm(engine.runtime_dir) == _norm(runtime_dir)
    if explicit_data_dir:
        assert _norm(engine.data_dir) == _norm(data_dir)

    bin_dir = runtime_dir / "indextts25" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    private_tmp = runtime_dir / "tmp" / "indextts25"
    built_env = _build_isolated_env(bin_dir, private_tmp, backend="cpu")

    out_json = tmp_path / f"subproc_env_{layout_name}.json"
    probe_script = tmp_path / f"dump_env_{layout_name}.py"
    probe_script.write_text(
        "import json, os, sys\n"
        "keys = ['TEMP', 'TMP', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'GGML_VK_VISIBLE_DEVICES', 'PATH']\n"
        "with open(sys.argv[1], 'w', encoding='utf-8') as fh:\n"
        "    json.dump({k: os.environ.get(k, '') for k in keys}, fh)\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, str(probe_script), str(out_json)],
        env=built_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    captured = json.loads(out_json.read_text(encoding="utf-8"))

    assert _norm(captured["TEMP"]) == _norm(private_tmp)
    assert _norm(captured["TMP"]) == _norm(private_tmp)
    assert captured["HF_HUB_OFFLINE"] == "1"
    assert captured["TRANSFORMERS_OFFLINE"] == "1"
    assert captured["GGML_VK_VISIBLE_DEVICES"] == ""
    assert captured["PATH"].split(os.pathsep)[0] == str(bin_dir.resolve())


def test_u2_factory_create_tts_engine_passes_data_dir_to_indextts25(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_root = tmp_path / "app"
    data_dir = install_root / "data"
    custom_rt = install_root / "portable_voice_rt"
    data_dir.mkdir(parents=True, exist_ok=True)
    custom_rt.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("OPENVTS_IGNORE_HARDWARE_TIER_GATE", "1")

    audio_cfg = SimpleNamespace(
        tts_tier="xhigh",
        tts_runtime_dir=str(custom_rt),
        tts_language="ZH",
        tts_device="cpu",
        tts_postprocess=None,
        tts_speed_multiplier=1.0,
    )
    engine = create_tts_engine(audio_cfg, data_dir=data_dir)
    assert isinstance(engine, Indextts25TTSEngine)
    assert _norm(engine.data_dir) == _norm(data_dir)
    assert _norm(engine.runtime_dir) == _norm(custom_rt)


# ---------------------------------------------------------------------------
# M1: Manifest optional field safety validation
# ---------------------------------------------------------------------------


def _write_manifest(runtime_dir: Path, payload: dict[str, Any]) -> Path:
    manifest_path = veg.voice_dependency_manifest_path_for_runtime(runtime_dir)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest_path


@pytest.mark.parametrize(
    "tampered_payload",
    [
        {
            "schema_version": veg.VOICE_ENV_SCHEMA_VERSION,
            "relative_base": "../escape",
            "runtime_root": "tts_runtime",
            "deps_root": "tts_runtime/deps",
            "components": [],
        },
        {
            "schema_version": veg.VOICE_ENV_SCHEMA_VERSION,
            "relative_base": "data_dir",
            "runtime_root": "tts_runtime",
            "deps_root": "tts_runtime/deps",
            "private_python": {
                "status": "pass",
                "exists": True,
                "relative_base": "../../escape",
                "relative_path": "runtime/python/python.exe",
            },
            "components": [],
        },
        {
            "schema_version": veg.VOICE_ENV_SCHEMA_VERSION,
            "relative_base": "data_dir",
            "runtime_root": "tts_runtime",
            "deps_root": "tts_runtime/deps",
            "private_python": {
                "status": "pass",
                "exists": True,
                "relative_base": "install_root",
                "relative_path": "../../outside.exe",
            },
            "components": [],
        },
        {
            "schema_version": veg.VOICE_ENV_SCHEMA_VERSION,
            "relative_base": "data_dir",
            "runtime_root": "tts_runtime",
            "deps_root": "tts_runtime/deps",
            "components": [
                {
                    "id": "app_private_python",
                    "relative_base": "data_dir",
                    "relative_path": "runtime/python/python.exe",
                }
            ],
        },
        {
            "schema_version": veg.VOICE_ENV_SCHEMA_VERSION,
            "relative_base": "data_dir",
            "runtime_root": "tts_runtime",
            "deps_root": "tts_runtime/deps",
            "components": [
                {
                    "id": "moss_tts_nano",
                    "relative_base": "../bad",
                    "relative_path": "tts_runtime/deps/moss_tts_nano",
                }
            ],
        },
    ],
)
def test_m1_manifest_rejects_tampered_optional_bases_and_paths(
    tmp_path: Path,
    tampered_payload: dict[str, Any],
) -> None:
    install_root = tmp_path / "app"
    data_dir = install_root / "data"
    rt_dir = data_dir / "tts_runtime"
    _write_manifest(rt_dir, tampered_payload)

    state = veg._inspect_manifest_state(data_dir, runtime_dir=rt_dir, install_root=install_root)
    assert state["valid"] is False
    assert state["status"] == veg.STATUS_DEGRADED
    assert state["error"].startswith("unsafe_manifest:")


def test_m1_manifest_accepts_legacy_and_valid_install_root_manifests(tmp_path: Path) -> None:
    install_root = tmp_path / "app"
    data_dir = install_root / "data"
    rt_dir = data_dir / "tts_runtime"

    legacy_payload = {
        "schema_version": veg.VOICE_ENV_SCHEMA_VERSION,
        "runtime_root": "tts_runtime",
        "deps_root": "tts_runtime/deps",
        "private_python": {"status": "pass", "exists": True},
        "components": [
            {"id": "app_private_python", "relative_path": "runtime/python/python.exe"},
            {"id": "moss_tts_nano", "relative_path": "tts_runtime/deps/moss_tts_nano"},
        ],
    }
    _write_manifest(rt_dir, legacy_payload)
    legacy_state = veg._inspect_manifest_state(
        data_dir, runtime_dir=rt_dir, install_root=install_root
    )
    assert legacy_state["valid"] is True
    assert legacy_state["status"] == veg.STATUS_PASS

    portable_rt = install_root / "portable_voice_rt"
    new_payload = {
        "schema_version": veg.VOICE_ENV_SCHEMA_VERSION,
        "relative_base": "install_root",
        "runtime_root": "portable_voice_rt",
        "deps_root": "portable_voice_rt/deps",
        "private_python": {
            "status": "pass",
            "exists": True,
            "relative_base": "install_root",
            "relative_path": "runtime/python/python.exe",
        },
        "components": [
            {
                "id": "app_private_python",
                "relative_base": "install_root",
                "relative_path": "runtime/python/python.exe",
            },
            {
                "id": "moss_tts_nano",
                "relative_base": "install_root",
                "relative_path": "portable_voice_rt/deps/moss_tts_nano",
            },
        ],
    }
    _write_manifest(portable_rt, new_payload)
    new_state = veg._inspect_manifest_state(
        data_dir, runtime_dir=portable_rt, install_root=install_root
    )
    assert new_state["valid"] is True
    assert new_state["status"] == veg.STATUS_PASS
