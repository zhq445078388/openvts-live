"""Regression tests for missing Qwen models and per-dialog audition tiers."""

import hashlib
import json
import os
import threading
from types import SimpleNamespace

import pytest

from openvts_live.storage import qwen_models as models
from openvts_live.tts.qwen_tts_engine import QWEN_READY_STAMP_FILENAME, qwen_tts_runtime_status

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    venv = tmp_path / "qwen_tts_venv"
    python = venv / "Scripts/python.exe"
    python.parent.mkdir(parents=True)
    python.touch()
    (venv / QWEN_READY_STAMP_FILENAME).write_text(
        json.dumps({"ready": True, "python_exe": str(python)}), encoding="utf8"
    )
    digest = hashlib.sha256(b"model").hexdigest()
    for repo in (models.BASE, models.CUSTOM):
        monkeypatch.setitem(
            models.FILES,
            repo,
            {
                "model.safetensors": (5, digest),
                "speech_tokenizer/config.json": (5, digest),
            },
        )
    return tmp_path


def test_missing_and_partial_models_never_green(runtime):
    from openvts_live.ui.widgets.preflight_panel import tts_tier_runtime_ready

    audio = SimpleNamespace(tts_runtime_dir=str(runtime))
    assert qwen_tts_runtime_status(runtime)["engine_ready"]
    ready, reason = tts_tier_runtime_ready("xhigh", audio)
    assert not ready and "声音克隆" in reason and "内置声音" in reason
    for repo in (models.BASE, models.CUSTOM):
        for name in models.FILES[repo]:
            assert not tts_tier_runtime_ready("xhigh", audio)[0]
            path = models._target(runtime, repo) / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(b"model")
    assert tts_tier_runtime_ready("xhigh", audio)[0]
    path.write_bytes(b"bad")
    assert not tts_tier_runtime_ready("xhigh", audio)[0]
    assert qwen_tts_runtime_status(runtime, repos=(models.BASE,))["ready"]


def test_model_only_download_and_reuse(runtime, monkeypatch):
    from openvts_live.ui.widgets.voice_install_dialog import VoiceEngineInstallWorker

    calls = []

    def download(client, url, dest, **kwargs):
        calls.append(url)
        if len(calls) == 1:
            raise models.dl.ModelDownloadError("network")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"model")
        kwargs["on_progress"]("file", 5)

    monkeypatch.setattr(models.dl, "_download_with_retry", download)
    worker = VoiceEngineInstallWorker(
        runtime_dir=str(runtime),
        python_exe="",
        cancel_event=threading.Event(),
        tier="xhigh",
        qwen_repos=(models.BASE,),
        script_resolver=lambda *_: pytest.fail("unexpected runtime reinstall"),
    )
    progress = []
    reports = []
    worker.progress.connect(lambda percent, msg: progress.append((percent, msg)))
    worker.completed.connect(reports.append)
    worker.run()
    assert reports[0]["success"], reports[0].get("raw_error")
    assert all("Base/resolve" in url for url in calls)
    assert len(calls) == 3 and calls[-1].startswith(models.dl.HF_MIRROR_BASE)
    assert any("KB/s" in msg for _, msg in progress)
    assert not qwen_tts_runtime_status(runtime)["ready"]
    models.download_models(runtime, (models.BASE,), "", threading.Event(), lambda *_: None)
    assert len(calls) == 3


def test_bad_hash_and_cancel_do_not_publish(runtime, monkeypatch):
    def bad_download(client, url, dest, **kwargs):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"wrong")

    monkeypatch.setattr(models.dl, "_download_with_retry", bad_download)
    cancel = threading.Event()
    with pytest.raises(models.dl.ModelDownloadError, match="校验"):
        models.download_models(runtime, (models.BASE,), "", cancel, lambda *_: None)
    assert not (models._target(runtime, models.BASE) / "model.safetensors").exists()
    cancel.set()
    with pytest.raises(models.dl.ModelDownloadCancelled):
        models.download_models(runtime, (models.BASE,), "", cancel, lambda *_: None)


def test_preview_tier_change_and_cancel_preserve_draft(runtime, monkeypatch):
    from PySide6.QtWidgets import QApplication

    from openvts_live.models.assets import VoiceTrackSourceType
    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui.widgets import voice_picker as vp

    app = QApplication.instance() or QApplication([])
    repo = AssetRepository(runtime / "data")
    cfg = repo.load_config()
    cfg.audio.tts_runtime_dir = str(runtime)
    cfg.audio.tts_tier = "xhigh"
    repo.save_config(cfg)
    report = {"allowed_tiers": ["low", "medium", "high", "xhigh"], "tier_restrictions": {}}
    dlg = vp.VoiceMixerDialog(repo, hardware_report=report, synthesizer_provider=lambda: object())
    monkeypatch.setattr(dlg, "_is_headless_mode", lambda: False)
    import wave

    for idx, track in enumerate(dlg._tracks):
        if idx == 0:
            path = runtime / f"参考{idx}.wav"
            with wave.open(str(path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(24000)
                handle.writeframes(b"\x00\x00" * 2400)
            track.source_type = VoiceTrackSourceType.FILES
            track.file_paths = [str(path)]
            track.active_paths = [str(path)]
            track.import_state = "ready"
            track.denoise = True
            track.weight = 100
        else:
            # Zero-weight unready track must NOT block auditioning valid active tracks.
            path = runtime / f"参考{idx}.m4a"
            path.touch()
            track.source_type = VoiceTrackSourceType.FILES
            track.file_paths = [str(path)]
            track.active_paths = []
            track.import_state = "idle"
            track.denoise = True
            track.weight = 0
    before = dlg._draft_snapshot()
    calls = []

    def decline(*args, **kwargs):
        calls.append(kwargs)
        return False, ""

    monkeypatch.setattr(vp, "prompt_and_install_voice_engine", decline)
    dlg._on_preview()
    assert calls[0]["qwen_repos"] == (models.BASE,)
    assert dlg._preview_worker is None
    assert "取消" in dlg.preview_status_label.text()
    dlg.preview_tier_combo.setCurrentIndex(dlg.preview_tier_combo.findData("low"))
    audio, provider = dlg._preview_audio()
    assert provider is None and audio.tts_tier == "low"
    assert repo.load_config().audio.tts_tier == "xhigh"
    assert before == dlg._draft_snapshot()
    dlg.deleteLater()
    app.processEvents()


@pytest.mark.parametrize("key", ["HF_HUB_CACHE", "TRANSFORMERS_CACHE"])
def test_upgrade_uses_old_main_offline(runtime, monkeypatch, key):
    cache = runtime / "legacy"
    monkeypatch.setenv(key, str(cache))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    for repo in (models.BASE, models.CUSTOM):
        root = cache / ("models--" + repo.replace("/", "--"))
        (root / "refs").mkdir(parents=True)
        revision = "d" * 40
        (root / "refs/main").write_text(revision, encoding="ascii")
        snapshot = root / "snapshots" / revision
        for name in models.FILES[repo]:
            path = snapshot / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"model")
        assert models.find_model(runtime, repo) == snapshot
    assert qwen_tts_runtime_status(runtime)["ready"]
    assert not models.missing_files(runtime, (models.BASE, models.CUSTOM))
    path.write_bytes(b"wrong")
    assert not qwen_tts_runtime_status(runtime)["ready"]


def test_custom_model_must_be_available_offline(runtime):
    status = qwen_tts_runtime_status(runtime, repos=("example/not-cached",))
    assert not status["ready"] and status["external_missing"]


def test_cancelling_during_verification_removes_pending(runtime, monkeypatch):
    def download(client, url, dest, **kwargs):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"model")

    monkeypatch.setattr(models.dl, "_download_with_retry", download)
    cancel = threading.Event()

    def progress(percent, msg):
        if "正在校验" in msg:
            cancel.set()

    with pytest.raises(models.dl.ModelDownloadCancelled):
        models.download_models(runtime, (models.BASE,), "", cancel, progress)
    assert not list(runtime.rglob("*.download"))
    assert not models.find_model(runtime, models.BASE)
