"""Isolated v0.7.6 regressions for source-aware voice installs and real progress."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication

from openvts_live.models.assets import VoiceTrackSourceType
from openvts_live.models.config import AppConfig
from openvts_live.storage import qwen_models
from openvts_live.storage.download_sources import (
    DownloadSourceSelection,
    InstallProgressSnapshot,
    existing_custom_sources,
    read_saved_mirror_mode,
    read_saved_source_selection,
    redact_source_url,
    validate_custom_source_url,
)
from openvts_live.storage.repository import AssetRepository
from openvts_live.ui.widgets import voice_install_dialog as vid_mod
from openvts_live.ui.widgets import voice_picker as vp_mod
from openvts_live.ui.widgets import wizard as wizard_mod


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _pump(app: QApplication, predicate: Any, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return bool(predicate())


def _make_repo(tmp_path: Path) -> AssetRepository:
    repo = AssetRepository(base_dir=tmp_path / "data")
    cfg = AppConfig()
    cfg.audio.tts_runtime_dir = str(tmp_path / "data" / "tts_runtime")
    repo.save_config(cfg)
    return repo


class _SignalInstallWorker(QObject):
    progress = Signal(int, str)
    progress_detail = Signal(object)
    completed = Signal(object)
    finished = Signal()

    def __init__(self, **kwargs: Any) -> None:
        super().__init__()
        self.kwargs = dict(kwargs)
        self.started = False
        self.cancelled = False
        self.done = False

    def start(self) -> None:
        self.started = True

    def request_cancel(self) -> None:
        self.cancelled = True

    def isRunning(self) -> bool:  # noqa: N802
        return self.started and not self.done

    def wait(self, _timeout_ms: int = -1) -> bool:
        self.done = True
        return True

    def finish(self, report: dict[str, Any]) -> None:
        self.done = True
        self.completed.emit(report)
        self.finished.emit()


def _install_dialog(tmp_path: Path, factory: Any, **kwargs: Any) -> Any:
    data_root = tmp_path / "data"
    runtime_dir = data_root / "tts_runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    return vid_mod.VoiceInstallProgressDialog(
        tier=kwargs.pop("tier", "low"),
        runtime_dir=str(runtime_dir),
        data_root=data_root,
        worker_factory=factory,
        **kwargs,
    )


def test_source_selection_defaults_custom_validation_and_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app()
    data_root = tmp_path / "data"
    prefs = data_root / "runtime" / "launcher_prefs.json"
    prefs.parent.mkdir(parents=True)
    prefs.write_text(json.dumps({"schema": 1, "mirror_mode": "cn"}), encoding="utf-8")
    monkeypatch.delenv("OPENVTS_MIRROR_MODE", raising=False)
    monkeypatch.delenv("OPENVTS_PIP_INDEX", raising=False)
    monkeypatch.delenv("OPENVTS_GITHUB_MIRROR", raising=False)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    assert read_saved_mirror_mode(data_root) == "cn"
    assert read_saved_source_selection(data_root).mode == "cn"

    monkeypatch.setenv("OPENVTS_MIRROR_MODE", "global")
    assert read_saved_mirror_mode(data_root) == "global"
    assert read_saved_source_selection(data_root).mode == "global"
    monkeypatch.delenv("OPENVTS_MIRROR_MODE", raising=False)

    created: list[_SignalInstallWorker] = []

    def factory(**kwargs: Any) -> _SignalInstallWorker:
        worker = _SignalInstallWorker(**kwargs)
        created.append(worker)
        return worker

    dialog = _install_dialog(tmp_path, factory)
    try:
        assert dialog._started is False
        assert dialog.source_combo.findData("cn") >= 0
        assert dialog.source_combo.findData("custom") >= 0
        assert dialog.current_source_selection().mode == "cn"
        assert dialog.start_btn.isHidden() is False
        dialog.source_combo.setCurrentIndex(dialog.source_combo.findData("global"))
        dialog.start_btn.click()
        app.processEvents()
        assert len(created) == 1
        assert created[0].started is True
        assert created[0].kwargs["mirror_mode"] == "global"
        assert created[0].kwargs["source_selection"].mode == "global"
        assert json.loads(prefs.read_text(encoding="utf-8"))["mirror_mode"] == "global"

        selection = DownloadSourceSelection(
            mode="custom",
            custom_kind="pypi",
            custom_url="https://mirror.example/simple?token=secret",
        ).normalized()
        assert selection.env_overrides() == {
            "OPENVTS_PIP_INDEX": "https://mirror.example/simple?token=secret"
        }
        for kind, env_name in (
            ("github", "OPENVTS_GITHUB_MIRROR"),
            ("hf", "HF_ENDPOINT"),
        ):
            url = f"https://{kind}.example/source"
            expected_url = url + "/" if kind == "github" else url
            assert DownloadSourceSelection(
                mode="custom", custom_kind=kind, custom_url=url
            ).normalized().env_overrides() == {env_name: expected_url}
        assert "secret" not in selection.selected_display()
        assert redact_source_url(
            "https://user:pass@mirror.example/simple?token=secret"
        ) == "https://mirror.example/simple"
        with pytest.raises(ValueError):
            validate_custom_source_url("pypi", "http://mirror.example/simple")
        with pytest.raises(ValueError):
            validate_custom_source_url("pypi", "https://127.0.0.1/simple")
        with pytest.raises(ValueError):
            validate_custom_source_url("github", "https://mirror.example/?x=1")
    finally:
        dialog.close()

    dialog2 = _install_dialog(tmp_path, factory)
    try:
        dialog2.source_combo.setCurrentIndex(dialog2.source_combo.findData("custom"))
        dialog2.custom_kind_combo.setCurrentIndex(
            dialog2.custom_kind_combo.findData("pypi")
        )
        dialog2.custom_url_edit.setText("https://mirror.example/simple?token=secret")
        dialog2._on_source_edited()
        assert "secret" not in dialog2.source_selected_label.text()
        dialog2.start_btn.click()
        app.processEvents()
        assert created[-1].kwargs["source_selection"].custom_kind == "pypi"
        assert created[-1].kwargs["source_selection"].custom_url.endswith("token=secret")
        saved = read_saved_source_selection(data_root)
        assert saved.mode == "custom"
        assert saved.custom_url == "https://mirror.example/simple?token=secret"
        assert "secret" not in saved.selected_display()
    finally:
        dialog2.close()

    invalid = _install_dialog(tmp_path, factory)
    try:
        invalid.source_combo.setCurrentIndex(invalid.source_combo.findData("custom"))
        invalid.custom_url_edit.setText("http://insecure.example/simple")
        invalid.start_btn.click()
        app.processEvents()
        assert "下载来源无效" in invalid.status_label.text()
        assert invalid._started is False
    finally:
        invalid.close()


def test_existing_custom_env_source_is_reused_before_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENVTS_PIP_INDEX", "https://env-mirror.example/simple?token=x")
    monkeypatch.delenv("OPENVTS_GITHUB_MIRROR", raising=False)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    endpoints = existing_custom_sources()
    assert len(endpoints) == 1
    assert endpoints[0].kind == "pypi"
    assert "token" not in endpoints[0].display
    created: list[_SignalInstallWorker] = []

    def factory(**kwargs: Any) -> _SignalInstallWorker:
        worker = _SignalInstallWorker(**kwargs)
        created.append(worker)
        return worker

    dialog = _install_dialog(tmp_path, factory)
    try:
        assert "env-mirror.example" in dialog.source_hint_label.text()
        dialog.source_combo.setCurrentIndex(dialog.source_combo.findData("custom"))
        assert dialog.custom_url_edit.text().startswith("https://env-mirror.example")
        selected = dialog.current_source_selection()
        assert selected.mode == "custom"
        assert selected.env_overrides() == {
            "OPENVTS_PIP_INDEX": "https://env-mirror.example/simple?token=x"
        }
        assert "token" not in dialog.source_selected_label.text()
        dialog.start_install()
        assert created[0].kwargs["source_selection"].mode == "custom"
    finally:
        dialog.close()


def test_worker_parses_real_progress_sources_and_passes_custom_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app()
    from openvts_live.storage import storage_policy

    captured: dict[str, Any] = {}

    class _FakeStdout:
        def __iter__(self) -> Any:
            return iter(
                [
                    "[SRC] actual=https://user:pass@mirror.example/simple?token=secret",
                    "[DL] file=model.bin received=1048576 total=4194304 speed_bps=524288 pct=25",
                    "[DL] file=extra.bin received=2097152 total=0 speed_bps=0 pct=0",
                    "[PROGRESS] 42% 正在安装依赖",
                    "[STAGE] Downloading weights from https://mirror.example/weights?token=abc",
                ]
            )

    class _FakeProc:
        pid = 4242

        def __init__(self) -> None:
            self.stdout = _FakeStdout()

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            return 0

        def poll(self) -> int | None:
            return None

    class _FakeGuard:
        def __init__(self, _proc: Any) -> None:
            pass

        def terminate(self) -> bool:
            return False

        def close(self) -> None:
            return None

    def fake_popen(cmd: list[str], **kwargs: Any) -> _FakeProc:
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return _FakeProc()

    monkeypatch.setattr(vid_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(vid_mod, "_ProcessTreeGuard", _FakeGuard)
    monkeypatch.setattr(storage_policy, "acquire_operation_lock", lambda *a, **k: "tok")
    monkeypatch.setattr(storage_policy, "release_operation_lock", lambda *a, **k: None)
    selection = DownloadSourceSelection(
        mode="custom",
        custom_kind="pypi",
        custom_url="https://mirror.example/simple?token=secret",
    )
    worker = vid_mod.VoiceEngineInstallWorker(
        runtime_dir=str(tmp_path / "data" / "tts_runtime"),
        python_exe="python",
        cancel_event=threading.Event(),
        tier="low",
        data_root=str(tmp_path / "data"),
        source_selection=selection,
        script_resolver=lambda _tier: tmp_path / "bootstrap.ps1",
    )
    worker._check_status = lambda: {"ready": True}  # type: ignore[method-assign]
    legacy: list[tuple[int, str]] = []
    details: list[InstallProgressSnapshot] = []
    reports: list[dict[str, Any]] = []
    worker.progress.connect(lambda pct, msg: legacy.append((pct, msg)))
    worker.progress_detail.connect(details.append)
    worker.completed.connect(reports.append)
    worker.run()
    assert reports and reports[0]["success"] is True
    cmd = captured["cmd"]
    assert cmd[cmd.index("-MirrorMode") + 1] == "auto"
    env = captured["kwargs"]["env"]
    assert env["OPENVTS_PIP_INDEX"] == "https://mirror.example/simple?token=secret"
    assert env["OPENVTS_MIRROR_MODE"] == "auto"
    assert any(pct == 25 and "1.0 / 4.0 MB" in msg for pct, msg in legacy)
    assert any(pct == 42 and "正在安装依赖" in msg for pct, msg in legacy)
    assert any(snapshot.package_downloaded_bytes == 3145728 for snapshot in details)
    last = details[-1]
    assert last.current_file == "extra.bin"
    assert last.file_total_bytes is None
    assert last.speed_bps is None
    assert last.package_total_bytes is None
    assert "secret" not in last.actual_source
    assert "weights" in last.actual_source
    assert "Downloading weights" not in " ".join(line for line in details[-1].stage.split())
    assert last.stage == "正在下载声音模型…"


def test_install_dialog_real_progress_known_unknown_speed_and_elapsed(
    tmp_path: Path,
) -> None:
    app = _app()
    created: list[_SignalInstallWorker] = []

    def factory(**kwargs: Any) -> _SignalInstallWorker:
        worker = _SignalInstallWorker(**kwargs)
        created.append(worker)
        return worker

    dialog = _install_dialog(tmp_path, factory)
    try:
        dialog.start_install()
        worker = created[0]
        worker.progress_detail.emit(
            InstallProgressSnapshot(
                stage="正在下载 model.safetensors",
                package_downloaded_bytes=120,
                package_total_bytes=400,
                current_file="model.safetensors",
                file_downloaded_bytes=120,
                file_total_bytes=400,
                speed_bps=2 * 1024 * 1024,
                selected_source="国内镜像",
                actual_source="https://user:pass@mirror.example/file?token=secret",
            )
        )
        app.processEvents()
        assert dialog.progress_bar.maximum() == 100
        assert dialog.progress_bar.value() == 30
        assert "120 B / 400 B" in dialog.package_label.text()
        assert "30%" in dialog.package_label.text()
        assert "model.safetensors" in dialog.file_label.text()
        assert "120 B / 400 B" in dialog.file_label.text()
        assert "2.0 MB/s" in dialog.speed_label.text()
        assert "mirror.example/file" in dialog.source_actual_label.text()
        assert "secret" not in dialog.source_actual_label.text()
        assert "user:pass" not in dialog.source_actual_label.text()

        worker.progress_detail.emit(
            InstallProgressSnapshot(
                stage="正在下载 archive.zip",
                package_downloaded_bytes=220,
                package_total_bytes=None,
                current_file="archive.zip",
                file_downloaded_bytes=220,
                file_total_bytes=None,
                speed_bps=None,
                selected_source="国内镜像",
                actual_source="https://mirror.example",
            )
        )
        app.processEvents()
        assert dialog.progress_bar.minimum() == 0
        assert dialog.progress_bar.maximum() == 0
        assert "总大小未知" in dialog.package_label.text()
        assert "总大小未知" in dialog.file_label.text()
        assert dialog.speed_label.text() == "下载速度：暂不可用"

        dialog._started_at = time.monotonic() - 1.3
        dialog._on_elapsed_tick()
        elapsed_text = dialog.elapsed_label.text()
        assert elapsed_text.startswith("已用时间：")
        assert float(elapsed_text.split("：", 1)[1].split()[0]) >= 1.0
        dialog.cancel_btn.click()
        assert worker.cancelled is True
        assert dialog.progress_bar.minimum() == 0
        assert dialog.progress_bar.maximum() == 100
        assert dialog.file_progress_bar.maximum() == 100
        frozen_value = dialog.progress_bar.value()
        worker.progress_detail.emit(
            InstallProgressSnapshot(
                stage="不应覆盖取消后的进度条",
                package_downloaded_bytes=380,
                package_total_bytes=400,
                speed_bps=1024,
            )
        )
        app.processEvents()
        assert dialog.progress_bar.value() == frozen_value
        worker.finish({"success": False, "cancelled": True, "message_zh": "安装已取消"})
        app.processEvents()
        assert dialog.progress_bar.maximum() == 100
        assert dialog.progress_bar.value() == frozen_value
    finally:
        dialog.close()


def test_install_dialog_failure_freezes_busy_progress_bars(tmp_path: Path) -> None:
    app = _app()
    created: list[_SignalInstallWorker] = []

    def factory(**kwargs: Any) -> _SignalInstallWorker:
        worker = _SignalInstallWorker(**kwargs)
        created.append(worker)
        return worker

    dialog = _install_dialog(tmp_path, factory)
    try:
        dialog.start_install()
        worker = created[0]
        worker.progress_detail.emit(
            InstallProgressSnapshot(stage="正在安装依赖", stage_percent=42, busy=True)
        )
        app.processEvents()
        assert dialog.progress_bar.value() == 42
        worker.progress_detail.emit(
            InstallProgressSnapshot(
                stage="正在下载 archive.zip",
                package_downloaded_bytes=220,
                package_total_bytes=None,
                current_file="archive.zip",
                file_downloaded_bytes=220,
                file_total_bytes=None,
                speed_bps=None,
                busy=True,
            )
        )
        app.processEvents()
        assert dialog.progress_bar.maximum() == 0
        assert dialog.file_progress_bar.maximum() == 0
        worker.finish(
            {
                "success": False,
                "cancelled": False,
                "message_zh": "安装失败：网络中断",
                "raw_error": "network",
            }
        )
        app.processEvents()
        assert dialog.progress_bar.minimum() == 0
        assert dialog.progress_bar.maximum() == 100
        assert dialog.progress_bar.value() == 42
        assert dialog.file_progress_bar.maximum() == 100
        worker.progress_detail.emit(
            InstallProgressSnapshot(
                package_downloaded_bytes=10,
                package_total_bytes=100,
                speed_bps=1024,
            )
        )
        worker.progress.emit(80, "不应覆盖失败后的进度条")
        app.processEvents()
        assert dialog.progress_bar.value() == 42
    finally:
        dialog.close()


def test_install_dialog_cancel_then_switch_source_and_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app()
    created: list[_SignalInstallWorker] = []

    def factory(**kwargs: Any) -> _SignalInstallWorker:
        worker = _SignalInstallWorker(**kwargs)
        created.append(worker)
        return worker

    dialog = _install_dialog(tmp_path, factory)
    try:
        dialog.source_combo.setCurrentIndex(dialog.source_combo.findData("global"))
        dialog.start_install()
        first = created[0]
        assert first.kwargs["mirror_mode"] == "global"
        dialog.cancel_btn.click()
        app.processEvents()
        assert first.cancelled is True
        assert dialog.status_label.text() == "正在取消下载…"
        first.finish({"success": False, "cancelled": True, "message_zh": "安装已取消"})
        app.processEvents()
        assert dialog._finished is True
        assert dialog.install_ok is False
        assert dialog.retry_btn.isHidden() is False
        assert dialog.source_combo.isEnabled() is True
        assert dialog.cancel_btn.text() == "关闭"
        assert "取消" in dialog.status_label.text()

        dialog.source_combo.setCurrentIndex(dialog.source_combo.findData("cn"))
        dialog.retry_btn.click()
        app.processEvents()
        assert len(created) == 2
        assert created[1].started is True
        assert created[1].kwargs["mirror_mode"] == "cn"
        created[1].finish({"success": True, "cancelled": False, "message_zh": "好了"})
        app.processEvents()
        assert dialog.install_ok is True
        assert dialog.progress_bar.value() == 100
    finally:
        dialog.close()


def test_install_dialog_failure_allows_reselect_and_retry(tmp_path: Path) -> None:
    app = _app()
    created: list[_SignalInstallWorker] = []

    def factory(**kwargs: Any) -> _SignalInstallWorker:
        worker = _SignalInstallWorker(**kwargs)
        created.append(worker)
        return worker

    dialog = _install_dialog(tmp_path, factory)
    try:
        dialog.start_install()
        created[0].finish(
            {
                "success": False,
                "cancelled": False,
                "message_zh": "安装失败：网络中断",
                "raw_error": "network",
            }
        )
        app.processEvents()
        assert dialog.install_ok is False
        assert dialog.retry_btn.isHidden() is False
        assert dialog.source_combo.isEnabled() is True
        assert dialog.status_label.text() == "安装失败：网络中断"
        dialog.source_combo.setCurrentIndex(dialog.source_combo.findData("global"))
        dialog.retry_btn.click()
        app.processEvents()
        assert len(created) == 2
        assert created[1].kwargs["mirror_mode"] == "global"
        created[1].finish({"success": True, "cancelled": False, "message_zh": "好了"})
        app.processEvents()
        assert dialog.install_ok is True
    finally:
        dialog.close()


def test_overlapping_install_dialogs_are_rejected(tmp_path: Path) -> None:
    app = _app()
    created: list[_SignalInstallWorker] = []

    def factory(**kwargs: Any) -> _SignalInstallWorker:
        worker = _SignalInstallWorker(**kwargs)
        created.append(worker)
        return worker

    first = _install_dialog(tmp_path, factory)
    second = _install_dialog(tmp_path, factory)
    try:
        first.start_install()
        assert len(created) == 1
        second.start_install()
        app.processEvents()
        assert len(created) == 1
        assert second._started is False
        assert "已有语音组件安装任务正在进行" in second.status_label.text()
        created[0].finish({"success": True, "cancelled": False, "message_zh": "好了"})
        app.processEvents()
        second.start_install()
        assert len(created) == 2
    finally:
        first.close()
        second.close()


def test_legacy_formatted_progress_message_updates_file_details_without_losing_pct(
    tmp_path: Path,
) -> None:
    app = _app()
    created: list[_SignalInstallWorker] = []

    def factory(**kwargs: Any) -> _SignalInstallWorker:
        worker = _SignalInstallWorker(**kwargs)
        created.append(worker)
        return worker

    dialog = _install_dialog(tmp_path, factory)
    try:
        dialog.start_install()
        created[0].progress.emit(42, "正在下载 model.bin：4.2 / 10.0 MB（2.0 MB/s）")
        app.processEvents()
        assert dialog.progress_bar.maximum() == 100
        assert dialog.progress_bar.value() == 42
        assert "model.bin" in dialog.file_label.text()
        assert "4.2 MB" in dialog.file_label.text()
        assert "10.0 MB" in dialog.file_label.text()
        assert "2.0 MB/s" in dialog.speed_label.text()
    finally:
        dialog.close()


def test_qwen_downloader_emits_structured_known_progress_and_honors_custom_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = tmp_path / "rt"
    digest = hashlib.sha256(b"model").hexdigest()
    monkeypatch.setitem(qwen_models.FILES, qwen_models.BASE, {"model.safetensors": (5, digest)})
    monkeypatch.setattr(qwen_models, "find_model", lambda *_a, **_k: None)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf-empty"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-empty"))
    calls: list[str] = []

    def fake_download(client: Any, url: str, dest: Path, **kwargs: Any) -> int:
        del client
        calls.append(url)
        if "fail.example" in url:
            raise qwen_models.dl.ModelDownloadError("network")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"model")
        callback = kwargs.get("on_progress")
        if callable(callback):
            callback("chunk", 5)
        return 5

    monkeypatch.setattr(qwen_models.dl, "_download_with_retry", fake_download)
    legacy: list[tuple[int, str]] = []
    details: list[InstallProgressSnapshot] = []
    qwen_models.download_models(
        runtime,
        (qwen_models.BASE,),
        "",
        threading.Event(),
        lambda pct, msg: legacy.append((pct, msg)),
        mirror_mode="cn",
        custom_endpoint="https://user:pass@custom-hf.example/base?token=secret",
        selected_source="自定义 HuggingFace 源：https://custom-hf.example/base",
        progress_detail=details.append,
    )
    assert calls and calls[0].startswith("https://user:pass@custom-hf.example/base?token=secret/")
    assert any("KB/s" in msg for _pct, msg in legacy)
    progress_events = [
        event
        for event in details
        if event.current_file and event.package_total_bytes == 5
    ]
    assert progress_events
    download_events = [
        event for event in progress_events if event.stage.startswith("正在下载")
    ]
    assert download_events
    event = download_events[-1]
    assert event.file_downloaded_bytes == 5
    assert event.file_total_bytes == 5
    assert event.file_percent == 100
    assert event.speed_bps is not None and event.speed_bps > 0
    assert "model.safetensors" in event.current_file
    assert event.actual_source == "https://custom-hf.example/base"
    assert "secret" not in event.actual_source
    assert "user:pass" not in event.actual_source
    assert event.selected_source.startswith("自定义 HuggingFace 源")

    failing_runtime = tmp_path / "rt_fail"
    calls.clear()
    details.clear()
    qwen_models.download_models(
        failing_runtime,
        (qwen_models.BASE,),
        "",
        threading.Event(),
        lambda *_: None,
        mirror_mode="cn",
        custom_endpoint="https://fail.example/hf",
        progress_detail=details.append,
    )
    assert len(calls) >= 2
    assert calls[0].startswith("https://fail.example/hf/")
    assert calls[1].startswith(qwen_models.dl.HF_MIRROR_BASE)
    assert any(
        event.actual_source == qwen_models.dl.HF_MIRROR_BASE for event in details
    )


class _InstallAwarePreviewWorker(QObject):
    finished_preview = Signal(bool, str)
    status_changed = Signal(str)
    progress_changed = Signal(object)
    warning_raised = Signal(str)
    install_needed = Signal(str, str)
    finished = Signal()

    behaviors: list[list[str]] = []
    created: list[_InstallAwarePreviewWorker] = []

    def __init__(self, pack: Any, **kwargs: Any) -> None:
        super().__init__()
        self.pack = pack
        self.kwargs = kwargs
        self._running = False
        self.stop_called = False
        self.behavior = self.behaviors.pop(0) if self.behaviors else ["ok"]
        self.created.append(self)

    def start(self) -> None:
        self._running = True
        if self.behavior[0] == "install":
            self.install_needed.emit(
                self.behavior[1] if len(self.behavior) > 1 else "high",
                "「高档语音」组件尚未安装或未就绪。",
            )
            self._running = False
            self.finished_preview.emit(False, "「高档语音」组件尚未安装或未就绪。")
            self.finished.emit()
            return
        self._running = False
        self.finished_preview.emit(True, "试听完成")
        self.finished.emit()

    def isRunning(self) -> bool:  # noqa: N802
        return self._running

    def request_stop(self) -> None:
        self.stop_called = True
        self._running = False
        self.finished_preview.emit(False, "试听已取消")
        self.finished.emit()


def test_creation_preview_prompts_install_keeps_tracks_and_retries_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app()
    repo = _make_repo(tmp_path)
    report = {"allowed_tiers": ["low", "medium", "high", "xhigh"], "tier_restrictions": {}}
    mixer = vp_mod.VoiceMixerDialog(repo, hardware_report=report)
    mixer.preview_tier_combo.setCurrentIndex(mixer.preview_tier_combo.findData("high"))
    mixer._is_headless_mode = lambda: False  # type: ignore[method-assign]
    import wave

    ref_wav = tmp_path / "参考.wav"
    with wave.open(str(ref_wav), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(24000)
        handle.writeframes(b"\x00\x00" * 2400)
    track = mixer._tracks[0]
    track.source_type = VoiceTrackSourceType.FILES
    track.file_paths = [str(ref_wav)]
    track.active_paths = [str(ref_wav)]
    track.import_state = "ready"
    track.denoise = True
    track.label = "参考.wav"
    mixer._rebuild_track_rows()
    before = mixer._draft_snapshot()
    prompts: list[dict[str, Any]] = []

    def fake_prompt(_parent: Any, **kwargs: Any) -> tuple[bool, str]:
        prompts.append(kwargs)
        return True, "已安装"

    monkeypatch.setattr(vp_mod, "prompt_and_install_voice_engine", fake_prompt)
    monkeypatch.setattr(vp_mod, "_VoicePreviewWorker", _InstallAwarePreviewWorker)
    _InstallAwarePreviewWorker.created = []
    _InstallAwarePreviewWorker.behaviors = [["install", "high"], ["ok"]]
    try:
        mixer._on_preview("normal")
        deadline = time.monotonic() + 3.0
        while len(_InstallAwarePreviewWorker.created) < 2 and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()
        assert len(prompts) == 1
        assert prompts[0]["tier"] == "high"
        assert len(_InstallAwarePreviewWorker.created) == 2
        assert mixer._draft_snapshot() == before
        assert "试听完成" in mixer.preview_status_label.text()
    finally:
        mixer._stop_preview_worker()
        mixer.close()


def test_voice_picker_widget_and_wizard_prompt_install_but_not_when_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app()
    repo = _make_repo(tmp_path)
    prompts: list[dict[str, Any]] = []

    def fake_prompt(_parent: Any, **kwargs: Any) -> tuple[bool, str]:
        prompts.append(kwargs)
        return True, "已安装"

    monkeypatch.setattr(vp_mod, "prompt_and_install_voice_engine", fake_prompt)
    monkeypatch.setattr(vp_mod, "_VoicePreviewWorker", _InstallAwarePreviewWorker)
    _InstallAwarePreviewWorker.created = []
    _InstallAwarePreviewWorker.behaviors = [["install", "low"], ["ok"]]
    picker = vp_mod.VoicePickerWidget(repo)
    picker._is_headless_mode = lambda: False  # type: ignore[method-assign]
    try:
        picker.select_voice("builtin_female")
        picker._on_preview_clicked()
        deadline = time.monotonic() + 3.0
        while len(_InstallAwarePreviewWorker.created) < 2 and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()
        assert len(prompts) == 1
        assert prompts[0]["tier"] == "low"
        assert len(_InstallAwarePreviewWorker.created) == 2
        assert "试听完成" in picker.preview_status_label.text()
    finally:
        picker._stop_preview_worker()
        picker.close()

    prompts.clear()
    _InstallAwarePreviewWorker.created = []
    _InstallAwarePreviewWorker.behaviors = [["ok"]]
    wizard = wizard_mod.PresetWizardWidget(repo)
    try:
        wizard.voice_picker._is_headless_mode = lambda: False  # type: ignore[method-assign]
        wizard.voice_picker.select_voice("builtin_female")
        wizard.voice_picker._on_preview_clicked()
        app.processEvents()
        assert prompts == []
        assert len(_InstallAwarePreviewWorker.created) == 1
        assert "试听完成" in wizard.voice_picker.preview_status_label.text()
    finally:
        wizard.voice_picker._stop_preview_worker()
        wizard.close()


def test_wizard_voice_preview_button_prompts_install_and_retries_at_most_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app()
    repo = _make_repo(tmp_path)
    prompts: list[dict[str, Any]] = []

    def fake_prompt(_parent: Any, **kwargs: Any) -> tuple[bool, str]:
        prompts.append(kwargs)
        return True, "已安装"

    monkeypatch.setattr(wizard_mod, "prompt_and_install_voice_engine", fake_prompt)
    monkeypatch.setattr(wizard_mod, "_VoicePreviewWorker", _InstallAwarePreviewWorker)
    _InstallAwarePreviewWorker.created = []
    _InstallAwarePreviewWorker.behaviors = [["install", "low"], ["ok"]]
    wizard = wizard_mod.PresetWizardWidget(repo)
    wizard._is_headless_mode = lambda: False  # type: ignore[method-assign]
    try:
        wizard.preview_voice_btn.click()
        deadline = time.monotonic() + 3.0
        while len(_InstallAwarePreviewWorker.created) < 2 and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()
        assert len(prompts) == 1
        assert prompts[0]["tier"] == "low"
        assert len(_InstallAwarePreviewWorker.created) == 2
        assert "试听完成" in wizard.preview_status_label.text()
    finally:
        wizard._stop_preview_worker()
        wizard.close()

    prompts.clear()
    _InstallAwarePreviewWorker.created = []
    _InstallAwarePreviewWorker.behaviors = [["install", "low"], ["install", "low"]]
    wizard2 = wizard_mod.PresetWizardWidget(repo)
    wizard2._is_headless_mode = lambda: False  # type: ignore[method-assign]
    try:
        wizard2.preview_voice_btn.click()
        deadline = time.monotonic() + 3.0
        while len(_InstallAwarePreviewWorker.created) < 2 and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()
        time.sleep(0.05)
        app.processEvents()
        assert len(prompts) == 1
        assert len(_InstallAwarePreviewWorker.created) == 2
        assert wizard2._preview_worker is None
        assert wizard2._pending_retry_voice_preview is False
    finally:
        wizard2._stop_preview_worker()
        wizard2.close()


def test_installed_creation_and_track_picker_preview_do_not_prompt_but_missing_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app()
    repo = _make_repo(tmp_path)
    report = {"allowed_tiers": ["low", "medium", "high", "xhigh"], "tier_restrictions": {}}
    prompts: list[dict[str, Any]] = []

    def fake_prompt(_parent: Any, **kwargs: Any) -> tuple[bool, str]:
        prompts.append(kwargs)
        return True, "已安装"

    monkeypatch.setattr(vp_mod, "prompt_and_install_voice_engine", fake_prompt)
    monkeypatch.setattr(vp_mod, "_VoicePreviewWorker", _InstallAwarePreviewWorker)
    _InstallAwarePreviewWorker.created = []
    _InstallAwarePreviewWorker.behaviors = [["ok"]]
    mixer = vp_mod.VoiceMixerDialog(repo, hardware_report=report)
    mixer._is_headless_mode = lambda: False  # type: ignore[method-assign]
    track = mixer._tracks[0]
    track.source_type = VoiceTrackSourceType.BUILTIN
    track.voice_id = "melo_zh_ZH"
    track.label = "Test"
    mixer._rebuild_track_rows()
    try:
        mixer._on_preview("normal")
        app.processEvents()
        assert prompts == []
        assert "试听完成" in mixer.preview_status_label.text()
    finally:
        mixer._stop_preview_worker()
        mixer.close()

    _InstallAwarePreviewWorker.created = []
    _InstallAwarePreviewWorker.behaviors = [["install", "low"], ["ok"]]
    track_picker = vp_mod.TrackVoicePickerDialog(repo=repo)
    track_picker._is_headless_mode = lambda: False  # type: ignore[method-assign]
    try:
        track_picker._on_preview_clicked()
        deadline = time.monotonic() + 3.0
        while len(_InstallAwarePreviewWorker.created) < 2 and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()
        assert len(prompts) == 1
        assert prompts[0]["tier"] == "low"
        assert len(_InstallAwarePreviewWorker.created) == 2
        assert "试听完成" in track_picker.preview_status_label.text()
    finally:
        track_picker._stop_preview_worker()
        track_picker.close()


def test_settings_install_worker_wrapper_forwards_saved_source_selection(
    tmp_path: Path,
) -> None:
    from openvts_live.ui.widgets.settings_dialog import _VoiceLabInstallWorker

    worker = _VoiceLabInstallWorker(
        runtime_dir=str(tmp_path / "data" / "tts_runtime"),
        python_exe="python",
        cancel_event=threading.Event(),
        tier="low",
        source_selection=DownloadSourceSelection(mode="cn"),
    )
    cmd = worker._build_command(tmp_path / "bootstrap.ps1", "python")
    assert cmd[cmd.index("-MirrorMode") + 1] == "cn"
    assert worker.source_selection.mode == "cn"


def test_xhigh_worker_passes_selected_source_to_model_downloader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app()
    captured: dict[str, Any] = {}

    def fake_download_models(
        runtime: Path,
        repos: tuple[str, ...],
        endpoint: str,
        cancel: threading.Event,
        progress: Any,
        **kwargs: Any,
    ) -> None:
        captured.update(
            runtime=runtime,
            repos=repos,
            endpoint=endpoint,
            cancel=cancel,
            progress=progress,
            **kwargs,
        )

    monkeypatch.setattr(qwen_models, "download_models", fake_download_models)
    selection = DownloadSourceSelection(
        mode="custom",
        custom_kind="hf",
        custom_url="https://custom-hf.example/base?token=secret",
    )
    worker = vid_mod.VoiceEngineInstallWorker(
        runtime_dir=str(tmp_path / "data" / "tts_runtime"),
        python_exe="python",
        cancel_event=threading.Event(),
        tier="xhigh",
        qwen_repos=(qwen_models.BASE,),
        data_root=str(tmp_path / "data"),
        source_selection=selection,
    )
    worker._check_status = lambda: {"ready": True}  # type: ignore[method-assign]
    reports: list[dict[str, Any]] = []
    worker.completed.connect(reports.append)
    worker._download_qwen_models(
        {"hf_endpoint": "https://stamp-hf.example"},
        repair=False,
    )
    assert captured["mirror_mode"] == "auto"
    assert captured["custom_endpoint"] == "https://custom-hf.example/base?token=secret"
    assert captured["selected_source"] == "自定义 HuggingFace 源：https://custom-hf.example/base"
    assert "secret" not in captured["selected_source"]
    assert callable(captured["progress_detail"])
    assert reports and reports[0]["success"] is True


def test_switch_to_official_clears_stale_custom_sources_and_keeps_auto(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app()
    real_download_models = qwen_models.download_models
    base_env = {
        "OPENVTS_PIP_INDEX": "https://old-pip.example/simple",
        "OPENVTS_GITHUB_MIRROR": "https://old-gh.example/",
        "HF_ENDPOINT": "https://old-hf.example",
        "OPENVTS_ROCM_INDEX": "https://old-rocm.example/",
        "KEEP_ME": "1",
    }
    global_worker = vid_mod.VoiceEngineInstallWorker(
        runtime_dir=str(tmp_path / "data" / "tts_runtime"),
        python_exe="python",
        cancel_event=threading.Event(),
        tier="low",
        source_selection=DownloadSourceSelection(mode="global"),
    )
    global_env = global_worker._source_env_for_child(base_env)
    for key in (
        "OPENVTS_PIP_INDEX",
        "OPENVTS_GITHUB_MIRROR",
        "HF_ENDPOINT",
        "OPENVTS_ROCM_INDEX",
    ):
        assert key not in global_env
    assert global_env["OPENVTS_MIRROR_MODE"] == "global"
    assert global_env["KEEP_ME"] == "1"
    cmd = global_worker._build_command(tmp_path / "bootstrap.ps1", "python")
    assert cmd[cmd.index("-MirrorMode") + 1] == "global"

    auto_worker = vid_mod.VoiceEngineInstallWorker(
        runtime_dir=str(tmp_path / "data" / "tts_runtime"),
        python_exe="python",
        cancel_event=threading.Event(),
        tier="low",
        source_selection=DownloadSourceSelection(mode="auto"),
    )
    auto_env = auto_worker._source_env_for_child(base_env)
    for key, value in base_env.items():
        assert auto_env[key] == value
    assert auto_env["OPENVTS_MIRROR_MODE"] == "auto"

    custom_worker = vid_mod.VoiceEngineInstallWorker(
        runtime_dir=str(tmp_path / "data" / "tts_runtime"),
        python_exe="python",
        cancel_event=threading.Event(),
        tier="low",
        source_selection=DownloadSourceSelection(
            mode="custom",
            custom_kind="pypi",
            custom_url="https://new-pip.example/simple",
        ),
    )
    custom_env = custom_worker._source_env_for_child(base_env)
    assert custom_env["OPENVTS_PIP_INDEX"] == "https://new-pip.example/simple"
    assert custom_env["HF_ENDPOINT"] == "https://old-hf.example"
    assert custom_env["OPENVTS_MIRROR_MODE"] == "auto"

    captured: dict[str, Any] = {}

    def fake_download_models(
        runtime: Path,
        repos: tuple[str, ...],
        endpoint: str,
        cancel: threading.Event,
        progress: Any,
        **kwargs: Any,
    ) -> None:
        del runtime, repos, cancel, progress
        captured.update(endpoint=endpoint, **kwargs)

    monkeypatch.setattr(qwen_models, "download_models", fake_download_models)
    xhigh = vid_mod.VoiceEngineInstallWorker(
        runtime_dir=str(tmp_path / "data" / "tts_runtime"),
        python_exe="python",
        cancel_event=threading.Event(),
        tier="xhigh",
        qwen_repos=(qwen_models.BASE,),
        data_root=str(tmp_path / "data"),
        source_selection=DownloadSourceSelection(mode="global"),
    )
    xhigh._check_status = lambda: {"ready": True}  # type: ignore[method-assign]
    xhigh._download_qwen_models({"hf_endpoint": "https://old-hf.example/base"})
    assert captured["endpoint"] == ""
    assert captured["mirror_mode"] == "global"
    assert captured["custom_endpoint"] == ""

    runtime = tmp_path / "rt_global"
    digest = hashlib.sha256(b"model").hexdigest()
    monkeypatch.setitem(qwen_models.FILES, qwen_models.BASE, {"model.safetensors": (5, digest)})
    monkeypatch.setattr(qwen_models, "find_model", lambda *_a, **_k: None)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf-empty"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-empty"))
    urls: list[str] = []

    def fake_download(client: Any, url: str, dest: Path, **kwargs: Any) -> int:
        del client
        urls.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"model")
        callback = kwargs.get("on_progress")
        if callable(callback):
            callback("chunk", 5)
        return 5

    monkeypatch.setattr(qwen_models.dl, "_download_with_retry", fake_download)
    real_download_models(
        runtime,
        (qwen_models.BASE,),
        "https://old-hf.example/base",
        threading.Event(),
        lambda *_: None,
        mirror_mode="global",
    )
    assert urls and urls[0].startswith("https://huggingface.co/")
    assert all("old-hf.example" not in url for url in urls)


def test_install_sources_documented_in_powershell_scripts() -> None:
    root = Path(__file__).resolve().parent.parent
    voicelab = (root / "scripts" / "bootstrap_voicelab.ps1").read_text(encoding="utf-8")
    qwen = (root / "scripts" / "bootstrap_qwen_tts.ps1").read_text(encoding="utf-8")
    for token in (
        "[SRC] actual=",
        "OPENVTS_PIP_INDEX",
        "OPENVTS_GITHUB_MIRROR",
        "$urls = @($chinaZips + @($officialZip))",
        "$safeLogText = Get-OpenVtsRedactedLogText -Text $Text",
    ):
        assert token in voicelab, token
    for token in (
        "[SRC] actual=",
        "OPENVTS_PIP_INDEX",
        "HF_ENDPOINT",
        "OPENVTS_GITHUB_MIRROR",
        "Add-QwenActualSource",
        "Get-OpenVtsRedactedLogText -Text $line",
        "$(Get-OpenVtsSourceDisplay -Url $IndexUrl)",
    ):
        assert token in qwen, token


def test_qwen_torch_uv_failure_message_redacts_source_but_pip_keeps_raw_url(
    tmp_path: Path,
) -> None:
    shells = [name for name in ("powershell.exe", "pwsh") if shutil.which(name)]
    if not shells:
        pytest.skip("PowerShell unavailable")
    root = Path(__file__).resolve().parent.parent
    qwen_script = root / "scripts" / "bootstrap_qwen_tts.ps1"
    common_script = root / "scripts" / "storage_common.ps1"
    fixture = tmp_path / "torch_fallback_fixture.ps1"
    fixture.write_text(
        r'''param(
    [Parameter(Mandatory = $true)][string]$QwenScript,
    [Parameter(Mandatory = $true)][string]$CommonScript,
    [Parameter(Mandatory = $true)][string]$IndexUrl,
    [Parameter(Mandatory = $true)][string]$OutPath
)
$ErrorActionPreference = 'Stop'
. $CommonScript
$tokens = $null
$errors = $null
$parserType = [System.Management.Automation.Language.Parser]
$ast = $parserType::ParseFile($QwenScript, [ref]$tokens, [ref]$errors)
if ($errors -and $errors.Count -gt 0) { throw ($errors[0].Message) }
$funcType = [System.Management.Automation.Language.FunctionDefinitionAst]
$func = $ast.Find({
    param($node)
    if ($node -isnot $funcType) { return $false }
    $node.Name -eq 'Install-TorchFromIndex'
}, $true)
if ($null -eq $func) { throw 'Install-TorchFromIndex not found' }
$useUv = $true
$uvExePath = 'C:\fake\uv.exe'
$VenvPython = 'C:\fake\python.exe'
$script:calls = New-Object System.Collections.ArrayList
function Invoke-NativeSafe {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [Parameter(Mandatory = $false)][string[]]$Arguments = @(),
        [switch]$CaptureOnly
    )
    $null = $script:calls.Add([pscustomobject]@{
        FilePath = $FilePath
        Arguments = @($Arguments)
    })
    if ($FilePath -eq $uvExePath) {
        return [pscustomobject]@{ ExitCode = 1; Stdout = ''; Stderr = 'uv failed' }
    }
    return [pscustomobject]@{ ExitCode = 0; Stdout = 'pip ok'; Stderr = '' }
}
Invoke-Expression $func.Extent.Text
$result = Install-TorchFromIndex -IndexUrl $IndexUrl -Pkgs @('torch', 'torchaudio')
[pscustomobject]@{
    Calls = @($script:calls)
    ExitCode = [int]$result.ExitCode
} | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $OutPath -Encoding utf8
''',
        encoding="ascii",
    )

    def run_fixture(shell: str, script_path: Path, out_path: Path) -> tuple[str, dict[str, Any]]:
        completed = subprocess.run(
            [
                shell,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(fixture),
                "-QwenScript",
                str(script_path),
                "-CommonScript",
                str(common_script),
                "-IndexUrl",
                "https://fake-user:fake-pass@mirror.example/whl?token=secret123",
                "-OutPath",
                str(out_path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
        payload = json.loads(out_path.read_text(encoding="utf-8-sig"))
        return completed.stdout + completed.stderr, payload

    source_text = qwen_script.read_text(encoding="utf-8")
    fixed_expression = "$(Get-OpenVtsSourceDisplay -Url $IndexUrl)"
    assert fixed_expression in source_text
    legacy_script = tmp_path / "legacy_bootstrap_qwen_tts.ps1"
    legacy_script.write_text(
        source_text.replace(fixed_expression, "$IndexUrl"),
        encoding="utf-8",
    )
    old_output, old_payload = run_fixture(
        shells[0], legacy_script, tmp_path / "legacy_result.json"
    )
    assert "fake-user" in old_output
    assert "fake-pass" in old_output
    assert "token=secret123" in old_output
    assert old_payload["ExitCode"] == 0

    for index, shell in enumerate(shells):
        output, payload = run_fixture(
            shell, qwen_script, tmp_path / f"fixed_result_{index}.json"
        )
        assert (
            "[qwen-tts] uv pip install torch failed via https://mirror.example/whl; "
            "retrying with python -m pip..."
        ) in output
        for secret in ("fake-user", "fake-pass", "token=secret123"):
            assert secret not in output
        calls = payload["Calls"]
        assert len(calls) == 2
        assert str(calls[0]["FilePath"]).endswith("uv.exe")
        assert str(calls[1]["FilePath"]).endswith("python.exe")
        for call in calls:
            arguments = [str(item) for item in call["Arguments"]]
            assert "--index-url" in arguments
            assert arguments[arguments.index("--index-url") + 1] == (
                "https://fake-user:fake-pass@mirror.example/whl?token=secret123"
            )


def test_install_error_extraction_ignores_source_lines_and_redacts_urls(
    tmp_path: Path,
) -> None:
    msg = vid_mod._format_voicelab_install_error(
        [
            "[SRC] actual=https://user:pass@mirror.example/path?token=secret",
            "[STAGE] Downloading weights from https://mirror.example/w?token=secret",
        ],
        last_error="",
        exit_code=1,
        runtime_dir=str(tmp_path / "rt"),
        tier="low",
    )
    assert "镜像" not in msg
    assert "mirror.example" not in msg
    assert "secret" not in msg
    assert "退出码 1" in msg

    msg2 = vid_mod._format_voicelab_install_error(
        [],
        last_error="ERROR: failed https://user:pass@mirror.example/x?token=secret",
        exit_code=2,
        runtime_dir=str(tmp_path / "rt"),
        tier="low",
    )
    assert "user:pass" not in msg2
    assert "token=secret" not in msg2
    assert "mirror.example" in msg2

