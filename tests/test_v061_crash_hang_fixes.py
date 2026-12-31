"""CI-safe regression tests for v0.6.1 Windows crash shield, preview reuse & HF hang fixes.

All tests run with zero GPU and zero ``torch`` installed.
"""

from __future__ import annotations

import contextlib
import logging
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from openvts_live import logging_setup
from openvts_live.models.assets import VoiceGender, VoicePack, VoiceTrack, VoiceTrackSourceType
from openvts_live.tts import voicemixer_engine as vm_mod
from openvts_live.tts.engine import SynthesizedAudio


def _restore_logging_diag_state(
    monkeypatch: pytest.MonkeyPatch,
    *,
    orig_stdout: Any,
    orig_stderr: Any,
    orig_sys_hook: Any,
    orig_thread_hook: Any,
) -> None:
    """Tear down crash diagnostics globals cleanly after a test."""
    import faulthandler

    with pytest.MonkeyPatch.context():
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        sys.excepthook = orig_sys_hook
        import threading

        threading.excepthook = orig_thread_hook

    if logging_setup._CRASH_DIAG_FILE_HANDLER is not None:
        logger = logging.getLogger(logging_setup.PACKAGE_LOGGER_NAME)
        logger.removeHandler(logging_setup._CRASH_DIAG_FILE_HANDLER)
        logging_setup._CRASH_DIAG_FILE_HANDLER.close()
        logging_setup._CRASH_DIAG_FILE_HANDLER = None

    with contextlib.suppress(Exception):
        faulthandler.disable()

    for handle in list(logging_setup._CRASH_DIAG_HANDLES.values()):
        with contextlib.suppress(OSError):
            handle.close()
    logging_setup._CRASH_DIAG_HANDLES.clear()
    logging_setup._CRASH_DIAG_HOOKS_INSTALLED = False
    logging_setup._CRASH_DIAG_RESULT["app_log"] = None
    logging_setup._CRASH_DIAG_RESULT["crash_log"] = None
    logging_setup._LOGGING_CONFIGURED = False
    logger = logging.getLogger(logging_setup.PACKAGE_LOGGER_NAME)
    for existing in list(logger.handlers):
        logger.removeHandler(existing)
    logger.setLevel(logging.NOTSET)


def test_crash_diagnostics_redirects_none_streams_and_creates_crash_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    orig_stdout = sys.stdout
    orig_stderr = sys.stderr
    orig_sys_hook = sys.excepthook
    orig_thread_hook = threading.excepthook
    logs_dir = tmp_path / "logs"

    try:
        monkeypatch.setattr(sys, "stdout", None)
        monkeypatch.setattr(sys, "stderr", None)

        result = logging_setup.install_runtime_crash_diagnostics(logs_dir)
        assert result["app_log"] == logs_dir / "app.log"
        assert result["crash_log"] == logs_dir / "crash.log"
        assert (logs_dir / "app.log").is_file()
        assert (logs_dir / "crash.log").is_file()
        assert sys.stdout is not None
        assert sys.stderr is not None

        # Idempotent second call must not leak extra FileHandlers.
        logger = logging.getLogger(logging_setup.PACKAGE_LOGGER_NAME)
        before_count = len(logger.handlers)
        result2 = logging_setup.install_runtime_crash_diagnostics(logs_dir)
        assert result2 == result
        assert len(logger.handlers) == before_count
    finally:
        _restore_logging_diag_state(
            monkeypatch,
            orig_stdout=orig_stdout,
            orig_stderr=orig_stderr,
            orig_sys_hook=orig_sys_hook,
            orig_thread_hook=orig_thread_hook,
        )


def test_crash_diagnostics_preserves_real_stdout_for_mcp_stdio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import threading

    orig_stdout = sys.stdout
    orig_stderr = sys.stderr
    orig_sys_hook = sys.excepthook
    orig_thread_hook = threading.excepthook
    fake_stdout = io.StringIO()
    logs_dir = tmp_path / "logs"

    try:
        monkeypatch.setattr(sys, "stdout", fake_stdout)
        monkeypatch.setattr(sys, "stderr", None)

        logging_setup.install_runtime_crash_diagnostics(logs_dir)
        assert sys.stdout is fake_stdout
        assert sys.stderr is not None
        assert sys.stderr is not fake_stdout
    finally:
        _restore_logging_diag_state(
            monkeypatch,
            orig_stdout=orig_stdout,
            orig_stderr=orig_stderr,
            orig_sys_hook=orig_sys_hook,
            orig_thread_hook=orig_thread_hook,
        )


def test_preview_worker_reuses_shared_engine_without_closing_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from openvts_live.ui.widgets import voice_picker as vp_mod

    class _FakeSharedEngine:
        def __init__(self) -> None:
            self.synth_calls = 0
            self.closed = False

        def is_real_model_ready(self) -> bool:
            return True

        def synthesize(self, text: str, **kwargs: Any) -> SynthesizedAudio:
            del kwargs
            self.synth_calls += 1
            t = np.arange(2205, dtype=np.float32) / 22050.0
            wave = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
            return SynthesizedAudio(
                samples=wave,
                sample_rate=22050,
                duration_sec=0.1,
                voice_id="v1",
                text=text,
                engine_name="openvoice-v2-melo",
                synthesis_mode_detail="shared-test",
            )

        def close(self) -> None:
            self.closed = True

    def _boom_factory(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("create_tts_engine must NOT be called when shared_engine is given")

    monkeypatch.setattr("openvts_live.tts.factory.create_tts_engine", _boom_factory)

    shared = _FakeSharedEngine()
    pack = VoicePack(
        id="v_test",
        name="Test",
        is_builtin=False,
        gender=VoiceGender.FEMALE,
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="zh_default",
                weight=1.0,
            )
        ],
    )
    worker = vp_mod._VoicePreviewWorker(
        pack,
        models_dir=tmp_path,
        headless=True,
        shared_engine=shared,
    )
    results: list[tuple[bool, str]] = []
    worker.finished_preview.connect(lambda ok, msg: results.append((ok, msg)))
    worker.run()

    assert shared.synth_calls == 1
    assert shared.closed is False
    assert results and results[0][0] is True
    assert "shared-test" in results[0][1]
    assert vp_mod.drain_active_preview_workers(timeout_ms=500) == 0


def test_preview_worker_rejects_silent_audio_without_opening_player(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Negative safety check: near-silent / all-zero audio must NEVER report success."""
    from openvts_live.tts import playback as playback_mod
    from openvts_live.ui.widgets import voice_picker as vp_mod

    class _SilentSharedEngine:
        def is_real_model_ready(self) -> bool:
            return True

        def synthesize(self, text: str, **kwargs: Any) -> SynthesizedAudio:
            return SynthesizedAudio(
                samples=np.zeros(2205, dtype=np.float32),
                sample_rate=22050,
                duration_sec=0.1,
                voice_id="v1",
                text=text,
                engine_name="openvoice-v2-melo",
            )

        def close(self) -> None:
            pass

    class _MustNotPlay:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            raise AssertionError("AudioPlayer must NOT be created for silent audio")

    monkeypatch.setattr(playback_mod, "AudioPlayer", _MustNotPlay)
    pack = VoicePack(
        id="v_silent",
        name="Silent",
        is_builtin=False,
        gender=VoiceGender.FEMALE,
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="zh_default",
                weight=1.0,
            )
        ],
    )
    worker = vp_mod._VoicePreviewWorker(
        pack,
        models_dir=tmp_path,
        headless=True,
        shared_engine=_SilentSharedEngine(),
    )
    results: list[tuple[bool, str]] = []
    worker.finished_preview.connect(lambda ok, msg: results.append((ok, msg)))
    worker.run()

    assert len(results) == 1
    assert results[0][0] is False
    assert "静音" in results[0][1]


def test_crash_diagnostics_excepthook_redacts_once_with_none_streams(tmp_path: Path) -> None:
    logs_dir = tmp_path / "logs"
    script = (
        "import sys, traceback\n"
        "from pathlib import Path\n"
        "from openvts_live import logging_setup\n"
        "sys.stdout = None\n"
        "sys.stderr = None\n"
        f"logging_setup.install_runtime_crash_diagnostics(Path({str(logs_dir)!r}))\n"
        "try:\n"
        "    raise RuntimeError('api_key=sk-SUPERSECRET123 Bearer token123')\n"
        "except RuntimeError:\n"
        "    sys.excepthook(*sys.exc_info())\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    app_log = (logs_dir / "app.log").read_text(encoding="utf-8")
    assert app_log.count("Traceback (most recent call last):") == 1
    assert app_log.count("sys.excepthook") == 1
    assert "sk-SUPERSECRET123" not in app_log
    assert "Bearer token123" not in app_log
    assert "[REDACTED]" in app_log


def test_crash_diagnostics_no_duplicate_logs_and_preserves_cli_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    orig_stdout = sys.stdout
    orig_stderr = sys.stderr
    orig_sys_hook = sys.excepthook
    orig_thread_hook = threading.excepthook
    logs_dir = tmp_path / "logs"

    try:
        monkeypatch.setattr(sys, "stdout", None)
        monkeypatch.setattr(sys, "stderr", None)

        # Sequence matching launch_gui -> launch_desktop_app -> crash diagnostics
        logging_setup.install_runtime_crash_diagnostics(logs_dir)
        if not logging_setup.is_logging_configured():
            logging_setup.configure_logging()
        logging_setup.install_runtime_crash_diagnostics(logs_dir)

        log = logging_setup.get_logger("test.dedup")
        log.info("SINGLE_LINE_MARKER_061")
        for h in logging.getLogger(logging_setup.PACKAGE_LOGGER_NAME).handlers:
            h.flush()
        if sys.stderr is not None:
            sys.stderr.flush()

        app_log = (logs_dir / "app.log").read_text(encoding="utf-8")
        assert app_log.count("SINGLE_LINE_MARKER_061") == 1

        # Pre-configured CLI log level (e.g. --log-level DEBUG) must be preserved
        logging_setup.configure_logging(level="DEBUG", stream=sys.stderr)
        if not logging_setup.is_logging_configured():
            logging_setup.configure_logging(level="INFO")
        logger = logging.getLogger(logging_setup.PACKAGE_LOGGER_NAME)
        assert logger.level == logging.DEBUG
    finally:
        _restore_logging_diag_state(
            monkeypatch,
            orig_stdout=orig_stdout,
            orig_stderr=orig_stderr,
            orig_sys_hook=orig_sys_hook,
            orig_thread_hook=orig_thread_hook,
        )


def test_preview_worker_blocked_past_drain_exits_cleanly_without_qthread_abort(
    tmp_path: Path,
) -> None:
    pytest.importorskip("PySide6")
    script = (
        "import os, threading, time\n"
        "os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')\n"
        "from PySide6.QtCore import QCoreApplication\n"
        "from openvts_live.models.assets import "
        "VoiceGender, VoicePack, VoiceTrack, VoiceTrackSourceType\n"
        "from openvts_live.ui.widgets import voice_picker as vp_mod\n"
        "app = QCoreApplication([])\n"
        "started = threading.Event()\n"
        "class _BlockingEngine:\n"
        "    def is_real_model_ready(self):\n"
        "        return True\n"
        "    def synthesize(self, *args, **kwargs):\n"
        "        started.set()\n"
        "        time.sleep(5.0)\n"
        "        raise RuntimeError('should be terminated on process exit')\n"
        "pack = VoicePack(\n"
        "    id='v_block', name='Block', is_builtin=False, gender=VoiceGender.FEMALE,\n"
        "    tracks=[VoiceTrack(index=0, source_type=VoiceTrackSourceType.BUILTIN,\n"
        "                       voice_id='zh_default', weight=1.0)],\n"
        ")\n"
        "worker = vp_mod._VoicePreviewWorker(\n"
        f"    pack, models_dir={str(tmp_path)!r}, headless=True, "
        "shared_engine=_BlockingEngine()\n"
        ")\n"
        "vp_mod._ACTIVE_PREVIEW_WORKERS.add(worker)\n"
        "worker.start()\n"
        "assert started.wait(timeout=2.0), 'worker did not enter synthesize'\n"
        "remaining = vp_mod.drain_active_preview_workers(timeout_ms=100)\n"
        "assert remaining == 1\n"
        "del worker\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
    )
    assert proc.returncode == 0, (
        f"Process aborted with {proc.returncode}: stdout={proc.stdout}\nstderr={proc.stderr}"
    )


def test_configure_voicelab_env_sets_timeouts_and_syncs_hf_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt = tmp_path / "tts_runtime"
    rt.mkdir(parents=True)
    (rt / vm_mod.READY_STAMP_FILENAME).write_text(
        '{"ready": true, "hf_endpoint": "https://hf-mirror.com"}',
        encoding="utf-8",
    )

    fake_hf_constants = types.ModuleType("huggingface_hub.constants")
    fake_hf_constants.ENDPOINT = "https://huggingface.co"  # type: ignore[attr-defined]
    fake_hf_constants.HUGGINGFACE_CO_URL_TEMPLATE = (  # type: ignore[attr-defined]
        "https://huggingface.co/{repo_id}/resolve/{revision}/{filename}"
    )
    fake_hf_dl = types.ModuleType("huggingface_hub.file_download")
    fake_hf_dl.ENDPOINT = "https://huggingface.co"  # type: ignore[attr-defined]
    fake_hf_dl.HUGGINGFACE_CO_URL_TEMPLATE = (  # type: ignore[attr-defined]
        "https://huggingface.co/{repo_id}/resolve/{revision}/{filename}"
    )
    fake_hf_api = types.ModuleType("huggingface_hub.hf_api")
    fake_hf_api.ENDPOINT = "https://huggingface.co"  # type: ignore[attr-defined]
    fake_hf_api.api = types.SimpleNamespace(endpoint="https://huggingface.co")  # type: ignore[attr-defined]
    fake_hub = types.ModuleType("transformers.utils.hub")
    fake_hub.HUGGINGFACE_CO_RESOLVE_ENDPOINT = "https://huggingface.co"  # type: ignore[attr-defined]
    fake_hub.HUGGINGFACE_CO_PREFIX = (  # type: ignore[attr-defined]
        "https://huggingface.co/{model_id}/resolve/{revision}/{filename}"
    )

    monkeypatch.setitem(sys.modules, "huggingface_hub.constants", fake_hf_constants)
    monkeypatch.setitem(sys.modules, "huggingface_hub.file_download", fake_hf_dl)
    monkeypatch.setitem(sys.modules, "huggingface_hub.hf_api", fake_hf_api)
    monkeypatch.setitem(sys.modules, "transformers.utils.hub", fake_hub)

    touched_env_vars = (
        "HF_ENDPOINT",
        "HF_HUB_ETAG_TIMEOUT",
        "HF_HUB_DOWNLOAD_TIMEOUT",
        "HF_HOME",
        "NLTK_DATA",
        "HF_HUB_DISABLE_XET",
        "VOICELAB_CHECKPOINTS_DIR",
        "VOICELAB_VOICES_DIR",
        "VOICELAB_SYNTHETIC_DIR",
        "VOICELAB_CACHE_DIR",
    )
    env_snapshot = {k: os.environ.get(k) for k in touched_env_vars}
    monkeypatch.setattr(vm_mod, "_AUTO_INJECTED_HF_ENDPOINT", None)
    try:
        monkeypatch.delenv("HF_ENDPOINT", raising=False)
        monkeypatch.delenv("HF_HUB_ETAG_TIMEOUT", raising=False)
        monkeypatch.delenv("HF_HUB_DOWNLOAD_TIMEOUT", raising=False)

        vm_mod._configure_voicelab_env(rt)

        assert os.environ["HF_HUB_ETAG_TIMEOUT"] == "15"
        assert os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] == "60"
        assert os.environ["HF_ENDPOINT"] == "https://hf-mirror.com"
        assert fake_hf_constants.ENDPOINT == "https://hf-mirror.com"  # type: ignore[attr-defined]
        assert fake_hf_constants.HUGGINGFACE_CO_URL_TEMPLATE.startswith(  # type: ignore[attr-defined]
            "https://hf-mirror.com/"
        )
        assert fake_hf_dl.ENDPOINT == "https://hf-mirror.com"  # type: ignore[attr-defined]
        assert fake_hf_api.api.endpoint == "https://hf-mirror.com"  # type: ignore[attr-defined]
        assert fake_hub.HUGGINGFACE_CO_RESOLVE_ENDPOINT == "https://hf-mirror.com"  # type: ignore[attr-defined]
    finally:
        for k, val in env_snapshot.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val


def test_maybe_fallback_hf_endpoint_bidirectional(monkeypatch: pytest.MonkeyPatch) -> None:
    del monkeypatch
    from openvts_live.storage.cosyvoice3_assets import (
        DEFAULT_MODEL_URL,
        _HF_MIRROR_DEFAULT,
        _rewrite_source_urls,
    )

    # 0.7.8: OpenVoiceMixerTTSEngine._maybe_fallback_hf_endpoint is retired.
    engine = vm_mod.OpenVoiceMixerTTSEngine()
    assert not hasattr(engine, "_maybe_fallback_hf_endpoint")
    assert engine.is_real_model_ready() is False

    # Active bidirectional HF mirror / official fallback is handled by _rewrite_source_urls.
    base = DEFAULT_MODEL_URL
    mirror_url = base.replace("huggingface.co", _HF_MIRROR_DEFAULT.split("://", 1)[1], 1)
    auto_urls = _rewrite_source_urls(base, kind="hf", mirror_mode="auto")
    assert auto_urls == [base, mirror_url]
    cn_urls = _rewrite_source_urls(base, kind="hf", mirror_mode="cn")
    assert cn_urls == [mirror_url, base]
    custom_urls = _rewrite_source_urls(
        base,
        kind="hf",
        mirror_mode="auto",
        hf_endpoint=_HF_MIRROR_DEFAULT,
    )
    assert custom_urls == [mirror_url, base]


@pytest.mark.skipif(sys.platform != "win32", reason="PowerShell AST parse check is Windows-only")
def test_bootstrap_voicelab_ps1_ast_and_prewarm_step() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "bootstrap_voicelab.ps1"
    content = script.read_text(encoding="utf-8-sig")
    assert "removed = $true" in content
    assert "OpenVoice V2" in content
    assert "MeloTTS-Chinese" not in content
    assert "bert-base-multilingual-uncased" not in content

    ps_cmd = (
        "$tokens = $null; $errors = $null; "
        f"[System.Management.Automation.Language.Parser]::ParseFile('{script}', "
        "[ref]$tokens, [ref]$errors) | Out-Null; "
        "if ($errors.Count -gt 0) { $errors | ForEach-Object { Write-Output $_.Message }; exit 1 }"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_cmd],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
    )
    assert proc.returncode == 0, f"PS1 parse errors: {proc.stdout}\n{proc.stderr}"
