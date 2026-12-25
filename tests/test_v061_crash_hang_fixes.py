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
            return SynthesizedAudio(
                samples=np.zeros(2205, dtype=np.float32),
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
    monkeypatch.setitem(sys.modules, "huggingface_hub.constants", fake_hf_constants)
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


def test_maybe_fallback_hf_endpoint_bidirectional(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_hf_constants = types.ModuleType("huggingface_hub.constants")
    fake_hf_constants.ENDPOINT = "https://huggingface.co"  # type: ignore[attr-defined]
    fake_hf_constants.HUGGINGFACE_CO_URL_TEMPLATE = (  # type: ignore[attr-defined]
        "https://huggingface.co/{repo_id}/resolve/{revision}/{filename}"
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub.constants", fake_hf_constants)
    monkeypatch.setattr(vm_mod, "_AUTO_INJECTED_HF_ENDPOINT", None)
    monkeypatch.setenv("HF_ENDPOINT", "https://huggingface.co")

    engine = vm_mod.OpenVoiceMixerTTSEngine(backend_engine=object())

    # Official huggingface.co timeout -> hf-mirror.com
    assert engine._maybe_fallback_hf_endpoint(TimeoutError("Read timed out to huggingface.co"))
    assert os.environ["HF_ENDPOINT"] == "https://hf-mirror.com"
    assert fake_hf_constants.ENDPOINT == "https://hf-mirror.com"  # type: ignore[attr-defined]

    # Auto-injected hf-mirror.com 308/metadata error -> back to official huggingface.co
    class FileMetadataError(RuntimeError):
        pass

    assert engine._maybe_fallback_hf_endpoint(FileMetadataError("308 redirect from hf-mirror.com"))
    assert os.environ["HF_ENDPOINT"] == "https://huggingface.co"
    assert fake_hf_constants.ENDPOINT == "https://huggingface.co"  # type: ignore[attr-defined]


@pytest.mark.skipif(sys.platform != "win32", reason="PowerShell AST parse check is Windows-only")
def test_bootstrap_voicelab_ps1_ast_and_prewarm_step() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "bootstrap_voicelab.ps1"
    content = script.read_text(encoding="utf-8")
    assert "MeloTTS-Chinese" in content
    assert "bert-base-multilingual-uncased" in content
    assert "HF_HUB_ETAG_TIMEOUT" in content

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
