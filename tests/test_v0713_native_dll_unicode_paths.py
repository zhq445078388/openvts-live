"""Regression coverage for v0.7.13 native DLL Unicode-path handling on Windows."""

from __future__ import annotations

import contextlib
import errno
import io
import os
import signal
import subprocess
import sys
import threading
import time
import types
import wave
from pathlib import Path
from typing import Any

import pytest

from openvts_live.tts import cosyvoice3_engine as cv3_engine_mod
from openvts_live.tts import cosyvoice3_native_worker as cv3_worker_mod
from openvts_live.tts import indextts25_native_worker as idx_worker_mod
from openvts_live.tts import native_ipc
from openvts_live.tts.native_ipc import (
    NativePipeClient,
    native_c_read_path,
    native_c_write_path,
    read_ipc_frame,
    write_ipc_frame,
)


def _enable_windows_path_logic(
    monkeypatch: pytest.MonkeyPatch,
    *,
    short_path: str = "none",
) -> None:
    monkeypatch.setattr(native_ipc, "_is_windows", lambda: True)
    if short_path == "none":
        monkeypatch.setattr(native_ipc, "_windows_short_path_name_w", lambda _text: None)
    elif short_path == "original":
        monkeypatch.setattr(
            native_ipc,
            "_windows_short_path_name_w",
            lambda text: text,
        )
    else:
        raise AssertionError(f"unknown short_path mode: {short_path}")


def _as_c_path(base_dir: Path, raw: bytes) -> Path:
    path = Path(os.fsdecode(raw))
    return path if path.is_absolute() else base_dir / path


def _set_temp_dirs(monkeypatch: pytest.MonkeyPatch, temp_dir: Path) -> None:
    for key in ("TEMP", "TMP", "TMPDIR"):
        monkeypatch.setenv(key, str(temp_dir))
    monkeypatch.setattr(native_ipc.tempfile, "gettempdir", lambda: str(temp_dir))


def _make_file_symlink(link: Path, target: Path) -> bool:
    try:
        os.symlink(str(target), str(link))
        return True
    except (OSError, NotImplementedError):
        return False


def _make_dir_link(link: Path, target: Path) -> bool:
    try:
        os.symlink(str(target), str(link), target_is_directory=True)
        return True
    except (OSError, NotImplementedError):
        pass
    if os.name == "nt":
        result = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        return result.returncode == 0 and link.exists()
    return False


def _make_windows_junction(link: Path, target: Path) -> bool:
    if os.name != "nt":
        return False
    result = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    return result.returncode == 0 and link.exists()


def _make_test_wav(path: Path, *, seconds: float = 0.1, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = int(seconds * sample_rate)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\x00\x00" * frames)


def _ipc_input_bytes(frames: list[dict[str, Any]]) -> bytes:
    buf = io.BytesIO()
    lock = threading.Lock()
    for frame in frames:
        write_ipc_frame(buf, lock, frame)
    return buf.getvalue()


def _read_all_frames(raw: bytes) -> list[dict[str, Any]]:
    stream = io.BytesIO(raw)
    headers: list[dict[str, Any]] = []
    while True:
        frame = read_ipc_frame(stream)
        if frame is None:
            return headers
        headers.append(frame[0])


def _run_worker_main(
    monkeypatch: pytest.MonkeyPatch,
    module: Any,
    argv: list[str],
    input_frames: list[dict[str, Any]] | None = None,
) -> tuple[int, list[dict[str, Any]]]:
    in_stream = io.BytesIO(_ipc_input_bytes(input_frames or []))
    out_stream = io.BytesIO()
    monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(buffer=in_stream))
    monkeypatch.setattr(sys, "stdout", types.SimpleNamespace(buffer=out_stream))
    rc = int(module.main(argv))
    return rc, _read_all_frames(out_stream.getvalue())


@pytest.mark.parametrize("short_path_mode", ["original", "none"])
def test_windows_chinese_root_uses_pure_ascii_relative_read_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    short_path_mode: str,
) -> None:
    _enable_windows_path_logic(monkeypatch, short_path=short_path_mode)
    short_path_called = False
    original_short_helper = native_ipc._windows_short_path_name_w

    def _tracking_short_path(text: str) -> str | None:
        nonlocal short_path_called
        short_path_called = True
        return original_short_helper(text)

    monkeypatch.setattr(native_ipc, "_windows_short_path_name_w", _tracking_short_path)
    root = (
        tmp_path
        / "oc"
        / "ai智能体"
        / "NakaLive"
        / "data"
        / "tts_runtime"
        / "indextts25"
    )
    bin_dir = root / "bin_vulkan"
    bin_dir.mkdir(parents=True)
    model = root / "models" / "IndexTTS2.5-GGUF" / "index-tts2_5-q8_0.gguf"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"fake-gguf")

    expected = os.path.relpath(str(model), str(bin_dir)).encode("ascii")
    assert expected.isascii()
    assert b"IndexTTS2.5-GGUF" in expected

    monkeypatch.chdir(bin_dir)
    with native_c_read_path(model, base_dir=bin_dir) as c_path:
        assert c_path == expected
        assert c_path.isascii()
        assert os.path.samefile(bin_dir / os.fsdecode(c_path), model)
    assert not short_path_called


@pytest.mark.parametrize("short_path_mode", ["original", "none"])
def test_windows_short_path_disabled_stages_unrelative_unicode_read_and_cleans_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    short_path_mode: str,
) -> None:
    _enable_windows_path_logic(monkeypatch, short_path=short_path_mode)
    monkeypatch.setattr(native_ipc, "_same_windows_volume", lambda _a, _b: False)
    monkeypatch.setattr(
        native_ipc.os,
        "link",
        lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("cross-volume staging must not attempt os.link")
        ),
    )

    base_dir = tmp_path / "base_root" / "ai智能体"
    base_dir.mkdir(parents=True)
    target_dir = tmp_path / "other_root" / "中文资料"
    target_dir.mkdir(parents=True)
    target = target_dir / "参考音.prompt_speech.gguf"
    payload = b"prompt-speech-payload"
    target.write_bytes(payload)
    monkeypatch.chdir(base_dir)

    staged_path: Path | None = None
    with native_c_read_path(target, base_dir=base_dir, stage_if_needed=True) as c_path:
        assert c_path.isascii()
        assert b"?" not in c_path
        staged_path = _as_c_path(base_dir, c_path)
        assert staged_path.resolve() != target.resolve()
        assert staged_path.name.startswith(".openvts_read_")
        assert staged_path.read_bytes() == payload

    assert staged_path is not None
    assert not staged_path.exists()
    assert target.read_bytes() == payload
    assert not list(base_dir.rglob(".openvts_read_*"))
    assert not (base_dir / ".openvts_native_tmp").exists()


def test_windows_native_c_write_path_commits_chinese_directory_and_filename_atomically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_windows_path_logic(monkeypatch)
    target_dir = tmp_path / "oc" / "ai智能体" / "NakaLive" / "参考目录"
    target_dir.mkdir(parents=True)
    target = target_dir / "中文声线.prompt_speech.gguf"
    target.write_bytes(b"old-content")
    monkeypatch.chdir(target_dir)

    with native_c_write_path(target, base_dir=target_dir) as handle:
        assert handle.c_path.isascii()
        assert b".cv3_tmp_" in handle.c_path
        assert handle.staged_path is not None
        assert handle.staged_path.parent.resolve() == target.parent.resolve()
        write_path = _as_c_path(target_dir, handle.c_path)
        assert write_path.resolve() == handle.staged_path.resolve()
        write_path.write_bytes(b"new-content")
        handle.commit()

    assert target.read_bytes() == b"new-content"
    assert handle.staged_path is not None
    assert not handle.staged_path.exists()
    assert not list(target_dir.glob(".cv3_tmp_*"))


def test_windows_native_c_write_path_failure_cleans_staging_and_preserves_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_windows_path_logic(monkeypatch)
    target_dir = tmp_path / "oc" / "ai智能体" / "NakaLive" / "参考目录"
    target_dir.mkdir(parents=True)
    target = target_dir / "中文声线.prompt_speech.gguf"
    original = b"original-good-content"
    target.write_bytes(original)
    monkeypatch.chdir(target_dir)

    leaked: Path | None = None
    with (
        pytest.raises(RuntimeError, match="simulated-write-failure"),
        native_c_write_path(target, base_dir=target_dir) as handle,
    ):
        leaked = handle.staged_path
        assert leaked is not None
        _as_c_path(target_dir, handle.c_path).write_bytes(b"partial-bad-content")
        raise RuntimeError("simulated-write-failure")

    assert target.read_bytes() == original
    assert leaked is not None and not leaked.exists()
    assert not list(target_dir.glob(".cv3_tmp_*"))

    uncommitted: Path | None = None
    with native_c_write_path(target, base_dir=target_dir) as handle:
        uncommitted = handle.staged_path
        assert uncommitted is not None
        _as_c_path(target_dir, handle.c_path).write_bytes(b"uncommitted")

    assert target.read_bytes() == original
    assert uncommitted is not None and not uncommitted.exists()
    assert not list(target_dir.glob(".cv3_tmp_*"))


def test_windows_native_c_write_path_falls_back_to_ascii_temp_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_windows_path_logic(monkeypatch, short_path="original")
    base_dir = tmp_path / "ai智能体" / "base"
    base_dir.mkdir(parents=True)
    target_dir = tmp_path / "ai智能体" / "NakaLive" / "输出中文目录"
    target_dir.mkdir(parents=True)
    target = target_dir / "中文参考音.prompt_speech.gguf"
    monkeypatch.chdir(base_dir)

    with native_c_write_path(target, base_dir=base_dir) as handle:
        assert handle.c_path.isascii()
        assert b"?" not in handle.c_path
        assert handle.staged_path is not None
        assert handle.staged_path.parent.resolve() != target.parent.resolve()
        write_path = _as_c_path(base_dir, handle.c_path)
        assert write_path.resolve() == handle.staged_path.resolve()
        write_path.write_bytes(b"ascii-temp-fallback")
        handle.commit()

    assert target.read_bytes() == b"ascii-temp-fallback"
    assert handle.staged_path is not None and not handle.staged_path.exists()
    assert not list(target_dir.glob(".cv3_tmp_*"))


def test_windows_native_c_write_path_cross_volume_commit_uses_atomic_bridge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_windows_path_logic(monkeypatch)
    target_dir = tmp_path / "ai智能体" / "NakaLive" / "跨盘中转目录"
    target_dir.mkdir(parents=True)
    target = target_dir / "中文声线.prompt_speech.gguf"
    monkeypatch.chdir(target_dir)
    real_replace = os.replace
    replace_calls = 0

    def _fake_replace(src: Any, dst: Any) -> None:
        nonlocal replace_calls
        replace_calls += 1
        if replace_calls == 1:
            raise OSError(errno.EXDEV, "simulated-cross-device")
        real_replace(src, dst)

    monkeypatch.setattr(native_ipc.os, "replace", _fake_replace)
    with native_c_write_path(target, base_dir=target_dir) as handle:
        _as_c_path(target_dir, handle.c_path).write_bytes(b"cross-volume-payload")
        handle.commit()

    assert replace_calls >= 2
    assert target.read_bytes() == b"cross-volume-payload"
    assert handle.staged_path is not None and not handle.staged_path.exists()
    assert not list(target_dir.glob(".cv3_tmp_*"))


def test_windows_mbcs_fallback_checks_strict_roundtrip_for_unrepresentable_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_windows_path_logic(monkeypatch)
    target = tmp_path / "ai智能体" / "参考音😀.gguf"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"emoji-path")
    resolved = target.resolve()
    text = str(resolved)

    exact_mbcs: bytes | None = None
    try:
        candidate = text.encode("mbcs", errors="strict")
        if candidate.decode("mbcs", errors="strict") == text:
            exact_mbcs = candidate
    except (LookupError, UnicodeError):
        exact_mbcs = None

    helper_result = native_ipc._encode_windows_mbcs_exact(resolved)
    if exact_mbcs is None:
        assert helper_result is None
    else:
        assert helper_result == exact_mbcs

    with native_c_read_path(
        target,
        base_dir=tmp_path / "different_base",
        allow_mbcs_fallback=True,
    ) as c_path:
        assert b"?" not in c_path
        if exact_mbcs is not None:
            assert c_path == exact_mbcs
        else:
            assert c_path == text.encode("utf-8")


class _FakeAudiocppLib:
    def __init__(self) -> None:
        self.model_load_paths: list[bytes] = []

    def audiocpp_abi_version(self) -> int:
        return (0 << 16) | (8 << 8) | 0

    def audiocpp_log_set(self, _callback: Any, _userdata: Any) -> None:
        return None

    def audiocpp_registry_create(self, _config: Any, _out: Any) -> int:
        return 0

    def audiocpp_model_load(
        self,
        _reg: Any,
        path: bytes,
        _config: Any,
        _progress: Any,
        _out: Any,
    ) -> int:
        self.model_load_paths.append(path)
        return 0

    def audiocpp_model_family(self, _model: Any) -> bytes:
        return b"index_tts2"

    def audiocpp_build_version(self) -> bytes:
        return b"mock-build"

    def audiocpp_session_create(
        self,
        _model: Any,
        _family: Any,
        _variant: Any,
        _config: Any,
        _progress: Any,
        _out: Any,
    ) -> int:
        return 0

    def audiocpp_session_backend(
        self,
        _session: Any,
        _backend: Any,
        _device: Any,
        _device_name: Any,
        _device_description: Any,
    ) -> int:
        return 1

    def audiocpp_status_string(self, _status: int) -> bytes:
        return b"ERR"

    def audiocpp_last_error(self) -> bytes:
        return b""

    def audiocpp_session_free(self, _session: Any) -> None:
        return None

    def audiocpp_model_free(self, _model: Any) -> None:
        return None

    def audiocpp_registry_free(self, _registry: Any) -> None:
        return None


def test_indextts25_worker_passes_ascii_relative_model_path_in_chinese_install(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_windows_path_logic(monkeypatch)
    root = (
        tmp_path
        / "oc"
        / "ai智能体"
        / "NakaLive"
        / "data"
        / "tts_runtime"
        / "indextts25"
    )
    dll_dir = root / "bin_vulkan"
    dll_dir.mkdir(parents=True)
    model = root / "models" / "IndexTTS2.5-GGUF" / "index-tts2_5-q8_0.gguf"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"fake-model")
    fake_lib = _FakeAudiocppLib()
    monkeypatch.setattr(idx_worker_mod, "_is_windows", lambda: True)
    monkeypatch.setattr(idx_worker_mod, "_bind_audiocpp", lambda _dll: (fake_lib, []))
    monkeypatch.chdir(dll_dir)

    rc, frames = _run_worker_main(
        monkeypatch,
        idx_worker_mod,
        ["--dll-dir", str(dll_dir), "--model", str(model)],
    )

    assert rc == 0
    assert any(frame.get("type") == "ready" for frame in frames)
    assert len(fake_lib.model_load_paths) == 1
    model_path_bytes = fake_lib.model_load_paths[0]
    assert isinstance(model_path_bytes, bytes)
    assert model_path_bytes.isascii()
    assert model_path_bytes == os.path.relpath(str(model), str(dll_dir)).encode("ascii")
    assert os.path.samefile(dll_dir / os.fsdecode(model_path_bytes), model)
    assert Path.cwd().resolve() == dll_dir.resolve()


def test_indextts25_worker_extreme_cross_dir_ascii_model_name_uses_chdir_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native_os_name = os.name
    _enable_windows_path_logic(monkeypatch)
    monkeypatch.setattr(idx_worker_mod, "_is_windows", lambda: True)
    dll_dir = tmp_path / "ai智能体" / "NakaLive" / "bin_vulkan"
    dll_dir.mkdir(parents=True)
    model_dir = tmp_path / "另一个中文目录"
    model_dir.mkdir(parents=True)
    model = model_dir / "index-tts2_5-q8_0.gguf"
    model.write_bytes(b"fake-model")
    fake_lib = _FakeAudiocppLib()
    monkeypatch.setattr(idx_worker_mod, "_bind_audiocpp", lambda _dll: (fake_lib, []))
    monkeypatch.chdir(dll_dir)

    rc, frames = _run_worker_main(
        monkeypatch,
        idx_worker_mod,
        ["--dll-dir", str(dll_dir), "--model", str(model)],
    )

    assert rc == 0
    assert any(frame.get("type") == "ready" for frame in frames)
    assert fake_lib.model_load_paths == [b"index-tts2_5-q8_0.gguf"]
    assert Path.cwd().resolve() == dll_dir.resolve()
    assert os.name == native_os_name
    expected_path_type = "WindowsPath" if native_os_name == "nt" else "PosixPath"
    assert type(Path(tmp_path)).__name__ == expected_path_type


class _FakeCosyvoiceLib:
    def __init__(self) -> None:
        self.init_backend_paths: list[bytes] = []
        self.model_paths: list[bytes] = []
        self.frontend_paths: list[tuple[bytes, bytes]] = []
        self.prompt_load_paths: list[bytes] = []
        self.prompt_save_paths: list[bytes] = []

    def cosyvoice_init_backend_from_path(self, path: bytes) -> None:
        self.init_backend_paths.append(path)

    def cosyvoice_load_from_file(self, path: bytes) -> object:
        self.model_paths.append(path)
        return object()

    def cosyvoice_set_chunk_tokens(self, _ctx: Any, _chunk_tokens: int) -> None:
        return None

    def cosyvoice_frontend_load_from_files(self, tokenizer: bytes, campplus: bytes) -> object:
        self.frontend_paths.append((tokenizer, campplus))
        return object()

    def cosyvoice_get_architecture(self, _ctx: Any) -> bytes:
        return b"cosyvoice3"

    def cosyvoice_get_sample_rate(self, _ctx: Any) -> int:
        return 24000

    def cosyvoice_is_backend_uma(self, _ctx: Any) -> bool:
        return False

    def cosyvoice_get_chunk_tokens(self, _ctx: Any) -> int:
        return 20

    def cosyvoice_get_memory_usage(self, _ctx: Any, _usage: Any) -> None:
        return None

    def cosyvoice_frontend_prompt_speech(
        self,
        _frontend: Any,
        _samples: Any,
        _length: int,
        _sample_rate: int,
        _text: bytes,
    ) -> object:
        return object()

    def cosyvoice_prompt_speech_load_from_file(self, path: bytes) -> object:
        self.prompt_load_paths.append(path)
        resolved = Path(os.fsdecode(path))
        assert resolved.is_file()
        assert resolved.read_bytes() == b"CV3_PROMPT_FAKE"
        return object()

    def cosyvoice_prompt_speech_save_to_file(self, _prompt_speech: Any, path: bytes) -> bool:
        self.prompt_save_paths.append(path)
        resolved = Path(os.fsdecode(path))
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_bytes(b"CV3_PROMPT_FAKE")
        return True

    def cosyvoice_prompt_init_from_prompt_speech(self, _ctx: Any, _prompt_speech: Any) -> object:
        return object()

    def cosyvoice_prompt_free(self, _prompt: Any) -> None:
        return None

    def cosyvoice_prompt_speech_free(self, _prompt_speech: Any) -> None:
        return None

    def cosyvoice_frontend_free(self, _frontend: Any) -> None:
        return None

    def cosyvoice_free(self, _ctx: Any) -> None:
        return None

    def cosyvoice_tts_context_new(self, _ctx: Any, _prompt: Any) -> object:
        return object()

    def cosyvoice_tts_context_set_prompt(self, _context: Any, _prompt: Any) -> None:
        return None

    def cosyvoice_tts_context_free(self, _context: Any) -> None:
        return None


def test_cosyvoice3_worker_all_native_paths_ascii_and_prompt_roundtrip_in_chinese_install(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_windows_path_logic(monkeypatch)
    root = tmp_path / "oc" / "ai智能体" / "NakaLive" / "data" / "tts_runtime" / "cosyvoice3"
    dll_dir = root / "bin"
    dll_dir.mkdir(parents=True)
    model = root / "models" / "cosyvoice3-q8.gguf"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"fake-model")
    tokenizer = root / "frontend" / "speech_tokenizer.bin"
    campplus = root / "frontend" / "campplus.onnx"
    tokenizer.parent.mkdir(parents=True)
    tokenizer.write_bytes(b"tok")
    campplus.write_bytes(b"cam")
    cache_dir = root / "缓存目录"
    prompt_wav = root / "参考音频" / "标准参考.wav"
    _make_test_wav(prompt_wav)
    saved_prompt = root / "输出目录" / "中文参考音.prompt_speech.gguf"
    monkeypatch.chdir(dll_dir)

    argv = [
        "--dll-dir",
        str(dll_dir),
        "--model",
        str(model),
        "--speech-tokenizer",
        str(tokenizer),
        "--campplus",
        str(campplus),
        "--cache-dir",
        str(cache_dir),
        "--chunk-tokens",
        "20",
    ]

    fake_first = _FakeCosyvoiceLib()
    monkeypatch.setattr(cv3_worker_mod, "_bind_cosyvoice", lambda _dll: (fake_first, []))
    rc_first, frames_first = _run_worker_main(
        monkeypatch,
        cv3_worker_mod,
        argv,
        [
            {
                "cmd": "prepare_prompt",
                "req_id": "p-save",
                "prompt_wav": str(prompt_wav),
                "prompt_text": "测试参考文本",
                "prompt_gguf": "",
                "save_prompt_gguf": str(saved_prompt),
            }
        ],
    )
    assert rc_first == 0
    prompt_ready_first = [f for f in frames_first if f.get("type") == "prompt_ready"]
    assert len(prompt_ready_first) == 1
    assert prompt_ready_first[0].get("ok") is True
    assert Path(str(prompt_ready_first[0].get("saved_prompt_gguf"))).resolve() == (
        saved_prompt.resolve()
    )
    assert saved_prompt.read_bytes() == b"CV3_PROMPT_FAKE"
    assert len(fake_first.init_backend_paths) == 1
    assert len(fake_first.model_paths) == 1
    assert len(fake_first.frontend_paths) == 1
    assert len(fake_first.prompt_save_paths) == 2
    assert fake_first.prompt_load_paths == []

    fake_second = _FakeCosyvoiceLib()
    monkeypatch.setattr(cv3_worker_mod, "_bind_cosyvoice", lambda _dll: (fake_second, []))
    rc_second, frames_second = _run_worker_main(
        monkeypatch,
        cv3_worker_mod,
        argv,
        [
            {
                "cmd": "prepare_prompt",
                "req_id": "p-cache-load",
                "prompt_wav": str(prompt_wav),
                "prompt_text": "测试参考文本",
                "prompt_gguf": "",
                "save_prompt_gguf": "",
            },
            {
                "cmd": "prepare_prompt",
                "req_id": "p-gguf-load",
                "prompt_wav": "",
                "prompt_text": "",
                "prompt_gguf": str(saved_prompt),
                "save_prompt_gguf": "",
            },
        ],
    )
    assert rc_second == 0
    prompt_ready_second = [f for f in frames_second if f.get("type") == "prompt_ready"]
    assert len(prompt_ready_second) == 2
    assert all(frame.get("ok") is True for frame in prompt_ready_second)
    assert len(fake_second.prompt_load_paths) == 2
    assert len(fake_second.prompt_save_paths) == 0

    all_init = fake_first.init_backend_paths + fake_second.init_backend_paths
    all_model = fake_first.model_paths + fake_second.model_paths
    all_frontend = fake_first.frontend_paths + fake_second.frontend_paths
    all_loads = fake_first.prompt_load_paths + fake_second.prompt_load_paths
    all_saves = fake_first.prompt_save_paths + fake_second.prompt_save_paths
    assert all_init == [b".", b"."]
    for path_bytes in all_model:
        assert path_bytes.isascii()
    for tokenizer_bytes, campplus_bytes in all_frontend:
        assert tokenizer_bytes.isascii()
        assert campplus_bytes.isascii()
    for path_bytes in all_loads:
        assert path_bytes.isascii()
        assert b".openvts_read_" in path_bytes
    for path_bytes in all_saves:
        assert path_bytes.isascii()
        assert b".cv3_tmp_" in path_bytes
    assert not list(tmp_path.rglob(".cv3_tmp_*"))
    assert not list(tmp_path.rglob(".openvts_read_*"))
    assert not (dll_dir / ".openvts_native_tmp").exists()


def test_cosyvoice3_engine_probe_backends_uses_dot_backend_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cv3_engine_mod.clear_cosyvoice3_probe_caches()
    bin_dir = tmp_path / "ai智能体" / "NakaLive" / "bin"
    bin_dir.mkdir(parents=True)
    cli = bin_dir / "cosyvoice-cli.exe"
    cli.write_bytes(b"fake-cli")
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> Any:
        calls.append((list(cmd), kwargs))
        return types.SimpleNamespace(
            returncode=0,
            stdout="Available backends:\n  CPU: CPU\n",
            stderr="",
        )

    monkeypatch.setattr(cv3_engine_mod.subprocess, "run", _fake_run)
    engine = cv3_engine_mod.CosyVoice3TTSEngine(runtime_dir=tmp_path / "runtime")
    entries = engine._probe_backends(bin_dir)
    assert entries
    assert len(calls) == 1
    cmd, kwargs = calls[0]
    assert cmd == [str(cli), "--backend-path", ".", "--list-backends"]
    assert kwargs["cwd"] == str(bin_dir)
    cv3_engine_mod.clear_cosyvoice3_probe_caches()


def test_native_pipe_client_condenses_startup_stderr_but_keeps_full_log(
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "worker-startup.log"
    script = (
        "import sys\n"
        "print('Traceback (most recent call last):', file=sys.stderr)\n"
        "print('  File \"<frozen runpy>\", line 198, in _run_module_as_main', file=sys.stderr)\n"
        "print('    return _run_code(code, main_globals, None,', file=sys.stderr)\n"
        "print('  File \"worker.py\", line 7, in main', file=sys.stderr)\n"
        "print('    load_model()', file=sys.stderr)\n"
        "print('RuntimeError: 核心错误 model path does not exist', file=sys.stderr)\n"
        "raise SystemExit(2)\n"
    )
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    with pytest.raises(RuntimeError) as exc_info:
        NativePipeClient(
            [sys.executable, "-u", "-c", script],
            env=env,
            startup_timeout_sec=10.0,
            name="test-stderr-worker",
            log_path=log_path,
        )
    message = str(exc_info.value)
    assert "在 ready 前退出" in message
    assert "；stderr=" in message
    assert "RuntimeError: 核心错误 model path does not exist" in message
    assert "<frozen runpy>" not in message
    full_log = log_path.read_text(encoding="utf-8", errors="replace")
    assert "<frozen runpy>" in full_log
    assert "Traceback (most recent call last):" in full_log
    assert "RuntimeError: 核心错误 model path does not exist" in full_log


@pytest.mark.parametrize("failure_mode", ["returns_false", "raises"])
def test_posix_write_path_stages_sibling_and_preserves_target_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_mode: str,
) -> None:
    monkeypatch.setattr(native_ipc, "_is_windows", lambda: False)
    target_dir = tmp_path / "中文输出目录"
    target_dir.mkdir()
    target = target_dir / "声线.gguf"
    original = b"original-posix-content"
    target.write_bytes(original)

    staged: Path | None = None
    if failure_mode == "raises":
        with (
            pytest.raises(RuntimeError, match="simulated-posix-write-failure"),
            native_c_write_path(target, base_dir=target_dir) as handle,
        ):
            staged = handle.staged_path
            assert staged is not None
            assert staged.is_absolute()
            assert staged.parent == target.parent
            assert staged.name.startswith(".cv3_tmp_")
            assert handle.c_path != os.fsencode(target)
            write_path = Path(os.fsdecode(handle.c_path))
            assert write_path == staged
            write_path.write_bytes(b"partial-bad-content")
            raise RuntimeError("simulated-posix-write-failure")
    else:
        with native_c_write_path(target, base_dir=target_dir) as handle:
            staged = handle.staged_path
            assert staged is not None
            assert staged.is_absolute()
            assert staged.parent == target.parent
            assert staged.name.startswith(".cv3_tmp_")
            assert handle.c_path != os.fsencode(target)
            write_path = Path(os.fsdecode(handle.c_path))
            assert write_path == staged
            write_path.write_bytes(b"")
            ok = False
            assert not ok

    assert target.read_bytes() == original
    assert staged is not None and not staged.exists()
    assert not list(target_dir.glob(".cv3_tmp_*"))


def test_posix_write_path_commits_staged_sibling_atomically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(native_ipc, "_is_windows", lambda: False)
    target_dir = tmp_path / "中文输出目录"
    target_dir.mkdir()
    target = target_dir / "声线.gguf"
    target.write_bytes(b"old")

    with native_c_write_path(target, base_dir=target_dir) as handle:
        staged = handle.staged_path
        assert staged is not None
        assert staged.parent == target.parent
        assert staged.name.startswith(".cv3_tmp_")
        assert handle.c_path != os.fsencode(target)
        Path(os.fsdecode(handle.c_path)).write_bytes(b"new-content")
        handle.commit()

    assert target.read_bytes() == b"new-content"
    assert staged is not None and not staged.exists()
    assert not list(target_dir.glob(".cv3_tmp_*"))


def test_windows_write_path_returns_false_preserves_target_and_cleans_staging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_windows_path_logic(monkeypatch)
    target_dir = tmp_path / "ai智能体" / "NakaLive" / "写空失败"
    target_dir.mkdir(parents=True)
    target = target_dir / "中文声线.gguf"
    original = b"original-windows-content"
    target.write_bytes(original)
    monkeypatch.chdir(target_dir)

    staged: Path | None = None
    with native_c_write_path(target, base_dir=target_dir) as handle:
        staged = handle.staged_path
        assert staged is not None
        assert staged.is_absolute()
        assert staged.parent.resolve() == target.parent.resolve()
        assert handle.c_path != os.fsencode(target)
        write_path = _as_c_path(Path.cwd(), handle.c_path)
        assert write_path.resolve() == staged.resolve()
        write_path.write_bytes(b"")
        ok = False
        assert not ok

    assert target.read_bytes() == original
    assert staged is not None and not staged.exists()
    assert not list(target_dir.glob(".cv3_tmp_*"))
    assert not list(Path.cwd().glob(".cv3_tmp_*"))


def _prepare_windows_no_ascii_staging_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path, Path, Path]:
    _enable_windows_path_logic(monkeypatch, short_path="none")
    real_cwd = tmp_path / "real_cwd"
    real_cwd.mkdir()
    base_dir = tmp_path / "中文基址"
    base_dir.mkdir()
    target_dir = tmp_path / "另一个中文目录"
    target_dir.mkdir()
    target = target_dir / "声线.gguf"
    target.write_bytes(b"original-no-ascii-staging")
    monkeypatch.chdir(real_cwd)
    _set_temp_dirs(monkeypatch, tmp_path / "中文临时目录")
    return real_cwd, base_dir, target_dir, target


@pytest.mark.parametrize("failure_mode", ["returns_false", "raises"])
def test_windows_write_path_without_ascii_staging_stages_mbcs_sibling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_mode: str,
) -> None:
    real_cwd, base_dir, target_dir, target = _prepare_windows_no_ascii_staging_case(
        tmp_path, monkeypatch
    )
    original = target.read_bytes()
    encoded_paths: list[Path] = []

    def _fake_mbcs(path: Path) -> bytes:
        encoded_paths.append(path)
        return str(path).encode("utf-8")

    monkeypatch.setattr(native_ipc, "_encode_windows_mbcs_exact", _fake_mbcs)
    staged: Path | None = None
    if failure_mode == "raises":
        with (
            pytest.raises(RuntimeError, match="simulated-mbcs-write-failure"),
            native_c_write_path(target, base_dir=base_dir) as handle,
        ):
            staged = handle.staged_path
            assert staged is not None
            assert staged.is_absolute()
            assert staged.parent == target.parent
            assert staged != target
            assert staged.name.startswith(".cv3_tmp_")
            write_path = Path(os.fsdecode(handle.c_path))
            assert write_path == staged
            write_path.write_bytes(b"partial-bad-mbcs")
            raise RuntimeError("simulated-mbcs-write-failure")
    else:
        with native_c_write_path(target, base_dir=base_dir) as handle:
            staged = handle.staged_path
            assert staged is not None
            assert staged.is_absolute()
            assert staged.parent == target.parent
            assert staged != target
            assert staged.name.startswith(".cv3_tmp_")
            write_path = Path(os.fsdecode(handle.c_path))
            assert write_path == staged
            write_path.write_bytes(b"")
            ok = False
            assert not ok

    assert encoded_paths
    assert all(path.parent == target.parent and path != target for path in encoded_paths)
    assert target.read_bytes() == original
    assert staged is not None and not staged.exists()
    for root in (target_dir, real_cwd, base_dir, tmp_path):
        assert not list(root.glob(".cv3_tmp_*")), root
    assert not (base_dir / ".openvts_native_tmp").exists()


def test_windows_write_path_without_ascii_or_mbcs_staging_refuses_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_cwd, base_dir, target_dir, target = _prepare_windows_no_ascii_staging_case(
        tmp_path, monkeypatch
    )
    original = target.read_bytes()
    monkeypatch.setattr(native_ipc, "_encode_windows_mbcs_exact", lambda _path: None)

    with pytest.raises(OSError, match="无法为原生 C API"), native_c_write_path(
        target, base_dir=base_dir
    ):
        raise AssertionError("native_c_write_path must refuse to yield")

    assert target.read_bytes() == original
    assert not list(tmp_path.rglob(".cv3_tmp_*"))
    assert not (base_dir / ".openvts_native_tmp").exists()
    assert not list(real_cwd.glob(".cv3_tmp_*"))
    assert not list(target_dir.glob(".cv3_tmp_*"))


@pytest.mark.parametrize("simulate_windows", [False, True])
def test_base_dir_mismatch_uses_real_cwd_and_leaves_no_staging_residue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    simulate_windows: bool,
) -> None:
    if simulate_windows:
        _enable_windows_path_logic(monkeypatch)
    else:
        monkeypatch.setattr(native_ipc, "_is_windows", lambda: False)
    ascii_temp = tmp_path / "ascii_temp"
    ascii_temp.mkdir()
    _set_temp_dirs(monkeypatch, ascii_temp)
    real_cwd = tmp_path / "other"
    real_cwd.mkdir()
    base_dir = tmp_path / "中文基址"
    base_dir.mkdir()
    wrong = real_cwd / "same.gguf"
    wrong.write_bytes(b"wrong")
    target = base_dir / "same.gguf"
    target.write_bytes(b"right")
    monkeypatch.chdir(real_cwd)

    with native_c_read_path(target, base_dir=base_dir, stage_if_needed=True) as c_path:
        dll_path = _as_c_path(Path.cwd(), c_path)
        assert dll_path.read_bytes() == b"right"
        assert dll_path.read_bytes() != b"wrong"
        assert dll_path.resolve() != wrong.resolve()
        assert c_path != b"same.gguf"
    assert not list(tmp_path.rglob(".openvts_read_*"))
    assert target.read_bytes() == b"right"

    staged: Path | None = None
    with native_c_write_path(target, base_dir=base_dir) as handle:
        staged = handle.staged_path
        assert staged is not None
        assert staged.is_absolute()
        dll_write_path = _as_c_path(Path.cwd(), handle.c_path)
        assert dll_write_path.resolve() == staged.resolve()
        assert dll_write_path.resolve() != target.resolve()
        dll_write_path.write_bytes(b"partial-written-to-staging")

    assert target.read_bytes() == b"right"
    assert wrong.read_bytes() == b"wrong"
    assert staged is not None and not staged.exists()
    for root in (real_cwd, base_dir, ascii_temp, tmp_path):
        assert not list(root.glob(".cv3_tmp_*")), root


@pytest.mark.parametrize("simulate_windows", [False, True])
def test_native_c_helpers_reject_terminal_symlink_without_touching_referent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    simulate_windows: bool,
) -> None:
    if simulate_windows:
        _enable_windows_path_logic(monkeypatch)
    else:
        monkeypatch.setattr(native_ipc, "_is_windows", lambda: False)
    referent_dir = tmp_path / "outside"
    referent_dir.mkdir()
    referent = referent_dir / "referent.gguf"
    referent.write_bytes(b"right")
    link_dir = tmp_path / "中文目录"
    link_dir.mkdir()
    link = link_dir / "link.gguf"
    if not _make_file_symlink(link, referent):
        pytest.skip("cannot create file symlink on this host")

    with pytest.raises(OSError), native_c_write_path(link, base_dir=link_dir):
        raise AssertionError("symlink write target must be rejected")
    with (
        pytest.raises(OSError),
        native_c_read_path(link, base_dir=link_dir, stage_if_needed=True),
    ):
        raise AssertionError("symlink read target must be rejected")

    assert native_ipc.native_c_ascii_path(link) is None
    assert native_ipc._is_symlink_or_reparse_point(link)
    assert referent.read_bytes() == b"right"
    assert not list(tmp_path.rglob(".cv3_tmp_*"))
    assert not list(tmp_path.rglob(".openvts_read_*"))


@pytest.mark.parametrize("simulate_windows", [False, True])
def test_native_c_write_rejects_parent_symlink_or_junction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    simulate_windows: bool,
) -> None:
    if simulate_windows:
        _enable_windows_path_logic(monkeypatch)
    else:
        monkeypatch.setattr(native_ipc, "_is_windows", lambda: False)
    outside = tmp_path / "outside_parent"
    outside.mkdir()
    referent = outside / "target.gguf"
    referent.write_bytes(b"right")
    linked_parent = tmp_path / "linked_parent"
    if not _make_dir_link(linked_parent, outside):
        pytest.skip("cannot create directory symlink/junction on this host")

    with (
        pytest.raises(OSError),
        native_c_write_path(linked_parent / "target.gguf", base_dir=tmp_path),
    ):
        raise AssertionError("parent symlink/junction must be rejected")
    with (
        pytest.raises(OSError),
        native_c_write_path(linked_parent / "new.gguf", base_dir=tmp_path),
    ):
        raise AssertionError("parent junction must be rejected before mkdir")

    assert referent.read_bytes() == b"right"
    assert not (outside / "new.gguf").exists()
    assert not list(tmp_path.rglob(".cv3_tmp_*"))


def test_windows_staging_candidates_reject_existing_symlink_staging_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_windows_path_logic(monkeypatch, short_path="none")
    base_dir = tmp_path / "中文基址"
    base_dir.mkdir()
    referent_dir = tmp_path / "ascii_referent_stage"
    referent_dir.mkdir()
    sentinel = referent_dir / "keep.bin"
    sentinel.write_bytes(b"sentinel")
    stage_link = base_dir / ".openvts_native_tmp"
    if not _make_dir_link(stage_link, referent_dir):
        pytest.skip("cannot create directory symlink/junction on this host")
    target_dir = tmp_path / "输出中文目录"
    target_dir.mkdir()
    target = target_dir / "voice.gguf"
    target.write_bytes(b"original")
    real_cwd = tmp_path / "cwd"
    real_cwd.mkdir()
    monkeypatch.chdir(real_cwd)
    _set_temp_dirs(monkeypatch, tmp_path / "中文临时目录")
    monkeypatch.setattr(native_ipc, "_encode_windows_mbcs_exact", lambda _path: None)

    with pytest.raises(OSError), native_c_write_path(target, base_dir=base_dir):
        raise AssertionError("symlink staging directory must be rejected")
    assert target.read_bytes() == b"original"
    assert sorted(path.name for path in referent_dir.iterdir()) == ["keep.bin"]
    assert sentinel.read_bytes() == b"sentinel"

    with native_c_read_path(target, base_dir=base_dir, stage_if_needed=True) as c_path:
        assert Path(os.fsdecode(c_path)).resolve() == target.resolve()
    assert sorted(path.name for path in referent_dir.iterdir()) == ["keep.bin"]
    assert sentinel.read_bytes() == b"sentinel"
    assert native_ipc._is_symlink_or_reparse_point(stage_link)
    assert not list(tmp_path.rglob(".cv3_tmp_*"))
    assert not list(tmp_path.rglob(".openvts_read_*"))


@pytest.mark.skipif(os.name != "nt", reason="Windows directory junction test")
def test_windows_reparse_junction_rejected_for_parent_and_staging_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_windows_path_logic(monkeypatch, short_path="none")
    outside = tmp_path / "outside"
    outside.mkdir()
    referent = outside / "target.gguf"
    referent.write_bytes(b"right")
    junction_parent = tmp_path / "junction_parent"
    if not _make_windows_junction(junction_parent, outside):
        pytest.skip("cannot create Windows directory junction")

    with (
        pytest.raises(OSError),
        native_c_write_path(junction_parent / "target.gguf", base_dir=tmp_path),
    ):
        raise AssertionError("parent junction must be rejected")
    assert referent.read_bytes() == b"right"
    assert not list(outside.glob(".cv3_tmp_*"))

    base_dir = tmp_path / "中文基址"
    base_dir.mkdir()
    referent_dir = tmp_path / "junction_stage_referent"
    referent_dir.mkdir()
    sentinel = referent_dir / "keep.bin"
    sentinel.write_bytes(b"sentinel")
    stage_junction = base_dir / ".openvts_native_tmp"
    if not _make_windows_junction(stage_junction, referent_dir):
        pytest.skip("cannot create Windows staging directory junction")
    target_dir = tmp_path / "输出中文目录"
    target_dir.mkdir()
    target = target_dir / "voice.gguf"
    target.write_bytes(b"original")
    real_cwd = tmp_path / "cwd"
    real_cwd.mkdir()
    monkeypatch.chdir(real_cwd)
    _set_temp_dirs(monkeypatch, tmp_path / "中文临时目录")
    monkeypatch.setattr(native_ipc, "_encode_windows_mbcs_exact", lambda _path: None)

    with pytest.raises(OSError), native_c_write_path(target, base_dir=base_dir):
        raise AssertionError("staging junction must be rejected")
    assert target.read_bytes() == b"original"
    assert sorted(path.name for path in referent_dir.iterdir()) == ["keep.bin"]
    assert sentinel.read_bytes() == b"sentinel"
    assert native_ipc._is_symlink_or_reparse_point(stage_junction)


@pytest.mark.parametrize("simulate_windows", [False, True])
def test_native_c_ascii_path_requires_existing_non_symlink_ascii_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    simulate_windows: bool,
) -> None:
    if simulate_windows:
        _enable_windows_path_logic(monkeypatch)
    else:
        monkeypatch.setattr(native_ipc, "_is_windows", lambda: False)
    existing = tmp_path / "existing.gguf"
    existing.write_bytes(b"x")
    if not os.fspath(existing).isascii():
        pytest.skip("test requires an ASCII temp path")
    missing = tmp_path / "missing.gguf"
    assert native_ipc.native_c_ascii_path(existing) == os.fsencode(existing)
    assert native_ipc.native_c_ascii_path(missing) is None

    link = tmp_path / "link.gguf"
    if not _make_file_symlink(link, existing):
        pytest.skip("cannot create file symlink on this host")
    assert native_ipc.native_c_ascii_path(link) is None
    assert existing.read_bytes() == b"x"


def test_cosyvoice3_worker_explicit_save_rejects_symlink_without_overwriting_referent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_windows_path_logic(monkeypatch)
    root = tmp_path / "oc" / "ai智能体" / "NakaLive" / "data" / "tts_runtime" / "cosyvoice3"
    dll_dir = root / "bin"
    dll_dir.mkdir(parents=True)
    model = root / "models" / "cosyvoice3-q8.gguf"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"fake-model")
    tokenizer = root / "frontend" / "speech_tokenizer.bin"
    campplus = root / "frontend" / "campplus.onnx"
    tokenizer.parent.mkdir(parents=True)
    tokenizer.write_bytes(b"tok")
    campplus.write_bytes(b"cam")
    prompt_wav = root / "参考音频" / "标准参考.wav"
    _make_test_wav(prompt_wav)
    referent = tmp_path / "outside" / "referent.gguf"
    referent.parent.mkdir()
    referent.write_bytes(b"right")
    saved_link = root / "输出目录" / "link.gguf"
    saved_link.parent.mkdir(parents=True)
    if not _make_file_symlink(saved_link, referent):
        pytest.skip("cannot create file symlink on this host")
    monkeypatch.chdir(dll_dir)

    argv = [
        "--dll-dir",
        str(dll_dir),
        "--model",
        str(model),
        "--speech-tokenizer",
        str(tokenizer),
        "--campplus",
        str(campplus),
        "--chunk-tokens",
        "20",
    ]
    fake_lib = _FakeCosyvoiceLib()
    monkeypatch.setattr(cv3_worker_mod, "_bind_cosyvoice", lambda _dll: (fake_lib, []))
    rc, frames = _run_worker_main(
        monkeypatch,
        cv3_worker_mod,
        argv,
        [
            {
                "cmd": "prepare_prompt",
                "req_id": "p-symlink-save",
                "prompt_wav": str(prompt_wav),
                "prompt_text": "测试参考文本",
                "prompt_gguf": "",
                "save_prompt_gguf": str(saved_link),
            }
        ],
    )

    assert rc == 0
    prompt_ready = [frame for frame in frames if frame.get("type") == "prompt_ready"]
    assert len(prompt_ready) == 1
    assert prompt_ready[0].get("ok") is True
    assert prompt_ready[0].get("saved_prompt_gguf") == ""
    assert referent.read_bytes() == b"right"
    assert native_ipc._is_symlink_or_reparse_point(saved_link)
    assert not list(tmp_path.rglob(".cv3_tmp_*"))


def test_native_pipe_client_stderr_tail_keeps_root_and_final_exception_summary(
    tmp_path: Path,
) -> None:
    script = (
        "import sys\n"
        "print('Traceback (most recent call last):', file=sys.stderr)\n"
        "print('  File \"outer.py\", line 1, in <module>', file=sys.stderr)\n"
        "print('    raise FileNotFoundError(\"root cause missing model\")', file=sys.stderr)\n"
        "print('FileNotFoundError: root cause missing model', file=sys.stderr)\n"
        "print('', file=sys.stderr)\n"
        "print('The above exception was the direct cause of the following exception:', file=sys.stderr)\n"
        "print('', file=sys.stderr)\n"
        "print('Traceback (most recent call last):', file=sys.stderr)\n"
        "for i in range(70):\n"
        "    print(f'  File \"wrapper.py\", line {i + 1}, in frame_{i}', file=sys.stderr)\n"
        "print('RuntimeError: final wrapper summary', file=sys.stderr)\n"
        "raise SystemExit(2)\n"
    )
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    for attempt in range(20):
        log_path = tmp_path / f"worker-chain-{attempt:02d}.log"
        with pytest.raises(RuntimeError) as exc_info:
            NativePipeClient(
                [sys.executable, "-u", "-c", script],
                env=env,
                startup_timeout_sec=10.0,
                name=f"test-stderr-chain-{attempt}",
                log_path=log_path,
            )
        message = str(exc_info.value)
        assert "（code=2）" in message, message
        assert "FileNotFoundError: root cause missing model" in message
        assert "RuntimeError: final wrapper summary" in message
        stderr_part = message.split("；stderr=", 1)[1]
        assert len(stderr_part.splitlines()) <= 20
        full_log = log_path.read_text(encoding="utf-8", errors="replace")
        full_lines = full_log.splitlines()
        assert "FileNotFoundError: root cause missing model" in full_log
        frame_lines = [
            line for line in full_lines if line.startswith('  File "wrapper.py"')
        ]
        assert len(frame_lines) == 70
        assert frame_lines[0] == '  File "wrapper.py", line 1, in frame_0'
        assert frame_lines[-1] == '  File "wrapper.py", line 70, in frame_69'
        assert full_lines[-1] == "RuntimeError: final wrapper summary"


def _concrete_interpreter() -> str:
    """Return the interpreter binary without any venv redirector wrapper.

    On Windows a venv's ``Scripts/python.exe`` launcher keeps its inherited
    stdout/stderr pipe handles open until the real interpreter exits, which
    would mask early stdout EOF from the parent process.
    """
    base = getattr(sys, "_base_executable", None)
    return str(base) if base else sys.executable


def _pid_is_alive(pid: int) -> bool:
    if sys.platform == "win32":
        result = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return str(pid) in result.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _terminate_pid_tree(pid: int) -> None:
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
    else:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)


def _wait_for_pid_file(pid_file: Path, timeout: float = 5.0) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pid_file.exists():
            raw = pid_file.read_text(encoding="ascii").strip()
            if raw.isdigit():
                return int(raw)
        time.sleep(0.02)
    raise AssertionError(f"worker did not write pid file: {pid_file}")


def _wait_pid_gone(pid: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_is_alive(pid):
            return True
        time.sleep(0.05)
    return not _pid_is_alive(pid)


def _stderr_holder_worker_script(
    pid_file: Path,
    *,
    emit_ready: bool,
    exit_after_spawn: bool,
    hold_sec: float = 6.0,
) -> str:
    """Build a worker script that spawns a grandchild inheriting only stderr."""
    lines = ["import subprocess, sys, time"]
    if emit_ready:
        lines = [
            "import json, struct, subprocess, sys, time",
            "header = json.dumps({'type': 'ready'}).encode('utf-8')",
            "sys.stdout.buffer.write(",
            "    struct.pack('>I', len(header)) + header + struct.pack('>I', 0)",
            ")",
            "sys.stdout.buffer.flush()",
        ]
    lines.extend(
        [
            "grandchild = subprocess.Popen(",
            f"    [sys.executable, '-c', 'import time; time.sleep({hold_sec})'],",
            "    stdin=subprocess.DEVNULL,",
            "    stdout=subprocess.DEVNULL,",
            "    stderr=None,",
            ")",
            f"with open({str(pid_file)!r}, 'w', encoding='ascii') as handle:",
            "    handle.write(str(grandchild.pid))",
        ]
    )
    lines.append("raise SystemExit(3)" if exit_after_spawn else "time.sleep(30)")
    return "\n".join(lines) + "\n"


def test_native_pipe_client_drains_buffered_stderr_after_real_stdout_eof(
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "worker-buffered-stderr.log"
    script = (
        "import os, sys, time\n"
        "sys.stdout.flush()\n"
        "os.close(1)\n"
        "for i in range(400):\n"
        "    print(f'buffered stderr {i:03d} ' + 'x' * 220, file=sys.stderr)\n"
        "time.sleep(0.25)\n"
        "print('RuntimeError: deferred stderr sentinel', file=sys.stderr)\n"
        "sys.stderr.flush()\n"
        "raise SystemExit(7)\n"
    )
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    started = time.monotonic()
    with pytest.raises(RuntimeError) as exc_info:
        NativePipeClient(
            [_concrete_interpreter(), "-u", "-c", script],
            env=env,
            startup_timeout_sec=10.0,
            name="test-buffered-stderr",
            log_path=log_path,
        )
    elapsed = time.monotonic() - started
    message = str(exc_info.value)
    assert "（code=7）" in message, message
    assert "RuntimeError: deferred stderr sentinel" in message
    stderr_part = message.split("；stderr=", 1)[1]
    assert len(stderr_part.splitlines()) <= 20
    full_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    buffered_lines = [line for line in full_lines if line.startswith("buffered stderr ")]
    assert len(buffered_lines) == 400
    assert buffered_lines[0].startswith("buffered stderr 000 ")
    assert buffered_lines[-1].startswith("buffered stderr 399 ")
    assert full_lines[-1] == "RuntimeError: deferred stderr sentinel"
    assert elapsed < 4.0, f"early stdout EOF path took {elapsed:.2f}s"


def test_native_pipe_client_kills_worker_when_real_stdout_eof_exceeds_wait_budget(
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "worker-early-eof-timeout.log"
    pid_file = tmp_path / "worker-early-eof-timeout.pid"
    script = (
        "import os, sys, time\n"
        f"with open({str(pid_file)!r}, 'w', encoding='ascii') as handle:\n"
        "    handle.write(str(os.getpid()))\n"
        "sys.stdout.flush()\n"
        "os.close(1)\n"
        "time.sleep(5)\n"
    )
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    worker_pid: int | None = None
    try:
        started = time.monotonic()
        with pytest.raises(RuntimeError) as exc_info:
            NativePipeClient(
                [_concrete_interpreter(), "-u", "-c", script],
                env=env,
                startup_timeout_sec=10.0,
                name="test-early-eof-timeout",
                log_path=log_path,
            )
        elapsed = time.monotonic() - started
        worker_pid = _wait_for_pid_file(pid_file)
        message = str(exc_info.value)
        assert "在 ready 前退出" in message, message
        # Crossing the 1.5s wait budget and killing the sleeping child must stay bounded.
        assert elapsed >= 1.4, f"worker was not given the 1.5s wait budget: {elapsed:.2f}s"
        assert elapsed < 4.5, f"early stdout EOF path took {elapsed:.2f}s"
        assert _wait_pid_gone(worker_pid, timeout=3.0), "worker survived timeout kill"
    finally:
        if worker_pid is None and pid_file.exists():
            raw = pid_file.read_text(encoding="ascii").strip()
            if raw.isdigit():
                worker_pid = int(raw)
        if worker_pid is not None:
            _terminate_pid_tree(worker_pid)


def test_native_pipe_client_startup_exit_does_not_block_on_inherited_stderr_writer(
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "worker-inherited-stderr-startup.log"
    pid_file = tmp_path / "worker-inherited-stderr-startup.pid"
    script = _stderr_holder_worker_script(
        pid_file,
        emit_ready=False,
        exit_after_spawn=True,
    )
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    grandchild_pid: int | None = None
    try:
        started = time.monotonic()
        with pytest.raises(RuntimeError) as exc_info:
            NativePipeClient(
                [_concrete_interpreter(), "-u", "-c", script],
                env=env,
                startup_timeout_sec=10.0,
                name="test-inherited-stderr-startup",
                log_path=log_path,
            )
        elapsed = time.monotonic() - started
        message = str(exc_info.value)
        assert "在 ready 前退出" in message, message
        assert "（code=3）" in message, message
        assert elapsed < 4.0, f"startup exit blocked on inherited stderr pipe: {elapsed:.2f}s"
        grandchild_pid = _wait_for_pid_file(pid_file)
        assert _pid_is_alive(grandchild_pid), "grandchild should still hold stderr open"
    finally:
        if grandchild_pid is None and pid_file.exists():
            raw = pid_file.read_text(encoding="ascii").strip()
            if raw.isdigit():
                grandchild_pid = int(raw)
        if grandchild_pid is not None:
            _terminate_pid_tree(grandchild_pid)
            _wait_pid_gone(grandchild_pid)


@pytest.mark.parametrize("shutdown_method", ["kill", "close"])
def test_native_pipe_client_shutdown_does_not_block_on_inherited_stderr_writer(
    tmp_path: Path,
    shutdown_method: str,
) -> None:
    log_path = tmp_path / f"worker-inherited-stderr-{shutdown_method}.log"
    pid_file = tmp_path / f"worker-inherited-stderr-{shutdown_method}.pid"
    script = _stderr_holder_worker_script(
        pid_file,
        emit_ready=True,
        exit_after_spawn=False,
    )
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    client: NativePipeClient | None = None
    grandchild_pid: int | None = None
    try:
        client = NativePipeClient(
            [_concrete_interpreter(), "-u", "-c", script],
            env=env,
            startup_timeout_sec=10.0,
            name=f"test-inherited-stderr-{shutdown_method}",
            log_path=log_path,
        )
        grandchild_pid = _wait_for_pid_file(pid_file)
        assert _pid_is_alive(grandchild_pid)
        started = time.monotonic()
        if shutdown_method == "kill":
            client.kill()
        else:
            client.close(graceful_timeout_sec=0.2)
        elapsed = time.monotonic() - started
        assert elapsed < 4.0, (
            f"{shutdown_method} blocked on inherited stderr pipe: {elapsed:.2f}s"
        )
        assert client.proc.poll() is not None
        assert client._log_fp is None
        assert client._stderr_thread is not None
        assert client._stderr_thread.is_alive()
        assert _pid_is_alive(grandchild_pid), "grandchild should still hold stderr open"
        repeat_started = time.monotonic()
        if shutdown_method == "kill":
            client.kill()
        else:
            client.close(graceful_timeout_sec=0.2)
        assert time.monotonic() - repeat_started < 1.0
    finally:
        if client is not None:
            with contextlib.suppress(Exception):
                client.kill()
        if grandchild_pid is None and pid_file.exists():
            raw = pid_file.read_text(encoding="ascii").strip()
            if raw.isdigit():
                grandchild_pid = int(raw)
        if grandchild_pid is not None:
            _terminate_pid_tree(grandchild_pid)
            _wait_pid_gone(grandchild_pid)
    assert client is not None
    assert client._stderr_thread is not None
    client._stderr_thread.join(timeout=5.0)
    assert not client._stderr_thread.is_alive()
    assert client.proc.stderr is not None and client.proc.stderr.closed


@pytest.mark.parametrize("shutdown_method", ["kill", "close"])
def test_native_pipe_client_bounds_hung_stderr_reader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shutdown_method: str,
) -> None:
    drain_started = threading.Event()
    release_drain = threading.Event()

    def _hung_drain(_client: NativePipeClient) -> None:
        drain_started.set()
        release_drain.wait(timeout=10.0)

    monkeypatch.setattr(NativePipeClient, "_drain_stderr", _hung_drain)
    script = (
        "import json, struct, sys, time\n"
        "header = json.dumps({'type': 'ready'}).encode('utf-8')\n"
        "sys.stdout.buffer.write("
        "struct.pack('>I', len(header)) + header + struct.pack('>I', 0))\n"
        "sys.stdout.buffer.flush()\n"
        "time.sleep(30)\n"
    )
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    client = NativePipeClient(
        [sys.executable, "-u", "-c", script],
        env=env,
        startup_timeout_sec=10.0,
        name=f"test-hung-stderr-{shutdown_method}",
        log_path=tmp_path / f"worker-hung-{shutdown_method}.log",
    )
    assert drain_started.wait(timeout=2.0)

    finished = threading.Event()

    def _shutdown() -> None:
        try:
            if shutdown_method == "kill":
                client.kill()
            else:
                client.close(graceful_timeout_sec=0.1)
        finally:
            finished.set()

    runner = threading.Thread(target=_shutdown, daemon=True)
    started = time.monotonic()
    runner.start()
    did_finish = finished.wait(timeout=6.0)
    elapsed = time.monotonic() - started
    release_drain.set()
    runner.join(timeout=2.0)
    assert did_finish, f"{shutdown_method} deadlocked on a hung stderr reader"
    assert elapsed < 5.0
    assert client.proc.poll() is not None
