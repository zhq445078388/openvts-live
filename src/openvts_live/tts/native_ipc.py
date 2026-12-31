"""Shared length-prefixed binary anonymous-pipe IPC for isolated native TTS workers.

Wire format (strictly over anonymous stdin/stdout pipes; ZERO sockets, ZERO HTTP, ZERO ports):
    [4-byte BE uint32 header_len][UTF-8 JSON header][4-byte BE uint32 payload_len][raw bytes payload]

Both CosyVoice3 (``cosyvoice.dll``) and IndexTTS 2.5 (``audiocpp.dll``) run inside
their own separate headless worker processes so GGML/ORT DLLs never collide and
native crashes/aborts never bring down the host application.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

MAX_HEADER_BYTES = 4 * 1024 * 1024      # 4 MiB safety cap on JSON control headers
MAX_PAYLOAD_BYTES = 64 * 1024 * 1024    # 64 MiB safety cap on raw PCM frames
DEFAULT_STDERR_TAIL_LINES = 60


def write_ipc_frame(
    stream: BinaryIO,
    lock: threading.Lock,
    header: dict[str, Any],
    payload: bytes = b"",
) -> None:
    """Write a single length-prefixed JSON+binary frame safely under ``lock``."""
    hdr_bytes = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(hdr_bytes) > MAX_HEADER_BYTES:
        raise ValueError(f"IPC header exceeds limit ({len(hdr_bytes)} > {MAX_HEADER_BYTES})")
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise ValueError(f"IPC payload exceeds limit ({len(payload)} > {MAX_PAYLOAD_BYTES})")
    frame_hdr = struct.pack(">I", len(hdr_bytes)) + hdr_bytes + struct.pack(">I", len(payload))
    with lock:
        stream.write(frame_hdr)
        if payload:
            stream.write(payload)
        stream.flush()


def _read_exact(stream: BinaryIO, n: int) -> bytes:
    if n <= 0:
        return b""
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return b""
        buf.extend(chunk)
    return bytes(buf)


def read_ipc_frame(stream: BinaryIO) -> tuple[dict[str, Any], bytes] | None:
    """Read one length-prefixed frame, returning ``None`` cleanly on EOF."""
    len_bytes = _read_exact(stream, 4)
    if not len_bytes:
        return None
    hdr_len = struct.unpack(">I", len_bytes)[0]
    if hdr_len > MAX_HEADER_BYTES:
        raise RuntimeError(f"IPC header too large: {hdr_len}")
    hdr_bytes = _read_exact(stream, hdr_len)
    if len(hdr_bytes) != hdr_len:
        return None
    plen_bytes = _read_exact(stream, 4)
    if len(plen_bytes) != 4:
        return None
    plen = struct.unpack(">I", plen_bytes)[0]
    if plen > MAX_PAYLOAD_BYTES:
        raise RuntimeError(f"IPC payload too large: {plen}")
    payload = _read_exact(stream, plen) if plen > 0 else b""
    if len(payload) != plen:
        return None
    hdr = json.loads(hdr_bytes.decode("utf-8"))
    if not isinstance(hdr, dict):
        raise RuntimeError("IPC header JSON must be an object")
    return hdr, payload


def build_no_http_worker_env(
    dll_dir: Path,
    *,
    private_tmp_dir: Path | None = None,
    backend: str = "cpu",
) -> dict[str, str]:
    """Construct an isolated offline worker environment (no HTTP proxy / no HF network)."""
    env = os.environ.copy()
    path_parts = [str(dll_dir.resolve())]
    if env.get("PATH"):
        path_parts.append(env["PATH"])
    env["PATH"] = os.pathsep.join(path_parts)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    # Ensure child `-m openvts_live.tts.*_native_worker` resolves the active package root
    # (critical in source/worktree runs where openvts_live is not installed in site-packages).
    pkg_parent = str(Path(__file__).resolve().parents[2])
    cur_pp = env.get("PYTHONPATH", "")
    pp_parts = [p for p in cur_pp.split(os.pathsep) if p]
    if pkg_parent not in pp_parts:
        env["PYTHONPATH"] = os.pathsep.join([pkg_parent, *pp_parts])
    for proxy_key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(proxy_key, None)
    if private_tmp_dir is not None:
        private_tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_s = str(private_tmp_dir.resolve())
        env["TEMP"] = tmp_s
        env["TMP"] = tmp_s
        env["TMPDIR"] = tmp_s
    be = (backend or "cpu").strip().lower()
    if be == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["HIP_VISIBLE_DEVICES"] = ""
        env["ROCR_VISIBLE_DEVICES"] = ""
        env["GGML_VK_DISABLE"] = "1"
    elif be == "vulkan":
        env.pop("GGML_VK_DISABLE", None)
        env["CUDA_VISIBLE_DEVICES"] = ""
    elif be == "cuda":
        env["HIP_VISIBLE_DEVICES"] = ""
        env["ROCR_VISIBLE_DEVICES"] = ""
    elif be == "rocm":
        env.pop("GGML_VK_DISABLE", None)
        env.setdefault("MIOPEN_FIND_MODE", "FAST")
    elif be == "auto":
        env.pop("GGML_VK_DISABLE", None)
        env.setdefault("MIOPEN_FIND_MODE", "FAST")
    return env


def terminate_process_tree(proc: subprocess.Popen[Any] | None, *, timeout_sec: float = 5.0) -> None:
    """Terminate a worker subprocess and any descendants cleanly."""
    if proc is None:
        return
    try:
        if proc.poll() is not None:
            return
    except Exception:
        return
    try:
        proc.terminate()
        proc.wait(timeout=timeout_sec)
        return
    except Exception:
        pass
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                timeout=max(2.0, timeout_sec),
                check=False,
            )
        else:
            proc.kill()
        proc.wait(timeout=3.0)
    except Exception:
        pass


def float32_pcm_from_bytes(payload: bytes) -> np.ndarray:
    """Decode little-endian float32 mono PCM bytes into a contiguous numpy copy."""
    if not payload:
        return np.zeros(0, dtype=np.float32)
    usable = len(payload) - (len(payload) % 4)
    if usable <= 0:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(payload, dtype="<f4", count=usable // 4).copy()


def is_valid_speakable_text(text: str | None) -> bool:
    """Return True only if ``text`` contains at least one letter or digit."""
    import unicodedata

    raw = str(text or "").strip()
    if not raw:
        return False
    return any(unicodedata.category(ch)[0] in ("L", "N") for ch in raw)


class NativePipeClient:
    """Host-side supervisor for a single resident native TTS worker subprocess."""

    def __init__(
        self,
        cmd: list[str],
        *,
        env: dict[str, str],
        cwd: Path | None = None,
        startup_timeout_sec: float = 120.0,
        name: str = "native-tts-worker",
        log_path: Path | None = None,
    ) -> None:
        self.name = name
        self.cmd = list(cmd)
        self.log_path = log_path
        self._in_lock = threading.Lock()
        self._stderr_tail: deque[str] = deque(maxlen=DEFAULT_STDERR_TAIL_LINES)
        self._log_fp: Any | None = None
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fp = log_path.open("ab")

        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        self.proc: subprocess.Popen[bytes] = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            cwd=str(cwd) if cwd is not None else None,
            bufsize=0,
            creationflags=creationflags,
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            name=f"{name}-stderr",
            daemon=True,
        )
        self._stderr_thread.start()

        # Wait for the initial {"type": "ready"} frame with bounded timeout.
        result_box: list[Any] = []
        err_box: list[BaseException] = []

        def _read_ready() -> None:
            try:
                assert self.proc.stdout is not None
                result_box.append(read_ipc_frame(self.proc.stdout))
            except BaseException as exc:  # pragma: no cover - defensive
                err_box.append(exc)

        rt = threading.Thread(target=_read_ready, name=f"{name}-ready", daemon=True)
        rt.start()
        rt.join(timeout=startup_timeout_sec)
        if rt.is_alive():
            self.kill()
            raise TimeoutError(
                f"{self.name} 启动超时（>{startup_timeout_sec:.0f}s）；stderr={self.stderr_tail()}"
            )
        if err_box:
            self.kill()
            raise RuntimeError(
                f"{self.name} 启动读取失败：{err_box[0]}；stderr={self.stderr_tail()}"
            )
        if not result_box or result_box[0] is None:
            self.kill()
            raise RuntimeError(
                f"{self.name} 在 ready 前退出（code={self.proc.poll()}）；stderr={self.stderr_tail()}"
            )
        ready_hdr, _ = result_box[0]
        if ready_hdr.get("type") != "ready":
            self.kill()
            raise RuntimeError(
                f"{self.name} 首帧异常：{ready_hdr}；stderr={self.stderr_tail()}"
            )
        self.ready: dict[str, Any] = ready_hdr
        self._closed = False

    def _drain_stderr(self) -> None:
        assert self.proc.stderr is not None
        try:
            for raw_line in iter(self.proc.stderr.readline, b""):
                if self._log_fp is not None:
                    try:
                        self._log_fp.write(raw_line)
                        self._log_fp.flush()
                    except Exception:
                        pass
                text = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if text:
                    self._stderr_tail.append(text)
        except Exception:
            pass

    def stderr_tail(self, max_lines: int = 20) -> str:
        lines = list(self._stderr_tail)[-max_lines:]
        return "\n".join(lines)

    @property
    def pid(self) -> int:
        return int(self.proc.pid)

    def is_alive(self) -> bool:
        return not self._closed and self.proc.poll() is None

    def send(self, header: dict[str, Any], payload: bytes = b"") -> None:
        if not self.is_alive():
            raise RuntimeError(f"{self.name} 进程未运行（code={self.proc.poll()}）")
        assert self.proc.stdin is not None
        try:
            write_ipc_frame(self.proc.stdin, self._in_lock, header, payload)
        except OSError as exc:
            raise RuntimeError(
                f"向 {self.name} 写入匿名管道失败：{exc}；stderr={self.stderr_tail()}"
            ) from exc

    def read_frame(self) -> tuple[dict[str, Any], bytes] | None:
        assert self.proc.stdout is not None
        return read_ipc_frame(self.proc.stdout)

    def send_cancel(self, req_id: str) -> None:
        """Best-effort asynchronous cancel sent without blocking on the active request."""
        if not self.is_alive():
            return
        with _silence_pipe_errors():
            self.send({"cmd": "cancel", "req_id": req_id, "ts": time.monotonic()})

    def close(self, *, graceful_timeout_sec: float = 5.0) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.proc.poll() is None and self.proc.stdin is not None:
                with _silence_pipe_errors():
                    write_ipc_frame(self.proc.stdin, self._in_lock, {"cmd": "shutdown"})
                try:
                    self.proc.wait(timeout=graceful_timeout_sec)
                except subprocess.TimeoutExpired:
                    terminate_process_tree(self.proc, timeout_sec=3.0)
        finally:
            for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
            if self._log_fp is not None:
                try:
                    self._log_fp.close()
                except Exception:
                    pass
                self._log_fp = None

    def kill(self) -> None:
        self._closed = True
        terminate_process_tree(self.proc, timeout_sec=3.0)
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
        if self._log_fp is not None:
            try:
                self._log_fp.close()
            except Exception:
                pass
            self._log_fp = None


class _silence_pipe_errors:
    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return exc_type is not None and issubclass(exc_type, (BrokenPipeError, OSError, RuntimeError))
