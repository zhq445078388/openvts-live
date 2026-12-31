"""Main-Python AAC/M4A decoder availability checks and isolated repair."""

from __future__ import annotations

import base64
import concurrent.futures
import contextlib
import importlib
import inspect
import ipaddress
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from openvts_live.storage.download_sources import (
    OFFICIAL_PYPI_INDEX,
    DownloadSourceSelection,
    read_saved_source_selection,
    redact_source_url,
    select_pypi_indexes,
)

AUDIO_DECODER_REQUIREMENT = "av>=12.0.0"
AUDIO_DECODER_MIN_VERSION = (12, 0, 0)
DECODER_ALLOW_LOCAL_HTTP_ENV = "OPENVTS_DECODER_ALLOW_LOCAL_HTTP_PIP"
_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on"})
DEFAULT_PROBE_TIMEOUT_SEC = 20.0
DEFAULT_REPAIR_TIMEOUT_SEC = 300.0
DEFAULT_ATTEMPT_TIMEOUT_SEC = 120.0
DEFAULT_PIP_TIMEOUT_SEC = 15.0
DEFAULT_PIP_RETRIES = 1
AUTO_REPAIR_TIMEOUT_SEC = 45.0
AUTO_ATTEMPT_TIMEOUT_SEC = 25.0
AUTO_PIP_TIMEOUT_SEC = 8.0
AUTO_PIP_RETRIES = 0
AUTO_REACHABILITY_TIMEOUT_SEC = 1.2

ProgressCallback = Callable[[str, float | None, str], None]
CancelCheck = Callable[[], bool]
ReachabilityCheck = Callable[[str], bool]

_URL_RE = re.compile(r"https?://[^\s'\"<>]+")

_PROBE_SCRIPT = r"""
import importlib.metadata
import json
import re

out = {"ready": False, "version": "", "error": ""}
version = ""
try:
    try:
        version = str(importlib.metadata.version("av") or "")
    except Exception:
        version = ""
    import av
    import av.codec
    from av.audio.resampler import AudioResampler
    version = str(getattr(av, "__version__", "") or version or "")
    out["version"] = version
    match = re.match(r"^\s*(\d+)(?:\.(\d+))?(?:\.(\d+))?", version)
    if match is None:
        raise RuntimeError("PyAV version metadata is missing or invalid")
    parsed = tuple(int(part or 0) for part in match.groups())
    if parsed < (12, 0, 0):
        raise RuntimeError(f"PyAV >= 12.0.0 is required, got {version}")
    if not callable(getattr(av, "open", None)):
        raise RuntimeError("PyAV av.open is unavailable")
    if AudioResampler is None:
        raise RuntimeError("PyAV AudioResampler is unavailable")
    codec_factory = getattr(getattr(av, "codec", None), "Codec", None)
    if not callable(codec_factory):
        raise RuntimeError("PyAV codec lookup is unavailable")
    if codec_factory("aac", "r") is None:
        raise RuntimeError("PyAV AAC decoder is unavailable")
    frame = av.AudioFrame(format="s16", layout="mono", samples=128)
    frame.sample_rate = 24000
    resampler = AudioResampler(format="s16", layout="mono", rate=24000)
    resampler.resample(frame)
    resampler.resample(None)
    out["ready"] = True
except Exception as exc:
    out["version"] = version
    out["error"] = f"{type(exc).__name__}: {exc}"
print(json.dumps(out))
"""


@dataclass(frozen=True)
class AudioDecoderStatus:
    ready: bool
    version: str = ""
    error: str = ""
    python_executable: str = ""
    source: str = ""
    repaired: bool = False


class AudioDecoderError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        user_message: str = "",
        technical_detail: str = "",
        code: str = "audio_decoder_error",
    ) -> None:
        super().__init__(message)
        self.user_message = user_message or message
        self.technical_detail = technical_detail
        self.code = code


class AudioDecoderUnavailableError(AudioDecoderError):
    def __init__(
        self,
        *,
        suffix: str = "",
        source_name: str = "",
        technical_detail: str = "",
        decoder_error: str = "",
    ) -> None:
        label = suffix or "未知格式"
        message = (
            f"无法解码参考音频文件（{label}）：缺少音频解码组件。"
            "请在轨道卡片点击「修复解码组件」（仅补齐主程序环境的解码器，不下载语音模型），"
            "修复成功后会自动重试当前导入；低/中/高档也可在「设置 → 声音与弹幕」点击"
            "「重新检查 / 修复」，或先将素材转为 .wav、改用原文件。"
        )
        super().__init__(
            message,
            user_message=(
                "缺少音频解码组件，无法读取 AAC/M4A 参考音频；请点击「修复解码组件」或先转为 WAV。"
            ),
            technical_detail=technical_detail,
            code="decoder_missing",
        )
        self.suffix = label
        self.source_name = source_name
        self.decoder_error = decoder_error


class AudioFileDecodeError(AudioDecoderError):
    def __init__(
        self,
        *,
        suffix: str = "",
        source_name: str = "",
        technical_detail: str = "",
        user_message: str = "",
        code: str = "file_unreadable",
    ) -> None:
        label = suffix or "未知格式"
        msg = user_message or (
            f"无法解码参考音频文件（{label}）：文件无法读取，可能已损坏、加密或格式不受支持。"
            "请确认文件完整后重试，或转换为 .wav。"
        )
        super().__init__(
            msg,
            user_message=user_message
            or "无法读取该音频文件，请确认文件完整、未加密或改用 WAV。",
            technical_detail=technical_detail,
            code=code,
        )
        self.suffix = label
        self.source_name = source_name


class AudioDecoderInstallError(AudioDecoderError):
    def __init__(self, *, source: str = "", technical_detail: str = "") -> None:
        display = redact_source_url(source) if source else ""
        message = "音频解码组件修复失败，请检查网络或下载源后重试。"
        if display:
            message = f"{message}（下载源：{display}）"
        super().__init__(
            message,
            user_message="音频解码组件修复失败，请检查网络或下载源后重试。",
            technical_detail=technical_detail,
            code="decoder_install_failed",
        )
        self.source = source


class AudioDecoderRepairCancelled(RuntimeError):
    pass


def resolve_console_python_executable(executable: str | Path | None = None) -> str:
    raw = str(executable).strip() if executable is not None else ""
    path = Path(raw or sys.executable)
    name = path.name.lower()
    if name in {"pythonw.exe", "pythonw"}:
        sibling_name = "python.exe" if name == "pythonw.exe" else "python"
        sibling = path.with_name(sibling_name)
        if sibling.is_file():
            return str(sibling)
    return str(path)


def redact_source_text(text: str | None) -> str:
    raw = str(text or "")

    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        suffix = ""
        while token and token[-1] in ".,);]":
            suffix = token[-1] + suffix
            token = token[:-1]
        return redact_source_url(token) + suffix

    return _URL_RE.sub(_replace, raw)


def _emit(
    progress: ProgressCallback | None,
    stage: str,
    fraction: float | None,
    detail: str,
) -> None:
    if progress is None:
        return
    bounded = None if fraction is None else max(0.0, min(1.0, float(fraction)))
    with contextlib.suppress(Exception):
        progress(stage, bounded, detail)


def _merged_env(env: Mapping[str, str] | None) -> dict[str, str]:
    merged = dict(os.environ)
    if env is not None:
        merged.update({str(key): str(value) for key, value in env.items()})
    return merged


def _offline_pip_configured(env: Mapping[str, str]) -> bool:
    return _is_truthy_env(env.get("PIP_NO_INDEX")) or bool(
        str(env.get("PIP_FIND_LINKS") or "").strip()
    )


def _call_probe(
    probe_fn: Callable[..., AudioDecoderStatus],
    executable: str,
    timeout: float,
    env: Mapping[str, str],
) -> AudioDecoderStatus:
    try:
        signature = inspect.signature(probe_fn)
    except (TypeError, ValueError):
        return probe_fn(executable, timeout=timeout)
    accepts_env = "env" in signature.parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    if accepts_env:
        return probe_fn(executable, timeout=timeout, env=env)
    return probe_fn(executable, timeout=timeout)


def _raise_if_cancelled(cancelled: CancelCheck | None) -> None:
    if cancelled is not None and cancelled():
        raise AudioDecoderRepairCancelled("音频解码组件修复已取消")


def probe_audio_decoder(
    python_executable: str | Path | None = None,
    *,
    timeout: float = DEFAULT_PROBE_TIMEOUT_SEC,
    env: Mapping[str, str] | None = None,
) -> AudioDecoderStatus:
    """Verify PyAV import, version, decoder API, and a small native resample."""
    exe = resolve_console_python_executable(python_executable)
    if not Path(exe).is_file():
        return AudioDecoderStatus(
            ready=False,
            error=f"Python executable not found: {exe}",
            python_executable=exe,
        )
    encoded = base64.b64encode(_PROBE_SCRIPT.encode("utf-8")).decode("ascii")
    command = [
        exe,
        "-c",
        f"import base64; exec(base64.b64decode('{encoded}').decode('utf-8'))",
    ]
    child_env = _merged_env(env)
    child_env["PYTHONIOENCODING"] = "utf-8"
    child_env.setdefault("PYTHONUTF8", "1")
    kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": max(1.0, float(timeout)),
        "env": child_env,
        "check": False,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        result = subprocess.run(command, **kwargs)
    except subprocess.TimeoutExpired:
        return AudioDecoderStatus(
            ready=False,
            error=f"PyAV decoder probe timed out after {timeout:g}s",
            python_executable=exe,
        )
    except OSError as exc:
        return AudioDecoderStatus(
            ready=False,
            error=f"{type(exc).__name__}: {exc}",
            python_executable=exe,
        )
    stdout_lines = [line.strip() for line in (result.stdout or "").splitlines() if line.strip()]
    if result.returncode == 0 and stdout_lines:
        try:
            payload = json.loads(stdout_lines[-1])
        except ValueError as exc:
            payload = None
            parse_error = f"Invalid PyAV probe output: {exc}"
        else:
            parse_error = ""
        if isinstance(payload, dict):
            ready = bool(payload.get("ready"))
            version = str(payload.get("version") or "")
            error = str(payload.get("error") or "")
            if not ready and not error:
                error = "PyAV decoder probe failed"
            return AudioDecoderStatus(
                ready=ready,
                version=version,
                error=error,
                python_executable=exe,
            )
    else:
        parse_error = ""
    error_lines = [
        line.strip()
        for line in ((result.stderr or "") + "\n" + (result.stdout or "")).splitlines()
        if line.strip()
    ]
    detail = parse_error or (error_lines[-1] if error_lines else f"exit code {result.returncode}")
    return AudioDecoderStatus(
        ready=False,
        error=redact_source_text(detail),
        python_executable=exe,
    )


def clear_decoder_import_cache() -> None:
    importlib.invalidate_caches()
    for name in list(sys.modules):
        if name == "av" or name.startswith("av."):
            sys.modules.pop(name, None)


def _probe_url_reachable(url: str, timeout: float = AUTO_REACHABILITY_TIMEOUT_SEC) -> bool:
    try:
        request = urllib.request.Request(
            url,
            method="HEAD",
            headers={"User-Agent": "OpenVTS-Live-AudioDecoder/1.0"},
        )
        with urllib.request.urlopen(request, timeout=max(0.2, float(timeout))) as response:
            status = int(getattr(response, "status", 200))
            return 100 <= status < 600
    except urllib.error.HTTPError:
        return True
    except Exception:
        return False


def _filter_reachable_indexes(
    indexes: Sequence[str],
    reachability_fn: ReachabilityCheck | None,
    *,
    timeout: float = AUTO_REACHABILITY_TIMEOUT_SEC,
) -> list[str]:
    if not indexes:
        return []
    if reachability_fn is not None:
        result: list[str] = []
        for url in indexes:
            try:
                if bool(reachability_fn(url)):
                    result.append(url)
            except Exception:
                continue
        return result
    workers = min(8, len(indexes))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_probe_url_reachable, url, timeout) for url in indexes]
        checks: list[bool] = []
        for future in futures:
            try:
                checks.append(bool(future.result(timeout=timeout + 1.5)))
            except Exception:
                checks.append(False)
    return [url for url, ok in zip(indexes, checks, strict=True) if ok]


def _is_truthy_env(value: str | None) -> bool:
    return str(value or "").strip().lower() in _TRUTHY_ENV_VALUES


def _is_intranet_or_local_host(host: str) -> bool:
    lowered = host.lower().rstrip(".")
    if not lowered:
        return False
    if lowered == "localhost" or lowered.endswith((".localhost", ".local", ".internal")):
        return True
    try:
        literal = ipaddress.ip_address(lowered)
    except ValueError:
        # Allow bare single-label intranet hostnames (e.g. "pypi") only.
        return "." not in lowered
    return bool(literal.is_private or literal.is_loopback or literal.is_link_local)


def _validate_decoder_local_index_url(raw_url: str) -> str:
    """Validate a decoder-only explicit local/intranet PyPI index URL."""
    raw = str(raw_url or "").strip()
    if not raw:
        raise ValueError("请填写自定义 PyPI 源地址。")
    if re.search(r"[\s\x00-\x1f\x7f]", raw):
        raise ValueError("自定义 PyPI 源地址不能包含空白或控制字符。")
    try:
        parts = urlsplit(raw)
        host = parts.hostname
        _ = parts.port
    except ValueError as exc:
        raise ValueError("自定义 PyPI 源地址格式无效。") from exc
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https") or not parts.netloc or not host:
        raise ValueError(
            f"解码器 PyPI 源仅支持 http:// 或 https:// 地址：{redact_source_url(raw)}"
        )
    if parts.username is not None or parts.password is not None:
        raise ValueError("自定义 PyPI 源地址不能包含用户名或密码。")
    if scheme == "http" and not _is_intranet_or_local_host(host):
        raise ValueError(
            f"解码器 HTTP 明文源仅限本机或内网地址：{redact_source_url(raw)}"
        )
    return raw


def _select_decoder_pypi_indexes(
    selection: DownloadSourceSelection,
    *,
    env: Mapping[str, str],
) -> list[str]:
    """Select PyPI indexes for decoder installs only.

    Preserves global ``select_pypi_indexes()`` HTTPS/public-host enforcement by
    default. Only when the user explicitly sets BOTH ``OPENVTS_PIP_INDEX`` and
    ``OPENVTS_DECODER_ALLOW_LOCAL_HTTP_PIP=1`` in the local process environment
    is a single local/intranet PyPI index URL allowed for the decoder install.
    Normal UI configs (``voice_install_source.json``), remote manifests, and
    failure fallbacks can never enable this path.
    """
    override = str(env.get("OPENVTS_PIP_INDEX") or "").strip()
    if override and _is_truthy_env(env.get(DECODER_ALLOW_LOCAL_HTTP_ENV)):
        return [_validate_decoder_local_index_url(override)]
    return select_pypi_indexes(selection, env=dict(env))


def build_decoder_pip_command(
    python_executable: str | Path,
    index_url: str,
    *,
    cache_dir: str | Path | None = None,
    force_reinstall: bool = False,
    offline: bool = False,
    pip_timeout: float = DEFAULT_PIP_TIMEOUT_SEC,
    pip_retries: int = DEFAULT_PIP_RETRIES,
) -> list[str]:
    command = [
        resolve_console_python_executable(python_executable),
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--no-input",
        "--progress-bar",
        "off",
        "--retries",
        str(max(0, int(pip_retries))),
        "--timeout",
        str(max(1, int(round(pip_timeout)))),
        "--no-deps",
    ]
    if offline:
        command.extend(["--no-index"])
    else:
        raw_index = str(index_url)
        command.extend(["--index-url", raw_index])
        try:
            parts = urlsplit(raw_index)
            host = parts.hostname
        except ValueError:
            parts = None
            host = None
        if parts is not None and parts.scheme.lower() == "http" and host:
            command.extend(["--trusted-host", host])
    if cache_dir is not None:
        command.extend(["--cache-dir", str(cache_dir)])
    if force_reinstall:
        command.append("--force-reinstall")
    command.append(AUDIO_DECODER_REQUIREMENT)
    return command


def _terminate_process(proc: subprocess.Popen[str]) -> None:
    with contextlib.suppress(Exception):
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=2.5)
    with contextlib.suppress(Exception):
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.5)
    with contextlib.suppress(Exception):
        if proc.stdout is not None:
            proc.stdout.close()


def _run_pip_install(
    command: Sequence[str],
    *,
    env: Mapping[str, str],
    timeout: float,
    cancelled: CancelCheck | None,
    on_line: Callable[[str], None] | None,
) -> tuple[int, str]:
    child_env = dict(env)
    child_env["PYTHONIOENCODING"] = "utf-8"
    child_env.setdefault("PYTHONUTF8", "1")
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "env": child_env,
        "bufsize": 1,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(list(command), **kwargs)
    output_queue: queue.Queue[str | None] = queue.Queue()

    def _reader() -> None:
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    output_queue.put(line)
        finally:
            output_queue.put(None)

    reader = threading.Thread(target=_reader, daemon=True)
    reader.start()
    lines: list[str] = []
    deadline = time.monotonic() + max(1.0, float(timeout))
    while True:
        if cancelled is not None and cancelled():
            _terminate_process(proc)
            reader.join(timeout=2.0)
            raise AudioDecoderRepairCancelled("音频解码组件修复已取消")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _terminate_process(proc)
            reader.join(timeout=2.0)
            raise subprocess.TimeoutExpired(command, timeout, output="\n".join(lines[-80:]))
        try:
            item = output_queue.get(timeout=min(0.2, remaining))
        except queue.Empty:
            if proc.poll() is not None and not reader.is_alive():
                break
            continue
        if item is None:
            break
        line = str(item).strip()
        if not line:
            continue
        lines.append(line)
        if len(lines) > 400:
            lines = lines[-200:]
        if on_line is not None:
            with contextlib.suppress(Exception):
                on_line(line)
    try:
        returncode = proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        _terminate_process(proc)
        reader.join(timeout=2.0)
        raise subprocess.TimeoutExpired(command, timeout, output="\n".join(lines[-80:])) from None
    reader.join(timeout=2.0)
    return int(returncode), "\n".join(lines[-200:])


def _last_error_line(output: str, *, limit: int = 280) -> str:
    lines = [line.strip() for line in redact_source_text(output).splitlines() if line.strip()]
    if not lines:
        return ""
    for line in reversed(lines):
        if line.lower().startswith(("error:", "fatal:")) or "hash" in line.lower():
            return line[:limit]
    return lines[-1][:limit]


def repair_audio_decoder(
    data_root: str | Path,
    *,
    python_executable: str | Path | None = None,
    progress: ProgressCallback | None = None,
    cancelled: CancelCheck | None = None,
    source_selection: DownloadSourceSelection | None = None,
    env: Mapping[str, str] | None = None,
    indexes: Sequence[str] | None = None,
    total_timeout: float = DEFAULT_REPAIR_TIMEOUT_SEC,
    attempt_timeout: float = DEFAULT_ATTEMPT_TIMEOUT_SEC,
    pip_timeout: float = DEFAULT_PIP_TIMEOUT_SEC,
    pip_retries: int = DEFAULT_PIP_RETRIES,
    probe_timeout: float = DEFAULT_PROBE_TIMEOUT_SEC,
    probe_fn: Callable[..., AudioDecoderStatus] | None = None,
    run_fn: Callable[..., tuple[int, str]] | None = None,
) -> AudioDecoderStatus:
    """Install or repair only ``av`` in the target Python, then verify usability."""
    exe = resolve_console_python_executable(python_executable)
    probe = probe_fn or probe_audio_decoder
    run = run_fn or _run_pip_install
    source_env = _merged_env(env)
    offline_pip = _offline_pip_configured(source_env)
    _raise_if_cancelled(cancelled)
    _emit(progress, "probe", 0.0, "正在检查音频解码组件…")
    status = _call_probe(probe, exe, probe_timeout, source_env)
    if status.ready:
        _emit(progress, "done", 1.0, f"音频解码组件已就绪（PyAV {status.version}）")
        return status

    try:
        selection = source_selection or read_saved_source_selection(data_root, env=source_env)
        if indexes is not None:
            index_list = list(indexes)
        elif offline_pip:
            index_list = [OFFICIAL_PYPI_INDEX]
        else:
            index_list = _select_decoder_pypi_indexes(selection, env=source_env)
    except ValueError as exc:
        raise AudioDecoderInstallError(technical_detail=str(exc)) from exc
    if not index_list:
        raise AudioDecoderInstallError(technical_detail=status.error or "没有可用的 PyPI 下载源")
    cache_dir = Path(data_root) / "cache" / "pip"
    deadline = time.monotonic() + max(1.0, float(total_timeout))
    errors: list[str] = []
    last_status = status
    last_source = index_list[-1]

    offline_label = offline_pip and indexes is None
    for position, index in enumerate(index_list):
        last_source = "离线 pip 配置" if offline_label else index
        _raise_if_cancelled(cancelled)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            errors.append("修复总耗时已超过上限")
            break
        display = "离线 pip 配置" if offline_label else redact_source_url(index)
        if offline_label:
            _emit(
                progress,
                "source",
                None,
                "正在使用离线 pip 配置安装音频解码组件（不访问网络）…",
            )
        elif len(index_list) > 1:
            _emit(
                progress,
                "source",
                None,
                f"正在尝试下载源（{position + 1}/{len(index_list)}）：{display}",
            )
        else:
            _emit(progress, "source", None, f"正在使用下载源：{display}")
        for force_reinstall in (False, True):
            _raise_if_cancelled(cancelled)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                errors.append(f"{display}: 安装超时")
                break
            if force_reinstall:
                _emit(
                    progress,
                    "retry",
                    None,
                    f"组件未通过可用性校验，正在重新安装（{display}）…",
                )
            command = build_decoder_pip_command(
                exe,
                index,
                cache_dir=cache_dir,
                force_reinstall=force_reinstall,
                pip_timeout=pip_timeout,
                pip_retries=pip_retries,
                offline=offline_pip,
            )
            last_line_stage = ""

            def _on_line(line: str, source_display: str = display) -> None:
                nonlocal last_line_stage
                low = line.lower()
                stage = ""
                if "downloading" in low or low.startswith("collecting"):
                    stage = "download"
                elif "installing collected" in low or "successfully installed" in low:
                    stage = "install"
                if not stage or stage == last_line_stage:
                    return
                last_line_stage = stage
                action = "正在下载音频解码组件" if stage == "download" else "正在安装音频解码组件"
                _emit(progress, stage, None, f"{action}（{source_display}）…")

            try:
                returncode, output = run(
                    command,
                    env=source_env,
                    timeout=min(max(1.0, float(attempt_timeout)), remaining),
                    cancelled=cancelled,
                    on_line=_on_line,
                )
            except AudioDecoderRepairCancelled:
                raise
            except subprocess.TimeoutExpired:
                errors.append(f"{display}: 安装超时")
                break
            except Exception as exc:
                errors.append(
                    f"{display}: {type(exc).__name__}: {redact_source_text(str(exc))}"
                )
                break
            sanitized = redact_source_text(output)
            if int(returncode) != 0:
                tail = _last_error_line(sanitized) or f"pip 退出码 {returncode}"
                errors.append(f"{display}: {tail}")
                if len(index_list) > 1 and position + 1 < len(index_list):
                    _emit(
                        progress,
                        "source_failed",
                        None,
                        f"下载源不可用：{display}；正在尝试项目配置的下一个镜像…",
                    )
                else:
                    _emit(progress, "source_failed", None, f"下载源不可用：{display}")
                break
            _emit(progress, "verify", None, "正在校验音频解码组件可用性…")
            last_status = _call_probe(probe, exe, probe_timeout, source_env)
            if last_status.ready:
                clear_decoder_import_cache()
                _emit(
                    progress,
                    "done",
                    1.0,
                    f"音频解码组件已就绪（PyAV {last_status.version}）",
                )
                return replace(last_status, source=last_source, repaired=True)
            verify_error = last_status.error or "未知错误"
            errors.append(f"{display}: 安装完成但可用性校验失败（{verify_error}）")
            if force_reinstall:
                break
    raise AudioDecoderInstallError(
        source=last_source,
        technical_detail="\n".join(errors) or last_status.error,
    )


def ensure_audio_decoder_best_effort(
    data_root: str | Path,
    *,
    python_executable: str | Path | None = None,
    progress: ProgressCallback | None = None,
    cancelled: CancelCheck | None = None,
    source_selection: DownloadSourceSelection | None = None,
    env: Mapping[str, str] | None = None,
    indexes: Sequence[str] | None = None,
    total_timeout: float = AUTO_REPAIR_TIMEOUT_SEC,
    attempt_timeout: float = AUTO_ATTEMPT_TIMEOUT_SEC,
    pip_timeout: float = AUTO_PIP_TIMEOUT_SEC,
    pip_retries: int = AUTO_PIP_RETRIES,
    probe_timeout: float = DEFAULT_PROBE_TIMEOUT_SEC,
    auto_filter_sources: bool = True,
    reachability_fn: ReachabilityCheck | None = None,
    probe_fn: Callable[..., AudioDecoderStatus] | None = None,
    run_fn: Callable[..., tuple[int, str]] | None = None,
) -> AudioDecoderStatus:
    """Best-effort decoder completion that never raises into startup maintenance."""
    exe = resolve_console_python_executable(python_executable)
    probe = probe_fn or probe_audio_decoder
    source_env = _merged_env(env)
    status = AudioDecoderStatus(False, python_executable=exe)
    try:
        status = _call_probe(probe, exe, probe_timeout, source_env)
        if status.ready:
            return status
        _raise_if_cancelled(cancelled)
        selection = source_selection or read_saved_source_selection(data_root, env=source_env)
        offline_pip = _offline_pip_configured(source_env)
        selected_indexes: list[str] | None = list(indexes) if indexes is not None else None
        if selected_indexes is None and not offline_pip:
            selected_indexes = _select_decoder_pypi_indexes(selection, env=source_env)
        if auto_filter_sources and selected_indexes and not offline_pip:
            selected_indexes = _filter_reachable_indexes(selected_indexes, reachability_fn)
            if not selected_indexes:
                return replace(
                    status,
                    error="下载源当前不可达，已跳过自动安装；导入 M4A 时可一键修复。",
                )
        _emit(
            progress,
            "prepare",
            None,
            "音频解码组件缺失，正在自动补齐（仅安装 PyAV，不下载语音模型）…",
        )
        return repair_audio_decoder(
            data_root,
            python_executable=exe,
            progress=progress,
            cancelled=cancelled,
            source_selection=selection,
            env=source_env,
            indexes=selected_indexes,
            total_timeout=total_timeout,
            attempt_timeout=attempt_timeout,
            pip_timeout=pip_timeout,
            pip_retries=pip_retries,
            probe_timeout=probe_timeout,
            probe_fn=probe_fn,
            run_fn=run_fn,
        )
    except AudioDecoderRepairCancelled:
        return replace(status, error="音频解码组件自动补齐已取消")
    except AudioDecoderError as exc:
        return replace(status, error=exc.technical_detail or str(exc))
    except Exception as exc:
        return replace(status, error=f"{type(exc).__name__}: {exc}")


__all__ = [
    "AUDIO_DECODER_MIN_VERSION",
    "AUDIO_DECODER_REQUIREMENT",
    "AudioDecoderError",
    "AudioDecoderInstallError",
    "AudioDecoderRepairCancelled",
    "AudioDecoderStatus",
    "AudioDecoderUnavailableError",
    "AudioFileDecodeError",
    "build_decoder_pip_command",
    "clear_decoder_import_cache",
    "ensure_audio_decoder_best_effort",
    "probe_audio_decoder",
    "redact_source_text",
    "repair_audio_decoder",
    "resolve_console_python_executable",
]
