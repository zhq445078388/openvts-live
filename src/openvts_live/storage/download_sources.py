"""Download source selection, redaction, and structured install progress snapshots."""

from __future__ import annotations

import contextlib
import ipaddress
import json
import logging
import os
import re
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

MIRROR_MODES: tuple[str, ...] = ("auto", "cn", "global")
MIRROR_LABELS: dict[str, str] = {
    "auto": "自动选择（推荐）",
    "cn": "国内镜像",
    "global": "海外官方",
}
SOURCE_MODES: tuple[str, ...] = (*MIRROR_MODES, "custom")
CUSTOM_SOURCE_KINDS: tuple[str, ...] = ("pypi", "github", "hf")
CUSTOM_SOURCE_LABELS: dict[str, str] = {
    "pypi": "自定义 PyPI 源",
    "github": "自定义 GitHub 镜像",
    "hf": "自定义 HuggingFace 源",
}
CUSTOM_SOURCE_ENV: dict[str, str] = {
    "pypi": "OPENVTS_PIP_INDEX",
    "github": "OPENVTS_GITHUB_MIRROR",
    "hf": "HF_ENDPOINT",
}
STAGE_PROBING = "probing_sources"
PROBING_STAGE_TITLE_ZH = "正在测速下载源，挑选最快线路…"
PROBING_ALL_FAILED_ZH = "测速未获响应，正在按备选顺序尝试下载…"
_FRIENDLY_SOURCE_HOSTS: dict[str, str] = {
    "codeload.github.com": "github.com",
}
OFFICIAL_PYPI_INDEX = "https://pypi.org/simple"
CN_PYPI_MIRRORS: tuple[str, ...] = (
    "https://pypi.tuna.tsinghua.edu.cn/simple",
    "https://mirrors.aliyun.com/pypi/simple/",
    "https://pypi.mirrors.ustc.edu.cn/simple/",
    "https://mirrors.cloud.tencent.com/pypi/simple/",
)
_MIRROR_LABELS_SHORT: dict[str, str] = {
    "auto": "自动选择",
    "cn": "国内镜像",
    "global": "海外官方",
    "custom": "自定义源",
}
_DL_KV_RE = re.compile(r"(\w+)=([^\s]+)")
_URL_RE = re.compile(r"https?://[^\s,;，；]+")
_SECRET_QUERY_RE = re.compile(
    r"(?i)([?&](?:key|api_key|apikey|token|access_token|auth|secret|sig|signature|"
    r"sessdata|password|passwd|proxy|credential)=)[^&#\s]+"
)
_LOG_URL_RE = re.compile(r"https?://[^\s'\"<>]+")
_UNSAFE_SOURCE_RE = re.compile(r"[=\s\x00-\x1f\x7f]")


def normalize_mirror_mode(mode: str | None) -> str:
    value = str(mode or "").strip().lower()
    return value if value in MIRROR_MODES else "auto"


def derive_data_root(runtime_dir: str | Path | None) -> Path:
    raw = str(runtime_dir or "").strip()
    if not raw:
        return Path("data")
    path = Path(raw).expanduser()
    if path.name.lower() == "tts_runtime":
        return path.parent
    return path.parent if path.parent != path else path


def launcher_prefs_path(data_root: str | Path) -> Path:
    return Path(data_root) / "runtime" / "launcher_prefs.json"


def source_prefs_path(data_root: str | Path) -> Path:
    return Path(data_root) / "runtime" / "voice_install_source.json"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temp_path, path)
    return path


def read_saved_mirror_mode(data_root: str | Path, env: dict[str, str] | None = None) -> str:
    source_env = os.environ if env is None else env
    env_mode = str(source_env.get("OPENVTS_MIRROR_MODE") or "").strip().lower()
    if env_mode in MIRROR_MODES:
        return env_mode
    path = launcher_prefs_path(data_root)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "auto"
    if isinstance(raw, dict):
        mode = str(raw.get("mirror_mode") or "").strip().lower()
        if mode in MIRROR_MODES:
            return mode
    return "auto"


def save_saved_mirror_mode(data_root: str | Path, mode: str) -> None:
    normalized = normalize_mirror_mode(mode)
    path = launcher_prefs_path(data_root)
    payload: dict[str, Any] = {"schema": 1, "mirror_mode": normalized, "skip_model_prompt": False}
    try:
        existing = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(existing, dict):
            payload.update({k: v for k, v in existing.items() if isinstance(k, str)})
    except (OSError, ValueError):
        pass
    payload["schema"] = 1
    payload["mirror_mode"] = normalized
    payload["skip_model_prompt"] = bool(payload.get("skip_model_prompt", False))
    try:
        _atomic_write_json(path, payload)
    except OSError:
        return


def redact_source_url(value: str | None) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw)
        if parts.scheme and parts.netloc:
            host = parts.hostname or ""
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            netloc = host
            try:
                if parts.port is not None:
                    netloc = f"{netloc}:{parts.port}"
            except ValueError:
                pass
            clean = urlunsplit((parts.scheme, netloc, parts.path, "", ""))
        else:
            clean = raw
    except ValueError:
        clean = raw
    clean = _SECRET_QUERY_RE.sub(r"\1***", clean)
    clean = re.sub(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{6,}", r"\1 ***", clean)
    clean = re.sub(r"(?i)\bsk-[A-Za-z0-9_-]{6,}", "***", clean)
    return clean[:320]


def _redact_log_text(value: str) -> str:
    redacted = _LOG_URL_RE.sub(lambda match: redact_source_url(match.group(0)), value)
    return redact_source_url(redacted)


def _redact_log_value(value: Any) -> Any:
    if isinstance(value, str):
        return _redact_log_text(value)
    if isinstance(value, tuple):
        return tuple(_redact_log_value(item) for item in value)
    if isinstance(value, list):
        return [_redact_log_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _redact_log_value(item) for key, item in value.items()}
    module = type(value).__module__ or ""
    if module.startswith(("httpx", "httpcore")):
        return _redact_log_text(str(value))
    return value


class _UrlRedactionFilter(logging.Filter):
    """Strip credentials and query secrets from HTTP client log records."""

    _openvts_url_redaction_filter = True

    def filter(self, record: logging.LogRecord) -> bool:
        with contextlib.suppress(Exception):
            record.msg = _redact_log_value(record.msg)
            if record.args:
                record.args = _redact_log_value(record.args)
        return True


def install_http_log_redaction_filter() -> None:
    """Install one idempotent redaction filter on HTTP client loggers."""
    names = {"httpx", "httpcore", "httpcore.connection", "httpcore.http11"}
    for name, candidate in list(logging.Logger.manager.loggerDict.items()):
        if name.startswith(("httpx", "httpcore")) and isinstance(candidate, logging.Logger):
            names.add(name)
    filter_obj = _UrlRedactionFilter()
    for name in names:
        logger = logging.getLogger(name)
        if not any(
            getattr(existing, "_openvts_url_redaction_filter", False)
            for existing in logger.filters
        ):
            logger.addFilter(filter_obj)


def friendly_source_display_name(url: str | None, label: str = "") -> str:
    """Return a credential-free short source name suitable for user-facing progress."""
    clean_label = str(label or "").strip()
    if clean_label:
        return redact_source_url(clean_label)
    raw = str(url or "").strip()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw)
        host = str(parts.hostname or "").strip().lower().rstrip(".")
    except ValueError:
        host = ""
    if not host:
        return redact_source_url(raw) or "下载源"
    return _FRIENDLY_SOURCE_HOSTS.get(host, host)[:120]


def extract_redacted_sources(text: str | None) -> str:
    raw = str(text or "")
    found: list[str] = []
    for match in _URL_RE.findall(raw):
        cleaned = redact_source_url(match.rstrip(".)]}。，；"))
        if cleaned and cleaned not in found:
            found.append(cleaned)
    return "；".join(found[:4])


def validate_custom_source_url(kind: str, value: str) -> str:
    normalized_kind = str(kind or "").strip().lower()
    if normalized_kind not in CUSTOM_SOURCE_KINDS:
        raise ValueError("请选择自定义源类型（PyPI / GitHub 镜像 / HuggingFace）。")
    raw = str(value or "").strip()
    if not raw:
        raise ValueError("请填写自定义源地址（https://）。")
    if re.search(r"[\s\x00-\x1f\x7f]", raw):
        raise ValueError("自定义源地址不能包含空白或控制字符。")
    if normalized_kind == "github" and "=" in raw:
        raise ValueError("GitHub 镜像地址不能包含等号。")
    try:
        parts = urlsplit(raw)
        host = parts.hostname
        _ = parts.port
    except ValueError as exc:
        raise ValueError("自定义源地址格式无效。") from exc
    if parts.scheme.lower() != "https" or not parts.netloc or not host:
        raise ValueError(
            f"自定义源必须使用 https:// 地址：{redact_source_url(raw)}"
        )
    if parts.username is not None or parts.password is not None:
        raise ValueError("自定义源地址不能包含用户名或密码。")
    lowered = host.lower().rstrip(".")
    if lowered == "localhost" or lowered.endswith(".localhost"):
        raise ValueError("自定义源不能指向本机或内网地址。")
    try:
        literal = ipaddress.ip_address(lowered)
    except ValueError:
        literal = None
    if literal is not None and not literal.is_global:
        raise ValueError("自定义源不能指向本机或内网地址。")
    if normalized_kind == "github" and not raw.endswith("/"):
        raw += "/"
    return raw


@dataclass(frozen=True)
class SourceEndpoint:
    kind: str
    env_var: str
    url: str
    display: str

    @property
    def kind_label(self) -> str:
        return CUSTOM_SOURCE_LABELS.get(self.kind, self.kind)


def existing_custom_sources(env: dict[str, str] | None = None) -> list[SourceEndpoint]:
    source_env = os.environ if env is None else env
    endpoints: list[SourceEndpoint] = []
    for kind in CUSTOM_SOURCE_KINDS:
        env_name = CUSTOM_SOURCE_ENV[kind]
        raw = str(source_env.get(env_name) or "").strip()
        if not raw:
            continue
        endpoints.append(
            SourceEndpoint(
                kind=kind,
                env_var=env_name,
                url=raw,
                display=redact_source_url(raw),
            )
        )
    return endpoints


@dataclass(frozen=True)
class DownloadSourceSelection:
    mode: str = "auto"
    custom_kind: str = ""
    custom_url: str = ""

    def normalized(self) -> DownloadSourceSelection:
        mode = str(self.mode or "auto").strip().lower()
        if mode not in SOURCE_MODES:
            mode = "auto"
        kind = str(self.custom_kind or "").strip().lower()
        if kind not in CUSTOM_SOURCE_KINDS:
            kind = "pypi" if mode == "custom" else ""
        url = str(self.custom_url or "").strip()
        if mode == "custom" and url:
            url = validate_custom_source_url(kind, url)
        return replace(self, mode=mode, custom_kind=kind, custom_url=url)

    @property
    def script_mirror_mode(self) -> str:
        mode = str(self.mode or "auto").strip().lower()
        return mode if mode in MIRROR_MODES else "auto"

    def env_overrides(self) -> dict[str, str]:
        selection = self.normalized()
        if (
            selection.mode == "custom"
            and selection.custom_kind
            and selection.custom_url
        ):
            return {CUSTOM_SOURCE_ENV[selection.custom_kind]: selection.custom_url}
        return {}

    def selected_display(self, env: dict[str, str] | None = None) -> str:
        selection = self.normalized() if self.mode == "custom" else self
        mode = str(selection.mode or "auto").strip().lower()
        if mode == "custom":
            if selection.custom_kind and selection.custom_url:
                return (
                    f"{CUSTOM_SOURCE_LABELS[selection.custom_kind]}："
                    f"{redact_source_url(selection.custom_url)}"
                )
            endpoints = existing_custom_sources(env)
            if endpoints:
                summary = "；".join(f"{item.env_var}={item.display}" for item in endpoints)
                return f"自定义源（沿用现有设置）：{summary}"
            return "自定义源（未配置）"
        return _MIRROR_LABELS_SHORT.get(mode, "自动选择")


def select_pypi_indexes(
    selection: DownloadSourceSelection | None = None,
    *,
    env: dict[str, str] | None = None,
    probe_fn: Any | None = None,
) -> list[str]:
    """Return an ordered PyPI index chain consistent with project source settings."""
    source_env = os.environ if env is None else env
    override = str(source_env.get("OPENVTS_PIP_INDEX") or "").strip()
    if override:
        return [validate_custom_source_url("pypi", override)]
    if selection is None:
        mode = normalize_mirror_mode(source_env.get("OPENVTS_MIRROR_MODE"))
        selection = DownloadSourceSelection(mode=mode)
    else:
        selection = selection.normalized()
    if selection.mode == "custom" and selection.custom_kind == "pypi" and selection.custom_url:
        return [selection.custom_url]
    mode = selection.script_mirror_mode
    official = [OFFICIAL_PYPI_INDEX]
    cn = list(CN_PYPI_MIRRORS)
    if mode == "cn":
        ordered = cn + official
    elif mode == "global":
        ordered = official + cn
    else:
        official_ok = True
        if probe_fn is not None:
            try:
                official_ok = bool(probe_fn(OFFICIAL_PYPI_INDEX))
            except Exception:
                official_ok = False
        ordered = (official + cn) if official_ok else (cn + official)
    deduped: list[str] = []
    for url in ordered:
        if url not in deduped:
            deduped.append(url)
    return deduped


def read_saved_source_selection(
    data_root: str | Path,
    env: dict[str, str] | None = None,
) -> DownloadSourceSelection:
    mode = read_saved_mirror_mode(data_root, env)
    saved_custom_kind = ""
    saved_custom_url = ""
    try:
        raw = json.loads(source_prefs_path(data_root).read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            saved_custom_kind = str(raw.get("custom_kind") or "").strip().lower()
            saved_custom_url = str(raw.get("custom_url") or "").strip()
            saved_mode = str(raw.get("mode") or "").strip().lower()
            if saved_mode in SOURCE_MODES:
                mode = saved_mode if saved_mode != "custom" or saved_custom_url else mode
    except (OSError, ValueError):
        pass
    if saved_custom_kind not in CUSTOM_SOURCE_KINDS:
        saved_custom_kind = ""
    if saved_custom_kind and saved_custom_url:
        try:
            saved_custom_url = validate_custom_source_url(saved_custom_kind, saved_custom_url)
        except ValueError:
            saved_custom_kind = ""
            saved_custom_url = ""
            if mode == "custom":
                mode = read_saved_mirror_mode(data_root, env)
    return DownloadSourceSelection(
        mode=mode,
        custom_kind=saved_custom_kind,
        custom_url=saved_custom_url,
    )


def save_source_selection(data_root: str | Path, selection: DownloadSourceSelection) -> None:
    normalized = selection.normalized()
    if normalized.mode in MIRROR_MODES:
        save_saved_mirror_mode(data_root, normalized.mode)
    payload = {
        "schema": 1,
        "mode": normalized.mode,
        "custom_kind": normalized.custom_kind if normalized.mode == "custom" else "",
        "custom_url": normalized.custom_url if normalized.mode == "custom" else "",
    }
    try:
        _atomic_write_json(source_prefs_path(data_root), payload)
    except OSError:
        return


@dataclass(frozen=True)
class InstallProgressSnapshot:
    stage: str = ""
    stage_percent: int | None = None
    package_downloaded_bytes: int | None = None
    package_total_bytes: int | None = None
    current_file: str = ""
    file_downloaded_bytes: int | None = None
    file_total_bytes: int | None = None
    file_percent: int | None = None
    speed_bps: int | None = None
    selected_source: str = ""
    actual_source: str = ""
    probing_done: int | None = None
    probing_total: int | None = None
    probing_detail: str = ""
    busy: bool = False


def format_bytes_amount(value: int | float | None) -> str:
    if value is None:
        return "未知"
    amount = max(0.0, float(value))
    if amount >= 1024 ** 3:
        return f"{amount / (1024 ** 3):.2f} GB"
    if amount >= 1024 ** 2:
        return f"{amount / (1024 ** 2):.1f} MB"
    if amount >= 1024:
        return f"{amount / 1024:.0f} KB"
    return f"{int(round(amount))} B"


def format_speed_amount(speed_bps: int | float | None) -> str:
    if speed_bps is None or float(speed_bps) <= 0:
        return ""
    speed = float(speed_bps)
    if speed >= 1024 ** 2:
        return f"{speed / (1024 ** 2):.1f} MB/s"
    if speed >= 1024:
        return f"{speed / 1024:.0f} KB/s"
    return f"{int(round(speed))} B/s"


def format_probe_source_message(
    done: int,
    total: int,
    display_name: str,
    bytes_per_sec: float | int | None = None,
    *,
    reachable: bool = True,
) -> str:
    """Build the user-facing per-source speedtest progress line (never exposes secrets)."""
    name = redact_source_url(str(display_name or "下载源"))
    count = f"{max(0, int(done))}/{max(0, int(total))}"
    speed = format_speed_amount(bytes_per_sec) if reachable else ""
    if reachable and speed:
        return f"正在测速（{count}）：{name} {speed}"
    if reachable:
        return f"正在测速（{count}）：{name}"
    return f"正在测速（{count}）：{name} 无响应"


def format_probe_best_message(
    display_name: str,
    bytes_per_sec: float | int | None = None,
) -> str:
    """Build the plain-Chinese summary shown once the fastest source is chosen."""
    name = redact_source_url(str(display_name or "下载源"))
    speed = format_speed_amount(bytes_per_sec)
    if speed:
        return f"已选最快源：{name}（约 {speed}），开始下载…"
    return f"已选最快源：{name}，开始下载…"


def sanitize_file_label(name: str | None) -> str:
    raw = str(name or "").strip().strip('"').strip("'")
    raw = Path(raw).name if raw else ""
    raw = re.sub(r"[\x00-\x1f\x7f]", "", raw)
    return raw[:120]


def parse_download_progress_fields(line: str) -> dict[str, Any] | None:
    stripped = str(line or "").strip()
    if not stripped.startswith("[DL]"):
        return None
    body = stripped.removeprefix("[DL]").strip()
    fields = dict(_DL_KV_RE.findall(body))
    filename = sanitize_file_label(fields.get("file", ""))
    if not filename or "received" not in fields:
        return None
    try:
        received = max(0, int(fields["received"]))
        total = max(0, int(fields.get("total", "0")))
        speed_bps = max(0, int(fields.get("speed_bps", "0")))
        pct_raw = fields.get("pct")
        pct_val = int(pct_raw) if pct_raw is not None else None
    except ValueError:
        return None
    return {
        "file": filename,
        "received": received,
        "total": total,
        "speed_bps": speed_bps,
        "pct": pct_val,
    }


def parse_package_progress_fields(line: str) -> dict[str, int] | None:
    stripped = str(line or "").strip()
    if not stripped.startswith("[PKG]"):
        return None
    fields = dict(_DL_KV_RE.findall(stripped.removeprefix("[PKG]").strip()))
    try:
        total = max(0, int(fields.get("total", "0")))
        received = max(0, int(fields.get("received", "0")))
    except ValueError:
        return None
    return {"received": received, "total": total}


GPT_SOVITS_SOURCE_ENV_VARS: tuple[str, ...] = (
    "OPENVTS_GPT_SOVITS_MODEL_DIR",
    "OPENVTS_GPT_SOVITS_OFFLINE_DIR",
    "OPENVTS_GPT_SOVITS_CODE_DIR",
    "OPENVTS_GPT_SOVITS_PYTHON_EXE",
    "OPENVTS_GPT_SOVITS_PYDEPS_DIR",
    "OPENVTS_GPT_SOVITS_GPU_BACKEND",
    "OPENVTS_GPT_SOVITS_MIRROR_MODE",
    "OPENVTS_GPT_SOVITS_BASE_URL",
    "OPENVTS_GPT_SOVITS_HF_BASE_URL",
    "OPENVTS_GPT_SOVITS_HF_MIRROR_URL",
    "OPENVTS_GPT_SOVITS_REPO_ID",
    "OPENVTS_GPT_SOVITS_REVISION",
    "OPENVTS_GPT_SOVITS_CODE_REPO",
    "OPENVTS_GPT_SOVITS_CODE_ARCHIVE_URL",
    "OPENVTS_GPT_SOVITS_CODE_ARCHIVE_SHA256",
    "OPENVTS_GPT_SOVITS_CODE_COMMIT",
    "OPENVTS_GPT_SOVITS_TORCH_INDEX",
    "OPENVTS_GPT_SOVITS_ALLOW_HTTP",
    "OPENVTS_ROCM_INDEX",
)

_GPT_SOVITS_AUDIO_CONFIG_ENV_MAP: tuple[tuple[str, str], ...] = (
    ("tts_gpt_sovits_model_dir", "OPENVTS_GPT_SOVITS_MODEL_DIR"),
    ("tts_gpt_sovits_offline_dir", "OPENVTS_GPT_SOVITS_OFFLINE_DIR"),
    ("tts_gpt_sovits_code_dir", "OPENVTS_GPT_SOVITS_CODE_DIR"),
    ("tts_gpt_sovits_python_exe", "OPENVTS_GPT_SOVITS_PYTHON_EXE"),
    ("tts_gpt_sovits_pydeps_dir", "OPENVTS_GPT_SOVITS_PYDEPS_DIR"),
    ("tts_gpt_sovits_gpu_backend", "OPENVTS_GPT_SOVITS_GPU_BACKEND"),
)


def resolve_gpt_sovits_source_env(
    audio_config: Any | None = None,
    *,
    env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Return GPT-SoVITS installer environment overrides from AudioConfig and env."""
    source_env = os.environ if env is None else env
    out: dict[str, str] = {}
    for env_name in GPT_SOVITS_SOURCE_ENV_VARS:
        raw = str(source_env.get(env_name) or "").strip()
        if raw:
            out[env_name] = raw
    if audio_config is not None:
        for attr, env_name in _GPT_SOVITS_AUDIO_CONFIG_ENV_MAP:
            val = str(getattr(audio_config, attr, "") or "").strip()
            if val:
                out[env_name] = val
    return out


__all__ = [
    "CN_PYPI_MIRRORS",
    "CUSTOM_SOURCE_ENV",
    "CUSTOM_SOURCE_KINDS",
    "CUSTOM_SOURCE_LABELS",
    "DownloadSourceSelection",
    "GPT_SOVITS_SOURCE_ENV_VARS",
    "InstallProgressSnapshot",
    "MIRROR_LABELS",
    "MIRROR_MODES",
    "OFFICIAL_PYPI_INDEX",
    "PROBING_ALL_FAILED_ZH",
    "PROBING_STAGE_TITLE_ZH",
    "SOURCE_MODES",
    "STAGE_PROBING",
    "SourceEndpoint",
    "derive_data_root",
    "existing_custom_sources",
    "extract_redacted_sources",
    "format_bytes_amount",
    "format_probe_best_message",
    "format_probe_source_message",
    "format_speed_amount",
    "friendly_source_display_name",
    "install_http_log_redaction_filter",
    "launcher_prefs_path",
    "normalize_mirror_mode",
    "parse_download_progress_fields",
    "parse_package_progress_fields",
    "read_saved_mirror_mode",
    "read_saved_source_selection",
    "redact_source_url",
    "resolve_gpt_sovits_source_env",
    "sanitize_file_label",
    "save_saved_mirror_mode",
    "save_source_selection",
    "select_pypi_indexes",
    "source_prefs_path",
    "validate_custom_source_url",
]

