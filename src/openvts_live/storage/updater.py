"""Application update checker and installer downloader with mirror fallback.

The module is intentionally stdlib-only so the portable launcher can use it even before
runtime dependencies have been installed.

Security invariants:

* Every update / mirror URL must use https:// and must not contain whitespace,
  control characters, "=" or embedded userinfo.
* Hostnames are resolved and checked against SSRF targets (loopback, private,
  link-local, unspecified, multicast and reserved addresses) for both the initial
  request and every redirect.
* TLS certificate verification is never disabled.
* Optional SHA-256 verification rejects tampered downloads.
* Secrets (env vars, URL userinfo and token-like query parameters) are redacted
  from logs, errors and JSON reports.
"""

from __future__ import annotations

import contextlib
import hashlib
import ipaddress
import json
import os
import re
import socket
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

APP_NAME = "NakaLive"
DEFAULT_REPO = "OpenVTS-Live/OpenVTS-Live"
DEFAULT_RELEASES_API_URL = f"https://api.github.com/repos/{DEFAULT_REPO}/releases/latest"
DEFAULT_MANIFEST_URL = (
    f"https://github.com/{DEFAULT_REPO}/releases/latest/download/release_manifest.json"
)

CN_GITHUB_MIRROR_PREFIXES: tuple[str, ...] = ("https://gh-proxy.com/",)
GITHUB_HOSTS = {
    "github.com",
    "raw.githubusercontent.com",
    "codeload.github.com",
    "objects.githubusercontent.com",
    "gist.githubusercontent.com",
}
MIRROR_MODES: tuple[str, ...] = ("auto", "cn", "global")
MIRROR_MODE_ENV = "OPENVTS_MIRROR_MODE"
GITHUB_MIRROR_ENV = "OPENVTS_GITHUB_MIRROR"
UPDATE_URL_ENV = "OPENVTS_UPDATE_URL"

USER_AGENT = "NakaLive-Updater/0.1"
MAX_JSON_BYTES = 2 * 1024 * 1024
MAX_UPDATE_BYTES = 2 * 1024 * 1024 * 1024
DOWNLOAD_CHUNK_BYTES = 256 * 1024

_SHA256_RE = re.compile(r"^(?:sha256:)?([0-9a-fA-F]{64})$")
_UNSAFE_URL_RE = re.compile(r"[\s\x00-\x1f\x7f]")
_MIRROR_UNSAFE_URL_RE = re.compile(r"[=\s\x00-\x1f\x7f]")
_URL_USERINFO_RE = re.compile(r"(?i)(https?://)[^/?#@\s]+@")
_QUERY_SECRET_RE = re.compile(
    r"(?i)([?&](?:key|api_key|apikey|token|access_token|auth|secret|sig|signature|"
    r"sessdata|password)=)[^&#\s]+"
)
_SENSITIVE_KEY_RE = re.compile(
    r"(?i)(api[_-]?key|apikey|(?:^|_)key(?:$|_)|token|secret|password|passwd|cookie|auth|credential)"
)
_REDACT_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"(?i)(https?://)[^/?#@\s]+@", r"\1***@"),
    (r"(?i)(Bearer\s+)[A-Za-z0-9._~+/\-=]{6,}", r"\1***"),
    (r"sk-[A-Za-z0-9_\-]{6,}", "***"),
    (
        r"(?i)((?:api[_-]?key|apikey|token|secret|password|passwd|authorization|cookie)"
        r"\s*[:=]\s*)([\"'])(.*?)\2",
        r"\1\2***\2",
    ),
    (
        r"(?i)((?:api[_-]?key|apikey|token|secret|password|passwd|authorization|cookie)"
        r"\s*[:=]\s*)([^\s\"',;}{&]+)",
        r"\1***",
    ),
)
_NON_SECRET_VALUES = {"true", "false", "none", "null", "~", "yes", "no", "[]", "{}"}


class UpdateError(RuntimeError):
    """Raised for expected update failures."""


class UpdateSecurityError(UpdateError):
    """Raised when a URL or redirect violates the HTTPS / SSRF policy."""


class UpdateNetworkError(UpdateError):
    """Raised when the update service cannot be reached or answers unexpectedly."""

    def __init__(self, message: str = "", *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class UpdateChecksumError(UpdateError):
    """Raised when a downloaded update package fails SHA-256 verification."""


class UpdateCancelled(UpdateError):
    """Raised when the caller cancels an in-flight update download."""


@dataclass(frozen=True)
class ReleaseAsset:
    """One downloadable release asset."""

    name: str
    url: str
    size: int | None = None
    sha256: str | None = None
    kind: str = "asset"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "url": redact_url(self.url),
            "size": self.size,
            "sha256": self.sha256,
            "kind": self.kind,
        }


@dataclass(frozen=True)
class ReleaseInfo:
    """Normalized release metadata parsed from a GitHub API payload or release manifest."""

    version: str
    notes: str = ""
    html_url: str = ""
    published_at: str = ""
    assets: tuple[ReleaseAsset, ...] = field(default_factory=tuple)
    source_url: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "notes": self.notes,
            "html_url": self.html_url,
            "published_at": self.published_at,
            "assets": [asset.to_dict() for asset in self.assets],
            "source_url": redact_url(self.source_url),
        }


# ---------------------------------------------------------------------------
# Version comparison
# ---------------------------------------------------------------------------


def _parse_version_parts(value: str) -> tuple[tuple[int, ...], tuple[str, ...]]:
    text = str(value or "").strip()
    match = re.search(r"(\d+(?:\.\d+)*)(?:-([0-9A-Za-z.-]+))?", text)
    if not match:
        raise ValueError(f"无法识别的版本号：{value!r}")
    core = tuple(int(part) for part in match.group(1).split("."))
    prerelease = tuple(part for part in (match.group(2) or "").split(".") if part)
    return core, prerelease


def compare_versions(left: str, right: str) -> int:
    """Compare two version strings; returns -1, 0 or 1."""
    left_core, left_pre = _parse_version_parts(left)
    right_core, right_pre = _parse_version_parts(right)
    width = max(len(left_core), len(right_core))
    left_padded = left_core + (0,) * (width - len(left_core))
    right_padded = right_core + (0,) * (width - len(right_core))
    if left_padded != right_padded:
        return -1 if left_padded < right_padded else 1
    if left_pre == right_pre:
        return 0
    if not left_pre:
        return 1
    if not right_pre:
        return -1
    for left_part, right_part in zip(left_pre, right_pre, strict=False):
        if left_part == right_part:
            continue
        left_is_num = left_part.isdigit()
        right_is_num = right_part.isdigit()
        if left_is_num and right_is_num:
            return -1 if int(left_part) < int(right_part) else 1
        if left_is_num != right_is_num:
            return -1 if left_is_num else 1
        return -1 if left_part < right_part else 1
    return -1 if len(left_pre) < len(right_pre) else 1


def is_newer_version(candidate: str, current: str) -> bool:
    """Return True when candidate is strictly newer than current."""
    return compare_versions(candidate, current) > 0


def normalize_version(value: str) -> str:
    """Normalize a release tag/version (strip a leading v)."""
    text = str(value or "").strip()
    if len(text) > 1 and text[0] in {"v", "V"} and text[1].isdigit():
        return text[1:]
    return text


# ---------------------------------------------------------------------------
# Mirror selection & HTTPS / SSRF URL guards
# ---------------------------------------------------------------------------


def normalize_mirror_mode(mode: str | None = None) -> str:
    """Normalize OPENVTS_MIRROR_MODE / CLI mirror selection to auto|cn|global."""
    if mode is not None and str(mode).strip():
        value = str(mode)
    else:
        value = os.environ.get(MIRROR_MODE_ENV) or "auto"
    normalized = str(value).strip().lower()
    return normalized if normalized in MIRROR_MODES else "auto"


def _dedupe(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def normalize_github_mirror_prefix(prefix: str) -> str:
    """Validate and normalize a GitHub mirror prefix (HTTPS-only, no "=" / userinfo)."""
    value = str(prefix).strip()
    if not value:
        return ""
    if "://" not in value:
        value = "https://" + value
    if _MIRROR_UNSAFE_URL_RE.search(value):
        raise UpdateSecurityError("GitHub 镜像地址不能包含 '='、空白或控制字符。")
    parts = urllib.parse.urlsplit(value)
    if parts.scheme.lower() != "https" or not parts.netloc or not parts.hostname:
        raise UpdateSecurityError(f"GitHub 镜像地址必须使用 https://：{redact_url(value)}")
    if parts.username is not None or parts.password is not None:
        raise UpdateSecurityError("GitHub 镜像地址不能包含用户名或密码。")
    if not value.endswith("/"):
        value += "/"
    return value


def github_mirror_prefixes(explicit_mirror: str | None = None) -> list[str]:
    """Return the effective GitHub mirror prefix chain."""
    explicit = explicit_mirror if explicit_mirror is not None else os.environ.get(GITHUB_MIRROR_ENV)
    if explicit and str(explicit).strip():
        normalized = normalize_github_mirror_prefix(str(explicit))
        return [normalized] if normalized else []
    return [normalize_github_mirror_prefix(prefix) for prefix in CN_GITHUB_MIRROR_PREFIXES]


def is_blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True for addresses that must never be contacted (SSRF guard)."""
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return is_blocked_ip(ip.ipv4_mapped)
        if ip.sixtofour is not None:
            return is_blocked_ip(ip.sixtofour) or not ip.is_global
        if ip.teredo is not None:
            server, client = ip.teredo
            return is_blocked_ip(server) or is_blocked_ip(client) or not ip.is_global
    return not ip.is_global


def resolve_host_ips(hostname: str, port: int = 443) -> list[str]:
    """Resolve a hostname to all unique IP addresses (injectable for tests)."""
    infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    ips: list[str] = []
    for info in infos:
        address = str(info[4][0])
        if address not in ips:
            ips.append(address)
    return ips


def validate_https_url(url: str, *, label: str = "下载地址") -> str:
    """Syntactically validate an HTTPS-only URL and reject unsafe characters / userinfo."""
    text = str(url).strip()
    if not text:
        raise UpdateSecurityError(f"{label} 不能为空。")
    if _UNSAFE_URL_RE.search(text):
        raise UpdateSecurityError(
            f"{label} 必须是有效的 https:// 地址（不能包含空白或控制字符）。"
        )
    parts = urllib.parse.urlsplit(text)
    if parts.scheme.lower() != "https" or not parts.netloc or not parts.hostname:
        raise UpdateSecurityError(f"{label} 必须使用 https:// 地址：{redact_url(text)}")
    if parts.username is not None or parts.password is not None:
        raise UpdateSecurityError(f"{label} 不能包含用户名或密码。")
    try:
        _ = parts.port
    except ValueError as exc:
        raise UpdateSecurityError(f"{label} 的端口无效：{redact_url(text)}") from exc
    host = parts.hostname.lower().strip("[]").rstrip(".")
    if host == "localhost" or host.endswith(".localhost"):
        raise UpdateSecurityError(f"{label} 不能指向本机或内网地址。")
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None and is_blocked_ip(literal):
        raise UpdateSecurityError(f"{label} 不能指向本机或内网地址。")
    return text


def validate_remote_url(
    url: str,
    *,
    resolver: Callable[[str, int], list[str]] | None = None,
    label: str = "下载地址",
) -> str:
    """Validate URL syntax and ensure every resolved IP is a public address."""
    text = validate_https_url(url, label=label)
    host = (urllib.parse.urlsplit(text).hostname or "").lower().strip("[]")
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        if is_blocked_ip(literal):
            raise UpdateSecurityError(f"{label} 不能指向本机或内网地址。")
        return text
    resolve = resolver or resolve_host_ips
    try:
        addresses = resolve(host, 443)
    except OSError as exc:
        raise UpdateSecurityError(f"无法验证{label}的主机名：{host}") from exc
    if not addresses:
        raise UpdateSecurityError(f"无法验证{label}的主机名：{host}")
    for raw in addresses:
        try:
            ip = ipaddress.ip_address(str(raw))
        except ValueError as exc:
            raise UpdateSecurityError(f"{label} 的主机解析结果无效：{redact_url(text)}") from exc
        if is_blocked_ip(ip):
            raise UpdateSecurityError(f"{label} 不能指向本机或内网地址：{redact_url(text)}")
    return text


def validate_redirect_target(
    current_url: str,
    location: str,
    *,
    resolver: Callable[[str, int], list[str]] | None = None,
) -> str:
    """Resolve and validate a redirect target against the HTTPS / SSRF policy."""
    raw = str(location or "").strip()
    if not raw:
        raise UpdateSecurityError("重定向地址为空。")
    target = urllib.parse.urljoin(str(current_url), raw)
    return validate_remote_url(target, resolver=resolver, label="重定向地址")


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validate every HTTP redirect before urllib follows it."""

    max_repeats = 4
    max_redirections = 5

    def __init__(
        self,
        *,
        resolver: Callable[[str, int], list[str]] | None = None,
    ) -> None:
        super().__init__()
        self._resolver = resolver

    def redirect_request(  # type: ignore[override]
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        validated = validate_redirect_target(req.full_url, newurl, resolver=self._resolver)
        return super().redirect_request(req, fp, code, msg, headers, validated)


def build_opener(
    *,
    resolver: Callable[[str, int], list[str]] | None = None,
) -> urllib.request.OpenerDirector:
    """Build a urllib opener that validates redirects (HTTPS-only, SSRF-safe)."""
    return urllib.request.build_opener(_SafeRedirectHandler(resolver=resolver))


def rewrite_github_url_candidates(
    url: str,
    mode: str | None = None,
    explicit_mirror: str | None = None,
    probe_fn: Callable[[str], bool] | None = None,
) -> list[str]:
    """Return ordered HTTPS candidates for a GitHub URL (official + CN mirror prefixes)."""
    clean_url = validate_https_url(url)
    parsed = urllib.parse.urlsplit(clean_url)
    host = (parsed.hostname or "").lower()
    if host not in GITHUB_HOSTS:
        return [clean_url]
    normalized = normalize_mirror_mode(mode)
    explicit = explicit_mirror if explicit_mirror is not None else os.environ.get(GITHUB_MIRROR_ENV)
    prefixes = github_mirror_prefixes(explicit)
    mirrored = [validate_https_url(prefix + clean_url) for prefix in prefixes]
    if (explicit and str(explicit).strip()) or normalized == "cn":
        ordered = mirrored + [clean_url]
    elif normalized == "global":
        ordered = [clean_url] + mirrored
    elif probe_fn is not None:
        try:
            official_ok = bool(probe_fn(clean_url))
        except Exception:
            official_ok = False
        ordered = ([clean_url] + mirrored) if official_ok else (mirrored + [clean_url])
    else:
        ordered = [clean_url] + mirrored
    return _dedupe(ordered)


def default_update_url_candidates(
    *,
    mode: str | None = None,
    explicit_mirror: str | None = None,
    update_url: str | None = None,
    probe_fn: Callable[[str], bool] | None = None,
) -> list[str]:
    """Build the ordered update metadata source chain (API / manifest / CN mirrors)."""
    explicit_url = update_url if update_url is not None else os.environ.get(UPDATE_URL_ENV)
    if explicit_url and str(explicit_url).strip():
        validated = validate_https_url(str(explicit_url), label="OPENVTS_UPDATE_URL")
        host = (urllib.parse.urlsplit(validated).hostname or "").lower()
        if host in GITHUB_HOSTS:
            return rewrite_github_url_candidates(
                validated,
                mode=mode,
                explicit_mirror=explicit_mirror,
                probe_fn=probe_fn,
            )
        return [validated]

    normalized = normalize_mirror_mode(mode)
    explicit = explicit_mirror if explicit_mirror is not None else os.environ.get(GITHUB_MIRROR_ENV)
    prefixes = github_mirror_prefixes(explicit)
    mirrored_manifest = [validate_https_url(prefix + DEFAULT_MANIFEST_URL) for prefix in prefixes]
    api_url = validate_https_url(DEFAULT_RELEASES_API_URL)
    manifest_url = validate_https_url(DEFAULT_MANIFEST_URL)
    if (explicit and str(explicit).strip()) or normalized == "cn":
        ordered = mirrored_manifest + [manifest_url, api_url]
    elif normalized == "global":
        ordered = [api_url, manifest_url] + mirrored_manifest
    elif probe_fn is not None:
        official_ok = False
        for candidate in (api_url, manifest_url):
            try:
                if probe_fn(candidate):
                    official_ok = True
                    break
            except Exception:
                continue
        ordered = (
            [api_url, manifest_url] + mirrored_manifest
            if official_ok
            else mirrored_manifest + [manifest_url, api_url]
        )
    else:
        ordered = [api_url, manifest_url] + mirrored_manifest
    return _dedupe(ordered)


# ---------------------------------------------------------------------------
# Secret redaction
# ---------------------------------------------------------------------------


def redact_url(url: str) -> str:
    """Strip credentials / secret query parameters from a URL before display."""
    text = str(url or "")
    text = _URL_USERINFO_RE.sub(r"\1***@", text)
    text = _QUERY_SECRET_RE.sub(r"\1***", text)
    return text


def _collect_env_secrets() -> set[str]:
    secrets: set[str] = set()
    for key, value in os.environ.items():
        if not value or len(value) < 4 or value.strip().lower() in _NON_SECRET_VALUES:
            continue
        if _SENSITIVE_KEY_RE.search(key):
            secrets.add(value)
    return secrets


def redact_sensitive_text(text: str, *, extra_secrets: Iterable[str] | None = None) -> str:
    """Redact env secrets, URL userinfo and token-like values from logs / errors."""
    if not text:
        return text
    redacted = str(text)
    secrets = _collect_env_secrets()
    if extra_secrets:
        secrets.update(str(item) for item in extra_secrets if item and len(str(item)) >= 4)
    for secret in sorted(secrets, key=len, reverse=True):
        redacted = redacted.replace(secret, "***")
    for pattern, replacement in _REDACT_PATTERNS:
        redacted = re.sub(pattern, replacement, redacted)
    redacted = redact_url(redacted)
    return redacted


# ---------------------------------------------------------------------------
# Release metadata parsing
# ---------------------------------------------------------------------------


def normalize_sha256(value: Any) -> str | None:
    """Normalize an optional sha256:... digest to lowercase hex, or None."""
    if not value:
        return None
    match = _SHA256_RE.match(str(value).strip())
    if not match:
        return None
    return match.group(1).lower()


def _parse_optional_sha256(value: Any, *, label: str = "校验值") -> str | None:
    """Fail closed when an explicitly declared digest is malformed."""
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    normalized = normalize_sha256(value)
    if normalized is None:
        raise UpdateSecurityError(
            f"{label}格式无效：{redact_sensitive_text(str(value))}"
        )
    return normalized


def _coerce_size(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and value >= 0:
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _asset_from_dict(raw: dict[str, Any], *, kind: str | None = None) -> ReleaseAsset | None:
    url = raw.get("url") or raw.get("browser_download_url") or raw.get("download_url")
    if not isinstance(url, str) or not url.strip():
        return None
    try:
        validated = validate_https_url(url.strip(), label="更新包地址")
    except UpdateSecurityError:
        return None
    name = str(raw.get("name") or raw.get("filename") or "").strip()
    if not name:
        name = Path(urllib.parse.urlsplit(validated).path).name or "update.bin"
    sha256 = _parse_optional_sha256(
        raw.get("sha256") or raw.get("digest") or raw.get("checksum"),
        label="更新包 SHA-256 ",
    )
    resolved_kind = kind or str(raw.get("kind") or "asset")
    return ReleaseAsset(
        name=name,
        url=validated,
        size=_coerce_size(raw.get("size")),
        sha256=sha256,
        kind=resolved_kind,
    )


def _extract_raw_assets(data: dict[str, Any]) -> list[tuple[dict[str, Any], str | None]]:
    collected: list[tuple[dict[str, Any], str | None]] = []
    raw_list = data.get("assets")
    if isinstance(raw_list, list):
        for item in raw_list:
            if isinstance(item, dict):
                collected.append((item, None))
    for key, kind in (
        ("installer", "installer"),
        ("setup", "installer"),
        ("lite_installer", "lite-installer"),
        ("portable", "portable"),
        ("zip", "portable"),
    ):
        entry = data.get(key)
        if isinstance(entry, dict):
            merged = dict(entry)
            if not merged.get("sha256") and isinstance(data.get(f"{key}_sha256"), str):
                merged["sha256"] = data[f"{key}_sha256"]
            collected.append((merged, kind))
        elif isinstance(entry, str) and entry.strip():
            merged = {"url": entry, "name": data.get(f"{key}_name")}
            if isinstance(data.get(f"{key}_sha256"), str):
                merged["sha256"] = data[f"{key}_sha256"]
            if isinstance(data.get(f"{key}_size"), (int, float)):
                merged["size"] = data[f"{key}_size"]
            collected.append((merged, kind))
    downloads = data.get("downloads")
    if isinstance(downloads, list):
        for item in downloads:
            if isinstance(item, dict):
                collected.append((item, None))
    return collected


def parse_release_payload(payload: Any, *, source_url: str = "") -> ReleaseInfo:
    """Parse a GitHub Releases API response or a custom release_manifest.json."""
    if isinstance(payload, list):
        if not payload:
            raise UpdateError("更新信息为空。")
        payload = payload[0]
    if not isinstance(payload, dict):
        raise UpdateError("更新信息格式无效。")
    data = payload
    if isinstance(data.get("release"), dict):
        data = data["release"]

    version_raw = (
        data.get("version")
        or data.get("latest_version")
        or data.get("tag_name")
        or data.get("name")
    )
    if not isinstance(version_raw, str) or not version_raw.strip():
        raise UpdateError("更新信息缺少版本号。")
    version = normalize_version(version_raw)
    try:
        _parse_version_parts(version)
    except ValueError as exc:
        raise UpdateError(f"更新信息中的版本号无效：{version_raw}") from exc

    notes_raw = (
        data.get("notes")
        or data.get("body")
        or data.get("release_notes")
        or data.get("changelog")
        or ""
    )
    notes = str(notes_raw)
    html_raw = str(data.get("html_url") or data.get("release_url") or "").strip()
    html_url = ""
    if html_raw:
        try:
            html_url = validate_https_url(html_raw, label="发布页面地址")
        except UpdateSecurityError:
            html_url = ""
    published_at = str(data.get("published_at") or data.get("published") or "")

    assets: list[ReleaseAsset] = []
    seen_urls: set[str] = set()
    for raw, kind in _extract_raw_assets(data):
        asset = _asset_from_dict(raw, kind=kind)
        if asset is None or asset.url in seen_urls:
            continue
        seen_urls.add(asset.url)
        assets.append(asset)

    return ReleaseInfo(
        version=version,
        notes=notes,
        html_url=html_url,
        published_at=published_at,
        assets=tuple(assets),
        source_url=source_url,
    )


def _is_lite_asset(asset: ReleaseAsset) -> bool:
    name = asset.name.lower()
    return "lite" in name or asset.kind.lower() == "lite-installer"


def _asset_score(
    asset: ReleaseAsset,
    *,
    kind: str | None = None,
    name_hint: str | None = None,
    prefer_lite: bool | None = None,
) -> int:
    name = asset.name.lower()
    if name.endswith((".json", ".sha256", ".sig", ".blockmap", ".txt", ".asc")):
        return 0
    if name.endswith(".exe") and ("setup" in name or "installer" in name):
        score = 100
    elif name.endswith(".exe"):
        score = 70
    elif name.endswith(".msi"):
        score = 60
    elif name.endswith(".zip") and "portable" in name:
        score = 55
    elif name.endswith(".zip"):
        score = 45
    else:
        score = 10
    is_lite = _is_lite_asset(asset)
    if prefer_lite is False:
        # Explicit legacy opt-in to prefer Full offline installers.
        score += -30 if is_lite else 30
    else:
        # Default (and Lite installations) prefer Lite online installers when both exist.
        score += 30 if is_lite else -30
    if kind and asset.kind == kind:
        score += 20
    if name_hint and name_hint.lower() in name:
        score += 5
    return score


def select_update_asset(
    assets: Iterable[ReleaseAsset],
    *,
    kind: str | None = None,
    name_hint: str | None = None,
    prefer_lite: bool | None = None,
) -> ReleaseAsset | None:
    """Select the best Windows installer / portable asset from a release."""
    best: ReleaseAsset | None = None
    best_score = 0
    for asset in assets:
        score = _asset_score(asset, kind=kind, name_hint=name_hint, prefer_lite=prefer_lite)
        if score > best_score:
            best = asset
            best_score = score
    return best


# ---------------------------------------------------------------------------
# Network fetch & update check
# ---------------------------------------------------------------------------


def fetch_json(
    url: str,
    *,
    timeout: float = 10.0,
    resolver: Callable[[str, int], list[str]] | None = None,
    opener: urllib.request.OpenerDirector | None = None,
    max_bytes: int = MAX_JSON_BYTES,
) -> Any:
    """Fetch and parse JSON from an HTTPS URL with SSRF-safe redirect handling."""
    validated = validate_remote_url(url, resolver=resolver, label="更新检查地址")
    active_opener = opener or build_opener(resolver=resolver)
    request = urllib.request.Request(
        validated,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/vnd.github+json, application/json",
        },
        method="GET",
    )
    try:
        with active_opener.open(request, timeout=timeout) as response:
            status = int(getattr(response, "status", 200) or 200)
            if status != 200:
                raise UpdateNetworkError(f"更新服务返回异常状态（HTTP {status}）。")
            data = response.read(max_bytes + 1)
    except UpdateError:
        raise
    except urllib.error.HTTPError as exc:
        raise UpdateNetworkError(
            f"更新服务返回错误（HTTP {exc.code}）：{redact_url(validated)}",
            status_code=int(exc.code),
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise UpdateNetworkError(f"无法连接更新服务：{redact_sensitive_text(str(reason))}") from exc
    if len(data) > max_bytes:
        raise UpdateError("更新信息内容过大，已拒绝处理。")
    try:
        return json.loads(data.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise UpdateError("更新服务返回的内容无法解析。") from exc


def check_for_update(
    current_version: str,
    *,
    mode: str | None = None,
    explicit_mirror: str | None = None,
    update_url: str | None = None,
    prefer_lite: bool | None = None,
    probe_fn: Callable[[str], bool] | None = None,
    fetch_json_fn: Callable[[str], Any] | None = None,
    timeout: float = 10.0,
    resolver: Callable[[str, int], list[str]] | None = None,
) -> dict[str, Any]:
    """Check whether a newer release exists; never raises on network/offline failures."""
    current = normalize_version(str(current_version or "").strip()) or "0.0.0"
    base: dict[str, Any] = {
        "status": "error",
        "update_available": False,
        "current_version": current,
        "latest_version": None,
        "notes": "",
        "html_url": "",
        "published_at": "",
        "assets": [],
        "asset": None,
        "source_url": "",
        "mirror_mode": normalize_mirror_mode(mode),
        "message": "",
        "errors": [],
        "http_statuses": [],
    }
    try:
        candidates = default_update_url_candidates(
            mode=mode,
            explicit_mirror=explicit_mirror,
            update_url=update_url,
            probe_fn=probe_fn,
        )
    except Exception as exc:
        base["message"] = f"更新配置无效：{redact_sensitive_text(str(exc))}"
        base["errors"] = [redact_sensitive_text(str(exc))]
        return base

    errors: list[str] = []
    transport_failures = 0
    http_statuses: list[int] = []
    for candidate in candidates:
        try:
            payload = (
                fetch_json_fn(candidate)
                if fetch_json_fn is not None
                else fetch_json(candidate, timeout=timeout, resolver=resolver)
            )
            info = parse_release_payload(payload, source_url=candidate)
            try:
                available = compare_versions(info.version, current) > 0
            except ValueError:
                available = False
            selected = select_update_asset(info.assets, prefer_lite=prefer_lite)
            base.update(
                {
                    "status": "update_available" if available else "up_to_date",
                    "update_available": available,
                    "latest_version": info.version,
                    "notes": info.notes,
                    "html_url": info.html_url,
                    "published_at": info.published_at,
                    "assets": [asset.to_dict() for asset in info.assets],
                    "asset": selected.to_dict() if selected is not None else None,
                    "source_url": redact_url(candidate),
                    "message": (
                        f"发现新版本 {info.version}" if available else "当前已是最新版本"
                    ),
                    "errors": errors,
                }
            )
            return base
        except UpdateNetworkError as exc:
            status_code = getattr(exc, "status_code", None)
            if status_code is None:
                transport_failures += 1
            else:
                http_statuses.append(int(status_code))
            errors.append(redact_sensitive_text(str(exc)))
        except Exception as exc:
            errors.append(redact_sensitive_text(str(exc)))

    not_found_failures = sum(1 for code in http_statuses if code == 404)
    rate_limit_failures = sum(1 for code in http_statuses if code in {403, 429})
    if errors and not_found_failures > 0 and transport_failures == 0:
        base["status"] = "unavailable"
        base["message"] = "当前暂未发布公开的更新版本。"
    elif (
        errors
        and transport_failures == 0
        and http_statuses
        and rate_limit_failures == len(http_statuses)
    ):
        base["status"] = "rate_limited"
        base["message"] = "更新服务请求过于频繁，请稍后再试。"
    elif errors and transport_failures == len(errors):
        base["status"] = "offline"
        base["message"] = "暂时无法连接更新服务，请检查网络后再试。"
    else:
        base["status"] = "error"
        base["message"] = f"暂时无法检查更新：{errors[0] if errors else '未知错误'}"
    base["http_statuses"] = http_statuses
    base["errors"] = errors
    return base


# ---------------------------------------------------------------------------
# Checksum & download
# ---------------------------------------------------------------------------


def compute_sha256(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Compute the lowercase hex SHA-256 of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: str | Path, expected_sha256: str) -> str:
    """Verify a file against an expected SHA-256 digest; raise on mismatch."""
    expected = normalize_sha256(expected_sha256)
    if expected is None:
        raise UpdateSecurityError("SHA-256 校验值格式无效。")
    actual = compute_sha256(path)
    if actual != expected:
        raise UpdateChecksumError(
            f"更新包校验失败（期望 {expected[:12]}…，实际 {actual[:12]}…），已拒绝安装。"
        )
    return actual


def _coerce_asset(asset: ReleaseAsset | dict[str, Any] | str) -> ReleaseAsset:
    if isinstance(asset, ReleaseAsset):
        return asset
    if isinstance(asset, str):
        validated = validate_https_url(asset, label="更新包地址")
        name = Path(urllib.parse.urlsplit(validated).path).name or "update.bin"
        return ReleaseAsset(name=name, url=validated)
    if isinstance(asset, dict):
        url = asset.get("url") or asset.get("browser_download_url") or asset.get("download_url")
        if not isinstance(url, str) or not url.strip():
            raise UpdateError("更新包信息缺少下载地址。")
        validated = validate_https_url(url.strip(), label="更新包地址")
        name = str(asset.get("name") or asset.get("filename") or "").strip()
        if not name:
            name = Path(urllib.parse.urlsplit(validated).path).name or "update.bin"
        return ReleaseAsset(
            name=name,
            url=validated,
            size=_coerce_size(asset.get("size")),
            sha256=_parse_optional_sha256(
                asset.get("sha256") or asset.get("digest") or asset.get("checksum"),
                label="更新包 SHA-256 ",
            ),
            kind=str(asset.get("kind") or "asset"),
        )
    raise UpdateError("不支持的更新包描述。")


def _safe_filename(name: str) -> str:
    cleaned = Path(str(name or "")).name
    cleaned = re.sub(r"[^0-9A-Za-z._\-\u4e00-\u9fff ]+", "_", cleaned).strip(" .")
    return cleaned or "update.bin"


def _unlink_quietly(path: Path) -> None:
    with contextlib.suppress(OSError):
        if path.exists():
            path.unlink()


def download_update(
    asset: ReleaseAsset | dict[str, Any] | str,
    destination_dir: str | Path,
    *,
    filename: str | None = None,
    expected_sha256: str | None = None,
    mode: str | None = None,
    explicit_mirror: str | None = None,
    probe_fn: Callable[[str], bool] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    timeout: float = 60.0,
    cancel_event: threading.Event | None = None,
    resolver: Callable[[str, int], list[str]] | None = None,
    opener: urllib.request.OpenerDirector | None = None,
    urlopen_fn: Callable[[str, float], Any] | None = None,
    max_bytes: int = MAX_UPDATE_BYTES,
) -> dict[str, Any]:
    """Download an update package under the shared storage operation lock."""
    from openvts_live.storage.storage_policy import (
        StorageError,
        acquire_operation_lock,
        release_operation_lock,
    )

    dest_path = Path(destination_dir)
    lock_root = dest_path
    if dest_path.name.lower() == "updates" and dest_path.parent.name.lower() == "runtime":
        lock_root = dest_path.parent.parent
    elif dest_path.parent != dest_path:
        env_root = os.environ.get("OPENVTS_APP_ROOT", "").strip()
        lock_root = Path(env_root) / "data" if env_root else dest_path.parent
    token: str | None = None
    try:
        token = acquire_operation_lock(lock_root, "update_download")
    except StorageError as exc:
        raise UpdateError(str(exc)) from exc
    try:
        return _download_update_impl(
            asset,
            destination_dir,
            filename=filename,
            expected_sha256=expected_sha256,
            mode=mode,
            explicit_mirror=explicit_mirror,
            probe_fn=probe_fn,
            progress_callback=progress_callback,
            timeout=timeout,
            cancel_event=cancel_event,
            resolver=resolver,
            opener=opener,
            urlopen_fn=urlopen_fn,
            max_bytes=max_bytes,
        )
    finally:
        if token is not None:
            release_operation_lock(lock_root, token)


def _download_update_impl(
    asset: ReleaseAsset | dict[str, Any] | str,
    destination_dir: str | Path,
    *,
    filename: str | None = None,
    expected_sha256: str | None = None,
    mode: str | None = None,
    explicit_mirror: str | None = None,
    probe_fn: Callable[[str], bool] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    timeout: float = 60.0,
    cancel_event: threading.Event | None = None,
    resolver: Callable[[str, int], list[str]] | None = None,
    opener: urllib.request.OpenerDirector | None = None,
    urlopen_fn: Callable[[str, float], Any] | None = None,
    max_bytes: int = MAX_UPDATE_BYTES,
) -> dict[str, Any]:
    """Download an update package through the mirror chain with optional SHA-256 checks."""
    resolved_asset = _coerce_asset(asset)
    dest_dir = Path(destination_dir)
    from openvts_live.storage.storage_policy import StorageError, ensure_storage_ready

    try:
        ensure_storage_ready(
            dest_dir,
            int(resolved_asset.size or 0),
            purpose="下载更新包",
            reserve_bytes=16 * 1024 * 1024,
        )
    except StorageError as exc:
        raise UpdateError(str(exc)) from exc
    dest_dir.mkdir(parents=True, exist_ok=True)
    final_name = _safe_filename(filename or resolved_asset.name)
    expected = normalize_sha256(expected_sha256 or resolved_asset.sha256)
    if expected_sha256 and expected is None:
        raise UpdateSecurityError("SHA-256 校验值格式无效。")

    candidates = rewrite_github_url_candidates(
        resolved_asset.url,
        mode=mode,
        explicit_mirror=explicit_mirror,
        probe_fn=probe_fn,
    )
    errors: list[str] = []
    checksum_error: UpdateChecksumError | None = None
    active_opener = opener or build_opener(resolver=resolver)

    for candidate in candidates:
        if cancel_event is not None and cancel_event.is_set():
            raise UpdateCancelled("已取消下载更新包。")
        temp_path = dest_dir / f".{final_name}.{os.getpid()}.{threading.get_ident()}.part"
        try:
            validated = validate_remote_url(candidate, resolver=resolver, label="更新包地址")
            if urlopen_fn is not None:
                response = urlopen_fn(validated, timeout)
            else:
                request = urllib.request.Request(
                    validated,
                    headers={"User-Agent": USER_AGENT, "Accept": "application/octet-stream"},
                    method="GET",
                )
                response = active_opener.open(request, timeout=timeout)
            done = 0
            hasher = hashlib.sha256()
            with contextlib.ExitStack() as stack:
                resp = stack.enter_context(response)  # type: ignore[arg-type]
                status = int(getattr(resp, "status", 200) or 200)
                if status != 200:
                    raise UpdateNetworkError(f"下载更新包失败（HTTP {status}）。")
                headers = getattr(resp, "headers", None)
                length_raw = headers.get("Content-Length") if headers is not None else None
                total = _coerce_size(length_raw) or resolved_asset.size or 0
                with temp_path.open("wb") as handle:
                    while True:
                        if cancel_event is not None and cancel_event.is_set():
                            raise UpdateCancelled("已取消下载更新包。")
                        chunk = resp.read(DOWNLOAD_CHUNK_BYTES)
                        if not chunk:
                            break
                        handle.write(chunk)
                        hasher.update(chunk)
                        done += len(chunk)
                        if done > max_bytes:
                            raise UpdateError("更新包体积超出安全上限，已中止下载。")
                        if progress_callback is not None:
                            with contextlib.suppress(Exception):
                                progress_callback(done, total)
            actual_sha = hasher.hexdigest()
            if expected is not None and actual_sha != expected:
                detail = (
                    f"更新包校验失败（期望 {expected[:12]}…，实际 {actual_sha[:12]}…），"
                    "已拒绝安装。"
                )
                raise UpdateChecksumError(detail)
            final_path = dest_dir / final_name
            os.replace(temp_path, final_path)
            if progress_callback is not None:
                with contextlib.suppress(Exception):
                    progress_callback(done, total or done)
            return {
                "status": "ok",
                "path": str(final_path),
                "filename": final_name,
                "bytes": done,
                "sha256": actual_sha,
                "source_url": redact_url(candidate),
                "verified_sha256": expected is not None,
            }
        except UpdateCancelled:
            _unlink_quietly(temp_path)
            raise
        except UpdateChecksumError as exc:
            _unlink_quietly(temp_path)
            checksum_error = exc
            errors.append(redact_sensitive_text(str(exc)))
        except UpdateNetworkError as exc:
            _unlink_quietly(temp_path)
            errors.append(redact_sensitive_text(str(exc)))
        except UpdateSecurityError:
            _unlink_quietly(temp_path)
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            _unlink_quietly(temp_path)
            errors.append(redact_sensitive_text(f"下载失败：{exc}"))
        except UpdateError as exc:
            _unlink_quietly(temp_path)
            errors.append(redact_sensitive_text(str(exc)))
        finally:
            _unlink_quietly(temp_path)

    if checksum_error is not None:
        raise checksum_error
    raise UpdateNetworkError(
        f"更新包下载失败：{errors[-1] if errors else '所有下载地址都不可用'}"
    )


__all__ = [
    "APP_NAME",
    "CN_GITHUB_MIRROR_PREFIXES",
    "DEFAULT_MANIFEST_URL",
    "DEFAULT_RELEASES_API_URL",
    "DEFAULT_REPO",
    "GITHUB_MIRROR_ENV",
    "MIRROR_MODES",
    "MIRROR_MODE_ENV",
    "UPDATE_URL_ENV",
    "ReleaseAsset",
    "ReleaseInfo",
    "UpdateCancelled",
    "UpdateChecksumError",
    "UpdateError",
    "UpdateNetworkError",
    "UpdateSecurityError",
    "build_opener",
    "check_for_update",
    "compare_versions",
    "compute_sha256",
    "default_update_url_candidates",
    "download_update",
    "fetch_json",
    "github_mirror_prefixes",
    "is_blocked_ip",
    "is_newer_version",
    "normalize_github_mirror_prefix",
    "normalize_mirror_mode",
    "normalize_sha256",
    "normalize_version",
    "parse_release_payload",
    "redact_sensitive_text",
    "redact_url",
    "resolve_host_ips",
    "rewrite_github_url_candidates",
    "select_update_asset",
    "validate_https_url",
    "validate_redirect_target",
    "validate_remote_url",
    "verify_sha256",
]

