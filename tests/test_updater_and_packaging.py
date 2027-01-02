"""Tests for the updater, packaged launcher modes, UI integration and release helpers."""

from __future__ import annotations

import base64
import ctypes
import hashlib
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import uuid
import zipfile
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import httpx
import pytest

from openvts_live.storage import updater
from openvts_live.ui.widgets.agent_guide_card import (
    _quote_arg,
    build_mcp_command,
    resolve_skill_path,
)

ROOT = Path(__file__).resolve().parent.parent
LAUNCHER_PATH = ROOT / "scripts" / "launch_app.py"
BUILDER_PATH = ROOT / "scripts" / "build_windows_release.py"
ICON_PATH = ROOT / "packaging" / "windows" / "generate_icon.py"


def _wrapper_root_for(repo_root: Path) -> Path | None:
    parent = repo_root.parent
    if (parent / "workspace").is_dir() and (parent / "AGENTS.md").is_file():
        return parent
    return None


_WRAPPER_ROOT = _wrapper_root_for(ROOT)
_LOCAL_ROOT = _WRAPPER_ROOT / "workspace" if _WRAPPER_ROOT is not None else ROOT
RELEASE_DIR = (
    _WRAPPER_ROOT / "release" if _WRAPPER_ROOT is not None else ROOT / "dist"
) / "OpenVTS-Live"


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def launcher() -> ModuleType:
    return _load_module("openvts_launch_app_updater_tests", LAUNCHER_PATH)


@pytest.fixture(scope="module")
def builder() -> ModuleType:
    return _load_module("openvts_build_windows_release_tests", BUILDER_PATH)


@pytest.fixture(scope="module")
def icon_module() -> ModuleType:
    return _load_module("openvts_generate_icon_tests", ICON_PATH)


class _FakeResponse:
    def __init__(
        self,
        chunks: list[bytes],
        *,
        status: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._chunks = list(chunks)
        self.status = status
        self.headers = headers or {}

    def read(self, _size: int = -1) -> bytes:
        return self._chunks.pop(0) if self._chunks else b""

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_exc: object) -> bool:
        return False


# ---------------------------------------------------------------------------
# updater: versions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ("0.1.0", "0.1.0", 0),
        ("v0.1.0", "0.1.0", 0),
        ("0.2.0", "0.1.9", 1),
        ("0.1.0", "0.2.0", -1),
        ("1.0.10", "1.0.9", 1),
        ("1.0.0-beta.1", "1.0.0", -1),
        ("1.0.0", "1.0.0-rc.1", 1),
        ("1.0.0-alpha", "1.0.0-beta", -1),
        ("1.2", "1.2.0", 0),
    ],
)
def test_updater_compare_versions(left: str, right: str, expected: int) -> None:
    assert updater.compare_versions(left, right) == expected


def test_updater_is_newer_version_and_normalize() -> None:
    assert updater.is_newer_version("0.2.0", "0.1.9") is True
    assert updater.is_newer_version("0.1.0", "0.1.0") is False
    assert updater.is_newer_version("0.0.9", "0.1.0") is False
    assert updater.normalize_version("v1.2.3") == "1.2.3"
    assert updater.normalize_version("1.2.3") == "1.2.3"
    with pytest.raises(ValueError):
        updater.compare_versions("not-a-version", "0.1.0")


# ---------------------------------------------------------------------------
# updater: HTTPS / SSRF guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://example.com/update.json",
        "file:///C:/secret.json",
        "ftp://example.com/update.json",
        "https://user:pass@example.com/update.json",
        "https://example.com/bad path",
        "https://example.com/\x00evil",
        "https://127.0.0.1/update.json",
        "https://10.0.0.5/update.json",
        "https://192.168.1.10/update.json",
        "https://169.254.169.254/latest/meta-data",
        "https://0.0.0.0/update.json",
        "https://[::1]/update.json",
        "https://localhost/update.json",
        "https://api.localhost/update.json",
        "https://localhost./update.json",
        "https://100.64.0.1/update.json",
    ],
)
def test_updater_validate_https_url_rejects_unsafe_urls(bad_url: str) -> None:
    with pytest.raises(updater.UpdateSecurityError):
        updater.validate_https_url(bad_url)


def test_updater_validate_https_url_accepts_public_https() -> None:
    url = "https://github.com/OpenVTS-Live/OpenVTS-Live/releases/latest"
    assert updater.validate_https_url(url) == url
    signed = (
        "https://release-assets.githubusercontent.com/github-production-release-asset/"
        "531380835/22cdfd63-e487-4d8d-b836-b3644c7c9451?sp=r&sv=2018-11-09&sr=b&"
        "spr=https&se=2026-12-23T03%3A20%3A11Z&sig=abc123"
    )
    assert updater.validate_https_url(signed) == signed
    assert updater.normalize_sha256("sha256:" + "A" * 64) == "a" * 64
    assert updater.normalize_sha256("not-a-digest") is None


def test_updater_is_blocked_ip_and_remote_resolution() -> None:
    blocked = [
        "127.0.0.1",
        "10.1.2.3",
        "172.16.0.1",
        "192.168.0.1",
        "100.64.0.1",
        "169.254.169.254",
        "0.0.0.0",
        "::1",
        "fe80::1",
        "::ffff:127.0.0.1",
        "2002:7f00:0001::",
        "2001:0000:4136:e378:8000:63bf:3fff:fdd2",
    ]
    for raw in blocked:
        assert updater.is_blocked_ip(updater.ipaddress.ip_address(raw)) is True
    assert updater.is_blocked_ip(updater.ipaddress.ip_address("93.184.216.34")) is False
    assert updater.is_blocked_ip(updater.ipaddress.ip_address("8.8.8.8")) is False
    assert updater.is_blocked_ip(updater.ipaddress.ip_address("2606:4700:4700::1111")) is False

    with pytest.raises(updater.UpdateSecurityError):
        updater.validate_remote_url(
            "https://updates.example.com/release.json",
            resolver=lambda _host, _port: ["127.0.0.1"],
        )
    with pytest.raises(updater.UpdateSecurityError):
        updater.validate_remote_url(
            "https://updates.example.com/release.json",
            resolver=lambda _host, _port: [],
        )

    def failing_resolver(_host: str, _port: int) -> list[str]:
        raise OSError("dns down")

    with pytest.raises(updater.UpdateSecurityError):
        updater.validate_remote_url(
            "https://updates.example.com/release.json",
            resolver=failing_resolver,
        )
    assert (
        updater.validate_remote_url(
            "https://updates.example.com/release.json",
            resolver=lambda _host, _port: ["93.184.216.34"],
        )
        == "https://updates.example.com/release.json"
    )


def test_updater_redirect_validation_blocks_downgrade_and_private_targets() -> None:
    with pytest.raises(updater.UpdateSecurityError):
        updater.validate_redirect_target(
            "https://github.com/OpenVTS-Live/OpenVTS-Live/releases/download/v1/x.exe",
            "http://github.com/OpenVTS-Live/OpenVTS-Live/releases/download/v1/x.exe",
        )
    with pytest.raises(updater.UpdateSecurityError):
        updater.validate_redirect_target(
            "https://github.com/OpenVTS-Live/OpenVTS-Live/releases/download/v1/x.exe",
            "https://127.0.0.1/internal",
            resolver=lambda _host, _port: ["127.0.0.1"],
        )
    with pytest.raises(updater.UpdateSecurityError):
        updater.validate_redirect_target(
            "https://github.com/OpenVTS-Live/OpenVTS-Live/releases/download/v1/x.exe",
            "https://evil.example.com/redirect",
            resolver=lambda _host, _port: ["10.0.0.8"],
        )
    validated = updater.validate_redirect_target(
        "https://github.com/OpenVTS-Live/OpenVTS-Live/releases/download/v1/x.exe",
        "https://objects.githubusercontent.com/release.exe",
        resolver=lambda _host, _port: ["185.199.108.133"],
    )
    assert validated == "https://objects.githubusercontent.com/release.exe"


def test_updater_redirect_allows_signed_github_query_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENVTS_GITHUB_MIRROR", raising=False)
    source_url = (
        "https://github.com/OpenVTS-Live/OpenVTS-Live/releases/download/"
        "v0.2.0/OpenVTS-Live-Setup-0.2.0.exe"
    )
    signed_url = (
        "https://release-assets.githubusercontent.com/github-production-release-asset/"
        "531380835/22cdfd63-e487-4d8d-b836-b3644c7c9451?sp=r&sv=2018-11-09&sr=b&"
        "spr=https&se=2026-12-23T03%3A20%3A11Z&rscd=attachment%3B&sig=abc123"
    )
    validated = updater.validate_redirect_target(
        source_url,
        signed_url,
        resolver=lambda _host, _port: ["185.199.108.133"],
    )
    assert validated == signed_url

    handler = updater._SafeRedirectHandler(
        resolver=lambda _host, _port: ["185.199.108.133"]
    )
    import urllib.request

    request = urllib.request.Request(source_url)
    redirected = handler.redirect_request(request, object(), 302, "Found", {}, signed_url)
    assert redirected is not None
    assert redirected.full_url == signed_url

    with pytest.raises(updater.UpdateSecurityError):
        updater.validate_redirect_target(
            source_url,
            "https://release-assets.githubusercontent.com/path?token=abc",
            resolver=lambda _host, _port: ["127.0.0.1"],
        )


@pytest.mark.parametrize(
    "bad_prefix",
    [
        "http://proxy.example/",
        "ftp://proxy.example/",
        "https://proxy.example/?a=b",
        "https://proxy.example/a b/",
        "https://user:pass@proxy.example/",
    ],
)
def test_updater_mirror_prefix_validation(bad_prefix: str) -> None:
    with pytest.raises(updater.UpdateSecurityError):
        updater.normalize_github_mirror_prefix(bad_prefix)


def test_updater_rewrite_github_candidates_modes_and_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENVTS_GITHUB_MIRROR", raising=False)
    url = "https://github.com/OpenVTS-Live/OpenVTS-Live/releases/download/v0.2.0/app.exe"
    mirrored = "https://gh-proxy.com/" + url

    cn = updater.rewrite_github_url_candidates(url, mode="cn")
    assert cn == [mirrored, url]

    glob = updater.rewrite_github_url_candidates(url, mode="global")
    assert glob == [url, mirrored]

    auto_ok = updater.rewrite_github_url_candidates(url, mode="auto", probe_fn=lambda _u: True)
    assert auto_ok[0] == url
    auto_bad = updater.rewrite_github_url_candidates(url, mode="auto", probe_fn=lambda _u: False)
    assert auto_bad[0] == mirrored

    explicit = updater.rewrite_github_url_candidates(
        url, mode="cn", explicit_mirror="https://mirror.example/"
    )
    assert explicit[0] == "https://mirror.example/" + url

    monkeypatch.setenv("OPENVTS_GITHUB_MIRROR", "https://env-mirror.example")
    env_chain = updater.rewrite_github_url_candidates(url, mode="global")
    assert env_chain[0] == "https://env-mirror.example/" + url

    other = "https://downloads.example.com/app.exe"
    assert updater.rewrite_github_url_candidates(other, mode="cn") == [other]


def test_updater_update_url_candidates_mirror_chain(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENVTS_GITHUB_MIRROR", raising=False)
    monkeypatch.delenv("OPENVTS_UPDATE_URL", raising=False)

    cn = updater.default_update_url_candidates(mode="cn", explicit_mirror="")
    assert cn[0] == "https://gh-proxy.com/" + updater.DEFAULT_MANIFEST_URL
    assert updater.DEFAULT_MANIFEST_URL in cn
    assert updater.DEFAULT_RELEASES_API_URL in cn

    glob = updater.default_update_url_candidates(mode="global", explicit_mirror="")
    assert glob[0] == updater.DEFAULT_RELEASES_API_URL

    auto_bad = updater.default_update_url_candidates(
        mode="auto", explicit_mirror="", probe_fn=lambda _u: False
    )
    assert auto_bad[0].startswith("https://gh-proxy.com/")

    monkeypatch.setenv("OPENVTS_GITHUB_MIRROR", "https://my-mirror.example/")
    custom = updater.default_update_url_candidates(mode="auto")
    assert custom[0] == "https://my-mirror.example/" + updater.DEFAULT_MANIFEST_URL

    monkeypatch.setenv("OPENVTS_UPDATE_URL", "https://updates.example.com/manifest.json")
    override = updater.default_update_url_candidates(mode="cn", explicit_mirror="")
    assert override == ["https://updates.example.com/manifest.json"]

    monkeypatch.setenv("OPENVTS_UPDATE_URL", "http://insecure.example.com/manifest.json")
    with pytest.raises(updater.UpdateSecurityError):
        updater.default_update_url_candidates(mode="auto", explicit_mirror="")


# ---------------------------------------------------------------------------
# updater: payload parsing, check & download
# ---------------------------------------------------------------------------


def test_updater_parse_release_payload_github_and_manifest() -> None:
    github_payload = {
        "tag_name": "v0.2.0",
        "body": "新版本说明",
        "html_url": "https://github.com/OpenVTS-Live/OpenVTS-Live/releases/tag/v0.2.0",
        "published_at": "2026-12-20T10:00:00Z",
        "assets": [
            {
                "name": "OpenVTS-Live-Setup-0.2.0.exe",
                "browser_download_url": (
                    "https://github.com/OpenVTS-Live/OpenVTS-Live/releases/download/"
                    "v0.2.0/OpenVTS-Live-Setup-0.2.0.exe"
                ),
                "size": 123456,
                "digest": "sha256:" + "a" * 64,
            },
            {
                "name": "OpenVTS-Live-0.2.0-win64-portable.zip",
                "browser_download_url": (
                    "https://github.com/OpenVTS-Live/OpenVTS-Live/releases/download/"
                    "v0.2.0/OpenVTS-Live-0.2.0-win64-portable.zip"
                ),
            },
            {
                "name": "insecure.exe",
                "browser_download_url": "http://example.com/insecure.exe",
            },
            {"name": "release_manifest.json", "browser_download_url": (
                "https://github.com/OpenVTS-Live/OpenVTS-Live/releases/download/"
                "v0.2.0/release_manifest.json"
            )},
        ],
    }
    info = updater.parse_release_payload(github_payload)
    assert info.version == "0.2.0"
    assert info.notes == "新版本说明"
    assert [asset.name for asset in info.assets] == [
        "OpenVTS-Live-Setup-0.2.0.exe",
        "OpenVTS-Live-0.2.0-win64-portable.zip",
        "release_manifest.json",
    ]
    assert info.assets[0].sha256 == "a" * 64
    selected = updater.select_update_asset(info.assets)
    assert selected is not None and selected.name == "OpenVTS-Live-Setup-0.2.0.exe"

    manifest_payload = {
        "version": "0.3.0",
        "notes": "manifest notes",
        "installer": {
            "url": "https://github.com/OpenVTS-Live/OpenVTS-Live/releases/download/v0.3.0/setup.exe",
            "sha256": "b" * 64,
            "size": 999,
        },
        "portable": "https://github.com/OpenVTS-Live/OpenVTS-Live/releases/download/v0.3.0/portable.zip",
    }
    manifest_info = updater.parse_release_payload(manifest_payload)
    assert manifest_info.version == "0.3.0"
    assert manifest_info.notes == "manifest notes"
    by_name = {asset.name: asset for asset in manifest_info.assets}
    assert by_name["setup.exe"].sha256 == "b" * 64
    assert by_name["setup.exe"].kind == "installer"
    assert by_name["portable.zip"].kind == "portable"

    with pytest.raises(updater.UpdateError):
        updater.parse_release_payload({"notes": "missing version"})


def test_updater_check_for_update_available_and_mirror_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENVTS_GITHUB_MIRROR", raising=False)
    monkeypatch.delenv("OPENVTS_UPDATE_URL", raising=False)
    payload = {
        "version": "0.2.0",
        "notes": "自动镜像测试",
        "installer": {
            "url": "https://github.com/OpenVTS-Live/OpenVTS-Live/releases/download/v0.2.0/setup.exe",
            "sha256": "c" * 64,
        },
    }
    seen: list[str] = []

    def fetch(url: str) -> Any:
        seen.append(url)
        if len(seen) == 1:
            raise updater.UpdateNetworkError("mirror unavailable")
        return payload

    result = updater.check_for_update(
        "0.1.0", mode="cn", explicit_mirror="", fetch_json_fn=fetch
    )
    assert result["status"] == "update_available"
    assert result["update_available"] is True
    assert result["latest_version"] == "0.2.0"
    assert result["notes"] == "自动镜像测试"
    assert result["asset"]["name"] == "setup.exe"
    assert len(seen) == 2
    assert seen[0].startswith("https://gh-proxy.com/")
    assert seen[1] == updater.DEFAULT_MANIFEST_URL


def test_updater_check_for_update_up_to_date_offline_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENVTS_GITHUB_MIRROR", raising=False)
    monkeypatch.delenv("OPENVTS_UPDATE_URL", raising=False)

    current = updater.check_for_update(
        "0.1.0",
        mode="global",
        explicit_mirror="",
        fetch_json_fn=lambda _url: {"tag_name": "v0.1.0", "assets": []},
    )
    assert current["status"] == "up_to_date"
    assert current["update_available"] is False

    def offline(_url: str) -> Any:
        raise updater.UpdateNetworkError("connection timed out")

    offline_result = updater.check_for_update("0.1.0", fetch_json_fn=offline)
    assert offline_result["status"] == "offline"
    assert offline_result["update_available"] is False
    assert "无法连接" in offline_result["message"] or "网络" in offline_result["message"]

    def not_found(_url: str) -> Any:
        raise updater.UpdateNetworkError("HTTP 404", status_code=404)

    missing = updater.check_for_update("0.1.0", fetch_json_fn=not_found)
    assert missing["status"] == "unavailable"
    assert missing["update_available"] is False

    invalid = updater.check_for_update("0.1.0", update_url="http://bad.example.com/x")
    assert invalid["status"] == "error"
    assert invalid["update_available"] is False


def test_updater_http_403_404_classification(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENVTS_GITHUB_MIRROR", raising=False)
    monkeypatch.delenv("OPENVTS_UPDATE_URL", raising=False)

    def fetch(url: str) -> Any:
        if "api.github.com" in url:
            raise updater.UpdateNetworkError("HTTP 403", status_code=403)
        raise updater.UpdateNetworkError("HTTP 404", status_code=404)

    result = updater.check_for_update(
        "0.1.0", mode="global", explicit_mirror="", fetch_json_fn=fetch
    )
    assert result["status"] == "unavailable"
    assert "offline" not in result["message"]
    assert result["http_statuses"] == [403, 404, 404]

    def rate_limited(url: str) -> Any:
        code = 429 if "gh-proxy" in url else 403
        raise updater.UpdateNetworkError(f"HTTP {code}", status_code=code)

    limited = updater.check_for_update(
        "0.1.0", mode="cn", explicit_mirror="", fetch_json_fn=rate_limited
    )
    assert limited["status"] == "rate_limited"
    assert "频繁" in limited["message"]
    assert all(code in {403, 429} for code in limited["http_statuses"])

    def mixed(url: str) -> Any:
        if "api.github.com" in url:
            raise updater.UpdateNetworkError("connection reset")
        raise updater.UpdateNetworkError("HTTP 404", status_code=404)

    mixed_result = updater.check_for_update(
        "0.1.0", mode="global", explicit_mirror="", fetch_json_fn=mixed
    )
    assert mixed_result["status"] == "error"


def test_updater_malformed_digest_fails_closed_and_html_url_https_only() -> None:
    with pytest.raises(updater.UpdateSecurityError):
        updater.parse_release_payload(
            {
                "version": "0.2.0",
                "installer": {
                    "url": (
                        "https://github.com/OpenVTS-Live/OpenVTS-Live/releases/download/"
                        "v0.2.0/setup.exe"
                    ),
                    "sha256": "sha256:bad",
                },
            }
        )

    parsed = updater.parse_release_payload(
        {
            "version": "0.2.0",
            "html_url": "http://insecure.example.com/release",
            "installer": {
                "url": (
                    "https://github.com/OpenVTS-Live/OpenVTS-Live/releases/download/"
                    "v0.2.0/setup.exe"
                ),
                "sha256": "a" * 64,
            },
        }
    )
    assert parsed.html_url == ""
    assert parsed.assets[0].sha256 == "a" * 64
    secure = updater.parse_release_payload(
        {
            "version": "0.2.0",
            "html_url": "https://github.com/OpenVTS-Live/OpenVTS-Live/releases/tag/v0.2.0",
        }
    )
    assert secure.html_url == "https://github.com/OpenVTS-Live/OpenVTS-Live/releases/tag/v0.2.0"

    with pytest.raises(updater.UpdateSecurityError):
        updater._coerce_asset(
            {"url": "https://downloads.example.com/app.exe", "checksum": "not-a-sha"}
        )
    coerced = updater._coerce_asset(
        {"url": "https://downloads.example.com/app.exe", "checksum": "b" * 64}
    )
    assert coerced.sha256 == "b" * 64


def test_updater_verify_sha256_pass_and_mismatch(tmp_path: Path) -> None:
    payload = b"openvts-update-payload"
    file_path = tmp_path / "update.exe"
    file_path.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()
    assert updater.verify_sha256(file_path, expected) == expected
    assert updater.verify_sha256(file_path, "sha256:" + expected.upper()) == expected
    with pytest.raises(updater.UpdateChecksumError):
        updater.verify_sha256(file_path, "0" * 64)
    with pytest.raises(updater.UpdateSecurityError):
        updater.verify_sha256(file_path, "not-a-sha256")


def test_updater_download_update_fallback_progress_and_checksum(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("OPENVTS_GITHUB_MIRROR", raising=False)
    payload = b"x" * 8192
    expected = hashlib.sha256(payload).hexdigest()
    url = "https://github.com/OpenVTS-Live/OpenVTS-Live/releases/download/v0.2.0/setup.exe"
    calls: list[str] = []
    progress: list[tuple[int, int]] = []

    def fake_open(target_url: str, _timeout: float) -> _FakeResponse:
        calls.append(target_url)
        if target_url.startswith("https://gh-proxy.com/"):
            raise urllib.error.URLError("mirror down")
        return _FakeResponse([payload[:4096], payload[4096:]], headers={"Content-Length": "8192"})

    asset = updater.ReleaseAsset(name="setup.exe", url=url, size=8192, sha256=expected)
    result = updater.download_update(
        asset,
        tmp_path,
        mode="cn",
        explicit_mirror="",
        urlopen_fn=fake_open,
        progress_callback=lambda done, total: progress.append((done, total)),
    )
    assert result["status"] == "ok"
    assert result["path"] == str(tmp_path / "setup.exe")
    assert Path(result["path"]).read_bytes() == payload
    assert result["sha256"] == expected
    assert result["verified_sha256"] is True
    assert calls[0].startswith("https://gh-proxy.com/")
    assert calls[1] == url
    assert progress[-1] == (8192, 8192)

    # Mismatched SHA-256 must reject and leave no partial file behind.
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    with pytest.raises(updater.UpdateChecksumError):
        updater.download_update(
            "https://downloads.example.com/app.exe",
            bad_dir,
            expected_sha256="0" * 64,
            urlopen_fn=lambda _u, _t: _FakeResponse([b"tampered"], headers={}),
            resolver=lambda _host, _port: ["93.184.216.34"],
        )
    assert list(bad_dir.iterdir()) == []

    with pytest.raises(updater.UpdateSecurityError):
        updater.download_update("http://example.com/app.exe", bad_dir)


def test_updater_download_update_cancel(tmp_path: Path) -> None:
    import threading

    cancel = threading.Event()
    cancel.set()
    with pytest.raises(updater.UpdateCancelled):
        updater.download_update(
            "https://downloads.example.com/app.exe",
            tmp_path,
            cancel_event=cancel,
        )


def test_updater_secret_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENVTS_TEST_API_KEY", "super-secret-value-123")
    text = (
        "connect https://alice:topsecret@example.com/path?token=abc123&x=1 "
        "failed with super-secret-value-123 Bearer abcdefghijklmnop sk-raw-secret-999"
    )
    redacted = updater.redact_sensitive_text(text)
    assert "topsecret" not in redacted
    assert "alice" not in redacted
    assert "abc123" not in redacted
    assert "super-secret-value-123" not in redacted
    assert "abcdefghijklmnop" not in redacted
    assert "sk-raw-secret-999" not in redacted
    assert "https://***@example.com/path?token=***&x=1" in redacted
    assert updater.redact_url("https://u:p@example.com/a?api_key=zzz") == (
        "https://***@example.com/a?api_key=***"
    )


# ---------------------------------------------------------------------------
# launch_app: layout, prefs, model manager, updates & splash signaling
# ---------------------------------------------------------------------------


def _copy_launcher_to_packaged_root(tmp_path: Path) -> Path:
    target = tmp_path / "runtime" / "app" / "launch_app.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(LAUNCHER_PATH, target)
    (tmp_path / "runtime" / "python").mkdir(parents=True, exist_ok=True)
    return target


def test_launcher_detects_source_and_packaged_layouts(
    launcher: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert launcher.IS_PACKAGED is False
    assert launcher.ROOT == ROOT
    expected_workspace = _WRAPPER_ROOT / "workspace" if _WRAPPER_ROOT else None
    assert expected_workspace == launcher.WORKSPACE_DIR
    assert launcher.PORTABLE_DIR == _LOCAL_ROOT / "python_embeded"
    assert launcher.DEFAULT_DATA_DIR == _LOCAL_ROOT / "data"
    assert launcher.PYPROJECT_PATH == ROOT / "pyproject.toml"
    expected_src_rel = os.path.relpath(ROOT / "src", launcher.PORTABLE_DIR)
    assert expected_src_rel == launcher.DEFAULT_SRC_REL
    assert launcher.ENV_STAMP_PATH == launcher.PORTABLE_DIR / ".env_stamp.json"

    packaged_root = tmp_path / "app_root"
    packaged_file = _copy_launcher_to_packaged_root(packaged_root)
    monkeypatch.delenv("OPENVTS_APP_ROOT", raising=False)
    packaged = _load_module("openvts_launch_packaged_test", packaged_file)
    packaged_root_resolved = packaged_root.resolve()
    assert packaged.IS_PACKAGED is True
    assert packaged_root_resolved == packaged.ROOT
    assert packaged_root_resolved / "runtime" / "python" == packaged.PORTABLE_DIR
    assert packaged_root_resolved / "runtime" / "app" / "pyproject.toml" == packaged.PYPROJECT_PATH
    assert packaged.DEFAULT_SRC_REL == ""

    pth_path = tmp_path / "python311._pth"
    assert packaged.ensure_embed_pth(pth_path) is True
    pth_lines = [line.strip() for line in pth_path.read_text(encoding="utf-8").splitlines()]
    assert pth_lines == ["python311.zip", ".", r"Lib\site-packages", "import site"]

    monkeypatch.setenv("OPENVTS_APP_ROOT", str(packaged_root))
    package_file_dev = _load_module("openvts_launch_env_root_test", LAUNCHER_PATH)
    assert packaged_root_resolved == package_file_dev.ROOT
    assert package_file_dev.IS_PACKAGED is False


def test_launcher_packaged_pip_command_uses_requirements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packaged_root = tmp_path / "app_root"
    packaged_file = _copy_launcher_to_packaged_root(packaged_root)
    shutil.copy2(ROOT / "pyproject.toml", packaged_root / "runtime" / "app" / "pyproject.toml")
    monkeypatch.delenv("OPENVTS_APP_ROOT", raising=False)
    packaged = _load_module("openvts_launch_packaged_pip_test", packaged_file)

    specs = packaged.load_dependency_specs(packaged.PYPROJECT_PATH)
    assert "pydantic>=2.7" in specs
    assert "PySide6>=6.7" in specs
    assert "aiohttp>=3.10" in specs

    command = packaged.build_pip_install_command("https://pypi.org/simple")
    assert "-e" not in command
    assert "pydantic>=2.7" in command
    assert "PySide6>=6.7" in command
    assert "aiohttp>=3.10" in command
    assert "--index-url" in command
    with pytest.raises(ValueError):
        packaged.build_pip_install_command(
            "https://pypi.org/simple", extras=("desktop", "dev")
        )


def test_launcher_packaged_maintain_restores_bundled_wheel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packaged_root = tmp_path / "app_root"
    packaged_file = _copy_launcher_to_packaged_root(packaged_root)
    app_dir = packaged_root / "runtime" / "app"
    wheel = app_dir / "openvts_live-0.1.0-py3-none-any.whl"
    wheel.write_bytes(b"fake-wheel")
    (app_dir / "release_manifest.json").write_text(
        json.dumps({"version": "0.1.0"}), encoding="utf-8"
    )
    monkeypatch.delenv("OPENVTS_APP_ROOT", raising=False)
    packaged = _load_module("openvts_launch_packaged_maintain_test", packaged_file)

    assert packaged.find_bundled_openvts_wheel() == wheel
    calls: list[list[str]] = []
    purge_calls: list[bool] = []
    state: dict[str, Any] = {"importable": False, "version": None}

    def fake_run(command: list[str], **_kwargs: Any) -> SimpleNamespace:
        calls.append(list(command))
        state["importable"] = True
        state["version"] = "0.1.0"
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(packaged, "_openvts_importable", lambda: bool(state["importable"]))
    monkeypatch.setattr(packaged, "_installed_openvts_version", lambda: state["version"])
    monkeypatch.setattr(
        packaged,
        "_purge_openvts_modules",
        lambda: purge_calls.append(True),
    )
    monkeypatch.setattr(packaged.subprocess, "run", fake_run)
    messages: list[str] = []
    assert packaged.ensure_packaged_openvts_package(emit=messages.append) is True
    assert len(calls) == 1
    assert len(purge_calls) == 1
    command = calls[0]
    assert "-m" in command and "pip" in command and "install" in command
    assert "--no-index" in command
    assert "--no-deps" in command
    assert "--force-reinstall" in command
    assert command[-1] == str(wheel)
    assert any("正在恢复应用组件" in message for message in messages)

    calls.clear()
    purge_calls.clear()
    state["importable"] = True
    state["version"] = "0.1.0"
    assert packaged.ensure_packaged_openvts_package(emit=messages.append) is True
    assert calls == []
    assert purge_calls == []

    state["version"] = "0.0.9"
    assert packaged.ensure_packaged_openvts_package(emit=messages.append) is True
    assert len(calls) == 1
    assert len(purge_calls) == 1

    # P2-5: pip exit 0 leaving a broken/wrong-version install fails closed without writing stamp.
    stamp_path = packaged_root / "runtime" / "python" / ".openvts_wheel_sha256"
    if stamp_path.exists():
        stamp_path.unlink()
    state["importable"] = False
    state["version"] = "0.0.9"
    monkeypatch.setattr(
        packaged.subprocess,
        "run",
        lambda *_a, **_k: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    fail_messages: list[str] = []
    assert packaged.ensure_packaged_openvts_package(emit=fail_messages.append) is False
    assert not stamp_path.exists()
    assert any("校验失败" in msg for msg in fail_messages)

    pip_called: list[bool] = []
    monkeypatch.setattr(packaged, "ensure_packaged_openvts_package", lambda emit=None: False)
    monkeypatch.setattr(
        packaged,
        "run_pip_install_with_fallback",
        lambda **_kwargs: pip_called.append(True) or (True, "ok"),
    )
    assert packaged.maintain_runtime(emit=lambda _message: None) == 1
    assert pip_called == []


def test_packaged_storage_loader_includes_speedtest_and_302_redirect_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packaged_root = tmp_path / "lite_storage"
    packaged_file = _copy_launcher_to_packaged_root(packaged_root)
    app_dir = packaged_root / "runtime" / "app"
    py_dir = packaged_root / "runtime" / "python"
    (py_dir / "python.exe").write_bytes(b"MZ")
    (app_dir / "release_manifest.json").write_text(
        json.dumps({"version": "0.7.13", "flavor": "lite"}), encoding="utf-8"
    )
    wheel = app_dir / "openvts_live-0.7.13-py3-none-any.whl"
    src_pkg = ROOT / "src" / "openvts_live"
    with zipfile.ZipFile(wheel, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for py_file in src_pkg.rglob("*.py"):
            archive.write(py_file, f"openvts_live/{py_file.relative_to(src_pkg).as_posix()}")
    site_storage = py_dir / "Lib" / "site-packages" / "openvts_live" / "storage"
    site_storage.mkdir(parents=True)
    (site_storage / "model_downloader.py").write_text(
        "raise RuntimeError('stale site-packages must not be used')\n", encoding="utf-8"
    )
    assert not (site_storage / "source_speedtest.py").exists()
    monkeypatch.delenv("OPENVTS_APP_ROOT", raising=False)
    saved_modules = {
        key: value
        for key, value in sys.modules.items()
        if key == "openvts_live"
        or key.startswith("openvts_live.")
        or key.startswith("_openvts_isolated_")
    }
    try:
        for key in list(sys.modules):
            if (
                key == "openvts_live"
                or key.startswith("openvts_live.")
                or key.startswith("_openvts_isolated_")
            ):
                sys.modules.pop(key, None)
        packaged = _load_module("openvts_launch_packaged_storage_speedtest_test", packaged_file)
        assert packaged.IS_PACKAGED is True
        assert packaged._ISOLATED_STORAGE_PRELOAD_DEPS == (
            "_io_utils",
            "download_sources",
            "source_speedtest",
        )
        for module_name in (
            "model_downloader",
            "updater",
            "storage_migration",
            "storage_policy",
            "source_speedtest",
            "resumable_download",
        ):
            loaded = packaged._load_packaged_storage_module(module_name)
            assert str(wheel) in loaded.__file__

        model_downloader = packaged._load_packaged_storage_module("model_downloader")
        source_speedtest = sys.modules["_openvts_isolated_source_speedtest"]
        sys.modules["openvts_live.storage.model_downloader"] = None
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("openvts_live.storage.model_downloader")
        assert (
            source_speedtest._validate_probe_redirect_target(
                "https://1.1.1.1/model.bin",
                base_url="https://example.com/model.bin",
                allow_insecure_http=False,
            )
            == "https://1.1.1.1/model.bin"
        )
        with pytest.raises(model_downloader.ModelDownloadError, match="本机或内网"):
            source_speedtest._validate_probe_redirect_target(
                "https://127.0.0.1/private.bin",
                base_url="https://example.com/model.bin",
                allow_insecure_http=False,
            )

        requests: list[str] = []

        def handle_redirect(request: httpx.Request) -> httpx.Response:
            requests.append(str(request.url))
            return httpx.Response(
                302,
                headers={"location": "https://127.0.0.1/private.bin"},
                request=request,
            )

        result = source_speedtest._probe_one_source(
            "https://example.com/model.bin",
            display="example",
            allow_insecure_http=False,
            sample_bytes=1024,
            connect_timeout=1.0,
            read_timeout=1.0,
            deadline=time.monotonic() + 5.0,
            abort_event=threading.Event(),
            client_factory=lambda: httpx.Client(
                transport=httpx.MockTransport(handle_redirect), follow_redirects=False
            ),
            resources=source_speedtest._ActiveProbeResources(),
        )
        assert requests == ["https://example.com/model.bin"]
        assert result is not None
        assert result.reachable is False
        assert result.status_code == 302
        assert "本机或内网" in result.error
        assert "No module named" not in result.error
    finally:
        sys.modules.pop("openvts_launch_packaged_storage_speedtest_test", None)
        for key in list(sys.modules):
            if (
                key == "openvts_live"
                or key.startswith("openvts_live.")
                or key.startswith("_openvts_isolated_")
            ):
                sys.modules.pop(key, None)
        sys.modules.update(saved_modules)


def test_launcher_packaged_normal_launch_restores_upgraded_wheel_before_gui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-1 regression: normal packaged launch restores 0.2.0 wheel and fails closed safely."""
    packaged_root = tmp_path / "lite_upgrade"
    packaged_file = _copy_launcher_to_packaged_root(packaged_root)
    app_dir = packaged_root / "runtime" / "app"
    wheel = app_dir / "openvts_live-0.2.0-py3-none-any.whl"
    wheel.write_bytes(b"wheel-020-v1")
    (app_dir / "pyproject.toml").write_text("[project]\nversion = '0.2.0'\n", encoding="utf-8")
    (app_dir / "release_manifest.json").write_text(
        json.dumps({"version": "0.2.0"}), encoding="utf-8"
    )
    data_dir = packaged_root / "data"
    data_dir.mkdir(parents=True)
    monkeypatch.delenv("OPENVTS_APP_ROOT", raising=False)
    packaged = _load_module("openvts_launch_packaged_upgrade_test", packaged_file)

    order: list[str] = []
    state: dict[str, Any] = {"version": "0.1.1", "importable": True}
    purge_calls: list[bool] = []
    monkeypatch.setattr(packaged, "_is_portable_interpreter", lambda: True)
    monkeypatch.setattr(
        packaged,
        "acquire_instance_lock",
        lambda *_a, **_k: (True, "acquired", None),
    )
    monkeypatch.setattr(packaged, "cleanup_instance_lock", lambda *_a, **_k: None)
    monkeypatch.setattr(packaged, "ensure_data_layout", lambda *_a, **_k: None)
    monkeypatch.setattr(packaged, "_openvts_importable", lambda: bool(state["importable"]))
    monkeypatch.setattr(packaged, "_installed_openvts_version", lambda: state["version"])
    monkeypatch.setattr(
        packaged,
        "_purge_openvts_modules",
        lambda: purge_calls.append(True),
    )
    monkeypatch.setattr(
        packaged,
        "is_env_maintenance_needed",
        lambda *_a, **_k: order.append("check_env") or False,
    )
    monkeypatch.setattr(
        packaged,
        "launch_gui",
        lambda *_a, **_k: order.append("launch_gui") or 0,
    )

    installed_wheels: list[str] = []
    widget_lock_seen: list[bool] = []
    widget_cleanup_blocked: list[bool] = []

    def fake_pip_run(command: list[str], **_kwargs: Any) -> SimpleNamespace:
        from openvts_live.storage.storage_policy import (
            StorageBusyError,
            acquire_operation_lock,
            operation_lock_path,
        )

        widget_lock_seen.append(operation_lock_path(data_dir).is_file())
        try:
            acquire_operation_lock(data_dir, "cleanup")
            widget_cleanup_blocked.append(False)
        except StorageBusyError:
            widget_cleanup_blocked.append(True)
        order.append("restore_wheel")
        installed_wheels.append(command[-1])
        state["version"] = "0.2.0"
        state["importable"] = True
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(packaged.subprocess, "run", fake_pip_run)
    rc = packaged.main(["--data-dir", str(data_dir), "--no-vts"])
    assert rc == 0
    assert order == ["restore_wheel", "check_env", "launch_gui"]
    assert installed_wheels == [str(wheel)]
    assert len(purge_calls) == 1
    assert widget_lock_seen == [True]
    assert widget_cleanup_blocked == [True]
    from openvts_live.storage.storage_policy import operation_lock_path

    assert not operation_lock_path(data_dir).exists()

    stamp_path = packaged_root / "runtime" / "python" / ".openvts_wheel_sha256"
    assert stamp_path.is_file()

    # Same-version wheel with missing stamp must force reinstall and write stamp.
    order.clear()
    installed_wheels.clear()
    stamp_path.unlink()
    state["version"] = "0.2.0"
    rc = packaged.main(["--data-dir", str(data_dir), "--no-vts"])
    assert rc == 0
    assert order == ["restore_wheel", "check_env", "launch_gui"]
    assert installed_wheels == [str(wheel)]
    assert stamp_path.is_file()

    # Same-version wheel replacement (different SHA-256) also triggers reinstall.
    order.clear()
    installed_wheels.clear()
    wheel.write_bytes(b"wheel-020-v2")
    rc = packaged.main(["--data-dir", str(data_dir), "--no-vts"])
    assert rc == 0
    assert order == ["restore_wheel", "check_env", "launch_gui"]
    assert installed_wheels == [str(wheel)]

    # Unchanged version + unchanged SHA-256 skips pip reinstall cleanly.
    order.clear()
    rc = packaged.main(["--data-dir", str(data_dir), "--no-vts"])
    assert rc == 0
    assert order == ["check_env", "launch_gui"]

    # Restoration failure must fail closed and never launch stale GUI code.
    order.clear()
    state["version"] = "0.1.1"
    monkeypatch.setattr(
        packaged.subprocess,
        "run",
        lambda *_a, **_k: SimpleNamespace(returncode=1, stdout="", stderr="wheel corrupt"),
    )
    rc_fail = packaged.main(["--data-dir", str(data_dir), "--no-vts"])
    assert rc_fail != 0
    assert "launch_gui" not in order
    assert not operation_lock_path(data_dir).exists()

    # P2-5: pip exit 0 that still reports wrong version fails closed without launching GUI or stamp.
    order.clear()
    stamp_path.unlink()
    state["version"] = "0.1.1"
    monkeypatch.setattr(
        packaged.subprocess,
        "run",
        lambda *_a, **_k: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    rc_bad_verify = packaged.main(["--data-dir", str(data_dir), "--no-vts"])
    assert rc_bad_verify != 0
    assert "launch_gui" not in order
    assert not stamp_path.exists()

    # Missing bundled wheel in packaged mode must fail closed without launching GUI.
    order.clear()
    wheel.unlink()
    state["version"] = "0.2.0"
    rc_missing = packaged.main(["--data-dir", str(data_dir), "--no-vts"])
    assert rc_missing != 0
    assert "launch_gui" not in order
    assert packaged.ensure_packaged_openvts_package(emit=lambda _msg: None) is False


def test_launcher_require_https_url_hardening(launcher: ModuleType) -> None:
    assert (
        launcher._require_https_url("https://pypi.org/simple", label="OPENVTS_PIP_INDEX")
        == "https://pypi.org/simple"
    )
    assert launcher._require_https_url("", label="OPENVTS_PIP_INDEX") == ""
    for bad in (
        "http://pypi.example/simple",
        "ftp://pypi.example/simple",
        "https://user:pass@example.com/simple",
        "https://localhost/simple",
        "https://api.localhost/simple",
        "https://LOCALHOST./simple",
        "https://127.0.0.1/simple",
        "https://10.0.0.5/simple",
        "https://[::1]/simple",
        "https://pypi.example/bad path",
    ):
        with pytest.raises(ValueError):
            launcher._require_https_url(bad, label="OPENVTS_PIP_INDEX")
    with pytest.raises(ValueError) as exc_info:
        launcher._require_https_url(
            "http://user:pass@example.com/simple?token=secret123",
            label="OPENVTS_PIP_INDEX",
        )
    message = str(exc_info.value)
    assert "user" not in message
    assert "pass" not in message
    assert "secret123" not in message
    assert "http://***@" in message
    with pytest.raises(ValueError) as mirror_exc:
        launcher._normalize_mirror_prefix("http://user:pass@proxy.example/")
    mirror_message = str(mirror_exc.value)
    assert "user" not in mirror_message and "pass" not in mirror_message


def test_launcher_check_update_rate_limited_is_graceful(
    launcher: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("OPENVTS_MIRROR_MODE", raising=False)

    class FakeRateLimited:
        @staticmethod
        def check_for_update(current_version: str, **_kwargs: Any) -> dict[str, Any]:
            return {
                "status": "rate_limited",
                "update_available": False,
                "current_version": current_version,
                "latest_version": None,
                "message": "更新服务请求过于频繁，请稍后再试。",
                "asset": None,
            }

    monkeypatch.setattr(launcher, "_load_storage_module", lambda _name: FakeRateLimited)
    assert launcher.main(["--check-update", "--data-dir", str(tmp_path / "data")]) == 0
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert report["status"] == "rate_limited"
    assert report["update_available"] is False


def test_launcher_prefs_roundtrip_and_mirror_resolution(
    launcher: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENVTS_MIRROR_MODE", raising=False)
    data_dir = tmp_path / "data"
    assert launcher.launcher_prefs_path(data_dir) == data_dir / "runtime" / "launcher_prefs.json"
    assert launcher.load_launcher_prefs(data_dir) == {
        "schema": 1,
        "mirror_mode": "auto",
        "skip_model_prompt": False,
    }
    assert not data_dir.exists()

    saved = launcher.save_launcher_prefs(
        data_dir, {"mirror_mode": "CN", "skip_model_prompt": True}
    )
    assert saved == {"schema": 1, "mirror_mode": "cn", "skip_model_prompt": True}
    on_disk = json.loads(
        (data_dir / "runtime" / "launcher_prefs.json").read_text(encoding="utf-8")
    )
    assert on_disk["mirror_mode"] == "cn"
    assert on_disk["skip_model_prompt"] is True

    (data_dir / "runtime" / "launcher_prefs.json").write_text("{broken", encoding="utf-8")
    assert launcher.load_launcher_prefs(data_dir)["mirror_mode"] == "auto"

    launcher.save_launcher_prefs(data_dir, {"mirror_mode": "cn", "skip_model_prompt": True})
    assert launcher.resolve_effective_mirror_mode(None, data_dir) == "cn"
    assert os.environ["OPENVTS_MIRROR_MODE"] == "cn"

    assert launcher.resolve_effective_mirror_mode("global", data_dir) == "global"
    assert launcher.load_launcher_prefs(data_dir)["mirror_mode"] == "global"
    assert launcher.load_launcher_prefs(data_dir)["skip_model_prompt"] is True

    monkeypatch.setenv("OPENVTS_MIRROR_MODE", "cn")
    assert launcher.resolve_effective_mirror_mode(None, data_dir) == "cn"

    updates = launcher.parse_pref_updates(["mirror_mode=auto", "skip_model_prompt=false"])
    assert updates == {"mirror_mode": "auto", "skip_model_prompt": False}
    with pytest.raises(ValueError):
        launcher.parse_pref_updates(["mirror_mode=fast"])
    with pytest.raises(ValueError):
        launcher.parse_pref_updates(["missing_equals"])


def _fake_downloader() -> SimpleNamespace:
    def readiness(tts_dir: Any, stt_dir: Any) -> dict[str, Any]:
        del tts_dir, stt_dir
        return {
            "tts_ready": False,
            "stt_ready": True,
            "vad_ready": True,
            "all_ready": False,
            "missing_bundles": [],
            "summary_zh": "说话声音未下载",
            "tts_status_zh": "未下载",
            "stt_status_zh": "已就绪",
        }

    return SimpleNamespace(
        BUNDLES_BY_ID={
            "kokoro": SimpleNamespace(
                label_zh="说话声音", kind="tts", target="tts", archive_size=1000
            ),
            "sensevoice": SimpleNamespace(
                label_zh="听音识别", kind="stt", target="stt", archive_size=2000
            ),
            "silero_vad": SimpleNamespace(
                label_zh="听音识别", kind="vad", target="stt", archive_size=500
            ),
        },
        get_voice_model_readiness=readiness,
    )


def test_launcher_cli_model_status_json(
    launcher: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("OPENVTS_MIRROR_MODE", raising=False)
    monkeypatch.setattr(launcher, "_load_storage_module", lambda _name: _fake_downloader())
    data_dir = tmp_path / "data"
    assert launcher.main(["--model-status", "--data-dir", str(data_dir)]) == 0
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["status"] == "ok"
    assert payload["tts_ready"] is False
    assert payload["stt_ready"] is True
    assert payload["vad_ready"] is True
    assert payload["all_ready"] is False
    assert payload["missing_bundles"] == []
    assert [bundle["id"] for bundle in payload["bundles"]] == [
        "sensevoice",
        "silero_vad",
    ]
    assert payload["tts_dir"] == str(data_dir / "tts_runtime")
    assert payload["stt_dir"] == str(data_dir / "models" / "stt")
    assert not data_dir.exists()


def test_launcher_cli_download_models_json_progress(
    launcher: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: dict[str, Any] = {}

    def fake_download(**kwargs: Any) -> dict[str, Any]:
        calls.update(kwargs)
        callback = kwargs["progress_callback"]
        callback("sensevoice", "听音识别", 50, 100, "downloading")
        callback("sensevoice", "听音识别", 100, 100, "done")
        return {
            "success": True,
            "cancelled": False,
            "downloaded": ["sensevoice"],
            "skipped": [],
            "failed": [],
            "readiness": {
                "tts_ready": True,
                "stt_ready": True,
                "vad_ready": True,
                "all_ready": True,
                "tts_status_zh": "已就绪",
                "stt_status_zh": "已就绪",
            },
            "message_zh": "听音识别模型已就绪！",
        }

    fake_module = SimpleNamespace(download_missing_voice_models=fake_download)
    monkeypatch.setattr(launcher, "_load_storage_module", lambda _name: fake_module)
    monkeypatch.setenv("OPENVTS_MIRROR_MODE", "cn")
    data_dir = tmp_path / "data"
    rc = launcher.main(
        [
            "--download-models",
            "--json-progress",
            "--bundles",
            "sensevoice,silero_vad",
            "--data-dir",
            str(data_dir),
        ]
    )
    assert rc == 0
    events = [
        json.loads(line)
        for line in capsys.readouterr().out.strip().splitlines()
        if line.strip()
    ]
    assert [event["type"] for event in events][0] == "status"
    assert any(event["type"] == "progress" for event in events)
    assert events[-1]["type"] == "done"
    assert events[-1]["success"] is True
    progress_events = [event for event in events if event["type"] == "progress"]
    assert progress_events[0]["bundle"] == "sensevoice"
    assert progress_events[0]["percent"] == 50.0
    assert progress_events[0]["mirror_mode"] == "cn"
    assert calls["only"] == "stt"
    assert calls["mirror_mode"] == "cn"
    assert Path(calls["tts_dir"]) == data_dir / "tts_runtime"
    assert Path(calls["stt_dir"]) == data_dir / "models" / "stt"


def test_launcher_dispatch_prefers_bundled_wheel_for_model_commands_only(
    launcher: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_dir = tmp_path / "data"
    events: list[str] = []
    monkeypatch.setenv("OPENVTS_MIRROR_MODE", "auto")
    monkeypatch.setattr(launcher, "_prefer_bundled_openvts_wheel", lambda: events.append("prefer"))
    monkeypatch.setattr(
        launcher,
        "build_model_status",
        lambda *_args, **_kwargs: events.append("model_status") or {"status": "ok"},
    )
    parser = launcher.build_parser()
    args = parser.parse_args(["--model-status", "--data-dir", str(data_dir)])
    assert launcher._dispatch_main(args, data_dir, True) == 0
    capsys.readouterr()
    assert events == ["prefer", "model_status"]

    events.clear()
    monkeypatch.setattr(
        launcher,
        "_sync_storage_migration",
        lambda *_args, **_kwargs: events.append("sync") or {},
    )
    monkeypatch.setattr(launcher, "_migration_blocker_info", lambda *_args, **_kwargs: (False, "", []))
    monkeypatch.setattr(
        launcher,
        "_run_download_models",
        lambda *_args, **_kwargs: events.append("download") or 0,
    )
    args = parser.parse_args(["--download-models", "--data-dir", str(data_dir)])
    assert launcher._dispatch_main(args, data_dir, True) == 0
    capsys.readouterr()
    assert events == ["prefer", "sync", "download"]

    events.clear()
    monkeypatch.setattr(launcher, "_runtime_ready", lambda: True)
    args = parser.parse_args(["--probe-ready", "--data-dir", str(data_dir)])
    assert launcher._dispatch_main(args, data_dir, True) == 0
    assert "prefer" not in events

    events.clear()
    monkeypatch.setattr(launcher, "_run_check_mode", lambda _data_dir: events.append("check") or 0)
    args = parser.parse_args(["--check", "--data-dir", str(data_dir)])
    assert launcher._dispatch_main(args, data_dir, True) == 0
    assert events == ["check"]

    events.clear()
    monkeypatch.setattr(launcher, "_is_portable_interpreter", lambda: True)
    monkeypatch.setattr(
        launcher,
        "maintain_runtime",
        lambda **_kwargs: events.append("maintain") or 0,
    )
    args = parser.parse_args(["--maintain", "--data-dir", str(data_dir)])
    assert launcher._dispatch_main(args, data_dir, True) == 0
    assert events == ["sync", "maintain"]


def test_launcher_download_models_human_progress_reports_probing_stage(
    launcher: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fake_download(**kwargs: Any) -> dict[str, Any]:
        callback = kwargs["progress_callback"]
        callback("sensevoice", "听音识别", 0, 0, "probing_sources")
        callback("sensevoice", "听音识别", 100, 100, "downloading")
        callback("sensevoice", "听音识别", 100, 100, "done")
        return {
            "success": True,
            "cancelled": False,
            "downloaded": ["sensevoice"],
            "skipped": [],
            "failed": [],
            "readiness": {
                "tts_ready": True,
                "stt_ready": True,
                "vad_ready": True,
                "all_ready": True,
                "tts_status_zh": "已就绪",
                "stt_status_zh": "已就绪",
            },
            "message_zh": "听音识别模型已就绪！",
        }

    fake_module = SimpleNamespace(download_missing_voice_models=fake_download)
    monkeypatch.setattr(launcher, "_load_storage_module", lambda _name: fake_module)
    rc = launcher._run_download_models(tmp_path / "data", json_progress=False)
    output = capsys.readouterr().out
    assert rc == 0
    assert "正在测速下载源，挑选最快线路…" in output


def test_launcher_model_bundle_selection(launcher: ModuleType) -> None:
    assert launcher.normalize_model_bundle_selection(None) == (
        ["sensevoice", "silero_vad"],
        "all",
    )
    assert launcher.normalize_model_bundle_selection("silero_vad,sensevoice") == (
        ["sensevoice", "silero_vad"],
        "stt",
    )
    assert launcher.normalize_model_bundle_selection("all")[1] == "all"
    with pytest.raises(ValueError):
        launcher.normalize_model_bundle_selection("unknown-bundle")


def test_launcher_cli_check_update_and_download_update(
    launcher: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("OPENVTS_MIRROR_MODE", raising=False)

    class FakeUpdaterCurrent:
        @staticmethod
        def check_for_update(current_version: str, **_kwargs: Any) -> dict[str, Any]:
            return {
                "status": "up_to_date",
                "update_available": False,
                "current_version": current_version,
                "latest_version": current_version,
                "message": "当前已是最新版本",
                "asset": None,
            }

    monkeypatch.setattr(launcher, "_load_storage_module", lambda _name: FakeUpdaterCurrent)
    data_dir = tmp_path / "data"
    assert launcher.main(["--check-update", "--data-dir", str(data_dir)]) == 0
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert report["status"] == "up_to_date"
    assert report["current_version"] == launcher.current_app_version()
    assert report["layout"] == "source"

    class FakeUpdaterDownload:
        @staticmethod
        def check_for_update(_current_version: str, **_kwargs: Any) -> dict[str, Any]:
            return {
                "status": "update_available",
                "update_available": True,
                "latest_version": "0.2.0",
                "asset": {
                    "name": "OpenVTS-Live-Setup-0.2.0.exe",
                    "url": "https://example.com/OpenVTS-Live-Setup-0.2.0.exe",
                    "sha256": "a" * 64,
                },
                "message": "发现新版本 0.2.0",
            }

        @staticmethod
        def download_update(
            asset: dict[str, Any], dest_dir: Any, **kwargs: Any
        ) -> dict[str, Any]:
            destination = Path(dest_dir)
            destination.mkdir(parents=True, exist_ok=True)
            target = destination / asset["name"]
            target.write_bytes(b"installer-bytes")
            callback = kwargs["progress_callback"]
            callback(4, 8)
            callback(8, 8)
            return {
                "path": str(target),
                "filename": target.name,
                "bytes": 8,
                "sha256": "a" * 64,
                "verified_sha256": True,
            }

    monkeypatch.setattr(launcher, "_load_storage_module", lambda _name: FakeUpdaterDownload)
    rc = launcher.main(["--download-update", "--json-progress", "--data-dir", str(data_dir)])
    assert rc == 0
    events = [
        json.loads(line)
        for line in capsys.readouterr().out.strip().splitlines()
        if line.strip()
    ]
    assert events[-1]["type"] == "done"
    assert events[-1]["success"] is True
    assert events[-1]["version"] == "0.2.0"
    downloaded = Path(events[-1]["path"])
    assert downloaded.is_file()
    assert downloaded.parent == data_dir / "runtime" / "updates"

    class FakeUpdaterOffline:
        @staticmethod
        def check_for_update(_current_version: str, **_kwargs: Any) -> dict[str, Any]:
            return {
                "status": "offline",
                "update_available": False,
                "latest_version": None,
                "message": "暂时无法连接更新服务，请检查网络后再试。",
                "asset": None,
            }

    monkeypatch.setattr(launcher, "_load_storage_module", lambda _name: FakeUpdaterOffline)
    assert launcher.main(["--check-update", "--data-dir", str(data_dir)]) == 0
    offline_report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert offline_report["status"] == "offline"
    assert offline_report["update_available"] is False


def test_launcher_cli_set_prefs(
    launcher: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("OPENVTS_MIRROR_MODE", raising=False)
    data_dir = tmp_path / "data"
    rc = launcher.main(
        [
            "--set-prefs",
            "mirror_mode=cn",
            "--set-prefs",
            "skip_model_prompt=true",
            "--data-dir",
            str(data_dir),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["status"] == "ok"
    assert payload["prefs"]["mirror_mode"] == "cn"
    assert payload["prefs"]["skip_model_prompt"] is True
    prefs = launcher.load_launcher_prefs(data_dir)
    assert prefs["mirror_mode"] == "cn"
    assert prefs["skip_model_prompt"] is True


@pytest.mark.skipif(os.name != "nt", reason="Windows native message boxes only")
def test_launcher_hide_splash_event_signaled_before_dialogs(
    launcher: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    order: list[str] = []
    monkeypatch.setattr(launcher, "signal_hide_splash", lambda: order.append("hide") or True)
    monkeypatch.setattr(
        launcher,
        "_win32_message_box",
        lambda *_args: order.append("popup") or launcher.IDYES,
    )
    launcher.show_error_popup("启动失败测试")
    assert order == ["hide", "popup"]

    order.clear()
    confirmed = launcher.ask_restart_confirmation(1234, interactive="gui")
    assert confirmed is True
    assert order == ["hide", "popup"]


@pytest.mark.skipif(os.name != "nt", reason="Windows named events only")
def test_launcher_signal_hide_splash_sets_real_named_event(
    launcher: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create_event = kernel32.CreateEventW
    create_event.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p]
    create_event.restype = ctypes.c_void_p
    wait_for = kernel32.WaitForSingleObject
    wait_for.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    wait_for.restype = ctypes.c_uint
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = [ctypes.c_void_p]
    close_handle.restype = ctypes.c_int

    name = f"Local\\OpenVTS_Test_Hide_{os.getpid()}_{uuid.uuid4().hex}"
    handle = create_event(None, 1, 0, name)
    assert handle
    try:
        monkeypatch.setenv("OPENVTS_HIDE_SPLASH_EVENT", name)
        assert launcher.signal_hide_splash() is True
        assert wait_for(handle, 100) == 0
    finally:
        close_handle(handle)


# ---------------------------------------------------------------------------
# AgentGuideCard packaged integration
# ---------------------------------------------------------------------------


def test_agent_guide_card_packaged_skill_and_mcp_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_root = tmp_path / "install"
    skill = app_root / "skills" / "openvts-live" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("# skill", encoding="utf-8")
    python_exe = app_root / "runtime" / "python" / "python.exe"
    python_exe.parent.mkdir(parents=True)
    python_exe.write_bytes(b"fake-python")

    monkeypatch.delenv("OPENVTS_APP_ROOT", raising=False)
    resolved, exists = resolve_skill_path()
    assert exists is True
    assert resolved == (ROOT / "skills" / "openvts-live" / "SKILL.md").resolve()

    monkeypatch.setenv("OPENVTS_APP_ROOT", str(app_root))
    resolved_packaged, exists_packaged = resolve_skill_path()
    assert exists_packaged is True
    assert resolved_packaged == skill.resolve()

    repo = SimpleNamespace(base_dir=app_root / "data")
    command = build_mcp_command(repo)
    assert command == (
        f'"{python_exe.resolve()}" -m openvts_live.cli mcp '
        f'--data-dir "{repo.base_dir.resolve()}"'
    )

    monkeypatch.delenv("OPENVTS_APP_ROOT", raising=False)
    dev_command = build_mcp_command(repo)
    assert dev_command.startswith('openvts-live mcp --data-dir "')

    monkeypatch.setenv("OPENVTS_APP_ROOT", str(app_root))
    (app_root / "runtime" / "python" / "python.exe").unlink()
    fallback_command = build_mcp_command(repo)
    assert fallback_command.startswith("openvts-live mcp --data-dir ")


def test_agent_guide_card_quote_arg_escapes_trailing_backslashes() -> None:
    assert _quote_arg("C:\\a b\\") == '"C:\\a b\\\\"'
    assert _quote_arg("C:\\path\\") == '"C:\\path\\\\"'
    assert _quote_arg("C:\\path") == '"C:\\path"'
    assert _quote_arg('a "b" c') == '"a \\"b\\" c"'
    assert _quote_arg("") == '""'
    assert _quote_arg("plain") == '"plain"'


# ---------------------------------------------------------------------------
# build_windows_release helpers
# ---------------------------------------------------------------------------


def test_build_release_manifest_and_layout_checks(
    builder: ModuleType, tmp_path: Path
) -> None:
    manifest = builder.generate_release_manifest(
        "0.2.0", build_timestamp="2026-12-23T00:00:00Z"
    )
    assert manifest["schema"] == 1
    assert manifest["version"] == "0.2.0"
    assert manifest["layout"] == "packaged"
    assert manifest["build_timestamp"] == "2026-12-23T00:00:00Z"
    assert manifest["python_executable"] == "runtime/python/python.exe"
    assert manifest["flavor"] == "lite"
    assert manifest["update"]["lite_installer_asset"] == "NakaLive-Lite-Setup-0.2.0.exe"
    assert "installer_asset" not in manifest["update"]
    assert "portable_asset" not in manifest["update"]
    assert manifest["update"]["releases_api_url"].startswith("https://api.github.com/repos/")

    full_manifest = builder.generate_release_manifest(
        "0.2.0", build_timestamp="2026-12-23T00:00:00Z", flavor="full"
    )
    assert full_manifest["flavor"] == "full"
    assert full_manifest["update"]["installer_asset"] == "NakaLive-Setup-0.2.0.exe"
    assert full_manifest["update"]["portable_asset"] == "NakaLive-0.2.0-win64-portable.zip"
    assert full_manifest["update"]["lite_installer_asset"] == "NakaLive-Lite-Setup-0.2.0.exe"

    release_dir = tmp_path / "NakaLive"
    release_dir.mkdir()
    for name in ("NakaLive.exe", "data", "skills", "runtime"):
        entry = release_dir / name
        if name.endswith(".exe"):
            entry.write_bytes(b"exe")
        else:
            entry.mkdir()
    assert builder.verify_release_root(release_dir) == []

    (release_dir / "stray.txt").write_text("nope", encoding="utf-8")
    problems = builder.verify_release_root(release_dir)
    assert any("unexpected root items" in item for item in problems)

    data_dir = tmp_path / "clean_data"
    data_dir.mkdir()
    assert builder.audit_clean_data_dir(data_dir) == []
    (data_dir / "config.yaml").write_text("api_key: secret\n", encoding="utf-8")
    assert builder.audit_clean_data_dir(data_dir)

    empty_release = tmp_path / "empty_release"
    empty_release.mkdir()
    assert builder.verify_release_root(empty_release)


def test_build_release_trim_rules_and_staged_runtime_trim(
    builder: ModuleType, tmp_path: Path
) -> None:
    trim_cases = [
        "Lib/site-packages/PySide6/Qt6WebEngineCore.dll",
        "Lib/site-packages/PySide6/QtWebEngineCore.pyd",
        "Lib/site-packages/PySide6/Qt6Quick.dll",
        "Lib/site-packages/PySide6/qml/QtQuick/foo.qml",
        "Lib/site-packages/PySide6/resources/qtwebengine_resources.pak",
        "Lib/site-packages/PySide6/translations/qtbase_zh_CN.qm",
        "Lib/site-packages/PySide6/designer.exe",
        "Lib/site-packages/qfluentwidgets/__pycache__/x.cpython-311.pyc",
        "Lib/site-packages/numpy/tests/test_numpy.py",
        "Lib/site-packages/pip/_internal/__pycache__/a.pyc",
    ]
    keep_cases = [
        "Lib/site-packages/PySide6/Qt6Core.dll",
        "Lib/site-packages/PySide6/Qt6Gui.dll",
        "Lib/site-packages/PySide6/Qt6Widgets.dll",
        "Lib/site-packages/PySide6/Qt6Svg.dll",
        "Lib/site-packages/PySide6/QtSvg.pyd",
        "Lib/site-packages/PySide6/QtCore.pyd",
        "Lib/site-packages/qfluentwidgets/__init__.py",
        "Lib/site-packages/openvts_live/storage/updater.py",
        "Lib/site-packages/pip/__init__.py",
        "python311.dll",
    ]
    for rel in trim_cases:
        assert builder.should_trim(rel) is True, rel
    for rel in keep_cases:
        assert builder.should_trim(rel) is False, rel

    staged = tmp_path / "runtime" / "python"
    site = staged / "Lib" / "site-packages"
    (site / "PySide6" / "qml").mkdir(parents=True)
    (site / "PySide6" / "qml" / "x.qml").write_text("qml", encoding="utf-8")
    (site / "PySide6" / "doc").mkdir(parents=True)
    (site / "PySide6" / "include").mkdir(parents=True)
    (site / "PySide6" / "translations").mkdir(parents=True)
    (site / "PySide6" / "resources").mkdir(parents=True)
    (site / "PySide6" / "resources" / "qtwebengine_resources.pak").write_bytes(b"r" * 128)
    (site / "PySide6" / "Qt6WebEngineCore.dll").write_bytes(b"0" * 2048)
    (site / "PySide6" / "Qt6Core.dll").write_bytes(b"1" * 1024)
    (site / "PySide6" / "Qt6Svg.dll").write_bytes(b"2" * 512)
    (site / "qfluentwidgets" / "__pycache__").mkdir(parents=True)
    (site / "qfluentwidgets" / "__pycache__" / "x.pyc").write_bytes(b"3" * 256)
    (site / "qfluentwidgets" / "__init__.py").write_text("# keep", encoding="utf-8")
    (staged / "python311.dll").write_bytes(b"4" * 4096)

    stats = builder.trim_staged_runtime(staged)
    assert stats["before_bytes"] > stats["after_bytes"]
    assert stats["freed_bytes"] > 0
    assert not (site / "PySide6" / "Qt6WebEngineCore.dll").exists()
    assert not (site / "PySide6" / "qml").exists()
    assert not (site / "PySide6" / "doc").exists()
    assert not (site / "PySide6" / "include").exists()
    assert not (site / "PySide6" / "translations").exists()
    assert not (site / "PySide6" / "resources").exists()
    assert stats["pruned_empty_dirs"] >= 4
    assert not (site / "qfluentwidgets" / "__pycache__").exists()
    assert (site / "PySide6" / "Qt6Core.dll").is_file()
    assert (site / "PySide6" / "Qt6Svg.dll").is_file()
    assert (site / "qfluentwidgets" / "__init__.py").is_file()
    assert (staged / "python311.dll").is_file()

    with pytest.raises(ValueError):
        builder.trim_staged_runtime(builder.DEFAULT_PYTHON_SOURCE)


def test_build_release_portable_zip_and_version_info(
    builder: ModuleType, tmp_path: Path
) -> None:
    release_dir = tmp_path / "NakaLive"
    (release_dir / "data").mkdir(parents=True)
    (release_dir / "skills" / "openvts-live").mkdir(parents=True)
    (release_dir / "runtime" / "app").mkdir(parents=True)
    (release_dir / "NakaLive.exe").write_bytes(b"exe")
    (release_dir / "skills" / "openvts-live" / "SKILL.md").write_text("# skill", encoding="utf-8")
    (release_dir / "runtime" / "app" / "release_manifest.json").write_text("{}", encoding="utf-8")

    zip_path = tmp_path / "NakaLive-0.1.0-win64-portable.zip"
    info = builder.build_portable_zip(release_dir, zip_path)
    assert info["path"] == str(zip_path)
    assert info["file_count"] == 3
    assert builder.verify_portable_zip(zip_path) == []
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
    assert "NakaLive/data/" in names
    assert "NakaLive/NakaLive.exe" in names

    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as archive:
        archive.writestr("OpenVTS-Live/OpenVTS-Live.exe", b"exe")
        archive.writestr("OpenVTS-Live/stray.txt", b"stray")
        archive.writestr("other-root.txt", b"other")
    problems = builder.verify_portable_zip(bad_zip)
    assert problems
    assert any("unexpected zip root" in item for item in problems)

    version_file = builder.generate_version_info(tmp_path / "VersionInfo.cs", "1.2.3")
    content = version_file.read_text(encoding="utf-8")
    assert '[assembly: AssemblyVersion("1.2.3.0")]' in content
    assert '[assembly: AssemblyInformationalVersion("1.2.3")]' in content
    assert builder.read_project_version(ROOT / "pyproject.toml") == "0.7.13"


def test_build_release_find_tools(
    builder: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if os.name == "nt":
        csc = builder.find_csc()
        assert csc.is_file()
    assert not hasattr(builder, "find_iscc")
    makensis = builder.find_makensis()
    if makensis is not None:
        assert makensis.is_file()
        assert makensis.name.lower() == "makensis.exe"
    fake = tmp_path / "makensis.exe"
    fake.write_bytes(b"fake-makensis")
    assert builder.find_makensis(str(fake)) == fake
    monkeypatch.setenv("NSIS_HOME", str(tmp_path))
    assert builder.find_makensis() == fake
    monkeypatch.delenv("NSIS_HOME", raising=False)
    monkeypatch.setenv("OPENVTS_MAKENSIS_PATH", str(fake))
    assert builder.find_makensis() == fake


def test_build_release_manifest_assets_and_sha256sums(
    builder: ModuleType, tmp_path: Path
) -> None:
    dist_dir = tmp_path / "dist"
    build_dir = tmp_path / "build"
    dist_dir.mkdir()
    build_dir.mkdir()
    installer = dist_dir / "NakaLive-Setup-0.1.0.exe"
    portable = dist_dir / "NakaLive-0.1.0-win64-portable.zip"
    installer.write_bytes(b"installer-bytes")
    portable.write_bytes(b"portable-bytes")

    installer_asset = builder.build_asset_entry(
        installer, name=installer.name, kind="installer", version="0.1.0"
    )
    portable_asset = builder.build_asset_entry(
        portable, name=portable.name, kind="portable", version="0.1.0"
    )
    assert installer_asset["sha256"] == hashlib.sha256(b"installer-bytes").hexdigest()
    assert installer_asset["size"] == len(b"installer-bytes")
    assert installer_asset["url"] == (
        "https://github.com/OpenVTS-Live/OpenVTS-Live/releases/download/"
        "v0.1.0/NakaLive-Setup-0.1.0.exe"
    )
    assert portable_asset["kind"] == "portable"

    metadata = builder.write_release_metadata(
        build_dir=build_dir, dist_dir=dist_dir, version="0.1.0"
    )
    manifest = json.loads((build_dir / "release_manifest.json").read_text(encoding="utf-8"))
    assert manifest["version"] == "0.1.0"
    assert len(manifest["assets"]) == 2
    assert manifest["installer"]["sha256"] == installer_asset["sha256"]
    assert manifest["installer"]["size"] == len(b"installer-bytes")
    assert manifest["portable"]["sha256"] == portable_asset["sha256"]
    assert manifest["update"]["release_base_url"].endswith("/releases/download/v0.1.0")
    sums_text = (build_dir / "SHA256SUMS.txt").read_text(encoding="utf-8")
    assert f"{installer_asset['sha256']}  {installer.name}" in sums_text
    assert f"{portable_asset['sha256']}  {portable.name}" in sums_text
    assert metadata["manifest_path"] == str(build_dir / "release_manifest.json")

    dist_manifest = json.loads((dist_dir / "release_manifest.json").read_text(encoding="utf-8"))
    assert dist_manifest == manifest
    dist_sums = (dist_dir / "SHA256SUMS.txt").read_text(encoding="utf-8")
    assert f"{installer_asset['sha256']}  {installer.name}" in dist_sums
    assert f"{portable_asset['sha256']}  {portable.name}" in dist_sums
    assert metadata["dist_manifest_path"] == str(dist_dir / "release_manifest.json")
    assert metadata["dist_sha256sums_path"] == str(dist_dir / "SHA256SUMS.txt")

    plain = builder.generate_release_manifest("0.1.0")
    assert "assets" not in plain


def test_build_release_layout_problem_detection(builder: ModuleType) -> None:
    def control(
        left: int,
        top: int,
        right: int,
        bottom: int,
        *,
        text: str = "",
        cls: str = "Window",
    ) -> dict[str, Any]:
        return {
            "class": cls,
            "text": text,
            "left": left,
            "top": top,
            "right": right,
            "bottom": bottom,
            "width": right - left,
            "height": bottom - top,
            "visible": True,
        }

    valid = {
        1: [
            control(20, 76, 620, 180),
            control(20, 194, 620, 344),
            control(24, 360, 250, 380, text="状态"),
            control(356, 350, 526, 390, text="启动 OpenVTS-Live", cls="BUTTON"),
            control(536, 350, 620, 390, text="关闭", cls="BUTTON"),
        ]
    }
    assert builder.find_layout_problems((640, 420), valid) == []

    overlapping = {
        1: [
            control(20, 76, 620, 180),
            control(20, 76, 620, 226),
        ]
    }
    problems = builder.find_layout_problems((640, 400), overlapping)
    assert any(item.startswith("overlap:") for item in problems)

    out_of_bounds = {1: [control(20, 76, 700, 180)]}
    problems = builder.find_layout_problems((640, 400), out_of_bounds)
    assert any(item.startswith("out-of-bounds:") for item in problems)

    bad_margin = {1: [control(552, 350, 636, 390, text="关闭", cls="BUTTON")]}
    problems = builder.find_layout_problems((640, 420), bad_margin)
    assert any(item.startswith("right-margin:") for item in problems)


def _resolve_live_launcher_exe() -> Path | None:
    """Resolve configurable local NakaLive.exe launcher for live Windows audits."""
    raw_exe = os.environ.get("OPENVTS_TEST_LAUNCHER_EXE", "").strip()
    if raw_exe:
        candidate = Path(raw_exe)
        return candidate if candidate.is_file() else None
    raw_dir = os.environ.get("OPENVTS_TEST_RELEASE_DIR", "").strip()
    if raw_dir:
        candidate = Path(raw_dir) / "NakaLive.exe"
        return candidate if candidate.is_file() else None
    default_candidate = ROOT / "dist" / "NakaLive" / "NakaLive.exe"
    return default_candidate if default_candidate.is_file() else None


@pytest.mark.skipif(os.name != "nt", reason="Windows-only desktop artifacts")
def test_live_manager_layout_audit_on_dist(builder: ModuleType) -> None:
    exe = _resolve_live_launcher_exe()
    if exe is None:
        pytest.skip(
            "set OPENVTS_TEST_LAUNCHER_EXE or build dist/NakaLive/NakaLive.exe for live launcher audit"
        )
    manage = builder.audit_manager_layout(exe, mode="manage", timeout=25.0)
    assert manage["ok"] is True, manage.get("problems")
    assert manage["controls"] >= 8
    prompt = builder.audit_manager_layout(exe, mode="prompt", timeout=25.0)
    assert prompt["ok"] is True, prompt.get("problems")
    assert prompt["controls"] >= 8


@pytest.mark.skipif(os.name != "nt", reason="Windows-only desktop artifacts")
def test_live_native_launcher_preserves_mirror_env_and_precedence(tmp_path: Path) -> None:
    exe = _resolve_live_launcher_exe()
    if exe is None:
        pytest.skip(
            "set OPENVTS_TEST_LAUNCHER_EXE or build dist/NakaLive/NakaLive.exe for live launcher audit"
        )
    data_dir = tmp_path / "data"
    env = dict(os.environ)
    env["OPENVTS_MIRROR_MODE"] = "cn"
    env.pop("OPENVTS_GITHUB_MIRROR", None)

    def run_model_status(
        *extra_args: str, custom_env: dict[str, str] | None = None
    ) -> dict[str, Any]:
        result = subprocess.run(
            [str(exe), "--model-status", "--data-dir", str(data_dir), *extra_args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            env=custom_env or env,
        )
        assert result.returncode == 0, result.stderr
        lines = [line for line in result.stdout.splitlines() if line.strip()]
        return json.loads(lines[-1])

    # No prefs file: caller env OPENVTS_MIRROR_MODE=cn must be preserved.
    payload = run_model_status()
    assert payload["mirror_mode"] == "cn"
    assert not (data_dir / "runtime" / "launcher_prefs.json").exists()

    # Saved prefs file with a valid mirror_mode beats the process env.
    prefs_path = data_dir / "runtime" / "launcher_prefs.json"
    prefs_path.parent.mkdir(parents=True, exist_ok=True)
    prefs_path.write_text(
        json.dumps({"schema": 1, "mirror_mode": "global", "skip_model_prompt": False}),
        encoding="utf-8",
    )
    assert run_model_status()["mirror_mode"] == "global"

    # CLI --mirror-mode beats saved prefs and persists the new value.
    cli_payload = run_model_status("--mirror-mode", "auto")
    assert cli_payload["mirror_mode"] == "auto"
    saved = json.loads(prefs_path.read_text(encoding="utf-8"))
    assert saved["mirror_mode"] == "auto"


def test_nsis_installer_script_contract() -> None:
    installer_dir = ROOT / "packaging" / "windows" / "installer"
    nsi_path = installer_dir / "OpenVTS-Live.nsi"
    raw = nsi_path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")

    assert not list(installer_dir.glob("*.iss"))
    assert not list(installer_dir.glob("*.isl"))
    assert "Inno Setup" not in text

    assert "Unicode True" in text
    assert "RequestExecutionLevel user" in text
    assert 'CRCCheck "on"' in text
    assert "SetCompressor /SOLID lzma" in text
    assert '!include "MUI2.nsh"' in text
    assert '!include "FileFunc.nsh"' in text
    assert '!include "LogicLib.nsh"' in text

    page_order = [
        "!insertmacro MUI_PAGE_WELCOME",
        "!insertmacro MUI_PAGE_LICENSE",
        "!insertmacro MUI_PAGE_DIRECTORY",
        "!insertmacro MUI_PAGE_INSTFILES",
        "!insertmacro MUI_PAGE_FINISH",
    ]
    positions = [text.index(page) for page in page_order]
    assert positions == sorted(positions)
    assert "!insertmacro MUI_UNPAGE_CONFIRM" in text
    assert "!insertmacro MUI_UNPAGE_INSTFILES" in text
    assert "MUI_WELCOMEPAGE_TITLE" in text
    assert "MUI_WELCOMEPAGE_TEXT" in text
    assert 'MUI_FINISHPAGE_RUN "$INSTDIR\\${PRODUCT_EXE_NAME}"' in text
    assert "MUI_FINISHPAGE_RUN_TEXT" in text
    assert '!insertmacro MUI_LANGUAGE "SimpChinese"' in text

    # BugCode_taskkill.nsi rule: version metadata MUST appear after MUI_LANGUAGE.
    lang_pos = text.index('!insertmacro MUI_LANGUAGE "SimpChinese"')
    for token in (
        "VIProductVersion",
        '"ProductName"',
        '"Comments"',
        '"CompanyName"',
        '"LegalCopyright"',
        '"FileDescription"',
        '"FileVersion"',
        '"ProductVersion"',
    ):
        assert text.index(token) > lang_pos, token
    assert 'VIProductVersion "${PRODUCT_VERSION_4}"' in text
    assert (
        'VIAddVersionKey /LANG=${LANG_SimpChinese} "ProductName" "NakaLive 安装程序"'
        in text
    )
    assert (
        'VIAddVersionKey /LANG=${LANG_SimpChinese} "FileDescription" "NakaLive 安装程序"'
        in text
    )

    assert 'InstallDir "$LOCALAPPDATA\\Programs\\NakaLive"' in text
    assert 'InstallDirRegKey HKCU "${PRODUCT_UNINST_KEY}" "InstallLocation"' in text
    assert '!define PRODUCT_UNINST_ROOT_KEY "HKCU"' in text
    assert 'WriteRegStr HKCU "${PRODUCT_DIR_REGKEY}" "" "$INSTDIR\\${PRODUCT_EXE_NAME}"' in text
    assert 'DeleteRegKey HKCU "${PRODUCT_UNINST_KEY}"' in text
    assert 'Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\NakaLive' in text
    assert 'Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\OpenVTS-Live' in text
    for reg_value in (
        "DisplayName",
        "DisplayVersion",
        "Publisher",
        "DisplayIcon",
        "InstallLocation",
        "UninstallString",
        "QuietUninstallString",
        "NoModify",
        "NoRepair",
        "EstimatedSize",
    ):
        assert f'"{reg_value}"' in text
    assert "NakaLive 更新与环境管理.lnk" in text
    assert "卸载 NakaLive.lnk" in text
    assert "--manage" in text
    assert 'CreateShortCut "$DESKTOP\\NakaLive.lnk"' in text
    assert 'Delete "$DESKTOP\\OpenVTS-Live.lnk"' not in text
    assert 'Delete "$DESKTOP\\NakaLive.lnk"' not in text
    assert "-InstallPreflight" in text
    assert "-UninstallRemoveOwnedShortcutsForInstall" in text
    assert "-UninstallRemoveOwnedShortcuts" in text
    assert 'WriteUninstaller "$INSTDIR\\uninst.exe"' in text

    # Upgrade safety: never recursively clear runtime/skills or data; stage new payload,
    # let the manifest-aware helper merge/backup conflicts, then clean stale official files.
    assert 'RMDir /r "$INSTDIR\\runtime"' not in text
    assert 'RMDir /r "$INSTDIR\\skills"' not in text
    assert "!macro OpenVtsUpgradePayload" in text
    assert "Function CheckInstallPathNoReparse" in text
    assert "Call CheckInstallPathNoReparse" in text
    assert "!insertmacro OpenVtsUpgradePayload" in text
    assert "-UpgradeMergeInstallRoot" in text
    assert "-UpgradeMergeSourceRoot" in text
    assert "-UpgradeMergeFlagFile" in text
    assert "-UninstallRemoveProgramRoot" in text
    assert "!define MUI_PAGE_CUSTOMFUNCTION_LEAVE un.UnConfirmPageLeave" in text

    # Uninstall data handling: exact /DELETEUSERDATA token, default keep (DEFBUTTON2 / IDNO).
    assert "/DELETEUSERDATA" in text
    assert "${GetParameters}" in text
    assert 'StrCmp $R4 "/DELETEUSERDATA" un_du_found' in text
    assert text.count('RMDir /r "$INSTDIR\\data"') == 2
    assert "MB_ICONQUESTION|MB_YESNO|MB_DEFBUTTON2" in text
    assert "IDNO un_data_prompt_done" in text
    assert 'FindFirst $0 $1 "$INSTDIR\\data\\*"' in text
    assert 'StrCmp $1 "." un_data_find_next' in text
    assert "FindNext $0 $1" in text
    assert 'RMDir "$INSTDIR"' in text

    # P2-5: parse helper preserves $R4..$R9.
    for reg in ("$R4", "$R5", "$R6", "$R7", "$R8", "$R9"):
        assert f"Push {reg}" in text
        assert f"Pop {reg}" in text

    # P1-1: no .cmd batch / nested cmd.exe; detached hidden PowerShell via EncodedCommand.
    code_lines = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith(";")
    )
    assert "openvts_uninst_cleanup.cmd" not in text
    assert "cmd.exe" not in code_lines.lower()
    assert "-EncodedCommand" in text
    assert "-WindowStyle Hidden" in text
    assert "Exec '\"$SYSDIR\\WindowsPowerShell\\v1.0\\powershell.exe\"" in text
    b64_match = re.search(r'!define OPENVTS_CLEANUP_PS_B64 "([A-Za-z0-9+/=]+)"', text)
    assert b64_match is not None
    cleanup_script = base64.b64decode(b64_match.group(1)).decode("utf-16-le")
    assert "Start-Sleep -Milliseconds 1200" in cleanup_script
    assert "Remove-Item -LiteralPath (Join-Path $d 'uninst.exe') -Force" in cleanup_script
    assert "(Get-ChildItem -LiteralPath $d -Force | Measure-Object).Count -eq 0" in cleanup_script
    assert "Remove-Item -LiteralPath $d -Force" in cleanup_script
    assert "-Recurse" not in cleanup_script
    assert "RMDir /r" not in cleanup_script

    # P2-1: install-dir-scoped PowerShell process sweep; no FindWindow Z-order or global taskkill.
    assert "--shutdown-instance" in text
    assert "instance.json" in text
    assert "OPENVTS_INSTDIR" in text
    assert "FindWindow" not in text
    assert "TrimEnd([char[]](92,47))" in text
    assert "OPENVTS_PROC_NAME" in text
    assert "OPENVTS_PY_PATTERN" in text
    assert "Get-CimInstance Win32_Process" in text
    assert "ExecutablePath.StartsWith" in text
    assert "Stop-Process -Id $$_.ProcessId -Force" in text
    assert "$$_.ProcessId -ne $$PID" in text
    assert "taskkill /IM" not in text
    assert "/IM " not in text

    # P2-2: drive-root / non-OpenVTS install dir sanity guards.
    assert "Function .onVerifyInstDir" in text
    assert "un_inst_sanity_ok" in text
    assert "un_inst_abort" in text
    assert 'RMDir /r "$INSTDIR\\runtime"' not in text
    assert 'RMDir /r "$INSTDIR\\skills"' not in text
    assert "StrLen $0 $INSTDIR" in text
    assert "${If} $0 <= 3" in text

    # Upgrade detection allows choosing a new install directory and writes a safe migration handoff.
    assert "Function .onInit" in text
    assert "!macro CheckExistingInstallCandidate suffix" in text
    assert "!insertmacro CheckExistingInstallCandidate ovts_cand_uninst" in text
    assert "!insertmacro CheckExistingInstallCandidate ovts_cand_apppath" in text
    assert "!insertmacro CheckExistingInstallCandidate ovts_cand_appdef" in text
    assert 'ReadRegStr $0 HKCU "${PRODUCT_UNINST_KEY}" "InstallLocation"' in text
    assert 'ReadRegStr $PrevVersion HKCU "${PRODUCT_UNINST_KEY}" "DisplayVersion"' in text
    assert "StrCpy $IsUpgrade 1" in text
    assert 'StrCpy $ExistingInstDir "$0"' in text
    assert 'StrCpy $INSTDIR "$0"' in text
    assert "Page custom ChangelogPageCreate ChangelogPageLeave" in text
    assert text.index("!insertmacro MUI_PAGE_LICENSE") < text.index(
        "Page custom ChangelogPageCreate ChangelogPageLeave"
    ) < text.index("!insertmacro MUI_PAGE_DIRECTORY")
    assert '!define CHANGELOG_FILE "..\\CHANGELOG.txt"' in text
    assert 'File /oname=$PLUGINSDIR\\changelog.txt "${CHANGELOG_FILE}"' in text
    assert "MultiByteToWideChar(i 65001" in text
    assert "SendMessage $ChangelogEdit ${EM_SETLIMITTEXT} 262144 0" in text
    assert "Function DirectoryPageShow" in text
    assert "EnableWindow $mui.DirectoryPage.Directory 0" not in text
    assert "EnableWindow $mui.DirectoryPage.BrowseButton 0" not in text
    assert "新的安装目录" in text
    assert 'SendMessage $0 ${WM_SETTEXT} 0 "STR:升级(&U)"' in text
    assert "Function DirectoryPageLeave" in text
    assert 'StrCpy $INSTDIR "$ExistingInstDir"' not in text
    assert "installer_handoff.ini" in text
    assert 'WriteRegStr HKCU "Software\\OpenVTS-Live" "PreservedDataDir"' in text
    assert 'WriteRegStr HKCU "Software\\OpenVTS-Live" "PreviousInstallDir"' in text
    assert "更新日志" in text
    assert '!define VERSION "0.7.13"' in text
    assert '!define VERSION_4 "0.7.13.0"' in text
    changelog_path = ROOT / "packaging" / "windows" / "CHANGELOG.txt"
    assert changelog_path.is_file()
    changelog_text = changelog_path.read_text(encoding="utf-8")
    assert "v0.7.7" in changelog_text
    assert "v0.7.6" in changelog_text
    assert "v0.7.5" in changelog_text
    assert "v0.7.4" in changelog_text
    assert "v0.7.3" in changelog_text
    assert "v0.7.2" in changelog_text
    assert "v0.7.1" in changelog_text
    assert "v0.7.0" in changelog_text
    assert "v0.6.1" in changelog_text
    assert "v0.6.0" in changelog_text
    assert "v0.5.1" in changelog_text
    assert "v0.5.0" in changelog_text
    assert "v0.4.0" in changelog_text
    assert "v0.3.1" in changelog_text
    assert "v0.3.0" in changelog_text
    assert "v0.2.3" in changelog_text
    assert "v0.2.2" in changelog_text
    assert "v0.2.1" in changelog_text
    assert "v0.2.0" in changelog_text
    assert "v0.1.2" in changelog_text
    assert "v0.1.1" in changelog_text
    assert "v0.1.0" in changelog_text


def test_release_version_metadata_aligned_075(builder: ModuleType) -> None:
    assert builder.read_project_version(ROOT / "pyproject.toml") == "0.7.13"
    assert '__version__ = "0.7.13"' in (
        ROOT / "src" / "openvts_live" / "__init__.py"
    ).read_text(encoding="utf-8")
    launcher_text = (
        ROOT / "packaging" / "windows" / "launcher" / "OpenVTSLauncher.cs"
    ).read_text(encoding="utf-8")
    assert 'return "0.7.13";' in launcher_text
    installer_text = (
        ROOT / "packaging" / "windows" / "installer" / "OpenVTS-Live.nsi"
    ).read_text(encoding="utf-8-sig")
    assert '!define VERSION "0.7.13"' in installer_text
    assert '!define VERSION_4 "0.7.13.0"' in installer_text
    changelog_text = (ROOT / "packaging" / "windows" / "CHANGELOG.txt").read_text(
        encoding="utf-8-sig"
    )
    assert "v0.7.13（2027-01-02）" in changelog_text
    assert "v0.7.12（2027-01-02）" in changelog_text
    assert "v0.7.11（2027-01-01）" in changelog_text
    assert "v0.7.10（2026-12-31）" in changelog_text
    assert "v0.7.9（2026-12-31）" in changelog_text
    assert "v0.7.7（2026-12-29）" in changelog_text
    assert "v0.7.6（2026-12-28）" in changelog_text
    assert "v0.7.5（2026-12-28）" in changelog_text
    assert "v0.7.4（2026-12-28）" in changelog_text


def test_bootstrap_portable_workspace_and_hardening() -> None:
    ps1_bytes = (ROOT / "scripts" / "bootstrap_portable.ps1").read_bytes()
    assert ps1_bytes.startswith(b"\xef\xbb\xbf")
    ps1_text = ps1_bytes.decode("utf-8-sig")
    assert "[Console]::OutputEncoding = $Utf8NoBom" in ps1_text
    assert "IsWorkspaceWrapper" in ps1_text
    assert "$WorkspaceRoot" in ps1_text
    assert "'workspace'" in ps1_text
    assert "-PathType Container" in ps1_text
    assert "-PathType Leaf" in ps1_text
    assert "$SrcRel" in ps1_text
    assert "..\\src" in ps1_text
    # P1-1 regression: bootstrap writes wheel SHA-256 stamp after installing bundled wheel.
    assert "Get-Sha256Hex -Path $BundledWheel.FullName" in ps1_text
    assert ".openvts_wheel_sha256" in ps1_text
    assert "[System.IO.File]::WriteAllText($wheelStampPath, $wheelSha, $Utf8NoBom)" in ps1_text

    launcher_cs = (
        ROOT / "packaging" / "windows" / "launcher" / "OpenVTSLauncher.cs"
    ).read_text(encoding="utf-8")
    assert 'File.Exists(Path.Combine(repoParent, "AGENTS.md"))' in launcher_cs
    assert 'Directory.Exists(Path.Combine(repoParent, "workspace"))' in launcher_cs
    assert '"workspace", "build", "windows", "openvts-live.ico"' in launcher_cs


def test_workspace_wrapper_path_detection(builder: ModuleType, tmp_path: Path) -> None:
    wrapper = tmp_path / "wrapper"
    repo = wrapper / "openvts-live"
    (wrapper / "workspace" / "python_embeded").mkdir(parents=True)
    (wrapper / "AGENTS.md").write_text("# agents", encoding="utf-8")
    repo.mkdir()
    assert builder.detect_workspace_root(repo).resolve() == wrapper.resolve()
    assert builder.default_output_dir(repo).resolve() == (wrapper / "release").resolve()
    assert builder.default_build_dir(repo).resolve() == (
        wrapper / "workspace" / "build" / "windows"
    ).resolve()
    assert builder.default_python_source(repo).resolve() == (
        wrapper / "workspace" / "python_embeded"
    ).resolve()

    standalone = tmp_path / "standalone"
    (standalone / "python_embeded").mkdir(parents=True)
    assert builder.detect_workspace_root(standalone) is None
    assert builder.default_output_dir(standalone).resolve() == (standalone / "dist").resolve()
    assert builder.default_build_dir(standalone).resolve() == (
        standalone / "build" / "windows"
    ).resolve()
    assert builder.default_python_source(standalone).resolve() == (
        standalone / "python_embeded"
    ).resolve()


def test_compile_installer_passes_nsis_defines(
    builder: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    captured: dict[str, Any] = {}

    class _Ok:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(command: Any, **kwargs: Any) -> _Ok:
        captured["command"] = list(command)
        captured["cwd"] = kwargs.get("cwd")
        (out_dir / "NakaLive-Setup-0.2.0.exe").write_bytes(b"setup")
        return _Ok()

    monkeypatch.setattr(builder, "_run", fake_run)
    info = builder.compile_installer(
        makensis_path=Path(r"C:\NSIS\makensis.exe"),
        release_dir=tmp_path / "NakaLive",
        output_dir=out_dir,
        icon_path=tmp_path / "openvts-live.ico",
        license_path=tmp_path / "LICENSE",
        version="0.2.0",
    )
    command = captured["command"]
    assert command[0] == r"C:\NSIS\makensis.exe"
    assert "/DVERSION=0.2.0" in command
    assert "/DVERSION_4=0.2.0.0" in command
    assert f"/DSOURCE_DIR={tmp_path / 'NakaLive'}" in command
    assert f"/DOUTPUT_DIR={out_dir}" in command
    assert f"/DICON_FILE={tmp_path / 'openvts-live.ico'}" in command
    assert f"/DLICENSE_FILE={tmp_path / 'LICENSE'}" in command
    assert f"/DCHANGELOG_FILE={builder.CHANGELOG_FILE}" in command
    assert command[-1] == str(builder.INSTALLER_SCRIPT)
    assert captured["cwd"] == builder.INSTALLER_SCRIPT.parent
    assert info["path"] == str(out_dir / "NakaLive-Setup-0.2.0.exe")
    assert info["size_bytes"] == len(b"setup")
    assert info["compiler"] == r"C:\NSIS\makensis.exe"


@pytest.mark.skipif(os.name != "nt", reason="Windows NSIS compiler only")
def test_nsis_installer_compiles_with_local_makensis(
    builder: ModuleType, tmp_path: Path
) -> None:
    makensis = builder.find_makensis()
    if makensis is None:
        pytest.skip("NSIS makensis.exe not installed")
    src = tmp_path / "NakaLive"
    (src / "runtime" / "app").mkdir(parents=True)
    (src / "skills" / "openvts-live").mkdir(parents=True)
    (src / "data").mkdir(parents=True)
    (src / "NakaLive.exe").write_bytes(b"MZ" + b"\x00" * 512)
    (src / "runtime" / "app" / "launch_app.py").write_text("print(1)\n", encoding="utf-8")
    (src / "runtime" / "app" / "storage_common.ps1").write_text("# stub\n", encoding="utf-8")
    (src / "skills" / "openvts-live" / "SKILL.md").write_text("# skill\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    icon = builder.generate_icon(tmp_path / "openvts-live.ico")
    info = builder.compile_installer(
        makensis_path=makensis,
        release_dir=src,
        output_dir=out_dir,
        icon_path=icon,
        license_path=ROOT / "LICENSE",
        version="0.1.0",
    )
    installer_path = Path(info["path"])
    assert installer_path.name == "NakaLive-Setup-0.1.0.exe"
    assert installer_path.is_file() and installer_path.stat().st_size > 10000

    ps_exe = shutil.which("powershell") or shutil.which("pwsh")
    assert ps_exe is not None
    version_out = tmp_path / "version_info.json"
    env = dict(os.environ)
    env["OPENVTS_TEST_INSTALLER"] = str(installer_path)
    env["OPENVTS_TEST_VERSION_OUT"] = str(version_out)
    script = (
        "$v = [System.Diagnostics.FileVersionInfo]::GetVersionInfo($env:OPENVTS_TEST_INSTALLER); "
        "$o = [pscustomobject]@{ProductName=$v.ProductName; FileDescription=$v.FileDescription; "
        "CompanyName=$v.CompanyName; FileVersion=$v.FileVersion; "
        "ProductVersion=$v.ProductVersion}; "
        "[System.IO.File]::WriteAllText($env:OPENVTS_TEST_VERSION_OUT, "
        "($o | ConvertTo-Json -Compress), (New-Object System.Text.UTF8Encoding($false)))"
    )
    result = subprocess.run(
        [ps_exe, "-NoProfile", "-Command", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    version_info = json.loads(version_out.read_text(encoding="utf-8"))
    assert version_info["ProductName"] == "NakaLive 安装程序"
    assert version_info["FileDescription"] == "NakaLive 安装程序"
    assert version_info["CompanyName"] == "NakaLive Contributors"
    assert version_info["FileVersion"] == "0.1.0.0"
    assert version_info["ProductVersion"] == "0.1.0.0"


# ---------------------------------------------------------------------------
# generate_icon determinism & ICO structure
# ---------------------------------------------------------------------------


def test_generate_icon_valid_multi_size_ico(icon_module: ModuleType) -> None:
    data = icon_module.build_ico_bytes()
    reserved, image_type, count = struct.unpack("<HHH", data[:6])
    assert (reserved, image_type, count) == (0, 1, 7)
    expected_sizes = (16, 24, 32, 48, 64, 128, 256)
    offset = 6
    seen_sizes: list[int] = []
    for index in range(count):
        width, height, colors, res, planes, bits, size, image_offset = struct.unpack(
            "<BBBBHHII", data[offset + index * 16 : offset + (index + 1) * 16]
        )
        assert colors == 0 and res == 0 and planes == 1 and bits == 32
        parsed_width = 256 if width == 0 else width
        parsed_height = 256 if height == 0 else height
        assert parsed_width == parsed_height
        seen_sizes.append(parsed_width)
        frame = data[image_offset : image_offset + size]
        assert frame.startswith(b"\x89PNG\r\n\x1a\n")
        png_width, png_height = struct.unpack(">II", frame[16:24])
        assert (png_width, png_height) == (parsed_width, parsed_height)
    assert tuple(seen_sizes) == expected_sizes

    first = icon_module.build_ico_bytes((16, 32))
    second = icon_module.build_ico_bytes((16, 32))
    assert first == second

    frame = icon_module.render_rgba(16)
    assert len(frame) == 16 * 16 * 4
    assert frame[3] == 0  # rounded corner pixel is transparent
    opaque = sum(1 for index in range(3, len(frame), 4) if frame[index] == 255)
    assert opaque > 100


def test_launcher_startup_lock_loads_storage_policy_from_bundled_wheel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zipfile

    packaged_root = tmp_path / "wheel_policy"
    packaged_file = _copy_launcher_to_packaged_root(packaged_root)
    wheel = packaged_root / "runtime" / "app" / "openvts_live-0.2.0-py3-none-any.whl"
    policy_source = (ROOT / "src" / "openvts_live" / "storage" / "storage_policy.py").read_text(
        encoding="utf-8"
    )
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("openvts_live/storage/storage_policy.py", policy_source)
    monkeypatch.delenv("OPENVTS_APP_ROOT", raising=False)
    packaged = _load_module("openvts_launch_wheel_policy_lock", packaged_file)
    policy = packaged._load_storage_policy_for_startup_lock()
    assert str(wheel) in str(policy.__file__)
    data_dir = tmp_path / "data"
    token = policy.acquire_operation_lock(data_dir, "dependency_maintain", info="test")
    try:
        assert policy.operation_lock_path(data_dir).is_file()
    finally:
        policy.release_operation_lock(data_dir, token)
    assert not policy.operation_lock_path(data_dir).exists()


def test_release_file_manifest_build_and_reclaim_reader_integration(
    tmp_path: Path, builder: ModuleType
) -> None:
    from openvts_live.storage import storage_migration

    release = tmp_path / "NakaLive"
    (release / "runtime" / "app").mkdir(parents=True)
    (release / "runtime" / "python" / "__pycache__").mkdir(parents=True)
    (release / "skills" / "openvts-live").mkdir(parents=True)
    (release / "data").mkdir()
    (release / "NakaLive.exe").write_bytes(b"MZ" + b"\0" * 64)
    (release / "runtime" / "app" / "launch_app.py").write_text(
        "print('app')\n", encoding="utf-8"
    )
    (release / "runtime" / "app" / "release_manifest.json").write_text(
        json.dumps({"name": "NakaLive", "version": "0.8.0", "layout": "packaged"}),
        encoding="utf-8",
    )
    (release / "runtime" / "app" / "release_files.json").write_text(
        "stale-manifest", encoding="utf-8"
    )
    (release / "runtime" / "python" / "python.exe").write_bytes(b"python-exe")
    (release / "runtime" / "python" / "__pycache__" / "x.pyc").write_bytes(b"pyc")
    (release / "runtime" / "app" / "debug.log").write_text("temp log", encoding="utf-8")
    (release / "runtime" / "app" / "scratch.tmp").write_bytes(b"temp")
    (release / "skills" / "openvts-live" / "SKILL.md").write_text("# skill\n", encoding="utf-8")
    (release / "data" / "user-voice.wav").write_bytes(b"user-data")

    info = builder.write_release_file_manifest(release, version="0.8.0")
    manifest_path = release / "runtime" / "app" / "release_files.json"
    assert Path(info["path"]) == manifest_path
    parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = parsed["files"]
    assert set(files) == {
        "NakaLive.exe",
        "runtime/app/launch_app.py",
        "runtime/app/release_manifest.json",
        "runtime/python/python.exe",
        "skills/openvts-live/SKILL.md",
    }
    assert not any(rel.startswith("data/") for rel in files)
    assert "runtime/app/release_files.json" not in files
    assert "runtime/app/debug.log" not in files
    assert "runtime/app/scratch.tmp" not in files
    assert "runtime/python/__pycache__/x.pyc" not in files
    for rel, meta in files.items():
        target = release / rel
        assert meta["size"] == target.stat().st_size
        assert meta["sha256"] == builder.sha256_file(target)
    assert builder.verify_release_file_manifest(release) == []

    loaded = storage_migration._load_program_file_manifest(release)
    assert loaded is not None
    assert set(loaded) == set(files)

    old_root = tmp_path / "old" / "OpenVTS-Live"
    new_root = tmp_path / "new" / "OpenVTS-Live"
    shutil.copytree(release, old_root)
    shutil.copytree(release, new_root)
    (old_root / "OpenVTS-Live.exe").write_bytes(b"MZ-old")
    (new_root / "OpenVTS-Live.exe").write_bytes(b"MZ-new")
    unknown_skill = old_root / "skills" / "custom-user-skill.md"
    unknown_skill.write_text("keep custom", encoding="utf-8")
    modified_launcher = old_root / "runtime" / "app" / "launch_app.py"
    modified_launcher.write_text("print('user modified')\n", encoding="utf-8")
    outcome = storage_migration._reclaim_old_program_files(old_root, new_root)
    assert outcome["failed"] == []
    assert not (old_root / "OpenVTS-Live.exe").exists()
    assert not (old_root / "runtime" / "python" / "python.exe").exists()
    assert not (old_root / "runtime" / "app" / "release_manifest.json").exists()
    assert not (old_root / "skills" / "openvts-live" / "SKILL.md").exists()
    assert unknown_skill.read_text(encoding="utf-8") == "keep custom"
    assert modified_launcher.read_text(encoding="utf-8") == "print('user modified')\n"
    assert manifest_path and (old_root / "runtime" / "app" / "release_files.json").is_file()

    (new_root / "runtime" / "python" / "python.exe").write_bytes(b"tampered")
    tamper_problems = builder.verify_release_file_manifest(new_root)
    assert any("mismatch" in item for item in tamper_problems)

