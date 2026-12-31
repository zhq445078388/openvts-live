"""Isolated offline unit & regression tests for GPT-SoVITS v2ProPlus installer."""

from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import subprocess
import sys
import threading
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest

from openvts_live.models.config import AudioConfig
from openvts_live.storage.download_sources import resolve_gpt_sovits_source_env
from openvts_live.storage.gpt_sovits_assets import (
    DEFAULT_GITHUB_MIRROR_PREFIX,
    DEFAULT_GPT_SOVITS_FILES,
    DEFAULT_HF_BASE_URL,
    DEFAULT_HF_MIRROR_URL,
    GPT_SOVITS_CODE_ARCHIVE_SHA256,
    GPT_SOVITS_CODE_ARCHIVE_SIZE,
    GPT_SOVITS_CODE_UPSTREAM_COMMIT,
    GPT_SOVITS_READY_STAMP_NAME,
    PINNED_LEAN_CODE_FILES,
    REQUIRED_GPT_SOVITS_PYTHON_MODULES,
    REQUIRED_LEAN_CODE_FILES,
    GptSovitsSourceConfig,
    gpt_sovits_root_dir,
    gpt_sovits_runtime_status,
    gpt_sovits_weights_dir,
    normalize_gpt_sovits_mirror_mode,
    resolve_gpt_sovits_python_exe,
    verify_lean_code_manifest,
)
from openvts_live.storage.gpt_sovits_installer import (
    DEFAULT_TORCH_CPU_INDEX,
    DEFAULT_TORCH_CUDA_INDEX,
    DEFAULT_TORCH_ROCM_INDEX,
    GET_PIP_BOOTSTRAP_URL,
    GET_PIP_CN_URL,
    GET_PIP_GITHUB_RAW_URL,
    PINNED_ROCM10_GFX1201_WHEELS,
    GptSovitsInstallCancelled,
    GptSovitsInstallError,
    GptSovitsLockError,
    GptSovitsWheelSpec,
    _build_isolated_python_env,
    _ensure_private_python_pip,
    _find_private_uv,
    _pip_subprocess_kwargs,
    _probe_private_python_pip,
    _resolve_get_pip_candidate_urls,
    _validate_get_pip_script,
    acquire_gpt_sovits_install_lock,
    download_file_resumable,
    download_rocm_gfx1201_wheels,
    ensure_gpt_sovits_python_deps,
    install_gpt_sovits_assets,
    is_supported_rocm_gfx1201_gpu,
    probe_gpt_sovits_hardware_for_install,
    safe_extract_lean_code_zip,
    select_torch_install_index,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_junction(link: Path, target: Path) -> bool:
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


def _make_file_symlink(link: Path, target: Path) -> bool:
    try:
        os.symlink(str(target), str(link))
        return True
    except (OSError, NotImplementedError):
        return False


def _remove_reparse_link(link: Path) -> None:
    try:
        if link.is_symlink() and link.is_file():
            link.unlink()
        elif link.exists() or link.is_symlink():
            os.rmdir(link)
    except OSError:
        pass


def _build_lean_code_zip(
    zip_path: Path,
    *,
    prefix: str = f"GPT-SoVITS-{GPT_SOVITS_CODE_UPSTREAM_COMMIT}",
    extra_entries: dict[str, bytes] | None = None,
    symlink_entry: str | None = None,
) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{prefix}/LICENSE", b"MIT License\n")
        for rel in REQUIRED_LEAN_CODE_FILES:
            zf.writestr(f"{prefix}/{rel}", f"# lean stub: {rel}\n".encode())
        for rel, content in (extra_entries or {}).items():
            zf.writestr(rel, content)
        if symlink_entry is not None:
            info = zipfile.ZipInfo(symlink_entry)
            info.create_system = 3  # Unix
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, b"/etc/passwd")
    raw = buf.getvalue()
    zip_path.write_bytes(raw)
    return raw


def _populate_valid_local_gsv(
    runtime_dir: Path,
) -> tuple[Path, GptSovitsSourceConfig, Path]:
    """Create a complete, verified local GPT-SoVITS layout with tiny test weights."""
    root = gpt_sovits_root_dir(runtime_dir)
    weights_dir = gpt_sovits_weights_dir(runtime_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    sha_overrides: dict[str, str] = {}
    size_overrides: dict[str, int] = {}
    for spec in DEFAULT_GPT_SOVITS_FILES:
        dst = weights_dir / spec.rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        payload = f"valid-weight:{spec.rel_path}".encode()
        dst.write_bytes(payload)
        sha_overrides[spec.rel_path] = _sha256_bytes(payload)
        size_overrides[spec.rel_path] = len(payload)

    repo_dir = root / "repo"
    for rel in REQUIRED_LEAN_CODE_FILES:
        target = repo_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"# {rel}\n", encoding="utf-8")

    fake_py = root / "venv" / "Scripts" / "python.exe"
    fake_py.parent.mkdir(parents=True, exist_ok=True)
    fake_py.write_bytes(b"fake-python")

    cfg = GptSovitsSourceConfig(
        verify_sha256=True,
        file_sha256_overrides=sha_overrides,
        file_size_overrides=size_overrides,
        code_dir=str(repo_dir),
        python_exe=str(fake_py),
    )
    return root, cfg, fake_py


def test_mirror_mode_normalization_and_candidate_urls() -> None:
    assert normalize_gpt_sovits_mirror_mode("cn") == "cn"
    assert normalize_gpt_sovits_mirror_mode("mirror") == "cn"
    assert normalize_gpt_sovits_mirror_mode("global") == "global"
    assert normalize_gpt_sovits_mirror_mode("official") == "global"
    assert normalize_gpt_sovits_mirror_mode("auto") == "auto"
    assert normalize_gpt_sovits_mirror_mode("unknown") == "auto"

    cn_cfg = GptSovitsSourceConfig(mirror_mode="cn")
    assert cn_cfg.candidate_base_urls() == (DEFAULT_HF_MIRROR_URL, DEFAULT_HF_BASE_URL)
    # Mirror switch keeps pinned upstream archive SHA-256 and exact size.
    assert cn_cfg.expected_code_archive_sha256() == GPT_SOVITS_CODE_ARCHIVE_SHA256
    assert cn_cfg.expected_code_archive_size() == GPT_SOVITS_CODE_ARCHIVE_SIZE

    global_cfg = GptSovitsSourceConfig(mirror_mode="global")
    assert global_cfg.candidate_base_urls() == (DEFAULT_HF_BASE_URL, DEFAULT_HF_MIRROR_URL)

    auto_cfg = GptSovitsSourceConfig(mirror_mode="auto")
    assert auto_cfg.candidate_base_urls() == (DEFAULT_HF_BASE_URL, DEFAULT_HF_MIRROR_URL)

    cn_code_urls = cn_cfg.resolve_code_archive_urls()
    assert len(cn_code_urls) >= 3
    assert cn_code_urls[0].startswith(DEFAULT_GITHUB_MIRROR_PREFIX)
    assert any(
        u.startswith("https://github.com/bilibili/GPT-SoVITS/archive/") for u in cn_code_urls
    )
    assert any(
        u.startswith("https://codeload.github.com/bilibili/GPT-SoVITS/zip/") for u in cn_code_urls
    )

    # Custom code archive URL allows explicit override (and custom SHA-256 without locking to official).
    custom_code_cfg = GptSovitsSourceConfig(
        mirror_mode="cn",
        code_archive_url="https://example.invalid/custom-gsv.zip",
    )
    assert custom_code_cfg.resolve_code_archive_urls() == (
        "https://example.invalid/custom-gsv.zip",
    )
    assert custom_code_cfg.expected_code_archive_sha256() == ""
    assert custom_code_cfg.expected_code_archive_size() == 0

    custom_pinned_cfg = GptSovitsSourceConfig(
        code_archive_url="http://intranet.local/custom-gsv.zip",
        code_archive_sha256="ab" * 32,
        allow_insecure_http=True,
    )
    assert custom_pinned_cfg.resolve_code_archive_urls() == (
        "http://intranet.local/custom-gsv.zip",
    )
    assert custom_pinned_cfg.expected_code_archive_sha256() == "ab" * 32


def test_bert_json_specs_and_lean_code_manifest_are_pinned() -> None:
    by_rel = {spec.rel_path: spec for spec in DEFAULT_GPT_SOVITS_FILES}
    cfg_spec = by_rel["chinese-roberta-wwm-ext-large/config.json"]
    tok_spec = by_rel["chinese-roberta-wwm-ext-large/tokenizer.json"]
    assert cfg_spec.size_bytes == 963
    assert cfg_spec.sha256 == "3d57de2fd7e80d0e5c8ff194f0bbb6baa10df7e43fc262a0cc71298a78b0a3e5"
    assert tok_spec.size_bytes == 268_962
    assert tok_spec.sha256 == "173796956820ea27bd14f76bf28162607ff4254807e2948253eb5b46f5bb643b"
    assert len(REQUIRED_LEAN_CODE_FILES) == 42
    assert len(PINNED_LEAN_CODE_FILES) == 42
    assert GPT_SOVITS_CODE_ARCHIVE_SIZE == 6_907_495
    assert (
        GPT_SOVITS_CODE_ARCHIVE_SHA256
        == "f080219a0f53c5c6b680fd319a5fa570ff5d4065517e41f28151fa2d47267aef"
    )
    for mod in (
        "cn2an",
        "torchmetrics",
        "tqdm",
        "librosa",
        "packaging",
        "torch",
        "transformers",
    ):
        assert mod in REQUIRED_GPT_SOVITS_PYTHON_MODULES


def test_strict_private_python_refuses_host_fallback(tmp_path: Path) -> None:
    rt = tmp_path / "data" / "tts_runtime"
    rt.mkdir(parents=True)
    # Explicit strict mode returns None instead of sys.executable.
    assert resolve_gpt_sovits_python_exe(rt, allow_host_fallback=False) is None
    st = gpt_sovits_runtime_status(
        rt,
        verify_sha256=False,
        check_python_deps=False,
        allow_host_fallback=False,
    )
    assert st["ready"] is False
    assert st["python_exe"] == ""
    assert st["python_is_host_fallback"] is False


def test_download_file_resumable_cancel_preserves_part_and_resumes(tmp_path: Path) -> None:
    payload = b"0123456789ABCDEF" * 16384  # 256 KiB (multiple 64 KiB iter_bytes chunks)
    expected_sha = _sha256_bytes(payload)
    dest = tmp_path / "weights" / "sample.bin"
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(dest.name + ".part")

    cancel_ev = threading.Event()
    range_headers: list[str] = []

    class _CancelMidwayTransport(httpx.BaseTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            if request.method == "HEAD":
                return httpx.Response(
                    200,
                    headers={
                        "Content-Length": str(len(payload)),
                        "Accept-Ranges": "bytes",
                    },
                    request=request,
                )
            rng = request.headers.get("Range", "")
            range_headers.append(rng)
            start = 0
            if rng.startswith("bytes="):
                start = int(rng.removeprefix("bytes=").split("-", 1)[0])
            body = payload[start:]
            status = 206 if start > 0 else 200
            headers = {"Content-Length": str(len(body)), "Accept-Ranges": "bytes"}
            if status == 206:
                headers["Content-Range"] = f"bytes {start}-{len(payload) - 1}/{len(payload)}"

            class _ChunkedStream(httpx.SyncByteStream):
                def __iter__(self):
                    chunk = 8192
                    sent = 0
                    for idx in range(0, len(body), chunk):
                        piece = body[idx : idx + chunk]
                        sent += len(piece)
                        yield piece
                        if start == 0 and sent >= 131072:
                            cancel_ev.set()

            return httpx.Response(status, headers=headers, stream=_ChunkedStream(), request=request)

    with (
        httpx.Client(transport=_CancelMidwayTransport()) as client,
        pytest.raises(GptSovitsInstallCancelled),
    ):
        download_file_resumable(
            ["https://mirror1.example.invalid/sample.bin"],
            dest,
            expected_size=len(payload),
            expected_sha256=expected_sha,
            cancel_event=cancel_ev,
            client=client,
            max_workers=1,
        )

    assert not dest.exists()
    assert part_path.is_file()
    partial_size = part_path.stat().st_size
    assert 0 < partial_size < len(payload)

    # Retry without cancel -> must send Range header and complete cleanly.
    cancel_ev.clear()
    with httpx.Client(transport=_CancelMidwayTransport()) as client:
        result = download_file_resumable(
            ["https://mirror1.example.invalid/sample.bin"],
            dest,
            expected_size=len(payload),
            expected_sha256=expected_sha,
            cancel_event=cancel_ev,
            client=client,
            max_workers=1,
        )

    assert result["sha256"] == expected_sha
    assert dest.read_bytes() == payload
    assert not part_path.exists()
    assert any(h.startswith(f"bytes={partial_size}-") for h in range_headers)


def test_download_file_resumable_mirror_failover_and_bad_sha_rejection(tmp_path: Path) -> None:
    good = b"good-gpt-sovits-weight-bytes"
    bad = b"corrupted-weight-bytes-xxxxx"
    good_sha = _sha256_bytes(good)
    dest = tmp_path / "model.ckpt"

    def _handler(request: httpx.Request) -> httpx.Response:
        if "mirror-bad-500" in str(request.url):
            return httpx.Response(503, request=request)
        if "mirror-bad-sha" in str(request.url):
            return httpx.Response(
                200,
                content=bad,
                headers={"Content-Length": str(len(bad))},
                request=request,
            )
        return httpx.Response(
            200,
            content=good,
            headers={"Content-Length": str(len(good))},
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        res = download_file_resumable(
            [
                "https://mirror-bad-500.example.invalid/model.ckpt",
                "https://mirror-bad-sha.example.invalid/model.ckpt",
                "https://mirror-good.example.invalid/model.ckpt",
            ],
            dest,
            expected_size=len(good),
            expected_sha256=good_sha,
            client=client,
            max_workers=1,
        )
    assert res["sha256"] == good_sha
    assert "mirror-good.example.invalid" in res["source_url"]
    assert dest.read_bytes() == good

    # All mirrors corrupt -> fails without damaging existing valid file.
    with (
        httpx.Client(transport=httpx.MockTransport(_handler)) as client,
        pytest.raises(GptSovitsInstallError),
    ):
        download_file_resumable(
            ["https://mirror-bad-sha.example.invalid/model.ckpt"],
            dest,
            expected_size=len(good),
            expected_sha256=good_sha,
            client=client,
            max_workers=1,
        )
    assert dest.read_bytes() == good


def test_safe_extract_lean_code_zip_valid_unpinned_hash_and_rollback(tmp_path: Path) -> None:
    zip_path = tmp_path / "gsv_src.zip"
    raw = _build_lean_code_zip(
        zip_path,
        extra_entries={
            f"GPT-SoVITS-{GPT_SOVITS_CODE_UPSTREAM_COMMIT}/GPT_SoVITS/text/g2pw/forbidden.py": b"nope"
        },
    )
    dest_repo = tmp_path / "repo"

    meta = safe_extract_lean_code_zip(
        zip_path,
        dest_repo,
        expected_sha256="",
        expected_commit=GPT_SOVITS_CODE_UPSTREAM_COMMIT,
    )
    assert meta["archive_sha256"] == _sha256_bytes(raw)
    assert meta["archive_sha256_mode"] == "unpinned_custom_archive"
    assert meta["commit_prefix_verified"] is True
    assert meta["extracted_file_count"] == len(REQUIRED_LEAN_CODE_FILES)
    assert not (dest_repo / "GPT_SoVITS" / "text" / "g2pw" / "forbidden.py").exists()
    assert (dest_repo / "LICENSE").is_file()

    # Exact per-file 42-file manifest verification passes when digests match,
    # and fails closed + preserves existing repo when any file is tampered.
    custom_manifest = {
        rel: (len(f"# lean stub: {rel}\n".encode()), _sha256_bytes(f"# lean stub: {rel}\n".encode()))
        for rel in REQUIRED_LEAN_CODE_FILES
    }
    meta_pinned = safe_extract_lean_code_zip(
        zip_path,
        dest_repo,
        expected_sha256=_sha256_bytes(raw),
        expected_commit=GPT_SOVITS_CODE_UPSTREAM_COMMIT,
        verify_file_hashes=True,
        expected_file_manifest=custom_manifest,
    )
    assert meta_pinned["archive_sha256_mode"] == "pinned_sha256"
    assert meta_pinned["file_hashes_verified"] is True
    assert verify_lean_code_manifest(dest_repo, expected_files=custom_manifest, verify_sha256=True)["ok"] is True

    # Tamper one expected hash -> must fail and preserve existing valid repo intact.
    sentinel = dest_repo / "GPT_SoVITS" / "__init__.py"
    sentinel.write_text("# sentinel-keep\n", encoding="utf-8")
    tampered_manifest = dict(custom_manifest)
    tampered_manifest["GPT_SoVITS/text/chinese2.py"] = (99999, "f" * 64)
    with pytest.raises(GptSovitsInstallError, match="42 文件"):
        safe_extract_lean_code_zip(
            zip_path,
            dest_repo,
            expected_sha256=_sha256_bytes(raw),
            expected_commit=GPT_SOVITS_CODE_UPSTREAM_COMMIT,
            verify_file_hashes=True,
            expected_file_manifest=tampered_manifest,
        )
    assert sentinel.read_text(encoding="utf-8") == "# sentinel-keep\n"

    # Wrong expected_sha256 must fail and keep existing valid repo intact.
    with pytest.raises(GptSovitsInstallError):
        safe_extract_lean_code_zip(
            zip_path,
            dest_repo,
            expected_sha256="0" * 64,
            expected_commit=GPT_SOVITS_CODE_UPSTREAM_COMMIT,
        )
    assert sentinel.read_text(encoding="utf-8") == "# sentinel-keep\n"


def test_safe_extract_lean_code_zip_rejects_zip_slip_and_symlink(tmp_path: Path) -> None:
    dest_repo = tmp_path / "repo"

    slip_zip = tmp_path / "slip.zip"
    _build_lean_code_zip(slip_zip, extra_entries={"../evil.txt": b"pwn"})
    with pytest.raises(GptSovitsInstallError):
        safe_extract_lean_code_zip(slip_zip, dest_repo)
    assert not (tmp_path / "evil.txt").exists()

    abs_zip = tmp_path / "abs.zip"
    _build_lean_code_zip(abs_zip, extra_entries={"/etc/evil.txt": b"pwn"})
    with pytest.raises(GptSovitsInstallError):
        safe_extract_lean_code_zip(abs_zip, dest_repo)

    sym_zip = tmp_path / "sym.zip"
    _build_lean_code_zip(
        sym_zip,
        symlink_entry=f"GPT-SoVITS-{GPT_SOVITS_CODE_UPSTREAM_COMMIT}/GPT_SoVITS/link.py",
    )
    with pytest.raises(GptSovitsInstallError):
        safe_extract_lean_code_zip(sym_zip, dest_repo)


def test_hardware_probe_cpu_cuda_rocm_and_fallback(tmp_path: Path) -> None:
    fake_py = tmp_path / "python.exe"
    fake_py.write_bytes(b"fake")

    # Standard tier -> always CPU, no subprocess needed.
    low_res = probe_gpt_sovits_hardware_for_install(fake_py, tier="low")
    assert low_res.actual_backend == "cpu"
    assert low_res.probe_passed is True
    assert low_res.used_cpu_fallback is False

    # Medium tier CUDA success
    def _cuda_runner(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args[0],
            0,
            stdout=json.dumps(
                {
                    "torch_installed": True,
                    "torch_version": "2.6.0+cu124",
                    "cuda_available": True,
                    "hip_version": "",
                    "device_name": "NVIDIA GeForce RTX 4070",
                    "actual_backend": "cuda",
                    "op_ok": True,
                    "error": "",
                }
            ),
            stderr="",
        )

    cuda_res = probe_gpt_sovits_hardware_for_install(
        fake_py,
        tier="medium",
        requested_backend="auto",
        subprocess_runner=_cuda_runner,
        vendor_detector=lambda: ("nvidia", "RTX 4070"),
    )
    assert cuda_res.actual_backend == "cuda"
    assert cuda_res.gpu_supported is True
    assert cuda_res.used_cpu_fallback is False

    # Medium tier ROCm success
    def _rocm_runner(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args[0],
            0,
            stdout=json.dumps(
                {
                    "torch_installed": True,
                    "torch_version": "2.6.0+rocm6.2",
                    "cuda_available": True,
                    "hip_version": "6.2.41133",
                    "device_name": "AMD Radeon RX 7900 XTX",
                    "actual_backend": "rocm",
                    "op_ok": True,
                    "error": "",
                }
            ),
            stderr="",
        )

    rocm_res = probe_gpt_sovits_hardware_for_install(
        fake_py,
        tier="medium",
        requested_backend="auto",
        subprocess_runner=_rocm_runner,
        vendor_detector=lambda: ("amd", "RX 7900 XTX"),
    )
    assert rocm_res.actual_backend == "rocm"
    assert rocm_res.gpu_supported is True

    # Medium tier GPU unsupported -> explicit CPU fallback hint
    def _nocuda_runner(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args[0],
            0,
            stdout=json.dumps(
                {
                    "torch_installed": True,
                    "torch_version": "2.6.0+cpu",
                    "cuda_available": False,
                    "hip_version": "",
                    "device_name": "",
                    "actual_backend": "cpu",
                    "op_ok": False,
                    "error": "",
                }
            ),
            stderr="",
        )

    fb_res = probe_gpt_sovits_hardware_for_install(
        fake_py,
        tier="medium",
        requested_backend="auto",
        subprocess_runner=_nocuda_runner,
        vendor_detector=lambda: ("none", ""),
    )
    assert fb_res.actual_backend == "cpu"
    assert fb_res.used_cpu_fallback is True
    assert "CPU" in fb_res.fallback_hint_zh

    # Torch index selection (verified PEP 503 Simple indexes + verified R9700 gfx1201 ROCm 10.0.0)
    assert select_torch_install_index(tier="low", detected_gpu_vendor="nvidia") == (
        "cpu",
        DEFAULT_TORCH_CPU_INDEX,
    )
    assert select_torch_install_index(tier="medium", detected_gpu_vendor="nvidia") == (
        "cuda",
        DEFAULT_TORCH_CUDA_INDEX,
    )
    assert DEFAULT_TORCH_CUDA_INDEX == "https://download.pytorch.org/whl/cu126"
    assert DEFAULT_TORCH_ROCM_INDEX == "https://stable.repo.amd.com/rocm/whl-next/"
    # Verified R9700 gfx1201 selects official ROCm 10.0.0 index in both auto and explicit rocm.
    assert select_torch_install_index(
        tier="medium",
        requested_backend="auto",
        detected_gpu_vendor="amd",
        detected_gpu_name="AMD Radeon AI PRO R9700",
    ) == ("rocm", DEFAULT_TORCH_ROCM_INDEX)
    assert select_torch_install_index(
        tier="medium",
        requested_backend="rocm",
        detected_gpu_vendor="amd",
        detected_gpu_name="AMD Radeon AI PRO R9700",
    ) == ("rocm", DEFAULT_TORCH_ROCM_INDEX)
    # Unverified AMD arch (e.g. RX 7900 XTX) falls back honestly to CPU in auto mode,
    # and refuses incompatible gfx1201 wheels when explicit rocm has no custom index.
    assert select_torch_install_index(
        tier="medium",
        requested_backend="auto",
        detected_gpu_vendor="amd",
        detected_gpu_name="AMD Radeon RX 7900 XTX",
    ) == ("cpu", DEFAULT_TORCH_CPU_INDEX)
    assert select_torch_install_index(
        tier="medium",
        requested_backend="rocm",
        detected_gpu_vendor="amd",
        detected_gpu_name="AMD Radeon RX 7900 XTX",
    ) == ("rocm", "")
    # Explicit ROCm with configured index honors user index without modifying source code.
    custom_rocm_cfg = GptSovitsSourceConfig(
        rocm_index_url="https://repo.amd.com/rocm/whl-multi-arch/"
    )
    assert select_torch_install_index(
        tier="medium",
        requested_backend="rocm",
        detected_gpu_vendor="amd",
        detected_gpu_name="AMD Radeon RX 7900 XTX",
        source_config=custom_rocm_cfg,
    ) == ("rocm", "https://repo.amd.com/rocm/whl-multi-arch/")
    assert select_torch_install_index(tier="medium", detected_gpu_vendor="none") == (
        "cpu",
        DEFAULT_TORCH_CPU_INDEX,
    )


def test_concurrency_lock_blocks_overlapping_install(tmp_path: Path) -> None:
    root = tmp_path / "gsv_lock_test"
    with (
        acquire_gpt_sovits_install_lock(root),
        pytest.raises(GptSovitsLockError),
        acquire_gpt_sovits_install_lock(root),
    ):
        pass


def test_install_gpt_sovits_assets_reuses_valid_env_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt = tmp_path / "tts_runtime"
    root, cfg, fake_py = _populate_valid_local_gsv(rt)

    monkeypatch.setattr(
        "openvts_live.storage.gpt_sovits_assets.probe_gpt_sovits_python_runtime",
        lambda *a, **k: {
            "python_ready": True,
            "missing_python_deps": [],
            "python_error": "",
            "python_exe": str(fake_py),
        },
    )

    def _boom_http(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"Unexpected network call during reuse: {request.url}")

    def _boom_subproc(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise AssertionError("Unexpected pip subprocess during reuse")

    with httpx.Client(transport=httpx.MockTransport(_boom_http)) as client:
        res = install_gpt_sovits_assets(
            rt,
            tier="low",
            source_config=cfg,
            client=client,
            subprocess_runner=_boom_subproc,
        )

    assert res["ready"] is True
    assert res["reused_existing"] is True
    assert (root / GPT_SOVITS_READY_STAMP_NAME).is_file()


def test_install_gpt_sovits_assets_failure_never_writes_ready_stamp(tmp_path: Path) -> None:
    rt = tmp_path / "tts_runtime"
    root = gpt_sovits_root_dir(rt)
    cfg = GptSovitsSourceConfig(mirror_mode="cn", verify_sha256=True)

    def _fail_http(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, request=request)

    with (
        httpx.Client(transport=httpx.MockTransport(_fail_http)) as client,
        pytest.raises(GptSovitsInstallError),
    ):
        install_gpt_sovits_assets(
            rt,
            tier="low",
            source_config=cfg,
            allow_host_fallback=False,
            client=client,
        )

    assert not (root / GPT_SOVITS_READY_STAMP_NAME).exists()


def test_resolve_gpt_sovits_source_env_maps_audio_config() -> None:
    ac = AudioConfig(
        tts_tier="medium",
        tts_gpt_sovits_offline_dir="D:/offline/gsv",
        tts_gpt_sovits_code_dir="D:/offline/repo",
        tts_gpt_sovits_python_exe="D:/offline/python.exe",
        tts_gpt_sovits_gpu_backend="rocm",
    )
    mapped = resolve_gpt_sovits_source_env(ac, env={})
    assert mapped["OPENVTS_GPT_SOVITS_OFFLINE_DIR"] == "D:/offline/gsv"
    assert mapped["OPENVTS_GPT_SOVITS_CODE_DIR"] == "D:/offline/repo"
    assert mapped["OPENVTS_GPT_SOVITS_PYTHON_EXE"] == "D:/offline/python.exe"
    assert mapped["OPENVTS_GPT_SOVITS_GPU_BACKEND"] == "rocm"


def test_explicit_gpu_backend_refuses_silent_cpu_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt = tmp_path / "tts_runtime"
    root, cfg, fake_py = _populate_valid_local_gsv(rt)

    monkeypatch.setattr(
        "openvts_live.storage.gpt_sovits_assets.probe_gpt_sovits_python_runtime",
        lambda *a, **k: {
            "python_exists": True,
            "python_ready": True,
            "missing_python_deps": [],
            "python_error": "",
        },
    )
    monkeypatch.setattr(
        "openvts_live.storage.gpt_sovits_installer.probe_gpt_sovits_python_runtime",
        lambda *a, **k: {
            "python_exists": True,
            "python_ready": True,
            "missing_python_deps": [],
            "python_error": "",
        },
    )

    def _cpu_only_probe(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args[0],
            0,
            stdout=json.dumps(
                {
                    "torch_installed": True,
                    "torch_version": "2.6.0+cpu",
                    "cuda_available": False,
                    "hip_version": "",
                    "device_name": "",
                    "actual_backend": "cpu",
                    "op_ok": False,
                    "error": "",
                }
            ),
            stderr="",
        )

    # Explicit CUDA or ROCm MUST fail closed instead of silently falling back to CPU or writing stamp.
    for explicit_be in ("cuda", "rocm"):
        with pytest.raises(GptSovitsInstallError, match="拒绝静默回退"):
            install_gpt_sovits_assets(
                rt,
                tier="medium",
                gpu_backend=explicit_be,
                source_config=cfg,
                subprocess_runner=_cpu_only_probe,
                vendor_detector=lambda: ("none", ""),
            )
        assert not (root / GPT_SOVITS_READY_STAMP_NAME).exists()

    # Auto mode allows explicit CPU fallback with visible hint.
    auto_res = install_gpt_sovits_assets(
        rt,
        tier="medium",
        gpu_backend="auto",
        source_config=cfg,
        subprocess_runner=_cpu_only_probe,
        vendor_detector=lambda: ("none", ""),
    )
    assert auto_res["ready"] is True
    assert auto_res["hardware_probe"]["used_cpu_fallback"] is True
    assert "CPU" in auto_res["hardware_probe"]["fallback_hint_zh"]

    # Explicit ROCm install on unverified non-gfx1201 AMD GPU without custom index fails closed.
    monkeypatch.setattr(
        "openvts_live.storage.gpt_sovits_installer.probe_gpt_sovits_python_runtime",
        lambda *a, **k: {
            "python_exists": True,
            "python_ready": False,
            "missing_python_deps": ["torch", "torchaudio"],
            "python_error": "missing torch",
        },
    )
    with pytest.raises(GptSovitsInstallError, match="AMD ROCm"):
        ensure_gpt_sovits_python_deps(
            rt,
            source_config=GptSovitsSourceConfig(python_exe=str(fake_py)),
            tier="medium",
            requested_backend="rocm",
            subprocess_runner=lambda *a, **k: pytest.fail("must not invoke pip without ROCm index"),
            vendor_detector=lambda: ("amd", "AMD Radeon RX 7900 XTX"),
        )


def test_rocm10_gfx1201_manifest_and_wheel_sha256_verification(tmp_path: Path) -> None:
    """Verify pinned 8-artifact R9700 gfx1201 ROCm 10.0.0 manifest & strict SHA-256 checks."""
    assert len(PINNED_ROCM10_GFX1201_WHEELS) == 8
    assert sum(w.size_bytes for w in PINNED_ROCM10_GFX1201_WHEELS) == 1_353_020_999
    assert is_supported_rocm_gfx1201_gpu("AMD Radeon AI PRO R9700") is True
    assert is_supported_rocm_gfx1201_gpu("AMD Radeon RX 7900 XTX") is False
    for w in PINNED_ROCM10_GFX1201_WHEELS:
        assert len(w.sha256) == 64
        assert w.size_bytes > 0

    good_bytes = b"rocm-wheel-test-payload"
    good_spec = GptSovitsWheelSpec(
        package="torch",
        version="2.11.0+rocm10.0.0",
        filename="torch-2.11.0+rocm10.0.0-cp311-cp311-win_amd64.whl",
        rel_url_path="torch/torch-2.11.0%2Brocm10.0.0-cp311-cp311-win_amd64.whl",
        size_bytes=len(good_bytes),
        sha256=_sha256_bytes(good_bytes),
    )

    seen_urls: list[str] = []

    def _ok_handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(
            200,
            content=good_bytes,
            headers={"Content-Length": str(len(good_bytes))},
            request=request,
        )

    cfg = GptSovitsSourceConfig(
        rocm_index_url="http://intranet-rocm.local/whl-next/",
        allow_insecure_http=True,
    )
    with httpx.Client(transport=httpx.MockTransport(_ok_handler)) as client:
        wdir, paths = download_rocm_gfx1201_wheels(
            tmp_path / "root_ok",
            source_config=cfg,
            wheel_specs=(good_spec,),
            client=client,
        )
    assert wdir.is_dir() and len(paths) == 1 and paths[0].read_bytes() == good_bytes
    assert any(u.startswith("http://intranet-rocm.local/whl-next/torch/") for u in seen_urls)

    # Corrupt payload must be rejected by SHA-256 verification.
    bad_bytes = b"tampered-wheel-payload!"
    assert len(bad_bytes) == len(good_bytes)
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                content=bad_bytes,
                headers={"Content-Length": str(len(bad_bytes))},
                request=req,
            )
        )
    ) as bad_client, pytest.raises(GptSovitsInstallError, match="SHA-256"):
        download_rocm_gfx1201_wheels(
            tmp_path / "root_bad",
            source_config=cfg,
            wheel_specs=(good_spec,),
            client=bad_client,
        )


def test_rocm_gfx1201_sdpa_math_scoping_does_not_affect_cuda_cpu_or_other_arch() -> None:
    """SDPA MATH-only override applies ONLY to win32 + AMD ROCm + gfx1201."""
    import types

    from openvts_live.tts.gpt_sovits_native_worker import configure_rocm_sdpa_if_needed

    def _make_fake_torch(*, hip: str | None, arch: str) -> tuple[Any, list[tuple[str, bool]]]:
        calls: list[tuple[str, bool]] = []
        bc = types.SimpleNamespace(
            enable_flash_sdp=lambda v: calls.append(("flash", bool(v))),
            enable_mem_efficient_sdp=lambda v: calls.append(("mem_efficient", bool(v))),
            enable_cudnn_sdp=lambda v: calls.append(("cudnn", bool(v))),
            enable_math_sdp=lambda v: calls.append(("math", bool(v))),
        )
        fake_torch = types.SimpleNamespace(
            version=types.SimpleNamespace(hip=hip),
            cuda=types.SimpleNamespace(
                get_device_properties=lambda _idx: types.SimpleNamespace(gcnArchName=arch)
            ),
            backends=types.SimpleNamespace(cuda=bc),
        )
        return fake_torch, calls

    # 1. win32 + ROCm + gfx1201 -> applies MATH-only SDPA
    t_r9700, c_r9700 = _make_fake_torch(hip="7.15.26333", arch="gfx1201")
    res_r9700 = configure_rocm_sdpa_if_needed(t_r9700, "cuda:0", platform_name="win32")
    assert res_r9700 == {"applied": True, "sdpa_backend": "math", "gpu_arch": "gfx1201"}
    assert c_r9700 == [("flash", False), ("mem_efficient", False), ("cudnn", False), ("math", True)]

    # 2. win32 + NVIDIA CUDA (hip=None) -> untouched
    t_cuda, c_cuda = _make_fake_torch(hip=None, arch="")
    res_cuda = configure_rocm_sdpa_if_needed(t_cuda, "cuda:0", platform_name="win32")
    assert res_cuda["applied"] is False and res_cuda["sdpa_backend"] == "default"
    assert c_cuda == []

    # 3. win32 + CPU device -> untouched
    t_cpu, c_cpu = _make_fake_torch(hip="7.15.26333", arch="gfx1201")
    res_cpu = configure_rocm_sdpa_if_needed(t_cpu, "cpu", platform_name="win32")
    assert res_cpu["applied"] is False and c_cpu == []

    # 4. win32 + ROCm + non-gfx1201 (e.g. gfx1100) -> untouched
    t_1100, c_1100 = _make_fake_torch(hip="7.15.26333", arch="gfx1100")
    res_1100 = configure_rocm_sdpa_if_needed(t_1100, "cuda:0", platform_name="win32")
    assert res_1100["applied"] is False and res_1100["gpu_arch"] == "gfx1100"
    assert c_1100 == []

    # 5. Linux + ROCm + gfx1201 -> untouched
    t_lin, c_lin = _make_fake_torch(hip="7.15.26333", arch="gfx1201")
    res_lin = configure_rocm_sdpa_if_needed(t_lin, "cuda:0", platform_name="linux")
    assert res_lin["applied"] is False and c_lin == []


def test_storage_lazy_import_keeps_worker_free_of_pydantic() -> None:
    code = (
        "import sys; "
        "import openvts_live.tts.gpt_sovits_native_worker as w; "
        "assert 'pydantic' not in sys.modules, 'pydantic leaked into worker'; "
        "assert 'httpx' not in sys.modules, 'httpx leaked into worker'; "
        "import openvts_live.storage as st; "
        "assert 'AssetRepository' in st.__all__; "
        "assert callable(w.main); "
        "print('WORKER_NO_PYDANTIC_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "WORKER_NO_PYDANTIC_OK" in proc.stdout


def test_voice_install_worker_gpt_sovits_progress_and_from_env_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offline regression: VoiceEngineInstallWorker._install_gpt_sovits passes env= keyword and updates progress."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from openvts_live.storage import gpt_sovits_assets, gpt_sovits_installer
    from openvts_live.storage.gpt_sovits_assets import (
        PINNED_V2PROPLUS_WEIGHTS,
        write_gpt_sovits_ready_stamp,
    )
    from openvts_live.ui.widgets.voice_install_dialog import VoiceEngineInstallWorker

    try:
        from tests._voice_private_python import (
            install_fake_gpu_torch_for_host,
            install_valid_private_python,
        )
    except ImportError:
        from _voice_private_python import (
            install_fake_gpu_torch_for_host,
            install_valid_private_python,
        )

    _app = QApplication.instance() or QApplication([])
    _ = _app
    monkeypatch.delenv("OPENVTS_APP_ROOT", raising=False)
    private_py = install_valid_private_python(tmp_path)
    install_fake_gpu_torch_for_host(tmp_path)
    rt_dir = tmp_path / "data" / "tts_runtime"
    rt_dir.mkdir(parents=True)
    pinned_digests = {rel: sha for rel, (_sz, sha) in PINNED_V2PROPLUS_WEIGHTS.items()}

    def _verify_populated_weights(weights_dir: Any, **_kw: Any) -> dict[str, Any]:
        wdir = Path(weights_dir)
        missing = [
            spec.rel_path
            for spec in DEFAULT_GPT_SOVITS_FILES
            if not (wdir / spec.rel_path).is_file()
        ]
        return {
            "ok": not missing,
            "weights_dir": str(wdir),
            "missing": missing,
            "corrupt": [],
            "verified": {},
            "digests": pinned_digests if not missing else {},
        }

    monkeypatch.setattr(gpt_sovits_assets, "verify_gpt_sovits_weights", _verify_populated_weights)

    seen_progress: list[Any] = []
    seen_cfg: list[GptSovitsSourceConfig] = []

    def _fake_install(runtime_dir: Any, **kwargs: Any) -> dict[str, Any]:
        seen_cfg.append(kwargs["source_config"])
        cb = kwargs["progress_cb"]
        cb(
            {
                "stage": "downloading",
                "percent": 42.0,
                "file": "s1v3.ckpt",
                "bytes_done": 1000,
                "bytes_total": 2000,
                "speed_bps": 500,
                "source": "https://hf-mirror.com/lj1995/GPT-SoVITS",
                "message_zh": "正在下载 s1v3.ckpt…",
            }
        )
        root, populated_cfg, _unused_py = _populate_valid_local_gsv(Path(runtime_dir))
        write_gpt_sovits_ready_stamp(
            root,
            digests=pinned_digests,
            python_exe=str(private_py),
            code_dir=populated_cfg.code_dir,
        )
        return {
            "engine_family": "gpt_sovits_v2proplus",
            "ready": True,
            "weights_ready": True,
            "code_ready": True,
            "python_ready": True,
            "runtime_dir": str(root),
            "hardware_probe": {"actual_backend": "cpu", "fallback_hint_zh": ""},
            "reason_zh": "已就绪",
        }

    monkeypatch.setattr(gpt_sovits_installer, "install_gpt_sovits_assets", _fake_install)
    cfg = AudioConfig(
        tts_tier="low",
        tts_runtime_dir=str(rt_dir),
        tts_gpt_sovits_python_exe=str(private_py),
    )
    worker = VoiceEngineInstallWorker(
        tier="low",
        runtime_dir=str(rt_dir),
        data_root=tmp_path / "data",
        python_exe="",
        audio_config=cfg,
        cancel_event=threading.Event(),
    )
    results: list[dict[str, Any]] = []
    worker.progress_detail.connect(seen_progress.append)
    worker.completed.connect(results.append)
    worker.run()

    assert results and results[0]["success"] is True
    assert (results[0].get("status") or {}).get("guard", {}).get("status") == "pass"
    assert len(seen_cfg) == 1
    assert any(
        getattr(snap, "current_file", "") == "s1v3.ckpt"
        and getattr(snap, "file_downloaded_bytes", None) == 1000
        and getattr(snap, "file_total_bytes", None) == 2000
        and getattr(snap, "file_percent", None) == 50
        and getattr(snap, "actual_source", "") == "https://hf-mirror.com/lj1995/GPT-SoVITS"
        for snap in seen_progress
    )


def test_remove_stale_ready_stamp_preserves_valid_env_and_cleans_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.storage.gpt_sovits_assets import (
        remove_stale_gpt_sovits_ready_stamp,
        write_gpt_sovits_ready_stamp,
    )

    rt = tmp_path / "rt"
    root, cfg, fake_py = _populate_valid_local_gsv(rt)
    stamp = write_gpt_sovits_ready_stamp(
        root,
        digests=cfg.file_sha256_overrides,
        python_exe=str(fake_py),
        code_dir=cfg.code_dir,
    )
    assert stamp.is_file()

    # 1. Valid local env -> stamp preserved when remove_stale_gpt_sovits_ready_stamp runs.
    monkeypatch.setattr(
        "openvts_live.storage.gpt_sovits_assets.probe_gpt_sovits_python_runtime",
        lambda *a, **k: {"python_exists": True, "python_ready": True, "missing_python_deps": []},
    )
    monkeypatch.setattr(
        "openvts_live.storage.gpt_sovits_assets.verify_gpt_sovits_weights",
        lambda *a, **k: {"ok": True, "missing": [], "corrupt": [], "verified": {}, "digests": {}},
    )
    assert remove_stale_gpt_sovits_ready_stamp(root) is False
    assert stamp.is_file()

    # 2. Stale stamp pointing to missing python_exe -> cleaned up on failure.
    write_gpt_sovits_ready_stamp(
        root,
        digests=cfg.file_sha256_overrides,
        python_exe=str(tmp_path / "missing_python.exe"),
        code_dir=cfg.code_dir,
    )
    assert remove_stale_gpt_sovits_ready_stamp(root) is True
    assert not stamp.exists()


def test_redirect_validator_allows_proxied_same_host_and_blocks_private_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from openvts_live.storage.gpt_sovits_installer import _validate_gsv_redirect
    from openvts_live.storage.model_downloader import ModelDownloadError

    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:7897")
    req = httpx.Request("GET", "https://huggingface.co/lj1995/GPT-SoVITS/resolve/rev/config.json")
    # Same-host relative redirect allowed even under active proxy.
    _validate_gsv_redirect(
        httpx.Response(307, headers={"location": "/api/resolve-cache/models/x"}, request=req)
    )
    # Cross-host HTTPS redirect to public hostname allowed under active proxy.
    _validate_gsv_redirect(
        httpx.Response(308, headers={"location": "https://huggingface.co/file"}, request=req)
    )
    # Loopback / private IP / TLS downgrade / credentials MUST still be rejected.
    for bad_loc in (
        "http://huggingface.co/downgrade",
        "https://127.0.0.1/secret",
        "https://localhost/secret",
        "https://192.168.1.1/secret",
        "https://user:pass@huggingface.co/secret",
    ):
        with pytest.raises(ModelDownloadError):
            _validate_gsv_redirect(
                httpx.Response(302, headers={"location": bad_loc}, request=req)
            )


def test_hardware_probe_real_subprocess_script_has_valid_python_syntax() -> None:
    """Run real subprocess hardware probe on bare sys.executable (guards against inline SyntaxError)."""
    res = probe_gpt_sovits_hardware_for_install(
        sys.executable,
        tier="medium",
        requested_backend="auto",
        vendor_detector=lambda: ("none", ""),
    )
    assert "SyntaxError" not in res.detail
    assert res.actual_backend == "cpu"
    assert res.used_cpu_fallback is True


def test_upgrade_reinstall_preserves_legacy_engines_unknown_files_and_reuses_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """v0.7.7+ upgrade/repair must preserve legacy engines, unknown files, and valid weights."""
    import shutil

    from openvts_live.storage.gpt_sovits_assets import write_gpt_sovits_ready_stamp

    rt = tmp_path / "tts_runtime"
    root, cfg, fake_py = _populate_valid_local_gsv(rt)
    weights_dir = gpt_sovits_weights_dir(rt)

    # Plant sibling legacy/other engine dirs & unknown user files across runtime_dir & gsv root.
    preserved_files: dict[Path, bytes] = {
        rt / "openvoice_v2" / "checkpoint.pth": b"legacy-openvoice-v2-weights",
        rt / "qwen_tts" / "model.safetensors": b"legacy-qwen-weights",
        rt / "moss_nano" / "lm.onnx": b"legacy-moss-nano-weights",
        rt / "cosyvoice3_gguf" / "model.gguf": b"cosyvoice3-weights",
        rt / "indextts25" / "model.gguf": b"indextts25-weights",
        rt / "user_unknown_root.dat": b"unknown-user-file-in-runtime-root",
        root / "user_note.txt": b"unknown-user-file-in-gsv-root",
        weights_dir / "user_extra_ref.bin": b"unknown-user-file-in-weights-dir",
    }
    for path, content in preserved_files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    def _snapshot_hashes(paths: list[Path]) -> dict[str, str]:
        return {str(p): _sha256_bytes(p.read_bytes()) for p in paths}

    weight_paths = [weights_dir / spec.rel_path for spec in DEFAULT_GPT_SOVITS_FILES]
    before_preserved = _snapshot_hashes(list(preserved_files.keys()))
    before_weights = _snapshot_hashes(weight_paths)

    monkeypatch.setattr(
        "openvts_live.storage.gpt_sovits_assets.probe_gpt_sovits_python_runtime",
        lambda *a, **k: {
            "python_exists": True,
            "python_ready": True,
            "missing_python_deps": [],
            "python_error": "",
        },
    )
    monkeypatch.setattr(
        "openvts_live.storage.gpt_sovits_installer.probe_gpt_sovits_python_runtime",
        lambda *a, **k: {
            "python_exists": True,
            "python_ready": True,
            "missing_python_deps": [],
            "python_error": "",
        },
    )

    # Case A: Stale v0.7.7 ready stamp + completely offline (zero network, zero pip) ->
    # repairs stamp in-place without re-downloading any weights or touching legacy assets.
    write_gpt_sovits_ready_stamp(
        root,
        digests=cfg.file_sha256_overrides,
        python_exe=str(tmp_path / "old_v077_python.exe"),
        code_dir=cfg.code_dir,
    )
    http_requests_a: list[str] = []

    def _offline_boom(req: httpx.Request) -> httpx.Response:
        http_requests_a.append(str(req.url))
        raise AssertionError(f"Offline repair must not issue HTTP request: {req.url}")

    with httpx.Client(transport=httpx.MockTransport(_offline_boom)) as offline_client:
        res_a = install_gpt_sovits_assets(
            rt,
            tier="low",
            source_config=cfg,
            client=offline_client,
            subprocess_runner=lambda *a, **k: pytest.fail("must not invoke pip"),
        )
    assert res_a["ready"] is True
    assert res_a["reused_existing"] is True
    assert http_requests_a == []
    assert _snapshot_hashes(list(preserved_files.keys())) == before_preserved
    assert _snapshot_hashes(weight_paths) == before_weights


    # Case B: Source code dir missing (e.g. code upgrade) -> downloads ONLY code zip,
    # reuses all 6 valid weights with ZERO weight HTTP requests!
    shutil.rmtree(root / "repo")
    code_zip_path = tmp_path / "custom_code_upgrade.zip"
    code_zip_bytes = _build_lean_code_zip(code_zip_path)
    cfg_b = GptSovitsSourceConfig(
        verify_sha256=True,
        file_sha256_overrides=dict(cfg.file_sha256_overrides),
        file_size_overrides=dict(cfg.file_size_overrides),
        code_archive_url="https://code.example.invalid/gsv_lean.zip",
        code_archive_sha256=_sha256_bytes(code_zip_bytes),
        python_exe=str(fake_py),
    )
    http_requests_b: list[str] = []

    def _code_only_handler(req: httpx.Request) -> httpx.Response:
        url_s = str(req.url)
        http_requests_b.append(url_s)
        if "gsv_lean.zip" in url_s:
            return httpx.Response(
                200,
                content=code_zip_bytes,
                headers={"Content-Length": str(len(code_zip_bytes))},
                request=req,
            )
        raise AssertionError(f"Valid weights must not be re-downloaded on code change: {url_s}")

    with httpx.Client(transport=httpx.MockTransport(_code_only_handler)) as code_client:
        res_b = install_gpt_sovits_assets(
            rt,
            tier="low",
            source_config=cfg_b,
            client=code_client,
            subprocess_runner=lambda *a, **k: pytest.fail("must not invoke pip"),
        )
    assert res_b["ready"] is True
    assert res_b["weights_meta"]["downloaded"] == []
    assert len(res_b["weights_meta"]["reused"]) == len(DEFAULT_GPT_SOVITS_FILES)
    assert all("gsv_lean.zip" in u for u in http_requests_b)
    assert _snapshot_hashes(list(preserved_files.keys())) == before_preserved
    assert _snapshot_hashes(weight_paths) == before_weights

    # Case C: 1 weight corrupted + 1 weight missing, other 4 valid.
    corrupt_rel = DEFAULT_GPT_SOVITS_FILES[0].rel_path  # s1v3.ckpt
    missing_rel = DEFAULT_GPT_SOVITS_FILES[4].rel_path  # config.json
    good_payloads = {
        spec.rel_path: (weights_dir / spec.rel_path).read_bytes()
        for spec in DEFAULT_GPT_SOVITS_FILES
    }
    untouched_paths = [
        weights_dir / spec.rel_path
        for spec in DEFAULT_GPT_SOVITS_FILES
        if spec.rel_path not in (corrupt_rel, missing_rel)
    ]
    before_untouched = _snapshot_hashes(untouched_paths)

    (weights_dir / corrupt_rel).write_bytes(b"corrupted-bytes!")
    (weights_dir / missing_rel).unlink()

    # C1: Offline repair when network unavailable -> fails closed, keeps all 4 valid weights & legacy assets intact.
    with httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(503, request=req))
    ) as fail_client, pytest.raises(GptSovitsInstallError):
        install_gpt_sovits_assets(
            rt,
            tier="low",
            source_config=cfg_b,
            client=fail_client,
            subprocess_runner=lambda *a, **k: pytest.fail("must not invoke pip"),
        )
    assert _snapshot_hashes(list(preserved_files.keys())) == before_preserved
    assert _snapshot_hashes(untouched_paths) == before_untouched

    # C2: Network available -> downloads ONLY the 1 corrupt + 1 missing weight, ZERO requests for the 4 valid weights!
    requested_rels: list[str] = []

    def _partial_repair_handler(req: httpx.Request) -> httpx.Response:
        url_s = str(req.url)
        for rel, body in good_payloads.items():
            if url_s.endswith(rel):
                if rel not in (corrupt_rel, missing_rel):
                    raise AssertionError(f"Already-valid weight must not be requested: {rel}")
                if rel not in requested_rels:
                    requested_rels.append(rel)
                return httpx.Response(
                    200,
                    content=body,
                    headers={"Content-Length": str(len(body))},
                    request=req,
                )
        return httpx.Response(404, request=req)

    with httpx.Client(transport=httpx.MockTransport(_partial_repair_handler)) as repair_client:
        res_c = install_gpt_sovits_assets(
            rt,
            tier="low",
            source_config=cfg_b,
            client=repair_client,
            subprocess_runner=lambda *a, **k: pytest.fail("must not invoke pip"),
        )
    assert res_c["ready"] is True
    assert set(requested_rels) == {corrupt_rel, missing_rel}
    assert set(res_c["weights_meta"]["downloaded"]) == {corrupt_rel, missing_rel}
    assert len(res_c["weights_meta"]["reused"]) == len(DEFAULT_GPT_SOVITS_FILES) - 2
    assert _snapshot_hashes(list(preserved_files.keys())) == before_preserved
    assert _snapshot_hashes(weight_paths) == before_weights


def test_isolated_python_env_strips_pollution_and_forces_utf8() -> None:
    polluted = {
        "PATH": "C:/Python311",
        "PYTHONHOME": "C:/host-python",
        "PYTHONPATH": "C:/polluted-site",
        "PYTHONUSERBASE": "C:/polluted-userbase",
        "PIP_TARGET": "C:/polluted-target",
        "PIP_PREFIX": "C:/polluted-prefix",
        "PIP_ROOT": "C:/polluted-root",
        "PIP_BUILD_TRACKER": "C:/polluted-tracker",
        "PIP_NO_INDEX": "1",
        "PIP_FIND_LINKS": "C:/polluted-links",
        "PIP_INDEX_URL": "https://public.example/simple",
        "PIP_EXTRA_INDEX_URL": "https://extra.example/simple",
        "PIP_CONFIG_FILE": "C:/polluted/pip.ini",
        "UV_INDEX": "https://uv-index.example/simple",
        "UV_INDEX_URL": "https://uv.example/simple",
        "UV_EXTRA_INDEX_URL": "https://uv-extra.example/simple",
        "UV_DEFAULT_INDEX": "https://uv-default.example/simple",
        "UV_FIND_LINKS": "C:/polluted-uv-links",
        "UV_INDEX_STRATEGY": "unsafe-best-match",
        "UV_NO_INDEX": "1",
        "UV_TORCH_BACKEND": "cpu",
        "UV_CONFIG_FILE": "C:/polluted/uv.toml",
        "UV_NO_CONFIG": "0",
        "UV_PROJECT": "C:/polluted-project",
        "UV_CACHE_DIR": "C:/confined/uv-cache",
        "uv_find_links": "C:/lowercase-polluted-uv-links",
        "pythonpath": "C:/lowercase-polluted-site",
        "OPENVTS_MIRROR_MODE": "cn",
    }
    cleaned = _build_isolated_python_env(polluted)
    for key in (
        "PYTHONHOME",
        "PYTHONPATH",
        "PYTHONUSERBASE",
        "PIP_TARGET",
        "PIP_PREFIX",
        "PIP_ROOT",
        "PIP_BUILD_TRACKER",
        "PIP_NO_INDEX",
        "PIP_FIND_LINKS",
        "PIP_INDEX_URL",
        "PIP_EXTRA_INDEX_URL",
        "UV_INDEX",
        "UV_INDEX_URL",
        "UV_EXTRA_INDEX_URL",
        "UV_DEFAULT_INDEX",
        "UV_FIND_LINKS",
        "UV_INDEX_STRATEGY",
        "UV_NO_INDEX",
        "UV_TORCH_BACKEND",
        "UV_CONFIG_FILE",
        "UV_PROJECT",
        "uv_find_links",
        "pythonpath",
    ):
        assert key not in cleaned
    assert cleaned["PIP_CONFIG_FILE"] == os.devnull
    assert cleaned["UV_NO_CONFIG"] == "1"
    assert cleaned["UV_CACHE_DIR"] == "C:/confined/uv-cache"
    assert cleaned["PYTHONNOUSERSITE"] == "1"
    assert cleaned["PIP_DISABLE_PIP_VERSION_CHECK"] == "1"
    assert cleaned["PYTHONUTF8"] == "1"
    assert cleaned["PYTHONIOENCODING"] == "utf-8"
    assert cleaned["PATH"] == "C:/Python311"
    assert cleaned["OPENVTS_MIRROR_MODE"] == "cn"


def test_find_private_uv_prefers_private_layout_then_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    py_exe = tmp_path / "runtime" / "python" / "python.exe"
    py_exe.parent.mkdir(parents=True)
    py_exe.write_bytes(b"fake-python")
    scripts_uv = py_exe.parent / "Scripts" / "uv.exe"
    scripts_uv.parent.mkdir()
    scripts_uv.write_bytes(b"private-uv")
    monkeypatch.setattr(
        "openvts_live.storage.gpt_sovits_installer.shutil.which",
        lambda _name: "C:/global/uv.exe",
    )
    assert _find_private_uv(py_exe) == str(scripts_uv)

    parent_uv = py_exe.parent / "uv.exe"
    parent_uv.write_bytes(b"parent-uv")
    assert _find_private_uv(py_exe) == str(parent_uv)

    parent_uv.unlink()
    scripts_uv.unlink()
    assert _find_private_uv(py_exe) == "C:/global/uv.exe"


def test_private_scripts_uv_is_used_without_probing_pip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt = tmp_path / "tts_runtime"
    root = gpt_sovits_root_dir(rt)
    py_exe = tmp_path / "runtime" / "python" / "python.exe"
    py_exe.parent.mkdir(parents=True)
    py_exe.write_bytes(b"fake-python")
    uv_exe = py_exe.parent / "Scripts" / "uv.exe"
    uv_exe.parent.mkdir()
    uv_exe.write_bytes(b"private-uv")
    cfg = GptSovitsSourceConfig(python_exe=str(py_exe))

    probe_calls = {"count": 0}

    def _fake_probe(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        probe_calls["count"] += 1
        if probe_calls["count"] == 1:
            return {
                "python_ready": False,
                "missing_python_deps": ["packaging"],
                "python_error": "",
            }
        return {"python_ready": True, "missing_python_deps": [], "python_error": ""}

    monkeypatch.setattr(
        "openvts_live.storage.gpt_sovits_installer.probe_gpt_sovits_python_runtime",
        _fake_probe,
    )
    monkeypatch.setattr(
        "openvts_live.storage.gpt_sovits_installer.probe_gpt_sovits_worker_entry",
        lambda *_args, **_kwargs: {"ok": True},
    )

    calls: list[tuple[list[str], dict[str, Any]]] = []

    def _fake_run(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append((list(cmd), dict(kwargs)))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(
        "openvts_live.storage.gpt_sovits_installer.subprocess.run",
        _fake_run,
    )
    result = ensure_gpt_sovits_python_deps(
        rt,
        source_config=cfg,
        tier="low",
    )
    assert result["ok"] is True
    assert result["installed_packages"] == ["packaging"]
    assert len(calls) == 1
    cmd, kwargs = calls[0]
    assert cmd[0] == str(uv_exe)
    assert cmd[1:3] == ["pip", "install"]
    assert cmd[cmd.index("--python") + 1] == str(py_exe)
    assert cmd[cmd.index("--target") + 1] == str(root / "pydeps")
    assert kwargs["encoding"] == "utf-8"
    assert kwargs["errors"] == "replace"
    assert kwargs["stdin"] is subprocess.DEVNULL
    if sys.platform == "win32":
        assert kwargs["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0)


def test_private_uv_install_blocks_host_uv_index_and_config_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt = tmp_path / "tts_runtime"
    root = gpt_sovits_root_dir(rt)
    py_exe = tmp_path / "runtime" / "python" / "python.exe"
    py_exe.parent.mkdir(parents=True)
    py_exe.write_bytes(b"fake-python")
    uv_exe = py_exe.parent / "Scripts" / "uv.exe"
    uv_exe.parent.mkdir()
    uv_exe.write_bytes(b"private-uv")
    polluted_uv_toml = tmp_path / "polluted-uv.toml"
    polluted_uv_toml.write_text(
        '[[index]]\nurl = "https://host-extra.example/simple"\n',
        encoding="utf-8",
    )
    confined_uv_cache = tmp_path / "confined-uv-cache"
    for key, value in {
        "UV_INDEX": "https://host-extra.example/simple",
        "UV_INDEX_URL": "https://host-legacy.example/simple",
        "UV_EXTRA_INDEX_URL": "https://host-extra-legacy.example/simple",
        "UV_DEFAULT_INDEX": "https://host-default.example/simple",
        "UV_FIND_LINKS": str(tmp_path / "host-find-links"),
        "UV_INDEX_STRATEGY": "unsafe-best-match",
        "UV_NO_INDEX": "1",
        "UV_TORCH_BACKEND": "cpu",
        "UV_CONFIG_FILE": str(polluted_uv_toml),
        "UV_NO_CONFIG": "0",
        "UV_CACHE_DIR": str(confined_uv_cache),
    }.items():
        monkeypatch.setenv(key, value)

    custom_index = "https://pypi.intranet.example/simple"
    cfg = GptSovitsSourceConfig(
        python_exe=str(py_exe),
        pip_index_url=custom_index,
    )
    probe_calls = {"count": 0}

    def _fake_probe(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        probe_calls["count"] += 1
        if probe_calls["count"] == 1:
            return {
                "python_ready": False,
                "missing_python_deps": ["packaging"],
                "python_error": "",
            }
        return {"python_ready": True, "missing_python_deps": [], "python_error": ""}

    monkeypatch.setattr(
        "openvts_live.storage.gpt_sovits_installer.probe_gpt_sovits_python_runtime",
        _fake_probe,
    )
    monkeypatch.setattr(
        "openvts_live.storage.gpt_sovits_installer.probe_gpt_sovits_worker_entry",
        lambda *_args, **_kwargs: {"ok": True},
    )

    calls: list[tuple[list[str], dict[str, Any]]] = []

    def _fake_run(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append((list(cmd), dict(kwargs)))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(
        "openvts_live.storage.gpt_sovits_installer.subprocess.run",
        _fake_run,
    )
    result = ensure_gpt_sovits_python_deps(rt, source_config=cfg, tier="low")

    assert result["ok"] is True
    assert result["installed_packages"] == ["packaging"]
    assert len(calls) == 1
    cmd, kwargs = calls[0]
    assert cmd[0] == str(uv_exe)
    assert cmd[1:3] == ["pip", "install"]
    assert cmd[cmd.index("--python") + 1] == str(py_exe)
    assert cmd[cmd.index("--target") + 1] == str(root / "pydeps")
    assert cmd[cmd.index("--index-url") + 1] == custom_index

    child_env = kwargs["env"]
    child_env_upper = {str(key).upper() for key in child_env}
    for key in (
        "UV_INDEX",
        "UV_INDEX_URL",
        "UV_EXTRA_INDEX_URL",
        "UV_DEFAULT_INDEX",
        "UV_FIND_LINKS",
        "UV_INDEX_STRATEGY",
        "UV_NO_INDEX",
        "UV_TORCH_BACKEND",
        "UV_CONFIG_FILE",
    ):
        assert key not in child_env_upper
    assert child_env["UV_NO_CONFIG"] == "1"
    assert child_env["PIP_CONFIG_FILE"] == os.devnull
    assert child_env["UV_CACHE_DIR"] == str(confined_uv_cache)


def test_pip_probe_failure_and_timeout_details_are_reported_and_redacted() -> None:
    fake_py = Path("python.exe")
    captured: dict[str, Any] = {}

    def _failing_runner(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured.update(kwargs)
        return subprocess.CompletedProcess(
            cmd,
            1,
            stdout="stdout tail",
            stderr=(
                "Traceback (most recent call last):\n"
                "ERROR: token=supersecret123\n"
                "ModuleNotFoundError: No module named 'pip'"
            ),
        )

    ok, detail = _probe_private_python_pip(
        fake_py,
        env={"PATH": "C:/Python311"},
        runner=_failing_runner,
    )
    assert ok is False
    assert captured["timeout"] == 60.0
    assert captured["encoding"] == "utf-8"
    assert captured["errors"] == "replace"
    assert captured["stdin"] is subprocess.DEVNULL
    assert "creationflags" not in captured
    assert "退出码 1" in detail
    assert "No module named 'pip'" in detail
    assert "supersecret123" not in detail
    assert "token=***" in detail

    def _timeout_runner(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(
            cmd,
            float(kwargs.get("timeout", 60)),
            output="partial stdout",
            stderr="partial stderr",
        )

    ok_timeout, timeout_detail = _probe_private_python_pip(
        fake_py,
        env={},
        runner=_timeout_runner,
    )
    assert ok_timeout is False
    assert "超时" in timeout_detail
    assert "TimeoutExpired" in timeout_detail
    assert "partial stderr" in timeout_detail

    def _boom_runner(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise OSError("spawn failed sk-secret123456")

    ok_boom, boom_detail = _probe_private_python_pip(
        fake_py,
        env={},
        runner=_boom_runner,
    )
    assert ok_boom is False
    assert "OSError" in boom_detail
    assert "spawn failed" in boom_detail
    assert "sk-secret123456" not in boom_detail


def test_missing_pip_failure_message_contains_real_probe_and_repair_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt = tmp_path / "tts_runtime"
    _root, cfg, _fake_py = _populate_valid_local_gsv(rt)
    monkeypatch.setattr(
        "openvts_live.storage.gpt_sovits_installer.probe_gpt_sovits_python_runtime",
        lambda *_args, **_kwargs: {
            "python_ready": False,
            "missing_python_deps": ["packaging"],
            "python_error": "",
        },
    )
    monkeypatch.setenv("OPENVTS_GET_PIP_URL", "https://mock.invalid/get-pip.py")

    def _runner(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[1:4] == ["-m", "pip", "--version"]:
            return subprocess.CompletedProcess(
                cmd,
                1,
                stdout="",
                stderr="No module named pip token=topsecret999",
            )
        if cmd[1:4] == ["-m", "ensurepip", "--upgrade"]:
            return subprocess.CompletedProcess(
                cmd,
                1,
                stdout="",
                stderr="No module named ensurepip",
            )
        raise AssertionError(f"unexpected command: {cmd}")

    with (
        httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(503, request=req))) as client,
        pytest.raises(GptSovitsInstallError) as excinfo,
    ):
        ensure_gpt_sovits_python_deps(
            rt,
            source_config=cfg,
            tier="low",
            client=client,
            subprocess_runner=_runner,
        )
    message = str(excinfo.value)
    assert "pip --version 探测失败" in message
    assert "退出码 1" in message
    assert "No module named ensurepip" in message
    assert "topsecret999" not in message
    assert "token=***" in message


def test_missing_pip_ensurepip_success_and_cleaned_subprocess_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt = tmp_path / "tts_runtime"
    _root, cfg, fake_py = _populate_valid_local_gsv(rt)
    monkeypatch.setenv("PYTHONPATH", "C:/polluted-site")
    monkeypatch.setenv("PIP_TARGET", "C:/polluted-target")
    monkeypatch.delenv("PYTHONUTF8", raising=False)

    probe_calls = {"count": 0}

    def _fake_probe(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        probe_calls["count"] += 1
        if probe_calls["count"] == 1:
            return {
                "python_ready": False,
                "missing_python_deps": ["packaging"],
                "python_error": "",
            }
        return {"python_ready": True, "missing_python_deps": [], "python_error": ""}

    monkeypatch.setattr(
        "openvts_live.storage.gpt_sovits_installer.probe_gpt_sovits_python_runtime",
        _fake_probe,
    )

    commands: list[list[str]] = []
    calls: list[dict[str, Any]] = []
    pip_probe_count = {"count": 0}

    def _runner(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        cmd_list = list(cmd)
        commands.append(cmd_list)
        calls.append(dict(kwargs))
        if cmd_list[1:4] == ["-m", "pip", "--version"]:
            pip_probe_count["count"] += 1
            if pip_probe_count["count"] == 1:
                return subprocess.CompletedProcess(
                    cmd_list,
                    1,
                    stdout="",
                    stderr="ModuleNotFoundError: No module named pip",
                )
            return subprocess.CompletedProcess(cmd_list, 0, stdout="pip 25.0", stderr="")
        if cmd_list[1:4] == ["-m", "ensurepip", "--upgrade"]:
            return subprocess.CompletedProcess(cmd_list, 0, stdout="Successfully installed pip", stderr="")
        if "-m" in cmd_list and "pip" in cmd_list and "install" in cmd_list:
            return subprocess.CompletedProcess(cmd_list, 0, stdout="", stderr="")
        raise AssertionError(f"unexpected command: {cmd_list}")

    result = ensure_gpt_sovits_python_deps(
        rt,
        source_config=cfg,
        tier="low",
        subprocess_runner=_runner,
    )
    assert result["ok"] is True
    assert result["installed_packages"] == ["packaging"]
    assert any(cmd[1:4] == ["-m", "ensurepip", "--upgrade"] for cmd in commands)
    assert any("-m" in cmd and "pip" in cmd and "install" in cmd for cmd in commands)
    for kwargs in calls:
        assert kwargs["encoding"] == "utf-8"
        assert kwargs["errors"] == "replace"
        assert kwargs["stdin"] is subprocess.DEVNULL
        assert "creationflags" not in kwargs
        child_env = kwargs["env"]
        assert "PYTHONPATH" not in child_env
        assert "PIP_TARGET" not in child_env
        assert child_env["PYTHONNOUSERSITE"] == "1"
        assert child_env["PIP_DISABLE_PIP_VERSION_CHECK"] == "1"
        assert child_env["PYTHONUTF8"] == "1"
        assert child_env["PYTHONIOENCODING"] == "utf-8"


def test_missing_pip_downloads_validates_get_pip_and_installs_with_mirror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt = tmp_path / "tts_runtime"
    root, cfg, fake_py = _populate_valid_local_gsv(rt)
    script = b"# pip bootstrap script\n" + (b"pip = 'pip'\n" * 5000)
    assert len(script) >= 50_000
    monkeypatch.setenv("OPENVTS_GET_PIP_URL", "https://mock.invalid/get-pip.py")

    probe_calls = {"count": 0}

    def _fake_probe(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        probe_calls["count"] += 1
        if probe_calls["count"] == 1:
            return {
                "python_ready": False,
                "missing_python_deps": ["packaging"],
                "python_error": "",
            }
        return {"python_ready": True, "missing_python_deps": [], "python_error": ""}

    monkeypatch.setattr(
        "openvts_live.storage.gpt_sovits_installer.probe_gpt_sovits_python_runtime",
        _fake_probe,
    )

    pip_probe_count = {"count": 0}
    commands: list[list[str]] = []
    progress_events: list[dict[str, Any]] = []

    def _runner(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        cmd_list = list(cmd)
        commands.append(cmd_list)
        if cmd_list[1:4] == ["-m", "pip", "--version"]:
            pip_probe_count["count"] += 1
            if pip_probe_count["count"] == 1:
                return subprocess.CompletedProcess(
                    cmd_list,
                    1,
                    stdout="",
                    stderr="ModuleNotFoundError: No module named pip",
                )
            return subprocess.CompletedProcess(cmd_list, 0, stdout="pip 25.0", stderr="")
        if cmd_list[1:4] == ["-m", "ensurepip", "--upgrade"]:
            return subprocess.CompletedProcess(
                cmd_list,
                1,
                stdout="",
                stderr="No module named ensurepip",
            )
        if len(cmd_list) > 2 and str(cmd_list[1]).endswith("get-pip.py"):
            return subprocess.CompletedProcess(cmd_list, 0, stdout="Successfully installed pip", stderr="")
        if "-m" in cmd_list and "pip" in cmd_list and "install" in cmd_list:
            return subprocess.CompletedProcess(cmd_list, 0, stdout="", stderr="")
        raise AssertionError(f"unexpected command: {cmd_list}")

    seen_urls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(
            200,
            content=script,
            headers={"Content-Length": str(len(script))},
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        result = ensure_gpt_sovits_python_deps(
            rt,
            source_config=cfg,
            tier="low",
            client=client,
            progress_cb=progress_events.append,
            subprocess_runner=_runner,
        )

    get_pip_path = root / "downloads" / "get-pip.py"
    assert result["ok"] is True
    assert get_pip_path.read_bytes() == script
    assert seen_urls and all("https://mock.invalid/get-pip.py" in url for url in seen_urls)
    get_pip_commands = [
        cmd for cmd in commands if len(cmd) > 2 and str(cmd[1]).endswith("get-pip.py")
    ]
    assert len(get_pip_commands) == 1
    assert get_pip_commands[0] == [
        str(fake_py),
        str(get_pip_path),
        "--no-warn-script-location",
        "--disable-pip-version-check",
        "--no-input",
        "--progress-bar",
        "off",
        "--index-url",
        "https://pypi.org/simple",
    ]
    assert any(
        "pip" in str(event.get("message_zh") or "")
        and ("get-pip" in str(event.get("message_zh") or "") or "ensurepip" in str(event.get("message_zh") or ""))
        for event in progress_events
    )


@pytest.mark.parametrize(
    ("payload", "expected_fragment"),
    [
        (b"<html>blocked</html>", "文件过小"),
        (b"x" * 60_000, "缺少 pip 关键字"),
    ],
)
def test_missing_pip_rejects_invalid_get_pip_script_without_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    payload: bytes,
    expected_fragment: str,
) -> None:
    rt = tmp_path / "tts_runtime"
    root, cfg, _fake_py = _populate_valid_local_gsv(rt)
    monkeypatch.setenv("OPENVTS_GET_PIP_URL", "https://mock.invalid/get-pip.py")
    monkeypatch.setattr(
        "openvts_live.storage.gpt_sovits_installer.probe_gpt_sovits_python_runtime",
        lambda *_args, **_kwargs: {
            "python_ready": False,
            "missing_python_deps": ["packaging"],
            "python_error": "",
        },
    )
    commands: list[list[str]] = []

    def _runner(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        cmd_list = list(cmd)
        commands.append(cmd_list)
        if cmd_list[1:4] == ["-m", "pip", "--version"]:
            return subprocess.CompletedProcess(
                cmd_list,
                1,
                stdout="",
                stderr="ModuleNotFoundError: No module named pip",
            )
        if cmd_list[1:4] == ["-m", "ensurepip", "--upgrade"]:
            return subprocess.CompletedProcess(
                cmd_list,
                1,
                stdout="",
                stderr="No module named ensurepip",
            )
        pytest.fail(f"invalid get-pip.py must not execute: {cmd_list}")

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=payload,
            headers={"Content-Length": str(len(payload))},
            request=request,
        )

    with (
        httpx.Client(transport=httpx.MockTransport(_handler)) as client,
        pytest.raises(GptSovitsInstallError) as excinfo,
    ):
        ensure_gpt_sovits_python_deps(
            rt,
            source_config=cfg,
            tier="low",
            client=client,
            subprocess_runner=_runner,
        )
    message = str(excinfo.value)
    assert expected_fragment in message
    assert "get-pip.py" in message
    assert "已拒绝执行" in message
    assert not any(
        len(cmd) > 2 and str(cmd[1]).endswith("get-pip.py") for cmd in commands
    )
    assert not (root / "downloads" / "get-pip.py").exists()


def test_get_pip_candidate_urls_mirror_modes_and_explicit_override() -> None:
    cn_urls = _resolve_get_pip_candidate_urls(GptSovitsSourceConfig(mirror_mode="cn"), env={})
    assert cn_urls[0] == GET_PIP_CN_URL
    assert GET_PIP_BOOTSTRAP_URL in cn_urls
    assert GET_PIP_GITHUB_RAW_URL in cn_urls
    assert any("gh-proxy.com/" in url for url in cn_urls)

    global_urls = _resolve_get_pip_candidate_urls(
        GptSovitsSourceConfig(mirror_mode="global"), env={}
    )
    assert global_urls[0] == GET_PIP_BOOTSTRAP_URL
    assert GET_PIP_GITHUB_RAW_URL in global_urls

    override = "http://127.0.0.1:8765/get-pip.py"
    assert _resolve_get_pip_candidate_urls(
        GptSovitsSourceConfig(allow_insecure_http=True),
        env={"OPENVTS_GET_PIP_URL": override},
    ) == (override,)
    with pytest.raises(GptSovitsInstallError):
        _resolve_get_pip_candidate_urls(
            GptSovitsSourceConfig(allow_insecure_http=False),
            env={"OPENVTS_GET_PIP_URL": override},
        )

    mirror_urls = _resolve_get_pip_candidate_urls(
        GptSovitsSourceConfig(mirror_mode="cn", github_mirror="https://mirror.example"),
        env={},
    )
    assert mirror_urls[0] == f"https://mirror.example/{GET_PIP_GITHUB_RAW_URL}"


def test_ensure_private_python_pip_honors_cancellation_before_repair(tmp_path: Path) -> None:
    cancel_event = threading.Event()
    cancel_event.set()
    with pytest.raises(GptSovitsInstallCancelled):
        _ensure_private_python_pip(
            tmp_path / "python.exe",
            root=tmp_path,
            source_config=GptSovitsSourceConfig(),
            env={},
            cancel_event=cancel_event,
            runner=lambda *_args, **_kwargs: pytest.fail("cancelled repair must not run"),
        )


def test_pip_subprocess_kwargs_creationflags_only_for_real_windows_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("openvts_live.storage.gpt_sovits_installer.os.name", "nt")
    real = _pip_subprocess_kwargs(
        env={"PYTHONPATH": "C:/polluted"},
        timeout=60,
        runner_is_injected=False,
    )
    assert real["encoding"] == "utf-8"
    assert real["errors"] == "replace"
    assert real["stdin"] is subprocess.DEVNULL
    assert real["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0)
    injected = _pip_subprocess_kwargs(env={}, timeout=60, runner_is_injected=True)
    assert "creationflags" not in injected


def test_voice_install_dialog_error_copy_has_no_audit_license_phrase() -> None:
    dialog_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "openvts_live"
        / "ui"
        / "widgets"
        / "voice_install_dialog.py"
    )
    text = dialog_path.read_text(encoding="utf-8")
    assert "weights 许可尚未完全厘清" not in text
    assert "许可尚未完全厘清" not in text
    assert "检测到损坏或校验不通过的模型文件，已中止安装" in text
    assert "可切换下载源或在设置中配置本地目录后重试" in text
    assert "许可声明：部分上游预训练权重许可尚未完全明确" in text
    assert "上游预训练权重按其原项目许可提供" not in text


def test_validate_get_pip_script_checks_size_and_pip_keyword(tmp_path: Path) -> None:
    tiny = tmp_path / "tiny.py"
    tiny.write_bytes(b"pip")
    assert "文件过小" in _validate_get_pip_script(tiny)

    no_keyword = tmp_path / "no_keyword.py"
    no_keyword.write_bytes(b"x" * 60_000)
    assert "缺少 pip 关键字" in _validate_get_pip_script(no_keyword)

    valid = tmp_path / "valid.py"
    valid.write_bytes(b"# pip bootstrap\n" + b"x" * 60_000)
    assert _validate_get_pip_script(valid) == ""


def test_get_pip_candidate_urls_refuse_public_defaults_for_custom_index_or_offline() -> None:
    custom = GptSovitsSourceConfig(pip_index_url="https://pypi.intranet.example/simple")
    with pytest.raises(GptSovitsInstallError) as excinfo:
        _resolve_get_pip_candidate_urls(custom, env={})
    message = str(excinfo.value)
    assert "OPENVTS_GET_PIP_URL" in message
    assert "预装 pip" in message
    assert "公网默认 get-pip.py" in message

    with pytest.raises(GptSovitsInstallError):
        _resolve_get_pip_candidate_urls(
            GptSovitsSourceConfig(),
            env={"OPENVTS_PIP_INDEX": "https://pypi.intranet.example/simple"},
        )

    offline = GptSovitsSourceConfig(offline_dir="D:/offline/gsv")
    with pytest.raises(GptSovitsInstallError) as offline_exc:
        _resolve_get_pip_candidate_urls(offline, env={})
    assert "离线目录模式" in str(offline_exc.value)
    assert "OPENVTS_GET_PIP_URL" in str(offline_exc.value)
    assert "预装 pip" in str(offline_exc.value)

    override = "https://mock.invalid/get-pip.py"
    assert _resolve_get_pip_candidate_urls(
        custom, env={"OPENVTS_GET_PIP_URL": override}
    ) == (override,)
    assert _resolve_get_pip_candidate_urls(
        offline, env={"OPENVTS_GET_PIP_URL": override}
    ) == (override,)


def test_custom_pip_index_missing_pip_never_requests_public_get_pip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt = tmp_path / "tts_runtime"
    root, cfg, _fake_py = _populate_valid_local_gsv(rt)
    cfg.pip_index_url = "https://pypi.intranet.example/simple"
    monkeypatch.delenv("OPENVTS_GET_PIP_URL", raising=False)
    monkeypatch.setenv("PIP_EXTRA_INDEX_URL", "https://extra.public.example/simple")
    polluted_cfg = tmp_path / "polluted-pip.ini"
    polluted_cfg.write_text(
        "[global]\nextra-index-url = https://extra.public.example/simple\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PIP_CONFIG_FILE", str(polluted_cfg))
    monkeypatch.setattr(
        "openvts_live.storage.gpt_sovits_installer.probe_gpt_sovits_python_runtime",
        lambda *_args, **_kwargs: {
            "python_ready": False,
            "missing_python_deps": ["packaging"],
            "python_error": "",
        },
    )
    commands: list[list[str]] = []

    def _runner(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        cmd_list = list(cmd)
        commands.append(cmd_list)
        if cmd_list[1:4] == ["-m", "pip", "--version"]:
            return subprocess.CompletedProcess(
                cmd_list, 1, stdout="", stderr="No module named pip"
            )
        if cmd_list[1:4] == ["-m", "ensurepip", "--upgrade"]:
            return subprocess.CompletedProcess(
                cmd_list, 1, stdout="", stderr="No module named ensurepip"
            )
        pytest.fail(f"get-pip.py must not run without explicit bootstrap URL: {cmd_list}")

    requested: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        return httpx.Response(500, request=request)

    with (
        httpx.Client(transport=httpx.MockTransport(_handler)) as client,
        pytest.raises(GptSovitsInstallError) as excinfo,
    ):
        ensure_gpt_sovits_python_deps(
            rt,
            source_config=cfg,
            tier="low",
            client=client,
            subprocess_runner=_runner,
        )
    message = str(excinfo.value)
    assert requested == []
    assert not any(
        len(cmd) > 2 and str(cmd[1]).endswith("get-pip.py") for cmd in commands
    )
    assert "OPENVTS_GET_PIP_URL" in message
    assert "预装 pip" in message
    assert "公网默认 get-pip.py" in message
    assert not (root / "downloads" / "get-pip.py").exists()


def test_custom_pip_index_with_explicit_get_pip_url_keeps_outbound_paths_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt = tmp_path / "tts_runtime"
    root, cfg, fake_py = _populate_valid_local_gsv(rt)
    custom_index = "https://pypi.intranet.example/simple"
    explicit_url = "https://mock.invalid/intranet/get-pip.py"
    cfg.pip_index_url = custom_index
    script = b"# pip bootstrap script\n" + (b"pip = 'pip'\n" * 5000)
    assert len(script) >= 50_000
    monkeypatch.setenv("OPENVTS_GET_PIP_URL", explicit_url)
    monkeypatch.setenv("PIP_EXTRA_INDEX_URL", "https://extra.public.example/simple")
    polluted_cfg = tmp_path / "polluted-pip.ini"
    polluted_cfg.write_text(
        "[global]\nextra-index-url = https://extra.public.example/simple\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PIP_CONFIG_FILE", str(polluted_cfg))

    probe_calls = {"count": 0}

    def _fake_probe(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        probe_calls["count"] += 1
        if probe_calls["count"] == 1:
            return {
                "python_ready": False,
                "missing_python_deps": ["packaging"],
                "python_error": "",
            }
        return {"python_ready": True, "missing_python_deps": [], "python_error": ""}

    monkeypatch.setattr(
        "openvts_live.storage.gpt_sovits_installer.probe_gpt_sovits_python_runtime",
        _fake_probe,
    )

    pip_probe_count = {"count": 0}
    commands: list[list[str]] = []
    child_envs: list[dict[str, str]] = []

    def _runner(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        cmd_list = list(cmd)
        commands.append(cmd_list)
        child_envs.append(dict(kwargs.get("env") or {}))
        if cmd_list[1:4] == ["-m", "pip", "--version"]:
            pip_probe_count["count"] += 1
            if pip_probe_count["count"] == 1:
                return subprocess.CompletedProcess(
                    cmd_list, 1, stdout="", stderr="ModuleNotFoundError: No module named pip"
                )
            return subprocess.CompletedProcess(cmd_list, 0, stdout="pip 25.0", stderr="")
        if cmd_list[1:4] == ["-m", "ensurepip", "--upgrade"]:
            return subprocess.CompletedProcess(
                cmd_list, 1, stdout="", stderr="No module named ensurepip"
            )
        if len(cmd_list) > 2 and str(cmd_list[1]).endswith("get-pip.py"):
            return subprocess.CompletedProcess(
                cmd_list, 0, stdout="Successfully installed pip", stderr=""
            )
        if "-m" in cmd_list and "pip" in cmd_list and "install" in cmd_list:
            return subprocess.CompletedProcess(cmd_list, 0, stdout="", stderr="")
        raise AssertionError(f"unexpected command: {cmd_list}")

    seen_urls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(
            200,
            content=script,
            headers={"Content-Length": str(len(script))},
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        result = ensure_gpt_sovits_python_deps(
            rt,
            source_config=cfg,
            tier="low",
            client=client,
            subprocess_runner=_runner,
        )

    get_pip_path = root / "downloads" / "get-pip.py"
    assert result["ok"] is True
    assert get_pip_path.read_bytes() == script
    assert seen_urls and all(url == explicit_url for url in seen_urls)
    get_pip_commands = [
        cmd for cmd in commands if len(cmd) > 2 and str(cmd[1]).endswith("get-pip.py")
    ]
    assert len(get_pip_commands) == 1
    assert get_pip_commands[0][-2:] == ["--index-url", custom_index]
    install_commands = [
        cmd for cmd in commands if "-m" in cmd and "pip" in cmd and "install" in cmd
    ]
    assert install_commands
    for cmd in install_commands:
        assert "--index-url" in cmd
        assert cmd[cmd.index("--index-url") + 1] == custom_index
    assert child_envs
    for child_env in child_envs:
        assert "PIP_INDEX_URL" not in child_env
        assert "PIP_EXTRA_INDEX_URL" not in child_env
        assert child_env["PIP_CONFIG_FILE"] == os.devnull
    assert str(fake_py) in {str(cmd[0]) for cmd in commands}


@pytest.mark.parametrize("mode", ["downloads-dir", "dest", "part"])
def test_download_file_resumable_rejects_reparse_paths_before_network(
    tmp_path: Path, mode: str
) -> None:
    case = tmp_path / mode
    outside = case / "outside"
    outside.mkdir(parents=True)
    downloads = case / "root" / "downloads"
    downloads.parent.mkdir(parents=True)
    if mode == "downloads-dir":
        if not _make_junction(downloads, outside):
            pytest.skip("cannot create directory junction/symlink on this host")
    else:
        downloads.mkdir()
        target = downloads / ("get-pip.py" if mode == "dest" else "get-pip.py.part")
        if not _make_junction(target, outside):
            pytest.skip("cannot create directory junction/symlink on this host")

    requested: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        return httpx.Response(200, content=b"not used", request=request)

    try:
        with (
            httpx.Client(transport=httpx.MockTransport(_handler)) as client,
            pytest.raises(GptSovitsInstallError) as excinfo,
        ):
            download_file_resumable(
                ["https://mock.invalid/get-pip.py"],
                downloads / "get-pip.py",
                expected_size=0,
                expected_sha256="",
                label="get-pip.py",
                client=client,
            )
        assert "符号链接或重解析点" in str(excinfo.value)
        assert "get-pip.py" in str(excinfo.value)
        assert requested == []
        assert list(outside.iterdir()) == []
    finally:
        _remove_reparse_link(downloads / "get-pip.py.part")
        _remove_reparse_link(downloads / "get-pip.py")
        _remove_reparse_link(downloads)


@pytest.mark.parametrize("mode", ["downloads-dir", "dest", "part"])
def test_get_pip_bootstrap_reparse_paths_rejected_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    rt = tmp_path / "tts_runtime"
    root, cfg, _fake_py = _populate_valid_local_gsv(rt)
    outside = tmp_path / "outside"
    outside.mkdir()
    downloads = root / "downloads"
    if mode == "downloads-dir":
        root.mkdir(parents=True, exist_ok=True)
        if not _make_junction(downloads, outside):
            pytest.skip("cannot create directory junction/symlink on this host")
    else:
        downloads.mkdir(parents=True, exist_ok=True)
        target = downloads / ("get-pip.py" if mode == "dest" else "get-pip.py.part")
        if not _make_junction(target, outside):
            pytest.skip("cannot create directory junction/symlink on this host")

    monkeypatch.setenv("OPENVTS_GET_PIP_URL", "https://mock.invalid/get-pip.py")
    monkeypatch.setattr(
        "openvts_live.storage.gpt_sovits_installer.probe_gpt_sovits_python_runtime",
        lambda *_args, **_kwargs: {
            "python_ready": False,
            "missing_python_deps": ["packaging"],
            "python_error": "",
        },
    )
    commands: list[list[str]] = []

    def _runner(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        cmd_list = list(cmd)
        commands.append(cmd_list)
        if cmd_list[1:4] == ["-m", "pip", "--version"]:
            return subprocess.CompletedProcess(
                cmd_list, 1, stdout="", stderr="No module named pip"
            )
        if cmd_list[1:4] == ["-m", "ensurepip", "--upgrade"]:
            return subprocess.CompletedProcess(
                cmd_list, 1, stdout="", stderr="No module named ensurepip"
            )
        pytest.fail(f"reparse-point get-pip.py must not execute: {cmd_list}")

    requested: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        return httpx.Response(200, content=b"not used", request=request)

    try:
        with (
            httpx.Client(transport=httpx.MockTransport(_handler)) as client,
            pytest.raises(GptSovitsInstallError) as excinfo,
        ):
            ensure_gpt_sovits_python_deps(
                rt,
                source_config=cfg,
                tier="low",
                client=client,
                subprocess_runner=_runner,
            )
        message = str(excinfo.value)
        assert "符号链接或重解析点" in message
        assert "get-pip.py" in message
        assert requested == []
        assert not any(
            len(cmd) > 2 and str(cmd[1]).endswith("get-pip.py") for cmd in commands
        )
        assert list(outside.iterdir()) == []
    finally:
        _remove_reparse_link(downloads / "get-pip.py.part")
        _remove_reparse_link(downloads / "get-pip.py")
        _remove_reparse_link(downloads)


def test_get_pip_execution_rechecks_reparse_target_before_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    downloads = tmp_path / "root" / "downloads"
    downloads.mkdir(parents=True)
    linked_script = downloads / "get-pip.py"
    if not _make_junction(linked_script, outside):
        pytest.skip("cannot create directory junction/symlink on this host")

    commands: list[list[str]] = []

    def _runner(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        cmd_list = list(cmd)
        commands.append(cmd_list)
        if cmd_list[1:4] == ["-m", "pip", "--version"]:
            return subprocess.CompletedProcess(
                cmd_list, 1, stdout="", stderr="No module named pip"
            )
        if cmd_list[1:4] == ["-m", "ensurepip", "--upgrade"]:
            return subprocess.CompletedProcess(
                cmd_list, 1, stdout="", stderr="No module named ensurepip"
            )
        pytest.fail(f"reparse-point get-pip.py must not execute: {cmd_list}")

    monkeypatch.setattr(
        "openvts_live.storage.gpt_sovits_installer._download_get_pip_script",
        lambda **_kwargs: (linked_script, ""),
    )
    try:
        ok, detail = _ensure_private_python_pip(
            tmp_path / "python.exe",
            root=tmp_path / "root",
            source_config=GptSovitsSourceConfig(),
            env={"OPENVTS_GET_PIP_URL": "https://mock.invalid/get-pip.py"},
            pypi_indexes=["https://pypi.org/simple"],
            runner=_runner,
        )
    finally:
        _remove_reparse_link(linked_script)
    assert ok is False
    assert "符号链接或重解析点" in detail
    assert "get-pip.py" in detail
    assert not any(
        len(cmd) > 2 and str(cmd[1]).endswith("get-pip.py") for cmd in commands
    )


def test_validate_get_pip_script_rejects_file_symlink_and_reparse_parent(tmp_path: Path) -> None:
    payload = b"# pip bootstrap\n" + (b"pip = 'pip'\n" * 5000)
    outside = tmp_path / "outside"
    outside.mkdir()
    real_script = outside / "get-pip.py"
    real_script.write_bytes(payload)

    parent_link = tmp_path / "linked_downloads"
    if not _make_junction(parent_link, outside):
        pytest.skip("cannot create directory junction/symlink on this host")
    try:
        problem = _validate_get_pip_script(parent_link / "get-pip.py")
        assert "符号链接或重解析点" in problem
        assert "已拒绝执行" in problem
    finally:
        _remove_reparse_link(parent_link)

    downloads = tmp_path / "downloads"
    downloads.mkdir()
    file_link = downloads / "get-pip.py"
    if not _make_file_symlink(file_link, real_script):
        pytest.skip("cannot create file symlink on this host")
    try:
        problem = _validate_get_pip_script(file_link)
        assert "符号链接或重解析点" in problem
        assert "已拒绝执行" in problem
    finally:
        file_link.unlink(missing_ok=True)
