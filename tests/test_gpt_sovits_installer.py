"""Isolated offline unit & regression tests for GPT-SoVITS v2ProPlus installer."""

from __future__ import annotations

import hashlib
import io
import json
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
    GptSovitsFileSpec,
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
    PINNED_ROCM10_GFX1201_WHEELS,
    GptSovitsInstallCancelled,
    GptSovitsInstallError,
    GptSovitsLockError,
    GptSovitsWheelSpec,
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
            zf.writestr(f"{prefix}/{rel}", f"# lean stub: {rel}\n".encode("utf-8"))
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
        payload = f"valid-weight:{spec.rel_path}".encode("utf-8")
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

    with httpx.Client(transport=_CancelMidwayTransport()) as client:
        with pytest.raises(GptSovitsInstallCancelled):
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
    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        with pytest.raises(GptSovitsInstallError):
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
        rel: (len(f"# lean stub: {rel}\n".encode("utf-8")), _sha256_bytes(f"# lean stub: {rel}\n".encode("utf-8")))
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
    with acquire_gpt_sovits_install_lock(root):
        with pytest.raises(GptSovitsLockError):
            with acquire_gpt_sovits_install_lock(root):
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

    with httpx.Client(transport=httpx.MockTransport(_fail_http)) as client:
        with pytest.raises(GptSovitsInstallError):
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
    ) as bad_client:
        with pytest.raises(GptSovitsInstallError, match="SHA-256"):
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
        from tests._voice_private_python import install_valid_private_python
    except ImportError:
        from _voice_private_python import install_valid_private_python

    _app = QApplication.instance() or QApplication([])
    _ = _app
    monkeypatch.delenv("OPENVTS_APP_ROOT", raising=False)
    private_py = install_valid_private_python(tmp_path)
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
    ) as fail_client:
        with pytest.raises(GptSovitsInstallError):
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
