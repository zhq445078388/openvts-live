"""Pinned Qwen3-TTS snapshots shared by setup, preflight and offline synthesis."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import threading
import time
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx

from openvts_live.storage import model_downloader as dl
from openvts_live.storage.download_sources import (
    InstallProgressSnapshot,
    normalize_mirror_mode,
    redact_source_url,
)

BASE = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
CUSTOM = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
LABELS = {BASE: "声音克隆", CUSTOM: "内置声音"}
REVISIONS = {
    BASE: "fd4b254389122332181a7c3db7f27e918eec64e3",
    CUSTOM: "0c0e3051f131929182e2c023b9537f8b1c68adfe",
}
_SHARED = {
    "generation_config.json": (
        245,
        "f1b90b4513f3b34c62851049e2492d7b4c5940daf1276f89c82b8ef04127f3aa",
    ),
    "merges.txt": (1671839, "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"),
    "preprocessor_config.json": (
        127,
        "efdde1022ea9d76928bf7a9cd53139138f5ba2e466e837f08f6105ab1af1c119",
    ),
    "speech_tokenizer/config.json": (
        2336,
        "ee65bb901c876664ab8707c487157aa1a6ee57c65969b28fb5ec9dc211e68167",
    ),
    "speech_tokenizer/configuration.json": (
        76,
        "6bc26d64eb5024b4d1dab5a52371958b429256d6c9d59787f1f5294a54e0cebd",
    ),
    "speech_tokenizer/model.safetensors": (
        682293092,
        "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258",
    ),
    "speech_tokenizer/preprocessor_config.json": (
        234,
        "fcb3805e597e786d4067706e602f6688524640f8d3396790e2e09b5942fcbdfb",
    ),
    "tokenizer_config.json": (
        7344,
        "dc3c31c3bdaedd5016382bb3cbe07323026775ad51f5a4fb564505992ae4a670",
    ),
    "vocab.json": (2776833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
}
FILES = {
    BASE: {
        **_SHARED,
        "config.json": (4494, "b4f01752d15a488abde3e1ab44723ae4f4b9e68a4037257b098b3737893cc1f9"),
        "model.safetensors": (
            3857413744,
            "38fc7fc51c5e776e840414b6fd443962e9411b9654888fd7913e4da643cb857c",
        ),
    },
    CUSTOM: {
        **_SHARED,
        "config.json": (4908, "17a07f527a1c25ea30b4e023a184482a23d3e279d697b1dc81b1bde498d29cf9"),
        "model.safetensors": (
            3833402552,
            "38b1d5971bdbd982b561cccec982669a53b0537c3cf5e9bd4778ed07bb2f5137",
        ),
    },
}


@lru_cache(maxsize=256)
def _small_digest(path: Path, mtime: int, size: int) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _valid(path: Path, size: int, sha: str) -> bool:
    try:
        stat = path.stat()
        if stat.st_size != size or not path.is_file():
            return False
        # Keep multi-GB reads off the UI thread. Full checks run on download/repair.
        return size > 8_000_000 or _small_digest(path, stat.st_mtime_ns, size) == sha
    except OSError:
        return False


def configured_repos(audio: Any = None) -> tuple[str, ...]:
    base = str(getattr(audio, "tts_qwen_base_model_id", "") or "").strip()
    custom = str(getattr(audio, "tts_qwen_model_id", "") or "").strip()
    return (
        base or os.getenv("OPENVTS_QWEN_BASE_MODEL_ID", "").strip() or BASE,
        custom or os.getenv("OPENVTS_QWEN_CUSTOM_MODEL_ID", "").strip() or CUSTOM,
    )


def _target(runtime: Path, repo: str) -> Path:
    return runtime / "models" / repo.split("/")[-1]


def _compatible_snapshot(folder: Path, repo: str) -> bool:
    # Earlier HF revisions can have different metadata. Only accept complete local
    # Qwen3-TTS snapshots with the correct role and intact safetensors payloads.
    try:
        if not all(
            (folder / name).is_file() and (folder / name).stat().st_size
            for name in FILES[BASE]
            if name != "speech_tokenizer/configuration.json"
        ):
            return False
        cfg = json.loads((folder / "config.json").read_text(encoding="utf8"))
        if cfg.get("model_type") != "qwen3_tts":
            return False
        role = cfg.get("tts_model_type")
        if role not in ("base", "custom_voice") or (
            repo in FILES and role != ("base" if repo == BASE else "custom_voice")
        ):
            return False
        for name in ("model.safetensors", "speech_tokenizer/model.safetensors"):
            weight = folder / name
            with weight.open("rb") as stream:
                length = int.from_bytes(stream.read(8), "little")
                if not 0 < length <= 16_000_000:
                    return False
                header = json.loads(stream.read(length))
            end = max(t["data_offsets"][1] for k, t in header.items() if k != "__metadata__")
            if end + length + 8 != weight.stat().st_size:
                return False
        return True
    except (OSError, ValueError, AttributeError, KeyError, TypeError, IndexError):
        return False


def find_model(runtime: Path, repo: str, hf_home: Path | None = None) -> Path | None:
    """Resolve the pinned install or a compatible local Hub snapshot, without network."""
    if repo not in FILES:
        local = Path(repo).expanduser()
        if local.is_dir():
            return local.absolute() if _compatible_snapshot(local, repo) else None
        if not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)?", repo):
            return None
    cache = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
    home = hf_home or Path(os.getenv("HF_HOME") or cache / "huggingface")
    hubs = [
        Path(os.environ[key]).expanduser()
        for key in (
            "TRANSFORMERS_CACHE",
            "PYTORCH_TRANSFORMERS_CACHE",
            "PYTORCH_PRETRAINED_BERT_CACHE",
            "HF_HUB_CACHE",
            "HUGGINGFACE_HUB_CACHE",
        )
        if os.getenv(key)
    ]
    hubs += [home / "hub", runtime / "hf_cache" / "hub", cache / "huggingface" / "hub"]
    try:
        from openvts_live.storage.storage_policy import inherited_hf_roots

        hubs.extend(inherited_hf_roots())
    except Exception:
        pass
    roots = [h / ("models--" + repo.replace("/", "--")) for h in dict.fromkeys(hubs)]
    if repo in FILES:
        for folder in [_target(runtime, repo), *(h / "snapshots" / REVISIONS[repo] for h in roots)]:
            if all(_valid(folder / name, size, sha) for name, (size, sha) in FILES[repo].items()):
                return folder.absolute()
    for root in roots:
        try:
            revision = (root / "refs/main").read_text(encoding="ascii").strip()
        except (OSError, UnicodeError):
            continue
        if not re.fullmatch("[0-9a-f]{40}", revision) or revision == REVISIONS.get(repo):
            continue
        folder = root / "snapshots" / revision
        if repo in FILES and all(
            _valid(folder / name, size, sha) for name, (size, sha) in FILES[repo].items()
        ):
            return folder.absolute()
        if _compatible_snapshot(folder, repo):
            return folder.absolute()
    return None


def missing_files(runtime: Path, repos: tuple[str, ...]) -> list[tuple[str, str, int, str]]:
    return [
        (repo, name, size, sha)
        for repo in repos
        if repo in FILES and find_model(runtime, repo) is None
        for name, (size, sha) in FILES[repo].items()
        if not _valid(_target(runtime, repo) / name, size, sha)
    ]


def missing_description(runtime: Path, repos: tuple[str, ...]) -> str:
    files = missing_files(runtime, repos)
    labels = "、".join(dict.fromkeys(LABELS[repo] for repo, *_ in files))
    size = sum(item[2] for item in files)
    amount = f"{size / 1e9:.2f} GB" if size >= 1e9 else f"{max(0.01, size / 1e6):.2f} MB"
    return f"缺少{labels}模型，需下载约 {amount}" if files else ""


_install_lock = threading.Lock()


def _import_shared_snapshot(
    runtime: Path,
    repos: tuple[str, ...],
    cancel: threading.Event,
    progress: Callable[[int, str], None],
) -> list[str]:
    """Copy verified shared-cache snapshots into managed storage without touching the originals."""
    from openvts_live.storage.storage_policy import (
        StorageError,
        assert_no_reparse_ancestors,
        ensure_storage_ready,
        is_within,
    )

    imported: list[str] = []
    for repo in repos:
        if repo not in FILES:
            continue
        target = _target(runtime, repo)
        missing = [
            name
            for name, (size, sha) in FILES[repo].items()
            if not _valid(target / name, size, sha)
        ]
        if not missing:
            continue
        folder = find_model(runtime, repo)
        if folder is None or is_within(folder, runtime):
            continue
        required = sum(FILES[repo][name][0] for name in missing)
        try:
            ensure_storage_ready(
                runtime,
                required,
                purpose=f"导入共享缓存中的{LABELS[repo]}模型",
                reserve_bytes=16 * 1024 * 1024,
            )
            assert_no_reparse_ancestors(target, purpose="导入共享缓存模型")
        except StorageError as exc:
            raise dl.ModelDownloadError(str(exc)) from exc
        progress(-1, f"正在从共享缓存导入 · {LABELS[repo]}")
        target.mkdir(parents=True, exist_ok=True)
        pending: list[Path] = []
        try:
            for name in missing:
                if cancel.is_set():
                    raise dl.ModelDownloadCancelled("已取消导入")
                size, expected_sha = FILES[repo][name]
                source = folder / name
                dest = target / name
                if _valid(dest, size, expected_sha):
                    continue
                if not source.is_file() or source.stat().st_size != size:
                    raise dl.ModelDownloadError(f"共享缓存中的模型文件不完整：{name}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                temp_path = dest.with_name(dest.name + ".openvts-import")
                pending.append(temp_path)
                digest = hashlib.sha256()
                written = 0
                with source.open("rb") as reader, temp_path.open("wb") as writer:
                    while True:
                        if cancel.is_set():
                            raise dl.ModelDownloadCancelled("已取消导入")
                        chunk = reader.read(1024 * 1024)
                        if not chunk:
                            break
                        writer.write(chunk)
                        digest.update(chunk)
                        written += len(chunk)
                if written != size or digest.hexdigest() != expected_sha:
                    raise dl.ModelDownloadError(f"共享缓存中的模型校验失败：{name}")
                os.replace(temp_path, dest)
                pending.remove(temp_path)
            imported.append(repo)
        except dl.ModelDownloadCancelled:
            for path in pending:
                path.unlink(missing_ok=True)
            raise
        except dl.ModelDownloadError:
            for path in pending:
                path.unlink(missing_ok=True)
            # Keep any files already verified in the managed target; the next run resumes.
            continue
        finally:
            for path in pending:
                path.unlink(missing_ok=True)
    return imported


def download_models(
    runtime: Path,
    repos: tuple[str, ...],
    endpoint: str,
    cancel: threading.Event,
    progress: Callable[[int, str], None],
    *,
    repair: bool = False,
    mirror_mode: str | None = None,
    custom_endpoint: str = "",
    selected_source: str = "",
    progress_detail: Callable[[InstallProgressSnapshot], None] | None = None,
) -> None:
    def _emit_detail(snapshot: InstallProgressSnapshot) -> None:
        if progress_detail is None:
            return
        with contextlib.suppress(Exception):
            progress_detail(snapshot)

    if not _install_lock.acquire(blocking=False):
        raise dl.ModelDownloadError("另一处正在下载超高档模型，请稍后重试。")
    from openvts_live.storage.storage_policy import (
        StorageError,
        acquire_operation_lock,
        release_operation_lock,
    )

    lock_root = runtime.parent if runtime.name.lower() == "tts_runtime" else runtime
    op_token: str | None = None
    try:
        try:
            op_token = acquire_operation_lock(lock_root, "qwen_models")
        except StorageError as exc:
            raise dl.ModelDownloadError(str(exc)) from exc
        files = missing_files(runtime, repos)
        local_missing_repos = tuple(
            repo
            for repo in repos
            if repo in FILES
            and any(
                not _valid(_target(runtime, repo) / name, size, sha)
                for name, (size, sha) in FILES[repo].items()
            )
        )
        if (
            local_missing_repos
            and not repair
            and _import_shared_snapshot(runtime, local_missing_repos, cancel, progress)
        ):
            files = missing_files(runtime, repos)
        if repair:
            # Never edit an external HF cache. Replace bad weights in the managed copy.
            for repo in repos:
                if repo not in FILES:
                    continue
                folder = find_model(runtime, repo)
                if folder is None or folder.name not in (
                    REVISIONS[repo],
                    _target(runtime, repo).name,
                ):
                    continue
                for name, (size, sha) in FILES[repo].items():
                    if size <= 8_000_000:
                        continue
                    progress(-1, f"正在校验 · {LABELS[repo]} · {name}")
                    try:
                        dl._verify_file_sha256(folder / name, sha, cancel_event=cancel)
                    except dl.ModelDownloadCancelled:
                        raise
                    except dl.ModelDownloadError:
                        if folder != _target(runtime, repo).absolute():
                            files.extend(
                                (repo, n, sz, digest) for n, (sz, digest) in FILES[repo].items()
                            )
                            break
                        files.append((repo, name, size, sha))
        total = sum(item[2] for item in files)
        if total > 0:
            try:
                from openvts_live.storage.storage_policy import (
                    StorageError,
                    ensure_storage_ready,
                )

                ensure_storage_ready(
                    runtime,
                    total,
                    purpose="下载超高档语音模型",
                    reserve_bytes=64 * 1024 * 1024,
                )
            except StorageError as exc:
                raise dl.ModelDownloadError(str(exc)) from exc
        done = 0
        official = "https://huggingface.co"
        mirror = dl.HF_MIRROR_BASE
        clean_endpoint = str(endpoint or "").strip().rstrip("/")
        custom = str(custom_endpoint or "").strip().rstrip("/")
        mode = normalize_mirror_mode(mirror_mode) if mirror_mode is not None else "auto"
        if mirror_mode is not None and mode in ("cn", "global"):
            clean_endpoint = ""
        if not custom and clean_endpoint and clean_endpoint not in (official, mirror):
            custom = clean_endpoint
        if custom:
            sources = [custom]
            if mode == "cn" or (mode == "auto" and clean_endpoint == mirror):
                fallbacks = [mirror, official]
            elif mode == "global":
                fallbacks = [official, mirror]
            else:
                fallbacks = [official, mirror]
            for candidate in fallbacks:
                if candidate not in sources:
                    sources.append(candidate)
        elif mode == "cn":
            sources = [mirror, official]
        elif mode == "global":
            sources = [official, mirror]
        else:
            sources = [official, mirror]
            if clean_endpoint == mirror:
                sources.reverse()
        package_total = total if total > 0 else None
        _emit_detail(
            InstallProgressSnapshot(
                stage="正在准备下载声音模型…",
                package_downloaded_bytes=0 if package_total is not None else None,
                package_total_bytes=package_total,
                selected_source=str(selected_source or ""),
                busy=True,
            )
        )
        with httpx.Client(
            follow_redirects=True,
            timeout=httpx.Timeout(30, connect=10),
            event_hooks={"response": [dl._validate_response_redirect]},
        ) as client:
            for repo, name, size, sha in files:
                label = f"{LABELS[repo]} · {name}"
                path = _target(runtime, repo) / name
                pending = path.with_name(path.name + ".download")
                for source in sources:
                    if cancel.is_set():
                        raise dl.ModelDownloadCancelled("已取消下载")
                    actual_source = redact_source_url(source)
                    current_file = label
                    current_bytes = 0 if size > 0 else None
                    progress(int(100 * done / total), f"正在连接下载源 · {label}")
                    _emit_detail(
                        InstallProgressSnapshot(
                            stage=f"正在连接下载源 · {label}",
                            package_downloaded_bytes=(
                                done if package_total is not None else None
                            ),
                            package_total_bytes=package_total,
                            current_file=current_file,
                            file_downloaded_bytes=current_bytes,
                            file_total_bytes=size if size > 0 else None,
                            selected_source=str(selected_source or ""),
                            actual_source=actual_source,
                            busy=True,
                        )
                    )
                    try:
                        dl._download_with_retry(
                            client,
                            f"{source}/{repo}/resolve/{REVISIONS[repo]}/{name}",
                            pending,
                            total_hint=size,
                            cancel_event=cancel,
                            on_progress=_file_progress(
                                progress,
                                label,
                                done,
                                total,
                                size,
                                progress_detail=progress_detail,
                                selected_source=str(selected_source or ""),
                                actual_source=actual_source,
                                current_file=current_file,
                            ),
                        )
                        progress(min(99, int(100 * (done + size) / total)), f"正在校验 · {label}")
                        _emit_detail(
                            InstallProgressSnapshot(
                                stage=f"正在校验 · {label}",
                                package_downloaded_bytes=(
                                    done + size if package_total is not None else None
                                ),
                                package_total_bytes=package_total,
                                current_file=current_file,
                                file_downloaded_bytes=size if size > 0 else None,
                                file_total_bytes=size if size > 0 else None,
                                file_percent=100 if size > 0 else None,
                                selected_source=str(selected_source or ""),
                                actual_source=actual_source,
                                busy=True,
                            )
                        )
                        dl._verify_file_sha256(pending, sha, cancel_event=cancel)
                        if cancel.is_set():
                            raise dl.ModelDownloadCancelled("已取消下载")
                        os.replace(pending, path)
                        sources.sort(key=lambda url: url != source)
                        done += size
                        break
                    except dl.ModelDownloadCancelled:
                        pending.unlink(missing_ok=True)
                        raise
                    except (httpx.HTTPError, dl.ModelDownloadError):
                        pending.unlink(missing_ok=True)
                        if source == sources[-1]:
                            raise
                        progress(-1, "下载遇到问题，正在切换下载源…")
                        _emit_detail(
                            InstallProgressSnapshot(
                                stage="下载遇到问题，正在切换下载源…",
                                package_downloaded_bytes=(
                                    done if package_total is not None else None
                                ),
                                package_total_bytes=package_total,
                                selected_source=str(selected_source or ""),
                                actual_source=actual_source,
                                busy=True,
                            )
                        )
    finally:
        if op_token is not None:
            release_operation_lock(lock_root, op_token)
        _install_lock.release()


def _file_progress(
    callback: Callable[[int, str], None],
    label: str,
    done: int,
    total: int,
    size: int,
    *,
    progress_detail: Callable[[InstallProgressSnapshot], None] | None = None,
    selected_source: str = "",
    actual_source: str = "",
    current_file: str = "",
) -> Callable[[object, int], None]:
    counts: dict[object, int] = {}
    lock = threading.Lock()
    last = time.monotonic()
    previous = 0

    def update(key: object, written: int) -> None:
        nonlocal last, previous
        with lock:
            counts[key] = written
            current = min(size, sum(counts.values()))
            now = time.monotonic()
            if now - last < 0.25 and current < size:
                return
            speed = max(0, current - previous) / max(0.001, now - last)
            previous, last = current, now
            unit, scale = ("MB", 1e6) if size >= 1e6 else ("KB", 1e3)
            percent = min(99, int(100 * (done + current) / total))
            callback(
                percent,
                f"{label} · {current / scale:.1f}/{size / scale:.1f} {unit} · "
                f"{speed / scale:.1f} {unit}/s",
            )
            if progress_detail is not None:
                with contextlib.suppress(Exception):
                    progress_detail(
                        InstallProgressSnapshot(
                            stage=f"正在下载 · {label}",
                            package_downloaded_bytes=(
                                done + current if total > 0 else None
                            ),
                            package_total_bytes=total if total > 0 else None,
                            current_file=current_file or label,
                            file_downloaded_bytes=current,
                            file_total_bytes=size if size > 0 else None,
                            file_percent=(
                                min(100, int(100 * current / size)) if size > 0 else None
                            ),
                            speed_bps=speed if speed > 0 else None,
                            selected_source=selected_source,
                            actual_source=actual_source,
                            busy=True,
                        )
                    )

    return update
