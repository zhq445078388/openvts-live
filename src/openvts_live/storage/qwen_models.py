"""Pinned Qwen3-TTS snapshots shared by setup, preflight and offline synthesis."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from pathlib import Path

import httpx

from openvts_live.storage import model_downloader as dl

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


def _valid(path: Path, size: int) -> bool:
    try:
        return path.is_file() and path.stat().st_size == size
    except OSError:
        return False


def _target(runtime: Path, repo: str) -> Path:
    return runtime / "models" / repo.split("/")[-1]


def find_model(runtime: Path, repo: str, hf_home: Path | None = None) -> Path | None:
    """Use complete snapshots only. Never contact the Hub during readiness checks."""
    if repo not in FILES:
        return None
    cache = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
    home = hf_home or Path(os.getenv("HF_HOME") or cache / "huggingface")
    hub = os.getenv("HF_HUB_CACHE") or os.getenv("HUGGINGFACE_HUB_CACHE")
    hubs = [Path(hub)] if hub else [home / "hub"]
    hubs += [runtime / "hf_cache" / "hub", cache / "huggingface" / "hub"]
    snapshot = Path("models--" + repo.replace("/", "--")) / "snapshots" / REVISIONS[repo]
    for folder in [_target(runtime, repo), *(h / snapshot for h in dict.fromkeys(hubs))]:
        if all(_valid(folder / name, size) for name, (size, _) in FILES[repo].items()):
            return folder.absolute()
    return None


def missing_files(runtime: Path, repos: tuple[str, ...]) -> list[tuple[str, str, int, str]]:
    return [
        (repo, name, size, sha)
        for repo in repos
        if repo in FILES and find_model(runtime, repo) is None
        for name, (size, sha) in FILES[repo].items()
        if not _valid(_target(runtime, repo) / name, size)
    ]


def missing_description(runtime: Path, repos: tuple[str, ...]) -> str:
    files = missing_files(runtime, repos)
    labels = "、".join(dict.fromkeys(LABELS[repo] for repo, *_ in files))
    size = sum(item[2] for item in files)
    amount = f"{size / 1e9:.2f} GB" if size >= 1e9 else f"{max(0.01, size / 1e6):.2f} MB"
    return f"缺少{labels}模型，需下载约 {amount}" if files else ""


_install_lock = threading.Lock()


def download_models(
    runtime: Path,
    repos: tuple[str, ...],
    endpoint: str,
    cancel: threading.Event,
    progress: Callable[[int, str], None],
) -> None:
    if not _install_lock.acquire(blocking=False):
        raise dl.ModelDownloadError("另一处正在下载超高档模型，请稍后重试。")
    try:
        files = missing_files(runtime, repos)
        total = sum(item[2] for item in files)
        done = 0
        official = "https://huggingface.co"
        sources = [official, dl.HF_MIRROR_BASE]
        if endpoint.rstrip("/") == dl.HF_MIRROR_BASE:
            sources.reverse()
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
                    progress(int(100 * done / total), f"正在连接下载源 · {label}")
                    try:
                        dl._download_with_retry(
                            client,
                            f"{source}/{repo}/resolve/{REVISIONS[repo]}/{name}",
                            pending,
                            total_hint=size,
                            cancel_event=cancel,
                            on_progress=_file_progress(progress, label, done, total, size),
                        )
                        progress(min(99, int(100 * (done + size) / total)), f"正在校验 · {label}")
                        dl._verify_file_sha256(pending, sha)
                        if cancel.is_set():
                            raise dl.ModelDownloadCancelled("已取消下载")
                        os.replace(pending, path)
                        sources.sort(key=lambda url: url != source)
                        done += size
                        break
                    except dl.ModelDownloadCancelled:
                        raise
                    except (httpx.HTTPError, dl.ModelDownloadError):
                        pending.unlink(missing_ok=True)
                        if source == sources[-1]:
                            raise
                        progress(-1, "下载遇到问题，正在切换下载源…")
    finally:
        _install_lock.release()


def _file_progress(
    callback: Callable[[int, str], None], label: str, done: int, total: int, size: int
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
            callback(
                min(99, int(100 * (done + current) / total)),
                f"{label} · {current / scale:.1f}/{size / scale:.1f} {unit} · "
                f"{speed / scale:.1f} {unit}/s",
            )

    return update
