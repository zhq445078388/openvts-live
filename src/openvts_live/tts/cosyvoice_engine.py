"""Legacy CosyVoice2-0.5B path and readiness compatibility helpers.

The in-process CosyVoice2-0.5B TTS engine implementation has been retired in
favor of ``CosyVoice3TTSEngine`` (``high`` tier GGUF native worker). This
module retains only lightweight constants and filesystem readiness probes used
by legacy status queries and tests.
"""

from __future__ import annotations

from pathlib import Path

ENGINE_NAME_COSYVOICE2 = "cosyvoice2-0.5b"
COSYVOICE_ENV_SRC_DIR = "OPENVTS_COSYVOICE_SRC_DIR"
COSYVOICE_ENV_MODEL_DIR = "OPENVTS_COSYVOICE_MODEL_DIR"
COSYVOICE_ENV_WETEXT_DIR = "OPENVTS_WETEXT_DIR"
COSYVOICE_ENV_FP16 = "OPENVTS_COSYVOICE_FP16"
MISSING_COSYVOICE_MESSAGE = (
    "旧版高档语音引擎（CosyVoice2-0.5B）已退役；请使用受支持的 CosyVoice3 引擎。"
)

COSYVOICE_REQUIRED_MODEL_FILES: tuple[str, ...] = (
    "cosyvoice2.yaml",
    "llm.pt",
    "flow.pt",
    "hift.pt",
    "campplus.onnx",
    "speech_tokenizer_v2.onnx",
)
COSYVOICE_REQUIRED_MODEL_DIRS: tuple[str, ...] = ("CosyVoice-BlankEN",)
COSYVOICE_MATCHA_MARKER_REL = Path("third_party") / "Matcha-TTS" / "matcha" / "utils" / "utils.py"


def _discover_cosyvoice_paths(
    runtime_dir: Path | None,
    *,
    src_dir: Path | str | None = None,
    model_dir: Path | str | None = None,
    wetext_dir: Path | str | None = None,
) -> tuple[Path | None, Path | None, Path | None, Path | None]:
    """Resolve ``(src_dir, model_dir, wetext_dir, refs_dir)`` honoring env overrides."""
    import os

    env_src = os.environ.get(COSYVOICE_ENV_SRC_DIR, "").strip()
    env_model = os.environ.get(COSYVOICE_ENV_MODEL_DIR, "").strip()
    env_wetext = os.environ.get(COSYVOICE_ENV_WETEXT_DIR, "").strip()

    resolved_src = (
        Path(src_dir).expanduser().resolve()
        if src_dir
        else (
            Path(env_src).expanduser().resolve()
            if env_src
            else (runtime_dir / "src" / "CosyVoice" if runtime_dir else None)
        )
    )
    resolved_model = (
        Path(model_dir).expanduser().resolve()
        if model_dir
        else (
            Path(env_model).expanduser().resolve()
            if env_model
            else (runtime_dir / "models" / "CosyVoice2-0.5B" if runtime_dir else None)
        )
    )
    resolved_wetext = (
        Path(wetext_dir).expanduser().resolve()
        if wetext_dir
        else (
            Path(env_wetext).expanduser().resolve()
            if env_wetext
            else (runtime_dir / "models" / "wetext" if runtime_dir else None)
        )
    )
    resolved_refs = (runtime_dir / "cosyvoice_refs") if runtime_dir else None
    return resolved_src, resolved_model, resolved_wetext, resolved_refs


def is_cosyvoice_source_ready(src_dir: Path | None) -> bool:
    """Return ``True`` when CosyVoice2 Python source tree and Matcha-TTS marker exist."""
    if src_dir is None:
        return False
    return (src_dir / "cosyvoice" / "cli" / "cosyvoice.py").is_file() and (
        src_dir / COSYVOICE_MATCHA_MARKER_REL
    ).is_file()


def is_cosyvoice_model_ready(model_dir: Path | None) -> bool:
    """Return ``True`` when all essential CosyVoice2-0.5B weights, ONNX, and dirs exist."""
    if model_dir is None or not model_dir.is_dir():
        return False
    files_ok = all((model_dir / fname).is_file() for fname in COSYVOICE_REQUIRED_MODEL_FILES)
    dirs_ok = all((model_dir / dname).is_dir() for dname in COSYVOICE_REQUIRED_MODEL_DIRS)
    return files_ok and dirs_ok


def is_cosyvoice_runtime_ready(runtime_dir: Path | str | None) -> tuple[bool, bool, bool]:
    """Return ``(ready, source_ready, model_ready)`` using the shared completeness check."""
    root = Path(runtime_dir).expanduser().resolve() if runtime_dir else None
    src_dir, model_dir, _wt_dir, _refs_dir = _discover_cosyvoice_paths(root)
    src_ok = is_cosyvoice_source_ready(src_dir)
    model_ok = is_cosyvoice_model_ready(model_dir)
    return (src_ok and model_ok), src_ok, model_ok


__all__ = [
    "COSYVOICE_ENV_FP16",
    "COSYVOICE_ENV_MODEL_DIR",
    "COSYVOICE_ENV_SRC_DIR",
    "COSYVOICE_ENV_WETEXT_DIR",
    "COSYVOICE_MATCHA_MARKER_REL",
    "COSYVOICE_REQUIRED_MODEL_DIRS",
    "COSYVOICE_REQUIRED_MODEL_FILES",
    "ENGINE_NAME_COSYVOICE2",
    "MISSING_COSYVOICE_MESSAGE",
    "_discover_cosyvoice_paths",
    "is_cosyvoice_model_ready",
    "is_cosyvoice_runtime_ready",
    "is_cosyvoice_source_ready",
]
