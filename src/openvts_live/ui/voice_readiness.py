"""UI-side voice readiness helpers that avoid probing retired engines.

The storage-level ``get_voice_model_readiness`` still probes the retired MOSS
Nano runtime whenever ``probe_tts`` is enabled (importing onnxruntime and
enumerating DXGI adapters).  The UI only needs GPT-SoVITS and STT readiness,
so this wrapper uses the fast, non-blocking GPT-SoVITS status path and the
storage helper with ``probe_tts=False``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def get_ui_voice_model_readiness(
    tts_dir: str | Path,
    stt_dir: str | Path,
    *,
    probe_tts: bool = True,
    audio_config: Any = None,
) -> dict[str, Any]:
    """Return the readiness shape used by UI panels without touching MOSS."""
    from openvts_live.storage.model_downloader import get_voice_model_readiness

    tts_path = Path(tts_dir)
    readiness = get_voice_model_readiness(
        tts_path,
        stt_dir,
        probe_tts=False,
    )
    if not probe_tts:
        return readiness

    from openvts_live.storage.gpt_sovits_assets import gpt_sovits_runtime_status

    def _opt(name: str) -> Any:
        return getattr(audio_config, name, None) if audio_config is not None else None

    try:
        gsv_status = dict(
            gpt_sovits_runtime_status(
                tts_path,
                model_dir=_opt("tts_gpt_sovits_model_dir"),
                offline_dir=_opt("tts_gpt_sovits_offline_dir"),
                code_dir=_opt("tts_gpt_sovits_code_dir"),
                python_exe=_opt("tts_gpt_sovits_python_exe"),
                pydeps_dir=_opt("tts_gpt_sovits_pydeps_dir"),
                verify_sha256=False,
            )
        )
    except Exception:
        gsv_status = {"ready": False}
    gsv_ready = bool(gsv_status.get("ready"))
    stt_all_ready = bool(readiness.get("stt_all_ready"))
    if stt_all_ready and gsv_ready:
        summary_zh = "语音合成（GPT-SoVITS v2ProPlus）与听音识别已就绪"
    else:
        parts: list[str] = []
        if not gsv_ready:
            parts.append("GPT-SoVITS v2ProPlus 语音引擎尚未就绪")
        if not stt_all_ready:
            parts.append("听音识别未下载")
        summary_zh = "，".join(parts) or "语音组件未就绪"

    voice_deps_dir = str(tts_path / "deps")
    readiness.update(
        {
            "tts_probe_skipped": False,
            "voice_env_guard": {
                "deps_dir": voice_deps_dir,
                "manifest_present": (tts_path / "deps" / "voice-dependencies.json").is_file(),
                "tts_probe_skipped": False,
                "gpt_sovits_ready": gsv_ready,
                "gpt_sovits_status": gsv_status,
                "moss_ready": False,
                "voicelab_ready": False,
                "fallback_only": False,
            },
            "gpt_sovits_ready": gsv_ready,
            "tts_ready": gsv_ready,
            "all_ready": bool(stt_all_ready and gsv_ready),
            "summary_zh": summary_zh,
            "tts_status_zh": "已就绪" if gsv_ready else "尚未安装",
        }
    )
    return readiness


__all__ = ["get_ui_voice_model_readiness"]
