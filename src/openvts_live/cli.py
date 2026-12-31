"""Command-line interface for OpenVTS-Live."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib.metadata
import json
import os
import socket
import sys
import tempfile
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from openvts_live import __version__
from openvts_live.logging_setup import configure_logging, get_logger

logger = get_logger(__name__)

OPTIONAL_PACKAGES: tuple[str, ...] = (
    "PySide6",
    "PySide6-Fluent-Widgets",
    "sherpa-onnx",
    "sounddevice",
    "mcp",
    "websockets",
)


def _package_version(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _probe_tcp_port(host: str, port: int, timeout: float) -> tuple[bool, str]:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True, "reachable"
    except OSError as exc:
        return False, exc.__class__.__name__


def _resolve_saved_app_config(data_dir: str | Path = "./data") -> Any:
    """Load saved ``AppConfig`` from ``<data_dir>/config.yaml`` or return defaults."""
    from openvts_live.models.config import (
        AppConfig,
        load_app_config,
        rebase_default_config_paths,
    )

    cfg_path = Path(data_dir) / "config.yaml"
    if not cfg_path.is_file():
        return rebase_default_config_paths(AppConfig(data_dir=str(data_dir)), data_dir)
    try:
        return rebase_default_config_paths(load_app_config(cfg_path), data_dir)
    except Exception as exc:
        logger.warning(
            "Failed to load app config from %s (%s); using default settings.",
            cfg_path,
            exc,
        )
        return rebase_default_config_paths(AppConfig(data_dir=str(data_dir)), data_dir)


def _resolve_saved_vts_config(data_dir: str | Path = "./data") -> Any:
    """Load saved ``VTSConfig`` from ``<data_dir>/config.yaml`` or return defaults."""
    return _resolve_saved_app_config(data_dir).vts


def _resolve_saved_tracking_profile(data_dir: str | Path = "./data") -> str:
    return str(_resolve_saved_vts_config(data_dir).tracking_profile)


def _probe_audio_and_tts(
    runtime_dir: str | Path,
    *,
    audio_cfg: Any = None,
    probe_tts: bool = True,
    blocked_reason: str = "",
    migration_hint: str = "",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Inspect local audio devices and active 4-tier TTS readiness (GPT-SoVITS / CosyVoice3 / IndexTTS 2.5)."""
    from openvts_live.stt.capture import list_input_devices
    from openvts_live.tts.playback import list_output_devices

    try:
        devices = list_output_devices()
        virtual_cables = [d.name for d in devices if d.is_virtual_cable]
        audio_info: dict[str, Any] = {
            "output_device_count": len(devices),
            "virtual_cables": virtual_cables,
            "default_device": next((d.name for d in devices if d.is_default), None),
        }
    except Exception as exc:
        logger.warning("Audio output enumeration failed: %s", exc)
        audio_info = {
            "output_device_count": 0,
            "virtual_cables": [],
            "default_device": None,
            "error": str(exc),
        }

    try:
        input_devices = list_input_devices()
        audio_info["input_device_count"] = len(input_devices)
        audio_info["input_devices"] = [
            str(dev.get("name", "")) for dev in input_devices if dev.get("name")
        ]
        audio_info["default_input_device"] = next(
            (str(dev.get("name", "")) for dev in input_devices if dev.get("is_default")),
            None,
        )
    except Exception as exc:
        logger.warning("Audio input enumeration failed: %s", exc)
        audio_info["input_device_count"] = 0
        audio_info["input_devices"] = []
        audio_info["default_input_device"] = None
        audio_info["input_error"] = str(exc)

    runtime_path = Path(runtime_dir)
    if not probe_tts:
        reason_code = blocked_reason or "outside_install_root"
        tts_info: dict[str, Any] = {
            "runtime_dir": str(runtime_path),
            "ready": False,
            "status": (
                f"已阻止探测外部语音运行目录（{reason_code}）；"
                f"{migration_hint or '请运行 --migrate-storage 迁移存储或手动更新配置。'}"
            ),
            "blocked": True,
            "blocked_reason": reason_code,
            "migration_hint": migration_hint,
        }
        return audio_info, tts_info

    gsv_ready = False
    gsv_status_text = "尚未安装"
    try:
        from openvts_live.storage.gpt_sovits_assets import gpt_sovits_runtime_status

        def _gopt(name: str) -> Any:
            return getattr(audio_cfg, name, None) if audio_cfg is not None else None

        gsv = gpt_sovits_runtime_status(
            runtime_path,
            model_dir=_gopt("tts_gpt_sovits_model_dir"),
            offline_dir=_gopt("tts_gpt_sovits_offline_dir"),
            code_dir=_gopt("tts_gpt_sovits_code_dir"),
            python_exe=_gopt("tts_gpt_sovits_python_exe"),
            pydeps_dir=_gopt("tts_gpt_sovits_pydeps_dir"),
            verify_sha256=False,
            check_python_deps=True,
        )
        gsv_ready = bool(gsv.get("ready"))
        gsv_status_text = (
            "已就绪"
            if gsv_ready
            else str(gsv.get("reason_zh") or "GPT-SoVITS v2ProPlus 尚未就绪")
        )
    except Exception as exc:
        logger.warning("GPT-SoVITS v2ProPlus runtime readiness check failed: %s", exc)

    active_tier_probe = str(getattr(audio_cfg, "tts_tier", "low") or "low").strip().lower()
    active_ready = gsv_ready
    active_status_text = gsv_status_text
    if active_tier_probe == "high":
        try:
            from openvts_live.storage.cosyvoice3_assets import cosyvoice3_runtime_status

            c3 = cosyvoice3_runtime_status(runtime_path)
            active_ready = bool(c3.get("ready"))
            active_status_text = (
                "已就绪"
                if active_ready
                else str(c3.get("summary_zh") or "高档 CosyVoice3 尚未就绪")
            )
        except Exception as exc:
            logger.warning("CosyVoice3 runtime readiness check failed: %s", exc)
            active_ready = False
            active_status_text = "尚未安装"
    elif active_tier_probe == "xhigh":
        try:
            from openvts_live.storage.indextts25_assets import indextts25_runtime_status

            idx_be = str(getattr(audio_cfg, "tts_indextts25_backend", "cpu") or "cpu").strip().lower()
            idx = indextts25_runtime_status(runtime_path, backend=idx_be)
            active_ready = bool(idx.get("ready"))
            active_status_text = (
                "已就绪"
                if active_ready
                else str(idx.get("summary_zh") or "超高档 IndexTTS 2.5 尚未就绪")
            )
        except Exception as exc:
            logger.warning("IndexTTS 2.5 runtime readiness check failed: %s", exc)
            active_ready = False
            active_status_text = "尚未安装"

    tts_info = {
        "runtime_dir": str(runtime_path),
        "ready": active_ready,
        "status": active_status_text,
        "gpt_sovits_ready": gsv_ready,
        "gpt_sovits_status": gsv_status_text,
        "openvoice_ready": False,
        "openvoice_status": "已移除",
        "blocked": False,
        "blocked_reason": "",
        "migration_hint": migration_hint,
    }
    return audio_info, tts_info


def _probe_stt(models_dir: str | Path) -> dict[str, Any]:
    """Inspect local STT/VAD model readiness without raising."""
    from openvts_live.stt.asr import get_stt_model_status

    try:
        return get_stt_model_status(models_dir)
    except Exception as exc:
        logger.warning("STT readiness check failed: %s", exc)
        return {
            "models_dir": str(models_dir),
            "ready": False,
            "status": "error",
            "message": f"STT check failed: {exc}",
        }


def _summarize_llm_config(app_cfg: Any) -> dict[str, Any]:
    """Build a secret-safe LLM config summary (never includes raw ``api_key``)."""
    from openvts_live.llm.sniffer import redact_secret

    llm = app_cfg.llm
    protocol_val = getattr(llm.protocol, "value", str(llm.protocol))
    raw_key = (getattr(llm, "api_key", "") or "").strip()
    api_key_configured = bool(raw_key)
    safe_base_url = redact_secret(str(llm.base_url), raw_key)
    return {
        "provider_id": str(llm.provider_id),
        "protocol": str(protocol_val),
        "base_url": safe_base_url,
        "chat_model": str(llm.chat.model),
        "api_key_configured": api_key_configured,
    }


def _summarize_danmaku_config(app_cfg: Any) -> dict[str, Any]:
    """Build a secret-safe danmaku config summary (never includes raw secrets or cookies)."""
    from openvts_live.llm.sniffer import redact_secret

    dm = app_cfg.danmaku
    bili_mode = str(dm.bilibili_mode)
    raw_secret = (getattr(dm, "bilibili_access_key_secret", "") or "").strip()
    raw_auth_code = (getattr(dm, "bilibili_auth_code", "") or "").strip()
    raw_cookie = (getattr(dm, "bilibili_cookie", "") or "").strip()
    raw_key_id = (getattr(dm, "bilibili_access_key_id", "") or "").strip()

    if bili_mode == "open_live":
        bili_creds_configured = bool(
            int(getattr(dm, "bilibili_app_id", 0) or 0) > 0
            and raw_key_id
            and raw_secret
            and raw_auth_code
        )
    else:
        bili_creds_configured = bool(raw_cookie)

    def _safe_url_flag(url: str) -> bool:
        cleaned = (url or "").strip()
        if not cleaned:
            return False
        for sec in (raw_secret, raw_auth_code, raw_cookie):
            cleaned = redact_secret(cleaned, sec)
        return bool(cleaned)

    blocked = [str(w).strip() for w in (getattr(dm, "blocked_words", []) or []) if str(w).strip()]
    return {
        "enabled": bool(dm.enabled),
        "bilibili_enabled": bool(dm.bilibili_enabled),
        "bilibili_mode": bili_mode,
        "bilibili_room_id": int(getattr(dm, "bilibili_room_id", 0) or 0),
        "bilibili_credentials": "configured" if bili_creds_configured else "missing",
        "bilibili_custom_ws": _safe_url_flag(getattr(dm, "bilibili_ws_url", "")),
        "douyin_enabled": bool(dm.douyin_enabled),
        "douyin_mode": str(dm.douyin_mode),
        "blocked_words_count": len(blocked),
        "idle_heartbeat_seconds": float(dm.idle_heartbeat_seconds),
    }


def _create_mcp_memory_service(data_dir: str | Path) -> Any:
    """Create a real ``MemoryService`` backed by ``data_dir`` and register saved presets."""
    from openvts_live.memory.service import MemoryService

    data_path = Path(data_dir)
    service = MemoryService(
        base_dir=data_path,
        lore_db_path=data_path / "lore.db",
    )
    presets_file = data_path / "presets.json"
    if presets_file.is_file():
        try:
            from openvts_live.storage.repository import AssetRepository

            repo = AssetRepository(base_dir=data_path)
            for preset in repo.list_presets():
                with contextlib.suppress(Exception):
                    service.register_preset(preset)
        except Exception as exc:
            logger.warning("Failed to preload presets for MCP MemoryService: %s", exc)
    return service


def _create_mcp_persona_provider(
    data_dir: str | Path,
    repo: Any | None = None,
) -> Any:
    """Create a disk-backed ``PersonaEditProvider`` rooted at ``data_dir``."""
    from openvts_live.mcp_server import RepositoryPersonaEditProvider
    from openvts_live.storage.repository import AssetRepository

    return RepositoryPersonaEditProvider(
        repo if repo is not None else AssetRepository(base_dir=Path(data_dir))
    )


def run_doctor(
    *,
    vts_host: str = "127.0.0.1",
    vts_port: int = 8001,
    vts_timeout: float = 0.5,
    skip_vts: bool = False,
    tracking_profile: str | None = None,
    data_dir: str | Path = "./data",
    repair_voice_env: bool = False,
) -> dict[str, Any]:
    """Collect local environment diagnostics for ``openvts-live doctor``."""
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok = sys.version_info >= (3, 11)

    packages: dict[str, str | None] = {pkg: _package_version(pkg) for pkg in OPTIONAL_PACKAGES}
    resolved_profile = (
        tracking_profile
        if tracking_profile is not None
        else _resolve_saved_tracking_profile(data_dir)
    )

    vts_status: dict[str, Any]
    if skip_vts:
        vts_status = {
            "checked": False,
            "url": f"ws://{vts_host}:{vts_port}",
            "status": "skipped",
            "tracking_profile": resolved_profile,
        }
    else:
        reachable, detail = _probe_tcp_port(vts_host, vts_port, vts_timeout)
        vts_status = {
            "checked": True,
            "url": f"ws://{vts_host}:{vts_port}",
            "reachable": reachable,
            "status": "reachable" if reachable else f"unreachable ({detail})",
            "tracking_profile": resolved_profile,
        }

    app_cfg = _resolve_saved_app_config(data_dir)
    from openvts_live.storage.voice_env_guard import (
        STATUS_PASS,
        check_voice_environment,
        repair_voice_environment,
        resolve_voice_runtime_dir,
    )

    rt_meta = resolve_voice_runtime_dir(data_dir, audio_config=app_cfg.audio)
    resolved_runtime_dir = str(rt_meta["path"])
    rt_blocked = bool(
        rt_meta.get("blocked")
        or not rt_meta.get("inside_install_root")
        or rt_meta.get("unsafe_reparse")
    )
    rt_blocked_reason = str(
        rt_meta.get("blocked_reason") or ("outside_install_root" if rt_blocked else "")
    )
    rt_migration_hint = str(rt_meta.get("migration_hint") or "")
    voice_repair_info: dict[str, Any] | None = None
    if repair_voice_env:
        voice_repair_info = repair_voice_environment(
            data_dir,
            audio_config=app_cfg.audio,
            runtime_dir=resolved_runtime_dir,
        )
    active_tier = getattr(app_cfg.audio, "tts_tier", None)
    voice_env_info = check_voice_environment(
        data_dir,
        active_tier=active_tier,
        audio_config=app_cfg.audio,
        runtime_dir=resolved_runtime_dir,
        deep=True,
    )
    audio_info, tts_info = _probe_audio_and_tts(
        resolved_runtime_dir,
        audio_cfg=app_cfg.audio,
        probe_tts=not rt_blocked,
        blocked_reason=rt_blocked_reason,
        migration_hint=rt_migration_hint,
    )

    priv_py_status = str((voice_env_info.get("private_python") or {}).get("status") or "unverified")
    overall_status = str(voice_env_info.get("overall_status") or "unverified")
    active_tier_status = overall_status
    active_tier_backend = ""
    if active_tier is not None and str(active_tier).strip():
        tiers_map = voice_env_info.get("tiers")
        if isinstance(tiers_map, dict):
            tier_entry = tiers_map.get(str(active_tier).strip().lower())
            if isinstance(tier_entry, dict) and tier_entry.get("status"):
                active_tier_status = str(tier_entry["status"])
                active_tier_backend = str(tier_entry.get("backend") or "")

    private_py_pass = priv_py_status == STATUS_PASS
    effective_gate_ready = bool(
        (not rt_blocked)
        and private_py_pass
        and overall_status == STATUS_PASS
        and active_tier_status == STATUS_PASS
    )
    effective_gate_status = (
        STATUS_PASS
        if effective_gate_ready
        else (
            "blocked"
            if rt_blocked
            else (priv_py_status if not private_py_pass else active_tier_status)
        )
    )
    active_ready_raw = False if rt_blocked else bool(tts_info.get("ready", False))
    active_status_raw = str(tts_info.get("status") or "")
    gpt_sovits_ready = False if rt_blocked else bool(tts_info.get("gpt_sovits_ready", False))
    gpt_sovits_status = str(tts_info.get("gpt_sovits_status") or "")
    tts_info["runtime_dir"] = resolved_runtime_dir
    tts_info["blocked"] = rt_blocked
    tts_info["blocked_reason"] = rt_blocked_reason
    tts_info["migration_hint"] = rt_migration_hint
    tts_info["openvoice_ready"] = False
    tts_info["openvoice_status"] = "已移除"
    tts_info["gpt_sovits_ready"] = gpt_sovits_ready
    tts_info["gpt_sovits_status"] = gpt_sovits_status
    tts_info["private_python_status"] = priv_py_status
    tts_info["effective_gate_status"] = effective_gate_status
    tts_info["effective_gate_ready"] = effective_gate_ready
    tts_info["active_tier_backend"] = active_tier_backend
    tts_info["ready_tiers"] = list(voice_env_info.get("ready_tiers") or [])
    if rt_blocked:
        tts_info["ready"] = False
        blocked_msg = (
            rt_migration_hint
            or (
                f"配置的语音运行目录位于当前安装目录之外（{resolved_runtime_dir}），"
                "请运行 --migrate-storage 迁移存储。"
            )
        )
        tts_info["status"] = f"未就绪（外部语音运行目录已阻断；{blocked_msg}）"
    elif not effective_gate_ready:
        tts_info["ready"] = False
        gate_reasons: list[str] = []
        if not private_py_pass:
            gate_reasons.append(f"应用私有 Python 未通过校验（{priv_py_status}）")
        if overall_status != STATUS_PASS or active_tier_status != STATUS_PASS:
            gate_reasons.append(f"语音环境门禁未通过（{active_tier_status}）")
        active_note_ready = gpt_sovits_ready if active_tier in ("low", "medium") else active_ready_raw
        active_note_status = gpt_sovits_status if active_tier in ("low", "medium") else active_status_raw
        active_label = (
            "GPT-SoVITS v2ProPlus"
            if active_tier in ("low", "medium")
            else ("CosyVoice3" if active_tier == "high" else "IndexTTS 2.5")
        )
        ov_lower = active_note_status.strip().lower()
        if not active_note_status.strip():
            ov_note = ""
        elif active_note_ready or "ready" in ov_lower or "已就绪" in active_note_status:
            ov_note = f"{active_label} 组件已检出但受门禁阻断"
        else:
            ov_note = f"{active_label}：{active_note_status}"
        detail_parts = [*gate_reasons]
        if ov_note:
            detail_parts.append(ov_note)
        tts_info["status"] = f"未就绪（{'；'.join(detail_parts)}）"
    else:
        tts_info["ready"] = gpt_sovits_ready if active_tier in ("low", "medium") else active_ready_raw

    stt_info = _probe_stt(app_cfg.audio.stt_models_dir)
    llm_info = _summarize_llm_config(app_cfg)
    danmaku_info = _summarize_danmaku_config(app_cfg)

    report: dict[str, Any] = {
        "version": __version__,
        "python": {"version": py_ver, "ok": py_ok},
        "packages": packages,
        "vts": vts_status,
        "audio": audio_info,
        "tts": tts_info,
        "voice_environment": voice_env_info,
        "stt": stt_info,
        "llm": llm_info,
        "danmaku": danmaku_info,
    }
    if voice_repair_info is not None:
        report["voice_environment_repair"] = {
            "status": voice_repair_info.get("status"),
            "repaired": bool(voice_repair_info.get("repaired")),
            "manifest_repaired": bool(voice_repair_info.get("manifest_repaired")),
            "environment_repaired": bool(voice_repair_info.get("environment_repaired")),
            "actions": list(voice_repair_info.get("actions") or []),
            "error": str(voice_repair_info.get("error") or ""),
            "migration_hint": str(voice_repair_info.get("migration_hint") or ""),
        }
    return report


def _format_doctor_report(report: dict[str, Any]) -> str:
    py_info = report["python"]
    py_mark = "OK" if py_info["ok"] else "WARN (<3.11)"
    lines = [
        f"NakaLive v{report['version']} doctor",
        f"Python: {py_info['version']} [{py_mark}]",
        "Packages:",
    ]
    for name, version in report["packages"].items():
        status = version if version is not None else "not installed"
        lines.append(f"  - {name}: {status}")

    vts = report["vts"]
    profile = vts.get("tracking_profile", "ios")
    lines.append(f"VTS ({vts['url']}): {vts['status']}")
    lines.append(f"VTS tracking profile: {profile}")

    audio = report.get("audio")
    if isinstance(audio, dict):
        count = audio.get("output_device_count", 0)
        virtuals = audio.get("virtual_cables") or []
        if virtuals:
            lines.append(f"Audio output devices: {count} (virtual cables: {', '.join(virtuals)})")
        else:
            lines.append(f"Audio output devices: {count}")
        in_count = audio.get("input_device_count")
        if in_count is not None:
            default_in = audio.get("default_input_device")
            if default_in:
                lines.append(f"Audio input devices: {in_count} (default: {default_in})")
            else:
                lines.append(f"Audio input devices: {in_count}")

    tts = report.get("tts")
    if isinstance(tts, dict):
        lines.append(
            f"TTS ({tts.get('runtime_dir', '')}): {tts.get('status', 'unknown')}"
        )

    voice_env = report.get("voice_environment")
    if isinstance(voice_env, dict):
        overall = voice_env.get("overall_status", "unknown")
        priv_py = voice_env.get("private_python") or {}
        lines.append(
            "Voice environment: "
            f"overall={overall}, private_python={priv_py.get('status', 'unknown')}"
        )
        tiers = voice_env.get("tiers")
        if isinstance(tiers, dict):
            tier_parts = [
                f"{name}={info.get('status', 'unknown')}({info.get('backend', 'none')})"
                for name, info in tiers.items()
                if isinstance(info, dict)
            ]
            if tier_parts:
                lines.append("  tiers: " + ", ".join(tier_parts))
        candidates = voice_env.get("candidates")
        if isinstance(candidates, dict):
            cand_parts = [
                f"{name}={info.get('status', 'unverified')}(not-integrated)"
                for name, info in candidates.items()
                if isinstance(info, dict)
            ]
            if cand_parts:
                lines.append("  candidates: " + ", ".join(cand_parts))

    stt = report.get("stt")
    if isinstance(stt, dict):
        stt_msg = stt.get("message", stt.get("status", "unknown"))
        lines.append(f"STT ({stt.get('models_dir', '')}): {stt_msg}")

    llm = report.get("llm")
    if isinstance(llm, dict):
        key_state = "configured" if llm.get("api_key_configured") else "missing"
        lines.append(
            "LLM: "
            f"provider={llm.get('provider_id', 'unknown')}, "
            f"protocol={llm.get('protocol', 'unknown')}, "
            f"chat_model={llm.get('chat_model', '') or '(unset)'}, "
            f"api_key={key_state}"
        )

    dm = report.get("danmaku")
    if isinstance(dm, dict):
        lines.append(
            "Danmaku: "
            f"enabled={dm.get('enabled', False)}, "
            f"bilibili={'on' if dm.get('bilibili_enabled') else 'off'}"
            f"(mode={dm.get('bilibili_mode', 'web')}, "
            f"room_id={dm.get('bilibili_room_id', 0)}, "
            f"bilibili_credentials={dm.get('bilibili_credentials', 'missing')}), "
            f"douyin={'on' if dm.get('douyin_enabled') else 'off'}"
            f"(mode={dm.get('douyin_mode', 'relay_ws')}), "
            f"blocked_words={dm.get('blocked_words_count', 0)}"
        )
    return "\n".join(lines)


def run_download_models(
    *,
    data_dir: str | Path = "./data",
    only: str = "all",
    mirror: str = "auto",
    force: bool = False,
    json_output: bool = False,
    tts_dir: str | Path | None = None,
    stt_dir: str | Path | None = None,
    progress: Any | None = None,
) -> dict[str, Any]:
    """Download missing voice models (TTS / STT / VAD) into the local data directory."""
    from openvts_live.storage.model_downloader import download_missing_voice_models

    app_cfg = _resolve_saved_app_config(data_dir)
    resolved_tts = (
        Path(tts_dir) if tts_dir is not None else Path(app_cfg.audio.tts_runtime_dir)
    )
    resolved_stt = (
        Path(stt_dir) if stt_dir is not None else Path(app_cfg.audio.stt_models_dir)
    )

    callback = progress
    detail_callback: Any | None = None
    if callback is None and not json_output:
        state: dict[str, Any] = {"last": ""}

        def _emit_line(line: str) -> None:
            if line == state["last"]:
                return
            state["last"] = line
            sys.stderr.write(line + "\n")
            with contextlib.suppress(Exception):
                sys.stderr.flush()

        def _stderr_progress(
            bundle_id: str,
            label_zh: str,
            done: int,
            total: int,
            stage: str,
        ) -> None:
            del bundle_id
            from openvts_live.storage.download_sources import (
                PROBING_STAGE_TITLE_ZH,
                STAGE_PROBING,
            )

            if stage == "downloading":
                if total > 0:
                    pct = int(min(100, max(0, done * 100 // total)))
                    line = (
                        f"正在下载{label_zh}… {pct}% "
                        f"({done / (1024 * 1024):.0f} / {total / (1024 * 1024):.0f} MB)"
                    )
                else:
                    line = f"正在下载{label_zh}… 已下载 {done / (1024 * 1024):.0f} MB"
            elif stage == STAGE_PROBING:
                line = (
                    f"{PROBING_STAGE_TITLE_ZH}（{done}/{total}）"
                    if total > 0 and done > 0
                    else PROBING_STAGE_TITLE_ZH
                )
            elif stage == "extracting":
                line = f"正在解压{label_zh}…"
            elif stage == "verifying":
                line = f"正在检查{label_zh}…"
            elif stage == "installing":
                line = f"正在启用{label_zh}…"
            elif stage == "done":
                line = f"{label_zh}已就绪"
            else:
                return
            _emit_line(line)

        def _stderr_probe_detail(event: object) -> None:
            if not isinstance(event, dict):
                return
            from openvts_live.storage.download_sources import STAGE_PROBING

            if str(event.get("stage") or "") != STAGE_PROBING:
                return
            message = str(event.get("message_zh") or "").strip()
            if message:
                _emit_line(message)

        callback = _stderr_progress
        detail_callback = _stderr_probe_detail

    download_kwargs: dict[str, Any] = {
        "tts_dir": resolved_tts,
        "stt_dir": resolved_stt,
        "only": only,
        "mirror_mode": mirror,
        "force": bool(force),
        "progress_callback": callback,
    }
    if detail_callback is not None:
        download_kwargs["progress_detail_callback"] = detail_callback
    return download_missing_voice_models(
        **download_kwargs,
    )


def _parse_vts_url(vts_url: str) -> tuple[str, int]:
    parsed = urlparse(vts_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8001
    return host, port


def _build_cli_vts_client(
    vts_cfg: Any,
    *,
    host: str | None = None,
    port: int | None = None,
) -> Any:
    """Construct a VTSClient honoring the saved VTSConfig (token path, plugin identity)."""
    from openvts_live.vts.client import VTSClient

    return VTSClient(config=vts_cfg, host=host, port=port)


async def _run_mcp_command(
    *,
    transport: str,
    host: str,
    port: int,
    vts_url: str | None = None,
    mock_vts: bool,
    vts_profile: str | None = None,
    data_dir: str | Path = "./data",
    headless_audio: bool = False,
    no_subtitles: bool = False,
) -> int:
    from openvts_live.mcp_server import (
        RepositoryConfigAdminBackend,
        RepositoryWorkspaceAssetBackend,
        create_mcp_server,
    )
    from openvts_live.storage.repository import AssetRepository
    from openvts_live.tts import (
        AudioPlayer,
        SubtitleBroadcaster,
        TTSService,
        create_tts_engine,
    )
    from openvts_live.vts.client import VTSClient
    from openvts_live.vts.mixer import VTSController
    from openvts_live.vts.mock_server import MockVTSServer

    mock_server: MockVTSServer | None = None
    vts_client: VTSClient | None = None
    broadcaster: SubtitleBroadcaster | None = None
    tts_service: TTSService | None = None
    memory_service: Any = None
    temp_dir: tempfile.TemporaryDirectory[str] | None = None

    app_cfg = _resolve_saved_app_config(data_dir)
    vts_cfg = app_cfg.vts
    audio_cfg = app_cfg.audio

    try:
        if mock_vts:
            temp_dir = tempfile.TemporaryDirectory(prefix="openvts-mock-")
            mock_server = MockVTSServer(host="127.0.0.1", port=0)
            await mock_server.start()
            token_path = Path(temp_dir.name) / "vts_token.txt"
            vts_client = VTSClient(
                host=mock_server.host,
                port=mock_server.port,
                token_path=token_path,
                auto_reconnect=False,
            )
            await vts_client.connect(
                auto_authenticate=True,
                open_timeout=2.0,
                auth_timeout=30.0,
            )
            logger.info("Connected MCP server to in-process MockVTSServer at %s", mock_server.uri)
        else:
            if vts_url is not None:
                vts_host, vts_port = _parse_vts_url(vts_url)
                vts_endpoint = vts_url
                vts_client = _build_cli_vts_client(vts_cfg, host=vts_host, port=vts_port)
            else:
                vts_endpoint = f"ws://{vts_cfg.host}:{vts_cfg.port}"
                vts_client = _build_cli_vts_client(vts_cfg)
            try:
                await vts_client.connect(
                    auto_authenticate=True,
                    open_timeout=2.0,
                    auth_timeout=30.0,
                )
                logger.info("Connected MCP server to VTube Studio at %s", vts_endpoint)
            except Exception as exc:
                logger.warning(
                    "Could not connect to VTube Studio at %s (%s); starting in offline mode.",
                    vts_endpoint,
                    exc,
                )
                with contextlib.suppress(Exception):
                    await vts_client.close()
                vts_client = None

        resolved_profile = vts_profile if vts_profile is not None else vts_cfg.tracking_profile
        controller = VTSController(
            client=vts_client,
            config=vts_cfg,
            fps=60.0,
            tracking_profile=resolved_profile,  # type: ignore[arg-type]
            vbridger_auto_create_missing=vts_cfg.vbridger_auto_create_missing,
        )

        from openvts_live.storage.hardware import probe_hardware, resolve_allowed_tts_tier

        hw_report = probe_hardware()
        effective_tier, downgraded, downgrade_reason = resolve_allowed_tts_tier(
            audio_cfg.tts_tier, hardware_report=hw_report
        )
        if downgraded:
            logger.warning(
                "MCP CLI TTS tier %r downgraded to %r: %s",
                audio_cfg.tts_tier,
                effective_tier,
                downgrade_reason,
            )
        from openvts_live.tts.voice_features import frozen_features_dir

        mcp_repo = AssetRepository(data_dir)
        tts_engine = create_tts_engine(
            audio_cfg,
            hardware_report=hw_report,
            features_dir=frozen_features_dir(data_dir),
            **mcp_repo.tts_engine_hooks(),
        )
        player = AudioPlayer(
            device=audio_cfg.output_device or None,
            headless=headless_audio,
            keep_stream_alive_ms=500,
        )
        subtitles_wanted = bool(audio_cfg.subtitle_enabled) and not no_subtitles
        if (
            subtitles_wanted
            and transport != "stdio"
            and port == audio_cfg.subtitle_port
            and host == audio_cfg.subtitle_host
        ):
            logger.warning(
                "OBS subtitle port %d conflicts with MCP HTTP port; disabling subtitle server.",
                audio_cfg.subtitle_port,
            )
            subtitles_wanted = False

        if subtitles_wanted:
            broadcaster = SubtitleBroadcaster(
                host=audio_cfg.subtitle_host,
                port=audio_cfg.subtitle_port,
            )

        tts_service = TTSService(
            synthesizer=tts_engine,
            player=player,
            subtitle_broadcaster=broadcaster,
            tts_tier=effective_tier,
        )
        tts_service.set_lipsync_callback(controller.set_lipsync_level_sync)

        await controller.start()
        try:
            if broadcaster is not None:
                try:
                    await broadcaster.start()
                    logger.info("OBS subtitle broadcaster listening at %s", broadcaster.ws_url)
                except OSError as exc:
                    logger.warning(
                        "Failed to start OBS subtitle broadcaster on %s (%s); "
                        "continuing without it.",
                        broadcaster.ws_url,
                        exc,
                    )
                    broadcaster = None
                    tts_service.set_subtitle_broadcaster(None)

            await tts_service.start()
            memory_service = _create_mcp_memory_service(data_dir)
            repo = AssetRepository(base_dir=Path(data_dir))
            persona_provider = _create_mcp_persona_provider(data_dir, repo=repo)
            config_backend = RepositoryConfigAdminBackend(repo)
            workspace_backend = RepositoryWorkspaceAssetBackend(
                repo,
                lore_store=memory_service.lore,
            )
            server = create_mcp_server(
                vts_backend=controller,
                tts_backend=tts_service,
                memory_backend=memory_service,
                persona_backend=persona_provider,
                config_backend=config_backend,
                workspace_backend=workspace_backend,
                tts_tier=effective_tier,
            )
            if transport == "stdio":
                logger.info("Starting MCP server '%s' over stdio", server.name)
                await server.run_stdio_async()
            else:
                logger.info(
                    "Starting MCP server '%s' over Streamable HTTP at http://%s:%d/mcp",
                    server.name,
                    host,
                    port,
                )
                await server.run_streamable_http_async(
                    host=host,
                    port=port,
                    streamable_http_path="/mcp",
                )
        finally:
            if memory_service is not None:
                with contextlib.suppress(Exception):
                    await memory_service.close()
            if tts_service is not None:
                with contextlib.suppress(Exception):
                    await tts_service.close()
            if broadcaster is not None:
                with contextlib.suppress(Exception):
                    await broadcaster.stop()
            await controller.stop()
    finally:
        if vts_client is not None:
            with contextlib.suppress(Exception):
                await vts_client.close()
        if mock_server is not None:
            with contextlib.suppress(Exception):
                await mock_server.stop()
        if temp_dir is not None:
            temp_dir.cleanup()
    return 0


_ACTION_ALIASES: dict[str, str] = {
    "shake": "shake_head",
}


def run_init(
    *,
    data_dir: str | Path = "./data",
    provider: str = "deepseek",
    vts_profile: str = "ios",
    force: bool = False,
) -> int:
    """Initialize local OpenVTS-Live data directories and a default ``config.yaml``."""
    from openvts_live.models.config import (
        LATEST_2026_PROVIDER_PRESETS,
        AppConfig,
        AudioConfig,
        LLMConfig,
        LLMTaskSlotConfig,
        ThinkingEffort,
        VTSConfig,
        save_app_config,
    )

    if provider not in LATEST_2026_PROVIDER_PRESETS:
        raise ValueError(f"Unknown LLM provider preset: {provider!r}")
    if vts_profile not in ("ios", "vbridger"):
        raise ValueError(f"Unsupported VTS tracking profile: {vts_profile!r}")

    data_path = Path(data_dir)
    cfg_path = data_path / "config.yaml"
    if cfg_path.exists() and not force:
        _write_cli_stdout(
            f"Config file already exists: {cfg_path}\n"
            "Keeping existing config.yaml unchanged. Pass --force to overwrite.\n"
        )
        return 1

    subdirs = (
        data_path,
        data_path / "short_term",
        data_path / "vaults",
        data_path / "tts_runtime",
        data_path / "models" / "stt",
    )
    for subdir in subdirs:
        subdir.mkdir(parents=True, exist_ok=True)

    preset = LATEST_2026_PROVIDER_PRESETS[provider]
    default_model = preset.models[0] if preset.models else ""
    cfg = AppConfig(
        llm=LLMConfig(
            provider_id=preset.id,
            protocol=preset.protocol,
            base_url=preset.base_url,
            api_key="",
            chat=LLMTaskSlotConfig(
                model=default_model,
                thinking_effort=ThinkingEffort.LOW,
            ),
            role_and_ingest=LLMTaskSlotConfig(
                model=default_model,
                thinking_effort=ThinkingEffort.MEDIUM,
            ),
            consolidation=LLMTaskSlotConfig(
                model=default_model,
                thinking_effort=ThinkingEffort.MEDIUM,
            ),
        ),
        vts=VTSConfig(
            tracking_profile=vts_profile,  # type: ignore[arg-type]
            token_path=str(data_path / "vts.token"),
        ),
        audio=AudioConfig(
            tts_runtime_dir=str(data_path / "tts_runtime"),
            stt_models_dir=str(data_path / "models" / "stt"),
        ),
        data_dir=str(data_path),
    )
    save_app_config(cfg, cfg_path)

    from openvts_live.storage.builtins import ensure_builtin_assets
    from openvts_live.storage.repository import AssetRepository

    ensure_builtin_assets(AssetRepository(base_dir=data_path))

    _write_cli_stdout(
        f"Initialized NakaLive workspace in {data_path}\n"
        f"  - config: {cfg_path} (provider={preset.id}, vts_profile={vts_profile})\n"
        "  - dirs: short_term/, vaults/, tts_runtime/, models/stt/\n"
        "  - built-in starter presets (2 shared-memory pairs): "
        "元气少女 · 小璃, 慵懒夜聊 · 小璃, 沉稳电台 · 阿衡, 热血开黑 · 阿衡\n"
        "Next steps:\n"
        f"  - Edit {cfg_path} to set your LLM api_key (if required).\n"
        f"  - Run: nakalive doctor --skip-vts --data-dir {data_path} (or openvts-live)\n"
        f"  - Run: nakalive web --mock-vts --data-dir {data_path}\n"
    )
    return 0


async def _run_web_command(
    *,
    host: str,
    port: int,
    subtitle_port: int,
    data_dir: str | Path = "./data",
    mock_vts: bool = False,
    auth_token: str | None = None,
) -> int:
    from openvts_live.tts import (
        AudioPlayer,
        SubtitleBroadcaster,
        TTSService,
        create_tts_engine,
    )
    from openvts_live.vts.client import VTSClient
    from openvts_live.vts.mixer import VTSController
    from openvts_live.vts.mock_server import MockVTSServer
    from openvts_live.web import WebDebugServer
    from openvts_live.web.debug_server import _is_loopback_host

    mock_server: MockVTSServer | None = None
    vts_client: VTSClient | None = None
    broadcaster: SubtitleBroadcaster | None = None
    tts_service: TTSService | None = None
    web_server: WebDebugServer | None = None
    temp_dir: tempfile.TemporaryDirectory[str] | None = None
    recent_messages: deque[dict[str, Any]] = deque(maxlen=20)

    resolved_token = auth_token if auth_token is not None else os.environ.get("OPENVTS_WEB_TOKEN")
    cleaned_token = (resolved_token or "").strip() or None
    if not _is_loopback_host(host) and cleaned_token is None:
        sys.stderr.write(
            f"Refusing to bind web debug console to non-loopback host '{host}' without an auth "
            "token. Pass --auth-token or set OPENVTS_WEB_TOKEN.\n"
        )
        return 2

    app_cfg = _resolve_saved_app_config(data_dir)
    vts_cfg = app_cfg.vts
    audio_cfg = app_cfg.audio

    try:
        if mock_vts:
            temp_dir = tempfile.TemporaryDirectory(prefix="openvts-web-mock-")
            mock_server = MockVTSServer(host="127.0.0.1", port=0)
            await mock_server.start()
            token_path = Path(temp_dir.name) / "vts_token.txt"
            vts_client = VTSClient(
                host=mock_server.host,
                port=mock_server.port,
                token_path=token_path,
                auto_reconnect=False,
            )
            await vts_client.connect(
                auto_authenticate=True,
                open_timeout=2.0,
                auth_timeout=30.0,
            )
            logger.info("Connected web debug server to MockVTSServer at %s", mock_server.uri)
        else:
            vts_client = _build_cli_vts_client(vts_cfg)
            try:
                await vts_client.connect(
                    auto_authenticate=True,
                    open_timeout=2.0,
                    auth_timeout=30.0,
                )
                logger.info(
                    "Connected web debug server to VTube Studio at ws://%s:%d",
                    vts_cfg.host,
                    vts_cfg.port,
                )
            except Exception as exc:
                logger.warning(
                    "Could not connect to VTube Studio at ws://%s:%d (%s); "
                    "starting web debug server in offline mode.",
                    vts_cfg.host,
                    vts_cfg.port,
                    exc,
                )
                with contextlib.suppress(Exception):
                    await vts_client.close()
                vts_client = None

        controller = VTSController(
            client=vts_client,
            config=vts_cfg,
            fps=60.0,
            tracking_profile=vts_cfg.tracking_profile,
            vbridger_auto_create_missing=vts_cfg.vbridger_auto_create_missing,
        )

        from openvts_live.storage.hardware import probe_hardware, resolve_allowed_tts_tier

        hw_report = probe_hardware()
        effective_tier, downgraded, downgrade_reason = resolve_allowed_tts_tier(
            audio_cfg.tts_tier, hardware_report=hw_report
        )
        if downgraded:
            logger.warning(
                "Web CLI TTS tier %r downgraded to %r: %s",
                audio_cfg.tts_tier,
                effective_tier,
                downgrade_reason,
            )
        from openvts_live.storage.repository import AssetRepository
        from openvts_live.tts.voice_features import frozen_features_dir

        web_repo = AssetRepository(data_dir)
        tts_engine = create_tts_engine(
            audio_cfg,
            hardware_report=hw_report,
            features_dir=frozen_features_dir(data_dir),
            **web_repo.tts_engine_hooks(),
        )
        player = AudioPlayer(
            device=audio_cfg.output_device or None,
            headless=False,
            keep_stream_alive_ms=500,
        )

        sub_host = audio_cfg.subtitle_host
        subtitles_wanted = bool(audio_cfg.subtitle_enabled)
        if subtitles_wanted and port > 0 and subtitle_port == port and (
            sub_host == host or host in ("0.0.0.0", "::") or sub_host in ("0.0.0.0", "::")
        ):
            logger.warning(
                "OBS subtitle port %d conflicts with web debug port; disabling subtitle server.",
                subtitle_port,
            )
            subtitles_wanted = False

        if subtitles_wanted:
            broadcaster = SubtitleBroadcaster(host=sub_host, port=subtitle_port)

        tts_service = TTSService(
            synthesizer=tts_engine,
            player=player,
            subtitle_broadcaster=broadcaster,
            tts_tier=effective_tier,
        )
        tts_service.set_lipsync_callback(controller.set_lipsync_level_sync)

        async def _status_provider() -> dict[str, Any]:
            vts_snap = await controller.get_state()
            tts_status = await tts_service.get_status()
            active_emotion = getattr(vts_snap.active_emotion, "value", str(vts_snap.active_emotion))
            active_actions = [getattr(a, "value", str(a)) for a in vts_snap.active_actions]
            return {
                "vts_connected": bool(vts_snap.connected),
                "vts_authenticated": bool(vts_snap.authenticated),
                "vts_model": vts_snap.model_name or "",
                "active_emotion": active_emotion,
                "active_actions": active_actions,
                "tts_speaking": bool(tts_status.get("speaking", False)),
                "tts": tts_status,
                "subtitle_clients": (
                    broadcaster.client_count if broadcaster is not None else 0
                ),
                "llm": _summarize_llm_config(app_cfg),
                "danmaku": _summarize_danmaku_config(app_cfg),
                "mock_vts": bool(mock_vts),
                "recent_messages_count": len(recent_messages),
                "recent_messages": list(recent_messages)[-5:],
            }

        async def _action_handler(payload: dict[str, Any]) -> dict[str, Any]:
            action = payload["action"]
            if action == "emotion":
                emotion = str(payload.get("emotion") or payload.get("name") or "").strip()
                if not emotion:
                    raise ValueError("Missing 'emotion' field")
                intensity = float(payload.get("intensity", 0.8))
                raw_dur = payload.get("duration")
                duration = float(raw_dur) if raw_dur is not None else None
                return await controller.set_emotion(
                    emotion,
                    intensity=intensity,
                    duration=duration,
                )

            if action == "motion":
                raw_name = str(
                    payload.get("name") or payload.get("motion") or payload.get("gesture") or ""
                ).strip()
                if not raw_name:
                    raise ValueError("Missing 'name' field for motion action")
                canonical = _ACTION_ALIASES.get(raw_name, raw_name)
                intensity = float(payload.get("intensity", 0.7))
                duration = float(payload.get("duration", 1.5))
                repeat = int(payload.get("repeat", 1))
                return await controller.perform_action(
                    canonical,
                    intensity=intensity,
                    duration=duration,
                    repeat=repeat,
                )

            if action == "speak":
                text = str(payload.get("text") or "").strip()
                if not text:
                    raise ValueError("Missing 'text' field for speak action")
                emotion_raw = payload.get("emotion")
                emotion = str(emotion_raw).strip() if emotion_raw else None
                raw_intensity = payload.get("emotion_intensity")
                if raw_intensity is not None and raw_intensity != "":
                    from openvts_live.tts.cosyvoice_prosody import clamp_emotion_intensity

                    emotion_intensity: float | None = clamp_emotion_intensity(raw_intensity)
                else:
                    emotion_intensity = None
                voice_raw = payload.get("voice")
                voice = str(voice_raw).strip() if voice_raw else None
                speed = float(payload.get("speed", 1.0))
                interrupt = bool(payload.get("interrupt", False))
                speak_kwargs: dict[str, Any] = {
                    "emotion": emotion,
                    "voice": voice,
                    "speed": speed,
                    "interrupt": interrupt,
                }
                if emotion_intensity is not None:
                    speak_kwargs["emotion_intensity"] = emotion_intensity
                return await tts_service.speak(text, **speak_kwargs)

            if action == "stop":
                fade_ms = int(payload.get("fade_ms", 120))
                return await tts_service.stop(fade_ms=fade_ms)

            if action == "message":
                text = str(payload.get("text") or payload.get("message") or "").strip()
                if not text:
                    raise ValueError("Missing 'text' field for message action")
                user = str(payload.get("user") or payload.get("sender") or "匿名观众").strip()
                entry = {"user": user, "text": text}
                recent_messages.append(entry)
                speak_result: dict[str, Any] | None = None
                if bool(payload.get("speak", False)):
                    speak_result = await tts_service.speak(text)
                return {
                    "accepted": True,
                    "user": user,
                    "text": text,
                    "buffered_count": len(recent_messages),
                    "speak_result": speak_result,
                }

            raise ValueError(f"Unsupported action: {action!r}")

        await controller.start()
        try:
            if broadcaster is not None:
                try:
                    await broadcaster.start()
                    logger.info("OBS subtitle broadcaster listening at %s", broadcaster.ws_url)
                except OSError as exc:
                    logger.warning(
                        "Failed to start OBS subtitle broadcaster on %s (%s); "
                        "continuing without it.",
                        broadcaster.ws_url,
                        exc,
                    )
                    broadcaster = None
                    tts_service.set_subtitle_broadcaster(None)

            await tts_service.start()
            actual_sub_port = (
                broadcaster.bound_port
                if broadcaster is not None and broadcaster.bound_port is not None
                else subtitle_port
            )
            web_server = WebDebugServer(
                host=host,
                port=port,
                subtitle_host=sub_host,
                subtitle_port=actual_sub_port,
                status_provider=_status_provider,
                action_handler=_action_handler,
                auth_token=resolved_token,
            )
            await web_server.start()

            _write_cli_stdout(
                f"OpenVTS-Live Web Debug Console: {web_server.base_url}/\n"
                f"OBS Browser Source Subtitle URL: {web_server.obs_subtitle_url}\n"
                f"OBS Subtitle WebSocket: {web_server.subtitle_ws_url}\n"
                "Press Ctrl+C to stop.\n"
            )
            with contextlib.suppress(Exception):
                sys.stdout.flush()

            stop_event = asyncio.Event()
            await stop_event.wait()
        finally:
            if web_server is not None:
                with contextlib.suppress(Exception):
                    await web_server.stop()
            if tts_service is not None:
                with contextlib.suppress(Exception):
                    await tts_service.close()
            if broadcaster is not None:
                with contextlib.suppress(Exception):
                    await broadcaster.stop()
            await controller.stop()
    finally:
        if vts_client is not None:
            with contextlib.suppress(Exception):
                await vts_client.close()
        if mock_server is not None:
            with contextlib.suppress(Exception):
                await mock_server.stop()
        if temp_dir is not None:
            temp_dir.cleanup()
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nakalive",
        description="NakaLive — 你的 AI 中之人（兼容旧命令 openvts-live）",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--log-level", default="WARNING", help="stderr logging level")

    subparsers = parser.add_subparsers(dest="command")

    ui_parser = subparsers.add_parser("ui", help="Launch the native PySide6-Fluent desktop app")
    ui_parser.add_argument("--data-dir", default="./data", help="Local data directory path")
    ui_parser.add_argument(
        "--no-vts",
        action="store_true",
        help="Start in local-preview mode without connecting to VTube Studio",
    )
    ui_parser.add_argument(
        "--vts-profile",
        choices=("ios", "vbridger"),
        default=None,
        help="Override VTS tracking output profile (default: saved config or 'ios')",
    )

    mcp_parser = subparsers.add_parser("mcp", help="Run the Always-On OpenVTS-Live MCP server")
    mcp_parser.add_argument("--data-dir", default="./data", help="Local data directory path")
    mcp_parser.add_argument(
        "--transport",
        choices=("stdio", "http"),
        default="stdio",
        help="MCP transport protocol",
    )
    mcp_parser.add_argument("--host", default="127.0.0.1", help="HTTP bind host")
    mcp_parser.add_argument("--port", type=int, default=8765, help="HTTP bind port")
    mcp_parser.add_argument(
        "--vts-url",
        default=None,
        help="Optional VTube Studio WebSocket URL override (default: saved config)",
    )
    mcp_parser.add_argument(
        "--mock-vts",
        action="store_true",
        help="Start an in-process MockVTSServer for zero-dependency testing",
    )
    mcp_parser.add_argument(
        "--vts-profile",
        choices=("ios", "vbridger"),
        default=None,
        help="Override VTS tracking output profile (default: saved config or 'ios')",
    )
    mcp_parser.add_argument(
        "--headless-audio",
        action="store_true",
        help="Synthesize and time lip-sync without opening physical audio output devices",
    )
    mcp_parser.add_argument(
        "--no-subtitles",
        action="store_true",
        help="Disable the OBS subtitle WebSocket broadcaster",
    )

    subtitle_parser = subparsers.add_parser(
        "subtitle-html",
        help="Generate self-contained OBS Browser Source subtitle overlay HTML",
    )
    subtitle_parser.add_argument(
        "--output",
        default=None,
        help="Optional output HTML path (if omitted, writes HTML to stdout)",
    )
    subtitle_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Subtitle WebSocket host",
    )
    subtitle_parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Subtitle WebSocket port",
    )

    doctor_parser = subparsers.add_parser("doctor", help="Check local environment and VTS port")
    doctor_parser.add_argument("--data-dir", default="./data", help="Local data directory path")
    doctor_parser.add_argument("--vts-host", default="127.0.0.1", help="VTube Studio host")
    doctor_parser.add_argument("--vts-port", type=int, default=8001, help="VTube Studio port")
    doctor_parser.add_argument(
        "--vts-timeout",
        type=float,
        default=0.5,
        help="TCP probe timeout in seconds",
    )
    doctor_parser.add_argument(
        "--skip-vts",
        action="store_true",
        help="Skip VTube Studio WebSocket port probe",
    )
    doctor_parser.add_argument(
        "--repair-voice-env",
        action="store_true",
        help="Offline repair for voice dependency directory and portable manifest before checking",
    )
    doctor_parser.add_argument("--json", action="store_true", help="Emit JSON report to stdout")

    from openvts_live.models.config import LATEST_2026_PROVIDER_PRESETS

    init_parser = subparsers.add_parser(
        "init",
        help="Initialize local data directories and default config.yaml",
    )
    init_parser.add_argument("--data-dir", default="./data", help="Local data directory path")
    init_parser.add_argument(
        "--provider",
        choices=tuple(LATEST_2026_PROVIDER_PRESETS.keys()),
        default="deepseek",
        help="Default LLM provider preset",
    )
    init_parser.add_argument(
        "--vts-profile",
        choices=("ios", "vbridger"),
        default="ios",
        help="Default VTS tracking profile",
    )
    init_parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing config.yaml",
    )

    download_parser = subparsers.add_parser(
        "download-models",
        help="Download the voice pack (speech + mic recognition) automatically",
    )
    download_parser.add_argument("--data-dir", default="./data", help="Local data directory path")
    download_parser.add_argument(
        "--only",
        choices=("all", "tts", "stt"),
        default="all",
        help="Which voice pack components to download (default: all)",
    )
    download_parser.add_argument(
        "--mirror",
        choices=("auto", "cn", "global"),
        default="auto",
        help="Download mirror selection (default: auto)",
    )
    download_parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even when the voice pack is already ready",
    )
    download_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON summary to stdout",
    )

    web_parser = subparsers.add_parser(
        "web",
        help="Run the local offline Web Debug Console & OBS subtitle HTTP route",
    )
    web_parser.add_argument("--host", default="127.0.0.1", help="HTTP bind host")
    web_parser.add_argument("--port", type=int, default=8766, help="HTTP bind port")
    web_parser.add_argument(
        "--subtitle-port",
        type=int,
        default=8765,
        help="OBS subtitle WebSocket port",
    )
    web_parser.add_argument("--data-dir", default="./data", help="Local data directory path")
    web_parser.add_argument(
        "--mock-vts",
        action="store_true",
        help="Start an in-process MockVTSServer for zero-dependency testing",
    )
    web_parser.add_argument(
        "--auth-token",
        default=None,
        help="Optional Bearer token for POST /api/action (required for non-loopback host)",
    )
    return parser


def _write_cli_stdout(text: str) -> None:
    """Write human-readable CLI output without failing on narrow console encodings.

    Must never be called in ``mcp`` stdio mode.
    """
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        with contextlib.suppress(Exception):
            reconfigure(errors="replace")
    try:
        sys.stdout.write(text)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "utf-8"
        buf = getattr(sys.stdout, "buffer", None)
        if buf is not None:
            buf.write(text.encode(enc, errors="replace"))
            buf.flush()
        else:
            sys.stdout.write(text.encode("ascii", errors="replace").decode("ascii"))


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    configure_logging(level=args.log_level, stream=sys.stderr)

    if args.command == "doctor":
        logger.debug("Running environment doctor check")
        report = run_doctor(
            vts_host=args.vts_host,
            vts_port=args.vts_port,
            vts_timeout=args.vts_timeout,
            skip_vts=args.skip_vts,
            data_dir=args.data_dir,
            repair_voice_env=bool(getattr(args, "repair_voice_env", False)),
        )
        if args.json:
            _write_cli_stdout(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        else:
            _write_cli_stdout(_format_doctor_report(report) + "\n")
        return 0 if report["python"]["ok"] else 1

    if args.command in (None, "ui"):
        from openvts_live.ui import launch_desktop_app

        data_dir = getattr(args, "data_dir", "./data")
        no_vts = bool(getattr(args, "no_vts", False))
        vts_profile = getattr(args, "vts_profile", None)
        return launch_desktop_app(
            data_dir=data_dir,
            connect_vts=not no_vts,
            vts_profile=vts_profile,
        )

    if args.command == "subtitle-html":
        from openvts_live.tts.subtitles import render_obs_subtitle_html

        ws_url = f"ws://{args.host}:{args.port}"
        html = render_obs_subtitle_html(ws_url=ws_url)
        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(html, encoding="utf-8")
            _write_cli_stdout(str(out_path) + "\n")
        else:
            _write_cli_stdout(html)
        return 0

    if args.command == "mcp":
        return asyncio.run(
            _run_mcp_command(
                transport=args.transport,
                host=args.host,
                port=args.port,
                vts_url=args.vts_url,
                mock_vts=bool(args.mock_vts),
                vts_profile=args.vts_profile,
                data_dir=args.data_dir,
                headless_audio=bool(args.headless_audio),
                no_subtitles=bool(args.no_subtitles),
            )
        )

    if args.command == "init":
        return run_init(
            data_dir=args.data_dir,
            provider=args.provider,
            vts_profile=args.vts_profile,
            force=bool(args.force),
        )

    if args.command == "download-models":
        report = run_download_models(
            data_dir=args.data_dir,
            only=args.only,
            mirror=args.mirror,
            force=bool(args.force),
            json_output=bool(args.json),
        )
        if args.json:
            _write_cli_stdout(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        else:
            readiness = report.get("readiness") or {}
            _write_cli_stdout(
                f"{report.get('message_zh', '')}\n"
                f"说话声音：{readiness.get('tts_status_zh', '未下载')}；"
                f"听音识别：{readiness.get('stt_status_zh', '未下载')}\n"
            )
        return 0 if report.get("success") else 1

    if args.command == "web":
        try:
            return asyncio.run(
                _run_web_command(
                    host=args.host,
                    port=args.port,
                    subtitle_port=args.subtitle_port,
                    data_dir=args.data_dir,
                    mock_vts=bool(args.mock_vts),
                    auth_token=args.auth_token,
                )
            )
        except KeyboardInterrupt:
            return 0

    parser.print_help(file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
