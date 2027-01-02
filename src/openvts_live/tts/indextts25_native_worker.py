"""Resident, zero-port, binary anonymous-pipe worker for IndexTTS 2.5 Q8_0 (``audiocpp.dll``).

Runs completely offline with NO HTTP/SSE, NO Web Server, and NO listening ports.
All ``audio.cpp`` / GGML logs are intercepted via ``audiocpp_log_set()`` so ``stdout``
remains strictly reserved for length-prefixed binary IPC frames.

Cancellation contract (ABI 0.8.0 ``audiocpp.h``):
- ``audiocpp_cancel_session(session)`` is safe to invoke from the dedicated stdin
  reader thread while ``audiocpp_session_run()`` executes on the inference thread.
- After a run returns ``AUDIOCPP_ERR_CANCELLED`` (8), the caller MUST discard and
  recreate the ``session`` while keeping the ``model`` handle resident.
- Request IDs prevent any late/stale audio chunks from bleeding into a new utterance.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from openvts_live.tts.native_ipc import (
    is_valid_speakable_text,
    native_c_ascii_path,
    native_c_read_path,
    read_ipc_frame,
    write_ipc_frame,
)

AUDIOCPP_OK = 0
AUDIOCPP_ERR_CANCELLED = 8
AUDIOCPP_ABI_MIN_MINOR = 8

LOG_LEVEL_NAMES = {
    0: "NONE",
    1: "DEBUG",
    2: "INFO",
    3: "WARN",
    4: "ERROR",
    5: "CONT",
}


def _is_windows() -> bool:
    return os.name == "nt"


def _decode_native_text(raw: bytes | None) -> str:
    if not raw:
        return ""
    decoded = raw.decode("utf-8", errors="replace")
    if _is_windows() and "\ufffd" in decoded:
        try:
            mbcs_decoded = raw.decode("mbcs", errors="strict")
        except (LookupError, UnicodeDecodeError):
            pass
        else:
            if "\ufffd" not in mbcs_decoded:
                return mbcs_decoded
    return decoded


class _ModelConfig(ctypes.Structure):
    _fields_ = [
        ("family_hint", ctypes.c_char_p),
        ("config_id", ctypes.c_char_p),
        ("weight_id", ctypes.c_char_p),
        ("model_spec_override", ctypes.c_char_p),
    ]


class _BackendConfig(ctypes.Structure):
    _fields_ = [
        ("backend", ctypes.c_char_p),
        ("device", ctypes.c_int),
        ("threads", ctypes.c_int),
    ]


_LOG_CB = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)


def _bind_audiocpp(dll_dir: Path) -> tuple[ctypes.CDLL, list[Any]]:
    handles: list[Any] = []
    if hasattr(os, "add_dll_directory"):
        handles.append(os.add_dll_directory(str(dll_dir.resolve())))
    dll_path = dll_dir / "audiocpp.dll"
    lib = ctypes.CDLL(str(dll_path))

    vp = ctypes.c_void_p
    cp = ctypes.c_char_p
    ip = ctypes.POINTER(ctypes.c_int)
    zp = ctypes.POINTER(ctypes.c_size_t)
    fp = ctypes.POINTER(ctypes.c_float)

    lib.audiocpp_abi_version.restype = ctypes.c_uint32
    lib.audiocpp_build_version.restype = cp
    lib.audiocpp_last_error.restype = cp
    lib.audiocpp_status_string.argtypes = [ctypes.c_int]
    lib.audiocpp_status_string.restype = cp
    lib.audiocpp_log_set.argtypes = [_LOG_CB, vp]
    lib.audiocpp_log_set.restype = None

    lib.audiocpp_registry_create.argtypes = [cp, ctypes.POINTER(vp)]
    lib.audiocpp_registry_create.restype = ctypes.c_int
    lib.audiocpp_registry_free.argtypes = [vp]

    lib.audiocpp_model_load.argtypes = [
        vp, cp, ctypes.POINTER(_ModelConfig), vp, ctypes.POINTER(vp)
    ]
    lib.audiocpp_model_load.restype = ctypes.c_int
    lib.audiocpp_model_free.argtypes = [vp]
    lib.audiocpp_model_family.argtypes = [vp]
    lib.audiocpp_model_family.restype = cp
    lib.audiocpp_model_supports.argtypes = [vp, cp, cp]
    lib.audiocpp_model_supports.restype = ctypes.c_int

    lib.audiocpp_session_create.argtypes = [
        vp, cp, cp, ctypes.POINTER(_BackendConfig), vp, ctypes.POINTER(vp)
    ]
    lib.audiocpp_session_create.restype = ctypes.c_int
    lib.audiocpp_session_free.argtypes = [vp]
    lib.audiocpp_session_backend.argtypes = [
        vp, ctypes.POINTER(cp), ip, ctypes.POINTER(cp), ctypes.POINTER(cp)
    ]
    lib.audiocpp_session_backend.restype = ctypes.c_int
    lib.audiocpp_session_run.argtypes = [vp, vp, ctypes.POINTER(vp)]
    lib.audiocpp_session_run.restype = ctypes.c_int
    lib.audiocpp_cancel_session.argtypes = [vp]
    lib.audiocpp_cancel_session.restype = ctypes.c_int

    lib.audiocpp_request_create.restype = vp
    lib.audiocpp_request_free.argtypes = [vp]
    lib.audiocpp_request_set_text.argtypes = [vp, cp, cp]
    lib.audiocpp_request_set_text.restype = ctypes.c_int
    lib.audiocpp_request_set_voice_audio.argtypes = [
        vp, fp, ctypes.c_size_t, ctypes.c_int, ctypes.c_int
    ]
    lib.audiocpp_request_set_voice_audio.restype = ctypes.c_int
    lib.audiocpp_request_set_emotion.argtypes = [vp, cp]
    lib.audiocpp_request_set_emotion.restype = ctypes.c_int
    lib.audiocpp_request_set_option.argtypes = [vp, cp, cp]
    lib.audiocpp_request_set_option.restype = ctypes.c_int

    lib.audiocpp_result_free.argtypes = [vp]
    lib.audiocpp_result_audio.argtypes = [vp, ctypes.POINTER(fp), zp, ip, ip]
    lib.audiocpp_result_audio.restype = ctypes.c_int

    return lib, handles


def _proc_stats() -> dict[str, Any]:
    try:
        import psutil

        p = psutil.Process(os.getpid())
        return {
            "pid": int(p.pid),
            "rss_mib": round(p.memory_info().rss / (1024 * 1024), 2),
            "num_threads": int(p.num_threads()),
        }
    except Exception:
        return {"pid": os.getpid(), "rss_mib": None, "num_threads": None}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resident zero-port audiocpp.dll TTS worker")
    parser.add_argument("--dll-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-ref-cache", type=int, default=4)
    args = parser.parse_args(argv)

    out_stream = sys.stdout.buffer
    in_stream = sys.stdin.buffer
    out_lock = threading.Lock()
    log_lock = threading.Lock()
    req_logs: list[dict[str, Any]] = []
    startup_logs: list[dict[str, Any]] = []
    capturing_req = False

    dll_dir = Path(args.dll_dir).expanduser().resolve()
    model_path = Path(args.model).expanduser().resolve()
    lib, _dll_handles = _bind_audiocpp(dll_dir)

    base_dir = Path.cwd()
    restore_cwd: Path | None = None
    if (
        _is_windows()
        and model_path.is_file()
        and model_path.name.isascii()
        and native_c_ascii_path(model_path, base_dir=base_dir) is None
    ):
        restore_cwd = Path.cwd()
        os.chdir(model_path.parent)
        base_dir = Path.cwd()

    @_LOG_CB
    def on_log(level: int, text: bytes | None, _ud: int | None) -> None:
        msg = text.decode("utf-8", errors="replace").rstrip("\r\n") if text else ""
        if not msg:
            return
        item = {"level": LOG_LEVEL_NAMES.get(int(level), str(level)), "text": msg}
        with log_lock:
            if capturing_req:
                if len(req_logs) < 256:
                    req_logs.append(item)
            elif len(startup_logs) < 128:
                startup_logs.append(item)

    lib.audiocpp_log_set(on_log, None)

    def last_err() -> str:
        s = lib.audiocpp_last_error()
        return _decode_native_text(s)

    def status_str(st: int) -> str:
        s = lib.audiocpp_status_string(st)
        return _decode_native_text(s) if s else str(st)

    def check(st: int, ctx: str) -> None:
        if st != AUDIOCPP_OK:
            raise RuntimeError(f"{ctx} failed: {status_str(st)} ({st}): {last_err()}")

    abi = int(lib.audiocpp_abi_version())
    abi_major = (abi >> 16) & 0xFF
    abi_minor = (abi >> 8) & 0xFF
    abi_patch = abi & 0xFF
    if abi_major != 0 or abi_minor < AUDIOCPP_ABI_MIN_MINOR:
        raise RuntimeError(
            f"Unsupported audiocpp.dll ABI {abi_major}.{abi_minor}.{abi_patch} "
            f"(requires 0.{AUDIOCPP_ABI_MIN_MINOR}+ for audiocpp_cancel_session)"
        )

    t0 = time.monotonic()
    reg = ctypes.c_void_p()
    check(lib.audiocpp_registry_create(None, ctypes.byref(reg)), "audiocpp_registry_create")

    model = ctypes.c_void_p()
    mcfg = _ModelConfig(b"index_tts2", None, None, None)
    try:
        with native_c_read_path(
            model_path,
            base_dir=base_dir,
            stage_if_needed=False,
        ) as model_c_path:
            check(
                lib.audiocpp_model_load(
                    reg,
                    model_c_path,
                    ctypes.byref(mcfg),
                    None,
                    ctypes.byref(model),
                ),
                "audiocpp_model_load",
            )
    finally:
        if restore_cwd is not None:
            os.chdir(restore_cwd)
    model_load_s = time.monotonic() - t0

    bcfg = _BackendConfig(
        str(args.backend).encode("utf-8"),
        int(args.device),
        max(1, int(args.threads)),
    )

    def create_session() -> tuple[ctypes.c_void_p, float]:
        ts = time.monotonic()
        sp = ctypes.c_void_p()
        check(
            lib.audiocpp_session_create(model, b"clon", b"offline", ctypes.byref(bcfg), None, ctypes.byref(sp)),
            "audiocpp_session_create",
        )
        return sp, time.monotonic() - ts

    session, session_create_s = create_session()
    session_lock = threading.Lock()
    state_lock = threading.Lock()
    active_session: list[ctypes.c_void_p | None] = [session]
    cancelled_req_ids: set[str] = set()
    active_req_id: list[str] = [""]
    active_cancel_ts: dict[str, float] = {}
    session_dirty = [False]

    def describe_backend(sp: ctypes.c_void_p) -> dict[str, Any]:
        b = ctypes.c_char_p()
        d = ctypes.c_int(-1)
        dn = ctypes.c_char_p()
        dd = ctypes.c_char_p()
        st = int(
            lib.audiocpp_session_backend(
                sp, ctypes.byref(b), ctypes.byref(d), ctypes.byref(dn), ctypes.byref(dd)
            )
        )
        if st != AUDIOCPP_OK:
            return {"backend": args.backend, "device": args.device, "device_name": "", "device_description": ""}
        return {
            "backend": b.value.decode("utf-8", errors="replace") if b.value else "",
            "device": int(d.value),
            "device_name": dn.value.decode("utf-8", errors="replace") if dn.value else "",
            "device_description": dd.value.decode("utf-8", errors="replace") if dd.value else "",
        }

    soxr_present = (dll_dir / "soxr.dll").is_file() or (dll_dir / "libsoxr.dll").is_file()
    write_ipc_frame(
        out_stream,
        out_lock,
        {
            "type": "ready",
            "abi_version_hex": f"0x{abi:08x}",
            "abi_version_str": f"{abi_major}.{abi_minor}.{abi_patch}",
            "build_version": lib.audiocpp_build_version().decode("utf-8", errors="replace"),
            "family": lib.audiocpp_model_family(model).decode("utf-8", errors="replace"),
            "session_backend": describe_backend(session),
            "has_soxr_dll": soxr_present,
            "model_load_s": round(model_load_s, 4),
            "session_create_s": round(session_create_s, 4),
            "stats": _proc_stats(),
            "startup_logs": startup_logs[-40:],
        },
    )

    from collections import OrderedDict

    ref_cache: OrderedDict[tuple[str, int, int], tuple[np.ndarray, int, int]] = OrderedDict()
    max_ref_cache = max(1, int(args.max_ref_cache))

    def load_ref(ref_path: str) -> tuple[np.ndarray, int, int]:
        p = Path(ref_path).expanduser().resolve()
        st = p.stat()
        key = (str(p), int(st.st_size), int(st.st_mtime_ns))
        cached = ref_cache.get(key)
        if cached is not None:
            ref_cache.move_to_end(key)
            return cached
        wav, sr = sf.read(str(p), dtype="float32", always_2d=True)
        wav = np.ascontiguousarray(wav, dtype=np.float32)
        val = (wav, int(sr), int(wav.shape[1]))
        ref_cache[key] = val
        while len(ref_cache) > max_ref_cache:
            ref_cache.popitem(last=False)
        return val

    def recreate_session_locked() -> float:
        old = active_session[0]
        if old:
            lib.audiocpp_session_free(old)
            active_session[0] = None
        new_sp, dt = create_session()
        active_session[0] = new_sp
        session_dirty[0] = False
        return dt

    work_q: queue.Queue[dict[str, Any] | None] = queue.Queue()
    stop_ev = threading.Event()

    def reader_loop() -> None:
        while not stop_ev.is_set():
            try:
                frame = read_ipc_frame(in_stream)
            except Exception:
                stop_ev.set()
                work_q.put(None)
                return
            if frame is None:
                stop_ev.set()
                work_q.put(None)
                return
            hdr, _payload = frame
            cmd = hdr.get("cmd")
            if cmd == "cancel":
                target = str(hdr.get("req_id") or "")
                ts = time.monotonic()
                with state_lock:
                    if target:
                        cancelled_req_ids.add(target)
                        if len(cancelled_req_ids) > 128:
                            cancelled_req_ids.clear()
                    is_active = (not target) or (target == active_req_id[0])
                    if target:
                        active_cancel_ts[target] = ts
                api_rc = -1
                if is_active:
                    with session_lock:
                        sp = active_session[0]
                        if sp:
                            api_rc = int(lib.audiocpp_cancel_session(sp))
                write_ipc_frame(
                    out_stream,
                    out_lock,
                    {
                        "type": "cancel_ack",
                        "req_id": target,
                        "cancel_api_rc": api_rc,
                        "is_active": is_active,
                        "cancel_ts": round(ts, 4),
                    },
                )
            elif cmd == "shutdown":
                stop_ev.set()
                work_q.put(None)
                return
            else:
                work_q.put(hdr)

    reader = threading.Thread(target=reader_loop, name="audiocpp-pipe-reader", daemon=True)
    reader.start()

    try:
        while True:
            msg = work_q.get()
            if msg is None:
                break
            cmd = msg.get("cmd")
            req_id = str(msg.get("req_id") or "")

            if cmd == "ping":
                write_ipc_frame(
                    out_stream,
                    out_lock,
                    {"type": "pong", "req_id": req_id, "stats": _proc_stats()},
                )
                continue

            if cmd == "recreate_session":
                with session_lock:
                    recreate_s = recreate_session_locked()
                write_ipc_frame(
                    out_stream,
                    out_lock,
                    {
                        "type": "recreated",
                        "req_id": req_id,
                        "session_recreate_s": round(recreate_s, 4),
                        "stats": _proc_stats(),
                    },
                )
                continue

            if cmd != "synth":
                write_ipc_frame(
                    out_stream,
                    out_lock,
                    {"type": "error", "req_id": req_id, "error": f"unknown cmd: {cmd}"},
                )
                continue

            # Guard against already-cancelled queued requests
            with state_lock:
                if req_id and req_id in cancelled_req_ids:
                    cancelled_req_ids.discard(req_id)
                    write_ipc_frame(
                        out_stream,
                        out_lock,
                        {
                            "type": "done",
                            "req_id": req_id,
                            "ok": False,
                            "cancelled": True,
                            "rc": AUDIOCPP_ERR_CANCELLED,
                            "error": "cancelled before execution",
                            "first_chunk_s": None,
                            "total_elapsed_s": 0.0,
                            "total_audio_s": 0.0,
                            "recreate_s": 0.0,
                            "soxr_fallback_detected": False,
                            "stats": _proc_stats(),
                            "logs": [],
                        },
                    )
                    continue
                active_req_id[0] = req_id

            raw_segments = msg.get("segments")
            if isinstance(raw_segments, list):
                segments = [str(s) for s in raw_segments if is_valid_speakable_text(s)]
            else:
                one = str(msg.get("text") or "")
                segments = [one] if is_valid_speakable_text(one) else []

            if not segments:
                with state_lock:
                    active_req_id[0] = ""
                write_ipc_frame(
                    out_stream,
                    out_lock,
                    {
                        "type": "done",
                        "req_id": req_id,
                        "ok": True,
                        "cancelled": False,
                        "rc": AUDIOCPP_OK,
                        "error": "",
                        "first_chunk_s": None,
                        "total_elapsed_s": 0.0,
                        "total_audio_s": 0.0,
                        "recreate_s": 0.0,
                        "soxr_fallback_detected": False,
                        "stats": _proc_stats(),
                        "logs": [],
                    },
                )
                continue

            with log_lock:
                req_logs.clear()
                capturing_req = True

            t_start = time.monotonic()
            first_chunk_s: float | None = None
            total_audio_s = 0.0
            cancelled = False
            recreate_s = 0.0
            rc_final = AUDIOCPP_OK
            err_msg = ""
            base_seed = msg.get("seed")
            lang = str(msg.get("language") or "zh")
            voice_ref = str(msg.get("voice_ref") or "")
            options = dict(msg.get("options") or {})

            try:
                if session_dirty[0]:
                    with session_lock:
                        recreate_s += recreate_session_locked()

                wav, ref_sr, ref_ch = load_ref(voice_ref)
                ref_ptr = wav.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                ref_frames = int(wav.shape[0])

                for seg_idx, seg_text in enumerate(segments):
                    with state_lock:
                        if req_id and req_id in cancelled_req_ids:
                            cancelled = True
                            rc_final = AUDIOCPP_ERR_CANCELLED
                            err_msg = "cancelled between segments"
                            break

                    t_seg = time.monotonic()
                    req_ptr = lib.audiocpp_request_create()
                    res_ptr = ctypes.c_void_p()
                    try:
                        check(
                            lib.audiocpp_request_set_text(
                                req_ptr,
                                seg_text.encode("utf-8"),
                                lang.encode("utf-8") if lang else None,
                            ),
                            "set_text",
                        )
                        check(
                            lib.audiocpp_request_set_voice_audio(
                                req_ptr, ref_ptr, ref_frames, ref_sr, ref_ch
                            ),
                            "set_voice_audio",
                        )
                        if msg.get("use_emotion_text") and msg.get("emotion_text"):
                            check(
                                lib.audiocpp_request_set_emotion(
                                    req_ptr, str(msg["emotion_text"]).encode("utf-8")
                                ),
                                "set_emotion",
                            )
                            check(
                                lib.audiocpp_request_set_option(
                                    req_ptr, b"use_emotion_text", b"true"
                                ),
                                "set_option(use_emotion_text)",
                            )
                        if base_seed is not None:
                            check(
                                lib.audiocpp_request_set_option(
                                    req_ptr, b"seed", str(int(base_seed) + seg_idx).encode("utf-8")
                                ),
                                "set_option(seed)",
                            )
                        for k, v in options.items():
                            if v is None:
                                continue
                            val_s = "true" if v is True else ("false" if v is False else str(v))
                            check(
                                lib.audiocpp_request_set_option(
                                    req_ptr, str(k).encode("utf-8"), val_s.encode("utf-8")
                                ),
                                f"set_option({k})",
                            )

                        sp = active_session[0]
                        if not sp:
                            raise RuntimeError("audiocpp session handle is NULL")
                        st = int(lib.audiocpp_session_run(sp, req_ptr, ctypes.byref(res_ptr)))
                        t_seg_end = time.monotonic()

                        if st == AUDIOCPP_ERR_CANCELLED:
                            cancelled = True
                            rc_final = st
                            err_msg = last_err() or "cancelled"
                            session_dirty[0] = True
                            # Defer session recreation by default so done(cancelled=True)
                            # returns immediately; next synth lazily recreates when dirty.
                            if bool(msg.get("eager_recreate", False)):
                                with session_lock:
                                    recreate_s += recreate_session_locked()
                            break
                        if st != AUDIOCPP_OK:
                            rc_final = st
                            err_msg = f"{status_str(st)}: {last_err()}"
                            break

                        samples_p = ctypes.POINTER(ctypes.c_float)()
                        frames = ctypes.c_size_t(0)
                        out_sr = ctypes.c_int(0)
                        out_ch = ctypes.c_int(0)
                        check(
                            lib.audiocpp_result_audio(
                                res_ptr,
                                ctypes.byref(samples_p),
                                ctypes.byref(frames),
                                ctypes.byref(out_sr),
                                ctypes.byref(out_ch),
                            ),
                            "audiocpp_result_audio",
                        )
                        n_samp = int(frames.value) * int(out_ch.value)
                        if n_samp > 0 and samples_p:
                            arr = np.ctypeslib.as_array(samples_p, shape=(n_samp,)).copy()
                            if int(out_ch.value) > 1:
                                arr = arr.reshape(-1, int(out_ch.value)).mean(axis=1)
                            arr = np.ascontiguousarray(arr, dtype="<f4")
                            sr_val = int(out_sr.value) or 22050
                            seg_dur = float(arr.size) / float(sr_val)
                            total_audio_s += seg_dur
                            if first_chunk_s is None:
                                first_chunk_s = t_seg_end - t_start
                            # Double-check cancel flag before emitting chunk to prevent stale bleed
                            with state_lock:
                                drop = bool(req_id and req_id in cancelled_req_ids)
                            if drop:
                                cancelled = True
                                rc_final = AUDIOCPP_ERR_CANCELLED
                                err_msg = "cancelled after segment"
                                break
                            write_ipc_frame(
                                out_stream,
                                out_lock,
                                {
                                    "type": "chunk",
                                    "req_id": req_id,
                                    "seg_idx": seg_idx,
                                    "seg_count": len(segments),
                                    "seg_text": seg_text,
                                    "sample_rate": sr_val,
                                    "channels": 1,
                                    "frames": int(arr.size),
                                    "audio_s": round(seg_dur, 4),
                                    "seg_elapsed_s": round(t_seg_end - t_seg, 4),
                                },
                                arr.tobytes(),
                            )
                    finally:
                        if res_ptr:
                            lib.audiocpp_result_free(res_ptr)
                        if req_ptr:
                            lib.audiocpp_request_free(req_ptr)
            except Exception as exc:
                rc_final = -1
                err_msg = str(exc)

            t_end = time.monotonic()
            with state_lock:
                cancel_ts = active_cancel_ts.pop(req_id, None)
                cancelled_req_ids.discard(req_id)
                active_req_id[0] = ""
            with log_lock:
                capturing_req = False
                logs_copy = list(req_logs)
                req_logs.clear()

            soxr_fallback = any(
                "libsoxr resampling unavailable" in str(item.get("text") or "").lower()
                for item in logs_copy
            )
            cancel_to_ret_ms = (
                round((t_end - recreate_s - cancel_ts) * 1000.0, 2)
                if (cancelled and cancel_ts is not None)
                else None
            )

            write_ipc_frame(
                out_stream,
                out_lock,
                {
                    "type": "done",
                    "req_id": req_id,
                    "ok": rc_final == AUDIOCPP_OK,
                    "cancelled": cancelled,
                    "rc": rc_final,
                    "error": err_msg,
                    "first_chunk_s": round(first_chunk_s, 4) if first_chunk_s is not None else None,
                    "total_elapsed_s": round(t_end - t_start, 4),
                    "total_audio_s": round(total_audio_s, 4),
                    "recreate_s": round(recreate_s, 4),
                    "cancel_to_return_ms": cancel_to_ret_ms,
                    "soxr_fallback_detected": soxr_fallback,
                    "stats": _proc_stats(),
                    "logs": logs_copy,
                },
            )
    finally:
        with session_lock:
            sp = active_session[0]
            if sp:
                lib.audiocpp_session_free(sp)
                active_session[0] = None
        lib.audiocpp_model_free(model)
        lib.audiocpp_registry_free(reg)
        lib.audiocpp_log_set(_LOG_CB(0), None)
        with contextlib.suppress(Exception):
            write_ipc_frame(out_stream, out_lock, {"type": "bye"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
