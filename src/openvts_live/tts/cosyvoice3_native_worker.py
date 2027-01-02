"""Resident, zero-port, binary anonymous-pipe worker for CosyVoice3 (``cosyvoice.dll``).

Uses the existing C API exported by ``Lourdle/cosyvoice.cpp v0.2.1`` (``cosyvoice.dll``)
paired with GGML ``b12359`` DLLs. Strictly isolated in its own subprocess so:
  - ZERO HTTP/SSE, ZERO Web Server, ZERO listening ports.
  - Separate address space from IndexTTS 2.5 (``audiocpp.dll``) so GGML DLLs never collide.
  - Empty/punctuation-only text is rejected before entering C++ (avoids ``GGML_ASSERT(text)``).
  - Prompt speech features (``prompt_speech.gguf``) are cached in RAM & optionally on disk.
  - Real streaming PCM chunks flow over anonymous stdout pipe; ``cancel`` triggers
    ``cosyvoice_request_stop(ctx)`` from the dedicated stdin reader thread AND returns
    ``false`` from the audio callback so in-flight synthesis stops promptly with zero
    stale chunk bleed.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import os
import queue
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from openvts_live.tts.native_ipc import (
    is_valid_speakable_text,
    native_c_read_path,
    native_c_write_path,
    read_ipc_frame,
    write_ipc_frame,
)

AUDIO_CALLBACK = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_void_p)


class _GeneratedSpeech(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.POINTER(ctypes.c_float)),
        ("length", ctypes.c_uint32),
    ]


class _MemoryUsage(ctypes.Structure):
    _fields_ = [
        ("parameters", ctypes.c_size_t),
        ("kv_cache", ctypes.c_size_t),
        ("token2wav", ctypes.c_size_t),
        ("buffers", ctypes.c_size_t),
        ("cpu_buffers", ctypes.c_size_t),
        ("offloaded_kv_cache", ctypes.c_size_t),
        ("random_noise", ctypes.c_size_t),
    ]


def _bind_cosyvoice(dll_dir: Path) -> tuple[ctypes.CDLL, list[Any]]:
    handles: list[Any] = []
    if hasattr(os, "add_dll_directory"):
        handles.append(os.add_dll_directory(str(dll_dir.resolve())))
    dll_path = dll_dir / "cosyvoice.dll"
    lib = ctypes.CDLL(str(dll_path))

    vp = ctypes.c_void_p
    cp = ctypes.c_char_p
    fp = ctypes.POINTER(ctypes.c_float)

    lib.cosyvoice_init_backend_from_path.argtypes = [cp]
    lib.cosyvoice_init_backend_from_path.restype = None

    lib.cosyvoice_load_from_file.argtypes = [cp]
    lib.cosyvoice_load_from_file.restype = vp
    lib.cosyvoice_free.argtypes = [vp]
    lib.cosyvoice_free.restype = None

    lib.cosyvoice_get_architecture.argtypes = [vp]
    lib.cosyvoice_get_architecture.restype = cp
    lib.cosyvoice_is_backend_uma.argtypes = [vp]
    lib.cosyvoice_is_backend_uma.restype = ctypes.c_bool
    lib.cosyvoice_get_sample_rate.argtypes = [vp]
    lib.cosyvoice_get_sample_rate.restype = ctypes.c_uint32
    lib.cosyvoice_set_chunk_tokens.argtypes = [vp, ctypes.c_int]
    lib.cosyvoice_set_chunk_tokens.restype = None
    lib.cosyvoice_get_chunk_tokens.argtypes = [vp]
    lib.cosyvoice_get_chunk_tokens.restype = ctypes.c_int
    lib.cosyvoice_set_sampler_seed.argtypes = [vp, ctypes.c_uint32]
    lib.cosyvoice_set_sampler_seed.restype = ctypes.c_bool
    lib.cosyvoice_get_memory_usage.argtypes = [vp, ctypes.POINTER(_MemoryUsage)]
    lib.cosyvoice_get_memory_usage.restype = None
    lib.cosyvoice_empty_buffer_cache.argtypes = [vp]
    lib.cosyvoice_empty_buffer_cache.restype = None
    lib.cosyvoice_request_stop.argtypes = [vp]
    lib.cosyvoice_request_stop.restype = None
    lib.cosyvoice_is_stop_requested.argtypes = [vp]
    lib.cosyvoice_is_stop_requested.restype = ctypes.c_bool

    lib.cosyvoice_frontend_load_from_files.argtypes = [cp, cp]
    lib.cosyvoice_frontend_load_from_files.restype = vp
    lib.cosyvoice_frontend_free.argtypes = [vp]
    lib.cosyvoice_frontend_free.restype = None
    lib.cosyvoice_frontend_prompt_speech.argtypes = [vp, fp, ctypes.c_uint32, ctypes.c_uint32, cp]
    lib.cosyvoice_frontend_prompt_speech.restype = vp

    lib.cosyvoice_prompt_speech_load_from_file.argtypes = [cp]
    lib.cosyvoice_prompt_speech_load_from_file.restype = vp
    lib.cosyvoice_prompt_speech_save_to_file.argtypes = [vp, cp]
    lib.cosyvoice_prompt_speech_save_to_file.restype = ctypes.c_bool
    lib.cosyvoice_prompt_speech_free.argtypes = [vp]
    lib.cosyvoice_prompt_speech_free.restype = None

    lib.cosyvoice_prompt_init_from_prompt_speech.argtypes = [vp, vp]
    lib.cosyvoice_prompt_init_from_prompt_speech.restype = vp
    lib.cosyvoice_prompt_free.argtypes = [vp]
    lib.cosyvoice_prompt_free.restype = None

    lib.cosyvoice_tts_context_new.argtypes = [vp, vp]
    lib.cosyvoice_tts_context_new.restype = vp
    lib.cosyvoice_tts_context_free.argtypes = [vp]
    lib.cosyvoice_tts_context_free.restype = None
    lib.cosyvoice_tts_context_set_prompt.argtypes = [vp, vp]
    lib.cosyvoice_tts_context_set_prompt.restype = None

    lib.cosyvoice_tts_zero_shot_stream.argtypes = [vp, cp, ctypes.c_float, AUDIO_CALLBACK, vp]
    lib.cosyvoice_tts_zero_shot_stream.restype = ctypes.c_bool
    lib.cosyvoice_tts_instruct_stream.argtypes = [vp, cp, cp, ctypes.c_float, AUDIO_CALLBACK, vp]
    lib.cosyvoice_tts_instruct_stream.restype = ctypes.c_bool
    lib.cosyvoice_tts_cross_lingual_stream.argtypes = [vp, cp, ctypes.c_float, AUDIO_CALLBACK, vp]
    lib.cosyvoice_tts_cross_lingual_stream.restype = ctypes.c_bool

    return lib, handles


def _proc_stats(lib: ctypes.CDLL | None = None, ctx: ctypes.c_void_p | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"pid": os.getpid(), "rss_mib": None, "num_threads": None}
    try:
        import psutil

        p = psutil.Process(os.getpid())
        out["rss_mib"] = round(p.memory_info().rss / (1024 * 1024), 2)
        out["num_threads"] = int(p.num_threads())
    except Exception:
        pass
    if lib is not None and ctx is not None:
        try:
            mu = _MemoryUsage()
            lib.cosyvoice_get_memory_usage(ctx, ctypes.byref(mu))
            out["device_params_mib"] = round(mu.parameters / (1024 * 1024), 2)
            out["device_kv_mib"] = round(mu.kv_cache / (1024 * 1024), 2)
            out["device_token2wav_mib"] = round(mu.token2wav / (1024 * 1024), 2)
            out["device_buffers_mib"] = round(mu.buffers / (1024 * 1024), 2)
            out["cpu_buffers_mib"] = round(mu.cpu_buffers / (1024 * 1024), 2)
        except Exception:
            pass
    return out


def _file_sha256_short(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:24]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resident zero-port cosyvoice.dll TTS worker")
    parser.add_argument("--dll-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--speech-tokenizer", required=True)
    parser.add_argument("--campplus", required=True)
    parser.add_argument("--cache-dir", default="")
    parser.add_argument("--chunk-tokens", type=int, default=20)
    parser.add_argument("--max-speakers", type=int, default=8)
    args = parser.parse_args(argv)

    out_stream = sys.stdout.buffer
    in_stream = sys.stdin.buffer
    out_lock = threading.Lock()

    dll_dir = Path(args.dll_dir).expanduser().resolve()
    model_path = Path(args.model).expanduser().resolve()
    tok_path = Path(args.speech_tokenizer).expanduser().resolve()
    camp_path = Path(args.campplus).expanduser().resolve()
    base_dir = Path.cwd()
    cache_dir = Path(args.cache_dir).expanduser().resolve() if args.cache_dir else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    lib, _dll_handles = _bind_cosyvoice(dll_dir)

    t0 = time.monotonic()
    with native_c_read_path(dll_dir, base_dir=base_dir) as dll_dir_c:
        lib.cosyvoice_init_backend_from_path(dll_dir_c)
    with native_c_read_path(model_path, base_dir=base_dir) as model_c:
        ctx = lib.cosyvoice_load_from_file(model_c)
    if not ctx:
        raise RuntimeError(f"cosyvoice_load_from_file failed for {model_path}")
    if args.chunk_tokens > 0:
        lib.cosyvoice_set_chunk_tokens(ctx, int(args.chunk_tokens))
    model_load_s = time.monotonic() - t0

    t1 = time.monotonic()
    with (
        native_c_read_path(tok_path, base_dir=base_dir) as tok_c,
        native_c_read_path(camp_path, base_dir=base_dir) as camp_c,
    ):
        frontend = lib.cosyvoice_frontend_load_from_files(tok_c, camp_c)
    if not frontend:
        lib.cosyvoice_free(ctx)
        raise RuntimeError(f"cosyvoice_frontend_load_from_files failed ({tok_path}, {camp_path})")
    frontend_load_s = time.monotonic() - t1

    arch_b = lib.cosyvoice_get_architecture(ctx)
    arch = arch_b.decode("utf-8", errors="replace") if arch_b else ""
    sample_rate = int(lib.cosyvoice_get_sample_rate(ctx)) or 24000
    is_uma = bool(lib.cosyvoice_is_backend_uma(ctx))
    effective_chunk_tokens = int(lib.cosyvoice_get_chunk_tokens(ctx))

    # LRU cache of prepared cosyvoice_prompt_t keyed by (prompt_gguf_path or wav_sha+prompt_text)
    max_speakers = max(1, int(args.max_speakers))
    prompt_cache: OrderedDict[str, ctypes.c_void_p] = OrderedDict()
    tts_ctx_ref: list[ctypes.c_void_p | None] = [None]
    current_prompt_key: list[str] = [""]

    def get_or_build_prompt(
        *,
        prompt_wav: str,
        prompt_text: str,
        prompt_gguf: str,
        save_prompt_gguf: str = "",
    ) -> tuple[str, ctypes.c_void_p, bool, str]:
        saved_path = ""
        if prompt_gguf:
            gp = Path(prompt_gguf).expanduser().resolve()
            if gp.is_file() and gp.stat().st_size > 0:
                key = f"gguf:{gp}:{gp.stat().st_size}:{gp.stat().st_mtime_ns}"
                cached = prompt_cache.get(key)
                if cached is not None:
                    prompt_cache.move_to_end(key)
                    return key, cached, True, str(gp)
                with native_c_read_path(gp, base_dir=base_dir, stage_if_needed=True) as gp_c:
                    ps = lib.cosyvoice_prompt_speech_load_from_file(gp_c)
                if ps:
                    try:
                        pr = lib.cosyvoice_prompt_init_from_prompt_speech(ctx, ps)
                    finally:
                        lib.cosyvoice_prompt_speech_free(ps)
                    if pr:
                        prompt_cache[key] = pr
                        while len(prompt_cache) > max_speakers:
                            old_k, old_p = prompt_cache.popitem(last=False)
                            if old_k != current_prompt_key[0]:
                                lib.cosyvoice_prompt_free(old_p)
                            else:
                                prompt_cache[old_k] = old_p
                                break
                        return key, pr, False, str(gp)

        wp = Path(prompt_wav).expanduser().resolve()
        if not wp.is_file():
            raise FileNotFoundError(f"CosyVoice3 参考音频不存在：{wp}")
        sha_s = _file_sha256_short(wp)
        txt_hash = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:16]
        key = f"wav:{sha_s}:{txt_hash}"
        cached = prompt_cache.get(key)
        if cached is not None and not save_prompt_gguf:
            prompt_cache.move_to_end(key)
            return key, cached, True, ""

        ps = None
        disk_gguf = (
            cache_dir / f"{sha_s}_{txt_hash}.prompt_speech.gguf"
            if cache_dir is not None
            else None
        )
        if disk_gguf is not None and disk_gguf.is_file() and disk_gguf.stat().st_size > 0:
            with native_c_read_path(
                disk_gguf,
                base_dir=base_dir,
                stage_if_needed=True,
            ) as disk_gguf_c:
                ps = lib.cosyvoice_prompt_speech_load_from_file(disk_gguf_c)
        if not ps:
            wav, sr = sf.read(str(wp), dtype="float32", always_2d=True)
            mono = np.ascontiguousarray(wav.mean(axis=1), dtype=np.float32)
            ptr = mono.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            p_txt = prompt_text.encode("utf-8") if prompt_text else b""
            ps = lib.cosyvoice_frontend_prompt_speech(frontend, ptr, int(mono.size), int(sr), p_txt)
            if not ps:
                raise RuntimeError(f"cosyvoice_frontend_prompt_speech failed for {wp}")
            if disk_gguf is not None:
                try:
                    with native_c_write_path(disk_gguf, base_dir=base_dir) as write_handle:
                        if lib.cosyvoice_prompt_speech_save_to_file(ps, write_handle.c_path):
                            write_handle.commit()
                except Exception:
                    pass
        if save_prompt_gguf:
            try:
                sp_path = Path(save_prompt_gguf).expanduser()
                with native_c_write_path(sp_path, base_dir=base_dir) as write_handle:
                    if lib.cosyvoice_prompt_speech_save_to_file(ps, write_handle.c_path):
                        write_handle.commit()
                        saved_path = str(write_handle.target)
            except Exception:
                pass
        try:
            pr = lib.cosyvoice_prompt_init_from_prompt_speech(ctx, ps)
        finally:
            lib.cosyvoice_prompt_speech_free(ps)
        if not pr:
            raise RuntimeError("cosyvoice_prompt_init_from_prompt_speech failed")
        if key in prompt_cache:
            old_cached = prompt_cache.pop(key)
            if key != current_prompt_key[0]:
                lib.cosyvoice_prompt_free(old_cached)
        prompt_cache[key] = pr
        while len(prompt_cache) > max_speakers:
            old_k, old_p = prompt_cache.popitem(last=False)
            if old_k != current_prompt_key[0]:
                lib.cosyvoice_prompt_free(old_p)
            else:
                prompt_cache[old_k] = old_p
                break
        return key, pr, False, saved_path

    write_ipc_frame(
        out_stream,
        out_lock,
        {
            "type": "ready",
            "architecture": arch,
            "sample_rate": sample_rate,
            "is_uma": is_uma,
            "chunk_tokens": effective_chunk_tokens,
            "model_load_s": round(model_load_s, 4),
            "frontend_load_s": round(frontend_load_s, 4),
            "ggml_vk_visible_devices": os.environ.get("GGML_VK_VISIBLE_DEVICES", ""),
            "ggml_vk_disable": os.environ.get("GGML_VK_DISABLE", ""),
            "stats": _proc_stats(lib, ctx),
        },
    )

    state_lock = threading.Lock()
    ctx_stop_lock = threading.Lock()
    cancelled_req_ids: set[str] = set()
    active_req_id: list[str] = [""]
    active_cancel_flag = threading.Event()
    active_cancel_ts: dict[str, float] = {}
    in_flight_ev = threading.Event()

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
                if is_active:
                    active_cancel_flag.set()
                    if in_flight_ev.is_set():
                        # Trigger cooperative stop from a separate thread so we never deadlock reader_loop
                        # if cosyvoice_request_stop waits for the active worker.
                        def _stop_async() -> None:
                            with ctx_stop_lock, contextlib.suppress(Exception):
                                lib.cosyvoice_request_stop(ctx)

                        threading.Thread(target=_stop_async, daemon=True).start()
                write_ipc_frame(
                    out_stream,
                    out_lock,
                    {
                        "type": "cancel_ack",
                        "req_id": target,
                        "is_active": is_active,
                        "cancel_ts": round(ts, 4),
                    },
                )
            elif cmd == "shutdown":
                stop_ev.set()
                active_cancel_flag.set()
                work_q.put(None)
                return
            else:
                work_q.put(hdr)

    reader = threading.Thread(target=reader_loop, name="cosyvoice-pipe-reader", daemon=True)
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
                    {"type": "pong", "req_id": req_id, "stats": _proc_stats(lib, ctx)},
                )
                continue

            if cmd == "prepare_prompt":
                try:
                    t_p = time.monotonic()
                    key, _pr, hit, saved_gguf = get_or_build_prompt(
                        prompt_wav=str(msg.get("prompt_wav") or ""),
                        prompt_text=str(msg.get("prompt_text") or ""),
                        prompt_gguf=str(msg.get("prompt_gguf") or ""),
                        save_prompt_gguf=str(msg.get("save_prompt_gguf") or ""),
                    )
                    write_ipc_frame(
                        out_stream,
                        out_lock,
                        {
                            "type": "prompt_ready",
                            "req_id": req_id,
                            "ok": True,
                            "key": key,
                            "cache_hit": hit,
                            "saved_prompt_gguf": saved_gguf,
                            "elapsed_s": round(time.monotonic() - t_p, 4),
                        },
                    )
                except Exception as exc:
                    write_ipc_frame(
                        out_stream,
                        out_lock,
                        {"type": "prompt_ready", "req_id": req_id, "ok": False, "error": str(exc)},
                    )
                continue

            if cmd != "synth":
                write_ipc_frame(
                    out_stream,
                    out_lock,
                    {"type": "error", "req_id": req_id, "error": f"unknown cmd: {cmd}"},
                )
                continue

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
                            "error": "cancelled before execution",
                            "first_chunk_s": None,
                            "total_elapsed_s": 0.0,
                            "total_audio_s": 0.0,
                            "chunks": 0,
                            "prompt_cache_hit": False,
                            "stats": _proc_stats(lib, ctx),
                        },
                    )
                    continue
                active_req_id[0] = req_id
                active_cancel_flag.clear()

            text = str(msg.get("text") or "").strip()
            if not is_valid_speakable_text(text):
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
                        "error": "",
                        "first_chunk_s": None,
                        "total_elapsed_s": 0.0,
                        "total_audio_s": 0.0,
                        "chunks": 0,
                        "prompt_cache_hit": False,
                        "stats": _proc_stats(lib, ctx),
                    },
                )
                continue

            t_start = time.monotonic()
            first_chunk_s: float | None = None
            total_audio_s = 0.0
            chunks_emitted = 0
            prompt_hit = False
            saved_prompt_gguf = ""
            ok = False
            cancelled = False
            err_msg = ""

            try:
                key, pr, prompt_hit, saved_prompt_gguf = get_or_build_prompt(
                    prompt_wav=str(msg.get("prompt_wav") or ""),
                    prompt_text=str(msg.get("prompt_text") or ""),
                    prompt_gguf=str(msg.get("prompt_gguf") or ""),
                    save_prompt_gguf=str(msg.get("save_prompt_gguf") or ""),
                )
                if tts_ctx_ref[0] is None:
                    tts_ctx_ref[0] = lib.cosyvoice_tts_context_new(ctx, pr)
                    if not tts_ctx_ref[0]:
                        raise RuntimeError("cosyvoice_tts_context_new failed")
                    current_prompt_key[0] = key
                elif current_prompt_key[0] != key:
                    lib.cosyvoice_tts_context_set_prompt(tts_ctx_ref[0], pr)
                    current_prompt_key[0] = key

                seed = msg.get("seed")
                if seed is not None:
                    lib.cosyvoice_set_sampler_seed(ctx, int(seed) & 0xFFFFFFFF)

                mode = str(msg.get("mode") or "zero_shot").strip().lower()
                instruction = str(msg.get("instruction") or "").strip()
                speed = float(msg.get("speed") or 1.0)
                text_b = text.encode("utf-8")

                @AUDIO_CALLBACK
                def on_audio(
                    data_ptr: Any,
                    n_samples: int,
                    _ud: int | None,
                    _req_id: str = req_id,
                    _t_start: float = t_start,
                ) -> bool:
                    nonlocal first_chunk_s, total_audio_s, chunks_emitted, cancelled
                    if active_cancel_flag.is_set() or stop_ev.is_set():
                        cancelled = True
                        return False
                    n = int(n_samples)
                    if n <= 0 or not data_ptr:
                        return True
                    arr = np.ctypeslib.as_array(data_ptr, shape=(n,)).copy()
                    arr = np.ascontiguousarray(arr, dtype="<f4")
                    now = time.monotonic()
                    if first_chunk_s is None:
                        first_chunk_s = now - _t_start
                    seg_dur = float(arr.size) / float(sample_rate)
                    total_audio_s += seg_dur
                    idx = chunks_emitted
                    chunks_emitted += 1
                    write_ipc_frame(
                        out_stream,
                        out_lock,
                        {
                            "type": "chunk",
                            "req_id": _req_id,
                            "chunk_idx": idx,
                            "sample_rate": sample_rate,
                            "channels": 1,
                            "frames": int(arr.size),
                            "audio_s": round(seg_dur, 4),
                            "since_req_start_s": round(now - _t_start, 4),
                        },
                        arr.tobytes(),
                    )
                    return True

                in_flight_ev.set()
                try:
                    tctx = tts_ctx_ref[0]
                    if mode == "instruct" and instruction:
                        ok = bool(
                            lib.cosyvoice_tts_instruct_stream(
                                tctx, text_b, instruction.encode("utf-8"), ctypes.c_float(speed), on_audio, None
                            )
                        )
                    elif mode == "cross_lingual":
                        ok = bool(
                            lib.cosyvoice_tts_cross_lingual_stream(
                                tctx, text_b, ctypes.c_float(speed), on_audio, None
                            )
                        )
                    else:
                        ok = bool(
                            lib.cosyvoice_tts_zero_shot_stream(
                                tctx, text_b, ctypes.c_float(speed), on_audio, None
                            )
                        )
                finally:
                    in_flight_ev.clear()

                if active_cancel_flag.is_set() or lib.cosyvoice_is_stop_requested(ctx):
                    cancelled = True
                    ok = False
                elif not ok:
                    err_msg = "cosyvoice_tts_*_stream returned false"
            except Exception as exc:
                ok = False
                err_msg = str(exc)

            t_end = time.monotonic()
            with state_lock:
                cancel_ts = active_cancel_ts.pop(req_id, None)
                cancelled_req_ids.discard(req_id)
                active_req_id[0] = ""
                active_cancel_flag.clear()
            cancel_to_ret_ms = (
                round((t_end - cancel_ts) * 1000.0, 2) if (cancelled and cancel_ts is not None) else None
            )

            write_ipc_frame(
                out_stream,
                out_lock,
                {
                    "type": "done",
                    "req_id": req_id,
                    "ok": bool(ok),
                    "cancelled": bool(cancelled),
                    "error": err_msg,
                    "first_chunk_s": round(first_chunk_s, 4) if first_chunk_s is not None else None,
                    "total_elapsed_s": round(t_end - t_start, 4),
                    "total_audio_s": round(total_audio_s, 4),
                    "cancel_to_return_ms": cancel_to_ret_ms,
                    "chunks": chunks_emitted,
                    "prompt_cache_hit": prompt_hit,
                    "saved_prompt_gguf": saved_prompt_gguf,
                    "stats": _proc_stats(lib, ctx),
                },
            )
    finally:
        if tts_ctx_ref[0]:
            lib.cosyvoice_tts_context_free(tts_ctx_ref[0])
            tts_ctx_ref[0] = None
        for p in prompt_cache.values():
            lib.cosyvoice_prompt_free(p)
        prompt_cache.clear()
        lib.cosyvoice_frontend_free(frontend)
        lib.cosyvoice_free(ctx)
        with contextlib.suppress(Exception):
            write_ipc_frame(out_stream, out_lock, {"type": "bye"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
