"""Isolated zero-port DirectML worker subprocess for MOSS-TTS-Nano (100M ONNX FP32).

Runs in a dedicated headless process with ``OPENVTS_MOSS_DML_DIR`` prepended to
``sys.path`` BEFORE importing ``onnxruntime`` so ``onnxruntime-directml`` never
collides with the host process's CPU ``onnxruntime`` wheel.

Wire protocol: length-prefixed binary anonymous-pipe frames from ``native_ipc.py``.
ZERO HTTP, ZERO sockets, ZERO listening ports, ZERO external network access.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

# MUST prepend isolated onnxruntime-directml directory before importing onnxruntime.
_dml_dir = str(os.environ.get("OPENVTS_MOSS_DML_DIR") or "").strip()
if _dml_dir:
    _dml_path = str(Path(_dml_dir).resolve())
    if _dml_path not in sys.path:
        sys.path.insert(0, _dml_path)

import numpy as np  # noqa: E402

from openvts_live.tts.moss_nano_engine import (  # noqa: E402
    MOSS_NANO_CODEC_DIRNAME,
    MOSS_NANO_DEFAULT_SEED,
    MOSS_NANO_DEFAULT_THREADS,
    MOSS_NANO_TARGET_RMS_DBFS,
    MOSS_NANO_TTS_DIRNAME,
    _build_voice_clone_rows,
    _CausalLoudnessAligner,
    _CausalSilenceCompactor,
    _CodecStreamingState,
    _compute_stream_budget,
    _estimate_expected_speech_frames,
    _extract_last_hidden,
    _make_ort_opts,
    _pcm_to_mono_f32,
    _StreamingBandlimitedResampler,
    estimate_max_new_frames,
)
from openvts_live.tts.native_ipc import read_ipc_frame, write_ipc_frame  # noqa: E402


class _DmlSessionHolder:
    """Resident MOSS-TTS-Nano DirectML hybrid session holder."""

    def __init__(self) -> None:
        self.manifest: dict[str, Any] | None = None
        self.tts_meta: dict[str, Any] | None = None
        self.codec_meta: dict[str, Any] | None = None
        self.sp: Any | None = None
        self.sessions: dict[str, Any] = {}
        self.prefill_out: list[str] = []
        self.decode_out: list[str] = []
        self.local_fixed_out: list[str] = []
        self.codec_stream: _CodecStreamingState | None = None
        self.ort_version: str = ""
        self.providers: list[str] = []
        self.actual_backend: str = ""
        self.actual_device: str = ""
        self.actual_device_name: str = ""
        self.used_cpu_fallback: bool = False
        self.warning: str = ""
        self.sample_rate: int = 48000

    def load(self, cfg: dict[str, Any]) -> dict[str, Any]:
        import onnxruntime as ort
        import sentencepiece as spm

        model_dir = Path(str(cfg["model_dir"])).expanduser().resolve()
        tts_dir = model_dir / MOSS_NANO_TTS_DIRNAME
        codec_dir = model_dir / MOSS_NANO_CODEC_DIRNAME
        threads = int(cfg.get("threads", MOSS_NANO_DEFAULT_THREADS))
        dev_id = int(cfg.get("dml_device_id", 0))
        dev_desc = str(cfg.get("dml_device_desc") or f"DXGI #{dev_id}")
        fallback_to_cpu = bool(cfg.get("fallback_to_cpu", True))

        self.ort_version = str(getattr(ort, "__version__", "") or "")
        self.providers = [str(p) for p in ort.get_available_providers()]

        manifest = json.loads((tts_dir / "browser_poc_manifest.json").read_text(encoding="utf-8"))
        tts_meta = json.loads((tts_dir / "tts_browser_onnx_meta.json").read_text(encoding="utf-8"))
        codec_meta = json.loads(
            (codec_dir / "codec_browser_onnx_meta.json").read_text(encoding="utf-8")
        )
        sp = spm.SentencePieceProcessor(model_file=str(tts_dir / "tokenizer.model"))

        has_dml = "DmlExecutionProvider" in self.providers
        if has_dml:
            lm_providers: list[Any] = [
                ("DmlExecutionProvider", {"device_id": dev_id}),
                "CPUExecutionProvider",
            ]
            lm_opts = _make_ort_opts(ort, threads, for_directml=True)
            codec_opts = _make_ort_opts(ort, threads, for_directml=False)
            backend = "directml_hybrid"
            device = f"dml:{dev_id}"
            dev_name = f"{dev_desc} (DirectML LM FP32 + Codec CPU)"
            used_fb = False
            warn = ""
        else:
            if not fallback_to_cpu:
                raise RuntimeError(
                    f"隔离 DirectML 运行时缺少 DmlExecutionProvider（实际：{self.providers}）"
                )
            lm_providers = ["CPUExecutionProvider"]
            lm_opts = _make_ort_opts(ort, threads, for_directml=False)
            codec_opts = _make_ort_opts(ort, threads, for_directml=False)
            backend = "cpu"
            device = "cpu"
            dev_name = "CPU Compatibility Fallback (ONNX Runtime FP32)"
            used_fb = True
            warn = (
                f"隔离 DirectML 组件缺少 DmlExecutionProvider（实际：{self.providers}），"
                "已回退到 CPU 兼容模式。"
            )

        try:
            sessions = {
                "prefill": ort.InferenceSession(
                    str(tts_dir / tts_meta["files"]["prefill"]),
                    lm_opts,
                    providers=lm_providers,
                ),
                "decode": ort.InferenceSession(
                    str(tts_dir / tts_meta["files"]["decode_step"]),
                    lm_opts,
                    providers=lm_providers,
                ),
                "local_fixed": ort.InferenceSession(
                    str(tts_dir / tts_meta["files"]["local_fixed_sampled_frame"]),
                    lm_opts,
                    providers=lm_providers,
                ),
                "codec_decode_step": ort.InferenceSession(
                    str(codec_dir / codec_meta["files"]["decode_step"]),
                    codec_opts,
                    providers=["CPUExecutionProvider"],
                ),
            }
        except Exception as exc:
            if backend == "directml_hybrid" and fallback_to_cpu:
                warn = (
                    f"DmlExecutionProvider 加载失败（{type(exc).__name__}: {exc}），"
                    "已回退到 CPU 兼容模式（未冒充 GPU）。"
                )
                cpu_opts = _make_ort_opts(ort, threads, for_directml=False)
                cpu_prov = ["CPUExecutionProvider"]
                backend = "cpu"
                device = "cpu"
                dev_name = "CPU Compatibility Fallback (ONNX Runtime FP32)"
                used_fb = True
                sessions = {
                    "prefill": ort.InferenceSession(
                        str(tts_dir / tts_meta["files"]["prefill"]), cpu_opts, providers=cpu_prov
                    ),
                    "decode": ort.InferenceSession(
                        str(tts_dir / tts_meta["files"]["decode_step"]),
                        cpu_opts,
                        providers=cpu_prov,
                    ),
                    "local_fixed": ort.InferenceSession(
                        str(tts_dir / tts_meta["files"]["local_fixed_sampled_frame"]),
                        cpu_opts,
                        providers=cpu_prov,
                    ),
                    "codec_decode_step": ort.InferenceSession(
                        str(codec_dir / codec_meta["files"]["decode_step"]),
                        cpu_opts,
                        providers=cpu_prov,
                    ),
                }
            else:
                raise

        if "codec_encode" in sessions:
            raise AssertionError("Live MOSS DML worker must never load codec_encode.onnx")

        self.manifest = manifest
        self.tts_meta = tts_meta
        self.codec_meta = codec_meta
        self.sp = sp
        self.sessions = sessions
        self.prefill_out = [o.name for o in sessions["prefill"].get_outputs()]
        self.decode_out = [o.name for o in sessions["decode"].get_outputs()]
        self.local_fixed_out = [o.name for o in sessions["local_fixed"].get_outputs()]
        self.codec_stream = _CodecStreamingState(codec_meta, sessions["codec_decode_step"])
        self.actual_backend = backend
        self.actual_device = device
        self.actual_device_name = dev_name
        self.used_cpu_fallback = used_fb
        self.warning = warn
        self.sample_rate = int(codec_meta["codec_config"]["sample_rate"])
        return {
            "ort_version": self.ort_version,
            "ort_file": str(getattr(ort, "__file__", "") or ""),
            "providers": self.providers,
            "backend": backend,
            "device": device,
            "device_name": dev_name,
            "used_cpu_fallback": used_fb,
            "warning": warn,
            "sample_rate": self.sample_rate,
            "lm_providers_active": [str(p) for p in sessions["prefill"].get_providers()],
            "codec_providers_active": [
                str(p) for p in sessions["codec_decode_step"].get_providers()
            ],
        }

    def run_stream(
        self,
        req: dict[str, Any],
        payload: bytes,
        cancel_event: threading.Event,
        emit: Any,
    ) -> None:
        assert self.manifest is not None
        assert self.codec_meta is not None
        assert self.codec_stream is not None
        assert self.sp is not None

        req_id = str(req.get("req_id") or "")
        text = str(req.get("text") or "")
        n_rows = int(req.get("codes_rows") or 0)
        n_cols = int(req.get("codes_cols") or 0)
        if n_rows <= 0 or n_cols <= 0:
            raise ValueError("prompt_codes shape is invalid")
        codes_arr = np.frombuffer(payload, dtype="<i4", count=n_rows * n_cols).reshape(
            n_rows, n_cols
        )
        prompt_codes = codes_arr.tolist()
        seed = int(req.get("seed", MOSS_NANO_DEFAULT_SEED))
        eff_speed = float(req.get("speed", 1.0))
        target_rms = float(req.get("target_rms_dbfs", MOSS_NANO_TARGET_RMS_DBFS))
        enable_loudness = bool(req.get("enable_loudness_align", True))
        enable_silence = bool(req.get("enable_silence_guard", True))
        max_new_frames = req.get("max_new_frames")

        cfg = self.manifest["tts_config"]
        n_vq = int(cfg["n_vq"])
        rw = n_vq + 1
        cb_sz = int(cfg["audio_codebook_sizes"][0])
        sr = self.sample_rate

        cap = int(max_new_frames) if max_new_frames is not None else estimate_max_new_frames(text)
        expected_speech_frames = _estimate_expected_speech_frames(text)
        text_ids = [int(i) for i in self.sp.encode(text, out_type=int)]
        req_ids = _build_voice_clone_rows(self.manifest, prompt_codes, text_ids)
        attn = np.ones((1, req_ids.shape[1]), dtype=np.int32)

        t_start = time.perf_counter()
        p_outs = self.sessions["prefill"].run(
            None, {"input_ids": req_ids, "attention_mask": attn}
        )
        p_named = dict(zip(self.prefill_out, p_outs, strict=True))
        global_hidden = _extract_last_hidden(p_named["global_hidden"])
        pvl = int(req_ids.shape[1])
        past = {k.replace("present_", "past_"): p_named[k] for k in self.prefill_out[1:]}

        rng = np.random.default_rng(seed)
        prev_sets: list[set[int]] = [set() for _ in range(n_vq)]
        pending: list[list[int]] = []
        emitted_samples = 0
        first_emit_perf: float | None = None
        chunk_idx = 0
        truncated = False
        warnings: list[str] = [self.warning] if self.warning else []
        silence_compactions = 0
        silence_aborts = 0
        dynamic_cap_hits = 0

        aligner = (
            _CausalLoudnessAligner(target_rms_dbfs=target_rms) if enable_loudness else None
        )
        compactor = _CausalSilenceCompactor(sample_rate=sr) if enable_silence else None
        speed_resampler = (
            _StreamingBandlimitedResampler(eff_speed) if abs(eff_speed - 1.0) > 1e-2 else None
        )
        self.codec_stream.reset()

        def _drain(force: bool, step_idx: int) -> bool:
            nonlocal emitted_samples, first_emit_perf, chunk_idx
            nonlocal silence_compactions, silence_aborts
            if not pending:
                return False
            budget = _compute_stream_budget(emitted_samples, sr, first_emit_perf)
            if not force and len(pending) < budget:
                return False
            n_take = len(pending) if force else min(len(pending), budget)
            chunk_frames = pending[:n_take]
            del pending[:n_take]
            res = self.codec_stream.run_frames(chunk_frames)
            if res is None:
                return False
            audio, alen = res
            if alen <= 0:
                return False
            mono = _pcm_to_mono_f32(audio, alen)
            should_abort = False
            if compactor is not None:
                mono, should_abort = compactor.filter_chunk(
                    mono,
                    allow_hard_abort=(step_idx >= expected_speech_frames),
                )
                if should_abort:
                    silence_aborts += 1
            if mono.size == 0:
                return should_abort
            if aligner is not None:
                mono = aligner.process(mono)
            if speed_resampler is not None:
                mono = speed_resampler.push(mono, flush=force)
                if mono.size == 0:
                    return should_abort
            now = time.perf_counter()
            if first_emit_perf is None:
                first_emit_perf = now
            emitted_samples += int(mono.size)
            pcm_bytes = np.asarray(mono, dtype="<f4").tobytes()
            emit(
                {
                    "type": "chunk",
                    "req_id": req_id,
                    "sample_rate": sr,
                    "chunk_index": chunk_idx,
                    "elapsed_sec": now - t_start,
                    "is_final": False,
                    "warnings": warnings if chunk_idx == 0 else [],
                    "backend": self.actual_backend,
                    "device": self.actual_device,
                    "device_name": self.actual_device_name,
                },
                pcm_bytes,
            )
            chunk_idx += 1
            return should_abort

        try:
            stopped_by_eos = False
            cancelled = False
            for step_idx in range(cap):
                if cancel_event.is_set():
                    cancelled = True
                    break
                mask = np.zeros((1, n_vq, cb_sz), dtype=np.int32)
                for ch, seen in enumerate(prev_sets):
                    for tid in seen:
                        if 0 <= tid < cb_sz:
                            mask[0, ch, tid] = 1
                au = np.asarray(
                    [min(0.99999994, max(0.0, float(rng.random())))], dtype=np.float32
                )
                cu = np.asarray(
                    [[min(0.99999994, max(0.0, float(rng.random()))) for _ in range(n_vq)]],
                    dtype=np.float32,
                )
                lo = self.sessions["local_fixed"].run(
                    None,
                    {
                        "global_hidden": global_hidden.astype(np.float32, copy=False),
                        "repetition_seen_mask": mask,
                        "assistant_random_u": au,
                        "audio_random_u": cu,
                    },
                )
                lnamed = dict(zip(self.local_fixed_out, lo, strict=True))
                cont = bool(int(np.asarray(lnamed["should_continue"]).reshape(-1)[0]))
                if not cont:
                    stopped_by_eos = True
                    break
                frame = [
                    int(v)
                    for v in np.asarray(lnamed["frame_token_ids"]).reshape(-1).tolist()
                ]
                for ch, tid in enumerate(frame):
                    prev_sets[ch].add(tid)

                next_row = np.full((1, 1, rw), int(cfg["audio_pad_token_id"]), dtype=np.int32)
                next_row[0, 0, 0] = int(cfg["audio_assistant_slot_token_id"])
                for i, tid in enumerate(frame):
                    next_row[0, 0, i + 1] = tid
                dfeeds = {
                    "input_ids": next_row,
                    "past_valid_lengths": np.asarray([pvl], dtype=np.int32),
                    **past,
                }
                do = self.sessions["decode"].run(None, dfeeds)
                dnamed = dict(zip(self.decode_out, do, strict=True))
                global_hidden = _extract_last_hidden(dnamed["global_hidden"])
                pvl += 1
                past = {k.replace("present_", "past_"): dnamed[k] for k in self.decode_out[1:]}

                pending.append(frame)
                should_abort = _drain(False, step_idx)
                if should_abort:
                    truncated = True
                    warnings.append("检测到异常长静音尾段，已安全收尾。")
                    stopped_by_eos = True
                    break

            if not cancelled and not stopped_by_eos:
                dynamic_cap_hits += 1
                truncated = True
            if not cancelled:
                _drain(True, cap)
            if compactor is not None and compactor.compacted_chunks > 0:
                silence_compactions = compactor.compacted_chunks
            emit(
                {
                    "type": "done",
                    "req_id": req_id,
                    "cancelled": cancelled,
                    "sample_rate": sr,
                    "chunk_index": chunk_idx,
                    "elapsed_sec": time.perf_counter() - t_start,
                    "truncated": truncated,
                    "warnings": warnings if chunk_idx == 0 else [],
                    "backend": self.actual_backend,
                    "device": self.actual_device,
                    "device_name": self.actual_device_name,
                    "silence_compactions": silence_compactions,
                    "silence_aborts": silence_aborts,
                    "dynamic_cap_hits": dynamic_cap_hits,
                },
                b"",
            )
        finally:
            with contextlib.suppress(Exception):
                self.codec_stream.reset()


def main() -> int:
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    out_lock = threading.Lock()

    def emit(header: dict[str, Any], payload: bytes = b"") -> None:
        write_ipc_frame(stdout, out_lock, header, payload)

    holder = _DmlSessionHolder()
    init_frame = read_ipc_frame(stdin)
    if init_frame is None or init_frame[0].get("cmd") != "load":
        emit({"type": "error", "error": "expected initial load command"})
        return 2
    try:
        info = holder.load(init_frame[0])
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        emit({"type": "error", "error": f"{type(exc).__name__}: {exc}"})
        return 1

    emit({"type": "ready", **info})

    active_cancel: threading.Event | None = None
    active_thread: threading.Thread | None = None
    active_req_id: str = ""
    state_lock = threading.Lock()

    while True:
        frame = read_ipc_frame(stdin)
        if frame is None:
            break
        hdr, payload = frame
        cmd = str(hdr.get("cmd") or "")
        if cmd == "shutdown":
            with state_lock:
                if active_cancel is not None:
                    active_cancel.set()
            if active_thread is not None and active_thread.is_alive():
                active_thread.join(timeout=5.0)
            break
        if cmd == "cancel":
            target_id = str(hdr.get("req_id") or "")
            with state_lock:
                if active_cancel is not None and (not target_id or target_id == active_req_id):
                    active_cancel.set()
            continue
        if cmd == "synth_stream":
            if active_thread is not None and active_thread.is_alive():
                with state_lock:
                    if active_cancel is not None:
                        active_cancel.set()
                active_thread.join(timeout=10.0)
            cancel_ev = threading.Event()
            req_id = str(hdr.get("req_id") or "")
            with state_lock:
                active_cancel = cancel_ev
                active_req_id = req_id

            def _run(r_hdr: dict[str, Any] = hdr, r_pay: bytes = payload, ce: Any = cancel_ev) -> None:
                try:
                    holder.run_stream(r_hdr, r_pay, ce, emit)
                except Exception as exc:
                    traceback.print_exc(file=sys.stderr)
                    emit(
                        {
                            "type": "error",
                            "req_id": str(r_hdr.get("req_id") or ""),
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )

            active_thread = threading.Thread(target=_run, name=f"moss-dml-{req_id[:8]}", daemon=True)
            active_thread.start()
            continue
        emit({"type": "error", "req_id": str(hdr.get("req_id") or ""), "error": f"unknown cmd: {cmd}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
