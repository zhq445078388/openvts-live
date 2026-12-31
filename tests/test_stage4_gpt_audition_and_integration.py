"""Stage 4 offline Qt & pytest integration tests: random audition, seed persistence,
export/import, concurrency isolation, denoise/original policy, and unified GPT routing.
"""

from __future__ import annotations

import math
import os
import types
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from openvts_live.models.assets import VoicePack, VoiceTrack, VoiceTrackSourceType
from openvts_live.models.config import AudioConfig
from openvts_live.storage.gpt_sovits_assets import (
    PINNED_V2PROPLUS_WEIGHTS,
    gpt_sovits_runtime_status,
)
from openvts_live.storage.model_downloader import get_voice_model_readiness
from openvts_live.storage.repository import AssetRepository
from openvts_live.storage.voice_env_guard import evaluate_tier_with_guard
from openvts_live.storage.voice_vectors import serialize_gpt_sovits_ge_npz
from openvts_live.tts.gpt_sovits_engine import (
    GPT_SOVITS_SAMPLE_RATE,
    GptSovitsV2ProPlusEngine,
    draw_random_gpt_seed,
    encode_pcm16_wav_bytes,
    extract_active_tracks_and_weights,
    extract_voice_gpt_audition_params,
)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _make_wav(path: Path, freq: float = 220.0, sec: float = 0.25) -> Path:
    t = np.linspace(0.0, sec, int(24000 * sec), endpoint=False, dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode_pcm16_wav_bytes(0.2 * np.sin(2.0 * math.pi * freq * t), 24000))
    return path


def _make_pack(
    tmp_path: Path, pack_id: str, *, denoise: bool = False, freq: float = 220.0
) -> VoicePack:
    w = _make_wav(tmp_path / f"{pack_id}.wav", freq=freq)
    return VoicePack(
        id=pack_id,
        name=f"Voice {pack_id}",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(w)],
                weight=1.0,
                denoise=denoise,
            )
        ],
    )


class _SeedRecordingWorker:
    def __init__(self) -> None:
        s2g = PINNED_V2PROPLUS_WEIGHTS["v2Pro/s2Gv2ProPlus.pth"][1]
        sv = PINNED_V2PROPLUS_WEIGHTS["sv/pretrained_eres2netv2w24s4ep4.ckpt"][1]
        self.ready = {
            "type": "ready",
            "actual_backend": "cpu",
            "actual_device": "cpu",
            "actual_device_name": "CPU",
            "used_cpu_fallback": False,
            "fallback_reason": "",
            "module_placement": {},
            "weight_digests": {
                "v2Pro/s2Gv2ProPlus.pth": s2g,
                "sv/pretrained_eres2netv2w24s4ep4.ckpt": sv,
            },
        }
        self._s2g = s2g
        self._sv = sv
        self._q: deque[tuple[dict[str, Any], bytes]] = deque()
        self.extract_ge_cmds: list[dict[str, Any]] = []
        self.synth_cmds: list[dict[str, Any]] = []
        self._alive = True

    def is_alive(self) -> bool:
        return self._alive

    def send_cancel(self, req_id: str) -> None:
        _ = req_id

    def send(self, header: dict[str, Any], payload: bytes = b"") -> None:
        _ = payload
        cmd = header.get("cmd")
        rid = header.get("req_id")
        if cmd == "extract_ge":
            self.extract_ge_cmds.append(dict(header))
            ge = np.linspace(0.1, 0.9, 1024, dtype=np.float32).reshape(1, 1024, 1)
            blob = serialize_gpt_sovits_ge_npz(
                ge,
                recipe_digest=str(header["recipe_digest"]),
                s2g_sha256=self._s2g,
                sv_sha256=self._sv,
            )
            self._q.append(({"type": "ge_result", "req_id": rid}, blob))
        elif cmd == "synthesize_stream":
            self.synth_cmds.append(dict(header))
            t = np.arange(1600, dtype=np.float32) / float(GPT_SOVITS_SAMPLE_RATE)
            pcm = (0.2 * np.sin(2.0 * math.pi * 240.0 * t)).astype(np.float32)
            self._q.append(
                (
                    {
                        "type": "chunk",
                        "req_id": rid,
                        "chunk_index": 0,
                        "sample_rate": GPT_SOVITS_SAMPLE_RATE,
                        "is_final": True,
                        "tokens": 5,
                    },
                    pcm.tobytes(),
                )
            )
            self._q.append(
                (
                    {
                        "type": "done",
                        "req_id": rid,
                        "cancelled": False,
                        "sample_rate": GPT_SOVITS_SAMPLE_RATE,
                    },
                    b"",
                )
            )
        elif cmd == "synthesize_anchor":
            self.synth_cmds.append(dict(header))
            t = np.arange(1600, dtype=np.float32) / float(GPT_SOVITS_SAMPLE_RATE)
            pcm = (0.2 * np.sin(2.0 * math.pi * 240.0 * t)).astype(np.float32)
            self._q.append(
                (
                    {
                        "type": "anchor_result",
                        "req_id": rid,
                        "sample_rate": GPT_SOVITS_SAMPLE_RATE,
                        "actual_backend": "cpu",
                        "actual_device": "cpu",
                    },
                    pcm.tobytes(),
                )
            )

    def read_frame(self) -> tuple[dict[str, Any], bytes] | None:
        return self._q.popleft() if self._q else None

    def close(self) -> None:
        self._alive = False

    def kill(self) -> None:
        self._alive = False


def test_draw_random_seed_and_seed_zero_extraction(tmp_path: Path) -> None:
    s1 = draw_random_gpt_seed()
    s2 = draw_random_gpt_seed(exclude=s1)
    assert 0 <= s1 <= 2_147_483_647
    assert 0 <= s2 <= 2_147_483_647
    assert s2 != s1

    vp_zero = _make_pack(tmp_path, "vp_zero").model_copy(
        update={
            "gpt_sovits_audition": {
                "seed": 0,
                "sampling_params": {
                    "top_k": 10,
                    "top_p": 0.85,
                    "temperature": 0.75,
                    "repetition_penalty": 1.35,
                    "noise_scale": 0.5,
                },
            }
        }
    )
    seed_val, params = extract_voice_gpt_audition_params(vp_zero)
    assert seed_val == 0
    assert params["top_k"] == 10
    assert params["top_p"] == 0.85
    assert params["temperature"] == 0.75

    # Legacy pack without gpt_sovits_audition returns None seed (not placeholder!)
    vp_legacy = _make_pack(tmp_path, "vp_legacy")
    leg_seed, leg_params = extract_voice_gpt_audition_params(vp_legacy)
    assert leg_seed is None
    assert leg_params["top_k"] == 15


def test_engine_uses_per_voice_seed_without_cross_voice_leak(tmp_path: Path) -> None:
    vp_a = _make_pack(tmp_path, "vp_a", freq=220.0).model_copy(
        update={
            "gpt_sovits_audition": {
                "seed": 0,
                "sampling_params": {"top_k": 8, "top_p": 0.9, "temperature": 0.8},
            }
        }
    )
    vp_b = _make_pack(tmp_path, "vp_b", freq=330.0).model_copy(
        update={
            "gpt_sovits_audition": {
                "seed": 987654,
                "sampling_params": {"top_k": 12, "top_p": 0.95, "temperature": 0.9},
            }
        }
    )
    vp_c = _make_pack(tmp_path, "vp_c", freq=440.0)  # No saved audition

    worker = _SeedRecordingWorker()
    eng = GptSovitsV2ProPlusEngine(
        runtime_dir=tmp_path / "rt",
        tier="low",
        seed=42,
        worker_factory=lambda: worker,
    )
    eng.synthesize("第一句。", voice_profile=vp_a, apply_postprocess=False)
    eng.synthesize("第二句。", voice_profile=vp_b, apply_postprocess=False)
    eng.synthesize("第三句。", voice_profile=vp_c, apply_postprocess=False)
    # Explicit per-call override (including 0) must win without mutating engine.seed
    eng.synthesize("第四句。", voice_profile=vp_b, seed=0, apply_postprocess=False)

    assert len(worker.synth_cmds) == 4
    assert worker.synth_cmds[0]["seed"] == 0
    assert worker.synth_cmds[0]["top_k"] == 8
    assert worker.synth_cmds[1]["seed"] == 987654
    assert worker.synth_cmds[1]["top_k"] == 12
    assert worker.synth_cmds[2]["seed"] == 42  # Unconfigured voice falls back to engine default
    assert worker.synth_cmds[2]["top_k"] == 15
    assert worker.synth_cmds[3]["seed"] == 0
    assert eng.seed == 42
    eng.close()


def test_audition_seed_persists_across_reload_and_portable_export_import(tmp_path: Path) -> None:
    repo1 = AssetRepository(tmp_path / "data1")
    vp = _make_pack(tmp_path, "vp_exp", denoise=False).model_copy(
        update={
            "gpt_sovits_audition": {
                "engine_family": "gpt_sovits_v2proplus",
                "seed": 0,
                "sampling_params": {
                    "top_k": 10,
                    "top_p": 0.85,
                    "temperature": 0.75,
                    "repetition_penalty": 1.35,
                    "noise_scale": 0.5,
                },
                "recipe_digest": "f" * 64,
                "ref_text": "大家好，欢迎来到今天的直播间。",
            }
        }
    )
    repo1.save_voice_pack(vp)
    reloaded = repo1.get_voice_pack("vp_exp")
    assert reloaded is not None
    assert reloaded.gpt_sovits_audition is not None
    assert reloaded.gpt_sovits_audition["seed"] == 0
    assert reloaded.gpt_sovits_audition["sampling_params"]["top_k"] == 10

    export_zip = tmp_path / "vp_exp.zip"
    repo1.export_voice_pack("vp_exp", export_zip)

    repo2 = AssetRepository(tmp_path / "data2")
    imported = repo2.import_voice_pack(export_zip, overwrite=True)
    assert imported.gpt_sovits_audition is not None
    assert imported.gpt_sovits_audition["seed"] == 0
    assert imported.gpt_sovits_audition["sampling_params"]["temperature"] == 0.75


def test_original_file_paths_policy_when_file_paths_empty(tmp_path: Path) -> None:
    orig_wav = _make_wav(tmp_path / "orig.wav")

    # denoise=False + empty file_paths + existing original -> uses original directly
    vp_nodenoise = VoicePack(
        id="vp_orig_ok",
        name="Orig OK",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[],
                original_file_paths=[str(orig_wav)],
                weight=1.0,
                denoise=False,
            )
        ],
    )
    files, weights = extract_active_tracks_and_weights(vp_nodenoise)
    assert files == [[str(orig_wav)]]
    assert weights == [1.0]

    # denoise=True + empty file_paths + existing original -> explicit actionable error
    vp_denoise_pending = VoicePack(
        id="vp_denoise_pending",
        name="Denoise Pending",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[],
                original_file_paths=[str(orig_wav)],
                weight=1.0,
                denoise=True,
            )
        ],
    )
    with pytest.raises(ValueError, match="去噪干声尚未生成"):
        extract_active_tracks_and_weights(vp_denoise_pending)


def test_unified_guard_and_readiness_use_gpt_sovits_not_moss(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    rt_dir = tmp_path / "rt"
    data_dir.mkdir(parents=True, exist_ok=True)
    rt_dir.mkdir(parents=True, exist_ok=True)
    ac = AudioConfig(tts_tier="low", tts_runtime_dir=str(rt_dir))

    ready_low, _reason_low, ev_low = evaluate_tier_with_guard(
        "low", data_dir, audio_config=ac, runtime_dir=rt_dir
    )
    assert ready_low is False
    assert ev_low["tiers"]["low"]["engine"] == "gpt_sovits_v2proplus"
    assert ev_low["tiers"]["low"]["status"] == "missing"

    ready_med, _reason_med, ev_med = evaluate_tier_with_guard(
        "medium", data_dir, audio_config=ac, runtime_dir=rt_dir
    )
    assert ready_med is False
    assert ev_med["tiers"]["medium"]["engine"] == "gpt_sovits_v2proplus"
    assert ev_med["tiers"]["medium"]["status"] == "missing"

    readiness = get_voice_model_readiness(rt_dir, tmp_path / "stt", audio_config=ac)
    assert readiness["gpt_sovits_ready"] is False
    assert readiness["tts_ready"] is False
    assert "GPT-SoVITS" in readiness["summary_zh"]


def test_offline_qt_audition_reroll_replay_history_and_stale_guard(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    from openvts_live.ui.widgets.voice_picker import VoiceMixerDialog

    app = QApplication.instance() or QApplication([])
    _ = app
    repo = AssetRepository(tmp_path / "data")
    vp = _make_pack(tmp_path, "vp_ui", denoise=False)
    repo.save_voice_pack(vp)

    dlg = VoiceMixerDialog(repo, initial_pack=vp)
    dlg._is_headless_mode = lambda: True  # type: ignore[method-assign]
    try:
        digest = dlg._current_icl_recipe_digest()
        assert digest

        # 1. First audition draws random seed (not None)
        s1, _p1 = dlg._resolve_preview_seed_for_request(force_reroll=False, recipe_digest=digest)
        assert isinstance(s1, int) and 0 <= s1 <= 2_147_483_647

        # 2. Simulate candidate 1 succeeding with seed=s1
        w1 = types.SimpleNamespace(
            icl_candidate={
                "raw_samples": np.zeros(3200, dtype=np.float32),
                "raw_sample_rate": 32000,
                "ref_text": "你好。",
                "duration_sec": 0.1,
                "stability_mode": "balanced",
                "speech_style": "normal",
                "engine_family": "gpt_sovits_v2proplus",
                "seed": s1,
                "sampling_params": {"top_k": 15, "top_p": 1.0, "temperature": 1.0},
            },
            icl_candidate_blocked_reason="",
        )
        dlg._preview_worker = w1  # type: ignore[assignment]
        dlg._preview_generation = 1
        dlg._pending_icl_recipe_digest = digest
        dlg._on_preview_finished(True, "试听完成", worker=w1, generation=1)  # type: ignore[arg-type]
        assert len(dlg._current_audition_candidates()) == 1
        sel1 = dlg._selected_audition_candidate()
        assert sel1 is not None and sel1["seed"] == s1
        assert dlg.replay_audition_btn.isEnabled() is True

        # 3. Replay does NOT change seed or add candidate
        dlg._on_replay_audition_clicked()
        assert len(dlg._current_audition_candidates()) == 1
        assert "未重抽" in dlg.preview_status_label.text()

        # 4. Reroll draws a different seed and appends candidate 2
        s2, _p2 = dlg._resolve_preview_seed_for_request(force_reroll=True, recipe_digest=digest)
        assert s2 != s1
        w2 = types.SimpleNamespace(
            icl_candidate={
                "raw_samples": np.ones(3200, dtype=np.float32) * 0.1,
                "raw_sample_rate": 32000,
                "ref_text": "你好。",
                "duration_sec": 0.1,
                "stability_mode": "balanced",
                "speech_style": "normal",
                "engine_family": "gpt_sovits_v2proplus",
                "seed": s2,
                "sampling_params": {"top_k": 10, "top_p": 0.85, "temperature": 0.75},
            },
            icl_candidate_blocked_reason="",
        )
        dlg._preview_worker = w2  # type: ignore[assignment]
        dlg._preview_generation = 2
        dlg._pending_icl_recipe_digest = digest
        dlg._on_preview_finished(True, "试听完成", worker=w2, generation=2)  # type: ignore[arg-type]
        assert len(dlg._current_audition_candidates()) == 2
        assert dlg._selected_audition_candidate()["seed"] == s2

        # 5. Late stale worker (generation=1) and failed worker MUST NOT overwrite selected cand2!
        dlg._on_preview_finished(True, "旧请求晚到", worker=w1, generation=1)  # type: ignore[arg-type]
        assert dlg._selected_audition_candidate()["seed"] == s2
        dlg._preview_generation = 3
        dlg._on_preview_finished(False, "试听失败", worker=w2, generation=3)  # type: ignore[arg-type]
        assert dlg._selected_audition_candidate()["seed"] == s2

        # 6. History combo lets user switch back to candidate 1 (seed=s1) and save it!
        dlg.audition_history_combo.setCurrentIndex(0)
        assert dlg._selected_audition_candidate()["seed"] == s1
        built = dlg._build_pack_from_state(voice_id="vp_ui", name="Voice vp_ui")
        assert built is not None
        assert built.gpt_sovits_audition is not None
        assert built.gpt_sovits_audition["seed"] == s1

        # 7. Editing recipe digest invalidates stale candidates cleanly
        dlg._pending_icl_recipe_digest = "0" * 64
        dlg._preview_generation = 4
        dlg._on_preview_finished(True, "旧配方完成", worker=w2, generation=4)  # type: ignore[arg-type]
        assert len(dlg._current_audition_candidates()) == 2  # Stale digest rejected!
    finally:
        dlg.close()


def test_real_host1_gpt_sovits_runtime_status_if_present(tmp_path: Path) -> None:
    import os

    rt_raw = os.environ.get("OPENVTS_TEST_GSV_RUNTIME_DIR", "").strip()
    weights_raw = os.environ.get("OPENVTS_TEST_GSV_WEIGHTS_DIR", "").strip()
    code_raw = os.environ.get("OPENVTS_TEST_GSV_CODE_DIR", "").strip()
    py_raw = os.environ.get("OPENVTS_TEST_GSV_PYTHON_EXE", "").strip()
    pydeps_raw = os.environ.get("OPENVTS_TEST_GSV_PYDEPS_DIR", "").strip()

    runtime_dir = Path(rt_raw) if rt_raw else (tmp_path / "tts_runtime")
    weights_dir = (
        Path(weights_raw)
        if weights_raw
        else (runtime_dir / "gpt_sovits_v2proplus" / "weights")
    )
    code_dir = (
        Path(code_raw)
        if code_raw
        else (runtime_dir / "gpt_sovits_v2proplus" / "repo")
    )
    pydeps_dir = (
        Path(pydeps_raw)
        if pydeps_raw
        else (runtime_dir / "gpt_sovits_v2proplus" / "pydeps")
    )
    python_exe = Path(py_raw) if py_raw else None

    if (
        python_exe is None
        or not python_exe.is_file()
        or not (weights_dir / "s1v3.ckpt").is_file()
        or not code_dir.is_dir()
    ):
        pytest.skip(
            "set OPENVTS_TEST_GSV_RUNTIME_DIR and OPENVTS_TEST_GSV_PYTHON_EXE "
            "to a local offline GPT-SoVITS v2ProPlus runtime for real status validation"
        )
    st = gpt_sovits_runtime_status(
        runtime_dir,
        offline_dir=weights_dir,
        code_dir=code_dir,
        python_exe=python_exe,
        pydeps_dir=pydeps_dir if pydeps_dir.is_dir() else None,
        verify_sha256=True,
        check_python_deps=True,
    )
    assert st["ready"] is True
    assert st["weights_ready"] is True
    assert st["code_ready"] is True
    assert st["python_ready"] is True
    assert st["missing_python_deps"] == []


def test_finalized_anchor_wav_matches_selected_candidate_and_survives_export_import(
    tmp_path: Path,
) -> None:
    """Verify finalized anchor WAV *audio bytes* (not just metadata) belong to selected seed=0."""
    import hashlib

    import soundfile as sf
    from PySide6.QtWidgets import QApplication

    from openvts_live.ui.widgets.voice_picker import VoiceMixerDialog

    app = QApplication.instance() or QApplication([])
    _ = app

    def _sine(freq_hz: float, sr: int = 32000, dur_s: float = 0.5) -> np.ndarray:
        t = np.arange(int(sr * dur_s), dtype=np.float32) / float(sr)
        return (0.4 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)

    wav_cand1_220 = _sine(220.0)
    wav_cand2_440 = _sine(440.0)

    src_data = tmp_path / "data_src"
    dst_data = tmp_path / "data_dst"
    repo_src = AssetRepository(src_data)
    vp = _make_pack(tmp_path, "vp_final_audio", denoise=False)
    repo_src.save_voice_pack(vp)

    dlg = VoiceMixerDialog(repo_src, initial_pack=vp)
    dlg._is_headless_mode = lambda: True  # type: ignore[method-assign]
    dlg._start_anchor_prewarm_bg = lambda _p: None  # type: ignore[method-assign]
    try:
        digest = dlg._current_icl_recipe_digest()
        assert digest

        # Candidate 1: edge-case seed=0, 220 Hz waveform
        w1 = types.SimpleNamespace(
            icl_candidate={
                "raw_samples": wav_cand1_220,
                "raw_sample_rate": 32000,
                "ref_text": "你好，这是候选一。",
                "duration_sec": 0.5,
                "stability_mode": "balanced",
                "speech_style": "normal",
                "engine_family": "gpt_sovits_v2proplus",
                "seed": 0,
                "sampling_params": {"top_k": 15, "top_p": 1.0, "temperature": 1.0},
            },
            icl_candidate_blocked_reason="",
        )
        dlg._preview_worker = w1  # type: ignore[assignment]
        dlg._preview_generation = 1
        dlg._pending_icl_recipe_digest = digest
        dlg._on_preview_finished(True, "试听完成", worker=w1, generation=1)  # type: ignore[arg-type]

        # Candidate 2: seed=777, 440 Hz waveform
        w2 = types.SimpleNamespace(
            icl_candidate={
                "raw_samples": wav_cand2_440,
                "raw_sample_rate": 32000,
                "ref_text": "你好，这是候选二。",
                "duration_sec": 0.5,
                "stability_mode": "balanced",
                "speech_style": "normal",
                "engine_family": "gpt_sovits_v2proplus",
                "seed": 777,
                "sampling_params": {"top_k": 12, "top_p": 0.9, "temperature": 0.8},
            },
            icl_candidate_blocked_reason="",
        )
        dlg._preview_worker = w2  # type: ignore[assignment]
        dlg._preview_generation = 2
        dlg._pending_icl_recipe_digest = digest
        dlg._on_preview_finished(True, "试听完成", worker=w2, generation=2)  # type: ignore[arg-type]
        assert dlg._selected_audition_candidate()["seed"] == 777

        # Late stale request & cancelled request must NOT overwrite selected cand2
        dlg._on_preview_finished(True, "旧请求晚到", worker=w1, generation=1)  # type: ignore[arg-type]
        assert dlg._selected_audition_candidate()["seed"] == 777
        dlg._preview_generation = 3
        dlg._on_preview_finished(False, "试听已取消", worker=w2, generation=3)  # type: ignore[arg-type]
        assert dlg._selected_audition_candidate()["seed"] == 777

        # History picker selects candidate 1 (seed=0, 220 Hz); replay keeps it with zero reroll
        dlg.audition_history_combo.setCurrentIndex(0)
        assert dlg._selected_audition_candidate()["seed"] == 0
        dlg._on_replay_audition_clicked()
        assert len(dlg._current_audition_candidates()) == 2
        assert "未重抽" in dlg.preview_status_label.text()

        # Finalize selected candidate 1 (seed=0)
        finalized = dlg.finalize_icl_from_candidate()
        assert finalized is not None
        assert finalized.gpt_sovits_audition is not None
        assert finalized.gpt_sovits_audition["seed"] == 0
        assert finalized.icl_anchor is not None
        assert finalized.icl_anchor["seed"] == 0
        assert finalized.icl_anchor["ref_text"] == "你好，这是候选一。"
    finally:
        dlg.close()

    # Reload via fresh AssetRepository and export/import into isolated dst_data
    repo_reload = AssetRepository(src_data)
    reloaded = repo_reload.get_voice_pack("vp_final_audio")
    assert reloaded is not None
    assert reloaded.gpt_sovits_audition["seed"] == 0
    zip_path = repo_reload.export_voice_pack("vp_final_audio", tmp_path / "vp_final.zip")
    repo_dst = AssetRepository(dst_data)
    imported = repo_dst.import_voice_pack(zip_path)
    if isinstance(imported, tuple):
        imported = imported[0]
    assert imported.gpt_sovits_audition["seed"] == 0
    assert imported.icl_anchor["seed"] == 0

    def _check_anchor_audio(repo_obj: AssetRepository, vp_obj: VoicePack) -> str:
        rel_wav = str(vp_obj.icl_anchor["rel_path"])
        wav_path = repo_obj.voice_bundle_dir(vp_obj.id) / rel_wav
        if not wav_path.is_file():
            wav_path = Path(rel_wav)
        assert wav_path.is_file(), f"anchor WAV missing: {wav_path}"
        pcm, sr = sf.read(str(wav_path), dtype="float32")
        assert sr == 24000
        # Verify waveform truly matches 220 Hz (cand1) and NOT 440 Hz (cand2)
        t24 = np.arange(pcm.size, dtype=np.float32) / float(sr)
        ref220 = np.sin(2.0 * np.pi * 220.0 * t24).astype(np.float32)
        ref440 = np.sin(2.0 * np.pi * 440.0 * t24).astype(np.float32)
        corr220 = float(np.corrcoef(pcm, ref220)[0, 1])
        corr440 = float(np.corrcoef(pcm, ref440)[0, 1])
        assert corr220 > 0.999, f"expected 220 Hz cand1 audio, got corr220={corr220}"
        assert abs(corr440) < 0.05, f"must not match 440 Hz cand2 audio, got corr440={corr440}"
        sha = hashlib.sha256(wav_path.read_bytes()).hexdigest()
        assert sha == str(vp_obj.icl_anchor["sha256"])
        return sha

    sha_reloaded = _check_anchor_audio(repo_reload, reloaded)
    sha_imported = _check_anchor_audio(repo_dst, imported)
    assert sha_reloaded == sha_imported


def test_voice_install_worker_low_medium_uses_gpt_sovits_and_stops_on_bad_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Install entrypoint routes low/medium to GPT-SoVITS SHA-256 verification (never MOSS)."""
    import threading

    from openvts_live.storage import gpt_sovits_assets, gpt_sovits_installer, moss_nano_assets
    from openvts_live.ui.widgets.voice_install_dialog import VoiceEngineInstallWorker

    install_root = tmp_path / "app"
    data_dir = install_root / "data"
    rt_dir = data_dir / "tts_runtime"
    rt_dir.mkdir(parents=True)

    # Keep this offline integration test strictly offline (never hit live network on w_miss).
    import httpx

    monkeypatch.setattr(
        gpt_sovits_installer,
        "_create_http_client",
        lambda **_kw: httpx.Client(
            transport=httpx.MockTransport(lambda req: httpx.Response(503, request=req))
        ),
    )

    # Ensure MOSS installer is NEVER called by low/medium install worker.
    # Note: _attach_guard_summary calls check_voice_environment() across all 4 tiers,
    # where high-tier OpenVoice bridge status internally checks moss_nano_runtime_status.
    monkeypatch.setattr(
        moss_nano_assets,
        "install_moss_nano_assets",
        lambda *_a, **_k: pytest.fail("low/medium must not call install_moss_nano_assets"),
    )
    gsv_calls: list[bool] = []
    real_gsv_status = gpt_sovits_assets.gpt_sovits_runtime_status

    def _spy_gsv_status(*a: Any, **kw: Any) -> dict[str, Any]:
        gsv_calls.append(bool(kw.get("verify_sha256")))
        return real_gsv_status(*a, **kw)

    monkeypatch.setattr(gpt_sovits_assets, "gpt_sovits_runtime_status", _spy_gsv_status)

    cfg = AudioConfig(tts_tier="low", tts_runtime_dir=str(rt_dir))

    # 1. Missing assets -> fails closed with actionable GPT-SoVITS diagnosis, no stamp written
    w_miss = VoiceEngineInstallWorker(
        tier="low",
        runtime_dir=str(rt_dir),
        data_root=data_dir,
        python_exe="",
        audio_config=cfg,
        cancel_event=threading.Event(),
    )
    results_miss: list[dict[str, Any]] = []
    w_miss.completed.connect(results_miss.append)
    st_miss = w_miss._check_status()
    assert st_miss["ready"] is False
    assert st_miss["engine_family"] == "gpt_sovits_v2proplus"
    assert len(gsv_calls) >= 1
    gsv_calls.clear()
    w_miss.run()
    assert True in gsv_calls  # _install_gpt_sovits enforced verify_sha256=True!
    assert len(results_miss) == 1
    assert results_miss[0]["success"] is False
    assert "许可" in results_miss[0]["message_zh"]
    assert not (
        rt_dir / "gpt_sovits_v2proplus" / ".gpt_sovits_ready.json"
    ).exists()

    # 2. Corrupt weight / bad SHA-256 -> fails closed with verify_sha256=True, no stamp written
    bad_calls: list[bool] = []

    def _bad_sha_status(_rt: Any, **kw: Any) -> dict[str, Any]:
        bad_calls.append(bool(kw.get("verify_sha256")))
        return {
            "engine_family": "gpt_sovits_v2proplus",
            "ready": False,
            "runtime_dir": str(rt_dir / "gpt_sovits_v2proplus"),
            "corrupt_files": [{"rel_path": "s1v3.ckpt", "reason": "sha256_mismatch"}],
            "reason_zh": "权重校验失败：s1v3.ckpt(sha256_mismatch)",
        }

    monkeypatch.setattr(gpt_sovits_assets, "gpt_sovits_runtime_status", _bad_sha_status)
    w_bad = VoiceEngineInstallWorker(
        tier="medium",
        runtime_dir=str(rt_dir),
        data_root=data_dir,
        python_exe="",
        audio_config=cfg,
        cancel_event=threading.Event(),
    )
    results_bad: list[dict[str, Any]] = []
    w_bad.completed.connect(results_bad.append)
    w_bad.run()
    assert bad_calls and bad_calls[0] is True  # _install_gpt_sovits enforced verify_sha256=True first!
    assert results_bad[0]["success"] is False
    assert "sha256_mismatch" in results_bad[0]["message_zh"]
    assert not (
        rt_dir / "gpt_sovits_v2proplus" / ".gpt_sovits_ready.json"
    ).exists()

    # 3. Verified assets -> writes portable .gpt_sovits_ready.json and returns success=True
    def _ok_sha_status(_rt: Any, **kw: Any) -> dict[str, Any]:
        assert kw.get("verify_sha256") is True
        return {
            "engine_family": "gpt_sovits_v2proplus",
            "ready": True,
            "weights_ready": True,
            "code_ready": True,
            "runtime_dir": str(rt_dir / "gpt_sovits_v2proplus"),
            "weight_digests": {"s1v3.ckpt": "a" * 64},
            "reason_zh": "已就绪",
        }

    monkeypatch.setattr(gpt_sovits_assets, "gpt_sovits_runtime_status", _ok_sha_status)
    w_ok = VoiceEngineInstallWorker(
        tier="low",
        runtime_dir=str(rt_dir),
        data_root=data_dir,
        python_exe="",
        audio_config=cfg,
        cancel_event=threading.Event(),
    )
    results_ok: list[dict[str, Any]] = []
    w_ok.completed.connect(results_ok.append)
    w_ok.run()
    assert results_ok[0]["success"] is True
    assert (rt_dir / "gpt_sovits_v2proplus" / ".gpt_sovits_ready.json").is_file()


@pytest.mark.parametrize("tier", ["low", "medium"])
@pytest.mark.parametrize("filled_slot", [0, 1])
def test_default_two_track_single_ref_empty_slot_low_and_medium(
    tmp_path: Path, tier: str, filled_slot: int
) -> None:
    """Default 2-track VoiceMixerDialog with only Track 1 or Track 2 filled must not fail or dilute weight."""
    from PySide6.QtWidgets import QApplication

    from openvts_live.ui.widgets.voice_picker import VoiceMixerDialog

    app = QApplication.instance() or QApplication([])
    repo = AssetRepository(base_dir=tmp_path / f"data_{tier}_{filled_slot}")
    wav = _make_wav(tmp_path / f"single_{tier}_{filled_slot}.wav", freq=220.0 + 30.0 * filled_slot)

    worker = _SeedRecordingWorker()
    engine = GptSovitsV2ProPlusEngine(
        runtime_dir=tmp_path / f"rt_{tier}_{filled_slot}",
        tier=tier,
        device="cpu" if tier == "low" else "rocm",
        gpu_backend="cpu" if tier == "low" else "rocm",
        worker_factory=lambda: worker,
    )

    dlg = VoiceMixerDialog(repo, synthesizer_provider=lambda: engine)
    try:
        # Default dialog opens with 2 empty tracks (weight 50 / 50); do NOT delete empty track or adjust weights.
        assert dlg.track_count() == 2
        assert dlg.track_percentages() == ["占 50%", "占 50%"]

        t = dlg._tracks[filled_slot]
        t.source_type = VoiceTrackSourceType.FILES
        t.file_paths = [str(wav)]
        t.original_file_paths = [str(wav)]
        t.active_paths = [str(wav)]
        t.denoise = True
        t.import_state = "ready"
        t.label = wav.name
        dlg._rebuild_track_rows()
        app.processEvents()

        expected_pcts = ["占 100%", "占 0%"] if filled_slot == 0 else ["占 0%", "占 100%"]
        assert dlg.track_percentages() == expected_pcts

        pack = dlg._build_pack_from_state(voice_id=f"vp_{tier}_{filled_slot}", name="单参考音测试")
        assert pack is not None
        assert [tr.index for tr in pack.tracks] == [0, 1]
        assert pack.tracks[filled_slot].source_type == VoiceTrackSourceType.FILES
        assert pack.tracks[filled_slot].weight == pytest.approx(1.0)
        empty_slot = 1 - filled_slot
        assert pack.tracks[empty_slot].source_type == VoiceTrackSourceType.EMPTY
        assert pack.tracks[empty_slot].weight == pytest.approx(0.0)

        files, weights = extract_active_tracks_and_weights(pack)
        assert files == [[str(wav)]]
        assert weights == [pytest.approx(1.0)]

        audio = engine.synthesize("默认双轨单参考音合成测试。", voice_profile=pack, seed=42)
        assert audio.samples.size > 0
        assert worker.extract_ge_cmds[-1]["tracks"] == [[str(wav)]]
        assert worker.extract_ge_cmds[-1]["weights"] == [pytest.approx(1.0)]
    finally:
        dlg.close()
        engine.close()


def test_empty_track_edge_cases_all_empty_mixed_zero_weight_and_missing_ref(
    tmp_path: Path,
) -> None:
    """Cover all-empty, mixed 3-track order/weights, zero-weight, and non-empty missing ref UI numbering."""
    from PySide6.QtWidgets import QApplication

    from openvts_live.ui.widgets.voice_picker import VoiceMixerDialog

    app = QApplication.instance() or QApplication([])
    repo = AssetRepository(base_dir=tmp_path / "edge_data")
    wav1 = _make_wav(tmp_path / "wav1.wav", freq=200.0)
    wav3 = _make_wav(tmp_path / "wav3.wav", freq=320.0)
    orig2 = _make_wav(tmp_path / "orig2.wav", freq=260.0)
    missing_wav = tmp_path / "does_not_exist.wav"

    # 1. All-empty tracks
    dlg_empty = VoiceMixerDialog(repo)
    try:
        assert dlg_empty._build_pack_from_state(voice_id="v_empty", name="全空") is None
    finally:
        dlg_empty.close()

    vp_all_empty = VoicePack(
        id="vp_all_empty",
        name="All Empty",
        tracks=[
            VoiceTrack(index=0, source_type=VoiceTrackSourceType.EMPTY, weight=0.5),
            VoiceTrack(index=1, source_type=VoiceTrackSourceType.EMPTY, weight=0.5),
        ],
    )
    with pytest.raises(ValueError, match="不包含任何有效音轨"):
        extract_active_tracks_and_weights(vp_all_empty)

    # 2. Mixed 3-track: Track 1 (w=30) + Track 2 EMPTY (w=50) + Track 3 (w=70)
    dlg_mix = VoiceMixerDialog(repo)
    try:
        dlg_mix._on_add_track()
        assert dlg_mix.track_count() == 3
        dlg_mix._tracks[0].source_type = VoiceTrackSourceType.FILES
        dlg_mix._tracks[0].file_paths = [str(wav1)]
        dlg_mix._tracks[0].active_paths = [str(wav1)]
        dlg_mix._tracks[0].weight = 30
        dlg_mix._tracks[0].import_state = "ready"
        # Track 1 remains EMPTY with default weight 50
        dlg_mix._tracks[2].source_type = VoiceTrackSourceType.FILES
        dlg_mix._tracks[2].file_paths = [str(wav3)]
        dlg_mix._tracks[2].active_paths = [str(wav3)]
        dlg_mix._tracks[2].weight = 70
        dlg_mix._tracks[2].import_state = "ready"
        dlg_mix._rebuild_track_rows()
        app.processEvents()

        assert dlg_mix.track_percentages() == ["占 30%", "占 0%", "占 70%"]
        pack_mix = dlg_mix._build_pack_from_state(voice_id="vp_mix", name="三轨混合")
        assert pack_mix is not None
        assert [t.index for t in pack_mix.tracks] == [0, 1, 2]
        assert [t.weight for t in pack_mix.tracks] == [
            pytest.approx(0.3),
            pytest.approx(0.0),
            pytest.approx(0.7),
        ]
        files_mix, weights_mix = extract_active_tracks_and_weights(pack_mix)
        assert files_mix == [[str(wav1)], [str(wav3)]]
        assert weights_mix == [pytest.approx(0.3), pytest.approx(0.7)]
    finally:
        dlg_mix.close()

    # 3. Zero-weight configured track + untouched EMPTY track -> all weights zero error
    dlg_zero = VoiceMixerDialog(repo)
    try:
        dlg_zero._tracks[0].source_type = VoiceTrackSourceType.FILES
        dlg_zero._tracks[0].file_paths = [str(wav1)]
        dlg_zero._tracks[0].active_paths = [str(wav1)]
        dlg_zero._tracks[0].weight = 0
        dlg_zero._tracks[0].import_state = "ready"
        dlg_zero._rebuild_track_rows()
        app.processEvents()
        pack_zero = dlg_zero._build_pack_from_state(voice_id="vp_zero", name="零权")
        assert pack_zero is not None
        assert [t.weight for t in pack_zero.tracks] == [pytest.approx(0.0), pytest.approx(0.0)]
        with pytest.raises(ValueError, match="all weights are zero"):
            extract_active_tracks_and_weights(pack_zero)
    finally:
        dlg_zero.close()

    # Zero-weight non-empty track + EMPTY track + positive-weight track -> keeps only positive track
    vp_zero_plus_active = VoicePack(
        id="vp_zero_plus_active",
        name="Zero Plus Active",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[],
                weight=0.0,
            ),
            VoiceTrack(index=1, source_type=VoiceTrackSourceType.EMPTY, weight=0.5),
            VoiceTrack(
                index=2,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(wav3)],
                weight=0.6,
            ),
        ],
    )
    f_za, w_za = extract_active_tracks_and_weights(vp_zero_plus_active)
    assert f_za == [[str(wav3)]]
    assert w_za == [pytest.approx(1.0)]

    # 4. Non-empty tracks missing files MUST fail accurately with 1-based UI track numbering
    vp_missing_track2 = VoicePack(
        id="vp_missing_t2",
        name="Missing Track 2",
        tracks=[
            VoiceTrack(index=0, source_type=VoiceTrackSourceType.EMPTY, weight=0.0),
            VoiceTrack(
                index=1,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[],
                weight=1.0,
            ),
        ],
    )
    with pytest.raises(ValueError, match=r"活跃音轨 #2（素材声音 2）缺少有效的参考音频文件"):
        extract_active_tracks_and_weights(vp_missing_track2)

    vp_missing_disk_track1 = VoicePack(
        id="vp_missing_disk_t1",
        name="Missing Disk Track 1",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(missing_wav)],
                weight=1.0,
            ),
            VoiceTrack(index=1, source_type=VoiceTrackSourceType.EMPTY, weight=0.0),
        ],
    )
    with pytest.raises(ValueError, match=r"活跃音轨 #1（素材声音 1）缺少有效的参考音频文件"):
        extract_active_tracks_and_weights(vp_missing_disk_track1)

    vp_partial_missing_track2 = VoicePack(
        id="vp_partial_missing_t2",
        name="Partial Missing Track 2",
        tracks=[
            VoiceTrack(index=0, source_type=VoiceTrackSourceType.EMPTY, weight=0.0),
            VoiceTrack(
                index=1,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(wav1), str(missing_wav)],
                weight=1.0,
            ),
        ],
    )
    with pytest.raises(ValueError, match=r"活跃音轨 #2（素材声音 2）缺少有效的参考音频文件"):
        extract_active_tracks_and_weights(vp_partial_missing_track2)

    vp_denoise_pending_track2 = VoicePack(
        id="vp_denoise_pending_t2",
        name="Denoise Pending Track 2",
        tracks=[
            VoiceTrack(index=0, source_type=VoiceTrackSourceType.EMPTY, weight=0.0),
            VoiceTrack(
                index=1,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[],
                original_file_paths=[str(orig2)],
                denoise=True,
                weight=1.0,
            ),
        ],
    )
    with pytest.raises(ValueError, match=r"活跃音轨 #2（素材声音 2）开启了降噪，但去噪干声尚未生成"):
        extract_active_tracks_and_weights(vp_denoise_pending_track2)

    vp_builtin_no_files = VoicePack(
        id="vp_builtin_no_files",
        name="Builtin Missing Files",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="preset_demo",
                file_paths=[],
                weight=1.0,
            )
        ],
    )
    with pytest.raises(ValueError, match=r"活跃音轨 #1（素材声音 1）缺少有效的参考音频文件"):
        extract_active_tracks_and_weights(vp_builtin_no_files)


@pytest.mark.parametrize("tier", ["low", "medium"])
def test_legacy_saved_pack_with_nonzero_empty_track_and_restart_reload(
    tmp_path: Path, tier: str
) -> None:
    """Legacy saved packs (EMPTY track weight=0.5) and newly saved 2-track packs survive restart."""
    from PySide6.QtWidgets import QApplication

    from openvts_live.ui.widgets.voice_picker import VoiceMixerDialog

    app = QApplication.instance() or QApplication([])
    data_dir = tmp_path / f"restart_data_{tier}"
    wav = _make_wav(tmp_path / f"legacy_{tier}.wav", freq=240.0)

    # 1. Legacy saved pack: Track 0 FILES weight=1.0, Track 1 EMPTY weight=0.5 (exact pre-fix format)
    repo1 = AssetRepository(base_dir=data_dir)
    legacy_pack = VoicePack(
        id="voice_legacy_empty_w05",
        name="旧版含空轨声线",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(wav)],
                original_file_paths=[str(wav)],
                denoise=False,
                weight=1.0,
            ),
            VoiceTrack(
                index=1,
                source_type=VoiceTrackSourceType.EMPTY,
                file_paths=[],
                weight=0.5,
            ),
        ],
    )
    repo1.save_voice_pack(legacy_pack)

    # Fresh AssetRepository simulates process restart
    repo2 = AssetRepository(base_dir=data_dir)
    reloaded_legacy = repo2.resolve_voice_pack_references(
        repo2.get_voice_pack("voice_legacy_empty_w05")
    )
    assert reloaded_legacy is not None
    assert len(reloaded_legacy.tracks) == 2
    assert reloaded_legacy.tracks[1].source_type == VoiceTrackSourceType.EMPTY
    files_leg, weights_leg = extract_active_tracks_and_weights(reloaded_legacy)
    assert len(files_leg) == 1 and Path(files_leg[0][0]).is_file()
    assert weights_leg == [pytest.approx(1.0)]

    # 2. Newly saved default 2-track pack from VoiceMixerDialog (Track 1 filled, Track 2 untouched EMPTY)
    dlg = VoiceMixerDialog(repo2)
    try:
        dlg.name_edit.setText("重启验收声线")
        dlg._tracks[0].source_type = VoiceTrackSourceType.FILES
        dlg._tracks[0].file_paths = [str(wav)]
        dlg._tracks[0].original_file_paths = [str(wav)]
        dlg._tracks[0].active_paths = [str(wav)]
        dlg._tracks[0].denoise = False
        dlg._tracks[0].import_state = "disabled"
        dlg._rebuild_track_rows()
        app.processEvents()
        built = dlg._build_pack_from_state(voice_id="voice_new_2track", name="重启验收声线")
        assert built is not None
        repo2.save_voice_pack(built)
    finally:
        dlg.close()

    # Restart #2: reload from disk, verify synthesis and reopening in VoiceMixerDialog
    repo3 = AssetRepository(base_dir=data_dir)
    reloaded_new = repo3.resolve_voice_pack_references(repo3.get_voice_pack("voice_new_2track"))
    assert reloaded_new is not None
    assert [t.index for t in reloaded_new.tracks] == [0, 1]
    assert reloaded_new.tracks[0].weight == pytest.approx(1.0)
    assert reloaded_new.tracks[1].source_type == VoiceTrackSourceType.EMPTY
    assert reloaded_new.tracks[1].weight == pytest.approx(0.0)

    worker = _SeedRecordingWorker()
    engine = GptSovitsV2ProPlusEngine(
        runtime_dir=tmp_path / f"rt_restart_{tier}",
        tier=tier,
        device="cpu" if tier == "low" else "rocm",
        gpu_backend="cpu" if tier == "low" else "rocm",
        worker_factory=lambda: worker,
    )
    try:
        out_leg = engine.synthesize("旧声线重启合成。", voice_profile=reloaded_legacy, seed=42)
        out_new = engine.synthesize("新保存双轨声线重启合成。", voice_profile=reloaded_new, seed=42)
        assert out_leg.samples.size > 0 and out_new.samples.size > 0
        assert worker.extract_ge_cmds[0]["weights"] == [pytest.approx(1.0)]
        assert worker.extract_ge_cmds[-1]["weights"] == [pytest.approx(1.0)]
    finally:
        engine.close()

    reopened = VoiceMixerDialog(repo3, initial_pack=reloaded_new)
    try:
        app.processEvents()
        assert reopened.has_unsaved_changes() is False
        assert reopened.track_count() == 2
        assert reopened.track_percentages() == ["占 100%", "占 0%"]
    finally:
        reopened.close()
