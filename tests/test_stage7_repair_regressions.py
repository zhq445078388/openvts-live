"""Stage 7 repair regressions covering independent review items 1–7."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtWidgets import QApplication

from openvts_live.models.assets import VoicePack, VoiceTrack, VoiceTrackSourceType
from openvts_live.models.config import AudioConfig
from openvts_live.storage.gpt_sovits_assets import (
    DEFAULT_GPT_SOVITS_FILES,
    gpt_sovits_runtime_status,
    probe_gpt_sovits_python_runtime,
    write_gpt_sovits_ready_stamp,
)
from openvts_live.storage.indextts25_assets import INDEXTTS25_TESTED_BOUNDARIES_ZH
from openvts_live.storage.repository import AssetRepository
from openvts_live.tts.factory import create_tts_engine
from openvts_live.ui.widgets.voice_install_dialog import VoiceEngineInstallWorker
from openvts_live.ui.widgets.voice_picker import (
    VoiceMixerDialog,
    _build_preview_engine_cache_key,
)
from openvts_live.ui.window import OpenVTSMainWindow

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _make_ref_wav(path: Path, freq: float = 220.0, sec: float = 0.25) -> Path:
    t = np.arange(int(24000 * sec), dtype=np.float32) / 24000.0
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), (0.25 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32), 24000)
    return path


def _sine32(freq: float, sec: float = 0.5) -> np.ndarray:
    t = np.arange(int(32000 * sec), dtype=np.float32) / 32000.0
    return (0.35 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def _create_fake_gpt_layout(root: Path) -> tuple[Path, Path]:
    wdir = root / "weights"
    cdir = root / "repo"
    for spec in DEFAULT_GPT_SOVITS_FILES:
        p = wdir / spec.rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 16)
    from openvts_live.storage.gpt_sovits_assets import REQUIRED_LEAN_CODE_FILES

    for rel in REQUIRED_LEAN_CODE_FILES:
        p = cdir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# stub\n", encoding="utf-8")
    return wdir, cdir


def test_item1_and_4_only_gpt_finalizes_and_ordinary_save_keeps_anchor_pair(
    tmp_path: Path,
) -> None:
    """Item 1/4: non-GPT candidate rejected; finalize A then reroll B + ordinary Save keeps A."""
    _app()
    ref_wav = _make_ref_wav(tmp_path / "ref_orig.wav")
    orig_sha = hashlib.sha256(ref_wav.read_bytes()).hexdigest()
    repo_src = AssetRepository(tmp_path / "data_src")
    vp = VoicePack(
        id="vp_s7",
        name="S7 Voice",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(ref_wav)],
                weight=1.0,
                denoise=False,
            )
        ],
    )
    repo_src.save_voice_pack(vp)

    dlg = VoiceMixerDialog(repo_src, initial_pack=vp)
    dlg._is_headless_mode = lambda: True  # type: ignore[method-assign]
    dlg._start_anchor_prewarm_bg = lambda _p: None  # type: ignore[method-assign]
    try:
        dig = dlg._current_icl_recipe_digest()
        # Non-GPT candidate (e.g. cosyvoice3_gguf) MUST be ignored & blocked!
        w_cv3 = types.SimpleNamespace(
            icl_candidate={
                "raw_samples": _sine32(330.0),
                "raw_sample_rate": 32000,
                "ref_text": "非GPT",
                "duration_sec": 0.5,
                "stability_mode": "balanced",
                "engine_family": "cosyvoice3_gguf",
                "seed": 11,
                "sampling_params": {"top_k": 15, "top_p": 1.0, "temperature": 1.0},
            },
            icl_candidate_blocked_reason="",
        )
        dlg._preview_worker = w_cv3  # type: ignore[assignment]
        dlg._preview_generation = 1
        dlg._pending_icl_recipe_digest = dig
        dlg._on_preview_finished(True, "ok", worker=w_cv3, generation=1)  # type: ignore[arg-type]
        assert dlg._selected_audition_candidate() is None
        assert dlg.finalize_icl_from_candidate() is None

        # Candidate A (seed=0, 220 Hz) -> finalize!
        w_a = types.SimpleNamespace(
            icl_candidate={
                "raw_samples": _sine32(220.0),
                "raw_sample_rate": 32000,
                "ref_text": "候选A",
                "duration_sec": 0.5,
                "stability_mode": "balanced",
                "speech_style": "normal",
                "engine_family": "gpt_sovits_v2proplus",
                "seed": 0,
                "sampling_params": {"top_k": 15, "top_p": 1.0, "temperature": 1.0},
            },
            icl_candidate_blocked_reason="",
        )
        dlg._preview_worker = w_a  # type: ignore[assignment]
        dlg._preview_generation = 2
        dlg._pending_icl_recipe_digest = dig
        dlg._on_preview_finished(True, "ok", worker=w_a, generation=2)  # type: ignore[arg-type]
        fin = dlg.finalize_icl_from_candidate()
        assert fin is not None and fin.icl_anchor is not None
        assert fin.icl_anchor["seed"] == 0
        assert fin.gpt_sovits_audition is not None
        assert fin.gpt_sovits_audition["seed"] == 0
        anchor_sha_a = fin.icl_anchor["sha256"]

        # Reroll candidate B (seed=777, 440 Hz), do NOT finalize, then ordinary Save!
        w_b = types.SimpleNamespace(
            icl_candidate={
                "raw_samples": _sine32(440.0),
                "raw_sample_rate": 32000,
                "ref_text": "候选B",
                "duration_sec": 0.5,
                "stability_mode": "balanced",
                "speech_style": "normal",
                "engine_family": "gpt_sovits_v2proplus",
                "seed": 777,
                "sampling_params": {"top_k": 9, "top_p": 0.8, "temperature": 0.7},
            },
            icl_candidate_blocked_reason="",
        )
        dlg._preview_worker = w_b  # type: ignore[assignment]
        dlg._preview_generation = 3
        dlg._pending_icl_recipe_digest = dig
        dlg._on_preview_finished(True, "ok", worker=w_b, generation=3)  # type: ignore[arg-type]

        # Ordinary save must NOT pair B's seed=777 with A's anchor WAV!
        saved_pack = dlg._build_pack_from_state(voice_id=fin.id, name="Renamed Voice")
        assert saved_pack is not None
        assert saved_pack.icl_anchor is not None
        assert saved_pack.icl_anchor["seed"] == 0
        assert saved_pack.icl_anchor["sha256"] == anchor_sha_a
        assert saved_pack.gpt_sovits_audition is not None
        assert saved_pack.gpt_sovits_audition["seed"] == 0
        assert saved_pack.gpt_sovits_audition["ref_text"] == "候选A"
        assert saved_pack.gpt_sovits_audition["sampling_params"]["top_k"] == 15

        # Late/cancelled/failed callback must NOT overwrite selected state
        dlg._on_preview_finished(True, "late", worker=w_a, generation=2)  # type: ignore[arg-type]
        dlg._preview_generation = 4
        dlg._on_preview_finished(False, "cancelled", worker=w_b, generation=4)  # type: ignore[arg-type]
        built_after = dlg._build_pack_from_state(voice_id=fin.id, name="Renamed Voice")
        assert built_after is not None and built_after.gpt_sovits_audition["seed"] == 0

        # Persist, reload, export/import -> seed=0 and original ref untouched
        repo_src.save_voice_pack(saved_pack)
    finally:
        dlg.close()

    reloaded = AssetRepository(tmp_path / "data_src").get_voice_pack("vp_s7")
    assert reloaded is not None and reloaded.gpt_sovits_audition["seed"] == 0
    assert reloaded.icl_anchor["seed"] == 0
    assert hashlib.sha256(ref_wav.read_bytes()).hexdigest() == orig_sha

    zip_p = AssetRepository(tmp_path / "data_src").export_voice_pack("vp_s7", tmp_path / "vp.zip")
    repo_dst = AssetRepository(tmp_path / "data_dst")
    imp_raw = repo_dst.import_voice_pack(zip_p)
    imp = imp_raw[0] if isinstance(imp_raw, tuple) else imp_raw
    assert imp.gpt_sovits_audition["seed"] == 0
    assert imp.icl_anchor["sha256"] == anchor_sha_a


def test_item2_python_without_torch_fails_and_stamp_does_not_fabricate_commit(
    tmp_path: Path,
) -> None:
    """Item 2: valid Python lacking torch is NOT ready; ready stamp never hardcodes code_commit."""
    _app()
    probe = probe_gpt_sovits_python_runtime(sys.executable)
    assert probe["python_exists"] is True
    assert probe["python_ready"] is False
    assert "torch" in probe["missing_python_deps"]

    wdir, cdir = _create_fake_gpt_layout(tmp_path / "iso")
    rt_dir = tmp_path / "rt"
    rt_dir.mkdir()
    stamp = write_gpt_sovits_ready_stamp(rt_dir / "gpt_sovits_v2proplus", digests={})
    stamp_obj = json.loads(stamp.read_text(encoding="utf-8"))
    assert stamp_obj["code_commit"] == ""

    # With check_python_deps=True, bare Python without torch fails closed and invalidates stamp.
    st = gpt_sovits_runtime_status(
        rt_dir,
        offline_dir=wdir,
        code_dir=cdir,
        python_exe=sys.executable,
        verify_sha256=False,
        check_python_deps=True,
    )
    assert st["python_ready"] is False
    assert "torch" in st["missing_python_deps"]
    assert st["ready"] is False
    assert st["ready_stamp_valid"] is False
    assert st["digests_verified"] is False

    # Install worker enforces check_python_deps=True and refuses to write stamp on missing torch.
    cfg = AudioConfig(
        tts_tier="low",
        tts_runtime_dir=str(rt_dir),
        tts_gpt_sovits_offline_dir=str(wdir),
        tts_gpt_sovits_code_dir=str(cdir),
        tts_gpt_sovits_python_exe=sys.executable,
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
    worker.completed.connect(results.append)
    worker.run()
    assert results and results[0]["success"] is False
    assert "torch" in results[0]["message_zh"] or "依赖" in results[0]["message_zh"]


def test_item3_window_passes_gpt_ge_hooks_in_all_three_sites() -> None:
    """Item 3: all 3 create_tts_engine calls in window.py pass gpt_ge_resolver/gpt_ge_saver."""
    src_path = Path(__file__).resolve().parents[1] / "src/openvts_live/ui/window.py"
    text = src_path.read_text(encoding="utf-8")
    assert text.count("create_tts_engine(") == 3
    assert text.count("gpt_ge_resolver=gpt_ge_resolver") == 3
    assert text.count("gpt_ge_saver=gpt_ge_saver") == 3


def test_item6_global_seed_zero_vs_42_distinct_in_preview_and_window_keys() -> None:
    """Item 6: global tts_gpt_sovits_seed=0 must NOT collapse to 42."""
    c0 = AudioConfig(tts_tier="low", tts_gpt_sovits_seed=0)
    c42 = AudioConfig(tts_tier="low", tts_gpt_sovits_seed=42)
    k0 = _build_preview_engine_cache_key(audio_config=c0, models_dir="./rt", speed_multiplier=1.0)
    k42 = _build_preview_engine_cache_key(audio_config=c42, models_dir="./rt", speed_multiplier=1.0)
    s0 = OpenVTSMainWindow._build_tts_engine_signature(c0)
    s42 = OpenVTSMainWindow._build_tts_engine_signature(c42)
    assert k0 != k42
    assert s0 != s42


def test_item5_high_and_xhigh_missing_resources_raise_explicit_error(tmp_path: Path) -> None:
    """Item 5: missing high/xhigh with unavailable fallback must NOT silently yield 0 chunks."""
    try:
        from tests._voice_private_python import make_gpu_hardware_report
    except ImportError:
        from _voice_private_python import make_gpu_hardware_report

    gpu_hw = make_gpu_hardware_report()
    empty = tmp_path / "empty_rt"
    empty.mkdir()
    e_hi = create_tts_engine(
        AudioConfig(tts_tier="high", tts_runtime_dir=str(empty)),
        hardware_report=gpu_hw,
    )
    e_xh = create_tts_engine(
        AudioConfig(tts_tier="xhigh", tts_runtime_dir=str(empty)),
        hardware_report=gpu_hw,
    )
    try:
        with pytest.raises(RuntimeError, match="CosyVoice3.*备用引擎"):
            list(e_hi.synthesize_stream("测试"))
        with pytest.raises(RuntimeError, match="IndexTTS 2.5.*备用引擎"):
            list(e_xh.synthesize_stream("测试"))
    finally:
        e_hi.close()
        e_xh.close()


def test_item5_fallback_synthesize_does_not_claim_success_when_empty(tmp_path: Path) -> None:
    try:
        from tests._voice_private_python import make_gpu_hardware_report
    except ImportError:
        from _voice_private_python import make_gpu_hardware_report

    gpu_hw = make_gpu_hardware_report()
    empty = tmp_path / "empty_rt"
    empty.mkdir()
    e_hi = create_tts_engine(
        AudioConfig(tts_tier="high", tts_runtime_dir=str(empty)),
        hardware_report=gpu_hw,
    )
    e_xh = create_tts_engine(
        AudioConfig(tts_tier="xhigh", tts_runtime_dir=str(empty)),
        hardware_report=gpu_hw,
    )
    try:
        res_hi = e_hi._fallback_synthesize(
            "测试", voice_profile=None, voice_id=None, speed=1.0, pitch_shift=0.0, emotion=None
        )
        assert res_hi.samples.size == 0
        assert "未能生成任何音频" in res_hi.synthesis_mode_detail
        assert "已回退到" not in res_hi.synthesis_mode_detail

        res_xh = e_xh._fallback_synthesize(
            "测试", voice_profile=None, voice_id=None, speed=1.0, pitch_shift=0.0, emotion=None
        )
        assert res_xh.samples.size == 0
        assert "未能生成任何音频" in res_xh.synthesis_mode_detail
        assert "已回退到" not in res_xh.synthesis_mode_detail
    finally:
        e_hi.close()
        e_xh.close()


def test_item7_indextts25_ref_text_boundary_documented_and_not_spoken() -> None:
    """Item 7: IndexTTS 2.5 boundary documents no ref_text option and never speaks prompt_text."""
    assert any("ref_text" in s and "CamPPlus" in s for s in INDEXTTS25_TESTED_BOUNDARIES_ZH)
    from openvts_live.tts.indextts25_engine import Indextts25TTSEngine

    captured: list[dict[str, Any]] = []

    class _FakeWorker:
        def __init__(self) -> None:
            self._frames: list[tuple[dict[str, Any], bytes]] = []

        def is_alive(self) -> bool:
            return True

        def stderr_tail(self) -> str:
            return ""

        def send_cancel(self, req_id: str) -> None:
            _ = req_id

        def send(self, hdr: dict[str, Any], payload: bytes = b"") -> None:
            _ = payload
            captured.append(dict(hdr))
            rid = hdr.get("req_id")
            pcm = np.zeros(1600, dtype=np.float32)
            self._frames = [
                ({"type": "chunk", "req_id": rid, "sample_rate": 22050}, pcm.tobytes()),
                ({"type": "done", "req_id": rid}, b""),
            ]

        def read_frame(self) -> tuple[dict[str, Any], bytes] | None:
            return self._frames.pop(0) if self._frames else None

        def close(self) -> None:
            pass

    eng = Indextts25TTSEngine(runtime_dir=".")
    fake_ref = Path(__file__)
    with (
        patch.object(eng, "is_real_model_ready", return_value=True),
        patch.object(eng, "_ensure_native_worker", return_value=_FakeWorker()),
        patch.object(eng, "_prepare_reference_wav", return_value=(fake_ref, "anchor", False, ())),
    ):
        list(
            eng.synthesize_stream(
                "正式播报正文。",
                prompt_text="不要拼进正文的配文",
            )
        )
    assert captured
    for cmd in captured:
        blob = json.dumps(cmd, ensure_ascii=False)
        assert "不要拼进正文的配文" not in blob
        assert "prompt_text" not in cmd
        assert "ref_text" not in cmd
        assert "reference_text" not in cmd
        opts = cmd.get("options") or {}
        assert "prompt_text" not in opts
        assert "ref_text" not in opts
        assert "reference_text" not in opts


def test_r2_item2_all_entrypoints_reject_stale_stamp_and_bare_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 2 Item 2: stale stamp, pydeps switch, and bare Python fail across all entrypoints."""
    from openvts_live.cli import _probe_audio_and_tts
    from openvts_live.storage.gpt_sovits_assets import GPT_SOVITS_READY_STAMP_NAME

    try:
        from tests._voice_private_python import (
            install_fake_gpu_torch_for_host,
            install_valid_private_python,
        )
    except ImportError:
        from _voice_private_python import (
            install_fake_gpu_torch_for_host,
            install_valid_private_python,
        )

    _app()
    monkeypatch.delenv("OPENVTS_APP_ROOT", raising=False)
    rt = tmp_path / "rt"
    rt.mkdir()
    wdir, cdir = _create_fake_gpt_layout(tmp_path / "iso")
    # Also ensure size checks pass by mocking verify_gpt_sovits_weights cleanly
    from openvts_live.storage.gpt_sovits_assets import PINNED_V2PROPLUS_WEIGHTS

    pinned_digests = {rel: sha for rel, (_sz, sha) in PINNED_V2PROPLUS_WEIGHTS.items()}
    with patch(
        "openvts_live.storage.gpt_sovits_assets.verify_gpt_sovits_weights",
        return_value={
            "ok": True,
            "weights_dir": str(wdir),
            "missing": [],
            "corrupt": [],
            "verified": {},
            "digests": pinned_digests,
        },
    ):
        # 1. Stale stamp bound to a different python_exe / pydeps_dir -> ready=False even with
        # check_python_deps=False!
        write_gpt_sovits_ready_stamp(
            rt / "gpt_sovits_v2proplus",
            digests=pinned_digests,
            python_exe=str(tmp_path / "other_python.exe"),
            pydeps_dir=str(tmp_path / "old_deps"),
            code_dir=str(cdir),
        )
        st_stale = gpt_sovits_runtime_status(
            rt,
            offline_dir=wdir,
            code_dir=cdir,
            python_exe=sys.executable,
            verify_sha256=False,
            check_python_deps=False,
        )
        assert st_stale["ready_stamp_valid"] is False
        assert st_stale["ready"] is False

        # 2. CLI probe & VoiceEngineInstallWorker._check_status both fail on bare Python (no torch)
        cfg_bare = AudioConfig(
            tts_tier="low",
            tts_runtime_dir=str(rt),
            tts_gpt_sovits_offline_dir=str(wdir),
            tts_gpt_sovits_code_dir=str(cdir),
            tts_gpt_sovits_python_exe=sys.executable,
        )
        _a, tts_info = _probe_audio_and_tts(str(rt), audio_cfg=cfg_bare)
        assert tts_info["gpt_sovits_ready"] is False
        assert tts_info["ready"] is False

        worker = VoiceEngineInstallWorker(
            tier="low",
            runtime_dir=str(rt),
            data_root=str(tmp_path),
            python_exe="",
            audio_config=cfg_bare,
            cancel_event=threading.Event(),
        )
        assert worker._check_status()["ready"] is False

        # 3. Failed install worker unlinks stale ready stamp instead of leaving it behind
        res: list[dict[str, Any]] = []
        worker.completed.connect(res.append)
        worker.run()
        assert res and res[0]["success"] is False
        assert not (rt / "gpt_sovits_v2proplus" / GPT_SOVITS_READY_STAMP_NAME).exists()

        # 4. Complete private Python layout succeeds and message must NOT claim source SHA-256
        ok_install = tmp_path / "ok_install"
        ok_data = ok_install / "data"
        ok_rt = ok_data / "tts_runtime"
        ok_rt.mkdir(parents=True, exist_ok=True)
        ok_py = install_valid_private_python(ok_install)
        install_fake_gpu_torch_for_host(ok_install)
        ok_wdir, ok_cdir = _create_fake_gpt_layout(ok_data / "iso")
        cfg_ok = AudioConfig(
            tts_tier="low",
            tts_runtime_dir=str(ok_rt),
            tts_gpt_sovits_offline_dir=str(ok_wdir),
            tts_gpt_sovits_code_dir=str(ok_cdir),
            tts_gpt_sovits_python_exe=str(ok_py),
        )
        with patch(
            "openvts_live.storage.gpt_sovits_assets.probe_gpt_sovits_python_runtime",
            return_value={
                "python_exists": True,
                "python_ready": True,
                "missing_python_deps": [],
                "python_error": "",
            },
        ):
            res_ok: list[dict[str, Any]] = []
            w_ok = VoiceEngineInstallWorker(
                tier="low",
                runtime_dir=str(ok_rt),
                data_root=str(ok_data),
                python_exe="",
                audio_config=cfg_ok,
                cancel_event=threading.Event(),
            )
            w_ok.completed.connect(res_ok.append)
            w_ok.run()
            assert res_ok and res_ok[0]["success"] is True
            assert (res_ok[0].get("status") or {}).get("guard", {}).get("status") == "pass"
            assert "源码 SHA-256" not in res_ok[0]["message_zh"]
            assert "必需文件" in res_ok[0]["message_zh"]


def test_r2_item4_weight_edit_keeps_finalized_anchor_custom_sampling_and_refinalize_updates(
    tmp_path: Path,
) -> None:
    """Round 2 Item 4: changing track weights + ordinary Save preserves A's custom sampling."""
    _app()
    ref_a = _make_ref_wav(tmp_path / "a.wav", freq=220.0)
    ref_b = _make_ref_wav(tmp_path / "b.wav", freq=330.0)
    repo_src = AssetRepository(tmp_path / "data_src")
    vp = VoicePack(
        id="vp_r2_i4",
        name="R2 I4",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(ref_a)],
                weight=0.5,
                denoise=False,
            ),
            VoiceTrack(
                index=1,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(ref_b)],
                weight=0.5,
                denoise=False,
            ),
        ],
    )
    repo_src.save_voice_pack(vp)
    custom_a = {
        "top_k": 7,
        "top_p": 0.72,
        "temperature": 0.65,
        "repetition_penalty": 1.15,
        "noise_scale": 0.35,
    }
    custom_b = {
        "top_k": 11,
        "top_p": 0.85,
        "temperature": 0.9,
        "repetition_penalty": 1.25,
        "noise_scale": 0.45,
    }

    dlg = VoiceMixerDialog(repo_src, initial_pack=vp)
    dlg._is_headless_mode = lambda: True  # type: ignore[method-assign]
    dlg._start_anchor_prewarm_bg = lambda _p: None  # type: ignore[method-assign]
    try:
        dig1 = dlg._current_icl_recipe_digest()
        w_a = types.SimpleNamespace(
            icl_candidate={
                "raw_samples": _sine32(220.0),
                "raw_sample_rate": 32000,
                "ref_text": "非默认A",
                "duration_sec": 0.5,
                "stability_mode": "balanced",
                "speech_style": "normal",
                "engine_family": "gpt_sovits_v2proplus",
                "seed": 17,
                "sampling_params": custom_a,
            },
            icl_candidate_blocked_reason="",
        )
        dlg._preview_worker = w_a  # type: ignore[assignment]
        dlg._preview_generation = 1
        dlg._pending_icl_recipe_digest = dig1
        dlg._on_preview_finished(True, "ok", worker=w_a, generation=1)  # type: ignore[arg-type]
        fin_a = dlg.finalize_icl_from_candidate()
        assert fin_a is not None and fin_a.icl_anchor is not None
        sha_a = fin_a.icl_anchor["sha256"]

        # Edit track weights so recipe digest changes, keep anchor A, ordinary Save!
        dlg._tracks[0].weight = 80
        dlg._tracks[1].weight = 20
        dig2 = dlg._current_icl_recipe_digest()
        assert dig2 != dig1
        ordinary = dlg._build_pack_from_state(voice_id=fin_a.id, name="Edited Weights")
        assert ordinary is not None
        assert ordinary.icl_anchor is not None and ordinary.icl_anchor["sha256"] == sha_a
        assert ordinary.gpt_sovits_audition is not None
        assert ordinary.gpt_sovits_audition["seed"] == 17
        assert ordinary.gpt_sovits_audition["ref_text"] == "非默认A"
        assert ordinary.gpt_sovits_audition["sampling_params"] == custom_a
        assert ordinary.gpt_sovits_audition["recipe_digest"] == dig1
        repo_src.save_voice_pack(ordinary)

        # Reroll B under new weights WITHOUT finalizing -> ordinary Save still keeps A!
        w_b = types.SimpleNamespace(
            icl_candidate={
                "raw_samples": _sine32(440.0),
                "raw_sample_rate": 32000,
                "ref_text": "新候选B",
                "duration_sec": 0.5,
                "stability_mode": "balanced",
                "speech_style": "normal",
                "engine_family": "gpt_sovits_v2proplus",
                "seed": 99,
                "sampling_params": custom_b,
            },
            icl_candidate_blocked_reason="",
        )
        dlg._preview_worker = w_b  # type: ignore[assignment]
        dlg._preview_generation = 2
        dlg._pending_icl_recipe_digest = dig2
        dlg._on_preview_finished(True, "ok", worker=w_b, generation=2)  # type: ignore[arg-type]
        ordinary_b = dlg._build_pack_from_state(voice_id=fin_a.id, name="Still A")
        assert ordinary_b is not None and ordinary_b.gpt_sovits_audition["seed"] == 17
        assert ordinary_b.gpt_sovits_audition["sampling_params"] == custom_a

        # Reload + export/import preserves A's custom sampling intact
        zip_p = repo_src.export_voice_pack(fin_a.id, tmp_path / "a.zip")
        repo_dst = AssetRepository(tmp_path / "data_dst")
        imp_raw = repo_dst.import_voice_pack(zip_p)
        imp = imp_raw[0] if isinstance(imp_raw, tuple) else imp_raw
        assert imp.gpt_sovits_audition["seed"] == 17
        assert imp.gpt_sovits_audition["sampling_params"] == custom_a

        # Now explicitly finalize B -> atomically updates both anchor & audition to B!
        fin_b = dlg.finalize_icl_from_candidate()
        assert fin_b is not None and fin_b.icl_anchor is not None
        assert fin_b.icl_anchor["seed"] == 99
        assert fin_b.icl_anchor["sha256"] != sha_a
        assert fin_b.gpt_sovits_audition is not None
        assert fin_b.gpt_sovits_audition["seed"] == 99
        assert fin_b.gpt_sovits_audition["ref_text"] == "新候选B"
        assert fin_b.gpt_sovits_audition["sampling_params"] == custom_b
    finally:
        dlg.close()


def test_r2_item5_cv3_stream_error_paths_explicit_honest_and_no_replay(tmp_path: Path) -> None:
    """Round 2 Item 5: CV3 pre-chunk error raises if fallback empty; honest warning if audio."""
    from openvts_live.tts.cosyvoice3_engine import CosyVoice3TTSEngine
    from openvts_live.tts.engine import SynthesizedAudio

    empty = tmp_path / "empty_cv3"
    empty.mkdir()
    cv3 = CosyVoice3TTSEngine(runtime_dir=str(empty), device="cpu")
    try:
        # 1. Pre-first-chunk error + empty fallback -> raises RuntimeError, no false success
        with (
            patch.object(cv3, "is_real_model_ready", return_value=True),
            patch.object(cv3, "_ensure_native_worker", side_effect=RuntimeError("boom-pre")),
            pytest.raises(RuntimeError, match="boom-pre.*未能生成任何音频"),
        ):
            list(cv3.synthesize_stream("测试"))

        # 2. Pre-first-chunk error + working fallback -> yields audio + honest warning
        fb_audio = SynthesizedAudio(
            samples=np.full(800, 0.1, dtype=np.float32),
            sample_rate=24000,
            duration_sec=800 / 24000.0,
            voice_id="v1",
            text="测试",
            engine_name="openvoice-v2",
            blend_applied=False,
            blend_fallback_reason="boom-pre2",
            synthesis_mode_detail="fallback",
            warnings=(),
        )
        with (
            patch.object(cv3, "is_real_model_ready", return_value=True),
            patch.object(cv3, "_ensure_native_worker", side_effect=RuntimeError("boom-pre2")),
            patch.object(cv3, "_fallback_synthesize", return_value=fb_audio),
        ):
            chunks = list(cv3.synthesize_stream("测试"))
        assert len(chunks) == 1
        assert chunks[0].samples.size == 800
        assert any("已回退到已就绪备用引擎" in w for w in chunks[0].warnings)

        # 3. Cancelled during error -> returns cleanly without fallback or exception
        with (
            patch.object(cv3, "is_real_model_ready", return_value=True),
            patch.object(cv3, "_ensure_native_worker", side_effect=RuntimeError("cancel-race")),
            patch.object(cv3, "_fallback_synthesize") as mock_fb,
        ):
            chunks_c = list(cv3.synthesize_stream("测试", cancel_check=lambda: True))
        assert chunks_c == []
        mock_fb.assert_not_called()

        # 4. Post-first-chunk error -> aborts with original error, zero fallback replay
        class _DropAfterOne:
            def __init__(self) -> None:
                self._sent = False

            def is_alive(self) -> bool:
                return True

            def stderr_tail(self) -> str:
                return ""

            def send(self, _hdr: dict[str, Any], _payload: bytes = b"") -> None:
                pass

            def send_cancel(self, _rid: str) -> None:
                pass

            def read_frame(self) -> tuple[dict[str, Any], bytes] | None:
                if not self._sent:
                    self._sent = True
                    return (
                        {"type": "chunk", "req_id": "r1", "sample_rate": 24000},
                        np.full(1200, 0.1, dtype=np.float32).tobytes(),
                    )
                raise RuntimeError("mid-stream-boom")

        with (
            patch.object(cv3, "is_real_model_ready", return_value=True),
            patch.object(cv3, "_ensure_native_worker", return_value=_DropAfterOne()),
            patch.object(cv3, "_next_req_id", return_value="r1"),
            patch.object(
                cv3,
                "_try_resolve_native_prompt",
                return_value=(str(empty / "p.gguf"), "k1", "d1", True),
            ),
            patch.object(cv3, "_fallback_synthesize") as mock_fb2,
        ):
            got = []
            with pytest.raises(RuntimeError, match="mid-stream-boom"):
                for ch in cv3.synthesize_stream("测试"):
                    got.append(ch)
        assert len(got) == 1
        mock_fb2.assert_not_called()
    finally:
        cv3.close()


def test_r3_item1_valid_a_to_valid_b_succeeds_first_pass_and_updates_stamp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Round 3 Item 1: valid A -> valid B updates stamp on FIRST strict verify; fast rejects."""
    import venv

    from openvts_live.storage.gpt_sovits_assets import (
        REQUIRED_GPT_SOVITS_PYTHON_MODULES,
        read_gpt_sovits_ready_stamp,
    )

    _app()
    install_root = tmp_path / "app"
    data_root = install_root / "data"
    rt = data_root / "tts_runtime"
    rt.mkdir(parents=True)
    # Build a real app-private Python positive case inside install_root/runtime/python
    try:
        from tests._voice_private_python import (
            install_fake_gpu_torch_for_host,
            install_valid_private_python,
            patch_gpu_hardware,
        )
    except ImportError:
        from _voice_private_python import (
            install_fake_gpu_torch_for_host,
            install_valid_private_python,
            patch_gpu_hardware,
        )
    patch_gpu_hardware(monkeypatch, vendor="AMD")
    install_valid_private_python(install_root)
    install_fake_gpu_torch_for_host(install_root)

    wdir, cdir = _create_fake_gpt_layout(tmp_path / "iso")

    # Create two distinct disposable venvs A and B, each with all required modules
    def _make_full_venv(name: str) -> Path:
        vdir = tmp_path / name
        venv.EnvBuilder(system_site_packages=False, symlinks=False, with_pip=False).create(vdir)
        sp = vdir / "Lib" / "site-packages"
        if not sp.is_dir():
            sp = next((vdir / "lib").glob("python*/site-packages"))
        for mod in REQUIRED_GPT_SOVITS_PYTHON_MODULES:
            d = sp / mod
            d.mkdir(exist_ok=True)
            (d / "__init__.py").write_text("", encoding="utf-8")
        exe = vdir / "Scripts" / "python.exe"
        return exe if exe.is_file() else vdir / "bin" / "python"

    py_a = _make_full_venv("venv_a")
    py_b = _make_full_venv("venv_b")

    from openvts_live.storage.gpt_sovits_assets import PINNED_V2PROPLUS_WEIGHTS

    pinned_digests = {rel: sha for rel, (_sz, sha) in PINNED_V2PROPLUS_WEIGHTS.items()}
    with patch(
        "openvts_live.storage.gpt_sovits_assets.verify_gpt_sovits_weights",
        return_value={
            "ok": True,
            "weights_dir": str(wdir),
            "missing": [],
            "corrupt": [],
            "verified": {},
            "digests": pinned_digests,
        },
    ):
        cfg_a = AudioConfig(
            tts_tier="low",
            tts_runtime_dir=str(rt),
            tts_gpt_sovits_offline_dir=str(wdir),
            tts_gpt_sovits_code_dir=str(cdir),
            tts_gpt_sovits_python_exe=str(py_a),
        )
        w_a = VoiceEngineInstallWorker(
            tier="low",
            runtime_dir=str(rt),
            data_root=str(data_root),
            python_exe="",
            audio_config=cfg_a,
            cancel_event=threading.Event(),
        )
        res_a: list[dict[str, Any]] = []
        w_a.completed.connect(res_a.append)
        w_a.run()
        assert res_a[0]["success"] is True

        # Switch to valid B -> fast probe MUST still reject old A stamp!
        cfg_b = cfg_a.model_copy(
            update={"tts_tier": "medium", "tts_gpt_sovits_python_exe": str(py_b)}
        )
        fast_b = gpt_sovits_runtime_status(
            rt,
            offline_dir=wdir,
            code_dir=cdir,
            python_exe=py_b,
            verify_sha256=False,
            check_python_deps=True,
        )
        assert fast_b["ready_stamp_valid"] is False
        assert fast_b["ready"] is False

        # Strict install worker on B MUST succeed on the FIRST pass and rewrite stamp for B!
        w_b = VoiceEngineInstallWorker(
            tier="medium",
            runtime_dir=str(rt),
            data_root=str(data_root),
            python_exe="",
            audio_config=cfg_b,
            cancel_event=threading.Event(),
        )
        res_b: list[dict[str, Any]] = []
        w_b.completed.connect(res_b.append)
        w_b.run()
        assert res_b[0]["success"] is True
        stamp = read_gpt_sovits_ready_stamp(rt / "gpt_sovits_v2proplus")
        assert stamp is not None
        assert os.path.normcase(os.path.abspath(stamp["python_exe"])) == os.path.normcase(
            os.path.abspath(str(py_b))
        )
        # Subsequent fast probe on B is now cleanly ready=True with valid stamp!
        fast_b_after = gpt_sovits_runtime_status(
            rt,
            offline_dir=wdir,
            code_dir=cdir,
            python_exe=py_b,
            verify_sha256=False,
            check_python_deps=True,
        )
        assert fast_b_after["ready_stamp_valid"] is True
        assert fast_b_after["ready"] is True


def test_r3_item2_same_exe_site_packages_inplace_add_remove_invalidates_cache(
    tmp_path: Path,
) -> None:
    """Round 3 Item 2: in-place add & remove in site-packages invalidates both cache dirs."""
    import shutil
    import venv

    from openvts_live.storage.gpt_sovits_assets import REQUIRED_GPT_SOVITS_PYTHON_MODULES

    vdir = tmp_path / "iso_venv"
    venv.EnvBuilder(system_site_packages=False, symlinks=False, with_pip=False).create(vdir)
    vpy = vdir / "Scripts" / "python.exe"
    if not vpy.is_file():
        vpy = vdir / "bin" / "python"
    sp = vdir / "Lib" / "site-packages"
    if not sp.is_dir():
        sp = next((vdir / "lib").glob("python*/site-packages"))

    # 1. Initial bare venv -> False (negative cache populated)
    p1 = probe_gpt_sovits_python_runtime(vpy, use_cache=True)
    assert p1["python_ready"] is False
    assert "torch" in p1["missing_python_deps"]

    # 2. In-place add all required packages (same python.exe, no pydeps) -> True immediately!
    for mod in REQUIRED_GPT_SOVITS_PYTHON_MODULES:
        d = sp / mod
        d.mkdir(exist_ok=True)
        (d / "__init__.py").write_text("", encoding="utf-8")
    p2 = probe_gpt_sovits_python_runtime(vpy, use_cache=True)
    assert p2["python_ready"] is True
    assert p2["missing_python_deps"] == []

    # 3. Repeated call with unchanged site-packages hits cache (does NOT spawn subprocess)
    with patch("subprocess.run", side_effect=AssertionError("should hit cache")):
        p2_cached = probe_gpt_sovits_python_runtime(vpy, use_cache=True)
    assert p2_cached["python_ready"] is True

    # 4. In-place remove torch (same python.exe, no pydeps) -> False immediately!
    shutil.rmtree(sp / "torch")
    p3 = probe_gpt_sovits_python_runtime(vpy, use_cache=True)
    assert p3["python_ready"] is False
    assert "torch" in p3["missing_python_deps"]
