"""Stage 7 targeted regression tests for B-1, B-2, B-3, B-4, B-5, and B-7."""

from __future__ import annotations

import hashlib
import math
import zipfile
from pathlib import Path

import numpy as np
import pytest

from openvts_live.storage import indextts25_assets as idx_assets
from openvts_live.storage import moss_nano_assets as moss_assets
from openvts_live.storage.storage_migration import (
    _strip_removed_qwen_config_lines,
    _write_config_updates,
)
from openvts_live.tts.cosyvoice3_engine import _CausalStreamLoudnessAligner


def test_b5_optional_missing_sha_allowed_when_verify_false_but_mismatch_rejected(
    tmp_path: Path,
) -> None:
    payload = b"custom-internal-package-bytes"
    f = tmp_path / "pkg.bin"
    f.write_bytes(payload)
    real_sha = hashlib.sha256(payload).hexdigest()

    # Default (verify_hashes=True) + require_sha256=True + missing digest -> MUST reject.
    with pytest.raises(idx_assets.Indextts25ValidationError):
        idx_assets._verify_size_and_sha256(
            f,
            expected_size=len(payload),
            expected_sha256="",
            verify_hashes=True,
            require_sha256=True,
        )

    # Explicit verify_hashes=False + missing optional digest -> allowed (size still checked).
    sz, sha = idx_assets._verify_size_and_sha256(
        f,
        expected_size=len(payload),
        expected_sha256="",
        verify_hashes=False,
        require_sha256=True,
    )
    assert sz == len(payload)
    assert sha == real_sha

    # Even with verify_hashes=False, a PRESENT mismatched digest MUST be rejected.
    with pytest.raises(idx_assets.Indextts25ValidationError):
        idx_assets._verify_size_and_sha256(
            f,
            expected_size=len(payload),
            expected_sha256="0" * 64,
            verify_hashes=False,
            require_sha256=True,
        )

    # Even with verify_hashes=False, wrong size MUST be rejected.
    with pytest.raises(idx_assets.Indextts25ValidationError):
        idx_assets._verify_size_and_sha256(
            f,
            expected_size=len(payload) + 1,
            expected_sha256="",
            verify_hashes=False,
            require_sha256=False,
        )

    # Invalid hex format MUST be rejected even with verify_hashes=False.
    with pytest.raises(idx_assets.Indextts25ValidationError):
        idx_assets._verify_size_and_sha256(
            f,
            expected_size=len(payload),
            expected_sha256="not-a-sha",
            verify_hashes=False,
            require_sha256=False,
        )


def test_b3_strip_removed_qwen_config_keys_preserves_other_settings(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.yaml"
    original = (
        "# comment\n"
        "audio:\n"
        "  tts_tier: low\n"
        "  tts_runtime_dir: \"C:\\\\old\\\\rt\"\n"
        "  tts_qwen_venv_dir: ''\n"
        "  tts_qwen_model_mode: auto\n"
        "  tts_qwen_speaker: ''\n"
        "  tts_qwen_model_id: ''\n"
        "  tts_qwen_base_model_id: ''\n"
        "  tts_speed_multiplier: 1.1\n"
    )
    cleaned, removed = _strip_removed_qwen_config_lines(original)
    assert removed == [
        "tts_qwen_venv_dir",
        "tts_qwen_model_mode",
        "tts_qwen_speaker",
        "tts_qwen_model_id",
        "tts_qwen_base_model_id",
    ]
    assert "tts_qwen_" not in cleaned
    assert "tts_tier: low" in cleaned
    assert "tts_speed_multiplier: 1.1" in cleaned
    assert "# comment" in cleaned

    # End-to-end _write_config_updates strips tts_qwen_* and writes a backup first.
    cfg_path.write_text(original, encoding="utf-8")
    bak_dir = tmp_path / "backups"
    ok, err = _write_config_updates(
        cfg_path,
        {"tts_runtime_dir": str(tmp_path / "new_rt")},
        backup_dir=bak_dir,
    )
    assert ok is True, err
    updated = cfg_path.read_text(encoding="utf-8")
    assert "tts_qwen_" not in updated
    assert "tts_tier: low" in updated
    assert "tts_speed_multiplier: 1.1" in updated
    backups = list(bak_dir.glob("config.yaml*.bak"))
    assert len(backups) == 1
    assert "tts_qwen_venv_dir" in backups[0].read_text(encoding="utf-8")


def test_b7_cv3_stream_loudness_aligner_closes_12db_gap_without_clipping() -> None:
    sr = 24000
    t = np.arange(sr // 5, dtype=np.float32) / float(sr)
    # Simulate raw CV3 speech chunks sitting at ~-32.4 dBFS (sine amp ≈ 0.034).
    raw_chunk = (0.034 * np.sin(2.0 * math.pi * 260.0 * t)).astype(np.float32)
    raw_rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(raw_chunk * raw_chunk))))
    assert -33.5 < raw_rms_db < -31.0

    aligner = _CausalStreamLoudnessAligner(target_rms_dbfs=-20.0)
    out_chunks = [aligner.process(raw_chunk) for _ in range(8)]
    combined = np.concatenate(out_chunks)
    out_rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(combined * combined))))
    peak = float(np.max(np.abs(combined)))

    # Should land right around -20 dBFS (within ±2.5 dB) with zero clipping.
    assert -22.5 <= out_rms_db <= -17.5, f"unexpected aligned RMS: {out_rms_db:.2f} dBFS"
    assert peak <= 0.90, f"unexpected peak: {peak:.3f}"

    # Deep silence noise floor must NOT be amplified (tail settles cleanly to 1.0x).
    silent = np.full(4800, 1e-4, dtype=np.float32)
    silent_out = aligner.process(silent)
    assert float(abs(silent_out[-1])) <= float(abs(silent[-1])) * 1.01
    # Second consecutive silence chunk stays completely unamplified.
    silent_out2 = aligner.process(silent)
    assert float(np.max(np.abs(silent_out2))) <= float(np.max(np.abs(silent))) * 1.05


def test_b1_install_moss_directml_wheel_isolated_and_fail_keep_old(tmp_path: Path) -> None:
    target = tmp_path / "runtime" / "deps" / "moss_directml"
    sentinel = target / "onnxruntime" / "capi" / "DirectML.dll"
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.write_bytes(b"OLD_GOOD_DLL")
    (target / "onnxruntime" / "__init__.py").write_text("# old\n", encoding="utf-8")

    # Build a fake valid wheel zip.
    whl = tmp_path / "onnxruntime_directml-1.24.4-cp311-cp311-win_amd64.whl"
    with zipfile.ZipFile(whl, "w") as zf:
        zf.writestr("onnxruntime/__init__.py", "# new\n")
        zf.writestr("onnxruntime/capi/DirectML.dll", b"NEW_DML_DLL")
        zf.writestr("onnxruntime_directml-1.24.4.dist-info/METADATA", "Name: onnxruntime-directml\n")
    whl_bytes = whl.read_bytes()
    good_sha = hashlib.sha256(whl_bytes).hexdigest()

    # Bad SHA must reject AND preserve old installation intact.
    with pytest.raises(ValueError, match="SHA-256"):
        moss_assets.install_moss_directml_wheel(
            whl, target, expected_size=len(whl_bytes), expected_sha256="f" * 64
        )
    assert sentinel.read_bytes() == b"OLD_GOOD_DLL"

    # Good SHA installs atomically and extracts ONLY onnxruntime/ + dist-info.
    res = moss_assets.install_moss_directml_wheel(
        whl, target, expected_size=len(whl_bytes), expected_sha256=good_sha
    )
    assert res["ok"] is True
    assert sentinel.read_bytes() == b"NEW_DML_DLL"
    assert (target / "onnxruntime_directml-1.24.4.dist-info" / "METADATA").is_file()


def test_b4_ui_tier_descriptions_and_changelog_consistency() -> None:
    from openvts_live.ui.widgets.voice_install_dialog import _TIER_DESCRIPTIONS_ZH

    assert "GPT-SoVITS v2ProPlus" in _TIER_DESCRIPTIONS_ZH["low"]
    assert "SHA-256" in _TIER_DESCRIPTIONS_ZH["low"]
    assert "NOT_FULLY_CLEARED" in _TIER_DESCRIPTIONS_ZH["low"]
    assert "GPT-SoVITS v2ProPlus" in _TIER_DESCRIPTIONS_ZH["medium"]
    assert "GPU FP32" in _TIER_DESCRIPTIONS_ZH["medium"]
    assert "NOT_FULLY_CLEARED" in _TIER_DESCRIPTIONS_ZH["medium"]
    assert "校验" in _TIER_DESCRIPTIONS_ZH["medium"]
    assert "20 MB" in _TIER_DESCRIPTIONS_ZH["xhigh"]
    assert "36 MB" in _TIER_DESCRIPTIONS_ZH["xhigh"]
    assert "1 亿元人民币" in _TIER_DESCRIPTIONS_ZH["xhigh"]

    changelog = Path("packaging/windows/CHANGELOG.txt").read_text(encoding="utf-8")
    assert changelog.splitlines()[3].startswith("v0.7.8")
    assert "v0.7.7" in changelog
    assert "不再自动生成 16 kHz 派生副本" in changelog
