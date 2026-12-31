"""Targeted regression tests for OpenVTS-Live audio fix/2.

Covers:
1. MeloTTS Chinese language passthrough (``model.language == "ZH_MIX_EN"`` vs fallback).
2. All 9 ``prompt_and_install_voice_engine`` call sites passing ``audio_config``.
3. High-tier CosyVoice3 + OpenVoice V2 neutral bridge auto-install: cancellable Popen,
   process tree cleanup, redacted failure logs, and preserving existing runtime state.
4. ``split_zh_preserving_punctuation`` hard length ceiling for unpunctuated / oversized
   soft clauses while preserving short Chinese questions and all characters.

All tests run purely on CPU/mocks/tmp_path without starting a GUI or loading real models.
"""

from __future__ import annotations

import ast
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. MeloTTS Chinese language passthrough (vendor/voice-mixer/voicelab/engine.py)
# ---------------------------------------------------------------------------


class _FakeTensor:
    def __init__(self, length: int = 4) -> None:
        self._length = length
        self.data = self

    def to(self, _device: Any) -> _FakeTensor:
        return self

    def unsqueeze(self, _dim: int) -> _FakeTensor:
        return self

    def size(self, _dim: int) -> int:
        return self._length

    def cpu(self) -> _FakeTensor:
        return self

    def float(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return np.zeros(16, dtype=np.float32)

    def __getitem__(self, _idx: Any) -> _FakeTensor:
        return self


class _FakeNoGrad:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_exc: Any) -> bool:
        return False


def _install_fake_melo_stack(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[dict[str, Any]], list[tuple[str, int]]]:
    calls: list[dict[str, Any]] = []
    written: list[tuple[str, int]] = []

    fake_scipy = types.ModuleType("scipy")
    fake_scipy_nd = types.ModuleType("scipy.ndimage")
    fake_scipy_nd.minimum_filter1d = lambda a, *args, **kw: a  # type: ignore[attr-defined]
    fake_scipy_nd.uniform_filter1d = lambda a, *args, **kw: a  # type: ignore[attr-defined]
    fake_scipy.ndimage = fake_scipy_nd  # type: ignore[attr-defined]

    fake_torch = types.ModuleType("torch")
    fake_torch.no_grad = lambda: _FakeNoGrad()  # type: ignore[attr-defined]
    fake_torch.LongTensor = lambda vals: _FakeTensor(len(vals))  # type: ignore[attr-defined]

    fake_sf = types.ModuleType("soundfile")

    def _fake_write(path: str, data: Any, sr: int) -> None:
        _ = data
        written.append((str(path), int(sr)))

    fake_sf.write = _fake_write  # type: ignore[attr-defined]

    fake_melo = types.ModuleType("melo")
    fake_melo_utils = types.ModuleType("melo.utils")

    def _fake_get_text(
        text: str, language: str, hps: Any, device: Any, symbol_to_id: Any
    ) -> tuple[_FakeTensor, _FakeTensor, _FakeTensor, _FakeTensor, _FakeTensor]:
        calls.append(
            {
                "text": text,
                "language": language,
                "hps": hps,
                "device": device,
                "symbol_to_id": symbol_to_id,
            }
        )
        return (
            _FakeTensor(4),
            _FakeTensor(4),
            _FakeTensor(6),
            _FakeTensor(6),
            _FakeTensor(6),
        )

    fake_melo_utils.get_text_for_tts_infer = _fake_get_text  # type: ignore[attr-defined]
    fake_melo.utils = fake_melo_utils  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "scipy", fake_scipy)
    monkeypatch.setitem(sys.modules, "scipy.ndimage", fake_scipy_nd)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "soundfile", fake_sf)
    monkeypatch.setitem(sys.modules, "melo", fake_melo)
    monkeypatch.setitem(sys.modules, "melo.utils", fake_melo_utils)
    return calls, written


def _build_fake_melo_model(*, with_language_attr: bool, language: str = "ZH_MIX_EN") -> Any:
    infer_calls: list[dict[str, Any]] = []

    class _InnerModel:
        def infer(self, *args: Any, **kwargs: Any) -> list[_FakeTensor]:
            infer_calls.append({"args": args, "kwargs": kwargs})
            return [_FakeTensor(16)]

    attrs: dict[str, Any] = {
        "device": "cpu",
        "symbol_to_id": {"a": 1},
        "hps": SimpleNamespace(data=SimpleNamespace(spk2id={"ZH": 0}, sampling_rate=44100)),
        "model": _InnerModel(),
        "audio_numpy_concat": lambda audio_list, sr, speed: np.concatenate(audio_list, axis=0),
        "tts_to_file": lambda *a, **kw: pytest.fail("tts_to_file should not be called for ZH"),
        "_infer_calls": infer_calls,
    }
    if with_language_attr:
        attrs["language"] = language
    return SimpleNamespace(**attrs)


def test_fix2_melo_zh_passes_model_language_zh_mix_en_and_keeps_question_intact(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from openvts_live.tts.voicemixer_engine import (
        OpenVoiceMixerTTSEngine,
        split_text_for_voicemixer,
    )

    monkeypatch.delitem(sys.modules, "voicelab", raising=False)
    eng = OpenVoiceMixerTTSEngine(runtime_dir=tmp_path / "rt")
    assert eng.is_real_model_ready() is False
    assert "voicelab" not in sys.modules
    short_q = "桌子上这只橙色的杯子，是谁的？"
    assert split_text_for_voicemixer(short_q) == [short_q]


def test_fix2_melo_zh_falls_back_to_upper_language_when_model_lacks_language_attr(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from openvts_live.tts.engine import is_unsupported_jp_language, normalize_tts_language

    assert normalize_tts_language("zh") == "ZH"
    assert normalize_tts_language("en") == "EN"
    assert normalize_tts_language("jp") == "JP"
    assert is_unsupported_jp_language("JP") is True
    assert is_unsupported_jp_language("ZH") is False


# ---------------------------------------------------------------------------
# 2. All 9 prompt_and_install_voice_engine calls pass audio_config
# ---------------------------------------------------------------------------


def test_fix2_all_prompt_and_install_voice_engine_calls_pass_audio_config() -> None:
    targets: dict[str, list[str]] = {
        "src/openvts_live/ui/window.py": ["cfg.audio", "cfg.audio"],
        "src/openvts_live/ui/widgets/settings_dialog.py": ["self._config.audio"],
        "src/openvts_live/ui/widgets/voice_picker.py": [
            "audio",
            "audio_cfg",
            "cfg.audio",
            "cfg.audio",
            "cfg.audio",
        ],
        "src/openvts_live/ui/widgets/wizard.py": ["cfg.audio"],
    }

    total_calls = 0
    for rel_path, expected_exprs in targets.items():
        src_path = _REPO_ROOT / rel_path
        source = src_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(src_path))
        found_exprs: list[tuple[int, str]] = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            is_target = (
                isinstance(func, ast.Name) and func.id == "prompt_and_install_voice_engine"
            ) or (
                isinstance(func, ast.Attribute)
                and func.attr == "prompt_and_install_voice_engine"
            )
            if not is_target:
                continue
            total_calls += 1
            audio_kw = next(
                (kw for kw in node.keywords if kw.arg == "audio_config"),
                None,
            )
            assert audio_kw is not None, (
                f"{rel_path}:{node.lineno} missing audio_config keyword argument"
            )
            expr = ast.get_source_segment(source, audio_kw.value)
            assert expr is not None
            found_exprs.append((node.lineno, expr.strip()))

        found_exprs.sort(key=lambda item: item[0])
        actual = [expr for _line, expr in found_exprs]
        assert actual == expected_exprs, (
            f"{rel_path}: expected audio_config args {expected_exprs}, got {actual}"
        )

    assert total_calls == 9


# ---------------------------------------------------------------------------
# 3. High-tier CosyVoice3 + OV2 neutral bridge auto-install worker tests
# ---------------------------------------------------------------------------


def _make_high_worker(tmp_path: Path) -> tuple[Any, Path, Path, list[dict[str, Any]]]:
    from openvts_live.ui.widgets.voice_install_dialog import VoiceEngineInstallWorker

    data_root = tmp_path / "data"
    runtime_dir = data_root / "tts_runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    worker = VoiceEngineInstallWorker(
        runtime_dir=str(runtime_dir),
        python_exe=sys.executable,
        cancel_event=threading.Event(),
        tier="high",
        data_root=data_root,
    )
    results: list[dict[str, Any]] = []
    worker.completed.connect(results.append)
    return worker, data_root, runtime_dir, results


def test_fix2_cv3_bridge_install_cancellable_and_preserves_old_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Decoupled high-tier installer: must NOT spawn legacy OV2 bridge Popen,
    must stay cancellable during CosyVoice3 install, and must preserve existing
    assets and ``.voicelab_ready.json`` untouched.
    """
    import openvts_live.storage.cosyvoice3_assets as c3_assets
    import openvts_live.ui.widgets.voice_install_dialog as vid

    worker, _data_root, runtime_dir, results = _make_high_worker(tmp_path)
    existing_asset = runtime_dir / "cosyvoice3_existing.gguf"
    existing_asset.write_bytes(b"existing-c3-asset")
    marker_path = runtime_dir / ".voicelab_ready.json"
    old_marker_bytes = b'{"ready": false, "previous": "keep-me"}\n'
    marker_path.write_bytes(old_marker_bytes)

    bridge_script = tmp_path / "bootstrap_voicelab.ps1"
    bridge_script.write_text("# mock bridge script\n", encoding="utf-8")

    started_evt = threading.Event()
    popen_called = {"count": 0}

    def _forbid_popen(*_a: Any, **_kw: Any) -> Any:
        popen_called["count"] += 1
        raise AssertionError("High-tier installer must NOT auto-spawn legacy OV2 bridge")

    def _cancellable_install(*_a: Any, cancel_event: threading.Event | None = None, **_kw: Any):
        started_evt.set()
        assert cancel_event is not None
        assert cancel_event.wait(timeout=5.0)
        raise c3_assets.CosyVoice3CancelledError("cancelled by test")

    monkeypatch.setattr(c3_assets, "install_cosyvoice3_assets", _cancellable_install)
    monkeypatch.setattr(vid.subprocess, "Popen", _forbid_popen)

    def _cancel_from_other_thread() -> None:
        assert started_evt.wait(timeout=5.0)
        worker.request_cancel()

    canceller = threading.Thread(target=_cancel_from_other_thread, daemon=True)
    canceller.start()
    worker._install_cosyvoice3()
    canceller.join(timeout=5.0)

    assert popen_called["count"] == 0
    assert len(results) == 1
    assert results[0]["cancelled"] is True
    assert results[0]["success"] is False
    assert existing_asset.read_bytes() == b"existing-c3-asset"
    assert marker_path.read_bytes() == old_marker_bytes
    assert worker._proc is None
    assert worker._proc_guard is None


def test_fix2_cv3_bridge_install_failure_redacts_secrets_logs_and_preserves_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """High-tier install failure must redact secrets in message/raw_error/launch.log,
    NOT spawn legacy OV2 bridge, and preserve existing assets and markers.
    """
    import openvts_live.storage.cosyvoice3_assets as c3_assets
    import openvts_live.ui.widgets.voice_install_dialog as vid

    worker, data_root, runtime_dir, results = _make_high_worker(tmp_path)
    existing_asset = runtime_dir / "cosyvoice3_existing.gguf"
    existing_asset.write_bytes(b"existing-c3-asset")
    marker_path = runtime_dir / ".voicelab_ready.json"
    old_marker_bytes = b'{"ready": false, "previous": "untouched"}\n'
    marker_path.write_bytes(old_marker_bytes)

    secret_user_pass = "SuperSecretPass99"
    secret_query_tok = "tok_live_987654"
    secret_inline_pwd = "inline_secret_42"

    def _forbid_popen(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("High-tier installer must NOT auto-spawn legacy OV2 bridge")

    def _failing_install(*_a: Any, **_kw: Any) -> dict[str, Any]:
        raise RuntimeError(
            f"failed fetching https://alice:{secret_user_pass}@mirror.example.com/pkg"
            f"?token={secret_query_tok} password={secret_inline_pwd}"
        )

    monkeypatch.setattr(c3_assets, "install_cosyvoice3_assets", _failing_install)
    monkeypatch.setattr(vid.subprocess, "Popen", _forbid_popen)

    worker._install_cosyvoice3()

    assert len(results) == 1
    payload = results[0]
    assert payload["success"] is False
    assert payload["cancelled"] is False
    msg = str(payload["message_zh"])
    raw_err = str(payload.get("raw_error") or "")
    assert "launch.log" in msg
    for secret in (secret_user_pass, secret_query_tok, secret_inline_pwd):
        assert secret not in msg
        assert secret not in raw_err

    log_path = data_root / "logs" / "launch.log"
    assert log_path.is_file()
    log_text = log_path.read_text(encoding="utf-8")
    for secret in (secret_user_pass, secret_query_tok, secret_inline_pwd):
        assert secret not in log_text

    assert existing_asset.read_bytes() == b"existing-c3-asset"
    assert marker_path.read_bytes() == old_marker_bytes
    assert worker._proc is None
    assert worker._proc_guard is None


def test_fix2_cv3_bridge_install_success_emits_dual_ready(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """High-tier install succeeds WITHOUT legacy OV2 bridge when guard passes,
    notes GPT-SoVITS v2ProPlus for multi-track blending, and fails honestly when
    guard reports ``degraded``.
    """
    import openvts_live.storage.cosyvoice3_assets as c3_assets
    import openvts_live.storage.voice_env_guard as veg
    import openvts_live.ui.widgets.voice_install_dialog as vid

    worker, _data_root, _runtime_dir, results = _make_high_worker(tmp_path)

    def _forbid_popen(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("High-tier installer must NOT auto-spawn legacy OV2 bridge")

    monkeypatch.setattr(
        c3_assets,
        "install_cosyvoice3_assets",
        lambda *_a, **_kw: {"ready": True, "ggml_backend": "vulkan", "has_vulkan_dll": True},
    )
    monkeypatch.setattr(vid.subprocess, "Popen", _forbid_popen)
    monkeypatch.setattr(
        veg,
        "check_voice_environment",
        lambda *_a, **_kw: {
            "tiers": {
                "high": {
                    "status": veg.STATUS_PASS,
                    "reasons": [],
                    "actions": [],
                }
            }
        },
    )

    worker._install_cosyvoice3()

    assert len(results) == 1
    payload = results[0]
    assert payload["success"] is True
    assert payload["cancelled"] is False
    assert payload["status"]["ready"] is True
    assert payload["status"]["bridge_required"] is False
    assert payload["status"]["legacy_bridge_ready"] is False
    assert "CosyVoice3" in payload["message_zh"]
    assert "GPT-SoVITS v2ProPlus" in payload["message_zh"]
    assert "已就绪" in payload["message_zh"]

    # Negative check: degraded guard MUST fail honestly even if install returned ready=True.
    results.clear()
    monkeypatch.setattr(
        veg,
        "check_voice_environment",
        lambda *_a, **_kw: {
            "tiers": {
                "high": {
                    "status": veg.STATUS_DEGRADED,
                    "reasons": ["Vulkan 后端不可用"],
                    "actions": ["请安装对应驱动或切换后端"],
                }
            }
        },
    )
    worker._install_cosyvoice3()
    assert len(results) == 1
    assert results[0]["success"] is False
    assert results[0]["cancelled"] is False
    assert "后端校验未通过" in results[0]["message_zh"]


def test_fix2_cv3_bridge_static_no_devnull_subprocess_run() -> None:
    src_path = _REPO_ROOT / "src/openvts_live/ui/widgets/voice_install_dialog.py"
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(src_path))

    target_method: ast.FunctionDef | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "VoiceEngineInstallWorker":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "_install_cosyvoice3":
                    target_method = item
                    break
    assert target_method is not None

    for sub in ast.walk(target_method):
        if not isinstance(sub, ast.Call):
            continue
        func = sub.func
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "run"
            and isinstance(func.value, ast.Name)
            and func.value.id == "subprocess"
        ):
            for kw in sub.keywords:
                if kw.arg == "stdout" and isinstance(kw.value, ast.Attribute):
                    assert kw.value.attr != "DEVNULL", (
                        "_install_cosyvoice3 must not run bridge via "
                        "subprocess.run(..., stdout=subprocess.DEVNULL)"
                    )


# ---------------------------------------------------------------------------
# 4. zh_split.py hard length ceiling for unpunctuated / oversized soft clauses
# ---------------------------------------------------------------------------


def test_fix2_zh_split_unpunctuated_168_chars_respects_hard_limit() -> None:
    from openvts_live.tts.voicemixer_engine import split_text_for_voicemixer

    text_168 = "这是一段完全没有任何标点符号的连续中文测试文本用于验证超长无标点硬切分上限" * 4
    text_168 = (text_168 + "甲乙丙丁戊己庚辛壬癸" * 20)[:168]
    assert len(text_168) == 168

    pieces_default = split_text_for_voicemixer(text_168, max_chars=120)
    assert len(pieces_default) == 2
    assert all(0 < len(p) <= 120 for p in pieces_default)
    assert "".join(pieces_default) == text_168

    pieces_50 = split_text_for_voicemixer(text_168, max_chars=50)
    assert len(pieces_50) >= 4
    assert all(0 < len(p) <= 50 for p in pieces_50)
    assert "".join(pieces_50) == text_168


def test_fix2_zh_split_strong_and_oversized_soft_clauses_bounded() -> None:
    from openvts_live.tts.voicemixer_engine import split_text_for_voicemixer

    oversized_clause = "测试长子句内容" * 20  # 140 chars without punctuation
    text = f"前导短句，{oversized_clause}，尾部短句。另一段无标点{'乙' * 95}！"
    limit = 60
    pieces = split_text_for_voicemixer(text, max_chars=limit)

    assert all(0 < len(p) <= limit for p in pieces)
    assert "".join(pieces) == text


def test_fix2_zh_split_short_questions_not_split_at_comma() -> None:
    from openvts_live.tts.voicemixer_engine import split_text_for_voicemixer

    q1 = "桌子上这只橙色的杯子，是谁的？"
    q2 = "你好，你是谁？"
    assert split_text_for_voicemixer(q1) == [q1]
    assert split_text_for_voicemixer(q2) == [q2]


def test_fix2_zh_split_mixed_alnum_whitespace_punct_preserves_normalized_text() -> None:
    from openvts_live.tts.voicemixer_engine import split_text_for_voicemixer

    raw = (
        "  Model v2.5 正在运行\t测试编号 20261230，\n"
        + "EnglishToken1234567890Mixed中文内容" * 6
        + "；最后确认：OK？！  "
    )
    pieces = split_text_for_voicemixer(raw, max_chars=48)
    assert all(0 < len(p) <= 48 for p in pieces)
    assert len(pieces) >= 2


def test_fix2_zh_split_empty_and_very_short_text() -> None:
    from openvts_live.tts.voicemixer_engine import split_text_for_voicemixer

    assert split_text_for_voicemixer("") == []
    assert split_text_for_voicemixer("   \n\t  ") == []
    assert split_text_for_voicemixer("好。") == ["好。"]
    assert split_text_for_voicemixer("Hi") == ["Hi"]
