"""CI-safe tests for Wave 1 Route B: Voice Library & Mixer UX (P2-8, P2-7, B1-22).

All tests run offscreen with zero GPU and zero ``torch``.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication, QDialog

from openvts_live.models.assets import VoiceGender, VoicePack, VoiceTrack, VoiceTrackSourceType
from openvts_live.models.config import AppConfig
from openvts_live.storage.builtins import ensure_builtin_assets
from openvts_live.storage.repository import AssetRepository
from openvts_live.storage.voicemixer_catalog import (
    BUILTIN_VOICE_PACKS,
    DEFAULT_FEMALE_VOICE_ID,
    DEFAULT_MALE_VOICE_ID,
    VOICEMIXER_PRESETS,
)
from openvts_live.tts.engine import ENGINE_NAME_FALLBACK, SynthesizedAudio
from openvts_live.ui.widgets import voice_picker as vp_mod
from openvts_live.ui.widgets.voice_picker import (
    TrackVoicePickerDialog,
    VoiceMixerDialog,
    VoicePickerWidget,
    invalidate_cached_preview_engine,
)


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _make_repo(tmp_path: Path) -> AssetRepository:
    repo = AssetRepository(base_dir=tmp_path / "data")
    ensure_builtin_assets(repo)
    cfg = AppConfig()
    cfg.audio.tts_runtime_dir = str(tmp_path / "tts_runtime")
    repo.save_config(cfg)
    return repo


class _FakeSynthEngine:
    def __init__(
        self,
        detail: str = "OpenVoice V2, CPU, 2-track",
        *,
        ready: bool = True,
        engine_name: str = "openvoice-v2-melo",
        fail_exc: Exception | None = None,
    ) -> None:
        self.detail = detail
        self.ready = ready
        self.engine_name = engine_name
        self.fail_exc = fail_exc
        self.synth_calls: list[dict[str, Any]] = []
        self.closed = False

    def is_real_model_ready(self) -> bool:
        return self.ready

    def synthesize(self, text: str, **kwargs: Any) -> SynthesizedAudio:
        self.synth_calls.append({"text": text, **kwargs})
        if self.fail_exc is not None:
            raise self.fail_exc
        return SynthesizedAudio(
            samples=np.zeros(1102, dtype=np.float32),
            sample_rate=22050,
            duration_sec=0.05,
            voice_id="v_fake",
            text=text,
            engine_name=self.engine_name,
            synthesis_mode_detail=self.detail,
        )

    def close(self) -> None:
        self.closed = True


class _SyncFakePreviewWorker(QObject):
    """Lightweight synchronous fake of ``_VoicePreviewWorker`` for deterministic UI tests."""

    finished_preview = Signal(bool, str)
    status_changed = Signal(str)
    install_needed = Signal(str, str)
    finished = Signal()

    def __init__(self, pack: VoicePack, **kwargs: Any) -> None:
        super().__init__()
        self.pack = pack
        self.kwargs = kwargs
        self._running = False
        self.stop_called = False
        self.started = False

    def start(self) -> None:
        self.started = True
        self._running = True

    def isRunning(self) -> bool:  # noqa: N802
        return self._running

    def request_stop(self) -> None:
        self.stop_called = True
        self._running = False

    def wait(self, _timeout_ms: int = -1) -> bool:
        return not self._running

    def finish(self, ok: bool, message: str) -> None:
        self._running = False
        self.finished_preview.emit(ok, message)
        self.finished.emit()


@pytest.fixture(autouse=True)
def _clean_preview_cache():
    invalidate_cached_preview_engine()
    yield
    invalidate_cached_preview_engine()


def test_catalog_strips_melotts_jargon_and_preserves_builtin_ids() -> None:
    assert len(VOICEMIXER_PRESETS) == 6
    preset_ids = {p.id for p in VOICEMIXER_PRESETS}
    assert "melo_zh_ZH" in preset_ids
    assert "melo_en_EN-US" in preset_ids
    assert "melo_jp_JP" not in preset_ids
    assert DEFAULT_FEMALE_VOICE_ID == "builtin_female"
    assert DEFAULT_MALE_VOICE_ID == "builtin_male"
    assert {p.id for p in BUILTIN_VOICE_PACKS} == {"builtin_female", "builtin_male"}

    for preset in VOICEMIXER_PRESETS:
        assert "melotts" not in preset.description.lower()
        assert "melotts" not in preset.preview_text.lower()
    for pack in BUILTIN_VOICE_PACKS:
        assert "melotts" not in pack.description.lower()
        assert "openvoice" not in pack.description.lower()


def test_voice_picker_inline_preview_and_edit_buttons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app()
    repo = _make_repo(tmp_path)
    created_workers: list[_SyncFakePreviewWorker] = []

    def _fake_worker(pack: VoicePack, **kwargs: Any) -> _SyncFakePreviewWorker:
        w = _SyncFakePreviewWorker(pack, **kwargs)
        created_workers.append(w)
        return w

    monkeypatch.setattr(vp_mod, "_VoicePreviewWorker", _fake_worker)

    injected = _FakeSynthEngine(detail="injected-live")
    picker = VoicePickerWidget(repo)
    try:
        picker.set_synthesizer_provider(lambda: injected)

        # Inline preview runs with injected provider and splits status detail into tooltip
        picker.preview_btn.click()
        assert len(created_workers) == 1
        assert created_workers[0].kwargs["shared_engine"] is injected
        assert created_workers[0].pack.id == DEFAULT_FEMALE_VOICE_ID
        assert picker.preview_btn.text() == "停止试听"

        created_workers[0].finish(True, "试听完成（OpenVoice CPU · 1 轨）")
        assert picker.preview_btn.text() == "试听"
        assert picker.preview_status_label.text() == "试听完成"
        assert picker.preview_status_label.toolTip() == "OpenVoice CPU · 1 轨"

        # Clicking preview while active cancels cleanly; changing voice stops active worker
        picker.preview_btn.click()
        assert len(created_workers) == 2
        picker.select_voice(DEFAULT_MALE_VOICE_ID)
        assert created_workers[1].stop_called is True
        assert picker.preview_btn.text() == "试听"

        # Editing a built-in pack opens copy-to-edit flow and does NOT mutate built-in
        original_builtin = repo.get_voice_pack(DEFAULT_MALE_VOICE_ID)
        assert original_builtin is not None
        opened_dialogs: list[dict[str, Any]] = []

        class _FakeMixerDialog:
            def __init__(self, _repo: Any, _parent: Any, **kwargs: Any) -> None:
                self.kwargs = kwargs
                self.title = ""
                pack_arg = kwargs["initial_pack"]
                assert pack_arg.is_builtin is False
                assert pack_arg.id != DEFAULT_MALE_VOICE_ID
                self.saved_pack = pack_arg.model_copy(update={"name": "日语女声 自定义"})
                opened_dialogs.append({"kwargs": kwargs, "self": self})

            def setWindowTitle(self, title: str) -> None:  # noqa: N802
                self.title = title

            def exec(self) -> int:
                _repo_save = repo
                _repo_save.save_voice_pack(self.saved_pack)
                return QDialog.DialogCode.Accepted

        monkeypatch.setattr(vp_mod, "VoiceMixerDialog", _FakeMixerDialog)
        picker.edit_btn.click()
        assert len(opened_dialogs) == 1
        assert opened_dialogs[0]["kwargs"]["synthesizer_provider"]() is injected
        assert "副本" in opened_dialogs[0]["self"].title
        assert repo.get_voice_pack(DEFAULT_MALE_VOICE_ID) == original_builtin
        assert picker.selected_voice_id() == opened_dialogs[0]["self"].saved_pack.id

        # Editing a custom pack passes that exact pack in place
        custom_id = picker.selected_voice_id()
        opened_dialogs.clear()

        class _FakeCustomMixerDialog:
            def __init__(self, _repo: Any, _parent: Any, **kwargs: Any) -> None:
                self.kwargs = kwargs
                self.title = ""
                self.saved_pack = kwargs["initial_pack"]
                opened_dialogs.append({"kwargs": kwargs, "self": self})

            def setWindowTitle(self, title: str) -> None:  # noqa: N802
                self.title = title

            def exec(self) -> int:
                return QDialog.DialogCode.Accepted

        monkeypatch.setattr(vp_mod, "VoiceMixerDialog", _FakeCustomMixerDialog)
        picker.edit_btn.click()
        assert len(opened_dialogs) == 1
        assert opened_dialogs[0]["kwargs"]["initial_pack"].id == custom_id
        assert opened_dialogs[0]["self"].title.startswith("编辑声音")

        # Staged import voice allows preview but disables edit
        staged = original_builtin.model_copy(update={"id": "staged_tmp", "is_builtin": False})
        picker.set_staged_voice(staged)
        picker.select_voice(vp_mod.STAGED_VOICE_ID)
        assert picker.preview_btn.isEnabled() is True
        assert picker.edit_btn.isEnabled() is False
    finally:
        picker.close()


def test_track_voice_picker_candidate_preview_and_overlap_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app()
    repo = _make_repo(tmp_path)
    created_workers: list[_SyncFakePreviewWorker] = []

    def _fake_worker(pack: VoicePack, **kwargs: Any) -> _SyncFakePreviewWorker:
        w = _SyncFakePreviewWorker(pack, **kwargs)
        created_workers.append(w)
        return w

    monkeypatch.setattr(vp_mod, "_VoicePreviewWorker", _fake_worker)

    injected = _FakeSynthEngine(detail="candidate-live")
    dlg = TrackVoicePickerDialog(repo=repo, synthesizer_provider=lambda: injected)
    try:
        # Built-in candidate uses entry.preview_text
        dlg.preview_btn.click()
        assert len(created_workers) == 1
        expected_entry = dlg.voice_list.item(0).data(256)
        assert created_workers[0].kwargs["preview_text"] == expected_entry.preview_text
        assert created_workers[0].kwargs["shared_engine"] is injected
        assert dlg.preview_btn.text() == "停止试听"

        # Switching selection stops in-flight preview (prevents overlap)
        dlg.voice_list.setCurrentRow(1)
        assert created_workers[0].stop_called is True
        assert dlg.preview_btn.text() == "试听"

        # Completing splits detail into tooltip
        dlg.preview_btn.click()
        assert len(created_workers) == 2
        created_workers[1].finish(True, "试听完成（zh-cpu-detail）")
        assert dlg.preview_status_label.text() == "试听完成"
        assert dlg.preview_status_label.toolTip() == "zh-cpu-detail"

        # Switching to file tab stops active preview; file candidate uses fallback line
        dlg.preview_btn.click()
        assert len(created_workers) == 3
        dlg.tabs.setCurrentIndex(1)
        assert created_workers[2].stop_called is True

        dlg._selected_files = [str(tmp_path / "sample.wav")]
        dlg.preview_btn.click()
        assert len(created_workers) == 4
        assert created_workers[3].pack.tracks[0].source_type == VoiceTrackSourceType.FILES
        assert "参考录音" in created_workers[3].kwargs["preview_text"]

        # Closing dialog stops active preview cleanly
        dlg.done(QDialog.DialogCode.Rejected)
        assert created_workers[3].stop_called is True
    finally:
        dlg.close()


def test_preview_engine_cache_reuses_invalidates_and_respects_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app()
    created: list[_FakeSynthEngine] = []

    def _fake_factory(audio_config: Any, **_kw: Any) -> _FakeSynthEngine:
        eng = _FakeSynthEngine(detail=f"tier-{audio_config.tts_tier}")
        created.append(eng)
        return eng

    monkeypatch.setattr("openvts_live.tts.factory.create_tts_engine", _fake_factory)

    pack = VoicePack(
        id="v_cache",
        name="CacheTest",
        is_builtin=False,
        gender=VoiceGender.FEMALE,
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="melo_zh_ZH",
                weight=1.0,
            )
        ],
    )
    cfg = AppConfig()
    cfg.audio.tts_tier = "low"
    cfg.audio.tts_runtime_dir = str(tmp_path / "rt")

    # 1) Two auditions with same config reuse single engine without closing it
    w1 = vp_mod._VoicePreviewWorker(
        pack, models_dir=tmp_path / "rt", audio_config=cfg.audio, headless=True
    )
    w1.run()
    w2 = vp_mod._VoicePreviewWorker(
        pack, models_dir=tmp_path / "rt", audio_config=cfg.audio, headless=True
    )
    w2.run()
    assert len(created) == 1
    assert len(created[0].synth_calls) == 2
    assert created[0].closed is False

    # 2) Changing tier creates a new engine and closes the previous cached one
    cfg_high = cfg.model_copy(deep=True)
    cfg_high.audio.tts_tier = "high"
    w3 = vp_mod._VoicePreviewWorker(
        pack, models_dir=tmp_path / "rt", audio_config=cfg_high.audio, headless=True
    )
    w3.run()
    assert len(created) == 2
    assert created[0].closed is True
    assert created[1].closed is False

    # 3) Explicit invalidation (e.g. post-install/repair) closes and drops cache
    invalidate_cached_preview_engine()
    assert created[1].closed is True

    # 4) Failed synthesis never poisons the cache
    def _failing_factory(audio_config: Any, **_kw: Any) -> _FakeSynthEngine:
        eng = _FakeSynthEngine(
            detail=f"fail-{audio_config.tts_tier}",
            fail_exc=RuntimeError("boom"),
        )
        created.append(eng)
        return eng

    monkeypatch.setattr("openvts_live.tts.factory.create_tts_engine", _failing_factory)
    w4 = vp_mod._VoicePreviewWorker(
        pack, models_dir=tmp_path / "rt", audio_config=cfg.audio, headless=True
    )
    w4.run()
    assert len(created) == 3
    assert created[2].closed is True

    # Next healthy call builds fresh engine (not stuck with broken instance)
    monkeypatch.setattr("openvts_live.tts.factory.create_tts_engine", _fake_factory)
    w5 = vp_mod._VoicePreviewWorker(
        pack, models_dir=tmp_path / "rt", audio_config=cfg.audio, headless=True
    )
    w5.run()
    assert len(created) == 4
    assert created[3].closed is False

    # 5) Fallback engine in non-headless mode invalidates cache
    def _fallback_factory(audio_config: Any, **_kw: Any) -> _FakeSynthEngine:
        eng = _FakeSynthEngine(
            detail="fallback-detail",
            engine_name=ENGINE_NAME_FALLBACK,
        )
        created.append(eng)
        return eng

    invalidate_cached_preview_engine()
    monkeypatch.setattr("openvts_live.tts.factory.create_tts_engine", _fallback_factory)
    w6 = vp_mod._VoicePreviewWorker(
        pack, models_dir=tmp_path / "rt", audio_config=cfg.audio, headless=False
    )
    w6.run()
    assert len(created) == 5
    assert created[4].closed is True


def test_voice_mixer_smart_default_name_and_manual_override(tmp_path: Path) -> None:
    _app()
    repo = _make_repo(tmp_path)
    dlg = VoiceMixerDialog(repo, data_dir=tmp_path)
    try:
        assert dlg.name_edit.text() == ""

        # Assign track 1 -> "中文女声 混音"
        dlg._tracks[0].source_type = VoiceTrackSourceType.BUILTIN
        dlg._tracks[0].voice_id = "melo_zh_ZH"
        dlg._tracks[0].label = "默认中文女声"
        dlg._refresh_auto_voice_name()
        assert dlg.name_edit.text() == "中文女声 混音"

        # Assign track 2 -> "中文女声 + 英式英文音色"
        dlg._tracks[1].source_type = VoiceTrackSourceType.BUILTIN
        dlg._tracks[1].voice_id = "melo_en_EN-BR"
        dlg._tracks[1].label = "英式英文音色"
        dlg._refresh_auto_voice_name()
        assert dlg.name_edit.text() == "中文女声 + 英式英文音色"

        # Assign track 3 -> "中文女声 + 英式英文音色 等 3 种声音"
        dlg._tracks.append(
            vp_mod._MixerTrackState(
                weight=50,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="melo_en_EN-US",
                label="美式英文音色",
            )
        )
        dlg._refresh_auto_voice_name()
        assert dlg.name_edit.text() == "中文女声 + 英式英文音色 等 3 种声音"

        # Manual user edit stops auto-updates
        dlg.name_edit.setText("我的专属晚安音")
        dlg.name_edit.textEdited.emit("我的专属晚安音")
        dlg._tracks.pop()
        dlg._refresh_auto_voice_name()
        assert dlg.name_edit.text() == "我的专属晚安音"

        # Clearing name on a new mix still falls back to auto name when saving
        dlg.name_edit.setText("")
        dlg._on_save()
        assert dlg.saved_pack is not None
        assert dlg.saved_pack.name == "中文女声 + 英式英文音色"
    finally:
        dlg.close()


def test_voice_mixer_unsaved_changes_guard_on_reject(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app()
    repo = _make_repo(tmp_path)
    prompts: list[str] = []

    pack = VoicePack(
        id="v_guard",
        name="原声音名",
        is_builtin=False,
        gender=VoiceGender.FEMALE,
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="melo_zh_ZH",
                weight=1.0,
            )
        ],
    )
    repo.save_voice_pack(pack)

    # 1) Clean cancel must NOT prompt
    monkeypatch.setattr(
        vp_mod,
        "ask_confirm",
        lambda _p, title, _msg, **_kw: (prompts.append(title), True)[1],
    )
    clean = VoiceMixerDialog(repo, initial_pack=pack, data_dir=tmp_path)
    assert clean.has_unsaved_changes() is False
    clean.reject()
    assert prompts == []
    assert clean.result() == QDialog.DialogCode.Rejected

    # 2) Modified draft prompts on reject; declining keeps dialog open
    dirty = VoiceMixerDialog(repo, initial_pack=pack, data_dir=tmp_path)
    dirty.show()
    finished_codes: list[int] = []
    dirty.finished.connect(finished_codes.append)
    dirty.name_edit.setText("改过的声音名")
    assert dirty.has_unsaved_changes() is True
    monkeypatch.setattr(
        vp_mod,
        "ask_confirm",
        lambda _p, title, _msg, **_kw: (prompts.append(title), False)[1],
    )
    dirty.reject()
    assert prompts == ["放弃未保存的声音修改？"]
    assert dirty.isVisible() is True
    assert finished_codes == []

    # Accepting confirm lets reject proceed
    monkeypatch.setattr(
        vp_mod,
        "ask_confirm",
        lambda _p, title, _msg, **_kw: (prompts.append(title), True)[1],
    )
    dirty.reject()
    assert len(prompts) == 2
    assert dirty.isVisible() is False
    assert finished_codes == [int(QDialog.DialogCode.Rejected)]
    assert dirty.result() == QDialog.DialogCode.Rejected

    # 3) Weight change triggers guard; save (accept) never prompts
    prompts.clear()
    saving = VoiceMixerDialog(repo, initial_pack=pack, data_dir=tmp_path)
    saving._on_weight_changed(0, 75)
    assert saving.has_unsaved_changes() is True
    saving._on_save()
    assert prompts == []
    assert saving.result() == QDialog.DialogCode.Accepted


def test_voice_mixer_b1_22_copy_and_plain_chinese_labels(tmp_path: Path) -> None:
    _app()
    repo = _make_repo(tmp_path)
    mixer = VoiceMixerDialog(repo, data_dir=tmp_path)
    picker = TrackVoicePickerDialog(repo=repo)
    try:
        # B1-22 mixer copy while keeping existing test contract ("12 轨" + tooltip engine)
        tip = mixer.blend_tip_label.text()
        assert "最多混合 12 种声音" in tip
        assert "只用你自己或已获授权的录音" in tip
        assert "12 轨" in tip
        assert "OpenVoice V2 + MeloTTS" not in tip
        assert "GPT-SoVITS v2ProPlus" in mixer.blend_tip_label.toolTip()
        assert "OpenVoice V2 + MeloTTS" not in mixer.blend_tip_label.toolTip()

        # Plain-Chinese track/voice terminology
        assert mixer.add_track_btn.text() == "＋ 添加素材声音"
        assert mixer.save_btn.text() == "保存声音"
        # Existing contract kept in test_storage_and_ui.py:
        assert all(btn.text() == "＋ 添加音色" for _, _, _, btn in mixer._track_widgets)

        # B1-22 file hint copy in TrackVoicePickerDialog
        file_tab = picker.tabs.widget(1)
        labels = [w.text() for w in file_tab.findChildren(vp_mod.QLabel)]
        assert any(
            "选择没有背景音乐、没有杂音的清晰说话录音（每段 10–30 秒最好）" in text
            for text in labels
        )
    finally:
        mixer.close()
        picker.close()


def test_torchless_ci_import_and_preview_worker_compatibility() -> None:
    script = (
        "import os, sys\n"
        "os.environ['QT_QPA_PLATFORM'] = 'offscreen'\n"
        "sys.modules['torch'] = None\n"
        "import openvts_live.storage.voicemixer_catalog as cat\n"
        "import openvts_live.ui.widgets.voice_picker as vp\n"
        "assert len(cat.VOICEMIXER_PRESETS) == 6\n"
        "assert callable(vp.invalidate_cached_preview_engine)\n"
        "assert 'torch' not in [k for k, v in sys.modules.items() if v is not None]\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
