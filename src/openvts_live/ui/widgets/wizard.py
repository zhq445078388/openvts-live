"""5-step guided CharacterPreset creation wizard reusing single-source library widgets."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Any

from PySide6.QtCore import SIGNAL, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QScrollArea,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import InfoBar, InfoBarPosition, PrimaryPushButton, PushButton

from openvts_live.logging_setup import get_logger
from openvts_live.models.assets import (
    DEFAULT_SHORT_TERM_MAX_KB,
    SHORT_TERM_SIZE_OPTIONS_KB,
    CharacterPreset,
    LongTermVaultMeta,
    RolePersona,
    VoicePack,
    VoiceTrackSourceType,
    suggest_unique_vault_name,
)
from openvts_live.models.config import collect_available_llm_models
from openvts_live.storage.repository import AssetRepository
from openvts_live.storage.voicemixer_catalog import DEFAULT_FEMALE_VOICE_ID
from openvts_live.tts.capabilities import normalize_tts_tier
from openvts_live.tts.voice_features import DEFAULT_ENGINE_FAMILY
from openvts_live.ui.theme import (
    CHECKABLE_BUTTON_STYLE,
    MUTED_TEXT_STYLE,
    SUBTITLE_TEXT_STYLE,
    TITLE_TEXT_STYLE,
    make_card,
)
from openvts_live.ui.widgets.confirm import ask_confirm
from openvts_live.ui.widgets.friendly_errors import friendly_error_zh
from openvts_live.ui.widgets.mini_wizards import (
    DISCARD_TEXT,
    DISCARD_TITLE,
    HEADER_IMPORT_TEXT,
    WizardChoiceStep,
)
from openvts_live.ui.widgets.persona_editor import PersonaEditorWidget
from openvts_live.ui.widgets.vault_picker import (
    EXISTING_MODE_LABEL,
    STAGED_VAULT_ID,
    LongTermVaultPickerWidget,
    default_vault_name_for,
)
from openvts_live.ui.widgets.voice_install_dialog import prompt_and_install_voice_engine
from openvts_live.ui.widgets.voice_picker import (
    _ACTIVE_FREEZE_WORKERS,
    _ACTIVE_PREVIEW_WORKERS,
    STAGED_VOICE_ID,
    VoicePickerWidget,
    _ensure_preview_model,
    _inspect_frozen_voice_state,
    _looks_like_missing_preview_dep,
    _open_preview_progress_dialog,
    _preview_log_path,
    _preview_tooltip_with_log,
    _qvariant_alive,
    _request_worker_stop,
    _split_preview_status,
    _VoiceFreezeProgressDialog,
    _VoiceFreezeWorker,
    _VoicePreviewProgressDialog,
    _VoicePreviewWorker,
    invalidate_cached_preview_engine,
)

logger = get_logger("ui.wizard")

STEP_LABELS: tuple[str, ...] = (
    "1. 创建方式",
    "2. 选择人设",
    "3. 记忆设置",
    "4. 声音与音调",
    "5. 确认保存",
)
CONSOLIDATION_FOLLOW_GLOBAL_TEXT = "跟随全局"
CONSOLIDATION_FOLLOW_GLOBAL_HINT = "和聊天用同一个 AI（推荐）"
QUICK_FINISH_TEXT = "使用默认值，直接到确认页"
SAVE_AND_GO_LIVE_TEXT = "保存并开播"
_REVIEW_STEP = 4
_GO_LIVE_SIGNAL = SIGNAL("preset_saved_and_go_live(PyObject)")


def short_term_size_label(size_kb: int) -> str:
    """Plain-language size for the memory-consolidation buttons (32K → 「约 3 万字」)."""
    wan = size_kb * 3 / 32
    text = f"{wan:.2f}".rstrip("0").rstrip(".")
    return f"约 {text} 万字"


def short_term_size_tooltip(size_kb: int) -> str:
    return f"直播里大约聊满 {short_term_size_label(size_kb)[2:]} 后，自动整理成长期记忆"


class PresetWizardWidget(QWidget):
    """5-step wizard creating a CharacterPreset from independent assets.

    Signals for the host page:

    * ``preset_saved(preset)`` — emitted on every successful save.
    * ``preset_saved_and_go_live(preset)`` — additionally emitted (right after
      ``preset_saved``) when the user clicked 「保存并开播」. The button only shows
      once something is connected to this signal.
    * ``cancelled()`` — the user left the wizard (after confirming if dirty).
    """

    preset_saved = Signal(object)
    preset_saved_and_go_live = Signal(object)
    cancelled = Signal()

    def __init__(
        self,
        repo: AssetRepository,
        parent: QWidget | None = None,
        *,
        skip_choice: bool = False,
    ) -> None:
        super().__init__(parent)
        self.repo = repo
        self._skip_choice = bool(skip_choice)
        self._clean_snapshot: tuple[Any, ...] | None = None
        self._auto_preset_name: str | None = None
        self._created_vault_ids: list[str] = []
        self._current_step = 0
        self._selected_persona_id: str | None = None
        self._selected_vault_id: str | None = None
        self._selected_voice_id: str = DEFAULT_FEMALE_VOICE_ID
        self._pitch_shift: float = 0.0
        self._imported_speed: float = 1.0
        self._imported_notes: str = ""
        self._staged_import: dict[str, Any] | None = None
        self._preview_worker: _VoicePreviewWorker | None = None
        self._preview_generation = 0
        self._preview_progress_dialog: _VoicePreviewProgressDialog | None = None
        self._preview_tier_hint = "low"
        self._install_retry_attempted = False
        self._pending_install_needed: tuple[str, str] | None = None
        self._pending_retry_voice_preview = False
        self._retrying_voice_preview_after_install = False
        self._freeze_worker: _VoiceFreezeWorker | None = None
        self._freeze_generation = 0
        self._freeze_progress_dialog: _VoiceFreezeProgressDialog | None = None
        self._pending_freeze_voice_id: str | None = None
        self._pending_freeze_recipe_digest: str = ""
        self._pending_freeze_audio: Any | None = None
        self._pending_freeze_features_dir: Path | None = None
        self._build_ui()
        self.reset_wizard()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        # Header & step indicator
        header_row = QHBoxLayout()
        title = QLabel("新建预设", self)
        title.setStyleSheet(TITLE_TEXT_STYLE)
        header_row.addWidget(title)
        header_row.addStretch(1)

        self.import_btn = PushButton(HEADER_IMPORT_TEXT, self)
        self.import_btn.setToolTip("读取别人分享给你的预设文件，自动填好后直接到确认页")
        self.import_btn.clicked.connect(self.choose_import_to_review)
        header_row.addWidget(self.import_btn)

        self.cancel_btn = PushButton("返回预设列表", self)
        self.cancel_btn.clicked.connect(self._on_cancel_clicked)
        header_row.addWidget(self.cancel_btn)
        root.addLayout(header_row)

        step_row = QHBoxLayout()
        step_row.setSpacing(8)
        self._step_labels: list[QLabel] = []
        for text in STEP_LABELS:
            lbl = QLabel(text, self)
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setFixedHeight(30)
            self._step_labels.append(lbl)
            step_row.addWidget(lbl, 1)
        root.addLayout(step_row)

        # Step pages
        self.stack = QStackedWidget(self)
        root.addWidget(self.stack, 1)

        # Step 0: Twin-card entry choice
        self.choice_step = WizardChoiceStep(self)
        self.choice_step.create_requested.connect(self._on_choose_create)
        self.choice_step.import_requested.connect(self._on_choose_import)
        self.stack.addWidget(self.choice_step)

        # Step 1: Calm Persona Card Picker + on-demand PersonaEditorWidget
        self.step1_page = self._build_step1()
        self.stack.addWidget(self.step1_page)

        # Step 2: Long-term vault picker + preset-owned short_term_max_kb & model override
        self.step2_page = self._build_step2()
        self.stack.addWidget(self.step2_page)

        # Step 3: Voice picker + preset-owned Pitch Shift (-6..+6)
        self.step3_page = self._build_step3()
        self.stack.addWidget(self.step3_page)

        # Step 4: Summary & Save
        self.step4_page = self._build_step4()
        self.stack.addWidget(self.step4_page)

        # Footer navigation
        footer = QHBoxLayout()
        self.prev_btn = PushButton("上一步", self)
        self.prev_btn.clicked.connect(self._on_prev)
        footer.addWidget(self.prev_btn)
        footer.addStretch(1)
        self.quick_finish_btn = PushButton(QUICK_FINISH_TEXT, self)
        self.quick_finish_btn.setToolTip("人设、记忆库、声音都已帮你选好默认值，可以直接确认保存")
        self.quick_finish_btn.clicked.connect(self.quick_finish)
        footer.addWidget(self.quick_finish_btn)
        self.go_live_btn = PushButton(SAVE_AND_GO_LIVE_TEXT, self)
        self.go_live_btn.setToolTip("保存这个预设后立刻开始直播")
        self.go_live_btn.clicked.connect(self._on_save_and_go_live)
        self.go_live_btn.setVisible(False)
        footer.addWidget(self.go_live_btn)
        self.next_btn = PrimaryPushButton("下一步", self)
        self.next_btn.clicked.connect(self._on_next)
        footer.addWidget(self.next_btn)
        root.addLayout(footer)
        self._apply_step_label_texts()

    def _build_step1(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        picker_card, picker_layout = make_card(page)
        top_row = QHBoxLayout()
        title = QLabel("选择已有角色人设", picker_card)
        title.setStyleSheet(SUBTITLE_TEXT_STYLE)
        top_row.addWidget(title)
        top_row.addStretch(1)

        self.toggle_persona_editor_btn = PushButton("＋ 创建新人设", picker_card)
        self.toggle_persona_editor_btn.clicked.connect(self._on_toggle_persona_editor)
        top_row.addWidget(self.toggle_persona_editor_btn)
        picker_layout.addLayout(top_row)

        self.persona_picker_container = QWidget(picker_card)
        p_layout = QVBoxLayout(self.persona_picker_container)
        p_layout.setContentsMargins(0, 0, 0, 0)
        p_layout.setSpacing(6)

        self.persona_list = QListWidget(self.persona_picker_container)
        self.persona_list.setMinimumHeight(140)
        self.persona_list.currentItemChanged.connect(self._on_persona_selected)
        p_layout.addWidget(self.persona_list)

        self.empty_persona_label = QLabel(
            "还没有现成人设，点击右上角「＋ 创建新人设」快速建立。",
            self.persona_picker_container,
        )
        self.empty_persona_label.setStyleSheet(MUTED_TEXT_STYLE)
        p_layout.addWidget(self.empty_persona_label)
        picker_layout.addWidget(self.persona_picker_container)
        layout.addWidget(picker_card)

        # Hidden by default: revealed only when user clicks "+ 创建新人设"
        self.persona_editor_scroll = QScrollArea(page)
        self.persona_editor_scroll.setWidgetResizable(True)
        self.persona_editor_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.persona_editor_scroll.setStyleSheet(
            "QScrollArea { background: transparent; border: none; }"
            "QScrollArea > QWidget > QWidget { background: transparent; }"
        )
        self.persona_editor = PersonaEditorWidget(self.repo, self.persona_editor_scroll)
        self.persona_editor.persona_saved.connect(self._on_new_persona_saved)
        self.persona_editor.setVisible(False)
        self.persona_editor_scroll.setWidget(self.persona_editor)
        self.persona_editor_scroll.setVisible(False)
        layout.addWidget(self.persona_editor_scroll, 1)

        layout.addStretch(0)
        return page

    def _build_step2(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        self.vault_picker = LongTermVaultPickerWidget(self.repo, page)
        self.vault_picker.vault_selected.connect(self._on_vault_selected)
        self.vault_picker.vault_created.connect(self._on_vault_created)
        layout.addWidget(self.vault_picker)

        mem_card, mem_layout = make_card(page)
        mem_title = QLabel("本预设记忆策略", mem_card)
        mem_title.setStyleSheet(SUBTITLE_TEXT_STYLE)
        mem_layout.addWidget(mem_title)

        limit_row = QHBoxLayout()
        limit_lbl = QLabel("记忆自动整理时机", mem_card)
        limit_lbl.setToolTip("聊满对应文字量后自动整理成长期记忆")
        limit_row.addWidget(limit_lbl)
        self._short_term_kb_group = QButtonGroup(self)
        self.short_term_kb_buttons: dict[int, PushButton] = {}
        for size_kb in SHORT_TERM_SIZE_OPTIONS_KB:
            btn = PushButton(short_term_size_label(size_kb), mem_card)
            btn.setCheckable(True)
            btn.setStyleSheet(CHECKABLE_BUTTON_STYLE)
            btn.setChecked(size_kb == DEFAULT_SHORT_TERM_MAX_KB)
            btn.setToolTip(short_term_size_tooltip(size_kb))
            btn.clicked.connect(lambda checked=False, s=size_kb: self.set_short_term_max_kb(s))
            self._short_term_kb_group.addButton(btn, size_kb)
            self.short_term_kb_buttons[size_kb] = btn
            limit_row.addWidget(btn)
        limit_row.addStretch(1)
        mem_layout.addLayout(limit_row)

        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("用于整理记忆的 AI", mem_card))
        self.consol_model_combo = QComboBox(mem_card)
        self.consol_model_combo.setEditable(False)
        model_row.addWidget(self.consol_model_combo, 1)
        mem_layout.addLayout(model_row)

        hint_lbl = QLabel(
            "聊满对应文字量后会自动整理进长期记忆。"
            f"选「{CONSOLIDATION_FOLLOW_GLOBAL_TEXT}」就是{CONSOLIDATION_FOLLOW_GLOBAL_HINT}；"
            "也可以单独指定一个 AI 来整理。",
            mem_card,
        )
        hint_lbl.setWordWrap(True)
        hint_lbl.setStyleSheet(MUTED_TEXT_STYLE)
        mem_layout.addWidget(hint_lbl)

        self._refresh_consol_models()

        layout.addWidget(mem_card)
        layout.addStretch(1)
        return page

    def _build_step3(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        self.voice_picker = VoicePickerWidget(self.repo, page)
        self.voice_picker.voice_selected.connect(self._on_voice_selected)
        self.voice_picker.set_preview_pitch_provider(lambda: self._pitch_shift)
        layout.addWidget(self.voice_picker)

        pitch_card, pitch_layout = make_card(page)
        pitch_header = QHBoxLayout()
        pitch_title = QLabel("音调微调（仅作用于当前预设）", pitch_card)
        pitch_title.setStyleSheet(SUBTITLE_TEXT_STYLE)
        pitch_header.addWidget(pitch_title)
        pitch_header.addStretch(1)
        self.pitch_value_label = QLabel("0.0 半音", pitch_card)
        self.pitch_value_label.setStyleSheet("font-weight: 600; color: #1d4ed8;")
        pitch_header.addWidget(self.pitch_value_label)
        pitch_layout.addLayout(pitch_header)

        # Slider maps integer -12..12 -> float -6.0..+6.0 (0.5 step)
        self.pitch_slider = QSlider(Qt.Orientation.Horizontal, pitch_card)
        self.pitch_slider.setRange(-12, 12)
        self.pitch_slider.setValue(0)
        self.pitch_slider.valueChanged.connect(self._on_pitch_slider_changed)
        pitch_layout.addWidget(self.pitch_slider)

        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("常用音调", pitch_card))
        for label, value in (("-2.0 御姐", -2.0), ("0.0 原声", 0.0), ("+3.0 萝莉", 3.0)):
            btn = PushButton(label, pitch_card)
            btn.clicked.connect(lambda checked=False, v=value: self.set_pitch_shift(v))
            preset_row.addWidget(btn)
        preset_row.addStretch(1)
        pitch_layout.addLayout(preset_row)

        preview_row = QHBoxLayout()
        self.preview_voice_btn = PushButton("试听当前声音", pitch_card)
        self.preview_voice_btn.clicked.connect(self._on_preview_voice)
        preview_row.addWidget(self.preview_voice_btn)

        self.preview_status_label = QLabel("", pitch_card)
        self.preview_status_label.setStyleSheet(MUTED_TEXT_STYLE)
        preview_row.addWidget(self.preview_status_label, 1)
        pitch_layout.addLayout(preview_row)

        layout.addWidget(pitch_card)
        layout.addStretch(1)
        return page

    def _build_step4(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        card, card_layout = make_card(page)
        title = QLabel("命名并保存预设", card)
        title.setStyleSheet(SUBTITLE_TEXT_STYLE)
        card_layout.addWidget(title)

        self.preset_name_input = QLineEdit(card)
        self.preset_name_input.setPlaceholderText("例如：小星 · 温柔夜聊")
        card_layout.addWidget(self.preset_name_input)

        self.summary_label = QLabel("", card)
        self.summary_label.setWordWrap(True)
        self.summary_label.setStyleSheet("color: #374151; font-size: 13px; line-height: 1.6;")
        card_layout.addWidget(self.summary_label)

        layout.addWidget(card)
        layout.addStretch(1)
        return page

    def reset_wizard(self) -> None:
        self._stop_preview_worker()
        self.preview_status_label.clear()
        self._current_step = 0
        self._staged_import = None
        self._selected_persona_id = None
        self._selected_vault_id = None
        self._selected_voice_id = DEFAULT_FEMALE_VOICE_ID
        self._imported_speed = 1.0
        self._imported_notes = ""
        self.persona_editor.setVisible(False)
        self.persona_editor_scroll.setVisible(False)
        self.persona_editor.reset_draft()
        self.toggle_persona_editor_btn.setText("＋ 创建新人设")
        self.set_short_term_max_kb(DEFAULT_SHORT_TERM_MAX_KB)
        self._refresh_consol_models(selected=None)
        self.set_pitch_shift(0.0)
        self.preset_name_input.clear()
        self._refresh_personas()
        self.vault_picker.clear_staged_vault()
        self.voice_picker.clear_staged_voice()
        self.vault_picker.refresh()
        # A new preset gets its own memory library by default; sharing is opt-in.
        self.vault_picker.name_input.clear()
        self.vault_picker.set_create_mode(True)
        self._selected_vault_id = self.vault_picker.selected_vault_id()
        self.voice_picker.refresh()
        self.voice_picker.select_voice(DEFAULT_FEMALE_VOICE_ID)
        self._auto_preset_name = None
        self._created_vault_ids = []
        self._go_to_step(self._min_step())
        self.mark_clean()

    def current_step(self) -> int:
        return self._current_step

    # ------------------------------------------------------------------
    # Fast paths: skip the landing page, quick finish, header import
    # ------------------------------------------------------------------

    def _min_step(self) -> int:
        return 1 if self._skip_choice else 0

    def is_choice_skipped(self) -> bool:
        return self._skip_choice

    def set_skip_choice(self, enabled: bool = True) -> None:
        """Open straight on 「选择人设」 (import lives in the header) instead of Step 0."""
        self._skip_choice = bool(enabled)
        self._apply_step_label_texts()
        if self._current_step < self._min_step():
            self._go_to_step(self._min_step())
        else:
            self._go_to_step(self._current_step)

    def _apply_step_label_texts(self) -> None:
        offset = self._min_step()
        for idx, lbl in enumerate(self._step_labels):
            visible = idx >= offset
            lbl.setVisible(visible)
            if visible:
                title = STEP_LABELS[idx].split(". ", 1)[-1]
                lbl.setText(f"{idx - offset + 1}. {title}")

    def quick_finish(self) -> None:
        """「使用默认值，直接到确认页」: commit every remaining step, then show the review."""
        start = max(1, self._current_step)
        for step in range(start, _REVIEW_STEP):
            if not self._complete_step(step):
                self._go_to_step(step)
                return
        self._go_to_step(_REVIEW_STEP)

    def choose_import_to_review(self) -> None:
        """Header 「从文件导入…」: pick a .preset.yaml and jump straight to the review step."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "导入预设文件",
            "",
            "预设文件 (*.preset.yaml *.yaml *.yml);;所有文件 (*)",
        )
        if file_path:
            self.import_from_file(file_path, review=True)

    # ------------------------------------------------------------------
    # Unsaved-changes safety net
    # ------------------------------------------------------------------

    def _dirty_snapshot(self) -> tuple[Any, ...]:
        vault_name = self.vault_picker.name_input.text().strip()
        if self.vault_picker.is_name_auto_filled():
            vault_name = ""
        preset_name = self.preset_name_input.text().strip()
        if preset_name and preset_name == self._auto_preset_name:
            preset_name = ""
        editor_name = (
            self.persona_editor.name_edit.text().strip()
            if not self.persona_editor_scroll.isHidden()
            else ""
        )
        return (
            self._selected_persona_id,
            editor_name,
            self.vault_picker.has_pending_create(),
            vault_name,
            self.vault_picker.selected_vault_id(),
            self.voice_picker.selected_voice_id(),
            self.pitch_slider.value(),
            self.selected_short_term_max_kb(),
            self.selected_consolidation_model(),
            preset_name,
        )

    def mark_clean(self) -> None:
        self._clean_snapshot = self._dirty_snapshot()

    def has_unsaved_changes(self) -> bool:
        if self._clean_snapshot is None:
            return False
        return self._dirty_snapshot() != self._clean_snapshot

    def _on_cancel_clicked(self) -> None:
        if (
            self.isVisible()
            and self.has_unsaved_changes()
            and not ask_confirm(
                self,
                DISCARD_TITLE,
                DISCARD_TEXT,
                confirm_text="放弃修改",
                cancel_text="继续编辑",
            )
        ):
            return
        self._discard_created_vaults()
        self.cancelled.emit()

    def _discard_created_vaults(self) -> None:
        """Remove still-empty, unused memory libraries this wizard auto-created."""
        for vault_id in self._created_vault_ids:
            with contextlib.suppress(Exception):
                stats = self.repo.vault_stats(vault_id)
                if stats.get("facts", 0) or stats.get("viewers", 0):
                    continue
                if self.repo.get_vault_mounted_presets(vault_id):
                    continue
                self.repo.delete_long_term_vault(vault_id)
        self._created_vault_ids = []

    def _refresh_personas(self) -> None:
        personas = self.repo.list_personas()
        self.persona_list.blockSignals(True)
        try:
            self.persona_list.clear()
            staged_persona = (
                self._staged_import.get("persona")
                if self._staged_import is not None
                else None
            )
            if staged_persona is not None:
                tags = (
                    "、".join(staged_persona.traits[:4])
                    if staged_persona.traits
                    else "未设置标签"
                )
                staged_item = QListWidgetItem(
                    f"{staged_persona.name}  —  {tags}  [导入待保存]"
                )
                staged_item.setData(256, staged_persona.id)
                self.persona_list.addItem(staged_item)
            for persona in personas:
                tags = "、".join(persona.traits[:4]) if persona.traits else "未设置标签"
                item = QListWidgetItem(f"{persona.name}  —  {tags}")
                item.setData(256, persona.id)
                self.persona_list.addItem(item)

            has_personas = len(personas) > 0 or staged_persona is not None
            self.persona_list.setVisible(has_personas)
            self.empty_persona_label.setVisible(not has_personas)
            if has_personas:
                target_row = 0
                if self._selected_persona_id:
                    for idx in range(self.persona_list.count()):
                        if self.persona_list.item(idx).data(256) == self._selected_persona_id:
                            target_row = idx
                            break
                self.persona_list.setCurrentRow(target_row)
                self._selected_persona_id = self.persona_list.item(target_row).data(256)
        finally:
            self.persona_list.blockSignals(False)

    def _on_toggle_persona_editor(self) -> None:
        show_editor = not self.persona_editor_scroll.isVisible()
        self.persona_editor_scroll.setVisible(show_editor)
        self.persona_editor.setVisible(show_editor)
        self.toggle_persona_editor_btn.setText("收起编辑" if show_editor else "＋ 创建新人设")

    def _on_persona_selected(
        self,
        current: QListWidgetItem | None,
        previous: QListWidgetItem | None,
    ) -> None:
        del previous
        if current is not None:
            self._selected_persona_id = current.data(256)

    def _on_new_persona_saved(self, persona: RolePersona) -> None:
        self._selected_persona_id = persona.id
        self._refresh_personas()
        self.persona_editor_scroll.setVisible(False)
        self.persona_editor.setVisible(False)
        self.toggle_persona_editor_btn.setText("＋ 创建新人设")

    def _on_vault_selected(self, vault_id: str) -> None:
        self._selected_vault_id = vault_id

    def _on_vault_created(self, meta: LongTermVaultMeta) -> None:
        self._selected_vault_id = meta.id
        self._created_vault_ids.append(meta.id)

    def _current_persona_name(self) -> str:
        staged = (self._staged_import or {}).get("persona")
        if staged is not None and staged.id == self._selected_persona_id:
            return staged.name
        if self._selected_persona_id:
            persona = self.repo.get_persona(self._selected_persona_id)
            if persona is not None:
                return persona.name
        return ""

    def _suggest_vault_name_for_persona(self) -> None:
        """Pre-fill 「<人设名>的记忆」 while the user is in create-new mode."""
        if self.vault_picker.has_pending_create():
            self.vault_picker.suggest_new_vault_name(
                default_vault_name_for(self._current_persona_name())
            )

    def selected_short_term_max_kb(self) -> int:
        checked_id = self._short_term_kb_group.checkedId()
        return checked_id if checked_id in SHORT_TERM_SIZE_OPTIONS_KB else DEFAULT_SHORT_TERM_MAX_KB

    def set_short_term_max_kb(self, size_kb: int) -> None:
        target = size_kb if size_kb in SHORT_TERM_SIZE_OPTIONS_KB else DEFAULT_SHORT_TERM_MAX_KB
        btn = self.short_term_kb_buttons.get(target)
        if btn is not None:
            btn.setChecked(True)

    def _refresh_consol_models(self, selected: str | None = None) -> None:
        cfg = self.repo.load_config()
        override = (selected or "").strip() or None
        self.consol_model_combo.clear()
        self.consol_model_combo.addItem(CONSOLIDATION_FOLLOW_GLOBAL_TEXT, None)
        self.consol_model_combo.setItemData(
            0, CONSOLIDATION_FOLLOW_GLOBAL_HINT, Qt.ItemDataRole.ToolTipRole
        )
        for model_name in collect_available_llm_models(cfg, current_override=override):
            self.consol_model_combo.addItem(model_name, model_name)
        target_index = 0
        if override:
            for idx in range(self.consol_model_combo.count()):
                if self.consol_model_combo.itemData(idx) == override:
                    target_index = idx
                    break
        self.consol_model_combo.setCurrentIndex(target_index)

    def selected_consolidation_model(self) -> str | None:
        data = self.consol_model_combo.currentData()
        return str(data).strip() or None if isinstance(data, str) else None

    def _on_voice_selected(self, voice_id: str) -> None:
        self._selected_voice_id = voice_id

    def _resolve_preview_voice_pack(self) -> VoicePack | None:
        voice_id = self.voice_picker.selected_voice_id() or self._selected_voice_id
        if voice_id == STAGED_VOICE_ID:
            staged = self._staged_import or {}
            staged_voice = staged.get("voice_pack")
            return staged_voice if isinstance(staged_voice, VoicePack) else None
        if not voice_id:
            return None
        return self.repo.get_voice_pack(voice_id)

    def _on_preview_voice(self) -> None:
        if not self._retrying_voice_preview_after_install:
            self._install_retry_attempted = False
        self._pending_install_needed = None
        if self._preview_worker is not None:
            if self._preview_worker.isRunning():
                dialog = self._preview_progress_dialog
                if dialog is not None and dialog.isVisible():
                    dialog.raise_()
                return
            self._preview_worker = None
            self._preview_generation += 1
            dialog = self._preview_progress_dialog
            if dialog is not None and not dialog._failure_mode:
                dialog.force_close()
        pack = self._resolve_preview_voice_pack()
        if pack is None:
            self.preview_status_label.setText("请先选择一个声线")
            return
        pack = self.repo.resolve_voice_pack_references(pack)
        cfg = self.repo.load_config()
        headless = self._is_headless_mode()
        if not headless and not _ensure_preview_model(
            self, cfg.audio, pack, self.preview_status_label
        ):
            return
        self._preview_tier_hint = str(getattr(cfg.audio, "tts_tier", "low") or "low")
        log_path = _preview_log_path(self.repo.base_dir)
        _open_preview_progress_dialog(
            self,
            log_path=log_path,
            tier_hint=self._preview_tier_hint,
            on_cancel=self._cancel_active_preview,
        )
        self.preview_voice_btn.setText("停止试听")
        self.preview_status_label.setText("正在生成并试听…")
        self._preview_generation += 1
        generation = self._preview_generation
        synth_provider = getattr(self.voice_picker, "_synthesizer_provider", None)
        shared_engine = synth_provider() if callable(synth_provider) else None
        worker = _VoicePreviewWorker(
            pack,
            models_dir=cfg.audio.tts_runtime_dir,
            output_device=cfg.audio.output_device or None,
            headless=headless,
            audio_config=cfg.audio,
            shared_engine=shared_engine,
            hardware_report=getattr(self.voice_picker, "_hardware_report", None),
            pitch_shift=self._pitch_shift,
            speed=self._imported_speed,
            preview_text="你好，这是当前声线和音调的试听效果。",
            log_path=log_path,
            features_dir=self.repo.frozen_features_dir(),
            parent=None,
        )
        _ACTIVE_PREVIEW_WORKERS.add(worker)
        worker.finished.connect(lambda w=worker: _ACTIVE_PREVIEW_WORKERS.discard(w))
        worker.finished.connect(
            lambda w=worker, g=generation: self._on_preview_worker_finished(w, g)
        )
        worker.status_changed.connect(
            lambda message, w=worker, g=generation: self._on_preview_status(message, w, g)
        )
        progress_sig = getattr(worker, "progress_changed", None)
        if progress_sig is not None:
            progress_sig.connect(
                lambda event, w=worker, g=generation: self._on_preview_progress(event, w, g)
            )
        warning_sig = getattr(worker, "warning_raised", None)
        if warning_sig is not None:
            warning_sig.connect(
                lambda warning, w=worker, g=generation: self._on_preview_warning(
                    warning, w, g
                )
            )
        install_sig = getattr(worker, "install_needed", None)
        if install_sig is not None:
            install_sig.connect(
                lambda tier, reason, w=worker, g=generation: self._on_preview_install_needed(
                    tier, reason, w, g
                )
            )
        worker.finished_preview.connect(
            lambda ok, message, w=worker, g=generation: self._on_preview_finished(
                ok, message, w, g
            )
        )
        self._preview_worker = worker
        worker.start()

    def _preview_log_path(self) -> Path | None:
        return _preview_log_path(self.repo.base_dir)

    def _is_headless_mode(self) -> bool:
        return os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"

    def _cancel_active_preview(self) -> None:
        self._stop_preview_worker()

    def _on_preview_status(
        self,
        message: str,
        worker: _VoicePreviewWorker | None = None,
        generation: int | None = None,
    ) -> None:
        if not _qvariant_alive(self):
            return
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        self.preview_status_label.setText(message)
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog):
            dialog.set_status(message)

    def _on_preview_progress(
        self,
        event: Any,
        worker: _VoicePreviewWorker | None = None,
        generation: int | None = None,
    ) -> None:
        if not _qvariant_alive(self):
            return
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog):
            dialog.apply_event(event)

    def _on_preview_warning(
        self,
        warning: str,
        worker: _VoicePreviewWorker | None = None,
        generation: int | None = None,
    ) -> None:
        if not _qvariant_alive(self):
            return
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog):
            dialog._show_warning(warning)

    def _on_preview_install_needed(
        self,
        tier: str,
        reason: str,
        worker: _VoicePreviewWorker | None = None,
        generation: int | None = None,
    ) -> None:
        if not _qvariant_alive(self):
            return
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        self._pending_install_needed = (normalize_tts_tier(tier), str(reason or ""))

    def _retry_voice_preview_after_install(self) -> None:
        if not _qvariant_alive(self):
            return
        self._retrying_voice_preview_after_install = True
        try:
            self._on_preview_voice()
        finally:
            self._retrying_voice_preview_after_install = False

    def _on_preview_finished(
        self,
        ok: bool,
        message: str,
        worker: _VoicePreviewWorker | None = None,
        generation: int | None = None,
    ) -> None:
        if not _qvariant_alive(self):
            return
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        pending = self._pending_install_needed
        self._pending_install_needed = None
        if (
            pending is not None
            and not self._install_retry_attempted
            and not self._is_headless_mode()
        ):
            tier, reason = pending
            self._install_retry_attempted = True
            cfg = self.repo.load_config()
            install_ok, install_msg = prompt_and_install_voice_engine(
                self,
                tier=tier,
                runtime_dir=cfg.audio.tts_runtime_dir,
                reason=reason,
                audio_config=cfg.audio,
                data_dir=getattr(self.repo, "base_dir", None)
                or getattr(self.repo, "data_dir", None),
            )
            dialog = self._preview_progress_dialog
            if install_ok:
                invalidate_cached_preview_engine()
                self.preview_status_label.setStyleSheet(MUTED_TEXT_STYLE)
                self.preview_status_label.setToolTip("")
                self.preview_status_label.setText("语音组件安装完成，正在开始试听…")
                self._pending_retry_voice_preview = True
                if dialog is not None and _qvariant_alive(dialog):
                    if dialog._failure_mode:
                        dialog.force_close()
                    else:
                        dialog.finish_cancel()
                return
            self.preview_status_label.setStyleSheet(MUTED_TEXT_STYLE)
            self.preview_status_label.setToolTip("")
            self.preview_status_label.setText(
                install_msg or "已取消安装。需要时可再次点击试听。"
            )
            if dialog is not None and _qvariant_alive(dialog):
                if dialog._failure_mode:
                    dialog.force_close()
                else:
                    dialog.finish_cancel()
            return
        display_text, tooltip_detail = _split_preview_status(message)
        self.preview_status_label.setStyleSheet(
            "color: #b45309; font-size: 12px;"
            if display_text.startswith("⚠")
            else MUTED_TEXT_STYLE
        )
        self.preview_status_label.setText(display_text)
        self.preview_status_label.setToolTip(
            _preview_tooltip_with_log(self, ok, message, tooltip_detail)
        )
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog) and dialog.isVisible():
            if ok:
                dialog.finish_success()
            elif message == "试听已取消" or _looks_like_missing_preview_dep(message):
                dialog.finish_cancel()
            else:
                dialog.show_failure(message, log_path=self._preview_log_path())

    def _on_preview_worker_finished(
        self,
        worker: _VoicePreviewWorker | None = None,
        generation: int | None = None,
    ) -> None:
        if not _qvariant_alive(self):
            return
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        self._preview_worker = None
        if hasattr(self, "preview_voice_btn"):
            self.preview_voice_btn.setText("试听当前声音")
        dialog = self._preview_progress_dialog
        if (
            dialog is not None
            and _qvariant_alive(dialog)
            and dialog.isVisible()
            and not dialog._failure_mode
            and dialog._state in ("running", "ending")
        ):
            dialog.force_close()
        if self._pending_retry_voice_preview:
            self._pending_retry_voice_preview = False
            QTimer.singleShot(0, self._retry_voice_preview_after_install)

    def _stop_preview_worker(self, *, reason: str = "user") -> None:
        worker = self._preview_worker
        self._pending_install_needed = None
        self._pending_retry_voice_preview = False
        if hasattr(self, "preview_voice_btn"):
            self.preview_voice_btn.setText("试听当前声音")
        if worker is None:
            return
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog) and dialog.isVisible():
            if dialog._failure_mode:
                dialog.force_close()
            else:
                dialog.set_ending("正在结束当前语音合成，请稍候…")
        _request_worker_stop(worker, reason=reason)

    def _stop_freeze_worker(self) -> None:
        self._freeze_generation += 1
        worker = self._freeze_worker
        self._freeze_worker = None
        if worker is not None:
            with contextlib.suppress(RuntimeError):
                worker.request_cancel()
        self._pending_freeze_voice_id = None
        self._pending_freeze_recipe_digest = ""
        self._pending_freeze_audio = None
        self._pending_freeze_features_dir = None
        if hasattr(self, "next_btn") and _qvariant_alive(self.next_btn):
            self.next_btn.setEnabled(True)
        if hasattr(self, "prev_btn") and _qvariant_alive(self.prev_btn):
            self.prev_btn.setEnabled(True)
        dialog = self._freeze_progress_dialog
        self._freeze_progress_dialog = None
        if dialog is not None and _qvariant_alive(dialog):
            dialog.force_close()

    def _launch_step3_freeze(
        self,
        pack: VoicePack,
        *,
        audio: Any,
        features_dir: Path,
        recipe_digest: str,
        reuse_dialog: _VoiceFreezeProgressDialog | None = None,
    ) -> None:
        self._pending_freeze_voice_id = pack.id
        self._pending_freeze_recipe_digest = recipe_digest
        self._pending_freeze_audio = audio
        self._pending_freeze_features_dir = features_dir
        self._freeze_generation += 1
        generation = self._freeze_generation
        self.next_btn.setEnabled(False)
        self.prev_btn.setEnabled(False)

        dialog = reuse_dialog
        if dialog is None or not _qvariant_alive(dialog):
            dialog = _VoiceFreezeProgressDialog(self)
            dialog.cancel_requested.connect(self._on_step3_freeze_cancel_requested)
            dialog.retry_requested.connect(self._on_step3_freeze_retry_requested)
            self._freeze_progress_dialog = dialog
            dialog.show()
        else:
            dialog.reset_for_retry()

        synth_provider = getattr(self.voice_picker, "_synthesizer_provider", None)
        shared_engine = synth_provider() if callable(synth_provider) else None
        worker = _VoiceFreezeWorker(
            pack,
            audio_config=audio,
            features_dir=features_dir,
            shared_engine=shared_engine,
            hardware_report=getattr(self.voice_picker, "_hardware_report", None),
            parent=None,
        )
        _ACTIVE_FREEZE_WORKERS.add(worker)
        worker.finished.connect(lambda w=worker: _ACTIVE_FREEZE_WORKERS.discard(w))
        worker.progress_changed.connect(
            lambda ev, w=worker, g=generation: self._on_step3_freeze_progress(ev, w, g)
        )
        worker.freeze_finished.connect(
            lambda ok, cancelled, res, err, w=worker, g=generation: self._on_step3_freeze_finished(
                ok, cancelled, res, err, w, g
            )
        )
        self._freeze_worker = worker
        worker.start()

    def _on_step3_freeze_cancel_requested(self) -> None:
        worker = self._freeze_worker
        if worker is not None and worker.isRunning():
            with contextlib.suppress(RuntimeError):
                worker.request_cancel()
            return
        self._stop_freeze_worker()

    def _on_step3_freeze_retry_requested(self) -> None:
        voice_id = self._pending_freeze_voice_id
        if (
            not voice_id
            or self._pending_freeze_audio is None
            or self._pending_freeze_features_dir is None
        ):
            self._stop_freeze_worker()
            return
        pack = self.repo.get_voice_pack(voice_id)
        if pack is None:
            self._stop_freeze_worker()
            return
        self._launch_step3_freeze(
            pack,
            audio=self._pending_freeze_audio,
            features_dir=self._pending_freeze_features_dir,
            recipe_digest=self._pending_freeze_recipe_digest,
            reuse_dialog=self._freeze_progress_dialog,
        )

    def _on_step3_freeze_progress(
        self,
        event: Any,
        worker: _VoiceFreezeWorker,
        generation: int,
    ) -> None:
        if not _qvariant_alive(self) or worker is not self._freeze_worker:
            return
        if generation != self._freeze_generation:
            return
        dialog = self._freeze_progress_dialog
        if dialog is not None and _qvariant_alive(dialog):
            dialog.apply_event(event)

    def _on_step3_freeze_finished(
        self,
        ok: bool,
        cancelled: bool,
        result: Any,
        error_message: str,
        worker: _VoiceFreezeWorker,
        generation: int,
    ) -> None:
        if not _qvariant_alive(self) or worker is not self._freeze_worker:
            return
        if generation != self._freeze_generation:
            return
        self._freeze_worker = None
        dialog = self._freeze_progress_dialog
        voice_id = self._pending_freeze_voice_id
        recipe_digest = self._pending_freeze_recipe_digest
        self.next_btn.setEnabled(True)
        self.prev_btn.setEnabled(True)
        if cancelled:
            self._pending_freeze_voice_id = None
            self._pending_freeze_recipe_digest = ""
            self._pending_freeze_audio = None
            self._pending_freeze_features_dir = None
            if dialog is not None and _qvariant_alive(dialog):
                dialog.finish_cancel()
            self._freeze_progress_dialog = None
            self.preview_status_label.setText("已取消固定声线固化，原有声音未改动。")
            return
        if not ok or not isinstance(result, dict):
            msg = error_message or "固化固定声线失败，请重试。"
            if dialog is not None and _qvariant_alive(dialog):
                dialog.show_failure(msg)
            self.preview_status_label.setText(msg)
            return
        ref_dict = result.get("feature_ref_dict")
        if (
            not voice_id
            or not isinstance(ref_dict, dict)
            or self._current_step != 3
            or self.voice_picker.selected_voice_id() != voice_id
        ):
            self._pending_freeze_voice_id = None
            self._pending_freeze_recipe_digest = ""
            self._pending_freeze_audio = None
            self._pending_freeze_features_dir = None
            if dialog is not None and _qvariant_alive(dialog):
                dialog.force_close()
            self._freeze_progress_dialog = None
            return
        updated = self.repo.update_voice_pack_frozen_profile(
            voice_id,
            DEFAULT_ENGINE_FAMILY,
            ref_dict,
            expected_recipe_digest=recipe_digest or None,
        )
        self._pending_freeze_voice_id = None
        self._pending_freeze_recipe_digest = ""
        self._pending_freeze_audio = None
        self._pending_freeze_features_dir = None
        if updated is None:
            if dialog is not None and _qvariant_alive(dialog):
                dialog.show_failure("声线在固化期间已发生变化或被删除，请重试。")
            return
        if dialog is not None and _qvariant_alive(dialog):
            dialog.finish_success()
        self._freeze_progress_dialog = None
        reused = bool(result.get("reused_preview", False))
        InfoBar.success(
            title="固定声线已就绪",
            content=(
                "已复用当前试听特征并固化固定声线。"
                if reused
                else "已提取并固化固定声线。"
            ),
            position=InfoBarPosition.TOP,
            parent=self,
        )
        self._selected_voice_id = voice_id
        self._go_to_step(4)

    def hideEvent(self, event) -> None:  # noqa: N802
        self._stop_freeze_worker()
        self._stop_preview_worker(reason="window_close")
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog):
            dialog.force_close()
        super().hideEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._stop_freeze_worker()
        self._stop_preview_worker(reason="window_close")
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog):
            dialog.force_close()
        super().closeEvent(event)

    def _on_pitch_slider_changed(self, slider_val: int) -> None:
        self._pitch_shift = slider_val / 2.0
        self.pitch_value_label.setText(
            f"{self._pitch_shift:+.1f} 半音" if self._pitch_shift != 0 else "0.0 半音"
        )

    def set_pitch_shift(self, value: float) -> None:
        clamped = max(-6.0, min(6.0, value))
        self.pitch_slider.setValue(int(round(clamped * 2.0)))

    def _go_to_step(self, step: int) -> None:
        next_step = max(self._min_step(), min(_REVIEW_STEP, step))
        if next_step != 3:
            self._stop_freeze_worker()
            self._stop_preview_worker()
        self._current_step = next_step
        self.stack.setCurrentIndex(self._current_step)
        if self._current_step == 2:
            self._suggest_vault_name_for_persona()
        if self._current_step == 0:
            self.prev_btn.setVisible(False)
            self.next_btn.setVisible(False)
            self.prev_btn.setEnabled(False)
            self.next_btn.setEnabled(False)
            self.quick_finish_btn.setVisible(False)
            self.go_live_btn.setVisible(False)
        else:
            self.prev_btn.setVisible(True)
            self.next_btn.setVisible(True)
            self.prev_btn.setEnabled(self._current_step > self._min_step())
            self.next_btn.setEnabled(True)
            is_review = self._current_step == _REVIEW_STEP
            self.next_btn.setText("保存" if is_review else "下一步")
            self.quick_finish_btn.setVisible(not is_review)
            self.go_live_btn.setVisible(is_review and self._go_live_connected())

        for idx, lbl in enumerate(self._step_labels):
            if idx < self._min_step():
                continue
            if idx == self._current_step:
                lbl.setStyleSheet(
                    "background-color: #dbeafe; color: #1d4ed8; "
                    "font-weight: 600; border-radius: 6px;"
                )
            elif idx < self._current_step:
                lbl.setStyleSheet("background-color: #ecfdf5; color: #047857; border-radius: 6px;")
            else:
                lbl.setStyleSheet("background-color: #f3f4f6; color: #6b7280; border-radius: 6px;")

        if self._current_step == _REVIEW_STEP:
            self._update_summary()

    def _go_live_connected(self) -> bool:
        try:
            return self.receivers(_GO_LIVE_SIGNAL) > 0
        except (RuntimeError, TypeError):
            return False

    def _update_summary(self) -> None:
        staged = self._staged_import or {}
        staged_persona = staged.get("persona")
        staged_voice = staged.get("voice_pack")
        staged_vault = staged.get("vault")
        persona = None
        if staged_persona is not None and self._selected_persona_id == staged_persona.id:
            persona = staged_persona
        elif self._selected_persona_id:
            persona = self.repo.get_persona(self._selected_persona_id)
        vault = None
        if staged_vault is not None and self._selected_vault_id == STAGED_VAULT_ID:
            vault = staged_vault
        elif self._selected_vault_id:
            vault = self.repo.get_long_term_vault(self._selected_vault_id)
        voice = None
        if staged_voice is not None and self._selected_voice_id == STAGED_VOICE_ID:
            voice = staged_voice
        elif self._selected_voice_id and self._selected_voice_id != STAGED_VOICE_ID:
            voice = self.repo.get_voice_pack(self._selected_voice_id)

        persona_name = persona.name if persona else "未选择"
        if vault is None:
            vault_name = "未选择"
        elif isinstance(vault, dict):
            vault_name = f"{vault.get('name', '未命名')}（导入待保存）"
        else:
            vault_name = vault.filename
        voice_name = voice.name if voice else self._selected_voice_id
        consol_model = self.selected_consolidation_model() or CONSOLIDATION_FOLLOW_GLOBAL_HINT
        pitch_text = (
            f"{self._pitch_shift:+.1f} 半音" if self._pitch_shift != 0 else "0.0 半音（原声）"
        )

        if not self.preset_name_input.text().strip() and persona:
            self.preset_name_input.setText(persona.name)
            self._auto_preset_name = persona.name

        size_text = short_term_size_label(self.selected_short_term_max_kb())
        self.summary_label.setText(
            f"人设：{persona_name}\n"
            f"长期记忆库：{vault_name}\n"
            f"记忆自动整理：每聊{size_text}（整理用 AI：{consol_model}）\n"
            f"声线：{voice_name}\n"
            f"音调微调：{pitch_text}"
        )

    def _on_prev(self) -> None:
        if self._current_step <= 0:
            return
        self._go_to_step(self._current_step - 1)

    def _autosave_typed_persona(self) -> bool:
        """Save a persona typed into the embedded editor instead of silently dropping it.

        Returns False only when saving failed (the user stays on this step).
        """
        if self.persona_editor_scroll.isHidden():
            return True
        name = self.persona_editor.name_edit.text().strip()
        if not name:
            return True
        lowered = name.casefold()
        current_id = self.persona_editor._current_id
        for existing in self.repo.list_personas():
            if existing.id != current_id and existing.name.strip().casefold() == lowered:
                InfoBar.warning(
                    title="名称重复",
                    content=f"已存在同名人设「{existing.name}」，请换一个名字避免混淆。",
                    position=InfoBarPosition.TOP,
                    parent=self,
                )
                return False
        try:
            # Emits persona_saved -> _on_new_persona_saved selects the new persona.
            if self.persona_editor._on_save() is False:
                return False
        except Exception as exc:
            logger.warning("Wizard persona autosave failed: %s", exc)
            InfoBar.error(
                title="人设没能保存",
                content=friendly_error_zh(exc),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return False
        return True

    def _complete_step(self, step: int) -> bool:
        """Validate and commit one step (no navigation). False keeps the user there."""
        if step == 1:
            if not self._autosave_typed_persona():
                return False
            if not self._selected_persona_id:
                InfoBar.warning(
                    title="请选择人设",
                    content="请先选择一个已有角色人设，或点「＋ 创建新人设」。",
                    position=InfoBarPosition.TOP,
                    parent=self,
                )
                return False
            return True

        if step == 2:
            self._suggest_vault_name_for_persona()
            # Typed a new blank vault but didn't press 「创建并使用」: create it now
            # instead of linking the preset to another character's memory library.
            if (
                self.vault_picker.has_pending_create()
                and not self.vault_picker.commit_pending_create()
            ):
                InfoBar.warning(
                    title="新记忆库还没建好",
                    content=f"请检查记忆库名称，或切回「{EXISTING_MODE_LABEL}」。",
                    position=InfoBarPosition.TOP,
                    parent=self,
                )
                return False
            selected_vault = self.vault_picker.selected_vault_id()
            if not selected_vault:
                InfoBar.warning(
                    title="请选择记忆库",
                    content="请新建一个专属记忆库，或选择一个已有的记忆库。",
                    position=InfoBarPosition.TOP,
                    parent=self,
                )
                return False
            self._selected_vault_id = selected_vault
            return True

        if step == 3:
            self._selected_voice_id = self.voice_picker.selected_voice_id()
            return True
        return True

    def _on_next(self) -> None:
        if self._current_step == 3:
            if self._freeze_worker is not None and self._freeze_worker.isRunning():
                dialog = self._freeze_progress_dialog
                if dialog is not None and _qvariant_alive(dialog) and dialog.isVisible():
                    dialog.raise_()
                return
            voice_id = self.voice_picker.selected_voice_id()
            self._selected_voice_id = voice_id
            if voice_id and voice_id != STAGED_VOICE_ID:
                pack = self.repo.get_voice_pack(voice_id)
                if pack is not None:
                    pack = self.repo.resolve_voice_pack_references(pack)
                    cfg = self.repo.load_config()
                    synth_provider = getattr(self.voice_picker, "_synthesizer_provider", None)
                    shared_engine = synth_provider() if callable(synth_provider) else None
                    state = _inspect_frozen_voice_state(
                        self.repo,
                        cfg.audio,
                        pack,
                        shared_engine=shared_engine,
                    )
                    status = state.get("status")
                    if status == "unrecoverable_missing_files":
                        InfoBar.error(
                            title="无法使用该声线",
                            content=str(
                                state.get("message")
                                or "参考音频原件缺失且无可用的固定声线特征。"
                            ),
                            position=InfoBarPosition.TOP,
                            parent=self,
                        )
                        return
                    if status != "already_frozen":
                        from openvts_live.storage.voice_assets import (
                            file_sha256,
                            is_valid_effective_wav,
                            verify_effective_denoised_media,
                        )

                        bundle_dir: Path | None = None
                        with contextlib.suppress(ValueError):
                            bundle_dir = self.repo.voice_bundle_dir(pack.id)
                        cache_root = (
                            self.repo.base_dir / "cache" / "reference_denoise"
                        ).resolve()

                        for track in pack.tracks:
                            try:
                                w_val = float(getattr(track, "weight", 0.0) or 0.0)
                            except (TypeError, ValueError):
                                w_val = 0.0
                            if (
                                track.source_type != VoiceTrackSourceType.FILES
                                or w_val <= 0.0
                                or not bool(getattr(track, "denoise", True))
                            ):
                                continue
                            eff_paths = [p for p in (track.file_paths or ()) if p]
                            if not eff_paths or not all(
                                is_valid_effective_wav(p) for p in eff_paths
                            ):
                                InfoBar.warning(
                                    title="参考音频降噪未就绪",
                                    content=(
                                        "当前声线已开启降噪，但有效 24kHz 单声道 WAV "
                                        "尚未就绪或格式无效；请先在声音编辑器完成降噪"
                                        "或改用原始文件。"
                                    ),
                                    position=InfoBarPosition.TOP,
                                    parent=self,
                                )
                                return
                            if status == "needs_freeze":
                                orig_paths = list(track.original_file_paths or ())
                                verified_eff_resolved: set[Path] = set()
                                if bundle_dir is not None and track.managed_media:
                                    for entry in track.managed_media:
                                        if not isinstance(entry, dict):
                                            continue
                                        verified = verify_effective_denoised_media(
                                            bundle_dir, entry
                                        )
                                        if verified is not None:
                                            with contextlib.suppress(OSError):
                                                verified_eff_resolved.add(verified.resolve())

                                for idx, ep in enumerate(eff_paths):
                                    ep_path = Path(ep)
                                    try:
                                        ep_resolved = ep_path.resolve()
                                    except OSError:
                                        ep_resolved = ep_path
                                    if ep_resolved in verified_eff_resolved:
                                        continue
                                    try:
                                        in_cache = cache_root in ep_resolved.parents
                                    except OSError:
                                        in_cache = False
                                    if in_cache:
                                        continue
                                    if idx < len(orig_paths) and orig_paths[idx]:
                                        op_path = Path(orig_paths[idx])
                                        if (
                                            op_path.is_file()
                                            and ep_path.is_file()
                                            and file_sha256(op_path) == file_sha256(ep_path)
                                        ):
                                            InfoBar.warning(
                                                title="参考音频尚未降噪",
                                                content=(
                                                    "当前声线开启了降噪，但引用的是未处理的原始文件；"
                                                    "请先在声音编辑器完成降噪或取消勾选降噪后再继续。"
                                                ),
                                                position=InfoBarPosition.TOP,
                                                parent=self,
                                            )
                                            return
                    if status == "needs_freeze":
                        self._launch_step3_freeze(
                            pack,
                            audio=cfg.audio,
                            features_dir=Path(state["features_dir"]),
                            recipe_digest=str(state.get("recipe_digest") or ""),
                        )
                        return
                    if status == "no_model":
                        note = str(state.get("message") or "").strip()
                        if note:
                            InfoBar.info(
                                title="已跳过固定声线提取",
                                content=note,
                                position=InfoBarPosition.TOP,
                                parent=self,
                            )
            self._go_to_step(4)
            return

        if self._current_step in (1, 2):
            if self._complete_step(self._current_step):
                self._go_to_step(self._current_step + 1)
            return

        self._on_save_preset()

    def _on_choose_create(self) -> None:
        self.reset_wizard()
        self._go_to_step(1)

    def choose_create(self) -> None:
        self._on_choose_create()

    def choose_import(self) -> None:
        self._on_choose_import()

    def _on_choose_import(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "导入预设文件",
            "",
            "预设文件 (*.preset.yaml *.yaml *.yml);;所有文件 (*)",
        )
        if file_path:
            self.import_from_file(file_path)

    def import_from_file(self, path: str | Path, *, review: bool = False) -> bool:
        """Parse a .preset.yaml bundle and pre-fill the wizard.

        Continues at Step 1 by default; ``review=True`` (header 「从文件导入…」) jumps to
        the review step, stopping at the first step that still needs the user.
        """
        try:
            bundle = self.repo.parse_preset_bundle(path)
            self._apply_import_bundle(bundle)
        except Exception as exc:
            InfoBar.warning(
                title="导入失败",
                content=str(exc),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return False
        self._go_to_step(1)
        self.mark_clean()
        if review:
            self.quick_finish()
        return True

    @staticmethod
    def _unique_import_name(base: str, existing: list[str]) -> str:
        taken = {name.strip().lower() for name in existing if name.strip()}
        candidate = f"{base}（导入）"
        suffix = 2
        while candidate.lower() in taken:
            candidate = f"{base}（导入{suffix}）"
            suffix += 1
        return candidate

    def _apply_import_bundle(self, bundle: dict[str, Any]) -> None:
        preset_meta = bundle["preset"]
        staged_persona: RolePersona | None = None
        staged_voice: VoicePack | None = None
        staged_vault: dict[str, Any] | None = None
        persona_id: str | None = None
        voice_id: str | None = None
        vault_id: str | None = None

        if bundle.get("persona") is not None:
            persona_data = bundle["persona"]
            unique_name = self._unique_import_name(
                str(persona_data["name"]),
                [item.name for item in self.repo.list_personas()],
            )
            staged_persona = RolePersona.model_validate(
                {
                    **persona_data,
                    "id": self.repo.generate_id("persona"),
                    "name": unique_name,
                    "is_builtin": False,
                }
            )
            persona_id = staged_persona.id
        elif preset_meta.get("persona_id"):
            existing_persona = self.repo.get_persona(str(preset_meta["persona_id"]))
            if existing_persona is not None:
                persona_id = existing_persona.id

        staged_voice_assets = bundle.get("portable_voice_assets")
        if bundle.get("voice_pack") is not None:
            voice_data = bundle["voice_pack"]
            raw_pack = VoicePack.model_validate(voice_data)
            preserved_tracks = [
                track.model_copy(
                    update={
                        "index": idx,
                        "file_paths": []
                        if track.source_type == VoiceTrackSourceType.FILES
                        else list(track.file_paths),
                        "original_file_paths": []
                        if track.source_type == VoiceTrackSourceType.FILES
                        else list(track.original_file_paths),
                    }
                )
                for idx, track in enumerate(
                    track
                    for track in raw_pack.tracks
                    if (
                        (track.source_type == VoiceTrackSourceType.BUILTIN and track.voice_id)
                        or track.source_type == VoiceTrackSourceType.FILES
                    )
                )
            ]
            unique_voice_name = self._unique_import_name(
                raw_pack.name,
                [item.name for item in self.repo.list_voice_pack_summaries()],
            )
            from openvts_live.storage.voice_vectors import sanitize_engine_vector_profiles

            staged_voice = VoicePack(
                id=self.repo.generate_id("voice"),
                name=unique_voice_name,
                is_builtin=False,
                gender=raw_pack.gender,
                target_vocal_register=getattr(raw_pack, "target_vocal_register", None),
                description=raw_pack.description,
                tracks=preserved_tracks,
                frozen_profiles={
                    str(k): dict(v)
                    for k, v in (raw_pack.frozen_profiles or {}).items()
                    if isinstance(v, dict)
                },
                engine_vector_profiles=sanitize_engine_vector_profiles(
                    getattr(raw_pack, "engine_vector_profiles", None)
                ),
                icl_anchor=(
                    dict(raw_pack.icl_anchor)
                    if isinstance(raw_pack.icl_anchor, dict)
                    else None
                ),
            )
            voice_id = STAGED_VOICE_ID
        elif preset_meta.get("voice_pack_id"):
            existing_voice = self.repo.get_voice_pack(str(preset_meta["voice_pack_id"]))
            if existing_voice is not None:
                voice_id = existing_voice.id

        if bundle.get("vault") is not None:
            vault_data = bundle["vault"]
            existing_vault_keys = [item.id for item in self.repo.list_long_term_vaults()]
            vault_key = suggest_unique_vault_name(str(vault_data["name"]), existing_vault_keys)
            staged_vault = {
                "name": vault_key,
                "description": str(vault_data.get("description", "")),
                "facts": [dict(fact) for fact in vault_data.get("facts", [])],
                "viewers": [dict(viewer) for viewer in vault_data.get("viewers", [])],
            }
            vault_id = STAGED_VAULT_ID
        elif preset_meta.get("long_term_vault_id"):
            existing_vault = self.repo.get_long_term_vault(str(preset_meta["long_term_vault_id"]))
            if existing_vault is not None:
                vault_id = existing_vault.id

        self._staged_import = {
            "persona": staged_persona,
            "voice_pack": staged_voice,
            "portable_voice_assets": staged_voice_assets,
            "vault": staged_vault,
        }

        self.preset_name_input.setText(str(preset_meta["name"]))
        self.set_short_term_max_kb(
            int(preset_meta.get("short_term_max_kb", DEFAULT_SHORT_TERM_MAX_KB))
        )
        self._refresh_consol_models(
            selected=str(preset_meta.get("consolidation_model_override") or "") or None
        )
        self.set_pitch_shift(float(preset_meta.get("pitch_shift", 0.0)))
        self._imported_speed = max(0.5, min(2.0, float(preset_meta.get("speed", 1.0))))
        self._imported_notes = str(preset_meta.get("notes", "") or "")

        if persona_id:
            self._selected_persona_id = persona_id
        else:
            self._selected_persona_id = None
        self._refresh_personas()

        self.vault_picker.clear_staged_vault()
        if staged_vault is not None:
            self.vault_picker.set_staged_vault(
                str(staged_vault["name"]),
                description=str(staged_vault.get("description", "")),
                facts_count=len(staged_vault.get("facts", [])),
                viewers_count=len(staged_vault.get("viewers", [])),
            )
        elif vault_id:
            self.vault_picker.refresh()
            self.vault_picker.select_vault(vault_id)
        else:
            self.vault_picker.refresh()
        self._selected_vault_id = self.vault_picker.selected_vault_id()

        self.voice_picker.clear_staged_voice()
        if staged_voice is not None:
            self.voice_picker.set_staged_voice(staged_voice)
            self.voice_picker.select_voice(STAGED_VOICE_ID)
        elif voice_id:
            self.voice_picker.select_voice(voice_id)
        else:
            self.voice_picker.refresh()
        self._selected_voice_id = self.voice_picker.selected_voice_id()

    def _on_save_and_go_live(self) -> None:
        self._on_save_preset(go_live=True)

    def _on_save_preset(self, *, go_live: bool = False) -> None:
        self._stop_preview_worker()
        name = self.preset_name_input.text().strip()
        if not name:
            InfoBar.warning(
                title="请填写预设名称",
                content="请给这个预设起一个好记的名字。",
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return
        lowered = name.lower()
        for existing in self.repo.list_presets():
            if existing.name.strip().lower() == lowered:
                InfoBar.warning(
                    title="名称重复",
                    content=f"已存在同名预设「{existing.name}」，请换一个名字避免混淆。",
                    position=InfoBarPosition.TOP,
                    parent=self,
                )
                return
        if not self._selected_persona_id or not self._selected_vault_id:
            return

        staged = self._staged_import or {}
        staged_persona = staged.get("persona")
        staged_voice = staged.get("voice_pack")
        staged_vault = staged.get("vault")
        created_persona_id: str | None = None
        created_voice_id: str | None = None
        created_vault_id: str | None = None
        persona_id = self._selected_persona_id
        voice_id = self._selected_voice_id
        vault_id = self._selected_vault_id

        override = self.selected_consolidation_model()
        try:
            if (
                staged_persona is not None
                and persona_id == staged_persona.id
                and self.repo.get_persona(persona_id) is None
            ):
                self.repo.save_persona(staged_persona)
                created_persona_id = persona_id
            if self.repo.get_persona(persona_id) is None:
                raise ValueError("所选人设不存在，请重新选择。")

            if voice_id == STAGED_VOICE_ID:
                if staged_voice is None:
                    raise ValueError("导入声线数据缺失，请重新选择声线。")
                if self.repo.get_voice_pack(staged_voice.id) is None:
                    staged_voice_assets = staged.get("portable_voice_assets")
                    if staged_voice_assets:
                        staged_voice = self.repo.install_portable_voice_assets(
                            staged_voice, staged_voice_assets
                        )
                    self.repo.save_voice_pack(staged_voice)
                    created_voice_id = staged_voice.id
                voice_id = staged_voice.id
            elif not voice_id or self.repo.get_voice_pack(voice_id) is None:
                raise ValueError("所选声线不存在，请重新选择。")

            if vault_id == STAGED_VAULT_ID:
                if staged_vault is None:
                    raise ValueError("导入记忆库数据缺失，请重新选择记忆库。")
                imported_vault = self.repo.create_long_term_vault(
                    str(staged_vault["name"]),
                    description=str(staged_vault.get("description", "")),
                )
                created_vault_id = imported_vault.id
                self.repo.reset_vault_contents(
                    imported_vault.id,
                    description=str(staged_vault.get("description", "")),
                    facts=list(staged_vault.get("facts", [])),
                    viewers=list(staged_vault.get("viewers", [])),
                )
                vault_id = imported_vault.id
            elif self.repo.get_long_term_vault(vault_id) is None:
                raise ValueError("所选记忆库不存在，请重新选择。")

            preset = CharacterPreset(
                id=self.repo.generate_id("preset"),
                name=name,
                persona_id=persona_id,
                voice_pack_id=voice_id,
                long_term_vault_id=vault_id,
                pitch_shift=self._pitch_shift,
                speed=self._imported_speed,
                short_term_max_kb=self.selected_short_term_max_kb(),
                consolidation_model_override=override,
                notes=self._imported_notes,
            )
            self.repo.save_preset(preset)
        except Exception as exc:
            if created_vault_id is not None:
                with contextlib.suppress(Exception):
                    self.repo.delete_long_term_vault(created_vault_id, force=True)
            if created_voice_id is not None:
                with contextlib.suppress(Exception):
                    self.repo.delete_voice_pack(created_voice_id)
            if created_persona_id is not None:
                with contextlib.suppress(Exception):
                    self.repo.delete_persona(created_persona_id)
            InfoBar.error(
                title="保存失败",
                content=str(exc),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return

        self._staged_import = None
        self._created_vault_ids = []
        self.vault_picker.clear_staged_vault()
        self.voice_picker.clear_staged_voice()
        self.mark_clean()
        # The host page hides this wizard on preset_saved and shows the
        # confirmation (with 「立即开播」) on the visible home page instead.
        self.preset_saved.emit(preset)
        if go_live:
            self.preset_saved_and_go_live.emit(preset)


__all__ = [
    "CONSOLIDATION_FOLLOW_GLOBAL_HINT",
    "CONSOLIDATION_FOLLOW_GLOBAL_TEXT",
    "QUICK_FINISH_TEXT",
    "SAVE_AND_GO_LIVE_TEXT",
    "PresetWizardWidget",
    "short_term_size_label",
    "short_term_size_tooltip",
]
