"""5-step guided CharacterPreset creation wizard reusing single-source library widgets."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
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
    VoiceTrack,
    VoiceTrackSourceType,
    suggest_unique_vault_name,
)
from openvts_live.models.config import collect_available_llm_models
from openvts_live.storage.repository import AssetRepository
from openvts_live.storage.voicemixer_catalog import DEFAULT_FEMALE_VOICE_ID
from openvts_live.ui.theme import (
    CHECKABLE_BUTTON_STYLE,
    MUTED_TEXT_STYLE,
    SUBTITLE_TEXT_STYLE,
    TITLE_TEXT_STYLE,
    make_card,
)
from openvts_live.ui.widgets.friendly_errors import friendly_error_zh
from openvts_live.ui.widgets.mini_wizards import WizardChoiceStep
from openvts_live.ui.widgets.persona_editor import PersonaEditorWidget
from openvts_live.ui.widgets.vault_picker import STAGED_VAULT_ID, LongTermVaultPickerWidget
from openvts_live.ui.widgets.voice_picker import (
    _ACTIVE_PREVIEW_WORKERS,
    STAGED_VOICE_ID,
    VoicePickerWidget,
    _VoicePreviewWorker,
)

logger = get_logger("ui.wizard")

STEP_LABELS: tuple[str, ...] = (
    "1. 创建方式",
    "2. 选择人设",
    "3. 记忆设置",
    "4. 声音与音调",
    "5. 确认保存",
)


class PresetWizardWidget(QWidget):
    """5-step wizard creating a CharacterPreset from independent assets."""

    preset_saved = Signal(object)
    cancelled = Signal()

    def __init__(
        self,
        repo: AssetRepository,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.repo = repo
        self._current_step = 0
        self._selected_persona_id: str | None = None
        self._selected_vault_id: str | None = None
        self._selected_voice_id: str = DEFAULT_FEMALE_VOICE_ID
        self._pitch_shift: float = 0.0
        self._imported_speed: float = 1.0
        self._imported_notes: str = ""
        self._staged_import: dict[str, Any] | None = None
        self._preview_worker: _VoicePreviewWorker | None = None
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

        self.cancel_btn = PushButton("返回预设列表", self)
        self.cancel_btn.clicked.connect(self.cancelled.emit)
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
        self.next_btn = PrimaryPushButton("下一步", self)
        self.next_btn.clicked.connect(self._on_next)
        footer.addWidget(self.next_btn)
        root.addLayout(footer)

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
        limit_lbl.setToolTip("聊满对应文字量后自动整理成长期记忆（例如 32K 约 3 万字）")
        limit_row.addWidget(limit_lbl)
        self._short_term_kb_group = QButtonGroup(self)
        self.short_term_kb_buttons: dict[int, PushButton] = {}
        for size_kb in SHORT_TERM_SIZE_OPTIONS_KB:
            btn = PushButton(f"{size_kb}K", mem_card)
            btn.setCheckable(True)
            btn.setStyleSheet(CHECKABLE_BUTTON_STYLE)
            btn.setChecked(size_kb == DEFAULT_SHORT_TERM_MAX_KB)
            btn.setToolTip(f"每攒满约 {size_kb}KB 对话文字自动整理一次")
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
            "聊满对应文字量后会自动整理进长期记忆。此处选了具体模型时优先用它；"
            "选「跟随全局」则使用「设置 → 大模型」里配置的模型。",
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
        self._selected_vault_id = self.vault_picker.selected_vault_id()
        self.voice_picker.refresh()
        self.voice_picker.select_voice(DEFAULT_FEMALE_VOICE_ID)
        self._go_to_step(0)

    def current_step(self) -> int:
        return self._current_step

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
        self.consol_model_combo.addItem("跟随全局", None)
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
        if self._preview_worker is not None and self._preview_worker.isRunning():
            self._stop_preview_worker()
            self.preview_status_label.setText("试听已取消")
            return
        pack = self._resolve_preview_voice_pack()
        if pack is None:
            self.preview_status_label.setText("请先选择一个声线")
            return
        cfg = self.repo.load_config()
        headless = os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"
        self.preview_voice_btn.setText("停止试听")
        self.preview_status_label.setText("正在生成并试听…")
        worker = _VoicePreviewWorker(
            pack,
            models_dir=cfg.audio.tts_runtime_dir,
            output_device=cfg.audio.output_device or None,
            headless=headless,
            pitch_shift=self._pitch_shift,
            speed=self._imported_speed,
            preview_text="你好，这是当前声线和音调的试听效果。",
            parent=None,
        )
        _ACTIVE_PREVIEW_WORKERS.add(worker)
        worker.finished.connect(lambda w=worker: _ACTIVE_PREVIEW_WORKERS.discard(w))
        worker.finished_preview.connect(self._on_preview_finished)
        self._preview_worker = worker
        worker.start()

    def _on_preview_finished(self, ok: bool, message: str) -> None:
        del ok
        self._preview_worker = None
        self.preview_voice_btn.setText("试听当前声音")
        self.preview_status_label.setText(message)

    def _stop_preview_worker(self) -> None:
        worker = self._preview_worker
        self._preview_worker = None
        if hasattr(self, "preview_voice_btn"):
            self.preview_voice_btn.setText("试听当前声音")
        if worker is None:
            return
        with contextlib.suppress(RuntimeError, TypeError):
            worker.finished_preview.disconnect(self._on_preview_finished)
        worker.request_stop()
        if worker.isRunning() and not worker.wait(3000):
            logger.warning("Wizard voice preview worker still finishing after 3s; detaching.")
            worker.setParent(None)
            _ACTIVE_PREVIEW_WORKERS.add(worker)

    def hideEvent(self, event) -> None:  # noqa: N802
        self._stop_preview_worker()
        super().hideEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._stop_preview_worker()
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
        next_step = max(0, min(4, step))
        if next_step != 3:
            self._stop_preview_worker()
        self._current_step = next_step
        self.stack.setCurrentIndex(self._current_step)
        if self._current_step == 0:
            self.prev_btn.setVisible(False)
            self.next_btn.setVisible(False)
            self.prev_btn.setEnabled(False)
            self.next_btn.setEnabled(False)
        else:
            self.prev_btn.setVisible(True)
            self.next_btn.setVisible(True)
            self.prev_btn.setEnabled(self._current_step > 0)
            self.next_btn.setEnabled(True)
            self.next_btn.setText("保存预设" if self._current_step == 4 else "下一步")

        for idx, lbl in enumerate(self._step_labels):
            if idx == self._current_step:
                lbl.setStyleSheet(
                    "background-color: #dbeafe; color: #1d4ed8; "
                    "font-weight: 600; border-radius: 6px;"
                )
            elif idx < self._current_step:
                lbl.setStyleSheet("background-color: #ecfdf5; color: #047857; border-radius: 6px;")
            else:
                lbl.setStyleSheet("background-color: #f3f4f6; color: #6b7280; border-radius: 6px;")

        if self._current_step == 4:
            self._update_summary()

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
        consol_model = self.selected_consolidation_model() or "跟随全局"
        pitch_text = (
            f"{self._pitch_shift:+.1f} 半音" if self._pitch_shift != 0 else "0.0 半音（原声）"
        )

        if not self.preset_name_input.text().strip() and persona:
            self.preset_name_input.setText(persona.name)

        self.summary_label.setText(
            f"人设：{persona_name}\n"
            f"长期记忆库：{vault_name}\n"
            f"记忆自动整理：{self.selected_short_term_max_kb()}K（整理用 AI：{consol_model}）\n"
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
            self.persona_editor._on_save()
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

    def _on_next(self) -> None:
        if self._current_step == 1:
            if not self._autosave_typed_persona():
                return
            if not self._selected_persona_id:
                InfoBar.warning(
                    title="请选择人设",
                    content="请先选择一个已有角色人设，或点「＋ 创建新人设」。",
                    position=InfoBarPosition.TOP,
                    parent=self,
                )
                return
            self._go_to_step(2)
            return

        if self._current_step == 2:
            # Typed a new blank vault but didn't press 「创建并使用」: create it now
            # instead of linking the preset to another character's memory library.
            if (
                self.vault_picker.has_pending_create()
                and not self.vault_picker.commit_pending_create()
            ):
                InfoBar.warning(
                    title="新记忆库还没建好",
                    content="请检查记忆库名称，或切回「挂载已有记忆库」。",
                    position=InfoBarPosition.TOP,
                    parent=self,
                )
                return
            selected_vault = self.vault_picker.selected_vault_id()
            if not selected_vault:
                InfoBar.warning(
                    title="请选择记忆库",
                    content="请挂载已有记忆库，或先新建一个空白记忆库。",
                    position=InfoBarPosition.TOP,
                    parent=self,
                )
                return
            self._selected_vault_id = selected_vault
            self._go_to_step(3)
            return

        if self._current_step == 3:
            self._selected_voice_id = self.voice_picker.selected_voice_id()
            self._go_to_step(4)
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

    def import_from_file(self, path: str | Path) -> bool:
        """Parse a .preset.yaml bundle, pre-fill the wizard, and continue at Step 1."""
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

        if bundle.get("voice_pack") is not None:
            voice_data = bundle["voice_pack"]
            raw_pack = VoicePack.model_validate(voice_data)
            safe_tracks = [
                VoiceTrack(
                    index=idx,
                    source_type=track.source_type,
                    voice_id=track.voice_id,
                    file_paths=[],
                    weight=track.weight,
                )
                for idx, track in enumerate(
                    track
                    for track in raw_pack.tracks
                    if track.source_type == VoiceTrackSourceType.BUILTIN and track.voice_id
                )
            ]
            unique_voice_name = self._unique_import_name(
                raw_pack.name,
                [item.name for item in self.repo.list_voice_packs()],
            )
            staged_voice = VoicePack(
                id=self.repo.generate_id("voice"),
                name=unique_voice_name,
                is_builtin=False,
                gender=raw_pack.gender,
                description=raw_pack.description,
                tracks=safe_tracks,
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

    def _on_save_preset(self) -> None:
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
        self.vault_picker.clear_staged_vault()
        self.voice_picker.clear_staged_voice()
        # The host page hides this wizard on preset_saved and shows the
        # confirmation (with 「立即开播」) on the visible home page instead.
        self.preset_saved.emit(preset)


__all__ = ["PresetWizardWidget"]
