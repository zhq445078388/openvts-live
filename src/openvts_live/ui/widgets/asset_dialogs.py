"""Spacious edit dialogs and create-wizard wrappers for the card-gallery library pages."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from PySide6.QtCore import QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFontMetrics
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QScrollArea,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import InfoBar, InfoBarPosition, PrimaryPushButton, PushButton

from openvts_live.memory.categories import (
    MEMORY_CATEGORIES,
    memory_category_color,
    memory_category_label,
    normalize_memory_category,
)
from openvts_live.models.assets import (
    DEFAULT_SHORT_TERM_MAX_KB,
    SHORT_TERM_SIZE_OPTIONS_KB,
    CharacterPreset,
    EmotionDurationsConfig,
    FaceParamsConfig,
    LongTermVaultMeta,
    MBTIProfile,
    RolePersona,
    ThinkingHabitsConfig,
    VoiceGender,
    VoicePack,
    VoiceTrack,
    VoiceTrackSourceType,
)
from openvts_live.models.config import collect_available_llm_models
from openvts_live.storage.builtins import (
    reset_builtin_persona,
    reset_builtin_preset,
    reset_builtin_vault,
    reset_builtin_voice_pack,
)
from openvts_live.storage.repository import (
    AssetRepository,
    VaultAlreadyExistsError,
)
from openvts_live.storage.voicemixer_catalog import get_voicemixer_preset
from openvts_live.ui.theme import (
    BUILTIN_BANNER_STYLE,
    CHECKABLE_BUTTON_STYLE,
    MUTED_TEXT_STYLE,
    SUBTITLE_TEXT_STYLE,
    TITLE_TEXT_STYLE,
    make_card,
)
from openvts_live.ui.widgets.confirm import ask_confirm
from openvts_live.ui.widgets.copy_dialog import CopyAssetDialog, ask_save_before_continue
from openvts_live.ui.widgets.friendly_errors import friendly_error_zh, friendly_name_error_zh
from openvts_live.ui.widgets.mini_wizards import (
    DISCARD_TITLE,
    PersonaMiniWizardDialog,
    VaultMiniWizardDialog,
    VoiceMiniWizardDialog,
)
from openvts_live.ui.widgets.persona_editor import PersonaEditorWidget
from openvts_live.ui.widgets.voice_picker import VoiceMixerDialog
from openvts_live.ui.widgets.wizard import (
    CONSOLIDATION_FOLLOW_GLOBAL_HINT,
    CONSOLIDATION_FOLLOW_GLOBAL_TEXT,
    short_term_size_label,
    short_term_size_tooltip,
)

BUILTIN_HINT_TEXT = (
    "内置示例可以直接编辑并保存；点「拷贝」生成独立副本，"
    "点「还原出厂…」恢复出厂内容（会立即保存）。"
)
FACTORY_RESET_TITLE = "还原出厂内容（会立即保存）"
EXPORT_MEMORY_QUESTION = "导出预设时是否包含观众记忆和粉丝档案？"
MISSING_ASSET_LABEL = "（已删除，请重新选择）"


def ask_include_memory(parent: QWidget | None) -> bool | None:
    """Ask whether a preset export should embed fan memories / viewer profiles.

    Returns True (include), False (leave them out) or None (cancel the export).
    """
    box = QMessageBox(parent)
    box.setWindowTitle("导出预设")
    box.setIcon(QMessageBox.Icon.Question)
    box.setText(EXPORT_MEMORY_QUESTION)
    box.setInformativeText(
        "观众记忆和粉丝档案里可能有观众昵称、喜好等个人信息；分享给别人时建议不包含。"
    )
    exclude_btn = box.addButton("不包含（推荐分享时）", QMessageBox.ButtonRole.AcceptRole)
    include_btn = box.addButton("包含", QMessageBox.ButtonRole.DestructiveRole)
    cancel_btn = box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(exclude_btn)
    box.setEscapeButton(cancel_btn)
    box.exec()
    clicked = box.clickedButton()
    if clicked is include_btn:
        return True
    if clicked is exclude_btn:
        return False
    return None


class _DiscardGuardMixin:
    """Confirm before Cancel / Esc / window ✕ throws away edits (only when dirty).

    Programmatic ``close()`` (host teardown, tests) never prompts; ``accept()`` is
    never intercepted. Hosts implement :meth:`dirty_snapshot`.
    """

    _clean_snapshot: Any = None
    _bypass_discard_guard: bool = False

    def dirty_snapshot(self) -> Any:  # pragma: no cover - overridden
        return None

    def mark_clean(self) -> None:
        self._clean_snapshot = self.dirty_snapshot()

    def has_unsaved_changes(self) -> bool:
        try:
            return self.dirty_snapshot() != self._clean_snapshot
        except Exception:
            return False

    def reject(self) -> None:
        if (
            not self._bypass_discard_guard
            and self.isVisible()  # type: ignore[attr-defined]
            and self.has_unsaved_changes()
            and not ask_confirm(
                self,  # type: ignore[arg-type]
                DISCARD_TITLE,
                "关闭后，这次的修改不会保存。",
                confirm_text="放弃修改",
                cancel_text="继续编辑",
            )
        ):
            return
        super().reject()  # type: ignore[misc]

    def closeEvent(self, event) -> None:  # noqa: N802
        if event.spontaneous():
            super().closeEvent(event)  # type: ignore[misc]
            return
        self._bypass_discard_guard = True
        try:
            super().closeEvent(event)  # type: ignore[misc]
        finally:
            self._bypass_discard_guard = False

    def _resolve_unsaved_before(self, action: str, save: Callable[[], bool]) -> bool:
        """Before 「拷贝」/「导出」: offer 「保存并继续」/「使用已保存版本」/「取消」 when dirty."""
        if not self.isVisible() or not self.has_unsaved_changes():  # type: ignore[attr-defined]
            return True
        choice = ask_save_before_continue(self, action)  # type: ignore[arg-type]
        if choice == "cancel":
            return False
        if choice == "save":
            return save()
        return True


def _make_builtin_banner(parent: QWidget) -> QFrame:
    banner = QFrame(parent)
    banner.setObjectName("BuiltinBanner")
    banner.setStyleSheet(BUILTIN_BANNER_STYLE)
    layout = QHBoxLayout(banner)
    layout.setContentsMargins(12, 9, 12, 9)
    label = QLabel(BUILTIN_HINT_TEXT, banner)
    label.setWordWrap(True)
    label.setStyleSheet("color: #1d4ed8; font-size: 12px; background: transparent;")
    layout.addWidget(label, 1)
    banner.setVisible(False)
    return banner


def voice_gender_label(gender: VoiceGender) -> str:
    """Return the concise Chinese label for a voice pack gender."""
    if gender == VoiceGender.MALE:
        return "男声"
    if gender == VoiceGender.MIXED:
        return "混合"
    return "女声"


def voice_gender_from_label(label: str) -> VoiceGender:
    """Map the wizard gender selector text back to VoiceGender."""
    cleaned = label.strip()
    if "男" in cleaned:
        return VoiceGender.MALE
    if "中性" in cleaned or "混合" in cleaned:
        return VoiceGender.MIXED
    return VoiceGender.FEMALE


def voice_gender_option(gender: VoiceGender) -> str:
    """Return the wizard selector option text for a VoicePack gender."""
    if gender == VoiceGender.MALE:
        return "男声"
    if gender == VoiceGender.MIXED:
        return "中性"
    return "女声"


def voice_track_summary(pack: VoicePack) -> str:
    """Build a concise card subtitle summarizing the configured tracks of a pack."""
    labels: list[str] = []
    for track in pack.tracks:
        if track.source_type == VoiceTrackSourceType.BUILTIN and track.voice_id:
            entry = get_voicemixer_preset(track.voice_id)
            labels.append(entry.name if entry else track.voice_id)
        elif track.source_type == VoiceTrackSourceType.FILES:
            source_paths = list(
                getattr(track, "source_file_paths", None)
                or getattr(track, "original_file_paths", None)
                or getattr(track, "file_paths", None)
                or []
            )
            if source_paths:
                first = Path(source_paths[0]).name
                if len(source_paths) == 1:
                    labels.append(first)
                else:
                    labels.append(f"{first} 等 {len(source_paths)} 个文件")
    if not labels:
        return "尚未配置音色轨道，点击编辑打开混音器。"
    if len(labels) <= 2:
        return " + ".join(labels)
    return f"{labels[0]} + {labels[1]} 等 {len(labels)} 条音色"


def _split_tag_text(raw: str) -> list[str]:
    normalized = raw.replace("，", ",").replace("\n", ",")
    return [item.strip() for item in normalized.split(",") if item.strip()]


def _compose_persona_prompt(tagline: str, prompt: str) -> str:
    tagline = tagline.strip()
    prompt = prompt.strip()
    if tagline and not prompt.startswith(tagline):
        return f"{tagline}\n{prompt}".strip()
    return prompt or tagline


class PersonaWizardDialog(PersonaMiniWizardDialog):
    """Persona mini-wizard with the full PersonaEditorWidget embedded in Step 2."""

    persona_created = Signal(object)

    def __init__(
        self,
        repo: AssetRepository,
        parent: QWidget | None = None,
        *,
        skip_choice: bool = False,
    ) -> None:
        self.repo = repo
        self.editor: PersonaEditorWidget | None = None
        self.created_persona: RolePersona | None = None
        super().__init__(parent, skip_choice=skip_choice)
        editor = PersonaEditorWidget(repo, self)
        editor.reset_draft()
        editor.save_btn.setVisible(False)
        editor.set_mbti_visible(False)
        # Name and content filter are already asked in Step 1 (step-1 values win);
        # extra keywords typed here are merged with the Step-1 tags.
        editor.set_identity_fields_visible(
            False, traits_label="更多性格关键词（可选，会和第 1 步选的标签合并）"
        )
        self.editor = editor
        self.set_editor_widget(editor)

    def dirty_snapshot(self) -> Any:
        editor = self.editor
        return (
            super().dirty_snapshot(),
            editor.draft_snapshot() if editor is not None else None,
        )

    def _default_validate_step(self, step: int) -> str | None:
        base_error = super()._default_validate_step(step)
        if base_error:
            return base_error
        if step == 1:
            name = self.name_edit.text().strip().lower()
            for existing in self.repo.list_personas():
                if existing.name.strip().lower() == name:
                    return f"已存在同名人设「{existing.name}」，请换一个名字避免混淆。"
        return None

    def _apply_import_file(self, path: Path) -> None:
        persona = self.repo.parse_persona_yaml(path)
        editor = self.editor
        if editor is not None:
            editor.load_persona(persona)
        self.name_edit.setText(persona.name)
        first_line = next(
            (line.strip() for line in persona.system_prompt.splitlines() if line.strip()),
            "",
        )
        self.tagline_edit.setText(first_line)
        self.set_selected_tags(persona.traits)
        self.custom_tag_edit.clear()
        self.filter_profanity_checkbox.setChecked(persona.filter_profanity_and_nsfw)
        if persona.mbti is not None:
            self.mbti_sliders.set_values(
                {
                    "ei": persona.mbti.ei,
                    "sn": persona.mbti.sn,
                    "tf": persona.mbti.tf,
                    "jp": persona.mbti.jp,
                }
            )
            self.mbti_sliders.set_mbti_enabled(persona.mbti.enabled)
        else:
            self.mbti_sliders.set_values({"ei": 50, "sn": 50, "tf": 50, "jp": 50})
            self.mbti_sliders.set_mbti_enabled(False)

    def get_payload(self) -> dict[str, Any]:
        payload = super().get_payload()
        editor = self.editor
        if editor is not None:
            editor_prompt = editor.prompt_edit.toPlainText().strip()
            if editor_prompt:
                payload["system_prompt"] = editor_prompt
        return payload

    def build_persona(self) -> RolePersona:
        payload = self.get_payload()
        editor = self.editor
        editor_persona = editor.build_persona() if editor is not None else None
        tags: list[str] = list(payload["tags"])
        if editor is not None:
            for trait in _split_tag_text(editor.traits_edit.text()):
                if trait not in tags:
                    tags.append(trait)
        mbti_payload = payload.get("mbti") or {}
        mbti: MBTIProfile | None = None
        if mbti_payload.get("enabled"):
            mbti = MBTIProfile(
                enabled=True,
                ei=int(mbti_payload.get("ei", 50)),
                sn=int(mbti_payload.get("sn", 50)),
                tf=int(mbti_payload.get("tf", 50)),
                jp=int(mbti_payload.get("jp", 50)),
            )
        return RolePersona(
            id=self.repo.generate_id("persona"),
            name=payload["name"].strip(),
            system_prompt=_compose_persona_prompt(payload["tagline"], payload["system_prompt"]),
            traits=tags,
            vts_habits=list(editor_persona.vts_habits) if editor_persona is not None else [],
            boundaries=list(editor_persona.boundaries) if editor_persona is not None else [],
            filter_profanity_and_nsfw=bool(payload.get("filter_profanity_and_nsfw", True)),
            mbti=mbti,
            thinking_habits=(
                editor_persona.thinking_habits.model_copy(deep=True)
                if editor_persona is not None
                else ThinkingHabitsConfig()
            ),
            face_params=(
                editor_persona.face_params.model_copy(deep=True)
                if editor_persona is not None
                else FaceParamsConfig()
            ),
            emotion_durations=(
                editor_persona.emotion_durations.model_copy(deep=True)
                if editor_persona is not None
                else EmotionDurationsConfig()
            ),
            catchphrases=list(editor_persona.catchphrases) if editor_persona is not None else [],
            example_dialogues=(
                [item.model_copy(deep=True) for item in editor_persona.example_dialogues]
                if editor_persona is not None
                else []
            ),
            scene_styles=dict(editor_persona.scene_styles) if editor_persona is not None else {},
            max_sentence_chars=(
                editor_persona.max_sentence_chars if editor_persona is not None else None
            ),
            topic_pool=list(editor_persona.topic_pool) if editor_persona is not None else [],
            ack_fillers=list(editor_persona.ack_fillers) if editor_persona is not None else [],
            error_fallback_lines=(
                list(editor_persona.error_fallback_lines) if editor_persona is not None else []
            ),
        )

    def accept(self) -> None:
        for step in range(self.step_count()):
            error = self._default_validate_step(step)
            if error:
                self.go_to_step(step)
                self.set_error(error)
                return
        persona = self.build_persona()
        try:
            self.repo.save_persona(persona)
        except (OSError, ValueError) as exc:
            self.set_error(f"创建人设失败：{friendly_error_zh(exc, fallback=str(exc))}")
            return
        self.created_persona = persona
        super().accept()
        self.persona_created.emit(persona)

class PersonaEditDialog(_DiscardGuardMixin, QDialog):
    """Spacious persona editor dialog with copy, export, and built-in factory reset."""

    persona_saved = Signal(object)
    asset_copied = Signal(object)
    asset_reset = Signal(object)

    def __init__(
        self,
        repo: AssetRepository,
        persona: RolePersona,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.repo = repo
        self.persona = persona
        self.saved_persona: RolePersona | None = None
        self.setWindowTitle(f"编辑人设 · {persona.name}")
        self.resize(1040, 860)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        header = QHBoxLayout()
        self.title_label = QLabel("编辑人设", self)
        self.title_label.setStyleSheet(TITLE_TEXT_STYLE)
        header.addWidget(self.title_label)
        header.addStretch(1)
        root.addLayout(header)

        self.builtin_banner = _make_builtin_banner(self)
        self.builtin_banner.setVisible(persona.is_builtin)
        root.addWidget(self.builtin_banner)

        # Scrollable so 768–900 px tall screens can still reach every field and the footer.
        self.editor_scroll = QScrollArea(self)
        self.editor_scroll.setWidgetResizable(True)
        self.editor_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.editor_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.editor_scroll.setStyleSheet(
            "QScrollArea { background: transparent; border: none; }"
            "QScrollArea > QWidget > QWidget { background: transparent; }"
        )
        self.editor = PersonaEditorWidget(repo, self.editor_scroll)
        self.editor.save_btn.setVisible(False)
        self.editor.load_persona(persona)
        self.editor_scroll.setWidget(self.editor)
        root.addWidget(self.editor_scroll, 1)

        footer = QHBoxLayout()
        footer.addStretch(1)
        self.copy_btn = PushButton("拷贝", self)
        self.copy_btn.clicked.connect(self._on_copy)
        footer.addWidget(self.copy_btn)
        self.export_btn = PushButton("导出", self)
        self.export_btn.setToolTip("导出为 .role.yaml 人设文件")
        self.export_btn.clicked.connect(self._on_export)
        footer.addWidget(self.export_btn)
        self.reset_btn = PushButton("还原出厂人设", self)
        self.reset_btn.setToolTip("把这个内置人设还原为出厂内容（会立即保存，不能撤销）")
        self.reset_btn.clicked.connect(self._on_reset)
        self.reset_btn.setVisible(persona.is_builtin)
        footer.addWidget(self.reset_btn)
        self.cancel_btn = PushButton("取消", self)
        self.cancel_btn.clicked.connect(self.reject)
        footer.addWidget(self.cancel_btn)
        self.save_btn = PrimaryPushButton("保存", self)
        self.save_btn.clicked.connect(self._on_save)
        footer.addWidget(self.save_btn)
        root.addLayout(footer)
        self.mark_clean()

    def dirty_snapshot(self) -> Any:
        return self.editor.draft_snapshot()

    def build_persona(self) -> RolePersona:
        persona = self.editor.build_persona()
        return persona.model_copy(
            update={"id": self.persona.id, "is_builtin": self.persona.is_builtin}
        )

    def save_changes(self) -> bool:
        """Validate and save without closing; True when the persona was written."""
        name = self.editor.name_edit.text().strip()
        if not name:
            InfoBar.warning(
                title="请填写名称",
                content="请先为角色起一个名字再保存。",
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return False
        lowered = name.lower()
        for existing in self.repo.list_personas():
            if existing.id != self.persona.id and existing.name.strip().lower() == lowered:
                InfoBar.warning(
                    title="名称重复",
                    content=f"已存在同名人设「{existing.name}」，请换一个名字避免混淆。",
                    position=InfoBarPosition.TOP,
                    parent=self,
                )
                return False
        persona = self.build_persona()
        try:
            self.repo.save_persona(persona)
        except (OSError, ValueError) as exc:
            InfoBar.error(
                title="保存失败",
                content=friendly_error_zh(exc, fallback=str(exc)),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return False
        self.saved_persona = persona
        self.persona = persona
        self.setWindowTitle(f"编辑人设 · {persona.name}")
        self.mark_clean()
        self.persona_saved.emit(persona)
        return True

    def _on_save(self) -> None:
        if self.save_changes():
            self.accept()

    def export_to(self, dest_path: str | Path) -> Path:
        return self.repo.export_persona_yaml(self.persona.id, dest_path)

    def _on_copy(self) -> None:
        if not self._resolve_unsaved_before("拷贝", self.save_changes):
            return
        dialog = CopyAssetDialog(self.repo, "persona", self.persona.id, self)
        dialog.copied.connect(self._on_copied)
        dialog.exec()
        dialog.deleteLater()

    def _on_copied(self, new_persona: RolePersona) -> None:
        self.asset_copied.emit(new_persona)
        InfoBar.success(
            title="已拷贝",
            content=f"已生成人设副本「{new_persona.name}」。",
            position=InfoBarPosition.TOP,
            parent=self,
        )

    def _on_reset(self) -> None:
        if not self.persona.is_builtin:
            return
        if not ask_confirm(
            self,
            FACTORY_RESET_TITLE,
            f"确定将「{self.persona.name}」恢复为出厂默认内容？当前修改将被覆盖。",
            confirm_text="还原并保存",
        ):
            return
        try:
            restored = reset_builtin_persona(self.repo, self.persona.id)
        except Exception as exc:
            InfoBar.error(
                title="恢复默认失败",
                content=str(exc),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return
        self.persona = restored
        self.editor.load_persona(restored)
        self.setWindowTitle(f"编辑人设 · {restored.name}")
        self.mark_clean()
        self.asset_reset.emit(restored)
        InfoBar.success(
            title="已恢复默认",
            content=f"人设「{restored.name}」已还原为出厂内容。",
            position=InfoBarPosition.TOP,
            parent=self,
        )

    def _on_export(self) -> None:
        if not self._resolve_unsaved_before("导出", self.save_changes):
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出人设文件",
            f"{self.persona.name}.role.yaml",
            "人设文件 (*.role.yaml *.yaml)",
        )
        if not file_path:
            return
        try:
            self.export_to(file_path)
        except Exception as exc:
            InfoBar.error(
                title="导出失败",
                content=str(exc),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return
        InfoBar.success(
            title="已导出",
            content=f"已导出「{self.persona.name}」。",
            position=InfoBarPosition.TOP,
            parent=self,
        )


class _DraftVoiceMixerDialog(VoiceMixerDialog):
    """Mixer dialog that returns the configured mix without persisting it yet."""

    def __init__(
        self,
        repo: AssetRepository,
        parent: QWidget | None = None,
        *,
        initial_pack: VoicePack | None = None,
        synthesizer_provider: Callable[[], Any] | None = None,
        hardware_report: Any | None = None,
    ) -> None:
        super().__init__(
            repo,
            parent,
            initial_pack=initial_pack,
            synthesizer_provider=synthesizer_provider,
            hardware_report=hardware_report,
        )
        self.setWindowTitle("配置声线混合")
        self.save_btn.setText("应用混合")

    def _on_save(self) -> None:
        pack = self._build_pack_from_state(
            voice_id=self._editing_id or "draft_voice",
            name=self.name_edit.text().strip() or "新声线",
        )
        if pack is None:
            InfoBar.warning(
                title="还没有音色",
                content="请至少在一条轨道里添加音色。",
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return
        self.saved_pack = pack
        self.accept()


class VoiceMixerPanel(QWidget):
    """Step-2 panel for the voice wizard launching the draft mixer dialog."""

    tracks_changed = Signal()

    def __init__(
        self,
        repo: AssetRepository,
        parent: QWidget | None = None,
        *,
        synthesizer_provider: Callable[[], Any] | None = None,
        hardware_report: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self.repo = repo
        self._synthesizer_provider = synthesizer_provider
        self._hardware_report = hardware_report
        self._tracks: list[VoiceTrack] = []
        self._target_vocal_register: Any = None
        self._frozen_profiles: dict[str, dict[str, Any]] = {}
        self._engine_vector_profiles: dict[str, dict[str, Any]] = {}
        self._icl_anchor: dict[str, Any] | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        card, layout = make_card(self, margins=(20, 18, 20, 18))
        title = QLabel("声线混合配置", card)
        title.setStyleSheet(SUBTITLE_TEXT_STYLE)
        layout.addWidget(title)

        hint = QLabel(
            "点击下方按钮打开混音器，添加基础音色或本地干声素材并调整混合比例。"
            "也可以直接下一步先创建，稍后在声音卡片中再编辑。",
            card,
        )
        hint.setStyleSheet(MUTED_TEXT_STYLE)
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.summary_label = QLabel("", card)
        self.summary_label.setWordWrap(True)
        self.summary_label.setStyleSheet("color: #374151; font-size: 13px;")
        layout.addWidget(self.summary_label)

        btn_row = QHBoxLayout()
        self.configure_btn = PrimaryPushButton("打开混音器配置", card)
        self.configure_btn.clicked.connect(self._on_configure)
        btn_row.addWidget(self.configure_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        root.addWidget(card)
        root.addStretch(1)
        self._refresh_summary()

    def tracks(self) -> list[VoiceTrack]:
        return [track.model_copy(deep=True) for track in self._tracks]

    def set_tracks(self, tracks: Sequence[VoiceTrack]) -> None:
        self._tracks = [
            track.model_copy(update={"index": idx})
            for idx, track in enumerate(tracks)
            if track.source_type != VoiceTrackSourceType.EMPTY
        ]
        self._refresh_summary()
        self.tracks_changed.emit()

    def _refresh_summary(self) -> None:
        if not self._tracks:
            self.summary_label.setText(
                "尚未配置声线混合（可直接创建，随后在声音卡片中打开混音器继续调整）。"
            )
            return
        preview = VoicePack(
            id="preview",
            name="预览",
            gender=VoiceGender.FEMALE,
            tracks=self._tracks,
        )
        self.summary_label.setText(
            f"已配置 {len(self._tracks)} 条音色：{voice_track_summary(preview)}"
        )

    def open_mixer_dialog(self, *, exec_dialog: bool = True) -> _DraftVoiceMixerDialog:
        initial = (
            VoicePack(
                id="draft_voice",
                name="新声线",
                is_builtin=False,
                gender=VoiceGender.FEMALE,
                target_vocal_register=self._target_vocal_register,
                tracks=self.tracks(),
                frozen_profiles=dict(self._frozen_profiles),
                engine_vector_profiles=dict(self._engine_vector_profiles),
                icl_anchor=dict(self._icl_anchor) if isinstance(self._icl_anchor, dict) else None,
            )
            if self._tracks or self._target_vocal_register is not None or self._icl_anchor
            else None
        )
        dialog = _DraftVoiceMixerDialog(
            self.repo,
            self,
            initial_pack=initial,
            synthesizer_provider=self._synthesizer_provider,
            hardware_report=self._hardware_report,
        )
        if exec_dialog:
            if dialog.exec() == QDialog.DialogCode.Accepted:
                self._apply_saved_pack(dialog.saved_pack)
            dialog.deleteLater()
        else:
            dialog.accepted.connect(lambda d=dialog: self._apply_saved_pack(d.saved_pack))
        return dialog

    def _apply_saved_pack(self, pack: VoicePack | None) -> None:
        if pack is not None:
            self._target_vocal_register = getattr(pack, "target_vocal_register", None)
            self._frozen_profiles = {
                str(k): dict(v) for k, v in (pack.frozen_profiles or {}).items()
            }
            self._engine_vector_profiles = {
                str(k): dict(v)
                for k, v in (getattr(pack, "engine_vector_profiles", None) or {}).items()
            }
            self._icl_anchor = (
                dict(pack.icl_anchor) if isinstance(pack.icl_anchor, dict) else None
            )
            self.set_tracks(pack.tracks)

    def _on_configure(self) -> None:
        self.open_mixer_dialog(exec_dialog=True)


class VoiceWizardDialog(VoiceMiniWizardDialog):
    """Voice mini-wizard embedding the mixer panel in Step 2 and persisting on finish."""

    voice_created = Signal(object)

    def __init__(
        self,
        repo: AssetRepository,
        parent: QWidget | None = None,
        *,
        synthesizer_provider: Callable[[], Any] | None = None,
        hardware_report: Any | None = None,
        skip_choice: bool = False,
    ) -> None:
        self.repo = repo
        self.created_voice: VoicePack | None = None
        self._imported_portable_assets: Any = None
        self._imported_frozen_profiles: dict[str, Any] = {}
        self._imported_engine_vector_profiles: dict[str, dict[str, Any]] = {}
        self._imported_target_vocal_register: Any = None
        self._imported_icl_anchor: dict[str, Any] | None = None
        super().__init__(parent, skip_choice=skip_choice)
        self.mixer_panel = VoiceMixerPanel(
            repo,
            self,
            synthesizer_provider=synthesizer_provider,
            hardware_report=hardware_report,
        )
        self.set_mixer_widget(self.mixer_panel)

    def dirty_snapshot(self) -> Any:
        panel = getattr(self, "mixer_panel", None)
        tracks = (
            [track.model_dump(mode="json") for track in panel.tracks()] if panel else None
        )
        return (super().dirty_snapshot(), tracks)

    def _default_validate_step(self, step: int) -> str | None:
        base_error = super()._default_validate_step(step)
        if base_error:
            return base_error
        if step == 1:
            name = self.name_edit.text().strip().lower()
            for existing in self.repo.list_voice_pack_summaries():
                if existing.name.strip().lower() == name:
                    return f"已存在同名声音「{existing.name}」，请换一个名字避免混淆。"
        return None

    def _apply_import_file(self, path: Path) -> None:
        bundle = self.repo.parse_voice_pack_bundle(path)
        pack = bundle["pack"]
        self._imported_portable_assets = bundle.get("assets")
        self._imported_frozen_profiles = dict(pack.frozen_profiles or {})
        from openvts_live.storage.voice_vectors import sanitize_engine_vector_profiles

        self._imported_engine_vector_profiles = sanitize_engine_vector_profiles(
            getattr(pack, "engine_vector_profiles", None)
        )
        self._imported_target_vocal_register = getattr(pack, "target_vocal_register", None)
        self._imported_icl_anchor = (
            dict(pack.icl_anchor) if isinstance(pack.icl_anchor, dict) else None
        )
        self.mixer_panel._target_vocal_register = self._imported_target_vocal_register
        self.mixer_panel._frozen_profiles = dict(self._imported_frozen_profiles)
        self.mixer_panel._engine_vector_profiles = dict(self._imported_engine_vector_profiles)
        self.mixer_panel._icl_anchor = (
            dict(self._imported_icl_anchor)
            if isinstance(self._imported_icl_anchor, dict)
            else None
        )
        self.name_edit.setText(pack.name)
        self.gender_combo.setCurrentText(voice_gender_option(pack.gender))
        active_tracks = [
            track for track in pack.tracks if track.source_type != VoiceTrackSourceType.EMPTY
        ]
        note = (
            "（含原始参考录音与声线特征）"
            if bundle.get("includes_voice_assets")
            else "（仅配置）"
        )
        self.description_edit.setPlainText(
            f"由声线文件导入{note}，共 {len(active_tracks)} 条音色轨道，可在下一步继续调整。"
        )
        self.mixer_panel.set_tracks(pack.tracks)

    def build_voice_pack(self) -> VoicePack:
        from openvts_live.storage.voice_assets import has_declared_file_tracks

        payload = self.get_payload()
        tracks = self.mixer_panel.tracks()
        frozen_profiles = (
            dict(getattr(self.mixer_panel, "_frozen_profiles", {}) or {})
            or dict(getattr(self, "_imported_frozen_profiles", {}) or {})
            if has_declared_file_tracks(tracks)
            else {}
        )
        from openvts_live.storage.voice_vectors import sanitize_engine_vector_profiles

        raw_vectors = (
            getattr(self.mixer_panel, "_engine_vector_profiles", None)
            or getattr(self, "_imported_engine_vector_profiles", None)
            or {}
        )
        engine_vectors = sanitize_engine_vector_profiles(raw_vectors)
        panel_reg = getattr(self.mixer_panel, "_target_vocal_register", None)
        target_reg = (
            panel_reg
            if panel_reg is not None
            else getattr(self, "_imported_target_vocal_register", None)
        )
        raw_anchor = getattr(self.mixer_panel, "_icl_anchor", None) or getattr(
            self, "_imported_icl_anchor", None
        )
        icl_anchor = dict(raw_anchor) if isinstance(raw_anchor, dict) else None
        return VoicePack(
            id=self.repo.generate_id("voice"),
            name=payload["name"].strip(),
            is_builtin=False,
            gender=voice_gender_from_label(payload["gender"]),
            target_vocal_register=target_reg,
            tracks=tracks,
            frozen_profiles=frozen_profiles,
            engine_vector_profiles=engine_vectors,
            icl_anchor=icl_anchor,
        )

    def accept(self) -> None:
        for step in range(self.step_count()):
            error = self._default_validate_step(step)
            if error:
                self.go_to_step(step)
                self.set_error(error)
                return
        pack = self.build_voice_pack()
        try:
            imported_assets = getattr(self, "_imported_portable_assets", None)
            if imported_assets:
                pack = self.repo.install_portable_voice_assets(pack, imported_assets)
            self.repo.save_voice_pack(pack)
        except (OSError, ValueError) as exc:
            self.set_error(f"创建声音失败：{exc}")
            return
        self.created_voice = pack
        super().accept()
        self.voice_created.emit(pack)


class VoiceEditDialog(VoiceMixerDialog):
    """Voice editor dialog with copy, export, and built-in factory reset."""

    asset_copied = Signal(object)
    asset_reset = Signal(object)

    def __init__(
        self,
        repo: AssetRepository,
        pack: VoicePack,
        parent: QWidget | None = None,
        *,
        synthesizer_provider: Callable[[], Any] | None = None,
        hardware_report: Any | None = None,
    ) -> None:
        self.repo = repo
        self.pack = pack
        super().__init__(
            repo,
            parent,
            initial_pack=pack,
            synthesizer_provider=synthesizer_provider,
            hardware_report=hardware_report,
        )
        self.setWindowTitle(f"编辑声线 · {pack.name}")

        root = self.layout()
        self.builtin_banner = _make_builtin_banner(self)
        self.builtin_banner.setVisible(pack.is_builtin)
        footer = None
        if isinstance(root, QVBoxLayout):
            root.insertWidget(1, self.builtin_banner)
            footer_item = root.itemAt(root.count() - 1)
            footer = footer_item.layout() if footer_item is not None else None

        self.copy_btn = PushButton("拷贝", self)
        self.copy_btn.clicked.connect(self._on_copy)
        self.export_btn = PushButton("导出", self)
        self.export_btn.setToolTip("导出为 .voice.json 声线文件")
        self.export_btn.clicked.connect(self._on_export)
        self.reset_btn = PushButton("还原出厂声线", self)
        self.reset_btn.setToolTip("把这个内置声线还原为出厂内容（会立即保存，不能撤销）")
        self.reset_btn.clicked.connect(self._on_reset)
        self.reset_btn.setVisible(pack.is_builtin)
        if isinstance(footer, QHBoxLayout):
            save_index = footer.indexOf(self.save_btn)
            if save_index >= 0:
                footer.insertWidget(save_index, self.copy_btn)
                footer.insertWidget(save_index + 1, self.export_btn)
                footer.insertWidget(save_index + 2, self.reset_btn)
            else:
                footer.addWidget(self.copy_btn)
                footer.addWidget(self.export_btn)
                footer.addWidget(self.reset_btn)
        else:
            new_footer = QHBoxLayout()
            new_footer.addStretch(1)
            new_footer.addWidget(self.copy_btn)
            new_footer.addWidget(self.export_btn)
            new_footer.addWidget(self.reset_btn)
            if isinstance(root, QVBoxLayout):
                root.addLayout(new_footer)

    def _on_save(self) -> None:
        name = self.name_edit.text().strip()
        if not name:
            InfoBar.warning(
                title="请填写名称",
                content="请先输入声线名称。",
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return
        for existing in self.repo.list_voice_pack_summaries():
            if existing.id != self.pack.id and existing.name.strip().lower() == name.lower():
                InfoBar.warning(
                    title="名称重复",
                    content=f"已存在同名声音「{existing.name}」，请换一个名字避免混淆。",
                    position=InfoBarPosition.TOP,
                    parent=self,
                )
                return
        super()._on_save()
        if self.saved_pack is not None:
            self.pack = self.saved_pack
            self.setWindowTitle(f"编辑声线 · {self.pack.name}")

    def export_to(self, dest_path: str | Path, *, include_assets: bool = True) -> Path:
        return self.repo.export_voice_pack(
            self.pack.id, dest_path, include_assets=include_assets
        )

    def _on_export(self) -> None:
        has_assets = self.repo.voice_pack_has_portable_assets(self.pack.id)
        include_assets = True
        if has_assets and self.isVisible():
            include_assets = ask_confirm(
                self,
                "导出包含可复用原音与声线资产",
                (
                    "完整导出会包含原始参考录音、有效参考音频与历史兼容的声线特征文件（如有），"
                    "超高档 IndexTTS 2.5 直接使用参考音频克隆无需固化特征。请仅分享给信任对象；"
                    "选择「仅导出配置」可只分享配比与参数。"
                ),
                confirm_text="完整导出（含原音）",
                cancel_text="仅导出配置",
            )
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出声线文件",
            f"{self.pack.name}.voicepack",
            "声线包 (*.voicepack);;声线文件 (*.voice.json *.json)",
        )
        if not file_path:
            return
        try:
            self.export_to(file_path, include_assets=include_assets)
        except Exception as exc:
            InfoBar.error(
                title="导出失败",
                content=str(exc),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return
        InfoBar.success(
            title="已导出",
            content=f"已导出声线「{self.pack.name}」。",
            position=InfoBarPosition.TOP,
            parent=self,
        )

    def _on_copy(self) -> None:
        dialog = CopyAssetDialog(self.repo, "voice", self.pack.id, self)
        dialog.copied.connect(self._on_copied)
        dialog.exec()
        dialog.deleteLater()

    def _on_copied(self, new_pack: VoicePack) -> None:
        self.asset_copied.emit(new_pack)
        InfoBar.success(
            title="已拷贝",
            content=f"已生成声线副本「{new_pack.name}」。",
            position=InfoBarPosition.TOP,
            parent=self,
        )

    def _load_pack(self, pack: VoicePack) -> None:
        self.pack = pack
        self.set_pack(pack)
        self.setWindowTitle(f"编辑声线 · {pack.name}")

    def _on_reset(self) -> None:
        if not self.pack.is_builtin:
            return
        if not ask_confirm(
            self,
            FACTORY_RESET_TITLE,
            f"确定将「{self.pack.name}」恢复为出厂默认内容？当前修改将被覆盖。",
            confirm_text="还原并保存",
        ):
            return
        try:
            restored = reset_builtin_voice_pack(self.repo, self.pack.id)
        except Exception as exc:
            InfoBar.error(
                title="恢复默认失败",
                content=str(exc),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return
        self._load_pack(restored)
        self.asset_reset.emit(restored)
        InfoBar.success(
            title="已恢复默认",
            content=f"声线「{restored.name}」已还原为出厂内容。",
            position=InfoBarPosition.TOP,
            parent=self,
        )


class VaultWizardDialog(VaultMiniWizardDialog):
    """Vault mini-wizard with live duplicate-name checks and optional initial facts."""

    vault_created = Signal(object)

    def __init__(
        self,
        repo: AssetRepository,
        parent: QWidget | None = None,
        *,
        skip_choice: bool = False,
    ) -> None:
        self.repo = repo
        self.created_vault: LongTermVaultMeta | None = None
        self._imported_fact_meta: dict[str, tuple[str, int]] = {}
        self._imported_viewers: list[dict[str, Any]] = []
        super().__init__(parent, skip_choice=skip_choice)
        self.name_edit.textChanged.connect(self._on_name_text_changed)

    def _apply_import_file(self, path: Path) -> None:
        bundle = self.repo.parse_vault_bundle(path)
        self.name_edit.setText(bundle["name"])
        self.description_edit.setText(bundle["description"])
        self._imported_fact_meta = {
            fact["content"]: (fact["category"], fact["importance"])
            for fact in bundle["facts"]
        }
        self._imported_viewers = list(bundle["viewers"])
        self._import_viewer_count = len(self._imported_viewers)
        self.initial_content_edit.setPlainText(
            "\n".join(fact["content"] for fact in bundle["facts"])
        )
        self.refresh_preview()

    @staticmethod
    def split_initial_facts(text: str) -> list[str]:
        facts: list[str] = []
        for line in text.splitlines():
            cleaned = line.strip()
            if not cleaned:
                continue
            for bullet in ("- ", "* ", "• "):
                if cleaned.startswith(bullet):
                    cleaned = cleaned[len(bullet) :].strip()
                    break
            if cleaned:
                facts.append(cleaned)
        return facts

    def _on_name_text_changed(self, text: str) -> None:
        raw = text.strip()
        if not raw:
            self.set_name_conflict(None)
            return
        try:
            conflict = self.repo.vault_name_conflict(raw)
        except ValueError as exc:
            self.set_name_conflict(friendly_name_error_zh(exc))
            return
        if conflict is None:
            self.set_name_conflict(None)
            return
        existing_filename, suggested = conflict
        self.set_name_conflict(
            f"已存在同名记忆库「{existing_filename}」，为避免覆盖原有记忆，"
            f"请换用其他名称（建议：{suggested}）。"
        )

    def accept(self) -> None:
        for step in range(self.step_count()):
            error = self._default_validate_step(step)
            if error:
                self.go_to_step(step)
                self.set_error(error)
                return
        payload = self.get_payload()
        try:
            meta = self.repo.create_long_term_vault(payload["name"], payload["description"])
        except (VaultAlreadyExistsError, ValueError, OSError) as exc:
            self.go_to_step(1)
            self.set_name_conflict(str(exc))
            return
        for fact in self.split_initial_facts(payload["initial_content"]):
            category, importance = self._imported_fact_meta.get(fact, ("fact", 3))
            self.repo.add_vault_fact(
                meta.id,
                fact,
                category=category,
                importance=importance,
            )
        for viewer in self._imported_viewers:
            self.repo.upsert_viewer_profile(
                meta.id,
                str(viewer["platform"]),
                str(viewer["user_id"]),
                nickname=str(viewer["nickname"]),
                interaction_count=int(viewer["interaction_count"]),
                gift_tags=list(viewer["gift_tags"]),
                preferences=list(viewer["preferences"]),
                notes=str(viewer["notes"]),
            )
        self.created_vault = meta
        super().accept()
        self.vault_created.emit(meta)


class VaultInspectorDialog(QDialog):
    """Spacious vault inspector for facts, viewer profiles, copy, and export."""

    changed = Signal()
    asset_copied = Signal(object)
    asset_reset = Signal(object)

    def __init__(
        self,
        repo: AssetRepository,
        vault_meta: LongTermVaultMeta,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.repo = repo
        self.vault_meta = vault_meta
        self.vault_id = vault_meta.id
        self.is_builtin = vault_meta.is_builtin
        self._dimension_filter = "all"
        self.dimension_pills: dict[str, PushButton] = {}
        self.setWindowTitle(f"记忆库 · {vault_meta.filename}")
        self.resize(920, 720)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 16)
        root.setSpacing(12)

        self.title_label = QLabel(vault_meta.filename, self)
        self.title_label.setStyleSheet(TITLE_TEXT_STYLE)
        root.addWidget(self.title_label)

        self.description_label = QLabel("", self)
        self.description_label.setStyleSheet(MUTED_TEXT_STYLE)
        self.description_label.setWordWrap(True)
        root.addWidget(self.description_label)

        self.mounted_label = QLabel("", self)
        self.mounted_label.setStyleSheet(SUBTITLE_TEXT_STYLE)
        self.mounted_label.setWordWrap(True)
        root.addWidget(self.mounted_label)

        self.builtin_banner = _make_builtin_banner(self)
        self.builtin_banner.setVisible(vault_meta.is_builtin)
        root.addWidget(self.builtin_banner)

        self.detail_tabs = QTabWidget(self)
        root.addWidget(self.detail_tabs, 1)

        facts_tab = QWidget(self.detail_tabs)
        f_layout = QVBoxLayout(facts_tab)
        f_layout.setSpacing(8)
        search_row = QHBoxLayout()
        self.fact_search_input = QLineEdit(facts_tab)
        self.fact_search_input.setPlaceholderText("搜索记忆内容...")
        self.fact_search_input.textChanged.connect(self._refresh_vault_details)
        search_row.addWidget(self.fact_search_input, 1)
        f_layout.addLayout(search_row)

        filter_row = QHBoxLayout()
        filter_row.setSpacing(6)
        self._add_dimension_pill(filter_row, "all", "全部", "#0067c0")
        for key, label, color in MEMORY_CATEGORIES:
            self._add_dimension_pill(filter_row, key, label, color)
        filter_row.addStretch(1)
        f_layout.addLayout(filter_row)

        self.facts_list = QListWidget(facts_tab)
        self.facts_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.facts_list.setSpacing(2)
        f_layout.addWidget(self.facts_list, 1)

        add_fact_row = QHBoxLayout()
        add_fact_row.setSpacing(6)
        self.new_fact_input = QLineEdit(facts_tab)
        self.new_fact_input.setPlaceholderText("新增一条长期记忆...")
        self.new_fact_input.setMinimumHeight(30)
        self.new_fact_input.returnPressed.connect(self._on_add_fact)
        add_fact_row.addWidget(self.new_fact_input, 1)

        self.new_fact_category_combo = QComboBox(facts_tab)
        for key, label, _color in MEMORY_CATEGORIES:
            self.new_fact_category_combo.addItem(label, key)
        self.new_fact_category_combo.setFixedWidth(104)
        self.new_fact_category_combo.setMinimumHeight(30)
        add_fact_row.addWidget(self.new_fact_category_combo)

        self.new_fact_importance_combo = QComboBox(facts_tab)
        for level in range(1, 6):
            self.new_fact_importance_combo.addItem(f"重要 {level}", level)
        self.new_fact_importance_combo.setCurrentIndex(2)
        self.new_fact_importance_combo.setFixedWidth(86)
        self.new_fact_importance_combo.setMinimumHeight(30)
        add_fact_row.addWidget(self.new_fact_importance_combo)

        self.add_fact_btn = PushButton("添加", facts_tab)
        self.add_fact_btn.clicked.connect(self._on_add_fact)
        add_fact_row.addWidget(self.add_fact_btn)
        self.del_fact_btn = PushButton("删除选中", facts_tab)
        self.del_fact_btn.clicked.connect(self._on_delete_fact)
        add_fact_row.addWidget(self.del_fact_btn)
        f_layout.addLayout(add_fact_row)
        self.detail_tabs.addTab(facts_tab, "长期记忆")

        viewers_tab = QWidget(self.detail_tabs)
        v_layout = QVBoxLayout(viewers_tab)
        self.viewers_list = QListWidget(viewers_tab)
        v_layout.addWidget(self.viewers_list, 1)

        add_viewer_row = QHBoxLayout()
        self.new_viewer_nickname_input = QLineEdit(viewers_tab)
        self.new_viewer_nickname_input.setPlaceholderText("昵称 *")
        self.new_viewer_nickname_input.setFixedWidth(110)
        add_viewer_row.addWidget(self.new_viewer_nickname_input)
        self.new_viewer_platform_input = QLineEdit(viewers_tab)
        self.new_viewer_platform_input.setPlaceholderText("平台")
        self.new_viewer_platform_input.setText("手动")
        self.new_viewer_platform_input.setFixedWidth(72)
        add_viewer_row.addWidget(self.new_viewer_platform_input)
        self.new_viewer_uid_input = QLineEdit(viewers_tab)
        self.new_viewer_uid_input.setPlaceholderText("观众ID（可不填）")
        self.new_viewer_uid_input.setToolTip("不填会自动生成；填平台上的 ID 能让 AI 认出同一位观众")
        self.new_viewer_uid_input.setFixedWidth(120)
        add_viewer_row.addWidget(self.new_viewer_uid_input)
        self.new_viewer_notes_input = QLineEdit(viewers_tab)
        self.new_viewer_notes_input.setPlaceholderText("备注（喜好、梗、注意事项）")
        self.new_viewer_notes_input.returnPressed.connect(self._on_add_viewer)
        add_viewer_row.addWidget(self.new_viewer_notes_input, 1)
        self.add_viewer_btn = PushButton("添加", viewers_tab)
        self.add_viewer_btn.clicked.connect(self._on_add_viewer)
        add_viewer_row.addWidget(self.add_viewer_btn)
        v_layout.addLayout(add_viewer_row)

        viewer_row = QHBoxLayout()
        viewer_row.addStretch(1)
        self.del_viewer_btn = PushButton("删除选中档案", viewers_tab)
        self.del_viewer_btn.clicked.connect(self._on_delete_viewer)
        viewer_row.addWidget(self.del_viewer_btn)
        v_layout.addLayout(viewer_row)
        self.detail_tabs.addTab(viewers_tab, "观众档案")

        footer = QHBoxLayout()
        footer.addStretch(1)
        self.copy_btn = PushButton("拷贝", self)
        self.copy_btn.clicked.connect(self._on_copy)
        footer.addWidget(self.copy_btn)
        self.export_btn = PushButton("导出", self)
        self.export_btn.setToolTip("导出为 .vault.json 记忆库文件")
        self.export_btn.clicked.connect(self._on_export)
        footer.addWidget(self.export_btn)
        self.reset_btn = PushButton("还原出厂记忆库", self)
        self.reset_btn.setToolTip("把这个内置记忆库还原为出厂内容（会立即保存，不能撤销）")
        self.reset_btn.clicked.connect(self._on_reset)
        self.reset_btn.setVisible(vault_meta.is_builtin)
        footer.addWidget(self.reset_btn)
        self.close_btn = PrimaryPushButton("完成", self)
        self.close_btn.clicked.connect(self.accept)
        footer.addWidget(self.close_btn)
        root.addLayout(footer)

        self._refresh_vault_details()

    def _add_dimension_pill(
        self,
        layout: QHBoxLayout,
        key: str,
        label: str,
        color: str,
    ) -> None:
        pill = PushButton(label, self)
        pill.setCheckable(True)
        pill.setChecked(key == "all")
        pill.setMinimumHeight(28)
        pill.setCursor(Qt.CursorShape.PointingHandCursor)
        pill.setStyleSheet(
            "QPushButton { background-color: #f3f4f6; color: #4b5563; "
            "border: 1px solid #e5e7eb; border-radius: 13px; padding: 3px 10px; "
            "font-size: 12px; font-weight: 600; }"
            "QPushButton:hover { background-color: #e5e7eb; }"
            f"QPushButton:checked {{ background-color: {color}; color: #ffffff; "
            f"border: 1px solid {color}; }}"
        )
        pill.clicked.connect(lambda checked=False, k=key: self._set_dimension_filter(k))
        self.dimension_pills[key] = pill
        layout.addWidget(pill)

    def _set_dimension_filter(self, key: str) -> None:
        if key not in self.dimension_pills:
            return
        self._dimension_filter = key
        for pill_key, pill in self.dimension_pills.items():
            pill.setChecked(pill_key == key)
        self._refresh_vault_details()

    def _fact_row_height(self, text: str, width: int = 600) -> int:
        rect = QFontMetrics(self.font()).boundingRect(
            QRect(0, 0, width, 10000),
            int(Qt.TextFlag.TextWordWrap),
            text,
        )
        return max(36, rect.height() + 14)

    def _append_fact_row(self, fact: dict[str, Any]) -> None:
        category_key = normalize_memory_category(str(fact["category"]))
        label = memory_category_label(category_key)
        color = memory_category_color(category_key)
        importance = max(1, min(5, int(fact["importance"])))
        content = str(fact["content"])

        item = QListWidgetItem(f"[{label}·重要{importance}] {content}")
        item.setForeground(QColor(0, 0, 0, 0))
        item.setData(256, fact["id"])
        item.setData(257, category_key)
        item.setData(258, importance)
        item.setSizeHint(QSize(0, self._fact_row_height(content)))

        row_widget = QWidget(self.facts_list)
        row_widget.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(8, 4, 8, 4)
        row_layout.setSpacing(8)

        cat_badge = QLabel(label, row_widget)
        cat_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cat_badge.setStyleSheet(
            f"background-color: {color}; color: #ffffff; border-radius: 9px; "
            "padding: 2px 9px; font-size: 11px; font-weight: 700;"
        )
        cat_badge.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        row_layout.addWidget(cat_badge)

        importance_bg = "#fef3c7" if importance >= 4 else "#f1f5f9"
        importance_fg = "#b45309" if importance >= 4 else "#64748b"
        imp_badge = QLabel(f"重要 {importance}", row_widget)
        imp_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        imp_badge.setStyleSheet(
            f"background-color: {importance_bg}; color: {importance_fg}; border-radius: 9px; "
            "padding: 2px 8px; font-size: 11px; font-weight: 700;"
        )
        imp_badge.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        row_layout.addWidget(imp_badge)

        content_label = QLabel(content, row_widget)
        content_label.setWordWrap(True)
        content_label.setStyleSheet("color: #1f2937; font-size: 13px; background: transparent;")
        content_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        row_layout.addWidget(content_label, 1)

        self.facts_list.addItem(item)
        self.facts_list.setItemWidget(item, row_widget)

    def refresh(self) -> None:
        self._refresh_vault_details()

    def _refresh_vault_details(self) -> None:
        self.facts_list.clear()
        self.viewers_list.clear()
        meta = self.repo.get_long_term_vault(self.vault_id)
        if meta is None:
            self.description_label.setText("该记忆库已不存在。")
            self.mounted_label.setText("")
            for pill in self.dimension_pills.values():
                pill.setEnabled(False)
            return
        self.vault_meta = meta
        self.is_builtin = meta.is_builtin
        self.description_label.setText(meta.description or "暂无用途说明。")
        mounted = self.repo.get_vault_mounted_presets(meta.id)
        if mounted:
            self.mounted_label.setText(
                f"{len(mounted)} 个角色在用：" + "、".join(p.name for p in mounted)
            )
        else:
            self.mounted_label.setText("暂时没有角色在用这个记忆库")

        all_facts = self.repo.list_vault_facts(meta.id, query=self.fact_search_input.text())
        counts: dict[str, int] = {
            "all": len(all_facts),
            **(dict.fromkeys((key for key, _, _ in MEMORY_CATEGORIES), 0)),
        }
        for fact in all_facts:
            counts[normalize_memory_category(str(fact["category"]))] += 1
        for key, pill in self.dimension_pills.items():
            label = "全部" if key == "all" else memory_category_label(key)
            pill.setText(f"{label} {counts.get(key, 0)}")
            pill.setEnabled(True)
            pill.setChecked(key == self._dimension_filter)

        for fact in all_facts:
            if (
                self._dimension_filter == "all"
                or normalize_memory_category(str(fact["category"])) == self._dimension_filter
            ):
                self._append_fact_row(fact)

        for viewer in self.repo.list_viewer_profiles(meta.id):
            name = viewer["nickname"] or viewer["user_id"]
            count = viewer["interaction_count"]
            item = QListWidgetItem(
                f"{name} ({viewer['platform']}:{viewer['user_id']}) — 互动 {count} 次"
            )
            item.setData(256, viewer["platform"])
            item.setData(257, viewer["user_id"])
            self.viewers_list.addItem(item)

    def add_fact(self, text: str, *, category: str = "fact", importance: int = 3) -> bool:
        cleaned = text.strip()
        if not cleaned:
            return False
        canonical = normalize_memory_category(category)
        clamped = max(1, min(5, int(importance)))
        self.repo.add_vault_fact(
            self.vault_id,
            cleaned,
            category=canonical,
            importance=clamped,
        )
        self._refresh_vault_details()
        self.changed.emit()
        return True

    def _on_add_fact(self) -> None:
        category = str(self.new_fact_category_combo.currentData() or "fact")
        importance = int(self.new_fact_importance_combo.currentData() or 3)
        if self.add_fact(
            self.new_fact_input.text(),
            category=category,
            importance=importance,
        ):
            self.new_fact_input.clear()

    def add_viewer(
        self,
        platform: str,
        user_id: str,
        nickname: str = "",
        notes: str = "",
    ) -> bool:
        platform_clean = platform.strip()
        user_id_clean = user_id.strip()
        if not user_id_clean and nickname.strip():
            # Nickname is enough for a hand-written profile; the ID is generated.
            user_id_clean = self.repo.generate_id("viewer")
        if not platform_clean or not user_id_clean:
            return False
        existing = next(
            (
                viewer
                for viewer in self.repo.list_viewer_profiles(self.vault_id)
                if viewer["platform"] == platform_clean and viewer["user_id"] == user_id_clean
            ),
            None,
        )
        if existing is not None:
            self.repo.upsert_viewer_profile(
                self.vault_id,
                platform_clean,
                user_id_clean,
                nickname=nickname.strip() or existing["nickname"],
                interaction_count=int(existing["interaction_count"]),
                gift_tags=list(existing["gift_tags"]),
                preferences=list(existing["preferences"]),
                notes=notes.strip() or existing["notes"],
            )
        else:
            self.repo.upsert_viewer_profile(
                self.vault_id,
                platform_clean,
                user_id_clean,
                nickname=nickname.strip(),
                interaction_count=1,
                notes=notes.strip(),
            )
        self._refresh_vault_details()
        self.changed.emit()
        return True

    def _on_add_viewer(self) -> None:
        platform = self.new_viewer_platform_input.text().strip() or "手动"
        if not self.new_viewer_nickname_input.text().strip():
            InfoBar.warning(
                title="请填写昵称",
                content="至少填一个观众昵称；观众 ID 可以不填，会自动生成。",
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return
        added = self.add_viewer(
            platform,
            self.new_viewer_uid_input.text(),
            self.new_viewer_nickname_input.text(),
            self.new_viewer_notes_input.text(),
        )
        if added:
            self.new_viewer_uid_input.clear()
            self.new_viewer_nickname_input.clear()
            self.new_viewer_notes_input.clear()

    def _on_delete_fact(self) -> None:
        current = self.facts_list.currentItem()
        if current is None:
            return
        # Only a visible dialog can be clicked by a user; programmatic calls skip the prompt.
        if self.isVisible() and not ask_confirm(
            self,
            "删除这条记忆？",
            "删除后无法恢复。",
            confirm_text="删除",
            cancel_text="取消",
        ):
            return
        self.repo.delete_vault_fact(self.vault_id, int(current.data(256)))
        self._refresh_vault_details()
        self.changed.emit()

    def _on_delete_viewer(self) -> None:
        current = self.viewers_list.currentItem()
        if current is None:
            return
        # Only a visible dialog can be clicked by a user; programmatic calls skip the prompt.
        if self.isVisible() and not ask_confirm(
            self,
            "删除这位观众的档案？",
            "这位观众的昵称和备注会被删除，删除后无法恢复。",
            confirm_text="删除",
            cancel_text="取消",
        ):
            return
        platform = str(current.data(256))
        user_id = str(current.data(257))
        self.repo.delete_viewer_profile(self.vault_id, platform, user_id)
        self._refresh_vault_details()
        self.changed.emit()

    def export_to(self, dest_path: str | Path) -> Path:
        return self.repo.export_vault_json(self.vault_id, dest_path)

    def _on_export(self) -> None:
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出记忆库文件",
            f"{self.vault_meta.id}.vault.json",
            "记忆库文件 (*.vault.json);;JSON (*.json)",
        )
        if not file_path:
            return
        try:
            self.export_to(file_path)
        except Exception as exc:
            InfoBar.error(
                title="导出失败",
                content=str(exc),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return
        InfoBar.success(
            title="已导出",
            content=f"已导出记忆库「{self.vault_meta.filename}」。",
            position=InfoBarPosition.TOP,
            parent=self,
        )

    def _on_copy(self) -> None:
        dialog = CopyAssetDialog(self.repo, "vault", self.vault_id, self)
        dialog.copied.connect(self._on_copied)
        dialog.exec()
        dialog.deleteLater()

    def _on_copied(self, new_vault: LongTermVaultMeta) -> None:
        self.asset_copied.emit(new_vault)
        InfoBar.success(
            title="已拷贝",
            content=f"已生成记忆库副本「{new_vault.filename}」。",
            position=InfoBarPosition.TOP,
            parent=self,
        )

    def _on_reset(self) -> None:
        if not self.is_builtin:
            return
        if not ask_confirm(
            self,
            FACTORY_RESET_TITLE,
            f"确定将「{self.vault_meta.filename}」恢复为出厂默认内容？当前修改将被覆盖。",
            confirm_text="还原并保存",
        ):
            return
        try:
            restored = reset_builtin_vault(self.repo, self.vault_id)
        except Exception as exc:
            InfoBar.error(
                title="恢复默认失败",
                content=str(exc),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return
        self.vault_meta = restored
        self.is_builtin = restored.is_builtin
        self._refresh_vault_details()
        self.changed.emit()
        self.asset_reset.emit(restored)
        InfoBar.success(
            title="已恢复默认",
            content=f"记忆库「{restored.filename}」已还原为出厂内容。",
            position=InfoBarPosition.TOP,
            parent=self,
        )


class PresetEditDialog(_DiscardGuardMixin, QDialog):
    """Spacious preset editor dialog with copy, export, and built-in factory reset."""

    preset_saved = Signal(object)
    persona_saved = Signal(object)
    persona_created = Signal(object)
    asset_copied = Signal(object)
    asset_reset = Signal(object)

    def __init__(
        self,
        repo: AssetRepository,
        preset: CharacterPreset,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.repo = repo
        self.preset = preset
        self.saved_preset: CharacterPreset | None = None
        self.setWindowTitle(f"编辑预设 · {preset.name}")
        self.resize(620, 610)

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 18)
        root.setSpacing(12)

        self.title_label = QLabel("编辑预设", self)
        self.title_label.setStyleSheet(TITLE_TEXT_STYLE)
        root.addWidget(self.title_label)

        self.builtin_banner = _make_builtin_banner(self)
        self.builtin_banner.setVisible(preset.is_builtin)
        root.addWidget(self.builtin_banner)

        card, layout = make_card(self, margins=(20, 18, 20, 18))
        layout.setSpacing(10)

        layout.addWidget(QLabel("预设名称 *", card))
        self.name_edit = QLineEdit(card)
        self.name_edit.setText(preset.name)
        self.name_edit.setMinimumHeight(32)
        layout.addWidget(self.name_edit)

        layout.addWidget(QLabel("角色人设", card))
        persona_row = QHBoxLayout()
        persona_row.setSpacing(6)
        self.persona_combo = QComboBox(card)
        personas = [(item.id, item.name) for item in self.repo.list_personas()]
        _select_or_add(self.persona_combo, personas, preset.persona_id)
        persona_row.addWidget(self.persona_combo, 1)
        self.edit_persona_btn = PushButton("编辑人设…", card)
        self.edit_persona_btn.setToolTip("直接修改当前选中的人设，保存后马上生效")
        self.edit_persona_btn.clicked.connect(lambda: self.open_persona_editor())
        persona_row.addWidget(self.edit_persona_btn)
        self.new_persona_btn = PushButton("＋ 新建人设", card)
        self.new_persona_btn.setToolTip("新建一个人设，建好后自动选上")
        self.new_persona_btn.clicked.connect(lambda: self.open_new_persona_wizard())
        persona_row.addWidget(self.new_persona_btn)
        layout.addLayout(persona_row)
        self.persona_combo.currentIndexChanged.connect(self._sync_persona_buttons)
        self._sync_persona_buttons()

        layout.addWidget(QLabel("声线", card))
        self.voice_combo = QComboBox(card)
        voices = [
            (item.id, f"{item.name}（内置）" if item.is_builtin else item.name)
            for item in self.repo.list_voice_pack_summaries()
        ]
        _select_or_add(self.voice_combo, voices, preset.voice_pack_id)
        layout.addWidget(self.voice_combo)

        layout.addWidget(QLabel("长期记忆库", card))
        self.vault_combo = QComboBox(card)
        vaults = [(item.id, item.filename) for item in self.repo.list_long_term_vaults()]
        _select_or_add(self.vault_combo, vaults, preset.long_term_vault_id)
        layout.addWidget(self.vault_combo)

        pitch_row = QHBoxLayout()
        pitch_row.addWidget(QLabel("音调微调", card))
        self.pitch_slider = QSlider(Qt.Orientation.Horizontal, card)
        self.pitch_slider.setRange(-12, 12)
        self.pitch_slider.setValue(int(round(preset.pitch_shift * 2.0)))
        self.pitch_slider.valueChanged.connect(self._on_pitch_changed)
        pitch_row.addWidget(self.pitch_slider, 1)
        self.pitch_value_label = QLabel("", card)
        self.pitch_value_label.setFixedWidth(76)
        pitch_row.addWidget(self.pitch_value_label)
        layout.addLayout(pitch_row)
        self._on_pitch_changed(self.pitch_slider.value())

        short_row = QHBoxLayout()
        short_lbl = QLabel("记忆自动整理时机", card)
        short_lbl.setToolTip("聊满对应文字量后自动整理成长期记忆")
        short_row.addWidget(short_lbl)
        self._short_term_kb_group = QButtonGroup(self)
        self.short_term_kb_buttons: dict[int, PushButton] = {}
        for size_kb in SHORT_TERM_SIZE_OPTIONS_KB:
            btn = PushButton(short_term_size_label(size_kb), card)
            btn.setCheckable(True)
            btn.setStyleSheet(CHECKABLE_BUTTON_STYLE)
            btn.setChecked(size_kb == preset.short_term_max_kb)
            btn.setToolTip(short_term_size_tooltip(size_kb))
            btn.clicked.connect(lambda checked=False, s=size_kb: self.set_short_term_max_kb(s))
            self._short_term_kb_group.addButton(btn, size_kb)
            self.short_term_kb_buttons[size_kb] = btn
            short_row.addWidget(btn)
        short_row.addStretch(1)
        layout.addLayout(short_row)

        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("用于整理记忆的 AI", card))
        self.consol_model_combo = QComboBox(card)
        self.consol_model_combo.setEditable(False)
        model_row.addWidget(self.consol_model_combo, 1)
        layout.addLayout(model_row)
        self._refresh_consol_models(selected=preset.consolidation_model_override)

        hint_lbl = QLabel(
            "聊满对应文字量后会自动整理进长期记忆。"
            f"选「{CONSOLIDATION_FOLLOW_GLOBAL_TEXT}」就是{CONSOLIDATION_FOLLOW_GLOBAL_HINT}；"
            "也可以单独指定一个 AI 来整理。",
            card,
        )
        hint_lbl.setWordWrap(True)
        hint_lbl.setStyleSheet(MUTED_TEXT_STYLE)
        layout.addWidget(hint_lbl)
        root.addWidget(card)

        footer = QHBoxLayout()
        footer.addStretch(1)
        self.copy_btn = PushButton("拷贝", self)
        self.copy_btn.clicked.connect(self._on_copy)
        footer.addWidget(self.copy_btn)
        self.export_btn = PushButton("导出", self)
        self.export_btn.setToolTip("导出为预设文件，可以分享给别人导入")
        self.export_btn.clicked.connect(self._on_export)
        footer.addWidget(self.export_btn)
        self.reset_btn = PushButton("还原出厂预设", self)
        self.reset_btn.setToolTip("把这个内置预设还原为出厂内容（会立即保存，不能撤销）")
        self.reset_btn.clicked.connect(self._on_reset)
        self.reset_btn.setVisible(preset.is_builtin)
        footer.addWidget(self.reset_btn)
        self.cancel_btn = PushButton("取消", self)
        self.cancel_btn.clicked.connect(self.reject)
        footer.addWidget(self.cancel_btn)
        self.save_btn = PrimaryPushButton("保存预设", self)
        self.save_btn.clicked.connect(self._on_save)
        footer.addWidget(self.save_btn)
        root.addLayout(footer)
        self.mark_clean()

    def dirty_snapshot(self) -> Any:
        return self.build_preset().model_dump(mode="json")

    # ------------------------------------------------------------------
    # Inline persona editing / creation next to the persona dropdown
    # ------------------------------------------------------------------

    def _current_persona(self) -> RolePersona | None:
        persona_id = self.persona_combo.currentData()
        return self.repo.get_persona(str(persona_id)) if persona_id else None

    def _sync_persona_buttons(self, *_args: Any) -> None:
        self.edit_persona_btn.setEnabled(self._current_persona() is not None)

    def _refresh_persona_combo(self, select_id: str | None = None) -> None:
        target = select_id or self.persona_combo.currentData() or self.preset.persona_id
        personas = [(item.id, item.name) for item in self.repo.list_personas()]
        self.persona_combo.blockSignals(True)
        try:
            _select_or_add(self.persona_combo, personas, str(target or ""))
        finally:
            self.persona_combo.blockSignals(False)
        self._sync_persona_buttons()

    def open_persona_editor(self, *, exec_dialog: bool = True) -> PersonaEditDialog | None:
        """「编辑人设…」: reuse :class:`PersonaEditDialog`, then refresh the dropdown."""
        persona = self._current_persona()
        if persona is None:
            return None
        dialog = PersonaEditDialog(self.repo, persona, self)
        dialog.persona_saved.connect(
            lambda saved: (self._refresh_persona_combo(saved.id), self.persona_saved.emit(saved))
        )
        dialog.asset_reset.connect(
            lambda restored: (
                self._refresh_persona_combo(restored.id),
                self.persona_saved.emit(restored),
            )
        )
        if exec_dialog:
            dialog.exec()
            dialog.deleteLater()
        return dialog

    def open_new_persona_wizard(self, *, exec_dialog: bool = True) -> PersonaWizardDialog:
        """「＋ 新建人设」: create a persona and select it in the dropdown."""
        dialog = PersonaWizardDialog(self.repo, self, skip_choice=True)
        dialog.persona_created.connect(
            lambda created: (
                self._refresh_persona_combo(created.id),
                self.persona_created.emit(created),
            )
        )
        if exec_dialog:
            dialog.exec()
            dialog.deleteLater()
        return dialog

    def _on_pitch_changed(self, slider_val: int) -> None:
        shift = slider_val / 2.0
        self.pitch_value_label.setText(
            f"{shift:+.1f} 半音" if shift != 0 else "0.0 半音"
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

    def build_preset(self) -> CharacterPreset:
        return CharacterPreset(
            id=self.preset.id,
            name=self.name_edit.text().strip(),
            is_builtin=self.preset.is_builtin,
            persona_id=self.persona_combo.currentData() or self.preset.persona_id,
            voice_pack_id=self.voice_combo.currentData() or self.preset.voice_pack_id,
            long_term_vault_id=self.vault_combo.currentData() or self.preset.long_term_vault_id,
            pitch_shift=self.pitch_slider.value() / 2.0,
            speed=self.preset.speed,
            short_term_max_kb=self.selected_short_term_max_kb(),
            consolidation_model_override=self.selected_consolidation_model(),
            notes=self.preset.notes,
        )

    def save_changes(self) -> bool:
        """Validate and save without closing; True when the preset was written."""
        name = self.name_edit.text().strip()
        if not name:
            InfoBar.warning(
                title="请填写预设名称",
                content="请给这个预设起一个好记的名字。",
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return False
        lowered = name.lower()
        for existing in self.repo.list_presets():
            if existing.id != self.preset.id and existing.name.strip().lower() == lowered:
                InfoBar.warning(
                    title="名称重复",
                    content=f"已存在同名预设「{existing.name}」，请换一个名字避免混淆。",
                    position=InfoBarPosition.TOP,
                    parent=self,
                )
                return False
        preset = self.build_preset()
        try:
            self.repo.save_preset(preset)
        except (OSError, ValueError) as exc:
            InfoBar.error(
                title="保存失败",
                content=friendly_error_zh(exc, fallback=str(exc)),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return False
        self.saved_preset = preset
        self.preset = preset
        self.setWindowTitle(f"编辑预设 · {preset.name}")
        self.mark_clean()
        self.preset_saved.emit(preset)
        return True

    def _on_save(self) -> None:
        if self.save_changes():
            self.accept()

    def export_to(
        self,
        dest_path: str | Path,
        *,
        include_memory: bool = True,
        include_voice_assets: bool = True,
    ) -> Path:
        return self.repo.export_preset_yaml(
            self.preset.id,
            dest_path,
            include_memory=include_memory,
            include_voice_assets=include_voice_assets,
        )

    def _vault_has_memory(self) -> bool:
        try:
            stats = self.repo.vault_stats(self.preset.long_term_vault_id)
        except Exception:
            return False
        return bool(stats.get("facts", 0) or stats.get("viewers", 0))

    def _on_export(self) -> None:
        if not self._resolve_unsaved_before("导出", self.save_changes):
            return
        include_memory = True
        # Only a visible dialog can be clicked by a user; programmatic calls skip the prompt.
        if self.isVisible() and self._vault_has_memory():
            answer = ask_include_memory(self)
            if answer is None:
                return
            include_memory = answer
        include_voice_assets = True
        if self.isVisible() and self.repo.voice_pack_has_portable_assets(
            self.preset.voice_pack_id
        ):
            include_voice_assets = ask_confirm(
                self,
                "预设导出包含可复用原音与声线资产",
                (
                    "完整导出会包含所引用声线的原始参考录音、有效参考音频与历史兼容的声线特征文件（如有），"
                    "超高档 IndexTTS 2.5 直接使用参考音频克隆无需固化特征；可在新设备上直接恢复和重新调整。"
                    "请仅分享给信任对象。"
                ),
                confirm_text="完整导出（含原音）",
                cancel_text="仅导出配置",
            )
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出预设文件",
            f"{self.preset.name}.preset.yaml",
            "预设文件 (*.preset.yaml *.yaml *.yml)",
        )
        if not file_path:
            return
        try:
            self.export_to(
                file_path,
                include_memory=include_memory,
                include_voice_assets=include_voice_assets,
            )
        except Exception as exc:
            InfoBar.error(
                title="导出失败",
                content=str(exc),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return
        InfoBar.success(
            title="已导出",
            content=f"已导出预设「{self.preset.name}」。",
            position=InfoBarPosition.TOP,
            parent=self,
        )

    def _on_copy(self) -> None:
        if not self._resolve_unsaved_before("拷贝", self.save_changes):
            return
        dialog = CopyAssetDialog(self.repo, "preset", self.preset.id, self)
        dialog.copied.connect(self._on_copied)
        dialog.exec()
        dialog.deleteLater()

    def _on_copied(self, new_preset: CharacterPreset) -> None:
        self.asset_copied.emit(new_preset)
        InfoBar.success(
            title="已拷贝",
            content=f"已生成预设副本「{new_preset.name}」。",
            position=InfoBarPosition.TOP,
            parent=self,
        )

    def _load_preset(self, preset: CharacterPreset) -> None:
        self.preset = preset
        self.setWindowTitle(f"编辑预设 · {preset.name}")
        self.name_edit.setText(preset.name)
        personas = [(item.id, item.name) for item in self.repo.list_personas()]
        _select_or_add(self.persona_combo, personas, preset.persona_id)
        voices = [
            (item.id, f"{item.name}（内置）" if item.is_builtin else item.name)
            for item in self.repo.list_voice_pack_summaries()
        ]
        _select_or_add(self.voice_combo, voices, preset.voice_pack_id)
        vaults = [(item.id, item.filename) for item in self.repo.list_long_term_vaults()]
        _select_or_add(self.vault_combo, vaults, preset.long_term_vault_id)
        self.pitch_slider.setValue(int(round(preset.pitch_shift * 2.0)))
        self._on_pitch_changed(self.pitch_slider.value())
        self.set_short_term_max_kb(preset.short_term_max_kb)
        self._refresh_consol_models(selected=preset.consolidation_model_override)
        self._sync_persona_buttons()
        self.mark_clean()

    def _on_reset(self) -> None:
        if not self.preset.is_builtin:
            return
        if not ask_confirm(
            self,
            FACTORY_RESET_TITLE,
            f"确定将「{self.preset.name}」恢复为出厂默认内容？当前修改将被覆盖。",
            confirm_text="还原并保存",
        ):
            return
        try:
            restored = reset_builtin_preset(self.repo, self.preset.id)
        except Exception as exc:
            InfoBar.error(
                title="恢复默认失败",
                content=str(exc),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return
        self._load_preset(restored)
        self.asset_reset.emit(restored)
        InfoBar.success(
            title="已恢复默认",
            content=f"预设「{restored.name}」已还原为出厂内容。",
            position=InfoBarPosition.TOP,
            parent=self,
        )


def _select_or_add(
    combo: QComboBox,
    items: Sequence[tuple[str, str]],
    current_id: str,
) -> None:
    combo.clear()
    current_index = -1
    for item_id, label in items:
        combo.addItem(label, item_id)
        if item_id == current_id:
            current_index = combo.count() - 1
    if current_index < 0 and current_id:
        combo.addItem(MISSING_ASSET_LABEL, current_id)
        combo.setItemData(combo.count() - 1, current_id, Qt.ItemDataRole.ToolTipRole)
        current_index = combo.count() - 1
    if current_index >= 0:
        combo.setCurrentIndex(current_index)


__all__ = [
    "EXPORT_MEMORY_QUESTION",
    "FACTORY_RESET_TITLE",
    "PersonaEditDialog",
    "PersonaWizardDialog",
    "PresetEditDialog",
    "BUILTIN_HINT_TEXT",
    "VaultInspectorDialog",
    "VaultWizardDialog",
    "VoiceEditDialog",
    "VoiceMixerPanel",
    "VoiceWizardDialog",
    "ask_confirm",
    "ask_include_memory",
    "voice_gender_from_label",
    "voice_gender_label",
    "voice_gender_option",
    "voice_track_summary",
]
