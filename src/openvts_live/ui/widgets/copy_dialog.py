"""Compact Fluent copy dialog shared by every card detail dialog."""

from __future__ import annotations

from typing import Any, Literal

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import CheckBox, PrimaryPushButton, PushButton

from openvts_live.storage.repository import AssetRepository
from openvts_live.ui.theme import (
    MUTED_TEXT_STYLE,
    TITLE_TEXT_STYLE,
    WARNING_BANNER_STYLE,
    make_card,
)
from openvts_live.ui.widgets.friendly_errors import friendly_name_error_zh

_KIND_LABELS: dict[str, str] = {
    "preset": "预设",
    "persona": "人设",
    "voice": "声线",
    "vault": "记忆库",
}

SaveFirstChoice = Literal["save", "saved", "cancel"]
SAVE_AND_CONTINUE_TEXT = "保存并继续"
USE_SAVED_TEXT = "使用已保存版本"


def ask_save_before_continue(parent: QWidget | None, action: str) -> SaveFirstChoice:
    """Ask whether unsaved edits should be saved before 「拷贝」/「导出」.

    Returns ``"save"`` (save first, then continue), ``"saved"`` (continue with the
    last saved version) or ``"cancel"``. Cancel is the default / Esc button.
    """
    box = QMessageBox(parent)
    box.setWindowTitle("有未保存的修改")
    box.setIcon(QMessageBox.Icon.Question)
    box.setText(
        f"你有还没保存的修改。{action}会使用最近一次保存的内容，要先保存吗？"
    )
    save_btn = box.addButton(SAVE_AND_CONTINUE_TEXT, QMessageBox.ButtonRole.AcceptRole)
    saved_btn = box.addButton(USE_SAVED_TEXT, QMessageBox.ButtonRole.DestructiveRole)
    cancel_btn = box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(cancel_btn)
    box.setEscapeButton(cancel_btn)
    box.exec()
    clicked = box.clickedButton()
    if clicked is save_btn:
        return "save"
    if clicked is saved_btn:
        return "saved"
    return "cancel"


class CopyAssetDialog(QDialog):
    """Prompt for a unique new name (and preset deep-copy options) before copying an asset."""

    copied = Signal(object)

    def __init__(
        self,
        repo: AssetRepository,
        asset_kind: str,
        asset_id: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        if asset_kind not in _KIND_LABELS:
            raise ValueError(f"不支持的拷贝类型：{asset_kind!r}")
        self.repo = repo
        self.asset_kind = asset_kind
        self.asset_id = asset_id
        self.copied_asset: Any | None = None
        self._original_name = self._resolve_original_name()
        self._kind_label = _KIND_LABELS[asset_kind]

        self.setWindowTitle(f"拷贝{self._kind_label}")
        self.setStyleSheet("QDialog { background-color: #f8fafc; }")
        self.setFixedWidth(480)
        self._build_ui()
        self._prefill()
        self._validate()

    def _resolve_original_name(self) -> str:
        if self.asset_kind == "preset":
            asset = self.repo.get_preset(self.asset_id)
            if asset is None:
                raise FileNotFoundError(f"找不到预设：{self.asset_id}")
            return asset.name
        if self.asset_kind == "persona":
            asset = self.repo.get_persona(self.asset_id)
            if asset is None:
                raise FileNotFoundError(f"找不到人设：{self.asset_id}")
            return asset.name
        if self.asset_kind == "voice":
            asset = self.repo.get_voice_pack(self.asset_id)
            if asset is None:
                raise FileNotFoundError(f"找不到声线：{self.asset_id}")
            return asset.name
        asset = self.repo.get_long_term_vault(self.asset_id)
        if asset is None:
            raise FileNotFoundError(f"找不到记忆库：{self.asset_id}")
        return asset.id

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 18)
        root.setSpacing(12)

        title = QLabel(f"拷贝{self._kind_label}", self)
        title.setStyleSheet(TITLE_TEXT_STYLE)
        root.addWidget(title)

        subtitle = QLabel(
            f"为「{self._original_name}」创建一份独立副本（按最近一次保存的内容），"
            "原来的不会被修改。",
            self,
        )
        subtitle.setStyleSheet(MUTED_TEXT_STYLE)
        subtitle.setWordWrap(True)
        root.addWidget(subtitle)

        card, layout = make_card(self, margins=(18, 16, 18, 16))
        layout.setSpacing(8)
        layout.addWidget(QLabel(f"新{self._kind_label}名称 *", card))

        self.name_edit = QLineEdit(card)
        self.name_edit.setMinimumHeight(34)
        self.name_edit.textChanged.connect(self._validate)
        layout.addWidget(self.name_edit)

        if self.asset_kind == "vault":
            vault_hint = QLabel(
                "会用这个名字另存一个独立的记忆库，全部记忆和观众档案一起复制。", card
            )
            vault_hint.setStyleSheet(MUTED_TEXT_STYLE)
            vault_hint.setWordWrap(True)
            layout.addWidget(vault_hint)

        if self.asset_kind == "preset":
            divider = QWidget(card)
            divider.setFixedHeight(1)
            divider.setStyleSheet("background-color: #e5e7eb; border: none;")
            layout.addWidget(divider)

            options_title = QLabel("同时拷贝关联资产", card)
            options_title.setStyleSheet("color: #374151; font-size: 13px; font-weight: 600;")
            layout.addWidget(options_title)

            self.copy_persona_cb = CheckBox("同时拷贝人设", card)
            self.copy_voice_cb = CheckBox("同时拷贝声线", card)
            self.copy_vault_cb = CheckBox("同时拷贝记忆库", card)
            options = (
                (self.copy_persona_cb, "生成可自由编辑的人设副本"),
                (self.copy_voice_cb, "生成可自由混音的声线副本"),
                (self.copy_vault_cb, "复制全部长期记忆与观众档案"),
            )
            for checkbox, hint_text in options:
                row = QHBoxLayout()
                row.setSpacing(10)
                checkbox.setChecked(True)
                row.addWidget(checkbox)
                hint = QLabel(hint_text, card)
                hint.setStyleSheet("color: #6b7280; font-size: 12px;")
                row.addWidget(hint, 1)
                layout.addLayout(row)
        else:
            self.copy_persona_cb = None
            self.copy_voice_cb = None
            self.copy_vault_cb = None

        root.addWidget(card)

        self.warning_banner = QFrame(self)
        self.warning_banner.setStyleSheet(WARNING_BANNER_STYLE)
        self.warning_banner.setObjectName("WarningBanner")
        warning_layout = QHBoxLayout(self.warning_banner)
        warning_layout.setContentsMargins(12, 8, 12, 8)
        self.warning_label = QLabel("", self.warning_banner)
        self.warning_label.setWordWrap(True)
        self.warning_label.setStyleSheet(
            "color: #9a3412; font-size: 12px; background: transparent;"
        )
        warning_layout.addWidget(self.warning_label, 1)
        self.warning_banner.setVisible(False)
        root.addWidget(self.warning_banner)

        footer = QHBoxLayout()
        footer.addStretch(1)
        self.cancel_btn = PushButton("取消", self)
        self.cancel_btn.clicked.connect(self.reject)
        footer.addWidget(self.cancel_btn)
        self.confirm_btn = PrimaryPushButton("确认拷贝", self)
        self.confirm_btn.clicked.connect(self._on_confirm)
        footer.addWidget(self.confirm_btn)
        root.addLayout(footer)

    def _prefill(self) -> None:
        self.name_edit.setText(f"{self._original_name}（副本）")
        self.name_edit.selectAll()
        self.name_edit.setFocus()

    def _show_warning(self, message: str) -> None:
        self.warning_label.setText(message)
        self.warning_banner.setVisible(True)
        self.confirm_btn.setEnabled(False)

    def _clear_warning(self) -> None:
        self.warning_label.clear()
        self.warning_banner.setVisible(False)
        self.confirm_btn.setEnabled(True)

    def validation_error(self) -> str | None:
        cleaned = self.name_edit.text().strip()
        if not cleaned:
            return f"请输入新{self._kind_label}名称。"
        if self.asset_kind == "vault":
            try:
                conflict = self.repo.vault_name_conflict(cleaned)
            except ValueError as exc:
                return friendly_name_error_zh(exc)
            if conflict is not None:
                existing_filename, suggested = conflict
                return (
                    f"已存在同名记忆库「{existing_filename}」，请换一个名字"
                    f"（建议：{suggested}）。"
                )
            return None
        lowered = cleaned.lower()
        if self.asset_kind == "preset":
            names = [item.name for item in self.repo.list_presets()]
        elif self.asset_kind == "persona":
            names = [item.name for item in self.repo.list_personas()]
        else:
            names = [item.name for item in self.repo.list_voice_pack_summaries()]
        if any(name.strip().lower() == lowered for name in names):
            return f"已存在同名{self._kind_label}「{cleaned}」，请换一个名字避免混淆。"
        return None

    def _validate(self) -> bool:
        error = self.validation_error()
        if error:
            self._show_warning(error)
            return False
        self._clear_warning()
        return True

    def _on_confirm(self) -> None:
        if not self._validate():
            return
        new_name = self.name_edit.text().strip()
        try:
            if self.asset_kind == "preset":
                result = self.repo.copy_preset(
                    self.asset_id,
                    new_name,
                    copy_persona=bool(
                        self.copy_persona_cb is not None and self.copy_persona_cb.isChecked()
                    ),
                    copy_voice=bool(
                        self.copy_voice_cb is not None and self.copy_voice_cb.isChecked()
                    ),
                    copy_vault=bool(
                        self.copy_vault_cb is not None and self.copy_vault_cb.isChecked()
                    ),
                )
            elif self.asset_kind == "persona":
                result = self.repo.copy_persona(self.asset_id, new_name)
            elif self.asset_kind == "voice":
                result = self.repo.copy_voice_pack(self.asset_id, new_name)
            else:
                result = self.repo.copy_long_term_vault(self.asset_id, new_name)
        except Exception as exc:
            self._show_warning(str(exc))
            return
        self.copied_asset = result
        self.copied.emit(result)
        self.accept()


__all__ = [
    "SAVE_AND_CONTINUE_TEXT",
    "USE_SAVED_TEXT",
    "CopyAssetDialog",
    "SaveFirstChoice",
    "ask_save_before_continue",
]
