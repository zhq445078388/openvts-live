"""Reusable long-term memory vault picker with atomic duplicate-name protection."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import InfoBar, InfoBarPosition, PrimaryPushButton, PushButton

from openvts_live.models.assets import LongTermVaultMeta, normalize_vault_key
from openvts_live.storage.repository import AssetRepository, VaultAlreadyExistsError
from openvts_live.ui.theme import (
    MUTED_TEXT_STYLE,
    SUBTITLE_TEXT_STYLE,
    WARNING_BANNER_STYLE,
    make_card,
)
from openvts_live.ui.widgets.friendly_errors import friendly_name_error_zh

STAGED_VAULT_ID = "__staged_vault__"
EXISTING_MODE_LABEL = "使用已有记忆库（和其他角色共用）"
CREATE_MODE_LABEL = "新建专属记忆库（推荐）"


def default_vault_name_for(persona_name: str) -> str:
    """Suggested dedicated memory-library name for a character, e.g. ``小星的记忆``."""
    cleaned = persona_name.strip()
    return f"{cleaned}的记忆" if cleaned else "新角色的记忆"


class LongTermVaultPickerWidget(QWidget):
    """Pick an existing shared ``.db`` vault or safely create a new blank one.

    Enforces live duplicate-name detection, blocks confirmation on conflict,
    and offers one-click recovery buttons (use suggested name / mount existing).
    Hosts can call :meth:`suggest_new_vault_name` to pre-fill a dedicated
    「<人设名>的记忆」 library; a user-typed name is never overwritten.
    """

    vault_selected = Signal(str)
    vault_created = Signal(object)

    def __init__(
        self,
        repo: AssetRepository,
        parent: QWidget | None = None,
        *,
        allow_create: bool = True,
    ) -> None:
        super().__init__(parent)
        self.repo = repo
        self._allow_create = allow_create
        self._selected_vault_id: str | None = None
        self._staged_vault: dict[str, Any] | None = None
        self._conflict_existing_filename: str | None = None
        self._conflict_suggested_name: str | None = None
        self._conflict_vault_key: str | None = None
        self._auto_name: str | None = None
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        card, layout = make_card(self)
        title = QLabel("选择长期记忆库", card)
        title.setStyleSheet(SUBTITLE_TEXT_STYLE)
        layout.addWidget(title)

        hint = QLabel(
            "推荐给每个角色新建专属记忆库，观众记忆不会串；"
            "也可以和其他角色共用一个已有的记忆库。",
            card,
        )
        hint.setStyleSheet(MUTED_TEXT_STYLE)
        hint.setWordWrap(True)
        layout.addWidget(hint)

        # Mode switch
        mode_row = QHBoxLayout()
        self._mode_group = QButtonGroup(self)
        self.existing_radio = QRadioButton(EXISTING_MODE_LABEL, card)
        self.create_radio = QRadioButton(CREATE_MODE_LABEL, card)
        self._mode_group.addButton(self.existing_radio)
        self._mode_group.addButton(self.create_radio)
        mode_row.addWidget(self.existing_radio)
        mode_row.addWidget(self.create_radio)
        mode_row.addStretch(1)
        layout.addLayout(mode_row)

        self.existing_radio.setChecked(True)
        self.existing_radio.toggled.connect(self._on_mode_changed)
        self.create_radio.toggled.connect(self._on_mode_changed)
        if not self._allow_create:
            self.create_radio.setVisible(False)

        # Existing vaults panel
        self.existing_panel = QWidget(card)
        existing_layout = QVBoxLayout(self.existing_panel)
        existing_layout.setContentsMargins(0, 4, 0, 0)
        existing_layout.setSpacing(6)

        self.vault_list = QListWidget(self.existing_panel)
        self.vault_list.setMinimumHeight(110)
        self.vault_list.currentItemChanged.connect(self._on_existing_selection_changed)
        existing_layout.addWidget(self.vault_list)

        self.empty_existing_label = QLabel(
            f"当前还没有记忆库，请切换到「{CREATE_MODE_LABEL}」。", self.existing_panel
        )
        self.empty_existing_label.setStyleSheet(MUTED_TEXT_STYLE)
        existing_layout.addWidget(self.empty_existing_label)
        layout.addWidget(self.existing_panel)

        # Create new vault panel
        self.create_panel = QWidget(card)
        create_layout = QVBoxLayout(self.create_panel)
        create_layout.setContentsMargins(0, 4, 0, 0)
        create_layout.setSpacing(8)

        name_row = QHBoxLayout()
        self.name_input = QLineEdit(self.create_panel)
        self.name_input.setPlaceholderText("例如：小星的粉丝记忆")
        self.name_input.textChanged.connect(self._on_name_changed)
        name_row.addWidget(self.name_input, 1)
        create_layout.addLayout(name_row)

        self.desc_input = QLineEdit(self.create_panel)
        self.desc_input.setPlaceholderText("备注（可选），例如：主号长期粉丝记忆")
        create_layout.addWidget(self.desc_input)

        # Live duplicate-name warning banner
        self.duplicate_warning_banner = QFrame(self.create_panel)
        self.duplicate_warning_banner.setObjectName("WarningBanner")
        self.duplicate_warning_banner.setStyleSheet(WARNING_BANNER_STYLE)
        warn_layout = QVBoxLayout(self.duplicate_warning_banner)
        warn_layout.setContentsMargins(12, 10, 12, 10)
        warn_layout.setSpacing(8)

        self.warning_label = QLabel("", self.duplicate_warning_banner)
        self.warning_label.setWordWrap(True)
        self.warning_label.setStyleSheet("color: #9a3412; font-size: 12px;")
        warn_layout.addWidget(self.warning_label)

        warn_btn_row = QHBoxLayout()
        self.use_suggested_btn = PushButton("改用建议新名", self.duplicate_warning_banner)
        self.use_suggested_btn.clicked.connect(self._on_use_suggested_name)
        warn_btn_row.addWidget(self.use_suggested_btn)

        self.mount_existing_btn = PushButton("改为直接挂载该已有库", self.duplicate_warning_banner)
        self.mount_existing_btn.clicked.connect(self._on_mount_existing)
        warn_btn_row.addWidget(self.mount_existing_btn)
        warn_btn_row.addStretch(1)
        warn_layout.addLayout(warn_btn_row)

        self.duplicate_warning_banner.setVisible(False)
        create_layout.addWidget(self.duplicate_warning_banner)

        # Invalid name hint
        self.validation_label = QLabel("", self.create_panel)
        self.validation_label.setStyleSheet("color: #b91c1c; font-size: 12px;")
        self.validation_label.setVisible(False)
        create_layout.addWidget(self.validation_label)

        confirm_row = QHBoxLayout()
        confirm_row.addStretch(1)
        self.create_confirm_btn = PrimaryPushButton("创建并使用", self.create_panel)
        self.create_confirm_btn.clicked.connect(self._on_create_confirm)
        confirm_row.addWidget(self.create_confirm_btn)
        create_layout.addLayout(confirm_row)

        layout.addWidget(self.create_panel)
        root.addWidget(card)

        self._on_mode_changed()

    def refresh(self) -> None:
        vaults = self.repo.list_long_term_vaults()
        current_id = self._selected_vault_id
        if current_id == STAGED_VAULT_ID and self._staged_vault is None:
            current_id = None
        self.vault_list.clear()

        if self._staged_vault is not None:
            staged = self._staged_vault
            staged_item = QListWidgetItem(
                f"{staged['name']}（导入待保存）  |  "
                f"{int(staged.get('facts_count', 0))} 条记忆 · "
                f"{int(staged.get('viewers_count', 0))} 位观众"
            )
            staged_item.setData(256, STAGED_VAULT_ID)
            self.vault_list.addItem(staged_item)

        for vault in vaults:
            stats = self.repo.vault_stats(vault.id)
            mounted = self.repo.get_vault_mounted_presets(vault.id)
            parts = [vault.filename]
            parts.append(f"{stats['facts']} 条记忆 · {stats['viewers']} 位观众")
            if mounted:
                parts.append(f"{len(mounted)} 个角色在用")
            item = QListWidgetItem("  |  ".join(parts))
            item.setData(256, vault.id)  # Qt.UserRole
            self.vault_list.addItem(item)

        has_vaults = len(vaults) > 0 or self._staged_vault is not None
        self.vault_list.setVisible(has_vaults)
        self.empty_existing_label.setVisible(not has_vaults)

        if has_vaults:
            selected_row = 0
            if current_id:
                for idx in range(self.vault_list.count()):
                    if self.vault_list.item(idx).data(256) == current_id:
                        selected_row = idx
                        break
            self.vault_list.setCurrentRow(selected_row)
            self._selected_vault_id = self.vault_list.item(selected_row).data(256)
        elif self._allow_create:
            self.create_radio.setChecked(True)

        self._validate_new_name()

    def set_staged_vault(
        self,
        name: str,
        *,
        description: str = "",
        facts_count: int = 0,
        viewers_count: int = 0,
    ) -> str:
        """Show an in-memory imported vault placeholder and select it."""
        self._staged_vault = {
            "name": name,
            "description": description,
            "facts_count": facts_count,
            "viewers_count": viewers_count,
        }
        self.refresh()
        self.select_vault(STAGED_VAULT_ID)
        return STAGED_VAULT_ID

    def clear_staged_vault(self) -> None:
        self._staged_vault = None
        if self._selected_vault_id == STAGED_VAULT_ID:
            self._selected_vault_id = None
        self.refresh()

    def selected_vault_id(self) -> str | None:
        return self._selected_vault_id

    def set_create_mode(self, enabled: bool) -> None:
        if enabled and self._allow_create:
            self.create_radio.setChecked(True)
        else:
            self.existing_radio.setChecked(True)

    def select_vault(self, vault_id: str) -> bool:
        self.existing_radio.setChecked(True)
        for idx in range(self.vault_list.count()):
            item = self.vault_list.item(idx)
            if item.data(256) == vault_id:
                self.vault_list.setCurrentRow(idx)
                self._selected_vault_id = vault_id
                self.vault_selected.emit(vault_id)
                return True
        return False

    def _on_mode_changed(self) -> None:
        creating = self.create_radio.isChecked()
        self.existing_panel.setVisible(not creating)
        self.create_panel.setVisible(creating)
        if creating:
            self._validate_new_name()

    def _on_existing_selection_changed(
        self,
        current: QListWidgetItem | None,
        previous: QListWidgetItem | None,
    ) -> None:
        del previous
        if current is None:
            return
        vault_id = current.data(256)
        if isinstance(vault_id, str):
            self._selected_vault_id = vault_id
            self.vault_selected.emit(vault_id)

    def _on_name_changed(self, text: str) -> None:
        del text
        self._validate_new_name()

    def _show_conflict(
        self,
        existing_filename: str,
        suggested_name: str,
        vault_key: str,
    ) -> None:
        self._conflict_existing_filename = existing_filename
        self._conflict_suggested_name = suggested_name
        self._conflict_vault_key = vault_key
        self.warning_label.setText(
            f"已存在同名记忆库「{existing_filename}」，为避免覆盖原有记忆已禁用创建。"
            f"建议改用「{suggested_name}」，或直接使用这个已有的库。"
        )
        self.duplicate_warning_banner.setVisible(True)
        self.create_confirm_btn.setEnabled(False)

    def _clear_conflict(self) -> None:
        self._conflict_existing_filename = None
        self._conflict_suggested_name = None
        self._conflict_vault_key = None
        self.duplicate_warning_banner.setVisible(False)

    def _validate_new_name(self) -> None:
        raw = self.name_input.text().strip()
        if not raw:
            self._clear_conflict()
            self.validation_label.setVisible(False)
            self.create_confirm_btn.setEnabled(False)
            return

        try:
            vault_key = normalize_vault_key(raw)
        except ValueError as exc:
            self._clear_conflict()
            self.validation_label.setText(friendly_name_error_zh(exc))
            self.validation_label.setToolTip(str(exc))
            self.validation_label.setVisible(True)
            self.create_confirm_btn.setEnabled(False)
            return

        self.validation_label.setVisible(False)
        conflict = self.repo.vault_name_conflict(raw)
        if conflict is not None:
            existing_filename, suggested_name = conflict
            self._show_conflict(existing_filename, suggested_name, vault_key)
            return

        self._clear_conflict()
        self.create_confirm_btn.setEnabled(True)

    def _on_use_suggested_name(self) -> None:
        if self._conflict_suggested_name:
            self.name_input.setText(self._conflict_suggested_name)

    def _on_mount_existing(self) -> None:
        target = self._conflict_vault_key
        if not target:
            return
        self.refresh()
        self.select_vault(target)

    def has_pending_create(self) -> bool:
        """True when 「新建专属记忆库」 is chosen (typed name or not, nothing created yet)."""
        return bool(self._allow_create and self.create_radio.isChecked())

    def suggest_new_vault_name(self, name: str) -> bool:
        """Pre-fill the create-new name (made unique) unless the user already typed one.

        Returns True when the field was (re)filled.
        """
        current = self.name_input.text().strip()
        if current and current != self._auto_name:
            return False
        candidate = name.strip()
        if not candidate:
            return False
        try:
            conflict = self.repo.vault_name_conflict(candidate)
        except ValueError:
            return False
        if conflict is not None:
            candidate = conflict[1]
        self._auto_name = candidate
        if candidate != current:
            self.name_input.setText(candidate)
        return True

    def is_name_auto_filled(self) -> bool:
        current = self.name_input.text().strip()
        return bool(current) and current == self._auto_name

    def commit_pending_create(self) -> bool:
        """Create the typed new vault (same path as 「创建并使用」).

        Returns True when a vault was created and selected; False when the name is
        empty/invalid/conflicting (the inline validation explains why).
        """
        if not self.name_input.text().strip():
            self.validation_label.setText(
                f"请先输入新记忆库的名称，或切回「{EXISTING_MODE_LABEL}」。"
            )
            self.validation_label.setVisible(True)
            return False
        before = self._selected_vault_id
        self._validate_new_name()
        if not self.create_confirm_btn.isEnabled():
            return False
        self._on_create_confirm()
        return bool(self._selected_vault_id) and self._selected_vault_id != before

    def _on_create_confirm(self) -> None:
        raw = self.name_input.text().strip()
        desc = self.desc_input.text().strip()
        try:
            meta: LongTermVaultMeta = self.repo.create_long_term_vault(raw, description=desc)
        except VaultAlreadyExistsError as exc:
            self._show_conflict(exc.existing_filename, exc.suggested_name, exc.vault_key)
            return
        except ValueError as exc:
            self.validation_label.setText(friendly_name_error_zh(exc))
            self.validation_label.setToolTip(str(exc))
            self.validation_label.setVisible(True)
            self.create_confirm_btn.setEnabled(False)
            return

        self._selected_vault_id = meta.id
        self._auto_name = None
        self.name_input.clear()
        self.desc_input.clear()
        self.refresh()
        self.select_vault(meta.id)
        self.vault_created.emit(meta)
        InfoBar.success(
            title="已创建",
            content=f"已新建记忆库「{meta.filename}」。",
            position=InfoBarPosition.TOP,
            parent=self,
        )


__all__ = [
    "CREATE_MODE_LABEL",
    "EXISTING_MODE_LABEL",
    "STAGED_VAULT_ID",
    "LongTermVaultPickerWidget",
    "default_vault_name_for",
]
