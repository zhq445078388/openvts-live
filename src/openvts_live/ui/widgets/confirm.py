"""Shared cancel-default confirmation dialog helper for Fluent widgets."""

from __future__ import annotations

from PySide6.QtWidgets import QMessageBox, QWidget


def ask_confirm(
    parent: QWidget | None,
    title: str,
    text: str,
    *,
    confirm_text: str = "删除",
    cancel_text: str = "取消",
) -> bool:
    """Show a cancel-default confirmation dialog and return True only on confirm."""
    box = QMessageBox(parent)
    box.setWindowTitle(title)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setText(text)
    confirm_btn = box.addButton(confirm_text, QMessageBox.ButtonRole.DestructiveRole)
    cancel_btn = box.addButton(cancel_text, QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(cancel_btn)
    box.setEscapeButton(cancel_btn)
    box.exec()
    return box.clickedButton() is confirm_btn


__all__ = ["ask_confirm"]
