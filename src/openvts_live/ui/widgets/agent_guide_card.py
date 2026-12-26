"""Reusable prompt-card guiding users to connect an external AI Agent via MCP."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import PushButton

from openvts_live.storage.repository import AssetRepository
from openvts_live.ui.theme import MUTED_TEXT_STYLE, SUBTITLE_TEXT_STYLE

_SKILL_RELATIVE = Path("skills") / "openvts-live" / "SKILL.md"
_AGENT_CARD_STYLE = """
QFrame#AgentGuideCard {
    background-color: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 10px;
}
"""
_INPUT_STYLE = (
    "QLineEdit {"
    " background-color: #f9fafb;"
    " color: #374151;"
    " border: 1px solid #e5e7eb;"
    " border-radius: 6px;"
    " padding: 4px 8px;"
    " font-size: 12px;"
    "}"
)
_PROMPT_TITLE_STYLE = "color: #1f2937; font-size: 13px; font-weight: 600;"
_PROMPT_PREVIEW_STYLE = "color: #4b5563; font-size: 12px;"
_COPIED_STYLE = "color: #059669; font-size: 12px; font-weight: 600;"


def resolve_skill_path(
    *,
    skill_path: str | Path | None = None,
    app_root: str | Path | None = None,
) -> tuple[Path, bool]:
    """Resolve the local ``skills/openvts-live/SKILL.md`` path with fallbacks."""
    if skill_path is not None:
        explicit = Path(skill_path).expanduser()
        return explicit.resolve(), explicit.is_file()

    candidates: list[Path] = []
    if app_root is not None:
        candidates.append(Path(app_root).expanduser() / _SKILL_RELATIVE)
    env_root = os.environ.get("OPENVTS_APP_ROOT")
    if env_root and str(env_root).strip():
        candidates.append(Path(str(env_root).strip()).expanduser() / _SKILL_RELATIVE)
    candidates.append(Path(__file__).resolve().parents[4] / _SKILL_RELATIVE)
    candidates.append(Path.cwd() / _SKILL_RELATIVE)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve(), True
    fallback = candidates[0] if candidates else Path.cwd() / _SKILL_RELATIVE
    return fallback.resolve(), False


def _packaged_python_executable() -> Path | None:
    """Return the bundled runtime python.exe when running from a packaged install."""
    app_root = os.environ.get("OPENVTS_APP_ROOT")
    if not app_root or not str(app_root).strip():
        return None
    candidate = Path(str(app_root).strip()).expanduser() / "runtime" / "python" / "python.exe"
    return candidate if candidate.is_file() else None


def _quote_arg(value: str) -> str:
    """Quote one argument following the Win32 CommandLineToArgvW rules."""
    if value == "":
        return '""'
    out: list[str] = ['"']
    backslashes = 0
    for ch in value:
        if ch == "\\":
            backslashes += 1
        elif ch == '"':
            out.append("\\" * (backslashes * 2 + 1))
            out.append('"')
            backslashes = 0
        else:
            if backslashes:
                out.append("\\" * backslashes)
                backslashes = 0
            out.append(ch)
    if backslashes:
        out.append("\\" * (backslashes * 2))
    out.append('"')
    return "".join(out)


def build_mcp_command(repo: AssetRepository) -> str:
    """Build the copyable MCP stdio connection command for this workspace."""
    data_dir = str(Path(repo.base_dir).expanduser().resolve())
    python_exe = _packaged_python_executable()
    if python_exe is not None:
        return (
            f"{_quote_arg(str(python_exe))} -m openvts_live.cli mcp "
            f"--data-dir {_quote_arg(data_dir)}"
        )
    data_arg = data_dir.replace('"', chr(92) + '"')
    return f'openvts-live mcp --data-dir "{data_arg}"'


def build_prompt_templates(skill_path: str | Path) -> list[tuple[str, str]]:
    """Return the four one-click external-agent prompt templates."""
    skill = str(Path(skill_path))
    return [
        (
            "看录播/资料建预设",
            f"请先阅读 {skill}，然后帮我看这个主播的历史录播/资料：<在这里贴链接或文件路径>。"
            "总结她的性格、口癖、说话风格和边界，在 OpenVTS-Live 里挑最贴近的内置声线组合微调，"
            "并帮我创建好对应的完整预设（含人设、声线、长期记忆库）。",
        ),
        (
            "配置大模型接口",
            f"请先阅读 {skill}，帮我在 OpenVTS-Live 里配置大模型接口"
            "（服务商/协议/地址/模型/思考等级），先读取脱敏配置再修改并测试连通性。",
        ),
        (
            "调一个更贴近的声线",
            f"请先阅读 {skill}，先查看内置音色目录，"
            "帮我按性别、语种和听感挑选几个音色混音并调好音调/语速，保存到 OpenVTS-Live 语音库。",
        ),
        (
            "把短期记忆整理成长期记忆",
            f"请先阅读 {skill}，帮我读取 OpenVTS-Live 里待整理的短期记忆，"
            "按 7 个维度清洗去重后，写入指定的长期记忆库。",
        ),
    ]


class AgentGuideCard(QFrame):
    """Prompt card with copyable Skill path, MCP command, and preset prompts."""

    def __init__(
        self,
        repo: AssetRepository,
        parent: QWidget | None = None,
        *,
        compact: bool = False,
        app_root: str | Path | None = None,
        skill_path: str | Path | None = None,
    ) -> None:
        super().__init__(parent)
        self.repo = repo
        self.compact = bool(compact)
        self.setObjectName("AgentGuideCard")
        self.setStyleSheet(_AGENT_CARD_STYLE)
        self.skill_path, self.skill_exists = resolve_skill_path(
            skill_path=skill_path,
            app_root=app_root,
        )
        self.mcp_command = build_mcp_command(repo)
        self.prompt_templates = build_prompt_templates(self.skill_path)
        self.skill_copy_btn: PushButton
        self.mcp_copy_btn: PushButton
        self.prompt_buttons: list[PushButton] = []
        self.prompt_feedback_labels: list[QLabel] = []
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(8)

        title = QLabel("让 AI 助手帮你操作（进阶）", self)
        title.setStyleSheet(SUBTITLE_TEXT_STYLE)
        root.addWidget(title)

        intro = QLabel(
            "不想一项项手动填？把下面的内容复制给你常用的 AI 聊天助手，"
            "它就能帮你建角色、调声音、配置 AI 服务和整理记忆。",
            self,
        )
        intro.setWordWrap(True)
        intro.setStyleSheet(MUTED_TEXT_STYLE)
        root.addWidget(intro)

        skill_heading = self._make_label("给 AI 看的操作说明文件")
        skill_heading.setToolTip(
            "本地 Skill 文件路径：粘贴给 AI 助手，让它先读这份说明再动手。"
        )
        root.addWidget(skill_heading)
        skill_row = QHBoxLayout()
        skill_row.setSpacing(8)
        self.skill_path_edit = QLineEdit(self)
        self.skill_path_edit.setReadOnly(True)
        self.skill_path_edit.setStyleSheet(_INPUT_STYLE)
        display_path = str(self.skill_path)
        if not self.skill_exists:
            display_path = f"{display_path}（未找到）"
        self.skill_path_edit.setText(display_path)
        self.skill_path_edit.setCursorPosition(0)
        self.skill_path_edit.setToolTip(str(self.skill_path))
        skill_row.addWidget(self.skill_path_edit, 1)
        self.skill_feedback_label = QLabel("", self)
        self.skill_feedback_label.setStyleSheet(_COPIED_STYLE)
        skill_row.addWidget(self.skill_feedback_label)
        self.skill_copy_btn = self._make_copy_button("复制说明文件路径", self)
        self.skill_copy_btn.clicked.connect(self.copy_skill_path)
        skill_row.addWidget(self.skill_copy_btn)
        root.addLayout(skill_row)

        mcp_heading = self._make_label("外部 AI 助手接入命令")
        mcp_heading.setToolTip(
            "MCP（stdio）启动命令：粘贴到支持 MCP 的 AI 助手的「工具 / 连接器」设置里，"
            "它就能直接操作本软件。"
        )
        root.addWidget(mcp_heading)
        mcp_row = QHBoxLayout()
        mcp_row.setSpacing(8)
        self.mcp_command_edit = QLineEdit(self)
        self.mcp_command_edit.setReadOnly(True)
        self.mcp_command_edit.setStyleSheet(_INPUT_STYLE)
        self.mcp_command_edit.setText(self.mcp_command)
        self.mcp_command_edit.setCursorPosition(0)
        self.mcp_command_edit.setToolTip(self.mcp_command)
        mcp_row.addWidget(self.mcp_command_edit, 1)
        self.mcp_feedback_label = QLabel("", self)
        self.mcp_feedback_label.setStyleSheet(_COPIED_STYLE)
        mcp_row.addWidget(self.mcp_feedback_label)
        self.mcp_copy_btn = self._make_copy_button("复制接入命令", self)
        self.mcp_copy_btn.clicked.connect(self.copy_mcp_command)
        mcp_row.addWidget(self.mcp_copy_btn)
        root.addLayout(mcp_row)

        paste_hint = QLabel(
            "接入命令要粘贴到 AI 助手的「工具 / 连接器」设置里；说明文件路径直接发给它即可。",
            self,
        )
        paste_hint.setWordWrap(True)
        paste_hint.setStyleSheet(MUTED_TEXT_STYLE)
        root.addWidget(paste_hint)

        if self.compact:
            hint = QLabel(
                "完整的现成提示词在「人设库 → 新建/编辑人设 → 进阶：让其他 AI 帮你写人设」里。",
                self,
            )
            hint.setWordWrap(True)
            hint.setStyleSheet(MUTED_TEXT_STYLE)
            root.addWidget(hint)
            return

        prompt_heading = QLabel("现成提示词（点一下就能复制）", self)
        prompt_heading.setStyleSheet(_PROMPT_TITLE_STYLE)
        root.addWidget(prompt_heading)

        for index, (prompt_title, prompt_text) in enumerate(self.prompt_templates):
            root.addWidget(self._build_prompt_item(index, prompt_title, prompt_text))

    @staticmethod
    def _make_label(text: str) -> QLabel:
        label = QLabel(text)
        label.setStyleSheet("color: #374151; font-size: 12px; font-weight: 600;")
        return label

    @staticmethod
    def _make_copy_button(text: str, parent: QWidget) -> PushButton:
        button = PushButton(text, parent)
        button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        return button

    def _build_prompt_item(
        self,
        index: int,
        prompt_title: str,
        prompt_text: str,
    ) -> QWidget:
        item = QWidget(self)
        layout = QVBoxLayout(item)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setSpacing(4)

        header = QHBoxLayout()
        header.setSpacing(8)
        title = QLabel(prompt_title, item)
        title.setStyleSheet(_PROMPT_TITLE_STYLE)
        header.addWidget(title)
        header.addStretch(1)
        feedback = QLabel("", item)
        feedback.setStyleSheet(_COPIED_STYLE)
        header.addWidget(feedback)
        button = self._make_copy_button("复制提示词", item)
        button.clicked.connect(lambda checked=False, i=index: self.copy_prompt(i))
        header.addWidget(button)
        layout.addLayout(header)

        preview = QLabel(prompt_text, item)
        preview.setWordWrap(True)
        preview.setTextInteractionFlags(
            preview.textInteractionFlags() | Qt.TextInteractionFlag.TextSelectableByMouse
        )
        preview.setStyleSheet(_PROMPT_PREVIEW_STYLE)
        layout.addWidget(preview)

        self.prompt_buttons.append(button)
        self.prompt_feedback_labels.append(feedback)
        return item

    def _copy_to_clipboard(self, text: str, feedback: QLabel | None = None) -> bool:
        app = QApplication.instance()
        if app is None:
            return False
        clipboard = app.clipboard()
        if clipboard is None:
            return False
        clipboard.setText(text)
        if feedback is not None:
            feedback.setText("已复制")
            QTimer.singleShot(1600, lambda target=feedback: target.setText(""))
        return True

    def copy_skill_path(self) -> bool:
        return self._copy_to_clipboard(str(self.skill_path), self.skill_feedback_label)

    def copy_mcp_command(self) -> bool:
        return self._copy_to_clipboard(self.mcp_command, self.mcp_feedback_label)

    def copy_prompt(self, index: int) -> bool:
        if not 0 <= index < len(self.prompt_templates):
            raise IndexError(f"Unknown prompt template index: {index}")
        _title, prompt_text = self.prompt_templates[index]
        feedback = (
            self.prompt_feedback_labels[index]
            if index < len(self.prompt_feedback_labels)
            else None
        )
        return self._copy_to_clipboard(prompt_text, feedback)


__all__ = [
    "AgentGuideCard",
    "build_mcp_command",
    "build_prompt_templates",
    "resolve_skill_path",
]
