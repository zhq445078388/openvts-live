"""Manual-first persona editor with a reusable external-Agent guide card."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import CheckBox, InfoBar, InfoBarPosition, PrimaryPushButton, PushButton

from openvts_live.logging_setup import get_logger
from openvts_live.models.assets import (
    PERSONA_SCENE_STYLE_KEYS,
    PERSONA_SCENE_STYLE_LABELS,
    EmotionDurationsConfig,
    ExampleDialogue,
    FaceParamsConfig,
    MBTIProfile,
    RolePersona,
    ThinkingHabitsConfig,
)
from openvts_live.models.persona_patch import (
    clean_example_dialogues,
    clean_line_list,
    clean_scene_styles,
    clean_tag_list,
    normalize_persona_draft,
)
from openvts_live.storage.repository import AssetRepository
from openvts_live.ui.theme import MUTED_TEXT_STYLE, SUBTITLE_TEXT_STYLE, make_card
from openvts_live.ui.widgets.agent_guide_card import AgentGuideCard
from openvts_live.ui.widgets.friendly_errors import friendly_error_zh
from openvts_live.ui.widgets.mbti_sliders import MBTISlidersWidget

logger = get_logger("ui.persona_editor")

_SCENE_PLACEHOLDERS: dict[str, str] = {
    "welcome": "例如：热情地叫出名字，问问是第一次来吗",
    "gift": "例如：先夸礼物，再小小撒个娇道谢",
    "roast": "例如：假装生气地怼回去，但别真的凶",
    "idle": "例如：自言自语聊聊今天的小事",
    "farewell": "例如：舍不得地说晚安，约好下次再见",
}
_EXAMPLE_ARROWS: tuple[str, ...] = ("→", "->", "=>")
MIN_SENTENCE_CAP = 4  # RolePersona.max_sentence_chars lower bound
GUIDE_TOGGLE_TEXT = "进阶：让其他 AI 帮你写人设"
FINE_TUNE_TOGGLE_TEXT = "进阶：表情与动作微调"
SECTION_RESET_TEXT = "重置这一项"


def _toggle_label(text: str, expanded: bool) -> str:
    return f"{text} {'▾' if expanded else '▸'}"


def _split_tags(raw: str) -> list[str]:
    return clean_tag_list(raw)


def _parse_example_lines(raw: str) -> list[dict[str, str]]:
    """Parse ``观众的话 → 角色的回复`` lines (a line without an arrow is a reply alone)."""
    items: list[dict[str, str]] = []
    for line in raw.splitlines():
        text = line.strip()
        if not text:
            continue
        user, reply = "", text
        for arrow in _EXAMPLE_ARROWS:
            if arrow in text:
                user, reply = (part.strip() for part in text.split(arrow, 1))
                break
        items.append({"user": user, "reply": reply})
    return clean_example_dialogues(items)


def _format_example_lines(items: list[Any]) -> str:
    lines: list[str] = []
    for item in items:
        user = item.user if isinstance(item, ExampleDialogue) else str(item.get("user", ""))
        reply = item.reply if isinstance(item, ExampleDialogue) else str(item.get("reply", ""))
        lines.append(f"{user} → {reply}" if user.strip() else reply)
    return "\n".join(lines)


class PersonaEditorWidget(QWidget):
    """Single-source manual persona editor reused in the library and wizards.

    The main pane is a directly editable manual form, followed by the optional
    「说话风格」 section. Advanced extras stay collapsed by default: the reusable
    :class:`AgentGuideCard` (copyable prompts for an external AI helper) behind
    「进阶：让其他 AI 帮你写人设」, and the thinking / face / emotion-duration
    sliders behind 「进阶：表情与动作微调」. Intentionally excludes .role.yaml
    import controls (those stay exclusively in the top-level Persona Library).
    """

    persona_saved = Signal(object)

    def __init__(
        self,
        repo: AssetRepository,
        parent: QWidget | None = None,
        *,
        app_root: str | Path | None = None,
        skill_path: str | Path | None = None,
    ) -> None:
        super().__init__(parent)
        self.repo = repo
        self._current_id: str | None = None
        self._has_mbti = False
        self._build_ui(app_root=app_root, skill_path=skill_path)
        self.reset_draft()

    def _build_ui(
        self,
        *,
        app_root: str | Path | None = None,
        skill_path: str | Path | None = None,
    ) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        root.addWidget(self.splitter, 1)

        form_card, form_layout = make_card(self.splitter, margins=(18, 16, 18, 16))
        form_card.setMinimumWidth(0)
        form_layout.setSpacing(6)
        form_header = QHBoxLayout()
        form_title = QLabel("手动填写人设", form_card)
        form_title.setStyleSheet(SUBTITLE_TEXT_STYLE)
        form_header.addWidget(form_title, 1)
        self.guide_toggle_btn = PushButton(_toggle_label(GUIDE_TOGGLE_TEXT, False), form_card)
        self.guide_toggle_btn.setToolTip(
            "把现成的说明和提示词复制给你常用的 AI 助手，让它帮你写人设、配声音、整理记忆。"
        )
        self.guide_toggle_btn.clicked.connect(self._toggle_guide)
        form_header.addWidget(self.guide_toggle_btn)
        form_layout.addLayout(form_header)
        form_hint = QLabel(
            "直接填写下面的表单就可以；想让其他 AI 助手代写，点右上角的「进阶」按钮。",
            form_card,
        )
        form_hint.setWordWrap(True)
        form_hint.setStyleSheet(MUTED_TEXT_STYLE)
        form_layout.addWidget(form_hint)

        self.name_label = QLabel("角色名称", form_card)
        form_layout.addWidget(self.name_label)
        self.name_edit = QLineEdit(form_card)
        self.name_edit.setPlaceholderText("给角色起个名字")
        form_layout.addWidget(self.name_edit)

        self.traits_label = QLabel("性格关键词（逗号分隔）", form_card)
        form_layout.addWidget(self.traits_label)
        self.traits_edit = QLineEdit(form_card)
        self.traits_edit.setPlaceholderText("例如：温柔, 幽默, 爱吐槽")
        form_layout.addWidget(self.traits_edit)

        form_layout.addWidget(QLabel("动作与表情习惯（逗号分隔）", form_card))
        self.habits_edit = QLineEdit(form_card)
        self.habits_edit.setPlaceholderText("例如：笑的时候歪头, 害羞会低头")
        form_layout.addWidget(self.habits_edit)

        form_layout.addWidget(QLabel("边界与禁忌（逗号分隔）", form_card))
        self.boundaries_edit = QLineEdit(form_card)
        self.boundaries_edit.setPlaceholderText("例如：不谈隐私, 不引战")
        form_layout.addWidget(self.boundaries_edit)

        self.filter_profanity_checkbox = CheckBox("过滤脏话、黄色笑话与性相关话题", form_card)
        self.filter_profanity_checkbox.setChecked(True)
        self.filter_profanity_checkbox.setToolTip(
            "开启后会在人设提示词中加入通用的内容安全底线，不维护任何词表。"
        )
        form_layout.addWidget(self.filter_profanity_checkbox)

        form_layout.addWidget(QLabel("人设设定", form_card))
        self.prompt_edit = QPlainTextEdit(form_card)
        self.prompt_edit.setPlaceholderText("描述说话语气、自我介绍与互动风格...")
        self.prompt_edit.setMinimumHeight(88)
        form_layout.addWidget(self.prompt_edit, 1)

        self.guide_scroll = QScrollArea(self.splitter)
        self.guide_scroll.setWidgetResizable(True)
        self.guide_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.guide_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.guide_scroll.setStyleSheet(
            "QScrollArea { border: none; background: transparent; }"
        )
        self.agent_guide_card = AgentGuideCard(
            self.repo,
            self.guide_scroll,
            app_root=app_root,
            skill_path=skill_path,
        )
        self.guide_scroll.setWidget(self.agent_guide_card)
        self.guide_card = self.agent_guide_card
        self.splitter.setSizes([470, 430])
        # Advanced: collapsed by default so the form gets the full width.
        self.guide_scroll.setVisible(False)

        # 「说话风格」 sits directly under the main form.
        root.addWidget(self._build_speech_style_card())

        self.mbti_sliders = MBTISlidersWidget(mbti_enabled=False, parent=self)
        root.addWidget(self.mbti_sliders)

        # Advanced: expression & motion fine-tuning (three slider cards), collapsed.
        self.fine_tune_toggle_btn = PushButton(
            _toggle_label(FINE_TUNE_TOGGLE_TEXT, False), self
        )
        self.fine_tune_toggle_btn.setToolTip(
            "思考小动作、眼睛与嘴巴幅度、表情时长；不调也能正常直播。"
        )
        self.fine_tune_toggle_btn.clicked.connect(self._toggle_fine_tune)
        fine_tune_row = QHBoxLayout()
        fine_tune_row.addWidget(self.fine_tune_toggle_btn)
        fine_tune_row.addStretch(1)
        root.addLayout(fine_tune_row)

        self.fine_tune_body = QWidget(self)
        fine_tune_layout = QVBoxLayout(self.fine_tune_body)
        fine_tune_layout.setContentsMargins(0, 0, 0, 0)
        fine_tune_layout.setSpacing(10)
        root.addWidget(self.fine_tune_body)
        ft_parent = self.fine_tune_body

        # Per-persona weighted thinking micro-actions card
        th_card, th_layout = make_card(ft_parent, margins=(14, 10, 14, 10))
        th_header = QHBoxLayout()
        th_title = QLabel("思考小动作（等 AI 想回复时随机做，全部为 0 就关闭）", th_card)
        th_title.setStyleSheet(SUBTITLE_TEXT_STYLE)
        th_title.setWordWrap(True)
        th_header.addWidget(th_title, 1)
        self.reset_thinking_btn = PushButton(SECTION_RESET_TEXT, th_card)
        self.reset_thinking_btn.setToolTip("只把这一组滑块恢复为默认值（保存后才生效）")
        self.reset_thinking_btn.clicked.connect(self._reset_thinking_habits)
        th_header.addWidget(self.reset_thinking_btn)
        th_layout.addLayout(th_header)

        th_grid = QGridLayout()
        th_grid.setSpacing(8)
        self._thinking_sliders: dict[str, QSlider] = {}
        self._thinking_labels: dict[str, QLabel] = {}
        habit_specs = (
            ("brow_raise", "挑眉思索"),
            ("look_up", "眼神上飘"),
            ("tilt_head", "轻歪头"),
            ("pout_think", "抿嘴嘟嘴"),
            ("nod_think", "轻点头琢磨"),
            ("glance_side", "眼神侧扫"),
        )
        defaults = ThinkingHabitsConfig()
        for idx, (key, label_zh) in enumerate(habit_specs):
            r_idx = idx // 2
            c_base = (idx % 2) * 3
            name_lbl = QLabel(label_zh, th_card)
            name_lbl.setStyleSheet("color: #374151; font-size: 12px;")
            slider = QSlider(Qt.Orientation.Horizontal, th_card)
            slider.setRange(0, 100)
            slider.setValue(int(getattr(defaults, key)))
            val_lbl = QLabel(str(getattr(defaults, key)), th_card)
            val_lbl.setFixedWidth(28)
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            val_lbl.setStyleSheet("color: #4b5563; font-size: 12px; font-weight: 600;")
            slider.valueChanged.connect(lambda v, lbl=val_lbl: lbl.setText(str(v)))
            th_grid.addWidget(name_lbl, r_idx, c_base)
            th_grid.addWidget(slider, r_idx, c_base + 1)
            th_grid.addWidget(val_lbl, r_idx, c_base + 2)
            self._thinking_sliders[key] = slider
            self._thinking_labels[key] = val_lbl
        th_layout.addLayout(th_grid)
        fine_tune_layout.addWidget(th_card)

        # Per-persona eye & mouth parameter overrides card
        fp_card, fp_layout = make_card(ft_parent, margins=(14, 10, 14, 10))
        fp_header = QHBoxLayout()
        fp_title = QLabel("眼睛与嘴巴幅度", fp_card)
        fp_title.setStyleSheet(SUBTITLE_TEXT_STYLE)
        fp_header.addWidget(fp_title, 1)
        self.reset_face_params_btn = PushButton(SECTION_RESET_TEXT, fp_card)
        self.reset_face_params_btn.setToolTip("只把这一组滑块恢复为默认值（保存后才生效）")
        self.reset_face_params_btn.clicked.connect(self._reset_face_params)
        fp_header.addWidget(self.reset_face_params_btn)
        fp_layout.addLayout(fp_header)

        fp_defaults = FaceParamsConfig()
        fp_grid = QGridLayout()
        fp_grid.setSpacing(8)

        eye_lbl = QLabel("待机睁眼大小", fp_card)
        eye_lbl.setStyleSheet("color: #374151; font-size: 12px;")
        self.eye_open_idle_slider = QSlider(Qt.Orientation.Horizontal, fp_card)
        self.eye_open_idle_slider.setRange(20, 100)
        self.eye_open_idle_slider.setSingleStep(1)
        self.eye_open_idle_slider.setPageStep(5)
        self.eye_open_idle_slider.setValue(int(round(fp_defaults.eye_open_idle * 100)))
        self.eye_open_idle_value = QLabel(f"{fp_defaults.eye_open_idle:.2f}", fp_card)
        self.eye_open_idle_value.setFixedWidth(44)
        self.eye_open_idle_value.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.eye_open_idle_value.setStyleSheet("color: #4b5563; font-size: 12px; font-weight: 600;")
        self.eye_open_idle_slider.valueChanged.connect(
            lambda v: self.eye_open_idle_value.setText(f"{v / 100.0:.2f}")
        )
        eye_hint = QLabel("默认 0.70；如果形象看起来像在瞪眼，可以调低", fp_card)
        eye_hint.setStyleSheet(MUTED_TEXT_STYLE)
        fp_grid.addWidget(eye_lbl, 0, 0)
        fp_grid.addWidget(self.eye_open_idle_slider, 0, 1)
        fp_grid.addWidget(self.eye_open_idle_value, 0, 2)
        fp_grid.addWidget(eye_hint, 1, 1, 1, 2)

        mouth_lbl = QLabel("说话张嘴幅度", fp_card)
        mouth_lbl.setStyleSheet("color: #374151; font-size: 12px;")
        self.mouth_open_scale_slider = QSlider(Qt.Orientation.Horizontal, fp_card)
        self.mouth_open_scale_slider.setRange(20, 200)
        self.mouth_open_scale_slider.setSingleStep(5)
        self.mouth_open_scale_slider.setPageStep(10)
        self.mouth_open_scale_slider.setValue(int(round(fp_defaults.mouth_open_scale * 100)))
        self.mouth_open_scale_value = QLabel(f"{fp_defaults.mouth_open_scale:.2f}×", fp_card)
        self.mouth_open_scale_value.setFixedWidth(44)
        self.mouth_open_scale_value.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.mouth_open_scale_value.setStyleSheet(
            "color: #4b5563; font-size: 12px; font-weight: 600;"
        )
        self.mouth_open_scale_slider.valueChanged.connect(
            lambda v: self.mouth_open_scale_value.setText(f"{v / 100.0:.2f}×")
        )
        mouth_hint = QLabel("默认 1.00；张嘴太小可调大，太大可调小", fp_card)
        mouth_hint.setStyleSheet(MUTED_TEXT_STYLE)
        fp_grid.addWidget(mouth_lbl, 2, 0)
        fp_grid.addWidget(self.mouth_open_scale_slider, 2, 1)
        fp_grid.addWidget(self.mouth_open_scale_value, 2, 2)
        fp_grid.addWidget(mouth_hint, 3, 1, 1, 2)

        fp_layout.addLayout(fp_grid)
        fine_tune_layout.addWidget(fp_card)

        # Per-persona default emotion durations & surprised mouth-hold card
        ed_card, ed_layout = make_card(ft_parent, margins=(14, 10, 14, 10))
        ed_header = QHBoxLayout()
        ed_title = QLabel("表情默认时长（秒）", ed_card)
        ed_title.setStyleSheet(SUBTITLE_TEXT_STYLE)
        ed_header.addWidget(ed_title, 1)
        self.reset_emotion_durations_btn = PushButton(SECTION_RESET_TEXT, ed_card)
        self.reset_emotion_durations_btn.setToolTip(
            "只把这一组滑块恢复为默认值（保存后才生效）"
        )
        self.reset_emotion_durations_btn.clicked.connect(self._reset_emotion_durations)
        ed_header.addWidget(self.reset_emotion_durations_btn)
        ed_layout.addLayout(ed_header)

        ed_defaults = EmotionDurationsConfig()
        ed_grid = QGridLayout()
        ed_grid.setSpacing(8)
        self._emotion_duration_sliders: dict[str, QSlider] = {}
        self._emotion_duration_labels: dict[str, QLabel] = {}
        self._emotion_duration_over_max: dict[str, float] = {}
        duration_specs = (
            ("smile", "微笑"),
            ("happy", "开心"),
            ("sad", "委屈"),
            ("angry", "生气"),
            ("surprised", "惊讶"),
            ("shy", "害羞"),
            ("thinking", "思考"),
        )
        for idx, (key, label_zh) in enumerate(duration_specs):
            r_idx = idx // 2
            c_base = (idx % 2) * 3
            name_lbl = QLabel(label_zh, ed_card)
            name_lbl.setStyleSheet("color: #374151; font-size: 12px;")
            slider = QSlider(Qt.Orientation.Horizontal, ed_card)
            slider.setRange(5, 300)
            slider.setSingleStep(5)
            slider.setPageStep(10)
            default_val = float(getattr(ed_defaults, key))
            slider.setValue(int(round(default_val * 10)))
            val_lbl = QLabel(f"{default_val:.1f} s", ed_card)
            val_lbl.setFixedWidth(48)
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            val_lbl.setStyleSheet("color: #4b5563; font-size: 12px; font-weight: 600;")
            slider.valueChanged.connect(
                lambda v, k=key, lbl=val_lbl: self._on_emotion_duration_slider_changed(
                    k, v, lbl
                )
            )
            ed_grid.addWidget(name_lbl, r_idx, c_base)
            ed_grid.addWidget(slider, r_idx, c_base + 1)
            ed_grid.addWidget(val_lbl, r_idx, c_base + 2)
            self._emotion_duration_sliders[key] = slider
            self._emotion_duration_labels[key] = val_lbl

        hold_lbl = QLabel("惊讶张嘴保持", ed_card)
        hold_lbl.setStyleSheet("color: #374151; font-size: 12px;")
        hold_lbl.setToolTip(
            "惊讶触发的前 N 秒保留张嘴吃惊效果，之后让位给说话口型（0 = 说话时立刻让位）"
        )
        self.surprised_mouth_hold_slider = QSlider(Qt.Orientation.Horizontal, ed_card)
        self.surprised_mouth_hold_slider.setRange(0, 500)
        self.surprised_mouth_hold_slider.setSingleStep(5)
        self.surprised_mouth_hold_slider.setPageStep(25)
        self.surprised_mouth_hold_slider.setValue(
            int(round(ed_defaults.surprised_mouth_hold_sec * 100))
        )
        self.surprised_mouth_hold_slider.setToolTip(hold_lbl.toolTip())
        self.surprised_mouth_hold_value = QLabel(
            f"{ed_defaults.surprised_mouth_hold_sec:.2f} s", ed_card
        )
        self.surprised_mouth_hold_value.setFixedWidth(48)
        self.surprised_mouth_hold_value.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.surprised_mouth_hold_value.setStyleSheet(
            "color: #4b5563; font-size: 12px; font-weight: 600;"
        )
        self.surprised_mouth_hold_slider.valueChanged.connect(
            self._on_surprised_mouth_hold_slider_changed
        )
        self._surprised_mouth_hold_over_max: float | None = None
        ed_grid.addWidget(hold_lbl, 3, 3)
        ed_grid.addWidget(self.surprised_mouth_hold_slider, 3, 4)
        ed_grid.addWidget(self.surprised_mouth_hold_value, 3, 5)

        ed_hint = QLabel(
            "未指定时长时按以上秒数自动回正（惊讶张嘴保持：前 N 秒保留吃惊张嘴，"
            "随后让位给说话口型，0 = 立刻让位）",
            ed_card,
        )
        ed_hint.setWordWrap(True)
        ed_hint.setStyleSheet(MUTED_TEXT_STYLE)
        ed_grid.addWidget(ed_hint, 4, 0, 1, 6)
        ed_layout.addLayout(ed_grid)
        fine_tune_layout.addWidget(ed_card)
        self.fine_tune_body.setVisible(False)

        action_row = QHBoxLayout()
        action_row.addStretch(1)
        self.save_btn = PrimaryPushButton("保存人设", self)
        self.save_btn.clicked.connect(self._on_save)
        action_row.addWidget(self.save_btn)
        root.addLayout(action_row)

    def _build_speech_style_card(self) -> QWidget:
        """Collapsible optional "说话风格" section (catchphrases, samples, scenes, lines)."""
        card, layout = make_card(self, margins=(14, 10, 14, 10))
        header = QHBoxLayout()
        title = QLabel("说话风格（可选）", card)
        title.setStyleSheet(SUBTITLE_TEXT_STYLE)
        header.addWidget(title, 1)
        self.speech_style_toggle_btn = PushButton("展开", card)
        self.speech_style_toggle_btn.clicked.connect(self._toggle_speech_style)
        header.addWidget(self.speech_style_toggle_btn)
        layout.addLayout(header)

        hint = QLabel("填了会让角色说话更像本人；不填也完全可以正常直播。", card)
        hint.setWordWrap(True)
        hint.setStyleSheet(MUTED_TEXT_STYLE)
        layout.addWidget(hint)

        self.speech_style_body = QWidget(card)
        body = QVBoxLayout(self.speech_style_body)
        body.setContentsMargins(0, 4, 0, 0)
        body.setSpacing(6)

        def _multi_line(label: str, placeholder: str, height: int = 64) -> QPlainTextEdit:
            body.addWidget(QLabel(label, self.speech_style_body))
            edit = QPlainTextEdit(self.speech_style_body)
            edit.setPlaceholderText(placeholder)
            edit.setFixedHeight(height)
            body.addWidget(edit)
            return edit

        self.catchphrases_edit = _multi_line(
            "口头禅（每行一句）",
            "例如：\n好耶！\n这个我熟～",
        )
        self.example_dialogues_edit = _multi_line(
            "说话示例（每行一条：观众说的话 → 角色怎么回）",
            "例如：\n今天吃了什么？ → 嘿嘿，偷偷告诉你，是草莓蛋糕～\n"
            "主播好可爱 → 哼哼，算你有眼光！",
            height=84,
        )
        example_hint = QLabel(
            "最多参考前 4 条，角色会学语气，不会照搬原话。", self.speech_style_body
        )
        example_hint.setWordWrap(True)
        example_hint.setStyleSheet(MUTED_TEXT_STYLE)
        body.addWidget(example_hint)

        body.addWidget(QLabel("不同场景怎么回应", self.speech_style_body))
        scene_grid = QGridLayout()
        scene_grid.setSpacing(6)
        self.scene_style_edits: dict[str, QLineEdit] = {}
        for row, key in enumerate(PERSONA_SCENE_STYLE_KEYS):
            scene_label = QLabel(PERSONA_SCENE_STYLE_LABELS[key], self.speech_style_body)
            scene_grid.addWidget(scene_label, row, 0)
            edit = QLineEdit(self.speech_style_body)
            edit.setPlaceholderText(_SCENE_PLACEHOLDERS.get(key, ""))
            scene_grid.addWidget(edit, row, 1)
            self.scene_style_edits[key] = edit
        body.addLayout(scene_grid)

        cap_row = QHBoxLayout()
        cap_row.addWidget(QLabel("每句话最多说几个字", self.speech_style_body))
        self.max_sentence_chars_spin = QSpinBox(self.speech_style_body)
        self.max_sentence_chars_spin.setRange(0, 200)
        self.max_sentence_chars_spin.setSpecialValueText("不限制")
        self.max_sentence_chars_spin.setValue(0)
        self._last_sentence_cap = 0
        self.max_sentence_chars_spin.valueChanged.connect(self._on_sentence_cap_changed)
        cap_row.addWidget(self.max_sentence_chars_spin)
        cap_row.addStretch(1)
        body.addLayout(cap_row)

        self.topic_pool_edit = _multi_line(
            "冷场时可以聊的话题（每行一个）",
            "例如：\n最近在追的番\n周末想去哪玩",
        )
        self.ack_fillers_edit = _multi_line(
            "听到你说话时先应一声（每行一句）",
            "例如：\n嗯？\n诶——\n我想想哦",
        )
        self.error_fallback_edit = _multi_line(
            "网络卡住时的救场话（每行一句）",
            "例如：\n哎呀，刚刚走神了一下\n诶，信号好像卡了，我们继续",
        )

        self.speech_style_body.setVisible(False)
        layout.addWidget(self.speech_style_body)
        return card

    def _on_sentence_cap_changed(self, value: int) -> None:
        """Skip the invalid 1-3 range: stepping up from 0 lands on 4, stepping down from 4 on 0."""
        if 1 <= value < MIN_SENTENCE_CAP:
            target = 0 if self._last_sentence_cap >= MIN_SENTENCE_CAP else MIN_SENTENCE_CAP
            self._last_sentence_cap = target
            self.max_sentence_chars_spin.setValue(target)
            return
        self._last_sentence_cap = value

    def _toggle_speech_style(self) -> None:
        self._set_speech_style_expanded(self.speech_style_body.isHidden())

    def _toggle_guide(self) -> None:
        self._set_guide_expanded(self.guide_scroll.isHidden())

    def _set_guide_expanded(self, expanded: bool) -> None:
        """Show/hide the external-AI guide card (same pattern as 「说话风格」)."""
        self.guide_scroll.setVisible(expanded)
        self.guide_toggle_btn.setText(_toggle_label(GUIDE_TOGGLE_TEXT, expanded))

    def is_guide_expanded(self) -> bool:
        return not self.guide_scroll.isHidden()

    def _toggle_fine_tune(self) -> None:
        self._set_fine_tune_expanded(self.fine_tune_body.isHidden())

    def _set_fine_tune_expanded(self, expanded: bool) -> None:
        """Show/hide the three expression & motion slider cards."""
        self.fine_tune_body.setVisible(expanded)
        self.fine_tune_toggle_btn.setText(_toggle_label(FINE_TUNE_TOGGLE_TEXT, expanded))

    def is_fine_tune_expanded(self) -> bool:
        return not self.fine_tune_body.isHidden()

    def set_identity_fields_visible(
        self,
        visible: bool,
        *,
        traits_label: str | None = None,
    ) -> None:
        """Hide name / content filter when a host wizard already asks for them.

        The keyword field stays visible (hosts may merge it with their own tags);
        pass ``traits_label`` to explain how it combines with the host's input.
        """
        for widget in (self.name_label, self.name_edit, self.filter_profanity_checkbox):
            widget.setVisible(visible)
        self.traits_label.setText(traits_label or "性格关键词（逗号分隔）")

    def _set_speech_style_expanded(self, expanded: bool) -> None:
        self.speech_style_body.setVisible(expanded)
        self.speech_style_toggle_btn.setText("收起" if expanded else "展开")

    def _speech_style_from_widgets(self) -> dict[str, Any]:
        cap = int(self.max_sentence_chars_spin.value())
        if 1 <= cap < MIN_SENTENCE_CAP:
            cap = MIN_SENTENCE_CAP  # never silently turn a small limit into "no limit"
        return {
            "catchphrases": clean_line_list(self.catchphrases_edit.toPlainText()),
            "example_dialogues": _parse_example_lines(
                self.example_dialogues_edit.toPlainText()
            ),
            "scene_styles": clean_scene_styles(
                {key: edit.text() for key, edit in self.scene_style_edits.items()}
            ),
            "max_sentence_chars": cap if cap >= MIN_SENTENCE_CAP else None,
            "topic_pool": clean_line_list(self.topic_pool_edit.toPlainText()),
            "ack_fillers": clean_line_list(self.ack_fillers_edit.toPlainText()),
            "error_fallback_lines": clean_line_list(self.error_fallback_edit.toPlainText()),
        }

    def _apply_speech_style(self, source: dict[str, Any] | RolePersona) -> None:
        def _get(name: str) -> Any:
            if isinstance(source, RolePersona):
                return getattr(source, name)
            return source.get(name)

        self.catchphrases_edit.setPlainText("\n".join(_get("catchphrases") or []))
        self.example_dialogues_edit.setPlainText(
            _format_example_lines(list(_get("example_dialogues") or []))
        )
        scenes = dict(_get("scene_styles") or {})
        for key, edit in self.scene_style_edits.items():
            edit.setText(str(scenes.get(key, "")))
        cap = _get("max_sentence_chars")
        self.max_sentence_chars_spin.setValue(int(cap) if isinstance(cap, int) else 0)
        self.topic_pool_edit.setPlainText("\n".join(_get("topic_pool") or []))
        self.ack_fillers_edit.setPlainText("\n".join(_get("ack_fillers") or []))
        self.error_fallback_edit.setPlainText("\n".join(_get("error_fallback_lines") or []))
        has_content = any(
            (
                _get("catchphrases"),
                _get("example_dialogues"),
                scenes,
                cap,
                _get("topic_pool"),
                _get("ack_fillers"),
                _get("error_fallback_lines"),
            )
        )
        self._set_speech_style_expanded(bool(has_content))

    # ------------------------------------------------------------------
    # Draft <-> widgets synchronization
    # ------------------------------------------------------------------

    def set_mbti_visible(self, visible: bool) -> None:
        """Show or hide the embedded MBTI slider block (e.g. dedicated wizard step)."""
        self.mbti_sliders.setVisible(visible)

    def _draft_from_widgets(self) -> dict[str, Any]:
        mbti: dict[str, Any] | None = None
        if self.mbti_sliders.is_mbti_enabled() or self._has_mbti:
            values = self.mbti_sliders.get_values()
            mbti = {
                "enabled": self.mbti_sliders.is_mbti_enabled(),
                "ei": values["ei"],
                "sn": values["sn"],
                "tf": values["tf"],
                "jp": values["jp"],
            }
        return {
            "id": self._current_id or "draft",
            "name": self.name_edit.text().strip(),
            "system_prompt": self.prompt_edit.toPlainText().strip(),
            "traits": _split_tags(self.traits_edit.text()),
            "vts_habits": _split_tags(self.habits_edit.text()),
            "boundaries": _split_tags(self.boundaries_edit.text()),
            "filter_profanity_and_nsfw": self.filter_profanity_checkbox.isChecked(),
            "mbti": mbti,
            **self._speech_style_from_widgets(),
        }

    def draft_snapshot(self) -> dict[str, Any]:
        """Side-effect-free comparable view of every editable field (for "unsaved changes")."""
        return {
            **self._draft_from_widgets(),
            "thinking_habits": self._thinking_habits_from_widgets().model_dump(mode="json"),
            "face_params": self._face_params_from_widgets().model_dump(mode="json"),
            "emotion_durations": self._emotion_durations_from_widgets().model_dump(mode="json"),
        }

    def _apply_draft_to_widgets(self, draft: dict[str, Any]) -> None:
        norm = normalize_persona_draft(draft)
        self._apply_speech_style(norm)
        self._current_id = None if norm["id"] == "draft" else norm["id"]
        self.name_edit.setText(norm["name"])
        self.traits_edit.setText(", ".join(norm["traits"]))
        self.habits_edit.setText(", ".join(norm["vts_habits"]))
        self.boundaries_edit.setText(", ".join(norm["boundaries"]))
        self.filter_profanity_checkbox.setChecked(bool(norm["filter_profanity_and_nsfw"]))
        self.prompt_edit.setPlainText(norm["system_prompt"])
        mbti = norm["mbti"]
        self._has_mbti = mbti is not None
        if mbti is not None:
            self.mbti_sliders.set_values(
                {
                    "ei": int(mbti["ei"]),
                    "sn": int(mbti["sn"]),
                    "tf": int(mbti["tf"]),
                    "jp": int(mbti["jp"]),
                }
            )
            self.mbti_sliders.set_mbti_enabled(bool(mbti.get("enabled", True)))
        else:
            self.mbti_sliders.set_values({"ei": 50, "sn": 50, "tf": 50, "jp": 50})
            self.mbti_sliders.set_mbti_enabled(False)

    def _thinking_habits_from_widgets(self) -> ThinkingHabitsConfig:
        return ThinkingHabitsConfig(
            **{key: int(slider.value()) for key, slider in self._thinking_sliders.items()}
        )

    def _apply_thinking_habits(self, cfg: ThinkingHabitsConfig | dict[str, Any] | None) -> None:
        resolved = (
            cfg
            if isinstance(cfg, ThinkingHabitsConfig)
            else (
                ThinkingHabitsConfig.model_validate(cfg)
                if isinstance(cfg, dict)
                else ThinkingHabitsConfig()
            )
        )
        for key, slider in self._thinking_sliders.items():
            slider.setValue(int(getattr(resolved, key)))

    def _reset_thinking_habits(self) -> None:
        self._apply_thinking_habits(ThinkingHabitsConfig())

    def _face_params_from_widgets(self) -> FaceParamsConfig:
        eye_val = round(self.eye_open_idle_slider.value() / 100.0, 2)
        mouth_val = round(self.mouth_open_scale_slider.value() / 100.0, 2)
        return FaceParamsConfig(eye_open_idle=eye_val, mouth_open_scale=mouth_val)

    def _apply_face_params(self, cfg: FaceParamsConfig | dict[str, Any] | None) -> None:
        resolved = (
            cfg
            if isinstance(cfg, FaceParamsConfig)
            else (
                FaceParamsConfig.model_validate(cfg)
                if isinstance(cfg, dict)
                else FaceParamsConfig()
            )
        )
        self.eye_open_idle_slider.setValue(int(round(resolved.eye_open_idle * 100)))
        self.eye_open_idle_value.setText(f"{resolved.eye_open_idle:.2f}")
        self.mouth_open_scale_slider.setValue(int(round(resolved.mouth_open_scale * 100)))
        self.mouth_open_scale_value.setText(f"{resolved.mouth_open_scale:.2f}×")

    def _reset_face_params(self) -> None:
        self._apply_face_params(FaceParamsConfig())

    def _on_emotion_duration_slider_changed(
        self, key: str, value: int, label: QLabel
    ) -> None:
        self._emotion_duration_over_max.pop(key, None)
        label.setText(f"{value / 10.0:.1f} s")

    def _on_surprised_mouth_hold_slider_changed(self, value: int) -> None:
        self._surprised_mouth_hold_over_max = None
        self.surprised_mouth_hold_value.setText(f"{value / 100.0:.2f} s")

    def _emotion_durations_from_widgets(self) -> EmotionDurationsConfig:
        payload: dict[str, float] = {}
        for key, slider in self._emotion_duration_sliders.items():
            if key in self._emotion_duration_over_max:
                payload[key] = float(self._emotion_duration_over_max[key])
            else:
                payload[key] = round(slider.value() / 10.0, 1)
        if self._surprised_mouth_hold_over_max is not None:
            payload["surprised_mouth_hold_sec"] = float(self._surprised_mouth_hold_over_max)
        else:
            payload["surprised_mouth_hold_sec"] = round(
                self.surprised_mouth_hold_slider.value() / 100.0, 2
            )
        return EmotionDurationsConfig(**payload)

    def _apply_emotion_durations(
        self, cfg: EmotionDurationsConfig | dict[str, Any] | None
    ) -> None:
        resolved = (
            cfg
            if isinstance(cfg, EmotionDurationsConfig)
            else (
                EmotionDurationsConfig.model_validate(cfg)
                if isinstance(cfg, dict)
                else EmotionDurationsConfig()
            )
        )
        self._emotion_duration_over_max.clear()
        for key, slider in self._emotion_duration_sliders.items():
            val = float(getattr(resolved, key))
            slider.blockSignals(True)
            if val > 30.0:
                self._emotion_duration_over_max[key] = val
                slider.setValue(300)
            else:
                slider.setValue(max(5, min(300, int(round(val * 10)))))
            slider.blockSignals(False)
            self._emotion_duration_labels[key].setText(f"{val:.1f} s")

        hold_val = float(resolved.surprised_mouth_hold_sec)
        self.surprised_mouth_hold_slider.blockSignals(True)
        if hold_val > 5.0:
            self._surprised_mouth_hold_over_max = hold_val
            self.surprised_mouth_hold_slider.setValue(500)
        else:
            self._surprised_mouth_hold_over_max = None
            self.surprised_mouth_hold_slider.setValue(
                max(0, min(500, int(round(hold_val * 100))))
            )
        self.surprised_mouth_hold_slider.blockSignals(False)
        self.surprised_mouth_hold_value.setText(f"{hold_val:.2f} s")

    def _reset_emotion_durations(self) -> None:
        self._apply_emotion_durations(EmotionDurationsConfig())

    def reset_draft(self) -> None:
        self._current_id = None
        self._has_mbti = False
        self.name_edit.clear()
        self.traits_edit.clear()
        self.habits_edit.clear()
        self.boundaries_edit.clear()
        self.filter_profanity_checkbox.setChecked(True)
        self.prompt_edit.clear()
        self.mbti_sliders.set_values({"ei": 50, "sn": 50, "tf": 50, "jp": 50})
        self.mbti_sliders.set_mbti_enabled(False)
        self._reset_thinking_habits()
        self._reset_face_params()
        self._reset_emotion_durations()
        self._apply_speech_style(normalize_persona_draft({}))

    def load_persona(self, persona: RolePersona) -> None:
        self._current_id = persona.id
        self._has_mbti = persona.mbti is not None
        self.name_edit.setText(persona.name)
        self.traits_edit.setText(", ".join(persona.traits))
        self.habits_edit.setText(", ".join(persona.vts_habits))
        self.boundaries_edit.setText(", ".join(persona.boundaries))
        self.filter_profanity_checkbox.setChecked(persona.filter_profanity_and_nsfw)
        self.prompt_edit.setPlainText(persona.system_prompt)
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
        self._apply_thinking_habits(persona.thinking_habits)
        self._apply_face_params(persona.face_params)
        self._apply_emotion_durations(persona.emotion_durations)
        self._apply_speech_style(persona)

    def build_persona(self) -> RolePersona:
        persona_id = self._current_id or self.repo.generate_id("persona")
        self._current_id = persona_id
        name = self.name_edit.text().strip() or "未命名角色"
        values = self.mbti_sliders.get_values()
        mbti: MBTIProfile | None
        if self.mbti_sliders.is_mbti_enabled():
            mbti = MBTIProfile(enabled=True, **values)
        elif self._has_mbti:
            mbti = MBTIProfile(enabled=False, **values)
        else:
            mbti = None
        return RolePersona(
            id=persona_id,
            name=name,
            system_prompt=self.prompt_edit.toPlainText().strip(),
            traits=_split_tags(self.traits_edit.text()),
            vts_habits=_split_tags(self.habits_edit.text()),
            boundaries=_split_tags(self.boundaries_edit.text()),
            filter_profanity_and_nsfw=self.filter_profanity_checkbox.isChecked(),
            mbti=mbti,
            thinking_habits=self._thinking_habits_from_widgets(),
            face_params=self._face_params_from_widgets(),
            emotion_durations=self._emotion_durations_from_widgets(),
            **self._speech_style_from_widgets(),
        )

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def _on_save(self) -> bool:
        """Validate and save the draft; returns True only when it was written to disk."""
        name = self.name_edit.text().strip()
        if not name:
            InfoBar.warning(
                title="请填写名称",
                content="请先为角色起一个名字再保存。",
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return False
        lowered = name.casefold()
        for existing in self.repo.list_personas():
            if existing.id != self._current_id and existing.name.strip().casefold() == lowered:
                InfoBar.warning(
                    title="名称重复",
                    content=f"已存在同名人设「{existing.name}」，请换一个名字避免混淆。",
                    position=InfoBarPosition.TOP,
                    parent=self,
                )
                return False
        previous_id = self._current_id
        try:
            persona = self.build_persona()
            self.repo.save_persona(persona)
        except Exception as exc:
            # build_persona() assigns a fresh id; keep the draft "new" if nothing was written.
            self._current_id = previous_id
            logger.warning("Persona editor save failed: %s", exc)
            InfoBar.error(
                title="人设没能保存",
                content=friendly_error_zh(exc),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return False
        self._current_id = persona.id
        self.persona_saved.emit(persona)
        InfoBar.success(
            title="已保存",
            content=f"人设「{persona.name}」已保存。",
            position=InfoBarPosition.TOP,
            parent=self,
        )
        return True


__all__ = ["PersonaEditorWidget"]
