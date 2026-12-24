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
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import CheckBox, InfoBar, InfoBarPosition, PrimaryPushButton, PushButton

from openvts_live.models.assets import (
    EmotionDurationsConfig,
    FaceParamsConfig,
    MBTIProfile,
    RolePersona,
    ThinkingHabitsConfig,
)
from openvts_live.models.persona_patch import clean_tag_list, normalize_persona_draft
from openvts_live.storage.repository import AssetRepository
from openvts_live.ui.theme import MUTED_TEXT_STYLE, SUBTITLE_TEXT_STYLE, make_card
from openvts_live.ui.widgets.agent_guide_card import AgentGuideCard
from openvts_live.ui.widgets.mbti_sliders import MBTISlidersWidget


def _split_tags(raw: str) -> list[str]:
    return clean_tag_list(raw)


class PersonaEditorWidget(QWidget):
    """Single-source manual persona editor reused in the library and wizards.

    The left pane is a directly editable manual form; the right pane is the
    reusable :class:`AgentGuideCard` that lets users hand a copyable prompt
    to their own external AI Agent. Intentionally excludes .role.yaml import
    controls (those stay exclusively in the top-level Persona Library).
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
        form_title = QLabel("手动填写人设", form_card)
        form_title.setStyleSheet(SUBTITLE_TEXT_STYLE)
        form_layout.addWidget(form_title)
        form_hint = QLabel(
            "默认直接填写下面的表单即可；需要时也可以把右侧卡片里的说明发给你的 AI 助手，"
            "一键完成建角色、配音和整理记忆。",
            form_card,
        )
        form_hint.setWordWrap(True)
        form_hint.setStyleSheet(MUTED_TEXT_STYLE)
        form_layout.addWidget(form_hint)

        form_layout.addWidget(QLabel("角色名称", form_card))
        self.name_edit = QLineEdit(form_card)
        self.name_edit.setPlaceholderText("给角色起个名字")
        form_layout.addWidget(self.name_edit)

        form_layout.addWidget(QLabel("性格关键词（逗号分隔）", form_card))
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

        self.mbti_sliders = MBTISlidersWidget(mbti_enabled=False, parent=self)
        root.addWidget(self.mbti_sliders)

        # Per-persona weighted thinking micro-actions card
        th_card, th_layout = make_card(self, margins=(14, 10, 14, 10))
        th_header = QHBoxLayout()
        th_title = QLabel("思考小动作权重（等待模型回复时随机触发，全 0 为关闭）", th_card)
        th_title.setStyleSheet(SUBTITLE_TEXT_STYLE)
        th_header.addWidget(th_title, 1)
        self.reset_thinking_btn = PushButton("恢复默认", th_card)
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
        root.addWidget(th_card)

        # Per-persona eye & mouth parameter overrides card
        fp_card, fp_layout = make_card(self, margins=(14, 10, 14, 10))
        fp_header = QHBoxLayout()
        fp_title = QLabel("面部参数覆盖（眼睛 / 嘴巴）", fp_card)
        fp_title.setStyleSheet(SUBTITLE_TEXT_STYLE)
        fp_header.addWidget(fp_title, 1)
        self.reset_face_params_btn = PushButton("恢复默认", fp_card)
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
        eye_hint = QLabel("默认 0.70；若模型易瞪眼可调低", fp_card)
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
        root.addWidget(fp_card)

        # Per-persona default emotion durations & surprised mouth-hold card
        ed_card, ed_layout = make_card(self, margins=(14, 10, 14, 10))
        ed_header = QHBoxLayout()
        ed_title = QLabel("表情默认时长（秒）", ed_card)
        ed_title.setStyleSheet(SUBTITLE_TEXT_STYLE)
        ed_header.addWidget(ed_title, 1)
        self.reset_emotion_durations_btn = PushButton("恢复默认", ed_card)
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
        root.addWidget(ed_card)

        action_row = QHBoxLayout()
        action_row.addStretch(1)
        self.save_btn = PrimaryPushButton("保存人设", self)
        self.save_btn.clicked.connect(self._on_save)
        action_row.addWidget(self.save_btn)
        root.addLayout(action_row)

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
        }

    def _apply_draft_to_widgets(self, draft: dict[str, Any]) -> None:
        norm = normalize_persona_draft(draft)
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
        )

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def _on_save(self) -> None:
        name = self.name_edit.text().strip()
        if not name:
            InfoBar.warning(
                title="请填写名称",
                content="请先为角色起一个名字再保存。",
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return
        persona = self.build_persona()
        self._current_id = persona.id
        self.repo.save_persona(persona)
        self.persona_saved.emit(persona)
        InfoBar.success(
            title="已保存",
            content=f"人设「{persona.name}」已保存。",
            position=InfoBarPosition.TOP,
            parent=self,
        )


__all__ = ["PersonaEditorWidget"]
