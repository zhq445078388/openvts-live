"""Tests for MBTI 0-100 persona schema, prompt injection, sliders, and gallery badges."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from openvts_live.models.assets import MBTIProfile, RolePersona
from openvts_live.models.mbti import (
    MBTI_TEMPLATES,
    build_mbti_prompt_block,
    clamp_mbti_value,
    compute_mbti_code,
    describe_mbti_behavior,
    dominant_letter,
    mbti_code_label,
    normalize_mbti_values,
)
from openvts_live.runtime.orchestrator import build_persona_system_prompt
from openvts_live.storage.repository import AssetRepository

INFP = {"ei": 28, "sn": 22, "tf": 20, "jp": 30}
ENFP = {"ei": 82, "sn": 20, "tf": 28, "jp": 22}
INTJ = {"ei": 26, "sn": 24, "tf": 82, "jp": 78}


@pytest.fixture(scope="module")
def qt_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def test_mbti_profile_validation_bounds_and_extra_forbid() -> None:
    default = MBTIProfile()
    assert default.enabled is True
    assert (default.ei, default.sn, default.tf, default.jp) == (50, 50, 50, 50)

    edge = MBTIProfile(ei=0, sn=100, tf=0, jp=100)
    assert edge.ei == 0
    assert edge.sn == 100

    for kwargs in ({"ei": -1}, {"sn": 101}, {"tf": 101}, {"jp": -1}):
        with pytest.raises(ValidationError):
            MBTIProfile(**kwargs)

    with pytest.raises(ValidationError):
        MBTIProfile(extra_field=1)  # type: ignore[call-arg]

    persona = RolePersona(id="p1", name="小星")
    assert persona.mbti is None
    with_mbti = RolePersona(id="p2", name="林晚", mbti=MBTIProfile(**INFP))
    assert with_mbti.mbti is not None
    assert with_mbti.mbti.ei == 28


def test_old_role_yaml_without_mbti_loads_and_roundtrips(tmp_path: Path) -> None:
    repo = AssetRepository(tmp_path / "mbti_data")
    legacy_path = tmp_path / "legacy.role.yaml"
    legacy_path.write_text(
        yaml.safe_dump(
            {
                "id": "legacy_role",
                "name": "旧版角色",
                "system_prompt": "旧版设定",
                "traits": ["温柔"],
                "vts_habits": [],
                "boundaries": [],
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    imported = repo.import_persona_yaml(legacy_path)
    assert imported.mbti is None
    assert repo.get_persona(imported.id) == imported
    legacy_prompt = build_persona_system_prompt(imported)
    assert "【处事逻辑" not in legacy_prompt

    enabled = RolePersona(
        id="infp_role",
        name="小星",
        system_prompt="温柔夜聊",
        traits=["温柔"],
        mbti=MBTIProfile(**INFP),
    )
    repo.save_persona(enabled)
    exported = tmp_path / "infp.role.yaml"
    repo.export_persona_yaml("infp_role", exported)
    raw = yaml.safe_load(exported.read_text(encoding="utf-8"))
    assert raw["mbti"]["ei"] == 28
    assert raw["mbti"]["enabled"] is True
    reimported = repo.import_persona_yaml(exported, overwrite=True)
    assert reimported.mbti == MBTIProfile(**INFP)

    disabled = RolePersona(
        id="disabled_role",
        name="停用角色",
        mbti=MBTIProfile(enabled=False, **ENFP),
    )
    repo.save_persona(disabled)
    exported_off = tmp_path / "disabled.role.yaml"
    repo.export_persona_yaml("disabled_role", exported_off)
    raw_off = yaml.safe_load(exported_off.read_text(encoding="utf-8"))
    assert raw_off["mbti"]["enabled"] is False
    assert repo.import_persona_yaml(exported_off, overwrite=True).mbti == MBTIProfile(
        enabled=False,
        **ENFP,
    )
    assert "【处事逻辑" not in build_persona_system_prompt(
        repo.get_persona("disabled_role") or disabled
    )


def test_mbti_helpers_and_sliders_parity(qt_app) -> None:
    del qt_app
    from openvts_live.ui.widgets import mbti_sliders
    from openvts_live.ui.widgets.mbti_sliders import MBTISlidersWidget

    assert mbti_sliders.compute_mbti_code is compute_mbti_code
    assert mbti_sliders.describe_mbti_behavior is describe_mbti_behavior
    assert mbti_sliders.build_mbti_prompt_block is build_mbti_prompt_block

    assert compute_mbti_code(INFP) == "INFP"
    assert compute_mbti_code(ENFP) == "ENFP"
    assert compute_mbti_code(INTJ) == "INTJ"
    assert compute_mbti_code({"ei": 50, "sn": 50, "tf": 50, "jp": 50}) == "均衡"
    assert mbti_code_label({"ei": 50, "sn": 50, "tf": 50, "jp": 50}) == "均衡型"
    assert mbti_code_label(INFP) == "INFP"
    assert dominant_letter("ei", 28) == "I"
    assert dominant_letter("ei", 82) == "E"
    assert dominant_letter("ei", 50) == "X"
    assert clamp_mbti_value(-5) == 0
    assert clamp_mbti_value(250) == 100
    assert normalize_mbti_values({"ei": 120}) == {"ei": 100, "sn": 50, "tf": 50, "jp": 50}

    block = build_mbti_prompt_block(INFP)
    assert "【处事逻辑：INFP 倾向】" in block
    assert "I(内向) 72% ↔ E(外向) 28%" in block
    assert "回应风格：" in block
    assert describe_mbti_behavior(INFP)

    widget = MBTISlidersWidget(mbti_enabled=False)
    assert widget.get_values() == {"ei": 50, "sn": 50, "tf": 50, "jp": 50}
    assert widget.computed_code() == "均衡"
    assert widget.get_prompt_block() == ""
    assert widget.is_mbti_enabled() is False

    value_events: list[dict[str, int]] = []
    enabled_events: list[bool] = []
    widget.values_changed.connect(value_events.append)
    widget.enabled_changed.connect(enabled_events.append)

    widget.set_values({"ei": 999, "sn": -20}, emit=True)
    assert widget.get_values()["ei"] == 100
    assert widget.get_values()["sn"] == 0
    assert value_events == [{"ei": 100, "sn": 0, "tf": 50, "jp": 50}]

    widget.set_mbti_enabled(True)
    assert enabled_events == [True]
    assert widget.is_mbti_enabled() is True
    assert "【处事逻辑：ENTJ 倾向】" in widget.get_prompt_block()

    infp_index = next(
        idx for idx, (name, _) in enumerate(MBTI_TEMPLATES, start=1) if "INFP" in name
    )
    widget.template_combo.setCurrentIndex(infp_index)
    assert widget.get_values() == INFP
    assert widget.computed_code() == "INFP"
    assert widget.code_pill.text() == "INFP"

    widget.reset()
    assert widget.get_values() == {"ei": 50, "sn": 50, "tf": 50, "jp": 50}
    assert widget.computed_code() == "均衡"
    widget.set_mbti_enabled(False)
    assert enabled_events[-1] is False
    assert widget.get_prompt_block() == ""
    widget.close()


def test_headless_orchestrator_prompt_injection_without_pyside6() -> None:
    enabled = RolePersona(
        id="p1",
        name="小星",
        system_prompt="夜间电台主播",
        traits=["温柔"],
        mbti=MBTIProfile(**INFP),
    )
    disabled = RolePersona(
        id="p1",
        name="小星",
        system_prompt="夜间电台主播",
        traits=["温柔"],
        mbti=MBTIProfile(enabled=False, **INFP),
    )
    plain = RolePersona(id="p1", name="小星", system_prompt="夜间电台主播", traits=["温柔"])

    enabled_prompt = build_persona_system_prompt(enabled)
    assert "【处事逻辑：INFP 倾向】" in enabled_prompt
    assert "I(内向) 72% ↔ E(外向) 28%" in enabled_prompt
    assert build_persona_system_prompt(disabled) == build_persona_system_prompt(plain)
    assert "【处事逻辑" not in build_persona_system_prompt(plain)

    repo_root = Path(__file__).resolve().parents[1]
    code = (
        "import sys\n"
        "class BlockQt:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in ('PySide6', 'qfluentwidgets'):\n"
        "            raise ImportError('Qt blocked for headless test')\n"
        "sys.meta_path.insert(0, BlockQt())\n"
        "from openvts_live.models.assets import MBTIProfile, RolePersona\n"
        "from openvts_live.runtime.orchestrator import build_persona_system_prompt\n"
        "p = RolePersona(id='p', name='n', mbti=MBTIProfile(ei=28, sn=22, tf=20, jp=30))\n"
        "prompt = build_persona_system_prompt(p)\n"
        "assert '【处事逻辑：INFP 倾向】' in prompt\n"
        "assert 'PySide6' not in sys.modules\n"
        "assert 'qfluentwidgets' not in sys.modules\n"
        "print('HEADLESS_OK')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert "HEADLESS_OK" in proc.stdout


def test_persona_wizard_mbti_step_and_gallery_badges(qt_app, tmp_path: Path) -> None:
    del qt_app
    from openvts_live.ui.window import PersonaLibraryPage

    repo = AssetRepository(tmp_path / "mbti_ui_data")
    page = PersonaLibraryPage(repo)

    dialog = page.open_create_wizard(exec_dialog=False)
    assert dialog.step_count() == 5
    assert dialog._step_titles == [
        "创建方式",
        "基础信息",
        "处事逻辑",
        "设定与资料",
        "预览与确认",
    ]
    assert dialog.is_choice_skipped() is True
    assert dialog.current_step() == 1
    dialog.set_skip_choice(False)
    assert dialog.current_step() == 1
    dialog.go_to_step(0)
    assert dialog.current_step() == 0
    dialog.choose_create()
    assert dialog.current_step() == 1
    assert dialog.mbti_sliders.is_mbti_enabled() is False
    assert dialog.get_payload()["mbti"] == {
        "enabled": False,
        "ei": 50,
        "sn": 50,
        "tf": 50,
        "jp": 50,
    }

    dialog.name_edit.setText("小星")
    dialog.tagline_edit.setText("温柔夜聊主播")
    dialog.set_selected_tags(["温柔"])
    dialog.next_btn.click()
    assert dialog.current_step() == 2
    assert dialog.mbti_sliders.code_pill.text() == "已停用"

    dialog.mbti_sliders.set_mbti_enabled(True)
    assert dialog.mbti_sliders.code_pill.text() == "均衡型"
    dialog.mbti_sliders.set_values(INFP, emit=True)
    assert dialog.mbti_sliders.code_pill.text() == "INFP"
    assert dialog.get_payload()["mbti"] == {"enabled": True, **INFP}
    dialog.next_btn.click()
    assert dialog.current_step() == 3
    assert dialog.editor.mbti_sliders.isHidden() is True
    dialog.editor.prompt_edit.setPlainText("喜欢深夜点歌")
    dialog.next_btn.click()
    assert dialog.current_step() == 4
    assert "MBTI INFP" in dialog.preview_card.badges
    assert "处事逻辑：INFP" in dialog.summary_label.text()
    dialog.next_btn.click()

    assert dialog.created_persona is not None
    saved = repo.get_persona(dialog.created_persona.id)
    assert saved is not None
    assert saved.mbti == MBTIProfile(enabled=True, **INFP)
    dialog.close()

    repo.save_persona(
        RolePersona(id="enfp", name="林晚", system_prompt="元气主播", mbti=MBTIProfile(**ENFP))
    )
    repo.save_persona(
        RolePersona(id="intj", name="学姐", system_prompt="冷静毒舌", mbti=MBTIProfile(**INTJ))
    )
    repo.save_persona(
        RolePersona(
            id="off",
            name="停用者",
            system_prompt="普通设定",
            mbti=MBTIProfile(enabled=False, **INFP),
        )
    )
    repo.save_persona(RolePersona(id="none", name="无倾向", system_prompt="普通设定"))
    page.refresh()
    cards = {card.asset_id: card for card in page.gallery.cards()}
    assert "MBTI INFP" in cards[saved.id].badges
    assert "MBTI ENFP" in cards["enfp"].badges
    assert "MBTI INTJ" in cards["intj"].badges
    assert all("MBTI" not in badge for badge in cards["off"].badges)
    assert all("MBTI" not in badge for badge in cards["none"].badges)
    assert cards[saved.id].badges[0] == "MBTI INFP"


def test_persona_edit_dialog_mbti_load_save_roundtrip(qt_app, tmp_path: Path) -> None:
    del qt_app
    from openvts_live.ui.window import PersonaLibraryPage

    repo = AssetRepository(tmp_path / "mbti_edit_data")
    repo.save_persona(RolePersona(id="star", name="小星", system_prompt="夜聊主播"))
    page = PersonaLibraryPage(repo)

    dialog = page.open_edit_dialog("star", exec_dialog=False)
    assert dialog is not None
    assert dialog.editor.mbti_sliders.is_mbti_enabled() is False
    assert dialog.editor.mbti_sliders.get_values() == {"ei": 50, "sn": 50, "tf": 50, "jp": 50}

    dialog.editor.mbti_sliders.set_mbti_enabled(True)
    dialog.editor.mbti_sliders.set_values(INFP, emit=True)
    dialog.save_btn.click()
    saved = repo.get_persona("star")
    assert saved is not None
    assert saved.mbti == MBTIProfile(enabled=True, **INFP)

    reopened = page.open_edit_dialog("star", exec_dialog=False)
    assert reopened is not None
    assert reopened.editor.mbti_sliders.is_mbti_enabled() is True
    assert reopened.editor.mbti_sliders.get_values() == INFP
    assert reopened.editor.mbti_sliders.computed_code() == "INFP"

    reopened.editor.mbti_sliders.set_mbti_enabled(False)
    reopened.save_btn.click()
    disabled = repo.get_persona("star")
    assert disabled is not None
    assert disabled.mbti == MBTIProfile(enabled=False, **INFP)
    assert "【处事逻辑" not in build_persona_system_prompt(disabled)

    again = page.open_edit_dialog("star", exec_dialog=False)
    assert again is not None
    assert again.editor.mbti_sliders.is_mbti_enabled() is False
    assert again.editor.mbti_sliders.get_values() == INFP
