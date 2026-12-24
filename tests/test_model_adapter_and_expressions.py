"""Focused tests for V0.3.1 「模型适配」 (VTSModelProfile) & expression allowlist."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from openvts_live.llm.agent import LiveAgent, build_default_stage_tools
from openvts_live.llm.client import LLMResponse
from openvts_live.models.assets import (
    CharacterPreset,
    EmotionDurationsConfig,
    FaceParamsConfig,
    PresetExpressionBinding,
    RolePersona,
    VTSModelProfile,
    model_profile_id_for,
)
from openvts_live.models.config import AppConfig, LLMConfig, LLMProtocol
from openvts_live.models.vts import (
    VTSExpressionInfo,
    VTSHotkeyInfo,
    VTSStateSnapshot,
    format_avatar_state_context,
)
from openvts_live.storage.builtins import (
    BUILTIN_PRESET_LIVELY_FEMALE_ID,
    ensure_builtin_assets,
)
from openvts_live.storage.repository import AssetRepository
from openvts_live.vts.expression_bindings import (
    COMMON_VTS_EXPRESSION_PRESETS,
    enabled_expression_bindings,
    format_preset_expressions_prompt,
    infer_hotkey_persistence,
    match_allowed_expression,
    match_allowed_hotkey,
    match_common_vts_expression,
    sniff_vts_expression_bindings,
)


class _RecordingVTS:
    def __init__(self, snapshot: VTSStateSnapshot | None = None) -> None:
        self.snapshot = snapshot or VTSStateSnapshot()
        self.expr_calls: list[tuple[str, bool]] = []
        self.hotkey_calls: list[str] = []
        self.face_params_calls: list[tuple[float, float]] = []
        self.emotion_durations_calls: list[Any] = []
        self.tracking_profile_calls: list[str] = []

    async def get_state(self) -> VTSStateSnapshot:
        return self.snapshot

    async def activate_expression(
        self, *, expression_file: str, active: bool = True
    ) -> dict[str, Any]:
        self.expr_calls.append((expression_file, active))
        return {"ok": True, "expression_file": expression_file, "active": active}

    async def trigger_hotkey(self, *, hotkey_id_or_name: str) -> dict[str, Any]:
        self.hotkey_calls.append(hotkey_id_or_name)
        return {"ok": True, "hotkey_id_or_name": hotkey_id_or_name}

    def set_face_params(self, *, eye_open_idle: float, mouth_open_scale: float) -> None:
        self.face_params_calls.append((eye_open_idle, mouth_open_scale))

    def set_emotion_durations(self, durations: Any) -> None:
        self.emotion_durations_calls.append(durations)

    def set_tracking_profile(self, profile: str) -> None:
        self.tracking_profile_calls.append(profile)


class _RecordingLLM:
    def __init__(self) -> None:
        self.seen_messages: list[Any] = []

    async def complete(
        self,
        messages: list[Any],
        *,
        tools: list[Any] | None = None,
        **_kwargs: Any,
    ) -> LLMResponse:
        del tools
        self.seen_messages.append(messages)
        return LLMResponse(text="好的", tool_calls=[], usage={})


def test_model_profile_crud_safe_ids_and_matching_priority(tmp_path: Path) -> None:
    # Safe deterministic IDs for Chinese, spaces, special chars, reserved names
    zh_id = model_profile_id_for("小璃 皮套 v2!", "")
    assert zh_id.startswith("vts_")
    assert all(ch.isalnum() or ch in "_-" for ch in zh_id)
    assert zh_id == model_profile_id_for("小璃 皮套 v2!", "")
    con_id = model_profile_id_for("CON", "")
    assert con_id.startswith("vts_model_")

    repo = AssetRepository(tmp_path / "data")
    assert repo.list_model_profiles() == []

    prof_a = VTSModelProfile(
        id=model_profile_id_for("小璃皮套", "model_id_001"),
        model_id="model_id_001",
        model_name="小璃皮套",
        tracking_profile="vbridger",
        face_params=FaceParamsConfig(eye_open_idle=0.62, mouth_open_scale=1.2),
        emotion_durations=EmotionDurationsConfig(happy=6.5, surprised_mouth_hold_sec=0.9),
        expressions=[
            PresetExpressionBinding(
                display_name="星星眼",
                expression_file="stars.exp3.json",
                description="惊喜时打开",
                enabled=True,
                persistence="persistent",
            ),
            PresetExpressionBinding(
                display_name="空描述",
                expression_file="empty.exp3.json",
                description="   ",
                enabled=True,  # validator MUST force False!
            ),
        ],
        notes="测试模型",
    )
    assert prof_a.expressions[1].enabled is False

    repo.save_model_profile(prof_a)
    loaded = repo.get_model_profile(prof_a.id)
    assert loaded is not None
    assert loaded.model_name == "小璃皮套"
    assert loaded.tracking_profile == "vbridger"
    assert loaded.face_params is not None
    assert loaded.face_params.eye_open_idle == pytest.approx(0.62)
    assert loaded.expressions[1].enabled is False

    # Match exact model_id first even if name differs
    assert repo.find_model_profile(model_id="model_id_001", model_name="别的名称") == loaded
    # Fallback to case-insensitive trimmed model_name
    prof_en = VTSModelProfile(
        id=model_profile_id_for("AliceV2"),
        model_name="AliceV2",
    )
    repo.save_model_profile(prof_en)
    assert repo.find_model_profile(model_id="", model_name="  alicev2 ") == prof_en
    assert repo.find_model_profile(model_id="nope", model_name="Unknown") is None

    assert len(repo.list_model_profiles()) == 2
    assert repo.delete_model_profile(prof_en.id) is True
    assert repo.get_model_profile(prof_en.id) is None
    assert repo.delete_model_profile(prof_en.id) is False


def test_common_expression_presets_smart_defaults_and_preserve_override() -> None:
    assert len(COMMON_VTS_EXPRESSION_PRESETS) >= 28
    assert infer_hotkey_persistence("ToggleExpression") == "toggle"
    assert infer_hotkey_persistence("ToggleItemScene") == "toggle"
    assert infer_hotkey_persistence("TriggerAnimation") == "oneshot"
    assert infer_hotkey_persistence("MoveModel") == "oneshot"

    # Longest alias matches specifically before short 1-char aliases
    no_hl = match_common_vts_expression("高光消失")
    assert no_hl is not None and "打击" in no_hl[0]
    assert match_common_vts_expression("自定义贴纸_09", "自定义贴纸_09.exp3.json") is None

    expressions = [
        VTSExpressionInfo(name="眩晕", file="眩晕.exp3.json"),
        VTSExpressionInfo(name="星星眼", file="stars.exp3.json"),
        VTSExpressionInfo(name="自定义贴纸_09", file="自定义贴纸_09.exp3.json"),
    ]
    hotkeys = [
        VTSHotkeyInfo(
            hotkey_id="hk_stars",
            name="切换星星眼",
            type="ToggleExpression",
            file="stars.exp3.json",
        ),
        VTSHotkeyInfo(hotkey_id="hk_glasses", name="眼镜", type="ToggleExpression"),
        VTSHotkeyInfo(hotkey_id="hk_wave", name="挥手动画", type="TriggerAnimation"),
    ]

    sniffed = sniff_vts_expression_bindings(expressions, hotkeys)
    assert len(sniffed) == 5  # stars deduplicated with hk_stars!
    by_name = {b.display_name: b for b in sniffed}

    for common_name in ("眩晕", "星星眼", "眼镜", "挥手动画"):
        assert by_name[common_name].enabled is True
        assert by_name[common_name].description.strip() != ""

    assert by_name["眩晕"].persistence == "persistent"
    assert by_name["星星眼"].hotkey_id == "hk_stars"
    assert by_name["星星眼"].persistence == "persistent"
    assert by_name["眼镜"].persistence == "toggle"
    assert by_name["挥手动画"].persistence == "oneshot"

    assert by_name["自定义贴纸_09"].description == ""
    assert by_name["自定义贴纸_09"].enabled is False

    # Re-sniffing after user unchecks 眩晕 & edits description preserves user choices!
    user_edited = [
        by_name["眩晕"].model_copy(update={"description": "被绕晕才开", "enabled": False}),
        PresetExpressionBinding(
            display_name="旧模型表情",
            expression_file="old.exp3.json",
            description="切回旧模型保留",
            enabled=True,
        ),
    ]
    resniffed = sniff_vts_expression_bindings(expressions, hotkeys, existing=user_edited)
    dizzy_after = next(b for b in resniffed if b.display_name == "眩晕")
    assert dizzy_after.enabled is False
    assert dizzy_after.description == "被绕晕才开"
    assert any(b.display_name == "旧模型表情" for b in resniffed)


def test_prompts_and_dynamic_avatar_state_context() -> None:
    expr_on = PresetExpressionBinding(
        display_name="星星眼",
        expression_file="stars.exp3.json",
        description="很惊喜时",
        enabled=True,
        persistence="persistent",
    )
    hk_toggle = PresetExpressionBinding(
        display_name="眼镜",
        hotkey_id="hk_glasses",
        description="讲解时戴上",
        enabled=True,
        persistence="toggle",
    )
    hk_oneshot = PresetExpressionBinding(
        display_name="挥手",
        hotkey_id="hk_wave",
        description="打招呼",
        enabled=True,
        persistence="oneshot",
    )
    expr_off = PresetExpressionBinding(
        display_name="秘密表情",
        expression_file="secret.exp3.json",
        description="未勾选",
        enabled=False,
    )
    bindings = [expr_on, hk_toggle, hk_oneshot, expr_off]

    assert "未勾选启用任何自定义 VTS 模型表情或热键" in format_preset_expressions_prompt([])
    prompt = format_preset_expressions_prompt(bindings)
    assert "星星眼" in prompt and "持续表情" in prompt and "active=false" in prompt
    assert "眼镜" in prompt and "持续切换" in prompt
    assert 'vts_trigger_hotkey("hk_glasses")' in prompt
    assert "挥手" in prompt and "单次播放" in prompt and "无需关闭" in prompt
    assert "秘密表情" not in prompt

    snapshot = VTSStateSnapshot(
        connected=True,
        model_loaded=True,
        expressions=[
            VTSExpressionInfo(name="星星眼", file="stars.exp3.json", active=True),
            VTSExpressionInfo(name="秘密表情", file="secret.exp3.json", active=True),
        ],
    )
    state_txt = format_avatar_state_context(
        snapshot,
        preset_expressions=bindings,
        active_toggle_hotkeys={"hk_glasses", "hk_wave"},
    )
    assert "当前已开启模型表情：星星眼（持续保持中" in state_txt
    assert "当前已开启切换热键：眼镜（持续保持中" in state_txt
    assert "挥手" not in state_txt
    assert "秘密表情" not in state_txt


@pytest.mark.asyncio
async def test_orchestrator_auto_match_mid_session_switch_and_strict_allowlist(
    tmp_path: Path,
) -> None:
    import openvts_live.runtime.orchestrator as orch_mod

    repo = AssetRepository(tmp_path / "data")
    prof_a = VTSModelProfile(
        id=model_profile_id_for("ModelA", "id_a"),
        model_id="id_a",
        model_name="ModelA",
        tracking_profile="vbridger",
        face_params=FaceParamsConfig(eye_open_idle=0.55, mouth_open_scale=1.35),
        expressions=[
            PresetExpressionBinding(
                display_name="星星眼",
                expression_file="a_stars.exp3.json",
                description="开心",
                enabled=True,
                persistence="persistent",
            ),
            PresetExpressionBinding(
                display_name="眼镜",
                hotkey_id="hk_a_glasses",
                description="切眼镜",
                enabled=True,
                persistence="toggle",
            ),
            PresetExpressionBinding(
                display_name="禁用表情",
                expression_file="a_secret.exp3.json",
                description="未启用",
                enabled=False,
            ),
        ],
    )
    prof_b = VTSModelProfile(
        id=model_profile_id_for("ModelB", "id_b"),
        model_id="id_b",
        model_name="ModelB",
        tracking_profile="ios",
        face_params=FaceParamsConfig(eye_open_idle=0.80, mouth_open_scale=0.95),
        expressions=[
            PresetExpressionBinding(
                display_name="爱心眼",
                expression_file="b_heart.exp3.json",
                description="喜欢",
                enabled=True,
                persistence="persistent",
            ),
        ],
    )
    repo.save_model_profile(prof_a)
    repo.save_model_profile(prof_b)

    vts = _RecordingVTS(
        VTSStateSnapshot(connected=True, model_loaded=True, model_id="id_a", model_name="ModelA")
    )
    llm = _RecordingLLM()
    mem = orch_mod.MemoryService(base_dir=tmp_path / "data")
    cfg = AppConfig(
        data_dir=str(tmp_path / "data"),
        llm=LLMConfig(
            provider_id="deepseek",
            protocol=LLMProtocol.OPENAI_CHAT,
            base_url="https://mock.llm.local/v1",
            api_key="k",
        ),
    )
    persona = RolePersona(
        id="p1",
        name="小璃",
        face_params=FaceParamsConfig(eye_open_idle=0.70, mouth_open_scale=1.00),
    )
    preset = CharacterPreset(
        id="pre1",
        name="小璃直播",
        persona_id="p1",
        voice_pack_id="v1",
        long_term_vault_id="vt1",
    )
    switches: list[tuple[str, str, Any | None]] = []

    orch = orch_mod.LiveSessionOrchestrator(
        config=cfg,
        preset=preset,
        persona=persona,
        repo=repo,
        vts_backend=vts,  # type: ignore[arg-type]
        memory_service=mem,
        llm_client=llm,  # type: ignore[arg-type]
        on_model_changed=lambda old, new, prof: switches.append((old, new, prof)),
    )
    try:
        # 1) Initial snapshot auto-matches ModelA
        await orch._read_avatar_snapshot()
        assert len(switches) == 1 and switches[-1][1] == "ModelA"
        assert switches[-1][2] is not None and switches[-1][2].id == prof_a.id
        assert vts.face_params_calls[-1] == (0.55, 1.35)
        assert vts.tracking_profile_calls[-1] == "vbridger"

        # Allowlist permits ModelA enabled items, blocks disabled item
        ok_a = await orch.tool_registry.invoke(
            "vts_activate_expression", {"expression_file": "a_stars.exp3.json", "active": True}
        )
        assert ok_a["ok"] is True
        blk_a = await orch.tool_registry.invoke(
            "vts_activate_expression", {"expression_file": "a_secret.exp3.json", "active": True}
        )
        assert blk_a["ok"] is False and blk_a["blocked"] is True
        await orch.tool_registry.invoke("vts_trigger_hotkey", {"hotkey_id_or_name": "hk_a_glasses"})
        assert "hk_a_glasses" in orch._active_toggle_hotkeys

        # refresh_tts_capabilities preserves ModelA allowlist
        orch.refresh_tts_capabilities("low")
        assert match_allowed_expression(orch._current_allowed_expressions(), "a_stars.exp3.json")

        # 2) Mid-session switch ModelA -> ModelB (matched): clears toggle, applies B params
        vts.snapshot = VTSStateSnapshot(
            connected=True, model_loaded=True, model_id="id_b", model_name="ModelB"
        )
        await orch._read_avatar_snapshot()
        assert len(switches) == 2 and switches[-1][0] == "ModelA" and switches[-1][1] == "ModelB"
        assert orch._active_toggle_hotkeys == set()
        assert vts.face_params_calls[-1] == (0.80, 0.95)
        assert vts.tracking_profile_calls[-1] == "ios"
        assert orch.tool_registry.has("vts_activate_expression") is True
        assert orch.tool_registry.has("vts_trigger_hotkey") is False
        blk_old = await orch.tool_registry.invoke(
            "vts_activate_expression", {"expression_file": "a_stars.exp3.json"}
        )
        assert blk_old["ok"] is False and blk_old["blocked"] is True

        # 3) Mid-session switch ModelB -> ModelC (unmatched): persona defaults + [] allowlist
        vts.snapshot = VTSStateSnapshot(
            connected=True, model_loaded=True, model_id="id_c", model_name="ModelC"
        )
        await orch._read_avatar_snapshot()
        assert len(switches) == 3 and switches[-1][1] == "ModelC" and switches[-1][2] is None
        assert vts.face_params_calls[-1] == (0.70, 1.00)
        assert orch.tool_registry.has("vts_activate_expression") is False
        assert orch.tool_registry.has("vts_trigger_hotkey") is False

        # 4) Hot reload edited ModelA profile while active
        orch.match_and_apply_model_profile("id_a", "ModelA")
        edited_a = prof_a.model_copy(update={"expressions": []})
        assert orch.reload_active_model_profile(edited_a) is True
        assert orch.tool_registry.has("vts_activate_expression") is False
    finally:
        await orch.close()
        await mem.close()

    # Legacy None allowlist stays unrestricted
    vts_unres = _RecordingVTS()
    reg_unres = build_default_stage_tools(vts_backend=vts_unres, allowed_vts_expressions=None)
    assert (
        await reg_unres.invoke(
            "vts_activate_expression", {"expression_file": "free.exp3.json", "active": True}
        )
    )["ok"] is True
    assert match_allowed_hotkey([], "x") is None
    assert enabled_expression_bindings([]) == []
    agent_unres = LiveAgent(llm, reg_unres, allowed_vts_expressions=None)  # type: ignore[arg-type]
    await agent_unres.run_turn("你好", system_prompt="测试")


def test_model_adapter_page_and_preset_dialogs_stay_independent(tmp_path: Path) -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from openvts_live.ui.widgets.asset_dialogs import PresetEditDialog
    from openvts_live.ui.widgets.model_adapter_page import ModelAdapterPage
    from openvts_live.ui.widgets.wizard import PresetWizardWidget

    _ = QApplication.instance() or QApplication([])
    repo = AssetRepository(tmp_path / "ui_data")
    ensure_builtin_assets(repo)

    # PresetEditDialog and PresetWizardWidget MUST stay VTS-independent!
    preset = repo.get_preset(BUILTIN_PRESET_LIVELY_FEMALE_ID)
    assert preset is not None
    edit_dlg = PresetEditDialog(repo, preset)
    assert not hasattr(edit_dlg, "expressions_widget")
    edit_dlg.close()

    wizard = PresetWizardWidget(repo)
    assert not hasattr(wizard, "expressions_widget")
    wizard.close()

    # ModelAdapterPage sniff, override tweak, checkbox gate, save round-trip
    page = ModelAdapterPage(
        repo,
        sniff_model_fn=lambda: (
            "m_123",
            "小璃皮套",
            [
                VTSExpressionInfo(name="眩晕", file="dizzy.exp3.json"),
                VTSExpressionInfo(name="自定义贴纸_01", file="custom01.exp3.json"),
            ],
            [
                VTSHotkeyInfo(hotkey_id="hk_glasses", name="眼镜", type="ToggleExpression"),
            ],
        ),
    )
    page.sniff_model_btn.click()
    assert page.model_name_edit.text() == "小璃皮套"
    rows = page.expressions_widget._rows
    assert len(rows) == 3

    # 眩晕 auto-enabled with description; 自定义贴纸_01 locked until described!
    assert rows[0].checkbox.isEnabled() is True and rows[0].checkbox.isChecked() is True
    assert rows[1].checkbox.isEnabled() is False and rows[1].checkbox.isChecked() is False

    # Filling description enables checkbox; clearing immediately unchecks & disables
    rows[1].desc_edit.setText("卖萌贴纸")
    assert rows[1].checkbox.isEnabled() is True
    rows[1].checkbox.setChecked(True)
    rows[1].desc_edit.setText("   ")
    assert rows[1].checkbox.isChecked() is False
    assert rows[1].checkbox.isEnabled() is False

    # Tweak face params override & save
    page.face_override_check.setChecked(True)
    page.eye_open_spin.setValue(0.60)
    page.tracking_combo.setCurrentIndex(2)  # vbridger
    page._on_save_clicked()

    saved = repo.find_model_profile(model_id="m_123", model_name="小璃皮套")
    assert saved is not None
    assert saved.tracking_profile == "vbridger"
    assert saved.face_params is not None and saved.face_params.eye_open_idle == pytest.approx(0.60)
    assert len(enabled_expression_bindings(saved.expressions)) == 2  # 眩晕 + 眼镜
    page.close()


def test_common_expression_alias_negations_compounds_and_inflections() -> None:
    # P1-1: Negated Chinese expressions, ironic smile compounds, and false-positive ASCII
    decoys = (
        "不开心",
        "不开心脸",
        "不笑",
        "没笑",
        "别笑",
        "不哭",
        "别哭",
        "没哭",
        "不生气",
        "别生气",
        "不害羞",
        "别害羞",
        "不惊讶",
        "不吃惊",
        "没吓",
        "不困",
        "不晕",
        "不委屈",
        "不可怜",
        "不微笑",
        "不无语",
        "不要生气",
        "不要眨眼",
        "没有开心",
        "不用眼镜",
        "不能害羞",
        "不想微笑",
        "不会脸红",
        "冷笑",
        "苦笑",
        "奸笑",
        "坏笑",
        "嬉笑",
        "嘲笑",
        "讥笑",
        "假笑",
        "强笑",
        "惨笑",
        "哭笑不得",
        "大哭笑不得",
        "月亮眼",
        "eye_shadow",
        "eye_shadow_2",
        "dark_skin",
        "eye_dark",
        "start",
        "star2d",
        "darker",
        "cap2d",
    )
    for decoy in decoys:
        assert match_common_vts_expression(decoy) is None, f"Unexpected match for decoy: {decoy}"

    # 太阳眼镜 MUST match 墨镜 (not 眼镜)
    sunglass_match = match_common_vts_expression("太阳眼镜")
    assert sunglass_match is not None and "墨镜" in sunglass_match[0]

    # Explicit dark/shadow face compounds match 黑脸
    for name in ("face_shadow", "dark_face", "shadow_face", "gloomy_face", "black_face"):
        res = match_common_vts_expression(name)
        assert res is not None and "无语" in res[0], f"Expected 黑脸 match for {name}"

    # P2-4: ASCII plural/inflected forms and safe trailing digits
    expected_keywords = {
        "cat_ears": "猫耳",
        "bunny_ears": "兔耳",
        "rabbit_ears": "兔耳",
        "headphones": "耳机",
        "headsets": "耳机",
        "masked": "口罩",
        "shocked": "震惊",
        "winking": "俏皮打招呼",
        "pouting": "撒娇赌气",
        "sleepy": "犯困",
        "star2": "惊喜",
        "glasses2": "眼镜",
        "nohighlight2": "打击",
    }
    for name, keyword in expected_keywords.items():
        res = match_common_vts_expression(name)
        assert res is not None and keyword in res[0], (
            f"Expected {keyword!r} for {name!r}, got {res}"
        )

    # Sanity: every alias in COMMON_VTS_EXPRESSION_PRESETS matches its own rule
    for preset in COMMON_VTS_EXPRESSION_PRESETS:
        for alias in preset.aliases:
            res = match_common_vts_expression(alias)
            assert res is not None and res[0] == preset.description, (
                f"Alias {alias!r} did not match its own preset ({res})"
            )


def test_avatar_state_context_skips_oneshot_expression_file() -> None:
    expr_oneshot = PresetExpressionBinding(
        display_name="一次性闪光",
        expression_file="flash.exp3.json",
        description="短暂闪光",
        enabled=True,
        persistence="oneshot",
    )
    snapshot = VTSStateSnapshot(
        connected=True,
        model_loaded=True,
        expressions=[
            VTSExpressionInfo(name="一次性闪光", file="flash.exp3.json", active=True),
        ],
    )
    state_txt = format_avatar_state_context(snapshot, preset_expressions=[expr_oneshot])
    assert "一次性闪光" not in state_txt
    assert "当前已开启模型表情：无" in state_txt


def test_model_adapter_page_delete_requires_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    import openvts_live.ui.widgets.model_adapter_page as page_mod

    _ = QApplication.instance() or QApplication([])
    repo = AssetRepository(tmp_path / "confirm_data")
    prof = VTSModelProfile(id=model_profile_id_for("ConfirmModel"), model_name="ConfirmModel")
    repo.save_model_profile(prof)

    page = page_mod.ModelAdapterPage(repo)
    page.refresh(select_id=prof.id)

    prompts: list[tuple[str, str]] = []
    monkeypatch.setattr(
        page_mod,
        "ask_confirm",
        lambda _p, title, text, **_kw: (prompts.append((title, text)), False)[1],
    )
    page._on_delete_clicked()
    assert len(prompts) == 1 and "ConfirmModel" in prompts[0][1]
    assert repo.get_model_profile(prof.id) is not None

    monkeypatch.setattr(page_mod, "ask_confirm", lambda *_a, **_kw: True)
    page._on_delete_clicked()
    assert repo.get_model_profile(prof.id) is None
    page.close()


@pytest.mark.asyncio
async def test_window_model_poll_prevents_overlap_and_cancels() -> None:
    pytest.importorskip("PySide6")
    import asyncio
    from types import SimpleNamespace

    from PySide6.QtCore import QObject
    from PySide6.QtWidgets import QApplication

    from openvts_live.ui.window import HomePresetsPage

    _ = QApplication.instance() or QApplication([])
    started = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def _slow_read(*, warn: bool = False) -> None:
        del warn
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()

    class _PollStub(QObject):
        def __init__(self, orchestrator: Any) -> None:
            super().__init__()
            self._vts_controller = object()
            self._orchestrator = orchestrator
            self._model_poll_timer: Any = None
            self._model_poll_task: Any = None

        def _stop_model_poll(self) -> None:
            HomePresetsPage._stop_model_poll(self)  # type: ignore[arg-type]

    orch = SimpleNamespace(_read_avatar_snapshot=_slow_read)
    stub = _PollStub(orch)

    HomePresetsPage._start_model_poll(stub, orch)  # type: ignore[arg-type]
    try:
        await asyncio.sleep(0)
        await started.wait()
        assert calls == 1
        first_task = stub._model_poll_task
        assert first_task is not None and not first_task.done()

        # Firing timer tick while first poll is still running MUST NOT overlap
        stub._model_poll_timer.timeout.emit()
        await asyncio.sleep(0)
        assert calls == 1
        assert stub._model_poll_task is first_task

        # Stopping poll MUST cancel the pending task and clear the reference
        HomePresetsPage._stop_model_poll(stub)  # type: ignore[arg-type]
        assert stub._model_poll_task is None
        with pytest.raises(asyncio.CancelledError):
            await first_task
    finally:
        release.set()
        HomePresetsPage._stop_model_poll(stub)  # type: ignore[arg-type]
