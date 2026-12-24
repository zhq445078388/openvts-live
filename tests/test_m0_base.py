"""Offline unit tests for OpenVTS-Live M0 engineering base."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from openvts_live.cli import main as cli_main
from openvts_live.llm import (
    ANTHROPIC_API_VERSION,
    normalize_endpoint_url,
    sniff_and_ping_llm,
)
from openvts_live.logging_setup import configure_logging, get_logger
from openvts_live.models import (
    LATEST_2026_PROVIDER_PRESETS,
    ActionName,
    AppConfig,
    CharacterPreset,
    EmotionName,
    EventPriority,
    EventType,
    LLMConfig,
    LLMProtocol,
    LongTermVaultMeta,
    Platform,
    RolePersona,
    StreamEvent,
    ThinkingEffort,
    VoiceGender,
    VoicePack,
    VoiceTrack,
    VoiceTrackSourceType,
    VTSExpressionInfo,
    VTSHotkeyInfo,
    VTSParameterSpec,
    VTSParameterValue,
    VTSStateSnapshot,
    default_priority_for,
    normalize_vault_key,
    suggest_unique_vault_name,
)


def test_stream_event_and_priority_defaults() -> None:
    assert EventPriority.P0_MIC < EventPriority.P1_PAID < EventPriority.P2_DANMAKU
    assert EventPriority.P2_DANMAKU < EventPriority.P3_IDLE
    assert default_priority_for(EventType.SPEECH) == EventPriority.P0_MIC
    assert default_priority_for(EventType.GIFT) == EventPriority.P1_PAID
    assert default_priority_for(EventType.SUPERCHAT) == EventPriority.P1_PAID
    assert default_priority_for(EventType.DANMAKU) == EventPriority.P2_DANMAKU
    assert default_priority_for(EventType.IDLE_TICK) == EventPriority.P3_IDLE

    event = StreamEvent(
        platform=Platform.BILIBILI,
        event_type=EventType.SUPERCHAT,
        priority=EventPriority.P1_PAID,
        user_name="viewer_01",
        content="你好呀！",
        amount_cny=30.0,
    )
    assert event.id
    assert event.gift_count == 1
    assert event.timestamp.tzinfo is not None


def test_strict_domain_separation_role_voice_preset() -> None:
    role = RolePersona(
        id="role-luna",
        name="Luna",
        system_prompt="You are Luna.",
        traits=["cheerful"],
        vts_habits=["nod on greeting"],
        boundaries=["no toxicity"],
    )
    assert not hasattr(role, "short_term_limit")
    with pytest.raises(ValidationError):
        RolePersona(id="r", name="Bad", short_term_limit=40)  # type: ignore[call-arg]

    voice = VoicePack(
        id="voice-soft",
        name="Soft Blend",
        is_builtin=True,
        gender=VoiceGender.FEMALE,
        tracks=[
            VoiceTrack(index=0, source_type=VoiceTrackSourceType.BUILTIN, voice_id="zf_001"),
            VoiceTrack(index=1, source_type=VoiceTrackSourceType.FILES, file_paths=["a.wav"]),
        ],
    )
    assert not hasattr(voice, "pitch_shift")
    with pytest.raises(ValidationError):
        VoicePack(id="v", name="Bad", pitch_shift=2.0)  # type: ignore[call-arg]

    vault = LongTermVaultMeta(
        id="shared_main",
        filename="shared_main.db",
        path="data/vaults/shared_main.db",
        description="Shared memory DB",
    )
    preset = CharacterPreset(
        id="preset-1",
        name="Default Luna",
        persona_id=role.id,
        voice_pack_id=voice.id,
        long_term_vault_id=vault.id,
        pitch_shift=1.5,
        consolidation_model_override="deepseek-v4-pro",
    )
    assert preset.short_term_max_kb == 32
    assert preset.pitch_shift == 1.5

    with pytest.raises(ValidationError):
        CharacterPreset(
            id="p-bad-pitch",
            name="Bad",
            persona_id="r",
            voice_pack_id="v",
            long_term_vault_id="m",
            pitch_shift=7.0,
        )
    with pytest.raises(ValidationError):
        CharacterPreset(
            id="p-bad-limit",
            name="Bad",
            persona_id="r",
            voice_pack_id="v",
            long_term_vault_id="m",
            short_term_max_kb=12,
        )


def test_vault_key_normalization_and_collision_protection() -> None:
    assert normalize_vault_key("  MainVault.DB ") == "mainvault"
    assert normalize_vault_key("stream_2026") == "stream_2026"

    for bad in ("", "   ", ".db", "../escape", "a/b", "a\\b", "bad:name", "CON", "nul.db", "a..b"):
        with pytest.raises(ValueError):
            normalize_vault_key(bad)

    assert suggest_unique_vault_name("Main.db", []) == "main"
    assert suggest_unique_vault_name("Main.db", ["main.db"]) == "main_2"
    assert suggest_unique_vault_name("MAIN", ["main", "main_2.db", "main_3"]) == "main_4"


def test_vts_contracts() -> None:
    snap = VTSStateSnapshot(
        connected=True,
        authenticated=True,
        model_loaded=True,
        model_id="m1",
        model_name="DemoModel",
        available_parameters=[
            VTSParameterSpec(name="FaceAngleX", min=-30.0, max=30.0, default_value=0.0)
        ],
        hotkeys=[VTSHotkeyInfo(hotkey_id="hk1", name="Wave")],
        expressions=[VTSExpressionInfo(name="Blush", file="blush.exp3.json", active=True)],
        active_emotion=EmotionName.SHY,
        active_actions=[ActionName.NOD, ActionName.TILT_HEAD],
    )
    param_val = VTSParameterValue(id="FaceAngleX", value=12.0, weight=0.8)
    assert param_val.weight == 0.8
    assert snap.active_emotion == EmotionName.SHY
    assert len(EmotionName) == 8
    assert len(ActionName) == 12
    assert {
        "tongue_out",
        "pout",
        "cheek_puff",
        "silly_face",
        "wink",
    }.issubset({action.value for action in ActionName})


def test_2026_provider_presets_and_config_yaml_roundtrip(tmp_path: Path) -> None:
    expected_keys = {
        "deepseek",
        "dashscope",
        "openai",
        "anthropic",
        "gemini",
        "siliconflow",
        "ollama",
        "custom",
    }
    assert set(LATEST_2026_PROVIDER_PRESETS.keys()) == expected_keys
    assert LATEST_2026_PROVIDER_PRESETS["deepseek"].models == ["deepseek-flash", "deepseek-v4-pro"]
    assert LATEST_2026_PROVIDER_PRESETS["dashscope"].models == [
        "qwen3.8-flash",
        "qwen3.7-plus",
        "qwen4-max",
    ]
    assert LATEST_2026_PROVIDER_PRESETS["openai"].models == [
        "gpt-6-luna",
        "gpt-6.1-terra",
        "gpt-6.2-sol",
        "gpt-6.3-astra",
    ]
    assert LATEST_2026_PROVIDER_PRESETS["anthropic"].protocol == LLMProtocol.ANTHROPIC_MESSAGES
    assert "claude-fable-5-2" in LATEST_2026_PROVIDER_PRESETS["anthropic"].models
    assert LATEST_2026_PROVIDER_PRESETS["gemini"].models == [
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-4-neon",
        "gemini-4-carbon",
    ]
    assert LATEST_2026_PROVIDER_PRESETS["ollama"].api_key_required is False

    llm_cfg = LLMConfig()
    assert llm_cfg.chat.thinking_effort == ThinkingEffort.LOW
    assert llm_cfg.role_and_ingest.thinking_effort == ThinkingEffort.MEDIUM
    assert llm_cfg.consolidation.thinking_effort == ThinkingEffort.MEDIUM
    assert llm_cfg.reuse_chat_model is True

    cfg = AppConfig(active_preset_id="preset-1", log_level="DEBUG")
    yaml_path = tmp_path / "nested" / "config.yaml"
    cfg.save_yaml(yaml_path)
    loaded = AppConfig.load_yaml(yaml_path)
    assert loaded == cfg


@pytest.mark.parametrize(
    ("raw_url", "protocol", "provider_id", "expected_url", "expect_note"),
    [
        (
            "https://api.openai.com",
            LLMProtocol.OPENAI_CHAT,
            "openai",
            "https://api.openai.com/v1",
            True,
        ),
        (
            "https://api.deepseek.com/v1/chat/completions",
            LLMProtocol.OPENAI_CHAT,
            "deepseek",
            "https://api.deepseek.com/v1",
            True,
        ),
        (
            "https://api.deepseek.com/chat/completions/",
            LLMProtocol.OPENAI_CHAT,
            "deepseek",
            "https://api.deepseek.com/v1",
            True,
        ),
        (
            "https://dashscope.aliyuncs.com",
            LLMProtocol.OPENAI_CHAT,
            "dashscope",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
            True,
        ),
        (
            "https://api.anthropic.com/v1/messages",
            LLMProtocol.ANTHROPIC_MESSAGES,
            "anthropic",
            "https://api.anthropic.com",
            True,
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/openai",
            LLMProtocol.OPENAI_CHAT,
            "gemini",
            "https://generativelanguage.googleapis.com/v1beta/openai",
            False,
        ),
        (
            "http://127.0.0.1:11434",
            LLMProtocol.OPENAI_CHAT,
            "ollama",
            "http://127.0.0.1:11434/v1",
            True,
        ),
        (
            "https://api.openai.com/v1",
            LLMProtocol.OPENAI_CHAT,
            "openai",
            "https://api.openai.com/v1",
            False,
        ),
    ],
)
def test_normalize_endpoint_url(
    raw_url: str,
    protocol: LLMProtocol,
    provider_id: str,
    expected_url: str,
    expect_note: bool,
) -> None:
    normalized, note = normalize_endpoint_url(raw_url, protocol, provider_id)
    assert normalized == expected_url
    assert (note is not None) is expect_note


async def test_sniff_and_ping_direct_200_success() -> None:
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        assert request.headers["authorization"] == "Bearer sk-test"
        body = json.loads(request.content)
        assert body["model"] == "deepseek-flash"
        assert body["max_tokens"] == 8
        assert body["messages"] == [{"role": "user", "content": "hi"}]
        return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res = await sniff_and_ping_llm(
            base_url="https://mock.local/v1",
            api_key="sk-test",
            protocol=LLMProtocol.OPENAI_CHAT,
            model="deepseek-flash",
            client=client,
        )

    assert res.ok is True
    assert res.status_code == 200
    assert res.latency_ms is not None and res.latency_ms >= 0.0
    assert res.normalized_url == "https://mock.local/v1"
    assert seen_urls == ["https://mock.local/v1/chat/completions"]


async def test_sniff_and_ping_404_then_v1_recovery() -> None:
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen_urls.append(url)
        if url == "https://proxy.local/v2/chat/completions":
            return httpx.Response(404, json={"error": {"message": "not found"}})
        if url == "https://proxy.local/v2/v1/chat/completions":
            return httpx.Response(200, json={"choices": []})
        return httpx.Response(500)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res = await sniff_and_ping_llm(
            base_url="https://proxy.local/v2",
            api_key="sk-proxy",
            protocol=LLMProtocol.OPENAI_CHAT,
            model="qwen3.8-flash",
            client=client,
        )

    assert res.ok is True
    assert res.status_code == 200
    assert res.normalized_url == "https://proxy.local/v2/v1"
    assert res.adjustment_note is not None
    assert seen_urls == [
        "https://proxy.local/v2/chat/completions",
        "https://proxy.local/v2/v1/chat/completions",
    ]


async def test_sniff_and_ping_401_auth_failure() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "Invalid API key"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res = await sniff_and_ping_llm(
            base_url="https://mock.local/v1",
            api_key="bad-key",
            protocol=LLMProtocol.OPENAI_CHAT,
            model="deepseek-flash",
            client=client,
        )

    assert res.ok is False
    assert res.status_code == 401
    assert "401 鉴权失败" in res.message


async def test_sniff_and_ping_404_bad_model_failure() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404,
            json={"error": {"message": "The model 'no-such-model' does not exist"}},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res = await sniff_and_ping_llm(
            base_url="https://mock.local/v1",
            api_key="sk-ok",
            protocol=LLMProtocol.OPENAI_CHAT,
            model="no-such-model",
            client=client,
        )

    assert res.ok is False
    assert res.status_code == 404
    assert "404 模型或路径不匹配" in res.message


async def test_sniff_and_ping_anthropic_payload_and_headers() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.anthropic.com/v1/messages"
        assert request.headers["x-api-key"] == "sk-ant"
        assert request.headers["anthropic-version"] == ANTHROPIC_API_VERSION
        payload = json.loads(request.content)
        assert payload["model"] == "claude-sonnet-5-5"
        assert payload["max_tokens"] == 8
        assert "temperature" not in payload
        assert "top_p" not in payload
        assert "top_k" not in payload
        return httpx.Response(200, json={"id": "msg_1", "content": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res = await sniff_and_ping_llm(
            base_url="https://api.anthropic.com/v1/messages",
            api_key="sk-ant",
            protocol=LLMProtocol.ANTHROPIC_MESSAGES,
            model="claude-sonnet-5-5",
            provider_id="anthropic",
            client=client,
        )

    assert res.ok is True
    assert res.normalized_url == "https://api.anthropic.com"


def test_logging_writes_only_to_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", json_format=True)
    log = get_logger("test.stderr")
    log.info("mcp stdio safety check")

    captured = capsys.readouterr()
    assert captured.out == ""
    payload = json.loads(captured.err.strip())
    assert payload["level"] == "INFO"
    assert payload["message"] == "mcp stdio safety check"

    with pytest.raises(ValueError):
        configure_logging("INFO", stream=sys.stdout)


def test_cli_doctor_json_output(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = cli_main(["doctor", "--skip-vts", "--json"])
    assert exit_code == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["python"]["ok"] is True
    assert data["vts"]["status"] == "skipped"
    assert "PySide6" in data["packages"]
    assert "mcp" in data["packages"]
