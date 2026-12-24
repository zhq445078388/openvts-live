"""R1 sentence segmentation edge cases and R6 TTSService played-text tracking."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from openvts_live.tts.playback import AudioPlayer
from openvts_live.tts.rich_text import parse_rich_text, strip_rich_text
from openvts_live.tts.segmenter import SentenceSegmenter, is_speakable
from openvts_live.tts.service import TTSService


def _segment(text: str, *, step: int = 1, **kwargs: Any) -> list[str]:
    seg = SentenceSegmenter(**kwargs)
    out: list[str] = []
    for i in range(0, len(text), step):
        out.extend(seg.feed(text[i : i + step]))
    out.extend(seg.flush())
    return out


@pytest.mark.parametrize("step", [1, 2, 5, 1000])
def test_splits_on_sentence_punctuation_regardless_of_delta_size(step: int) -> None:
    text = "大家好呀！今天想聊点什么？我先说~然后……\n下一行"
    assert _segment(text, step=step) == [
        "大家好呀！",
        "今天想聊点什么？",
        "我先说~",
        "然后……",
        "下一行",
    ]


def test_never_splits_inside_tags_and_absorbs_trailing_events_and_closers() -> None:
    text = "<情绪=开心>你好呀！</><停顿=0.3/><动作=歪头/>今天<速度=0.9>超开心</>~<轻笑/>开始吧。"
    out = _segment(text)
    assert out == [
        "<情绪=开心>你好呀！</><停顿=0.3/><动作=歪头/>",
        "今天<速度=0.9>超开心</>~<轻笑/>",
        "开始吧。",
    ]
    # No tag is ever cut in half.
    for sentence in out:
        assert sentence.count("<") == sentence.count(">")
    assert "".join(strip_rich_text(s) for s in out) == strip_rich_text(text)


def test_open_span_is_reopened_in_the_next_sentence() -> None:
    out = _segment("<情绪=温柔>第一句。第二句！</>然后呢")
    assert out == ["<情绪=温柔>第一句。", "<情绪=温柔>第二句！</>", "然后呢"]
    for sentence in out[:2]:
        styled = [s for s in parse_rich_text(sentence) if s.kind == "text"]
        assert styled and all(s.style.emotion for s in styled)


def test_literal_angle_brackets_and_quotes() -> None:
    assert _segment("数学里 1 < 2 and 3 > 2 对吧？好") == ["数学里 1 < 2 and 3 > 2 对吧？", "好"]
    assert _segment("……嗯。“好啊！”他说") == ["……嗯。", "“好啊！”", "他说"]
    assert _segment("啊？！真的吗？？") == ["啊？！", "真的吗？？"]


def test_soft_cap_splits_long_clause_at_comma_only_after_cap() -> None:
    long_text = "这一段话会比较长，" * 6 + "结束"
    out = _segment(long_text, soft_cap_chars=20)
    assert len(out) > 1
    assert all(s.endswith("，") for s in out[:-1])
    assert all(len(s) >= 20 for s in out[:-1])
    assert _segment("短句，不切开，真的", soft_cap_chars=40) == ["短句，不切开，真的"]


def test_unspeakable_fragments_merge_and_flush_resets_span_state() -> None:
    assert _segment("……<表情=开心/>嗯嗯。") == ["……<表情=开心/>嗯嗯。"]
    # A cue-only reply is still performed (P1-4); a bare pause/punctuation is not.
    assert _segment("<表情=开心/>") == ["<表情=开心/>"]
    assert _segment("<停顿=0.3/>……") == []
    seg = SentenceSegmenter()
    assert seg.feed("<情绪=开心>还没说完") == []
    assert seg.flush() == ["<情绪=开心>还没说完"]
    # After a round flush, the next round does not inherit the open span.
    assert seg.feed("新的一轮。") == []
    assert seg.flush() == ["新的一轮。"]
    assert is_speakable("好") and not is_speakable("……<笑/>")


# ---------------------------------------------------------------------------
# TTSService played-text tracking (R6)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _Audio:
    samples: np.ndarray
    sample_rate: int
    duration_sec: float
    voice_id: str = "v"
    engine_name: str = "fake"


class _Synth:
    def __init__(self, seconds_per_char: float = 0.05) -> None:
        self.seconds_per_char = seconds_per_char

    async def synthesize_async(self, text: str, **_: Any) -> _Audio:
        rate = 16000
        duration = max(0.05, len(text) * self.seconds_per_char)
        samples = (0.2 * np.sin(np.linspace(0, 600, int(rate * duration)))).astype(np.float32)
        return _Audio(samples=samples, sample_rate=rate, duration_sec=duration)


async def _wait_for(predicate: Any, timeout: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not reached")
        await asyncio.sleep(0.005)


async def test_tts_outcome_reports_full_partial_and_dropped_played_text() -> None:
    player = AudioPlayer(headless=True, chunk_ms=10.0)
    service = TTSService(_Synth(), player=player, realtime=True)
    try:
        done = await service.speak("短句。", wait_done=True)
        assert done["completed"] is True
        assert done["played_text"] == "短句。"
        outcome = service.get_utterance_outcome(done["utterance_id"])
        assert outcome is not None and outcome["interrupted"] is False

        long_text = "这是一句会被打断的很长很长很长的话"
        first = await service.speak(long_text)
        queued = await service.speak("排队中的第二句。")
        await _wait_for(lambda: service._speaking)
        await asyncio.sleep(len(long_text) * 0.05 * 0.4)
        await service.stop(fade_ms=0)

        cut = await service.wait_utterance(first["utterance_id"], timeout=2.0)
        dropped = await service.wait_utterance(queued["utterance_id"], timeout=2.0)
        assert cut is not None and cut["interrupted"] is True
        assert 0 < len(cut["played_text"]) < len(long_text)
        assert long_text.startswith(cut["played_text"])
        assert dropped is not None and dropped["interrupted"] is True
        assert dropped["played_text"] == ""
        assert await service.wait_utterance("utt_unknown", timeout=0.01) is None
    finally:
        await service.close()
