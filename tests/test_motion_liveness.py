"""Deterministic offline tests for organic idle, gaze, blinks, speech head motion, and fidgets."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import pytest

from openvts_live.models.vts import ActionName, EmotionName
from openvts_live.vts import (
    DEFAULT_BASE_VALUES,
    PARAMETER_BOUNDS,
    MockVTSServer,
    MotionMixer,
    VTSClient,
    VTSController,
)
from openvts_live.vts.mixer import (
    _FIDGET_FADE_DURATION,
    _FIDGET_NAMES,
    _clamp_speech_head_offsets,
)
from openvts_live.vts.profiles import VTSProfileAdapter


def _assert_bounds(frame: dict[str, float]) -> None:
    for param_id, value in frame.items():
        assert math.isfinite(value), f"Non-finite value for {param_id}: {value}"
        if param_id in PARAMETER_BOUNDS:
            lo, hi = PARAMETER_BOUNDS[param_id]
            assert lo - 1e-9 <= value <= hi + 1e-9, (
                f"{param_id}={value} outside bounds [{lo}, {hi}]"
            )


def _pulse_syllables(
    mixer: MotionMixer,
    *,
    cycles: int = 8,
    high_level: float = 0.75,
    low_level: float = 0.05,
    high_sec: float = 0.16,
    low_sec: float = 0.14,
    fps: float = 60.0,
) -> list[dict[str, float]]:
    dt = 1.0 / fps
    frames: list[dict[str, float]] = []
    high_steps = max(1, int(round(high_sec * fps)))
    low_steps = max(1, int(round(low_sec * fps)))
    for _ in range(cycles):
        mixer.set_lipsync_level(high_level)
        for _ in range(high_steps):
            frames.append(mixer.tick(dt=dt))
        mixer.set_lipsync_level(low_level)
        for _ in range(low_steps):
            frames.append(mixer.tick(dt=dt))
    return frames


# Golden fixture captured from the pre-feature baseline mixer
# (git show HEAD:src/openvts_live/vts/mixer.py, blob
# cb15ce7d4359905f15588a8c3c12c8229eb9859f) by running the same `_run_legacy_script`
# below against HEAD's `MotionMixer`. Full frame dicts are stored at key checkpoints and
# a SHA-256 digest covers every frame of each scripted run.
_LEGACY_SEED42_HASH = "d71f438ebe5631c9c0e62e6c5b89c9296b8c4cc73b7de452cfc17122b696608d"
_LEGACY_SEED7_NOW_HASH = "4610fddec80ef6bb86444875e7c6132294108ee351e1e7a76c141fb889edb601"
_LEGACY_SEED42_INITIAL_NEXT_BLINK = 4.390395035682075
_LEGACY_SEED42_FINAL_NEXT_BLINK = 10.78674875810018
_LEGACY_SEED7_FINAL_NEXT_BLINK = 6.705711020321939
_LEGACY_SEED42_CHECKPOINTS: dict[int, dict[str, float]] = {
    0: {
        "BodyAngleX": 0.4291070607223886,
        "BodyAngleY": -0.5623143113003611,
        "BodyAngleZ": -0.42154395504870174,
        "Brows": 0.5,
        "CheekPuff": 0.0,
        "EyeLeftX": 0.0,
        "EyeLeftY": 0.022,
        "EyeOpenLeft": 0.7,
        "EyeOpenRight": 0.7,
        "EyeRightX": 0.0,
        "EyeRightY": 0.022,
        "FaceAngleX": 0.0,
        "FaceAngleY": -0.5486644768098461,
        "FaceAngleZ": 0.021781036273199054,
        "FacePositionX": 0.0,
        "FacePositionY": 0.007036426724134494,
        "FacePositionZ": 0.0,
        "MouthOpen": 0.0,
        "MouthSmile": 0.0,
    },
    100: {
        "BodyAngleX": 1.3919394509273002,
        "BodyAngleY": 2.7806977785651448,
        "BodyAngleZ": 4.174592152608951,
        "Brows": 0.6992604272567035,
        "CheekPuff": 0.0,
        "EyeLeftX": 0.0008919123204836884,
        "EyeLeftY": 0.022,
        "EyeOpenLeft": 0.4210354018406152,
        "EyeOpenRight": 0.4210354018406152,
        "EyeRightX": 0.0008919123204836884,
        "EyeRightY": 0.022,
        "FaceAngleX": 0.0,
        "FaceAngleY": 3.46180081303896,
        "FaceAngleZ": 5.554628217147473,
        "FacePositionX": 0.0,
        "FacePositionY": 0.47763247530135006,
        "FacePositionZ": 0.0,
        "MouthOpen": 0.0,
        "MouthSmile": 0.7970417090268137,
    },
    150: {
        "BodyAngleX": 1.249082792190664,
        "BodyAngleY": -0.6816891057234744,
        "BodyAngleZ": 4.310523844339591,
        "Brows": 0.6999950167980538,
        "CheekPuff": 0.0,
        "EyeLeftX": 0.035,
        "EyeLeftY": 0.0019435854479933033,
        "EyeOpenLeft": 0.4200069764827248,
        "EyeOpenRight": 0.4200069764827248,
        "EyeRightX": 0.035,
        "EyeRightY": 0.0019435854479933033,
        "FaceAngleX": 0.0,
        "FaceAngleY": -5.714039486869289,
        "FaceAngleZ": 5.415490289511874,
        "FacePositionX": 0.0,
        "FacePositionY": -0.1586391225277233,
        "FacePositionZ": 0.0,
        "MouthOpen": 0.22374654883616635,
        "MouthSmile": 0.7999800671922148,
    },
    264: {
        "BodyAngleX": -4.272206740833639,
        "BodyAngleY": -0.2839283295483272,
        "BodyAngleZ": -0.38345443580479377,
        "Brows": 0.5001823763373215,
        "CheekPuff": 0.0,
        "EyeLeftX": -0.49236868222142105,
        "EyeLeftY": 0.0,
        "EyeOpenLeft": 0.4748191195488311,
        "EyeOpenRight": 0.4748191195488311,
        "EyeRightX": -0.49236868222142105,
        "EyeRightY": 0.0,
        "FaceAngleX": -11.937029779209825,
        "FaceAngleY": -0.14505016933863837,
        "FaceAngleZ": -0.7152628710389921,
        "FacePositionX": 0.0,
        "FacePositionY": 0.10336667689142,
        "FacePositionZ": 0.0,
        "MouthOpen": 0.0,
        "MouthSmile": 0.0007295053492861624,
    },
    400: {
        "BodyAngleX": -1.3608020297233852,
        "BodyAngleY": 0.041878729902429565,
        "BodyAngleZ": -1.5793949798611717,
        "Brows": 0.5000000002262369,
        "CheekPuff": 0.0,
        "EyeLeftX": 0.1391080876795172,
        "EyeLeftY": 0.39799999999999996,
        "EyeOpenLeft": 0.6999999996832682,
        "EyeOpenRight": 0.6999999996832682,
        "EyeRightX": 0.1391080876795172,
        "EyeRightY": 0.39799999999999996,
        "FaceAngleX": 0.007138621812424765,
        "FaceAngleY": 3.316580298414912,
        "FaceAngleZ": -1.169728497241025,
        "FacePositionX": 0.0005278493165268875,
        "FacePositionY": -0.17022048299250406,
        "FacePositionZ": 0.0,
        "MouthOpen": 0.0,
        "MouthSmile": 9.049477965915797e-10,
    },
    460: {
        "BodyAngleX": -1.8865515944477425,
        "BodyAngleY": -0.8946215154157953,
        "BodyAngleZ": 2.0620571955082534,
        "Brows": 0.5000000000005608,
        "CheekPuff": 0.0,
        "EyeLeftX": -0.035,
        "EyeLeftY": -0.022,
        "EyeOpenLeft": 0.6999999999992148,
        "EyeOpenRight": 0.6999999999992148,
        "EyeRightX": -0.035,
        "EyeRightY": -0.022,
        "FaceAngleX": -0.31990676858225975,
        "FaceAngleY": -1.1950762433720294,
        "FaceAngleZ": 3.702186690053847,
        "FacePositionX": 0.42444745115174826,
        "FacePositionY": -0.23256685177393557,
        "FacePositionZ": 0.0,
        "MouthOpen": 0.0,
        "MouthSmile": 2.243141320570795e-12,
        "TongueOut": 6.0013717421124186e-05,
    },
    599: {
        "BodyAngleX": 1.1208589961172115,
        "BodyAngleY": 0.9257323312990124,
        "BodyAngleZ": 1.796296500490531,
        "Brows": 0.5066935465661595,
        "CheekPuff": 0.0,
        "EyeLeftX": 0.0,
        "EyeLeftY": 0.0,
        "EyeOpenLeft": 0.7022311821887198,
        "EyeOpenRight": 0.7022311821887198,
        "EyeRightX": 0.0,
        "EyeRightY": 0.0,
        "FaceAngleX": 0.0,
        "FaceAngleY": 1.1439303866787816,
        "FaceAngleZ": 1.5216904260722153,
        "FacePositionX": 0.0,
        "FacePositionY": 0.1735045993967462,
        "FacePositionZ": 0.0,
        "MouthOpen": 0.008181001358639367,
        "MouthSmile": 2.0614050567351486e-18,
    },
}


def _frames_digest(frames: list[dict[str, float]]) -> str:
    # Round to 6 decimals: libm (sin/exp) may differ in the last ulp between
    # Windows and Linux, which must not count as a legacy-behaviour change.
    rounded = [{k: round(v, 6) + 0.0 for k, v in f.items()} for f in frames]
    payload = json.dumps(rounded, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _run_legacy_script(
    seed: int,
    *,
    ticks: int,
    use_now: bool = False,
) -> tuple[MotionMixer, list[dict[str, float]]]:
    """Run a legacy-mode mixer over a scripted sequence covering every layer."""
    mixer = MotionMixer(
        seed=seed,
        idle_enabled=True,
        organic_idle=False,
        fidget_enabled=True,
        fidget_min_interval=0.5,
        fidget_max_interval=0.6,
        speech_head_motion=0.0,
    )
    dt = 1.0 / 60.0
    frames: list[dict[str, float]] = []
    for i in range(ticks):
        if i == 45:
            mixer.set_emotion("happy", intensity=0.8, duration=2.5)
        elif i == 100:
            mixer.perform_action("nod", intensity=0.7, duration=1.2)
        elif i == 150:
            mixer.set_lipsync_level(0.6)
        elif i == 165:
            mixer.set_lipsync_level(0.05)
        elif i == 180:
            mixer.set_lipsync_level(0.8)
        elif i == 195:
            mixer.set_lipsync_level(0.0)
        elif i == 230:
            mixer.set_attention_gaze("mid_left")
        elif i == 330:
            mixer.clear_attention_gaze()
        elif i == 350:
            mixer.trigger_thinking_habit("look_up", duration=1.5)
        elif i == 400:
            mixer.perform_action("sway_lr", intensity=0.9, duration=1.4, repeat=2)
        elif i == 460:
            mixer.set_parameters({"TongueOut": 0.7}, duration=0.6, hold=0.5)
        elif i == 500:
            mixer.set_emotion("surprised", intensity=0.9, duration=1.0)
        frame = mixer.tick(now=(i + 1) * dt) if use_now else mixer.tick(dt=dt)
        _assert_bounds(frame)
        assert mixer.active_fidget is None, "legacy mode must never start idle fidgets"
        frames.append(frame)
    return mixer, frames


def test_organic_idle_determinism_and_non_periodicity() -> None:
    m1 = MotionMixer(seed=101, idle_enabled=True, fidget_enabled=False)
    m2 = MotionMixer(seed=101, idle_enabled=True, fidget_enabled=False)
    m3 = MotionMixer(seed=202, idle_enabled=True, fidget_enabled=False)

    dt = 1.0 / 60.0
    frames1 = [m1.tick(dt=dt) for _ in range(60 * 30)]
    frames2 = [m2.tick(dt=dt) for _ in range(60 * 30)]
    frames3 = [m3.tick(dt=dt) for _ in range(60 * 30)]

    assert frames1 == frames2
    assert frames1[300]["FaceAngleZ"] != frames3[300]["FaceAngleZ"]

    # Envelopes stay within the original idle amplitudes.
    assert max(abs(f["FacePositionY"]) for f in frames1) <= 0.28 + 1e-9
    assert max(abs(f["FaceAngleZ"]) for f in frames1) <= 1.6 + 1e-9
    assert max(abs(f["BodyAngleX"]) for f in frames1) <= 1.4 + 1e-9
    assert max(abs(f["BodyAngleZ"]) for f in frames1) <= 1.8 + 1e-9

    # Unlike legacy pure sine/plateau, frames 10s apart must NOT repeat identically.
    diffs_10s = [
        abs(frames1[i + 600]["EyeLeftX"] - frames1[i]["EyeLeftX"])
        for i in range(600)
    ]
    assert max(diffs_10s) > 0.005

    legacy = MotionMixer(seed=101, idle_enabled=True, organic_idle=False)
    legacy_frames = [legacy.tick(dt=dt) for _ in range(60 * 20)]
    legacy_diffs = [
        abs(legacy_frames[i + 600]["EyeLeftX"] - legacy_frames[i]["EyeLeftX"])
        for i in range(600)
    ]
    assert max(legacy_diffs) < 1e-6


def test_legacy_mode_full_frame_parity_with_head() -> None:
    fresh = MotionMixer(
        seed=42,
        idle_enabled=True,
        organic_idle=False,
        fidget_enabled=True,
        fidget_min_interval=0.5,
        fidget_max_interval=0.6,
        speech_head_motion=0.0,
    )
    assert fresh._next_blink_time == pytest.approx(
        _LEGACY_SEED42_INITIAL_NEXT_BLINK, abs=1e-12
    )

    legacy, frames = _run_legacy_script(42, ticks=600)
    assert legacy._next_blink_time == pytest.approx(
        _LEGACY_SEED42_FINAL_NEXT_BLINK, abs=1e-12
    )
    # Full multi-parameter frames: exact equality at checkpoints plus a digest over all 600.
    for index, expected in _LEGACY_SEED42_CHECKPOINTS.items():
        assert frames[index].keys() == expected.keys(), f"frame {index} params differ"
        for key, value in expected.items():
            assert frames[index][key] == pytest.approx(value, abs=1e-9), (
                f"frame {index} {key} diverged from HEAD baseline"
            )
    assert _frames_digest(frames) == _LEGACY_SEED42_HASH

    # Timestamp-driven (`now=`) legacy ticks must match HEAD as well.
    legacy_now, frames_now = _run_legacy_script(7, ticks=300, use_now=True)
    assert legacy_now._next_blink_time == pytest.approx(
        _LEGACY_SEED7_FINAL_NEXT_BLINK, abs=1e-12
    )
    assert _frames_digest(frames_now) == _LEGACY_SEED7_NOW_HASH


def test_gaze_saccades_non_periodic_glance_away_and_attention_yield() -> None:
    mixer = MotionMixer(
        seed=77,
        idle_enabled=True,
        fidget_enabled=False,
        gaze_blink_probability=0.0,
    )
    dt = 1.0 / 60.0
    xs: list[float] = []
    glance_away_seen = False
    for _ in range(60 * 90):  # 90 seconds
        f = mixer.tick(dt=dt)
        _assert_bounds(f)
        xs.append(f["EyeLeftX"])
        if abs(f["EyeLeftX"]) > 0.10:
            glance_away_seen = True

    assert glance_away_seen, "Expected at least one occasional glance-away over 90s"
    assert max(abs(x) for x in xs) <= 0.22

    # Comparing 10s and 13s shifts confirms no fixed-period repetition.
    diffs_10 = [abs(xs[i + 600] - xs[i]) for i in range(0, 1200, 10)]
    diffs_13 = [abs(xs[i + 780] - xs[i]) for i in range(0, 1200, 10)]
    assert max(diffs_10) > 0.01
    assert max(diffs_13) > 0.01

    # Explicitly enter an active glance-away BEFORE calling set_attention_gaze
    # so the preemption branch (need_return = attention_active and _gaze_is_glance_away) runs.
    preempt = MotionMixer(
        seed=77,
        idle_enabled=True,
        fidget_enabled=False,
        gaze_blink_probability=0.0,
    )
    for _ in range(60 * 120):
        preempt.tick(dt=dt)
        if preempt._gaze_is_glance_away and abs(preempt._gaze_cur_x) > 0.10:
            break
    assert preempt._gaze_is_glance_away and abs(preempt._gaze_cur_x) > 0.10

    preempt.set_attention_gaze("mid_left")
    attn_frames = [preempt.tick(dt=dt) for _ in range(60 * 4)]
    assert not preempt._gaze_is_glance_away
    settled = attn_frames[-60:]
    assert all(f["EyeLeftX"] < -0.45 for f in settled)
    assert all(f["FaceAngleX"] < -10.0 for f in settled)
    # Idle jitter stays tightly restrained while focused on danmaku.
    assert (max(f["EyeLeftX"] for f in settled) - min(f["EyeLeftX"] for f in settled)) < 0.04

    preempt.clear_attention_gaze()
    # Thinking habit also keeps idle gaze restrained.
    preempt.trigger_thinking_habit("look_up", duration=2.0)
    think_frames = [preempt.tick(dt=dt) for _ in range(60)]
    assert max(f["EyeLeftY"] for f in think_frames) > 0.35


def test_gaze_saccade_can_trigger_blink() -> None:
    mixer = MotionMixer(
        seed=11,
        idle_enabled=True,
        fidget_enabled=False,
        blink_min_interval=50.0,
        blink_max_interval=60.0,
        gaze_blink_probability=1.0,
    )
    dt = 1.0 / 60.0
    min_eye = 1.0
    for _ in range(60 * 30):
        f = mixer.tick(dt=dt)
        min_eye = min(min_eye, f["EyeOpenLeft"])
    assert min_eye < 0.05, "Expected gaze-saccade onset blink even with long base interval"


def test_blink_lognormal_distribution_and_double_blink_ratio() -> None:
    sampler = MotionMixer(seed=123, idle_enabled=True, fidget_enabled=False)
    intervals = [sampler._sample_blink_interval() for _ in range(10000)]
    assert min(intervals) > 2.6
    assert max(intervals) < 5.4
    ep_lo = sum(1 for v in intervals if v <= 2.6 + 1e-6) / len(intervals)
    ep_hi = sum(1 for v in intervals if v >= 5.4 - 1e-6) / len(intervals)
    assert ep_lo < 0.03, f"Lower endpoint pile-up: {ep_lo:.2%}"
    assert ep_hi < 0.03, f"Upper endpoint pile-up: {ep_hi:.2%}"
    mean_i = statistics.mean(intervals)
    median_i = statistics.median(intervals)
    assert 3.5 <= mean_i <= 4.0
    assert median_i < mean_i, "Expected right-skewed human inter-blink distribution"

    # Simulate 25 minutes with gaze-blinks off to verify double-blink ratio and no triples.
    sim = MotionMixer(
        seed=321,
        idle_enabled=True,
        fidget_enabled=False,
        gaze_blink_probability=0.0,
    )
    dt = 1.0 / 60.0
    in_blink = False
    blink_starts: list[float] = []
    for _ in range(1500 * 60):
        eye = sim.tick(dt=dt)["EyeOpenLeft"]
        if not in_blink and eye < 0.35:
            in_blink = True
            blink_starts.append(sim.current_time)
        elif in_blink and eye > 0.55:
            in_blink = False

    gaps = [b - a for a, b in zip(blink_starts, blink_starts[1:], strict=False)]
    double_indices = [i for i, g in enumerate(gaps) if g < 0.45]
    # No consecutive double gaps (would indicate a triple blink).
    assert all(b - a > 1 for a, b in zip(double_indices, double_indices[1:], strict=False))
    primary_count = len(blink_starts) - len(double_indices)
    ratio = len(double_indices) / primary_count
    assert 0.08 <= ratio <= 0.18, f"Unexpected double-blink ratio: {ratio:.3f}"


def test_double_blink_second_duration_never_exceeds_first() -> None:
    for first_dur in (0.04, 0.08, 0.09, 0.16):
        m = MotionMixer(seed=7, blink_duration=first_dur, double_blink_probability=1.0)
        m._start_blink(0.0, is_second=True)
        assert m._active_blink_duration <= first_dur + 1e-12


def test_speech_head_motion_silence_scaling_decay_and_l2_attenuation() -> None:
    # Silent mixer keeps head/body strictly at 0.0.
    silent = MotionMixer(idle_enabled=False, seed=5)
    for _ in range(120):
        f = silent.tick(dt=1.0 / 60.0)
        assert f["FaceAngleY"] == 0.0
        assert f["FaceAngleZ"] == 0.0
        assert f["BodyAngleY"] == 0.0
        assert f["BodyAngleZ"] == 0.0
        assert f["FacePositionY"] == 0.0

    # Disabled knob keeps head strictly at 0.0 even when speaking.
    disabled = MotionMixer(idle_enabled=False, seed=5, speech_head_motion=0.0)
    frames_off = _pulse_syllables(disabled, cycles=6, high_level=0.9)
    assert all(f["FaceAngleY"] == 0.0 and f["FaceAngleZ"] == 0.0 for f in frames_off)

    # Active soft vs loud speech scales proportionally and stays bounded.
    soft = MotionMixer(idle_enabled=False, seed=9)
    soft_frames = _pulse_syllables(soft, cycles=10, high_level=0.35, low_level=0.02)
    loud = MotionMixer(idle_enabled=False, seed=9)
    loud_frames = _pulse_syllables(loud, cycles=10, high_level=0.95, low_level=0.02)

    soft_peak_y = max(abs(f["FaceAngleY"]) for f in soft_frames)
    loud_peak_y = max(abs(f["FaceAngleY"]) for f in loud_frames)
    loud_peak_z = max(abs(f["FaceAngleZ"]) for f in loud_frames)
    loud_peak_by = max(abs(f["BodyAngleY"]) for f in loud_frames)
    loud_peak_bz = max(abs(f["BodyAngleZ"]) for f in loud_frames)

    assert soft_peak_y > 0.25
    assert loud_peak_y > soft_peak_y
    assert loud_peak_y <= 4.5 + 1e-6
    assert 0.2 < loud_peak_z <= 3.2 + 1e-6
    assert 0.1 < loud_peak_by <= 2.0 + 1e-6
    assert 0.1 < loud_peak_bz <= 1.8 + 1e-6

    # Realistic max-gain pulsing stays inside the safety bounds.
    maxed = MotionMixer(idle_enabled=False, seed=9, speech_head_motion=3.0)
    maxed_frames = _pulse_syllables(maxed, cycles=12, high_level=1.0, low_level=0.0)
    assert all(-4.5 - 1e-9 <= f["FaceAngleY"] <= 2.5 + 1e-9 for f in maxed_frames)
    assert all(-3.2 - 1e-9 <= f["FaceAngleZ"] <= 3.2 + 1e-9 for f in maxed_frames)
    assert all(-2.0 - 1e-9 <= f["BodyAngleY"] <= 1.2 + 1e-9 for f in maxed_frames)
    assert all(-1.8 - 1e-9 <= f["BodyAngleZ"] <= 1.8 + 1e-9 for f in maxed_frames)
    assert all(-0.28 - 1e-9 <= f["FacePositionY"] <= 0.16 + 1e-9 for f in maxed_frames)

    # Actually reach and assert every speech cap (helper + composed frame), proving the
    # clamp is applied AFTER scaling. Pre-scale clamping at 0.5x would yield 1.25 / -2.25.
    assert _clamp_speech_head_offsets(100.0, 100.0, 100.0, 100.0, 1.0) == (
        2.5,
        3.2,
        1.2,
        1.8,
        0.16,
    )
    assert _clamp_speech_head_offsets(-100.0, -100.0, -100.0, -100.0, 1.0) == (
        -4.5,
        -3.2,
        -2.0,
        -1.8,
        -0.28,
    )
    for scale in (1.0, 0.5):
        assert _clamp_speech_head_offsets(100.0, 100.0, 100.0, 100.0, scale) == (
            2.5,
            3.2,
            1.2,
            1.8,
            0.16,
        )
        assert _clamp_speech_head_offsets(-100.0, -100.0, -100.0, -100.0, scale) == (
            -4.5,
            -3.2,
            -2.0,
            -1.8,
            -0.28,
        )
        capped = MotionMixer(idle_enabled=False, seed=9, speech_head_motion=scale)
        capped._speech_nod_pos = 100.0
        capped._speech_tilt_pos = 100.0
        capped._speech_body_y_pos = 100.0
        capped._speech_body_z_pos = 100.0
        high = capped.tick(dt=0.0)
        assert (
            high["FaceAngleY"],
            high["FaceAngleZ"],
            high["BodyAngleY"],
            high["BodyAngleZ"],
            high["FacePositionY"],
        ) == (2.5, 3.2, 1.2, 1.8, 0.16)
        capped._speech_nod_pos = -100.0
        capped._speech_tilt_pos = -100.0
        capped._speech_body_y_pos = -100.0
        capped._speech_body_z_pos = -100.0
        low = capped.tick(dt=0.0)
        assert (
            low["FaceAngleY"],
            low["FaceAngleZ"],
            low["BodyAngleY"],
            low["BodyAngleZ"],
            low["FacePositionY"],
        ) == (-4.5, -3.2, -2.0, -1.8, -0.28)
    # Unclipped mid-range offsets scale linearly.
    assert _clamp_speech_head_offsets(2.0, -2.0, 1.0, -1.0, 0.5) == pytest.approx(
        (1.0, -1.0, 0.5, -0.5, 0.06)
    )

    # Exact snap back to 0.0 after speech ends (allow ~6s for full spring settle).
    loud.set_lipsync_level(0.0)
    for _ in range(360):
        settled = loud.tick(dt=1.0 / 60.0)
    assert settled["FaceAngleY"] == 0.0
    assert settled["FaceAngleZ"] == 0.0
    assert settled["BodyAngleY"] == 0.0
    assert settled["BodyAngleZ"] == 0.0
    assert settled["FacePositionY"] == 0.0

    # Reduced smoothly when an L2 action drives the same parameter (no binary pop at zero-crossing).
    yes_l2 = MotionMixer(idle_enabled=False, seed=17)
    pure_l2 = MotionMixer(idle_enabled=False, seed=17, speech_head_motion=0.0)
    yes_l2.perform_action(ActionName.SWAY_LR, intensity=0.8, duration=2.0, repeat=2)
    pure_l2.perform_action(ActionName.SWAY_LR, intensity=0.8, duration=2.0, repeat=2)
    f_yes = _pulse_syllables(yes_l2, cycles=8, high_level=0.9)
    f_pure = _pulse_syllables(pure_l2, cycles=8, high_level=0.9)
    speech_under_sway = [
        a["FaceAngleZ"] - b["FaceAngleZ"] for a, b in zip(f_yes, f_pure, strict=True)
    ]
    max_jump = max(
        abs(b - a)
        for a, b in zip(speech_under_sway, speech_under_sway[1:], strict=False)
    )
    assert max_jump < 0.12, f"Unexpected discontinuity under SWAY_LR zero-crossing: {max_jump:.4f}"
    # Also verify attenuation magnitude against held TILT_HEAD.
    hold_free = MotionMixer(idle_enabled=False, seed=17)
    hold_yes = MotionMixer(idle_enabled=False, seed=17)
    hold_pure = MotionMixer(idle_enabled=False, seed=17, speech_head_motion=0.0)
    hold_yes.perform_action(ActionName.TILT_HEAD, intensity=0.5, duration=4.0, hold=True)
    hold_pure.perform_action(ActionName.TILT_HEAD, intensity=0.5, duration=4.0, hold=True)
    hf_no = _pulse_syllables(hold_free, cycles=6, high_level=0.9)
    hf_yes = _pulse_syllables(hold_yes, cycles=6, high_level=0.9)
    hf_pure = _pulse_syllables(hold_pure, cycles=6, high_level=0.9)
    peak_free = max(abs(f["FaceAngleZ"]) for f in hf_no)
    peak_under_l2 = max(
        abs(a["FaceAngleZ"] - b["FaceAngleZ"])
        for a, b in zip(hf_yes, hf_pure, strict=True)
    )
    assert peak_under_l2 < peak_free * 0.45


def _apply_busy_trigger(mixer: MotionMixer, trigger: str) -> None:
    if trigger == "speech":
        mixer.set_lipsync_level(0.7)
    elif trigger == "l2":
        mixer.perform_action(ActionName.NOD, intensity=0.8, duration=1.2)
    elif trigger == "attention":
        mixer.set_attention_gaze("mid_left")
    elif trigger == "thinking":
        mixer.trigger_thinking_habit("look_up", duration=1.2)
    else:
        raise AssertionError(f"unknown trigger: {trigger}")


def _release_busy_trigger(mixer: MotionMixer, trigger: str) -> None:
    if trigger == "speech":
        mixer.set_lipsync_level(0.0)
    elif trigger == "attention":
        mixer.clear_attention_gaze()
    # L2 gestures and thinking habits expire after their configured 1.2 s duration.


def test_idle_fidgets_auto_trigger_and_respect_disable() -> None:
    dt = 1.0 / 60.0
    mixer = MotionMixer(
        seed=55,
        idle_enabled=True,
        fidget_enabled=True,
        fidget_min_interval=0.5,
        fidget_max_interval=0.6,
        gaze_blink_probability=0.0,
    )
    seen_names: set[str] = set()
    for _ in range(60 * 45):
        f = mixer.tick(dt=dt)
        _assert_bounds(f)
        if mixer.active_fidget is not None:
            seen_names.add(mixer.active_fidget)
    assert seen_names == set(_FIDGET_NAMES)

    disabled = MotionMixer(
        seed=55,
        idle_enabled=True,
        fidget_enabled=False,
        fidget_min_interval=0.5,
        fidget_max_interval=0.6,
    )
    for _ in range(60 * 10):
        disabled.tick(dt=dt)
        assert disabled.active_fidget is None


@pytest.mark.parametrize("trigger", ("speech", "l2", "attention", "thinking"))
def test_fidget_reschedules_full_interval_after_busy_ends(trigger: str) -> None:
    dt = 1.0 / 60.0
    min_interval = 2.0
    max_interval = 2.5
    mixer = MotionMixer(
        seed=7,
        idle_enabled=True,
        fidget_enabled=True,
        fidget_min_interval=min_interval,
        fidget_max_interval=max_interval,
    )
    _apply_busy_trigger(mixer, trigger)
    busy_seen = False
    edge_time: float | None = None
    released = False
    prev_fidget: str | None = None
    starts: list[float] = []
    for _ in range(int(10.0 / dt)):
        if not released and mixer.current_time >= 1.2:
            _release_busy_trigger(mixer, trigger)
            released = True
        frame = mixer.tick(dt=dt)
        _assert_bounds(frame)
        busy = mixer._fidget_was_busy
        if busy:
            busy_seen = True
            if edge_time is None:
                assert mixer.active_fidget is None, "fidget must not start while busy"
        elif busy_seen and edge_time is None:
            edge_time = mixer.current_time
        if (
            edge_time is not None
            and mixer.active_fidget is not None
            and mixer.active_fidget != prev_fidget
        ):
            starts.append(mixer.current_time)
        prev_fidget = mixer.active_fidget
        if starts:
            break
    assert busy_seen and edge_time is not None and released
    assert starts, "expected a fidget during the idle window after busy ended"
    elapsed_after_edge = starts[0] - edge_time
    assert elapsed_after_edge >= min_interval - 1e-9, (
        f"fidget started {elapsed_after_edge:.3f}s after busy ended (min {min_interval}s)"
    )
    assert elapsed_after_edge <= max_interval + dt + 1e-9, (
        f"fidget started {elapsed_after_edge:.3f}s after busy ended (max {max_interval}s)"
    )


@pytest.mark.parametrize("trigger", ("speech", "l2", "attention", "thinking"))
def test_interrupted_fidget_reschedules_full_interval_after_busy_ends(trigger: str) -> None:
    dt = 1.0 / 60.0
    min_interval = 2.0
    max_interval = 2.5
    mixer = MotionMixer(
        seed=13,
        idle_enabled=True,
        fidget_enabled=True,
        fidget_min_interval=min_interval,
        fidget_max_interval=max_interval,
    )
    interrupted_name: str | None = None
    triggered_at: float | None = None
    for _ in range(int(5.0 / dt)):
        frame = mixer.tick(dt=dt)
        _assert_bounds(frame)
        if mixer.active_fidget is not None:
            elapsed = mixer.current_time - mixer._fidget_start
            if elapsed >= 0.45 * mixer._fidget_duration:
                interrupted_name = mixer.active_fidget
                triggered_at = mixer.current_time
                break
    assert interrupted_name is not None and triggered_at is not None
    assert mixer._fidget_weight == pytest.approx(1.0, abs=1e-9)

    _apply_busy_trigger(mixer, trigger)
    busy_seen = False
    edge_time: float | None = None
    cleared_during_busy = False
    released = False
    prev_fidget = interrupted_name
    starts: list[float] = []
    for _ in range(int(10.0 / dt)):
        if not released and mixer.current_time - triggered_at >= 1.2:
            _release_busy_trigger(mixer, trigger)
            released = True
        frame = mixer.tick(dt=dt)
        _assert_bounds(frame)
        busy = mixer._fidget_was_busy
        if edge_time is None:
            if busy:
                busy_seen = True
                if mixer.active_fidget is None:
                    cleared_during_busy = True
            elif busy_seen:
                edge_time = mixer.current_time
        if (
            edge_time is not None
            and mixer.active_fidget is not None
            and mixer.active_fidget != prev_fidget
        ):
            starts.append(mixer.current_time)
            break
        prev_fidget = mixer.active_fidget
    assert busy_seen and released and cleared_during_busy
    assert edge_time is not None
    assert starts, "expected a new fidget during the idle window after busy ended"
    elapsed_after_edge = starts[0] - edge_time
    assert elapsed_after_edge >= min_interval - 1e-9, (
        f"fidget started {elapsed_after_edge:.3f}s after busy ended (min {min_interval}s)"
    )
    assert elapsed_after_edge <= max_interval + dt + 1e-9, (
        f"fidget started {elapsed_after_edge:.3f}s after busy ended (max {max_interval}s)"
    )


def _make_fidget_twin(name: str, seed: int = 21) -> tuple[MotionMixer, MotionMixer]:
    """Identical mixers; only the first has a forced mid-motion fidget of ``name``."""
    common = dict(
        seed=seed,
        idle_enabled=True,
        fidget_enabled=True,
        fidget_min_interval=1000.0,
        fidget_max_interval=2000.0,
        blink_min_interval=1000.0,
        blink_max_interval=1001.0,
        gaze_blink_probability=0.0,
    )
    with_fidget = MotionMixer(**common)
    baseline = MotionMixer(**common)
    for m in (with_fidget, baseline):
        m._next_fidget_time = 1e12
        m._gaze_next_time = 1e9
        m._micro_next_time = 1e9
    with_fidget._fidget_name = name
    with_fidget._last_fidget_name = name
    with_fidget._fidget_start = 0.0
    with_fidget._fidget_duration = 2.4
    with_fidget._fidget_sign = 1.0
    with_fidget._fidget_weight = 1.0
    with_fidget._fidget_interrupting = False
    with_fidget._fidget_fade_elapsed = 0.0
    return with_fidget, baseline


_FIDGET_MIN_MID_MOTION_PEAK: dict[str, float] = {
    "head_tilt": 5.0,
    "look_away": 3.5,
    "deep_breath": 1.5,
    "brow_flick": 2.0,
}


@pytest.mark.parametrize("fidget_name", _FIDGET_NAMES)
@pytest.mark.parametrize("trigger", ("speech", "l2", "attention", "thinking"))
def test_fidget_interruption_is_smooth_at_mid_motion(fidget_name: str, trigger: str) -> None:
    dt = 1.0 / 60.0
    with_fidget, baseline = _make_fidget_twin(fidget_name)
    # Advance to mid-motion: plateau for flat-envelope fidgets, peak for deep_breath.
    for _ in range(int(round(0.45 * 2.4 / dt))):
        f_on = with_fidget.tick(dt=dt)
        f_off = baseline.tick(dt=dt)
    prev_contrib = {k: f_on[k] - f_off[k] for k in f_on}
    peak = max(abs(v) for v in prev_contrib.values())
    assert peak > _FIDGET_MIN_MID_MOTION_PEAK[fidget_name], (
        f"{fidget_name} not at mid-motion: peak={peak:.3f}"
    )

    _apply_busy_trigger(with_fidget, trigger)
    _apply_busy_trigger(baseline, trigger)
    first_delta: float | None = None
    fade_deltas: list[float] = []
    last_active_contrib = 0.0
    max_fade_ticks = int(math.ceil(_FIDGET_FADE_DURATION / dt)) + 1
    cleared = False
    for _ in range(60):
        f_on = with_fidget.tick(dt=dt)
        f_off = baseline.tick(dt=dt)
        _assert_bounds(f_on)
        contrib = {k: f_on[k] - f_off[k] for k in f_on}
        delta = max(abs(contrib[k] - prev_contrib[k]) for k in f_on)
        prev_contrib = contrib
        if with_fidget.active_fidget is None:
            cleared = True
            break
        if first_delta is None:
            first_delta = delta
        fade_deltas.append(delta)
        last_active_contrib = max(abs(v) for v in contrib.values())

    assert cleared, "interrupted fidget never faded out"
    assert first_delta is not None
    assert first_delta < 0.1, (
        f"{fidget_name} interrupted by {trigger}: frame-1 delta {first_delta:.4f} deg"
    )
    assert len(fade_deltas) <= max_fade_ticks
    assert max(fade_deltas) < 0.35, (
        f"{fidget_name} interrupted by {trigger}: max fade step {max(fade_deltas):.4f} deg"
    )
    assert last_active_contrib < 0.1, (
        f"{fidget_name} interrupted by {trigger}: fade ended at {last_active_contrib:.4f}"
    )


def test_look_away_fidget_and_glance_away_never_overlap() -> None:
    mixer = MotionMixer(
        seed=88,
        idle_enabled=True,
        fidget_enabled=True,
        fidget_min_interval=1.0,
        fidget_max_interval=2.0,
        gaze_blink_probability=0.0,
    )
    dt = 1.0 / 60.0
    for _ in range(60 * 120):
        f = mixer.tick(dt=dt)
        _assert_bounds(f)
        assert not (mixer.active_fidget == "look_away" and mixer._gaze_is_glance_away)


def test_constructor_validation_and_face_params_with_both_profiles() -> None:
    with pytest.raises(ValueError, match="double_blink_probability"):
        MotionMixer(double_blink_probability=1.2)
    with pytest.raises(ValueError, match="gaze_blink_probability"):
        MotionMixer(gaze_blink_probability=-0.1)
    with pytest.raises(ValueError, match="speech_head_motion"):
        MotionMixer(speech_head_motion=-0.5)
    with pytest.raises(ValueError, match="speech_head_motion"):
        MotionMixer(speech_head_motion=3.5)
    with pytest.raises(ValueError, match="fidget interval"):
        MotionMixer(fidget_min_interval=10.0, fidget_max_interval=5.0)
    with pytest.raises(ValueError, match="fidget interval"):
        MotionMixer(fidget_min_interval=float("nan"), fidget_max_interval=5.0)
    with pytest.raises(ValueError, match="fidget interval"):
        MotionMixer(fidget_min_interval=1.0, fidget_max_interval=float("inf"))
    with pytest.raises(ValueError, match="fidget interval"):
        MotionMixer(fidget_min_interval=float("inf"), fidget_max_interval=float("inf"))

    ios = VTSProfileAdapter("ios")
    vb = VTSProfileAdapter("vbridger")
    mixer = MotionMixer(
        seed=99,
        idle_enabled=True,
        fidget_min_interval=1.0,
        fidget_max_interval=2.0,
    )
    mixer.set_face_params(eye_open_idle=0.58, mouth_open_scale=1.35)
    mixer.set_emotion(EmotionName.HAPPY, intensity=0.9, duration=3.0)
    min_eye = 1.0
    for i in range(60 * 10):
        mixer.set_lipsync_level(0.6 if (i // 12) % 2 == 0 else 0.05)
        raw = mixer.tick(dt=1.0 / 60.0)
        _assert_bounds(raw)
        min_eye = min(min_eye, raw["EyeOpenLeft"])
        for adapter in (ios, vb):
            translated = adapter.translate_frame(
                raw,
                lip_level=min(1.0, mixer.lipsync_level * mixer.mouth_open_scale),
                emotion=mixer.active_emotion,
                emotion_intensity=mixer.emotion_intensity,
                elapsed_t=mixer.current_time,
                speech_mouth_duck=mixer.speech_mouth_duck,
            )
            _assert_bounds(translated)
    assert min_eye < 0.05


def test_dt_edge_cases_and_non_finite_safety() -> None:
    mixer = MotionMixer(idle_enabled=True, seed=3)
    mixer.set_lipsync_level(0.9)
    for dt_val in (0.0, 0.2, 100.0, float("nan"), float("inf"), -5.0):
        frame = mixer.tick(dt=dt_val)
        _assert_bounds(frame)

    t0 = time.perf_counter()
    frame_huge = mixer.tick(dt=1000.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _assert_bounds(frame_huge)
    assert elapsed_ms < 2.0, f"tick(1000.0) took too long: {elapsed_ms:.2f} ms"

    # Extreme *finite* dt is clamped per tick (10 s = the legacy max single-step jump used by
    # existing tests) so `_time` can never overflow to inf.
    extreme = MotionMixer(idle_enabled=True, seed=3)
    extreme.set_lipsync_level(0.9)
    _assert_bounds(extreme.tick(dt=1.7e308))
    assert math.isfinite(extreme.current_time)
    assert extreme.current_time == pytest.approx(10.0, abs=1e-9)

    repeated = MotionMixer(idle_enabled=True, seed=3)
    repeated.set_lipsync_level(0.9)
    for _ in range(2):
        _assert_bounds(repeated.tick(dt=1e308))
    assert math.isfinite(repeated.current_time)
    assert repeated.current_time == pytest.approx(20.0, abs=1e-9)
    for _ in range(120):
        _assert_bounds(repeated.tick(dt=1.0 / 60.0))

    # Non-finite `now` timestamps are sanitized cleanly as well.
    m_now = MotionMixer(idle_enabled=True, seed=3)
    for now_val in (1.0, float("nan"), float("inf"), 1.05):
        _assert_bounds(m_now.tick(now=now_val))

    # Huge finite `now=` deltas are clamped the same way and stay finite.
    m_now_extreme = MotionMixer(idle_enabled=True, seed=3)
    _assert_bounds(m_now_extreme.tick(now=1.7e308))
    _assert_bounds(m_now_extreme.tick(now=1.75e308))
    assert math.isfinite(m_now_extreme.current_time)
    assert m_now_extreme.current_time == pytest.approx(10.0, abs=1e-9)


async def test_mock_server_smoke_ios_and_vbridger(tmp_path: Path) -> None:
    for profile in ("ios", "vbridger"):
        async with MockVTSServer(preseeded_custom_params=[]) as server, VTSClient(
            host=server.host,
            port=server.port,
            token_path=tmp_path / f"{profile}.token",
            auto_reconnect=False,
        ) as client:
            controller = VTSController(
                client=client,
                fps=60.0,
                tracking_profile=profile,
                mixer=MotionMixer(seed=42, idle_enabled=False),
            )
            await controller.set_lipsync_level(0.85)
            async with controller:
                deadline = time.monotonic() + 1.0
                while len(server.inject_frames) < 10 and time.monotonic() < deadline:
                    await asyncio.sleep(0.02)
            assert len(server.inject_frames) >= 10
            for injected in server.inject_frames:
                _assert_bounds(injected.values)
            peak_y = max(abs(f.values["FaceAngleY"]) for f in server.inject_frames)
            peak_z = max(abs(f.values["FaceAngleZ"]) for f in server.inject_frames)
            assert peak_y > 0.05 or peak_z > 0.05
            last = server.inject_frames[-1].values
            assert "EyeLeftX" in last and "EyeOpenLeft" in last
            assert DEFAULT_BASE_VALUES["MouthOpen"] <= last["MouthOpen"] <= 1.0
