"""Deterministic multi-size ICO generator for the OpenVTS-Live desktop brand.

Renders a clean vector-style squircle icon (gradient tile + speech bubble with
three audio bars + a live badge) using pure Python signed-distance math and
supersampled anti-aliasing. No third-party imaging libraries are required.

Output frames are 32-bit RGBA PNG images embedded in a standard Windows ICO
container at 16 / 24 / 32 / 48 / 64 / 128 / 256 px. The output is bit-for-bit
deterministic for a given size list.
"""

from __future__ import annotations

import argparse
import math
import struct
import zlib
from collections.abc import Sequence
from pathlib import Path

DEFAULT_SIZES: tuple[int, ...] = (16, 24, 32, 48, 64, 128, 256)
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = REPO_ROOT / "build" / "windows" / "openvts-live.ico"

Color = tuple[float, float, float]
Rgba = tuple[float, float, float, float]

_WHITE: Color = (255.0, 255.0, 255.0)
_BRAND_BLUE: Color = (10.0, 95.0, 224.0)
_LIVE_CORAL: Color = (255.0, 90.0, 95.0)
_GRADIENT_START: Color = (10.0, 100.0, 232.0)
_GRADIENT_END: Color = (17.0, 181.0, 228.0)


def _mix(bg: Color, fg: Color, alpha: float) -> Color:
    clamped = max(0.0, min(1.0, alpha))
    return (
        bg[0] + (fg[0] - bg[0]) * clamped,
        bg[1] + (fg[1] - bg[1]) * clamped,
        bg[2] + (fg[2] - bg[2]) * clamped,
    )


def _sd_round_box(
    x: float,
    y: float,
    cx: float,
    cy: float,
    hw: float,
    hh: float,
    r: float,
) -> float:
    qx = abs(x - cx) - (hw - r)
    qy = abs(y - cy) - (hh - r)
    outside = math.hypot(max(qx, 0.0), max(qy, 0.0))
    inside = min(max(qx, qy), 0.0)
    return outside + inside - r


def _inside_round_box(
    x: float,
    y: float,
    cx: float,
    cy: float,
    hw: float,
    hh: float,
    r: float,
) -> bool:
    return _sd_round_box(x, y, cx, cy, hw, hh, r) <= 0.0


def _inside_triangle(
    x: float,
    y: float,
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
) -> bool:
    def _sign(ax: float, ay: float, bx: float, by: float, px: float, py: float) -> float:
        return (px - bx) * (ay - by) - (ax - bx) * (py - by)

    d1 = _sign(x, y, p0[0], p0[1], p1[0], p1[1])
    d2 = _sign(x, y, p1[0], p1[1], p2[0], p2[1])
    d3 = _sign(x, y, p2[0], p2[1], p0[0], p0[1])
    has_neg = d1 < 0.0 or d2 < 0.0 or d3 < 0.0
    has_pos = d1 > 0.0 or d2 > 0.0 or d3 > 0.0
    return not (has_neg and has_pos)


def _sample_pixel(x: float, y: float) -> Rgba:
    """Evaluate one normalized point in [0, 1]^2 and return straight RGBA in [0, 1]."""
    if not _inside_round_box(x, y, 0.5, 0.5, 0.46, 0.46, 0.2):
        return (0.0, 0.0, 0.0, 0.0)

    # Diagonal gradient tile with a soft top sheen.
    blend = max(0.0, min(1.0, (x * 0.55 + y * 0.45)))
    color: Color = _mix(_GRADIENT_START, _GRADIENT_END, blend)
    if y < 0.35:
        color = _mix(color, _WHITE, (0.35 - y) * 0.18)

    # Soft drop shadow under the speech bubble.
    if _inside_round_box(x, y, 0.47, 0.47, 0.31, 0.24, 0.11) or _inside_triangle(
        x, y, (0.27, 0.63), (0.29, 0.82), (0.44, 0.65)
    ):
        color = _mix(color, (5.0, 35.0, 90.0), 0.22)

    # White speech bubble + tail.
    if _inside_round_box(x, y, 0.47, 0.44, 0.31, 0.24, 0.11) or _inside_triangle(
        x, y, (0.27, 0.60), (0.29, 0.79), (0.44, 0.62)
    ):
        color = _mix(color, _WHITE, 0.98)

    # Three rounded audio bars.
    bar_specs = ((0.375, 0.062), (0.47, 0.125), (0.565, 0.082))
    for bar_x, half_height in bar_specs:
        if _inside_round_box(x, y, bar_x, 0.44, 0.035, half_height, 0.035):
            color = _mix(color, _BRAND_BLUE, 0.98)

    # Live indicator badge on the top-right corner of the bubble.
    distance = math.hypot(x - 0.79, y - 0.16)
    if distance <= 0.088:
        color = _mix(color, _WHITE, 1.0)
        if distance <= 0.058:
            color = _mix(color, _LIVE_CORAL, 1.0)

    return (color[0], color[1], color[2], 1.0)


def render_rgba(size: int) -> bytes:
    """Render one square RGBA frame of the icon at the requested pixel size."""
    if size < 1 or size > 256:
        raise ValueError(f"Unsupported icon size: {size}")
    supersample = 3 if size <= 128 else 2
    sample_count = supersample * supersample
    out = bytearray(size * size * 4)
    index = 0
    for py in range(size):
        for px in range(size):
            acc_r = 0.0
            acc_g = 0.0
            acc_b = 0.0
            acc_a = 0.0
            for sy in range(supersample):
                for sx in range(supersample):
                    nx = (px + (sx + 0.5) / supersample) / size
                    ny = (py + (sy + 0.5) / supersample) / size
                    red, green, blue, alpha = _sample_pixel(nx, ny)
                    if alpha <= 0.0:
                        continue
                    acc_r += red * alpha
                    acc_g += green * alpha
                    acc_b += blue * alpha
                    acc_a += alpha
            if acc_a <= 0.0:
                out[index] = 0
                out[index + 1] = 0
                out[index + 2] = 0
                out[index + 3] = 0
            else:
                out[index] = int(round(acc_r / acc_a))
                out[index + 1] = int(round(acc_g / acc_a))
                out[index + 2] = int(round(acc_b / acc_a))
                out[index + 3] = int(round(255.0 * acc_a / sample_count))
            index += 4
    return bytes(out)


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def encode_png(size: int, rgba: bytes) -> bytes:
    """Encode raw RGBA bytes into a deterministic PNG (8-bit RGBA, filter 0)."""
    if len(rgba) != size * size * 4:
        raise ValueError("RGBA buffer size does not match the requested dimensions")
    stride = size * 4
    raw = bytearray()
    for row in range(size):
        raw.append(0)
        raw.extend(rgba[row * stride : (row + 1) * stride])
    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + _png_chunk(b"IEND", b"")
    )


def build_ico_bytes(sizes: Sequence[int] = DEFAULT_SIZES) -> bytes:
    """Build a complete ICO container with PNG-encoded frames for each requested size."""
    normalized = tuple(int(size) for size in sizes)
    if not normalized:
        raise ValueError("At least one icon size is required")
    for size in normalized:
        if size < 1 or size > 256:
            raise ValueError(f"ICO frame size must be within 1..256, got {size}")
    frames = [(size, encode_png(size, render_rgba(size))) for size in normalized]
    header = struct.pack("<HHH", 0, 1, len(frames))
    offset = 6 + 16 * len(frames)
    entries: list[bytes] = []
    for size, png in frames:
        width_byte = size if size < 256 else 0
        height_byte = size if size < 256 else 0
        entries.append(
            struct.pack(
                "<BBBBHHII",
                width_byte,
                height_byte,
                0,
                0,
                1,
                32,
                len(png),
                offset,
            )
        )
        offset += len(png)
    return header + b"".join(entries) + b"".join(png for _, png in frames)


def write_ico(path: str | Path, sizes: Sequence[int] = DEFAULT_SIZES) -> Path:
    for size in sizes:
        if int(size) < 1 or int(size) > 256:
            raise ValueError(f"ICO frame size must be within 1..256, got {size}")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = build_ico_bytes(sizes)
    target.write_bytes(data)
    return target


def _parse_sizes(raw: str) -> tuple[int, ...]:
    sizes: list[int] = []
    for part in str(raw).split(","):
        text = part.strip().lower()
        if not text:
            continue
        if text.endswith("px"):
            text = text[:-2]
        sizes.append(int(text))
    return tuple(sizes)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the deterministic OpenVTS-Live multi-size ICO icon"
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Destination .ico path (default: build/windows/openvts-live.ico)",
    )
    parser.add_argument(
        "--sizes",
        default=",".join(str(size) for size in DEFAULT_SIZES),
        help="Comma-separated icon sizes in pixels",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    sizes = _parse_sizes(args.sizes)
    target = write_ico(args.output, sizes)
    print(f"Wrote {target} ({target.stat().st_size} bytes, sizes={list(sizes)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

