"""Polished 2D vector anime VTuber avatar mirror driven by VTS parameter frames."""

from __future__ import annotations

import math
import time
from collections.abc import Callable

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import QWidget

DEFAULT_FRAME: dict[str, float] = {
    "FaceAngleX": 0.0,
    "FaceAngleY": 0.0,
    "FaceAngleZ": 0.0,
    "FacePositionX": 0.0,
    "FacePositionY": 0.0,
    "BodyAngleX": 0.0,
    "BodyAngleY": 0.0,
    "BodyAngleZ": 0.0,
    "EyeOpenLeft": 0.70,
    "EyeOpenRight": 0.70,
    "MouthSmile": 0.25,
    "MouthOpen": 0.0,
}

# Soft cel-shaded anime palette (slate-periwinkle hair, warm porcelain skin, jewel-blue eyes).
_HAIR_LINE = QColor("#2f3e6e")
_HAIR_DARK = QColor("#36487d")
_HAIR_MID = QColor("#546fb4")
_HAIR_LIGHT = QColor("#8aa2e6")
_SKIN_LINE = QColor("#cf9687")
_SKIN_TOP = QColor("#fff8f3")
_SKIN_BOT = QColor("#fbe5d8")
_SKIN_SHADOW = QColor(214, 152, 138, 125)
_EYE_LASH = QColor("#282c4f")
_BROW_COLOR = QColor("#43558a")
_MOUTH_LINE = QColor("#b96774")


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _pen(color: QColor, width: float) -> QPen:
    return QPen(
        color,
        width,
        Qt.PenStyle.SolidLine,
        Qt.PenCapStyle.RoundCap,
        Qt.PenJoinStyle.RoundJoin,
    )


def _four_point_star(center: QPointF, outer_r: float, inner_r: float) -> QPainterPath:
    path = QPainterPath()
    for i in range(8):
        angle = i * math.pi / 4.0 - math.pi / 2.0
        radius = outer_r if i % 2 == 0 else inner_r
        pt = QPointF(
            center.x() + math.cos(angle) * radius,
            center.y() + math.sin(angle) * radius,
        )
        if i == 0:
            path.moveTo(pt)
        else:
            path.lineTo(pt)
    path.closeSubpath()
    return path


PREVIEW_OFFLINE_BADGE_TEXT = "仅预览 · 未连接 VTube Studio"


class AvatarMirrorWidget(QWidget):
    """Smooth 60Hz QPainter 2D anime bust preview synced to VTS parameter dicts."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        frame_provider: Callable[[], dict[str, float] | None] | None = None,
        idle_demo: bool = True,
    ) -> None:
        super().__init__(parent)
        self.setMinimumSize(240, 260)
        self._frame_provider = frame_provider
        self._idle_demo = idle_demo
        self._vts_connected = False
        self._external_frame_active = False
        self._target: dict[str, float] = dict(DEFAULT_FRAME)
        self._current: dict[str, float] = dict(DEFAULT_FRAME)
        self._start_time = time.monotonic()
        self._demo_action: str | None = None
        self._demo_until = 0.0

        self._timer = QTimer(self)
        self._timer.setInterval(16)  # ~60Hz
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

    def set_vts_connected(self, connected: bool) -> None:
        """Toggle the offline preview overlay badge based on VTS connection state."""
        state = bool(connected)
        if self._vts_connected != state:
            self._vts_connected = state
            self.update()

    def is_vts_connected(self) -> bool:
        """Return whether VTube Studio is currently reported as connected."""
        return self._vts_connected

    def set_frame(self, frame: dict[str, float]) -> None:
        """Apply an external parameter frame (e.g. from ``VTSController.get_current_frame``)."""
        self._external_frame_active = True
        for key in DEFAULT_FRAME:
            if key in frame:
                self._target[key] = float(frame[key])
        self._clamp_targets()
        self.update()

    def current_frame(self) -> dict[str, float]:
        """Return the current smoothed parameter dictionary."""
        return dict(self._current)

    def clear_external_frame(self) -> None:
        """Resume gentle idle animation after external frames stop."""
        self._external_frame_active = False

    def set_frame_provider(self, provider: Callable[[], dict[str, float] | None] | None) -> None:
        self._frame_provider = provider

    def trigger_demo(self, action: str, duration_seconds: float = 1.6) -> None:
        """Trigger a short visual check animation (smile/sway_lr/bounce_ud/mouth)."""
        self._demo_action = action
        self._demo_until = time.monotonic() + max(0.3, duration_seconds)
        self._external_frame_active = False
        self.update()

    def _clamp_targets(self) -> None:
        self._target["FaceAngleX"] = _clamp(self._target["FaceAngleX"], -30.0, 30.0)
        self._target["FaceAngleY"] = _clamp(self._target["FaceAngleY"], -30.0, 30.0)
        self._target["FaceAngleZ"] = _clamp(self._target["FaceAngleZ"], -30.0, 30.0)
        self._target["FacePositionX"] = _clamp(self._target["FacePositionX"], -10.0, 10.0)
        self._target["FacePositionY"] = _clamp(self._target["FacePositionY"], -10.0, 10.0)
        self._target["BodyAngleX"] = _clamp(self._target["BodyAngleX"], -30.0, 30.0)
        self._target["BodyAngleY"] = _clamp(self._target["BodyAngleY"], -30.0, 30.0)
        self._target["BodyAngleZ"] = _clamp(self._target["BodyAngleZ"], -30.0, 30.0)
        self._target["EyeOpenLeft"] = _clamp(self._target["EyeOpenLeft"], 0.0, 1.0)
        self._target["EyeOpenRight"] = _clamp(self._target["EyeOpenRight"], 0.0, 1.0)
        self._target["MouthSmile"] = _clamp(self._target["MouthSmile"], 0.0, 1.0)
        self._target["MouthOpen"] = _clamp(self._target["MouthOpen"], 0.0, 1.0)

    def _on_tick(self) -> None:
        now = time.monotonic()
        elapsed = now - self._start_time

        if self._frame_provider is not None:
            provided = self._frame_provider()
            if provided is not None:
                self._external_frame_active = True
                for key in DEFAULT_FRAME:
                    if key in provided:
                        self._target[key] = float(provided[key])
                self._clamp_targets()

        if self._demo_action is not None and now < self._demo_until:
            self._apply_demo_frame(self._demo_action, elapsed)
        elif self._demo_action is not None:
            self._demo_action = None
            if not self._external_frame_active:
                self._target = dict(DEFAULT_FRAME)
        elif not self._external_frame_active and self._idle_demo:
            blink_phase = elapsed % 4.0
            blink = 0.05 if 3.74 < blink_phase < 3.88 else 1.0
            self._target["FaceAngleX"] = math.sin(elapsed * 0.72) * 5.0
            self._target["FaceAngleY"] = math.sin(elapsed * 0.56) * 2.5
            self._target["FaceAngleZ"] = math.sin(elapsed * 0.48) * 4.5
            self._target["FacePositionX"] = math.sin(elapsed * 0.48) * 0.8
            self._target["FacePositionY"] = math.sin(elapsed * 1.35) * 1.2
            self._target["BodyAngleX"] = math.sin(elapsed * 0.42 + 0.3) * 3.0
            self._target["BodyAngleY"] = math.sin(elapsed * 0.56 - 0.5) * 1.8
            self._target["BodyAngleZ"] = math.sin(elapsed * 0.48 - 0.25) * 2.8
            self._target["EyeOpenLeft"] = blink
            self._target["EyeOpenRight"] = blink
            self._target["MouthSmile"] = 0.30
            self._target["MouthOpen"] = 0.0

        alpha = 0.28
        for key in DEFAULT_FRAME:
            self._current[key] += (self._target[key] - self._current[key]) * alpha
        self.update()

    def _apply_demo_frame(self, action: str, elapsed: float) -> None:
        self._target = dict(DEFAULT_FRAME)
        if action == "smile":
            self._target["MouthSmile"] = 1.0
            self._target["EyeOpenLeft"] = 0.5
            self._target["EyeOpenRight"] = 0.5
            self._target["FaceAngleZ"] = math.sin(elapsed * 3.0) * 8.0
            self._target["BodyAngleZ"] = math.sin(elapsed * 3.0) * 4.5
        elif action == "tilt_head":
            self._target["FaceAngleZ"] = 16.0
            self._target["FaceAngleX"] = -5.0
            self._target["FaceAngleY"] = 3.5
            self._target["BodyAngleZ"] = 7.5
            self._target["BodyAngleX"] = -6.0
            self._target["MouthSmile"] = 0.55
        elif action == "sway_lr":
            wave = math.sin(elapsed * 5.2)
            self._target["FaceAngleX"] = wave * 18.0
            self._target["FaceAngleZ"] = wave * 14.0
            self._target["FacePositionX"] = wave * 2.2
            self._target["BodyAngleX"] = wave * 12.0
            self._target["BodyAngleZ"] = wave * 9.5
        elif action == "bounce_ud":
            wave = math.sin(elapsed * 9.5)
            self._target["FacePositionY"] = wave * 6.5
            self._target["BodyAngleY"] = wave * 6.0
            self._target["MouthSmile"] = 0.65
        elif action == "mouth":
            self._target["MouthOpen"] = 0.15 + abs(math.sin(elapsed * 11.0)) * 0.85
            self._target["MouthSmile"] = 0.58

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        rect = QRectF(self.rect()).adjusted(1.0, 1.0, -1.0, -1.0)
        clip = QPainterPath()
        clip.addRoundedRect(rect, 14.0, 14.0)
        painter.save()
        painter.setClipPath(clip)

        w = rect.width()
        h = rect.height()
        s = min(w / 245.0, h / 260.0)
        cx = rect.center().x()
        # Center the bust warmly inside the frame with comfortable top headroom for the ahoge.
        cy = rect.top() + h * 0.51
        elapsed = time.monotonic() - self._start_time

        angle_x = _clamp(self._current["FaceAngleX"], -30.0, 30.0)
        angle_y = _clamp(self._current["FaceAngleY"], -30.0, 30.0)
        angle_z = _clamp(self._current["FaceAngleZ"], -30.0, 30.0)
        pos_x = _clamp(self._current.get("FacePositionX", 0.0), -10.0, 10.0)
        pos_y = _clamp(self._current["FacePositionY"], -10.0, 10.0)
        body_x = _clamp(self._current.get("BodyAngleX", 0.0), -30.0, 30.0)
        body_y = _clamp(self._current.get("BodyAngleY", 0.0), -30.0, 30.0)
        body_z = _clamp(self._current.get("BodyAngleZ", 0.0), -30.0, 30.0)
        eye_l = _clamp(self._current["EyeOpenLeft"], 0.0, 1.0)
        eye_r = _clamp(self._current["EyeOpenRight"], 0.0, 1.0)
        smile = _clamp(self._current["MouthSmile"], 0.0, 1.0)
        mouth_open = _clamp(self._current["MouthOpen"], 0.0, 1.0)

        # Couple torso twist/lean smoothly with head translation for natural Live2D posture.
        body_dx = (pos_x * 1.4 + body_x * 0.45) * s
        body_dy = (-pos_y * 0.85 - body_y * 0.42) * s
        body_rot = body_z * 0.55 + angle_z * 0.10
        body_scale_x = 1.0 - abs(body_x) * 0.0045
        body_front_shift = body_x * 0.38 * s

        head_dx = body_dx + (angle_x * 0.48 + pos_x * 0.8) * s
        head_dy = body_dy + (-pos_y * 1.25 - angle_y * 0.25) * s
        head_rot = angle_z + body_z * 0.22
        feat_dx = angle_x * 0.32 * s
        feat_dy = -angle_y * 0.22 * s

        self._draw_backdrop(painter, rect, cx, cy, s, elapsed)

        # Flowing back hair (lags slightly behind head & body for parallax depth)
        painter.save()
        painter.translate(cx + head_dx * 0.62, cy + head_dy * 0.72)
        painter.rotate(head_rot * 0.65)
        self._draw_back_hair(painter, s, angle_x + body_x * 0.4)
        painter.restore()

        # Neck, shoulders & VTuber sailor-cardigan outfit with real BodyAngle twist/lean
        painter.save()
        painter.translate(cx + body_dx, cy + 88.0 * s + body_dy)
        painter.rotate(body_rot)
        painter.scale(body_scale_x, 1.0)
        self._draw_bust(painter, s, head_dx - body_dx, head_rot, body_front_shift)
        painter.restore()

        # Head group (ears -> face -> eyes -> nose/mouth -> hair -> translucent brows -> pin)
        painter.save()
        painter.translate(cx + head_dx, cy + head_dy)
        painter.rotate(head_rot)
        self._draw_ears(painter, s, feat_dx)
        self._draw_face(painter, s, feat_dx, feat_dy, smile)
        self._draw_eyes(painter, s, feat_dx, feat_dy, eye_l, eye_r, smile)
        self._draw_nose_and_mouth(painter, s, feat_dx, feat_dy, smile, mouth_open)
        self._draw_front_hair(painter, s, feat_dx, head_rot, pos_y, elapsed)
        self._draw_brows(painter, s, feat_dx, feat_dy, smile, mouth_open)
        painter.restore()

        if not self._vts_connected:
            self._draw_offline_overlay(painter, rect)

        painter.restore()

        # Crisp outer glass border
        painter.setPen(QPen(QColor("#d8e2f0"), 1.2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(rect, 14.0, 14.0)

    def _draw_offline_overlay(self, painter: QPainter, rect: QRectF) -> None:
        """Render a crisp semi-transparent bottom pill when VTube Studio is disconnected."""
        painter.save()
        font = QFont(self.font())
        font.setPointSizeF(9.0)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)

        metrics = QFontMetricsF(font)
        text = PREVIEW_OFFLINE_BADGE_TEXT
        pad_x = 12.0
        pad_y = 5.0
        text_w = metrics.horizontalAdvance(text)
        text_h = metrics.height()
        pill_w = min(rect.width() - 20.0, text_w + pad_x * 2.0)
        pill_h = text_h + pad_y * 2.0
        pill_x = rect.center().x() - pill_w / 2.0
        pill_y = rect.bottom() - pill_h - 10.0
        pill_rect = QRectF(pill_x, pill_y, pill_w, pill_h)

        painter.setPen(QPen(QColor(255, 255, 255, 70), 1.0))
        painter.setBrush(QColor(15, 23, 42, 168))
        painter.drawRoundedRect(pill_rect, pill_h / 2.0, pill_h / 2.0)

        painter.setPen(QColor(248, 250, 252, 240))
        painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()

    def _draw_backdrop(
        self,
        painter: QPainter,
        rect: QRectF,
        cx: float,
        cy: float,
        s: float,
        elapsed: float,
    ) -> None:
        bg = QLinearGradient(0, rect.top(), 0, rect.bottom())
        bg.setColorAt(0.0, QColor("#e8f0ff"))
        bg.setColorAt(0.55, QColor("#f2eeff"))
        bg.setColorAt(1.0, QColor("#fdeef6"))
        painter.fillRect(rect, bg)

        halo = QRadialGradient(QPointF(cx, cy - 8.0 * s), 135.0 * s)
        halo.setColorAt(0.0, QColor(255, 255, 255, 215))
        halo.setColorAt(0.55, QColor(229, 236, 255, 110))
        halo.setColorAt(1.0, QColor(255, 255, 255, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(halo)
        painter.drawEllipse(QPointF(cx, cy - 8.0 * s), 135.0 * s, 135.0 * s)

        bokeh = (
            (-92.0, -90.0, 18.0, QColor(255, 255, 255, 125)),
            (94.0, -68.0, 12.0, QColor(219, 234, 254, 150)),
            (-104.0, 26.0, 10.0, QColor(252, 231, 243, 165)),
            (102.0, 48.0, 15.0, QColor(255, 255, 255, 115)),
        )
        for bx, by, br, color in bokeh:
            drift = math.sin(elapsed * 0.9 + bx) * 3.0 * s
            painter.setBrush(color)
            painter.drawEllipse(QPointF(cx + bx * s, cy + by * s + drift), br * s, br * s)

        stars = (
            (-78.0, -62.0, 7.2, 2.2, QColor(255, 255, 255, 225)),
            (84.0, -94.0, 8.5, 2.5, QColor(253, 224, 71, 210)),
            (96.0, 4.0, 5.8, 1.8, QColor(196, 181, 253, 215)),
        )
        for sx, sy, outer_r, inner_r, color in stars:
            pulse = 1.0 + 0.14 * math.sin(elapsed * 1.8 + sx)
            painter.setBrush(color)
            painter.drawPath(
                _four_point_star(
                    QPointF(cx + sx * s, cy + sy * s),
                    outer_r * s * pulse,
                    inner_r * s * pulse,
                )
            )

    def _draw_back_hair(self, painter: QPainter, s: float, angle_x: float) -> None:
        sway = -angle_x * 0.28 * s
        path = QPainterPath()
        path.moveTo(0.0, -86.0 * s)
        path.cubicTo(-64.0 * s, -86.0 * s, -88.0 * s, -34.0 * s, -80.0 * s + sway * 0.25, 28.0 * s)
        path.cubicTo(
            -74.0 * s + sway * 0.65, 76.0 * s,
            -90.0 * s + sway, 122.0 * s,
            -102.0 * s + sway * 1.1, 148.0 * s,
        )
        path.lineTo(102.0 * s + sway * 1.1, 148.0 * s)
        path.cubicTo(
            90.0 * s + sway, 122.0 * s,
            74.0 * s + sway * 0.65, 76.0 * s,
            80.0 * s + sway * 0.25, 28.0 * s,
        )
        path.cubicTo(88.0 * s, -34.0 * s, 64.0 * s, -86.0 * s, 0.0, -86.0 * s)
        path.closeSubpath()

        grad = QLinearGradient(0, -88.0 * s, 0, 148.0 * s)
        grad.setColorAt(0.0, _HAIR_MID)
        grad.setColorAt(0.45, _HAIR_DARK)
        grad.setColorAt(0.85, QColor("#3e4f8c"))
        grad.setColorAt(1.0, QColor("#677ec9"))
        painter.setPen(_pen(_HAIR_LINE, 1.7 * s))
        painter.setBrush(grad)
        painter.drawPath(path)

        inner = QPainterPath()
        inner.moveTo(-64.0 * s, 26.0 * s)
        inner.cubicTo(-58.0 * s, 86.0 * s, -44.0 * s, 118.0 * s, 0.0, 124.0 * s)
        inner.cubicTo(44.0 * s, 118.0 * s, 58.0 * s, 86.0 * s, 64.0 * s, 26.0 * s)
        inner.closeSubpath()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(33, 42, 78, 92))
        painter.drawPath(inner)

        painter.setPen(_pen(QColor(184, 200, 247, 75), 2.4 * s))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for side in (-1.0, 1.0):
            shine = QPainterPath()
            shine.moveTo(side * 65.0 * s, -18.0 * s)
            shine.cubicTo(
                side * 71.0 * s, 22.0 * s,
                side * 68.0 * s + sway * 0.4, 58.0 * s,
                side * 80.0 * s + sway * 0.8, 102.0 * s,
            )
            painter.drawPath(shine)

    def _draw_bust(
        self,
        painter: QPainter,
        s: float,
        head_dx: float,
        angle_z: float,
        front_shift: float = 0.0,
    ) -> None:
        neck = QPainterPath()
        neck.moveTo(-14.5 * s + head_dx * 0.25, -42.0 * s)
        neck.lineTo(-15.5 * s + front_shift * 0.3, -6.0 * s)
        neck.quadTo(front_shift * 0.3, 10.0 * s, 15.5 * s + front_shift * 0.3, -6.0 * s)
        neck.lineTo(14.5 * s + head_dx * 0.25, -42.0 * s)
        neck.closeSubpath()

        neck_grad = QLinearGradient(0, -40.0 * s, 0, 2.0 * s)
        neck_grad.setColorAt(0.0, QColor("#e6b6a5"))
        neck_grad.setColorAt(0.45, _SKIN_BOT)
        neck_grad.setColorAt(1.0, _SKIN_TOP)
        painter.setPen(_pen(_SKIN_LINE, 1.4 * s))
        painter.setBrush(neck_grad)
        painter.drawPath(neck)

        shadow = QPainterPath()
        shadow.moveTo(-14.0 * s + head_dx * 0.22, -34.0 * s)
        shadow.quadTo(0.0 + head_dx * 0.22, -17.0 * s, 14.0 * s + head_dx * 0.22, -34.0 * s)
        shadow.closeSubpath()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_SKIN_SHADOW)
        painter.drawPath(shadow)

        body = QPainterPath()
        body.moveTo(-78.0 * s, 72.0 * s)
        body.cubicTo(
            -76.0 * s, 14.0 * s,
            -52.0 * s, -12.0 * s,
            -16.0 * s + front_shift * 0.3, -16.0 * s,
        )
        body.quadTo(front_shift * 0.3, -4.0 * s, 16.0 * s + front_shift * 0.3, -16.0 * s)
        body.cubicTo(52.0 * s, -12.0 * s, 76.0 * s, 14.0 * s, 78.0 * s, 72.0 * s)
        body.closeSubpath()

        blouse_grad = QLinearGradient(0, -16.0 * s, 0, 72.0 * s)
        blouse_grad.setColorAt(0.0, QColor("#ffffff"))
        blouse_grad.setColorAt(1.0, QColor("#eef2ff"))
        painter.setPen(_pen(_HAIR_LINE, 1.6 * s))
        painter.setBrush(blouse_grad)
        painter.drawPath(body)

        cardigan_grad = QLinearGradient(0, -10.0 * s, 0, 72.0 * s)
        cardigan_grad.setColorAt(0.0, QColor("#c7d6fa"))
        cardigan_grad.setColorAt(1.0, QColor("#9cb3eb"))
        for side in (-1.0, 1.0):
            panel = QPainterPath()
            panel.moveTo(side * 34.0 * s + front_shift * 0.55, -12.0 * s)
            panel.cubicTo(
                side * 60.0 * s + front_shift * 0.3, -4.0 * s,
                side * 74.0 * s, 22.0 * s,
                side * 78.0 * s, 72.0 * s,
            )
            panel.lineTo(side * 42.0 * s + front_shift * 0.85, 72.0 * s)
            panel.cubicTo(
                side * 42.0 * s + front_shift * 0.78, 32.0 * s,
                side * 38.0 * s + front_shift * 0.65, 8.0 * s,
                side * 26.0 * s + front_shift * 0.55, -10.0 * s,
            )
            panel.closeSubpath()
            painter.setPen(_pen(_HAIR_LINE, 1.4 * s))
            painter.setBrush(cardigan_grad)
            painter.drawPath(panel)

        # Shift collar & ribbon laterally with body_x for authentic torso turn illusion
        painter.save()
        painter.translate(front_shift, 0.0)

        collar = QPainterPath()
        collar.moveTo(-17.0 * s, -16.0 * s)
        collar.lineTo(-42.0 * s, -2.0 * s)
        collar.quadTo(-24.0 * s, 20.0 * s, 0.0, 18.0 * s)
        collar.quadTo(24.0 * s, 20.0 * s, 42.0 * s, -2.0 * s)
        collar.lineTo(17.0 * s, -16.0 * s)
        collar.quadTo(0.0, 10.0 * s, -17.0 * s, -16.0 * s)
        collar.closeSubpath()
        collar_grad = QLinearGradient(0, -16.0 * s, 0, 20.0 * s)
        collar_grad.setColorAt(0.0, QColor("#4f68ab"))
        collar_grad.setColorAt(1.0, QColor("#394d88"))
        painter.setPen(_pen(_HAIR_LINE, 1.5 * s))
        painter.setBrush(collar_grad)
        painter.drawPath(collar)

        trim = QPainterPath()
        trim.moveTo(-36.0 * s, -1.0 * s)
        trim.quadTo(-20.0 * s, 15.0 * s, 0.0, 13.0 * s)
        trim.quadTo(20.0 * s, 15.0 * s, 36.0 * s, -1.0 * s)
        painter.setPen(_pen(QColor(255, 255, 255, 230), 2.1 * s))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(trim)

        tail_sway = -angle_z * 0.35 * s
        painter.save()
        painter.translate(0.0, 12.0 * s)

        ribbon_grad = QLinearGradient(0, -8.0 * s, 0, 32.0 * s)
        ribbon_grad.setColorAt(0.0, QColor("#60a5fa"))
        ribbon_grad.setColorAt(1.0, QColor("#3b82f6"))
        painter.setPen(_pen(_HAIR_LINE, 1.4 * s))
        painter.setBrush(ribbon_grad)

        for side in (-1.0, 1.0):
            tail = QPainterPath()
            tail.moveTo(side * 2.0 * s, 2.0 * s)
            tail.quadTo(
                side * 10.0 * s + tail_sway * 0.4, 22.0 * s,
                side * 15.0 * s + tail_sway, 34.0 * s,
            )
            tail.lineTo(side * 7.0 * s + tail_sway * 0.85, 29.0 * s)
            tail.lineTo(side * 2.0 * s + tail_sway * 0.7, 36.0 * s)
            tail.quadTo(side * 2.0 * s, 18.0 * s, 0.0, 4.0 * s)
            tail.closeSubpath()
            painter.drawPath(tail)

        for side in (-1.0, 1.0):
            loop = QPainterPath()
            loop.moveTo(0.0, 0.0)
            loop.cubicTo(
                side * 14.0 * s, -12.0 * s,
                side * 26.0 * s, -6.0 * s,
                side * 24.0 * s, 6.0 * s,
            )
            loop.cubicTo(side * 22.0 * s, 16.0 * s, side * 10.0 * s, 14.0 * s, 0.0, 3.0 * s)
            loop.closeSubpath()
            painter.drawPath(loop)

        knot = QRectF(-5.5 * s, -4.5 * s, 11.0 * s, 11.0 * s)
        painter.setBrush(QColor("#2563eb"))
        painter.drawRoundedRect(knot, 4.0 * s, 4.0 * s)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#fde047"))
        painter.drawPath(_four_point_star(QPointF(0.0, 1.0 * s), 4.2 * s, 1.6 * s))
        painter.restore()
        painter.restore()

    def _draw_ears(self, painter: QPainter, s: float, feat_dx: float) -> None:
        for side in (-1.0, 1.0):
            ex = side * 56.0 * s + feat_dx * 0.12
            ey = 8.0 * s
            painter.setPen(_pen(_SKIN_LINE, 1.5 * s))
            painter.setBrush(_SKIN_BOT)
            painter.drawEllipse(QPointF(ex, ey), 9.0 * s, 13.5 * s)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(238, 173, 160, 150))
            painter.drawEllipse(QPointF(ex - side * 1.0 * s, ey + 0.5 * s), 4.5 * s, 7.5 * s)

    def _draw_face(
        self,
        painter: QPainter,
        s: float,
        feat_dx: float,
        feat_dy: float,
        smile: float,
    ) -> None:
        face = QPainterPath()
        face.moveTo(-54.0 * s, -28.0 * s)
        face.cubicTo(-54.0 * s, -64.0 * s, 54.0 * s, -64.0 * s, 54.0 * s, -28.0 * s)
        face.cubicTo(55.0 * s, 6.0 * s, 48.0 * s, 32.0 * s, 30.0 * s, 46.0 * s)
        face.cubicTo(14.0 * s, 57.5 * s, -14.0 * s, 57.5 * s, -30.0 * s, 46.0 * s)
        face.cubicTo(-48.0 * s, 32.0 * s, -55.0 * s, 6.0 * s, -54.0 * s, -28.0 * s)
        face.closeSubpath()

        skin_grad = QLinearGradient(0, -52.0 * s, 0, 56.0 * s)
        skin_grad.setColorAt(0.0, _SKIN_TOP)
        skin_grad.setColorAt(0.75, QColor("#fff1e8"))
        skin_grad.setColorAt(1.0, _SKIN_BOT)
        painter.setPen(_pen(_SKIN_LINE, 1.6 * s))
        painter.setBrush(skin_grad)
        painter.drawPath(face)

        painter.save()
        painter.setClipPath(face)

        shadow_grad = QLinearGradient(0, -48.0 * s, 0, -10.0 * s)
        shadow_grad.setColorAt(0.0, QColor(120, 128, 178, 72))
        shadow_grad.setColorAt(1.0, QColor(255, 255, 255, 0))
        painter.fillRect(QRectF(-60.0 * s, -58.0 * s, 120.0 * s, 48.0 * s), shadow_grad)

        blush_alpha = int(75 + smile * 115)
        for side in (-1.0, 1.0):
            bx = side * 31.0 * s + feat_dx * 0.65
            by = 19.0 * s + feat_dy * 0.55
            blush = QRadialGradient(QPointF(bx, by), 15.0 * s)
            blush.setColorAt(0.0, QColor(255, 138, 158, blush_alpha))
            blush.setColorAt(1.0, QColor(255, 138, 158, 0))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(blush)
            painter.drawEllipse(QPointF(bx, by), 16.0 * s, 10.5 * s)

            if smile > 0.35:
                tick_alpha = int((smile - 0.35) / 0.65 * 145)
                painter.setPen(_pen(QColor(244, 114, 142, tick_alpha), 1.25 * s))
                for offset in (-5.0, 0.0, 5.0):
                    painter.drawLine(
                        QPointF(bx + (offset - 1.4) * s, by + 2.4 * s),
                        QPointF(bx + (offset + 1.4) * s, by - 2.2 * s),
                    )
        painter.restore()

    def _draw_eyes(
        self,
        painter: QPainter,
        s: float,
        feat_dx: float,
        feat_dy: float,
        eye_l: float,
        eye_r: float,
        smile: float,
    ) -> None:
        for side, openness in ((-1.0, eye_l), (1.0, eye_r)):
            ex = side * 24.5 * s + feat_dx
            ey = 3.0 * s + feat_dy

            if smile > 0.72 and openness < 0.65:
                arc = QPainterPath()
                arc.moveTo(ex - 12.5 * s, ey + 5.0 * s)
                arc.cubicTo(
                    ex - 6.0 * s, ey - 8.5 * s,
                    ex + 6.0 * s, ey - 8.5 * s,
                    ex + 12.5 * s, ey + 5.0 * s,
                )
                painter.setPen(_pen(_EYE_LASH, 3.0 * s))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPath(arc)
                continue

            if openness < 0.25:
                arc = QPainterPath()
                arc.moveTo(ex - 12.5 * s, ey + 1.0 * s)
                arc.quadTo(ex, ey + 8.0 * s, ex + 12.5 * s, ey + 1.0 * s)
                painter.setPen(_pen(_EYE_LASH, 2.8 * s))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPath(arc)
                painter.drawLine(
                    QPointF(ex + side * 12.0 * s, ey + 1.0 * s),
                    QPointF(ex + side * 14.5 * s, ey - 1.5 * s),
                )
                continue

            half_w = 13.5 * s
            half_h = max(4.5, 11.8 * (0.42 + 0.58 * openness)) * s

            eye_clip = QPainterPath()
            eye_clip.moveTo(ex - half_w, ey + 0.5 * s)
            eye_clip.cubicTo(
                ex - half_w * 0.72, ey - half_h * 1.18,
                ex + half_w * 0.72, ey - half_h * 1.18,
                ex + half_w, ey + 0.5 * s,
            )
            eye_clip.cubicTo(
                ex + half_w * 0.70, ey + half_h * 1.08,
                ex - half_w * 0.70, ey + half_h * 1.08,
                ex - half_w, ey + 0.5 * s,
            )
            eye_clip.closeSubpath()

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#ffffff"))
            painter.drawPath(eye_clip)

            painter.save()
            painter.setClipPath(eye_clip)

            lid_shadow = QLinearGradient(ex, ey - half_h, ex, ey + half_h * 0.15)
            lid_shadow.setColorAt(0.0, QColor(148, 163, 212, 120))
            lid_shadow.setColorAt(1.0, QColor(255, 255, 255, 0))
            painter.fillRect(
                QRectF(ex - half_w, ey - half_h * 1.2, half_w * 2.0, half_h * 1.35),
                lid_shadow,
            )

            ix = ex + feat_dx * 0.14
            iy = ey + 0.8 * s + feat_dy * 0.12
            ir_w = 9.2 * s
            ir_h = min(half_h * 1.08, 10.6 * s)
            iris_rect = QRectF(ix - ir_w, iy - ir_h, ir_w * 2.0, ir_h * 2.0)

            iris_grad = QLinearGradient(ix, iy - ir_h, ix, iy + ir_h)
            iris_grad.setColorAt(0.0, QColor("#1f2d6b"))
            iris_grad.setColorAt(0.38, QColor("#3659c4"))
            iris_grad.setColorAt(0.75, QColor("#5da8fa"))
            iris_grad.setColorAt(1.0, QColor("#a5f3fc"))
            painter.setPen(_pen(QColor("#23336e"), 1.0 * s))
            painter.setBrush(iris_grad)
            painter.drawEllipse(iris_rect)

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#171c42"))
            painter.drawEllipse(QPointF(ix, iy + 0.4 * s), 4.6 * s, min(ir_h * 0.56, 5.6 * s))

            glow = QPainterPath()
            glow.moveTo(ix - 6.2 * s, iy + ir_h * 0.40)
            glow.quadTo(ix, iy + ir_h * 0.96, ix + 6.2 * s, iy + ir_h * 0.40)
            glow.quadTo(ix, iy + ir_h * 0.62, ix - 6.2 * s, iy + ir_h * 0.40)
            painter.setBrush(QColor(224, 247, 255, 220))
            painter.drawPath(glow)

            painter.setBrush(QColor(255, 255, 255, 248))
            painter.drawEllipse(QPointF(ix - 4.0 * s, iy - ir_h * 0.36), 3.3 * s, 2.8 * s)
            painter.setBrush(QColor(255, 255, 255, 225))
            painter.drawEllipse(QPointF(ix + 4.3 * s, iy + ir_h * 0.22), 1.55 * s, 1.55 * s)
            painter.restore()

            upper = QPainterPath()
            upper.moveTo(ex - half_w - 0.8 * s, ey + 0.4 * s)
            upper.cubicTo(
                ex - half_w * 0.72, ey - half_h * 1.24,
                ex + half_w * 0.72, ey - half_h * 1.24,
                ex + half_w + 0.8 * s, ey + 0.4 * s,
            )
            painter.setPen(_pen(_EYE_LASH, 3.2 * s))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(upper)

            painter.setPen(_pen(_EYE_LASH, 2.2 * s))
            painter.drawLine(
                QPointF(ex + side * (half_w - 0.5 * s), ey - 0.5 * s),
                QPointF(ex + side * (half_w + 2.8 * s), ey - 3.6 * s),
            )

            crease = QPainterPath()
            crease.moveTo(ex - half_w * 0.55, ey - half_h * 1.38)
            crease.quadTo(ex, ey - half_h * 1.62, ex + half_w * 0.55, ey - half_h * 1.38)
            painter.setPen(_pen(QColor(198, 145, 134, 150), 1.0 * s))
            painter.drawPath(crease)

            lower = QPainterPath()
            lower.moveTo(ex - half_w * 0.42, ey + half_h * 0.86)
            lower.quadTo(ex, ey + half_h * 0.98, ex + half_w * 0.42, ey + half_h * 0.86)
            painter.setPen(_pen(QColor(102, 108, 146, 115), 1.2 * s))
            painter.drawPath(lower)

    def _draw_brows(
        self,
        painter: QPainter,
        s: float,
        feat_dx: float,
        feat_dy: float,
        smile: float,
        mouth_open: float,
    ) -> None:
        lift = (smile * 1.8 + mouth_open * 1.5) * s
        # Subtle semi-transparent anime brows drawn over wispy bangs so expressions read clearly
        brow_color = QColor(_BROW_COLOR.red(), _BROW_COLOR.green(), _BROW_COLOR.blue(), 165)
        painter.setPen(_pen(brow_color, 1.75 * s))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for side in (-1.0, 1.0):
            bx = side * 24.5 * s + feat_dx * 0.92
            by = -18.0 * s + feat_dy - lift
            brow = QPainterPath()
            brow.moveTo(bx - side * 10.5 * s, by + 1.4 * s)
            brow.quadTo(bx, by - 3.2 * s, bx + side * 9.8 * s, by + 0.9 * s)
            painter.drawPath(brow)

    def _draw_nose_and_mouth(
        self,
        painter: QPainter,
        s: float,
        feat_dx: float,
        feat_dy: float,
        smile: float,
        mouth_open: float,
    ) -> None:
        nx = feat_dx * 1.05
        ny = 19.5 * s + feat_dy * 0.9
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(216, 158, 144, 155))
        painter.drawEllipse(QPointF(nx, ny), 1.5 * s, 2.2 * s)

        mx = feat_dx * 0.95
        my = 33.0 * s + feat_dy * 0.85

        if mouth_open > 0.12:
            mw = (7.2 + mouth_open * 6.5 + smile * 2.5) * s
            mh = (3.4 + mouth_open * 11.5) * s

            mouth_path = QPainterPath()
            mouth_path.moveTo(mx - mw, my - mh * 0.25)
            mouth_path.quadTo(mx, my - mh * 0.42 - smile * 1.4 * s, mx + mw, my - mh * 0.25)
            mouth_path.cubicTo(
                mx + mw * 0.95, my + mh * 1.12,
                mx - mw * 0.95, my + mh * 1.12,
                mx - mw, my - mh * 0.25,
            )
            mouth_path.closeSubpath()

            painter.save()
            painter.setClipPath(mouth_path)
            mouth_grad = QLinearGradient(mx, my - mh * 0.4, mx, my + mh)
            mouth_grad.setColorAt(0.0, QColor("#7c2d45"))
            mouth_grad.setColorAt(1.0, QColor("#c8506b"))
            painter.fillRect(mouth_path.boundingRect(), mouth_grad)

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#f48c9f"))
            painter.drawEllipse(QPointF(mx, my + mh * 0.72), mw * 0.68, mh * 0.56)

            if mouth_open > 0.28:
                painter.setBrush(QColor(255, 255, 255, 235))
                painter.drawRoundedRect(
                    QRectF(mx - mw * 0.62, my - mh * 0.42, mw * 1.24, mh * 0.30),
                    1.6 * s,
                    1.6 * s,
                )
            painter.restore()

            painter.setPen(_pen(_MOUTH_LINE, 1.45 * s))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(mouth_path)
        else:
            curve = (smile * 8.2 - 0.6) * s
            half_w = (8.8 + smile * 3.8) * s
            mouth = QPainterPath()
            mouth.moveTo(mx - half_w, my - smile * 1.2 * s)
            mouth.quadTo(mx, my + curve, mx + half_w, my - smile * 1.2 * s)
            painter.setPen(_pen(_MOUTH_LINE, 2.0 * s))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(mouth)

    def _draw_front_hair(
        self,
        painter: QPainter,
        s: float,
        feat_dx: float,
        angle_z: float,
        pos_y: float,
        elapsed: float,
    ) -> None:
        hair_grad = QLinearGradient(0, -84.0 * s, 0, 68.0 * s)
        hair_grad.setColorAt(0.0, QColor("#7c96e0"))
        hair_grad.setColorAt(0.24, _HAIR_MID)
        hair_grad.setColorAt(0.82, _HAIR_DARK)
        hair_grad.setColorAt(1.0, QColor("#677ec9"))

        lock_sway = -angle_z * 0.32 * s + feat_dx * 0.14

        # Softly tapered cheek-framing side locks (classic Live2D silhouette)
        painter.setPen(_pen(_HAIR_LINE, 1.5 * s))
        painter.setBrush(hair_grad)
        for side in (-1.0, 1.0):
            lock = QPainterPath()
            lock.moveTo(side * 48.0 * s, -48.0 * s)
            lock.cubicTo(
                side * 66.0 * s, -16.0 * s,
                side * 69.0 * s + lock_sway * 0.35, 22.0 * s,
                side * 49.0 * s + lock_sway, 68.0 * s,
            )
            lock.cubicTo(
                side * 52.0 * s + lock_sway * 0.5, 34.0 * s,
                side * 52.0 * s, 6.0 * s,
                side * 42.0 * s, -22.0 * s,
            )
            lock.closeSubpath()
            painter.drawPath(lock)

        # Sleek, softly pointed asymmetric anime bangs (no scalloped cloud bumps!)
        bangs = QPainterPath()
        bangs.moveTo(-60.0 * s, -18.0 * s)
        bangs.cubicTo(-64.0 * s, -62.0 * s, -36.0 * s, -84.0 * s, 0.0, -84.0 * s)
        bangs.cubicTo(36.0 * s, -84.0 * s, 64.0 * s, -62.0 * s, 60.0 * s, -18.0 * s)
        # Right outer framing point
        bangs.cubicTo(55.0 * s, -14.0 * s, 49.0 * s, -10.0 * s, 46.0 * s, -8.0 * s)
        bangs.cubicTo(45.0 * s, -20.0 * s, 40.0 * s, -32.0 * s, 35.0 * s, -42.0 * s)
        # Right inner wispy strand
        bangs.cubicTo(32.0 * s, -28.0 * s, 26.0 * s, -16.0 * s, 19.0 * s, -9.0 * s)
        bangs.cubicTo(19.0 * s, -20.0 * s, 16.0 * s, -32.0 * s, 12.0 * s, -41.0 * s)
        # Center swept pointed strand
        bangs.cubicTo(8.0 * s, -26.0 * s, 1.0 * s, -14.0 * s, -4.0 * s, -6.0 * s)
        bangs.cubicTo(-6.0 * s, -20.0 * s, -8.0 * s, -32.0 * s, -11.0 * s, -42.0 * s)
        # Left inner wispy strand
        bangs.cubicTo(-16.0 * s, -28.0 * s, -22.0 * s, -17.0 * s, -28.0 * s, -11.0 * s)
        bangs.cubicTo(-29.0 * s, -22.0 * s, -32.0 * s, -33.0 * s, -36.0 * s, -42.0 * s)
        # Left outer framing point
        bangs.cubicTo(-41.0 * s, -28.0 * s, -46.0 * s, -16.0 * s, -49.0 * s, -9.0 * s)
        bangs.cubicTo(-54.0 * s, -12.0 * s, -58.0 * s, -15.0 * s, -60.0 * s, -18.0 * s)
        bangs.closeSubpath()

        painter.setPen(_pen(_HAIR_LINE, 1.6 * s))
        painter.setBrush(hair_grad)
        painter.drawPath(bangs)

        # Delicate translucent silky hair gloss clipped to bangs (no worm band!)
        painter.save()
        painter.setClipPath(bangs)
        crown_glow = QRadialGradient(QPointF(0.0, -56.0 * s), 52.0 * s)
        crown_glow.setColorAt(0.0, QColor(232, 240, 255, 118))
        crown_glow.setColorAt(0.55, QColor(199, 214, 252, 52))
        crown_glow.setColorAt(1.0, QColor(199, 214, 252, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(crown_glow)
        painter.drawEllipse(QPointF(0.0, -56.0 * s), 54.0 * s, 26.0 * s)

        # Subtle silky highlight flecks along individual strands
        painter.setBrush(QColor(238, 244, 255, 145))
        for hx, hy, hw, hh, tilt in (
            (-26.0, -45.0, 9.5, 2.8, -14.0),
            (-6.0, -48.0, 12.0, 3.0, -4.0),
            (18.0, -46.0, 10.0, 2.8, 12.0),
        ):
            painter.save()
            painter.translate(hx * s, hy * s)
            painter.rotate(tilt)
            painter.drawEllipse(QPointF(0.0, 0.0), hw * s, hh * s)
            painter.restore()

        # Subtle dark strand crease lines for layered hair depth
        painter.setPen(_pen(QColor(47, 62, 110, 72), 1.15 * s))
        for sx1, sy1, sx2, sy2 in (
            (-36.0, -64.0, -36.0, -42.0),
            (-11.0, -68.0, -11.0, -42.0),
            (12.0, -68.0, 12.0, -41.0),
            (35.0, -64.0, 35.0, -42.0),
        ):
            painter.drawLine(QPointF(sx1 * s, sy1 * s), QPointF(sx2 * s, sy2 * s))
        painter.restore()

        # Cute bouncy ahoge (呆毛)
        wiggle = (math.sin(elapsed * 2.2) * 3.5 - angle_z * 0.55 - pos_y * 0.4) * s
        ahoge = QPainterPath()
        ahoge.moveTo(-2.0 * s, -82.0 * s)
        ahoge.cubicTo(
            -12.0 * s, -102.0 * s,
            16.0 * s + wiggle, -110.0 * s,
            22.0 * s + wiggle * 1.4, -95.0 * s,
        )
        ahoge.cubicTo(14.0 * s + wiggle * 0.8, -99.0 * s, 2.0 * s, -93.0 * s, 6.0 * s, -82.0 * s)
        ahoge.closeSubpath()
        painter.setPen(_pen(_HAIR_LINE, 1.45 * s))
        painter.setBrush(QColor("#7892da"))
        painter.drawPath(ahoge)

        # Crisp 4-point golden star hairpin + pastel pink clip
        painter.save()
        painter.translate(38.0 * s, -33.0 * s)
        painter.rotate(14.0)
        painter.setPen(_pen(QColor("#d97706"), 1.0 * s))
        painter.setBrush(QColor("#fde047"))
        painter.drawPath(_four_point_star(QPointF(0.0, 0.0), 7.8 * s, 2.8 * s))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#ffffff"))
        painter.drawEllipse(QPointF(-1.4 * s, -1.4 * s), 1.5 * s, 1.5 * s)
        painter.restore()

        painter.save()
        painter.translate(27.0 * s, -39.0 * s)
        painter.rotate(24.0)
        painter.setPen(_pen(QColor("#db7093"), 0.9 * s))
        painter.setBrush(QColor("#fbcfe8"))
        painter.drawRoundedRect(QRectF(-6.0 * s, -1.8 * s, 12.0 * s, 3.6 * s), 1.8 * s, 1.8 * s)
        painter.restore()


__all__ = ["AvatarMirrorWidget", "DEFAULT_FRAME", "PREVIEW_OFFLINE_BADGE_TEXT"]
