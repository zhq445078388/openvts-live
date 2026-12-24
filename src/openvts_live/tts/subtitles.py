"""Local OBS transparent subtitle WebSocket broadcaster and HTML renderer."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Literal

from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.exceptions import ConnectionClosed

logger = logging.getLogger(__name__)

SubtitleEventType = Literal[
    "subtitle_start",
    "subtitle_progress",
    "subtitle_end",
    "subtitle_clear",
]


class SubtitleBroadcaster:
    """Async WebSocket server broadcasting real-time subtitle events to OBS."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8765) -> None:
        self.host = host
        self._requested_port = int(port)
        self._bound_port: int | None = None
        self._server: Server | None = None
        self._clients: set[ServerConnection] = set()
        self._last_event: dict[str, Any] | None = None

    @property
    def requested_port(self) -> int:
        """Port requested at initialization (may be ``0`` for ephemeral binding)."""
        return self._requested_port

    @property
    def bound_port(self) -> int | None:
        """Actual TCP port currently bound, or ``None`` when stopped."""
        return self._bound_port

    @property
    def ws_url(self) -> str:
        """WebSocket URL pointing to this broadcaster."""
        port = self._bound_port if self._bound_port is not None else self._requested_port
        return f"ws://{self.host}:{port}"

    @property
    def client_count(self) -> int:
        """Number of currently connected WebSocket clients."""
        return len(self._clients)

    @property
    def last_event(self) -> dict[str, Any] | None:
        """Most recently published subtitle payload, if any."""
        return dict(self._last_event) if self._last_event is not None else None

    @property
    def is_running(self) -> bool:
        """Whether the WebSocket server is actively listening."""
        return self._server is not None

    async def start(self) -> None:
        """Start listening for OBS Browser Source WebSocket connections."""
        if self._server is not None:
            return
        self._server = await serve(self._handle_connection, self.host, self._requested_port)
        sockets = self._server.sockets
        if not sockets:
            await self.stop()
            raise RuntimeError("SubtitleBroadcaster failed to bind a socket.")
        sockname = sockets[0].getsockname()
        self._bound_port = int(sockname[1])
        logger.debug("SubtitleBroadcaster listening at %s", self.ws_url)

    async def stop(self) -> None:
        """Close connected clients and shut down the WebSocket server."""
        server = self._server
        self._server = None
        self._bound_port = None

        clients = list(self._clients)
        self._clients.clear()
        for ws in clients:
            try:
                await ws.close()
            except Exception:
                logger.debug("Ignoring error closing subtitle client", exc_info=True)

        if server is not None:
            server.close()
            await server.wait_closed()

    async def _handle_connection(self, ws: ServerConnection) -> None:
        self._clients.add(ws)
        logger.debug("Subtitle client connected (total=%d)", len(self._clients))
        try:
            if self._last_event is not None:
                await ws.send(json.dumps(self._last_event, ensure_ascii=False))
            async for _ in ws:
                # OBS Browser Source is receive-only; discard inbound keepalive text.
                pass
        except (ConnectionClosed, OSError):
            pass
        finally:
            self._clients.discard(ws)
            logger.debug("Subtitle client disconnected (total=%d)", len(self._clients))

    async def publish(
        self,
        event_type: SubtitleEventType,
        *,
        text: str = "",
        emotion: str | None = None,
        speaker: str = "",
        progress: float = 0.0,
        duration_sec: float = 0.0,
        send_timeout: float = 1.0,
    ) -> None:
        """Broadcast a subtitle event payload concurrently with per-client timeout."""
        payload: dict[str, Any] = {
            "type": event_type,
            "text": text,
            "emotion": emotion,
            "speaker": speaker,
            "progress": max(0.0, min(1.0, float(progress))),
            "duration_sec": max(0.0, float(duration_sec)),
            "timestamp": time.time(),
        }
        self._last_event = payload

        clients = list(self._clients)
        if not clients:
            return

        encoded = json.dumps(payload, ensure_ascii=False)
        timeout = max(0.05, float(send_timeout))

        async def _send_one(ws: ServerConnection) -> ServerConnection | None:
            try:
                await asyncio.wait_for(ws.send(encoded), timeout=timeout)
                return None
            except (TimeoutError, ConnectionClosed, OSError):
                return ws
            except Exception:
                logger.debug("Unexpected error broadcasting subtitle event", exc_info=True)
                return ws

        results = await asyncio.gather(*(_send_one(ws) for ws in clients), return_exceptions=True)
        for ws, outcome in zip(clients, results, strict=True):
            if outcome is ws or isinstance(outcome, BaseException):
                self._clients.discard(ws)


def render_obs_subtitle_html(ws_url: str = "ws://127.0.0.1:8765") -> str:
    """Return a self-contained transparent OBS Browser Source subtitle page."""
    ws_url_js = json.dumps(ws_url).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>OpenVTS-Live Subtitles</title>
<style>
  :root {{
    --accent: #7dd3fc;
    --stroke: rgba(15, 23, 42, 0.92);
    --text-main: #ffffff;
    --bg-pill: rgba(15, 23, 42, 0.42);
  }}
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}
  html, body {{
    width: 100%;
    height: 100%;
    background: transparent;
    overflow: hidden;
    font-family: "Noto Sans SC", "HarmonyOS Sans SC", "PingFang SC", "Microsoft YaHei", sans-serif;
  }}
  #stage {{
    position: fixed;
    left: 0;
    right: 0;
    bottom: 42px;
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 0 48px;
    pointer-events: none;
  }}
  #subtitle-box {{
    max-width: 86%;
    text-align: center;
    opacity: 0;
    transform: translateY(14px) scale(0.985);
    transition: opacity 220ms ease, transform 240ms cubic-bezier(0.2, 0.8, 0.2, 1);
  }}
  #subtitle-box.visible {{
    opacity: 1;
    transform: translateY(0) scale(1);
  }}
  #speaker {{
    display: inline-block;
    margin-bottom: 8px;
    padding: 3px 14px;
    border-radius: 999px;
    background: var(--bg-pill);
    border: 1.5px solid var(--accent);
    color: var(--accent);
    font-size: 20px;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-shadow: 0 2px 6px rgba(0, 0, 0, 0.75);
  }}
  #speaker:empty {{
    display: none;
  }}
  #caption {{
    color: var(--text-main);
    font-size: 42px;
    font-weight: 800;
    line-height: 1.38;
    letter-spacing: 0.02em;
    word-break: break-word;
    -webkit-text-stroke: 2.2px var(--stroke);
    paint-order: stroke fill;
    text-shadow:
      0 3px 0 rgba(15, 23, 42, 0.9),
      0 6px 18px rgba(0, 0, 0, 0.68);
  }}
  #progress-track {{
    width: min(560px, 65vw);
    height: 4px;
    margin: 10px auto 0;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.18);
    overflow: hidden;
    opacity: 0;
    transition: opacity 180ms ease;
  }}
  #subtitle-box.visible #progress-track {{
    opacity: 0.85;
  }}
  #progress-fill {{
    height: 100%;
    width: 0%;
    border-radius: 999px;
    background: var(--accent);
    transition: width 90ms linear;
  }}
</style>
</head>
<body>
  <div id="stage">
    <div id="subtitle-box" aria-live="polite">
      <div id="speaker"></div>
      <div id="caption"></div>
      <div id="progress-track"><div id="progress-fill"></div></div>
    </div>
  </div>
<script>
  (() => {{
    const WS_URL = {ws_url_js};
    const EMOTION_ACCENTS = {{
      happy: "#fde047",
      excited: "#fb923c",
      sad: "#60a5fa",
      angry: "#f87171",
      shy: "#f9a8d4",
      surprised: "#34d399",
      thinking: "#c4b5fd",
      neutral: "#7dd3fc"
    }};
    const box = document.getElementById("subtitle-box");
    const speakerEl = document.getElementById("speaker");
    const captionEl = document.getElementById("caption");
    const progressFill = document.getElementById("progress-fill");
    let socket = null;
    let reconnectTimer = null;
    let hideTimer = null;

    function applyEmotion(emotion) {{
      const key = (emotion || "neutral").toLowerCase();
      const color = EMOTION_ACCENTS[key] || EMOTION_ACCENTS.neutral;
      document.documentElement.style.setProperty("--accent", color);
    }}

    function showSubtitle(msg) {{
      if (hideTimer) {{
        clearTimeout(hideTimer);
        hideTimer = null;
      }}
      applyEmotion(msg.emotion);
      speakerEl.textContent = msg.speaker || "";
      if (typeof msg.text === "string" && msg.text.length > 0) {{
        captionEl.textContent = msg.text;
      }}
      const pct = Math.max(0, Math.min(100, (Number(msg.progress) || 0) * 100));
      progressFill.style.width = pct.toFixed(1) + "%";
      box.classList.add("visible");
    }}

    function hideSubtitle(immediate) {{
      if (hideTimer) {{
        clearTimeout(hideTimer);
        hideTimer = null;
      }}
      if (immediate) {{
        box.classList.remove("visible");
        progressFill.style.width = "0%";
        return;
      }}
      hideTimer = setTimeout(() => {{
        box.classList.remove("visible");
        progressFill.style.width = "0%";
      }}, 900);
    }}

    function handleEvent(msg) {{
      if (!msg || typeof msg.type !== "string") return;
      switch (msg.type) {{
        case "subtitle_start":
          showSubtitle(msg);
          break;
        case "subtitle_progress":
          showSubtitle(msg);
          break;
        case "subtitle_end":
          showSubtitle({{ ...msg, progress: 1 }});
          hideSubtitle(false);
          break;
        case "subtitle_clear":
          hideSubtitle(true);
          break;
        default:
          break;
      }}
    }}

    function scheduleReconnect() {{
      if (reconnectTimer) return;
      reconnectTimer = setTimeout(() => {{
        reconnectTimer = null;
        connect();
      }}, 1500);
    }}

    function connect() {{
      try {{
        socket = new WebSocket(WS_URL);
      }} catch (_err) {{
        scheduleReconnect();
        return;
      }}
      socket.onmessage = (event) => {{
        try {{
          handleEvent(JSON.parse(event.data));
        }} catch (_err) {{
          // Ignore malformed payloads
        }}
      }};
      socket.onclose = () => {{
        socket = null;
        scheduleReconnect();
      }};
      socket.onerror = () => {{
        if (socket) {{
          try {{ socket.close(); }} catch (_err) {{}}
        }}
      }};
    }}

    connect();
  }})();
</script>
</body>
</html>
"""
