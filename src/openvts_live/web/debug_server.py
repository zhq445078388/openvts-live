"""Pure-stdlib async HTTP/1.1 local Web Debug Console & OBS subtitle server."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import inspect
import ipaddress
import json
import logging
import re
from collections.abc import Awaitable, Callable
from http import HTTPStatus
from typing import Any
from urllib.parse import parse_qs, urlsplit

from openvts_live.llm.sniffer import redact_secret
from openvts_live.tts.subtitles import render_obs_subtitle_html

logger = logging.getLogger(__name__)

StatusProvider = Callable[[], dict[str, Any] | Awaitable[dict[str, Any]]]
ActionHandler = Callable[[dict[str, Any]], Any | Awaitable[Any]]

VALID_ACTIONS: frozenset[str] = frozenset(
    {"emotion", "motion", "speak", "stop", "message"}
)

_SENSITIVE_KEYS: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "secret",
        "token",
        "auth_token",
        "access_token",
        "password",
        "passwd",
        "cookie",
        "authorization",
        "bilibili_cookie",
        "bilibili_auth_code",
        "bilibili_access_key_id",
        "bilibili_access_key_secret",
        "sessdata",
        "signature",
    }
)
_SENSITIVE_SUFFIXES: tuple[str, ...] = (
    "_api_key",
    "_secret",
    "_token",
    "_cookie",
    "_password",
    "_auth_code",
)
_SAFE_KEY_SUFFIXES: tuple[str, ...] = (
    "_configured",
    "_count",
    "_enabled",
    "_path",
    "_url",
)
_SK_SECRET_RE = re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}\b")

_ROUTE_METHODS: dict[str, str] = {
    "/": "GET",
    "/obs-subtitle": "GET",
    "/api/status": "GET",
    "/api/action": "POST",
}

_FONT_SIZE_MIN = 16
_FONT_SIZE_MAX = 96
_MAX_WIDTH_MIN = 320
_MAX_WIDTH_MAX = 1920


def _is_loopback_host(host: str) -> bool:
    cleaned = host.strip().strip("[]").lower()
    if cleaned in ("localhost", "::1"):
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def _format_host_for_url(host: str) -> str:
    stripped = host.strip().strip("[]")
    if ":" in stripped:
        return f"[{stripped}]"
    return stripped


def _is_sensitive_key(key: str) -> bool:
    lower = key.strip().lower().replace("-", "_")
    if lower in _SENSITIVE_KEYS:
        return True
    if lower.endswith(_SAFE_KEY_SUFFIXES):
        return False
    return lower.endswith(_SENSITIVE_SUFFIXES)


def _sanitize_text(text: str, *, extra_secrets: tuple[str, ...] = (), max_len: int = 320) -> str:
    cleaned = redact_secret(text, "")
    for secret in extra_secrets:
        if secret:
            cleaned = redact_secret(cleaned, secret)
    cleaned = _SK_SECRET_RE.sub("[REDACTED]", cleaned)
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len] + "..."
    return cleaned


def _sanitize_value(value: Any, *, extra_secrets: tuple[str, ...] = ()) -> Any:
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if _is_sensitive_key(key_str):
                if isinstance(item, bool) or item is None:
                    sanitized[key_str] = item
                elif isinstance(item, str) and not item.strip():
                    sanitized[key_str] = ""
                else:
                    sanitized[key_str] = "[REDACTED]"
            else:
                sanitized[key_str] = _sanitize_value(item, extra_secrets=extra_secrets)
        return sanitized
    if isinstance(value, list):
        return [_sanitize_value(item, extra_secrets=extra_secrets) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_value(item, extra_secrets=extra_secrets) for item in value]
    if isinstance(value, str):
        return _sanitize_text(value, extra_secrets=extra_secrets, max_len=2000)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return _sanitize_text(str(value), extra_secrets=extra_secrets, max_len=500)


def _parse_clamped_int(values: list[str] | None, *, low: int, high: int) -> int | None:
    if not values:
        return None
    raw = values[0].strip()
    if not raw:
        return None
    try:
        parsed = int(raw)
    except ValueError:
        return None
    return max(low, min(high, parsed))


def _render_obs_subtitle_with_overrides(
    *,
    ws_url: str,
    query_params: dict[str, list[str]],
) -> str:
    html = render_obs_subtitle_html(ws_url=ws_url)
    font_size = _parse_clamped_int(
        query_params.get("font_size"),
        low=_FONT_SIZE_MIN,
        high=_FONT_SIZE_MAX,
    )
    max_width = _parse_clamped_int(
        query_params.get("max_width"),
        low=_MAX_WIDTH_MIN,
        high=_MAX_WIDTH_MAX,
    )
    rules: list[str] = []
    if font_size is not None:
        rules.append(f"#caption {{ font-size: {font_size}px !important; }}")
    if max_width is not None:
        rules.append(f"#subtitle-box {{ max-width: {max_width}px !important; }}")
    if not rules:
        return html
    override_style = (
        '<style id="obs-query-overrides">\n  '
        + "\n  ".join(rules)
        + "\n</style>\n</head>"
    )
    if "</head>" in html:
        return html.replace("</head>", override_style, 1)
    return html + "\n" + override_style


def render_debug_console_html(*, auth_required: bool = False) -> str:
    """Return a 100% offline, self-contained HTML/CSS/JS local Web Debug Console."""
    auth_hint = (
        "当前服务已启用 Bearer 令牌校验 / Token required for POST /api/action"
        if auth_required
        else "仅限本机回环访问 / Loopback mode (no token required unless configured)"
    )
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>OpenVTS-Live 本地调试台 · Web Debug Console</title>
<style>
  :root {{
    color-scheme: dark;
    --bg: #0f172a;
    --panel: #1e293b;
    --panel-alt: #162033;
    --border: #334155;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --accent-hover: #0ea5e9;
    --ok: #34d399;
    --warn: #fbbf24;
    --err: #f87171;
  }}
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}
  body {{
    font-family: "Noto Sans SC", "HarmonyOS Sans SC", "PingFang SC", "Microsoft YaHei",
      system-ui, -apple-system, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
    min-height: 100vh;
    padding: 20px;
  }}
  .container {{
    max-width: 1080px;
    margin: 0 auto;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }}
  header {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 16px 20px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
  }}
  h1 {{
    font-size: 20px;
    font-weight: 700;
    letter-spacing: 0.01em;
  }}
  .subtitle {{
    font-size: 12px;
    color: var(--muted);
  }}
  .badge {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: var(--panel-alt);
    border: 1px solid var(--border);
    color: var(--text);
  }}
  .dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--muted);
  }}
  .dot.ok {{ background: var(--ok); }}
  .dot.err {{ background: var(--err); }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(310px, 1fr));
    gap: 16px;
  }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}
  .card h2 {{
    font-size: 15px;
    font-weight: 700;
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
  }}
  .card h2 span {{
    font-size: 11px;
    font-weight: 500;
    color: var(--muted);
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
  }}
  .btn-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }}
  button {{
    cursor: pointer;
    border: 1px solid var(--border);
    background: var(--panel-alt);
    color: var(--text);
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 13px;
    font-weight: 600;
    transition: background 120ms ease, border-color 120ms ease;
  }}
  button:hover {{
    border-color: var(--accent);
    background: #1e3a5f;
  }}
  button.primary {{
    background: var(--accent);
    border-color: var(--accent);
    color: #082f49;
  }}
  button.primary:hover {{
    background: var(--accent-hover);
  }}
  button.danger {{
    border-color: #7f1d1d;
    background: #450a0a;
    color: #fecaca;
  }}
  button.danger:hover {{
    border-color: var(--err);
    background: #7f1d1d;
  }}
  .btn-sub {{
    display: block;
    font-size: 10px;
    font-weight: 400;
    color: var(--muted);
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
  }}
  .kv-grid {{
    display: grid;
    grid-template-columns: auto 1fr;
    gap: 6px 12px;
    font-size: 13px;
  }}
  .kv-key {{
    color: var(--muted);
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 12px;
  }}
  .kv-val {{
    color: var(--text);
    word-break: break-all;
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 12px;
  }}
  label {{
    display: block;
    font-size: 12px;
    color: var(--muted);
    margin-bottom: 4px;
  }}
  input, select, textarea {{
    width: 100%;
    padding: 8px 10px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--panel-alt);
    color: var(--text);
    font-size: 13px;
    font-family: inherit;
  }}
  input:focus, select:focus, textarea:focus {{
    outline: none;
    border-color: var(--accent);
  }}
  .form-row {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }}
  .link-box {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    padding: 10px 12px;
    border-radius: 8px;
    background: var(--panel-alt);
    border: 1px solid var(--border);
    font-size: 12px;
  }}
  a {{
    color: var(--accent);
    text-decoration: none;
    font-weight: 600;
  }}
  a:hover {{
    text-decoration: underline;
  }}
  #log-box {{
    background: #020617;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 12px;
    min-height: 110px;
    max-height: 220px;
    overflow-y: auto;
    white-space: pre-wrap;
    word-break: break-word;
  }}
  .status-line {{
    font-size: 12px;
    color: var(--muted);
  }}
  .status-line.ok {{ color: var(--ok); }}
  .status-line.err {{ color: var(--err); }}
</style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>OpenVTS-Live 本地调试台</h1>
        <div class="subtitle">Local Web Debug Console · 100% 离线运行 / Zero External CDN</div>
      </div>
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
        <span class="badge">
          <span id="conn-dot" class="dot"></span>
          <span id="conn-text">检测中 / Polling</span>
        </span>
        <a class="badge" href="/obs-subtitle" target="_blank" rel="noopener">
          打开 OBS 字幕页 /obs-subtitle
        </a>
      </div>
    </header>

    <div class="grid">
      <section class="card">
        <h2>运行状态 <span>GET /api/status</span></h2>
        <div class="kv-grid" id="status-kv">
          <div class="kv-key">service</div><div class="kv-val" id="st-service">-</div>
          <div class="kv-key">vts</div><div class="kv-val" id="st-vts">-</div>
          <div class="kv-key">emotion</div><div class="kv-val" id="st-emotion">-</div>
          <div class="kv-key">tts</div><div class="kv-val" id="st-tts">-</div>
          <div class="kv-key">subtitle_ws</div><div class="kv-val" id="st-ws">-</div>
          <div class="kv-key">subtitle_clients</div><div class="kv-val" id="st-clients">-</div>
        </div>
        <div class="link-box">
          <span>OBS 浏览器源 / Browser Source:</span>
          <a id="obs-link" href="/obs-subtitle" target="_blank" rel="noopener">/obs-subtitle</a>
        </div>
        <div class="btn-row">
          <button type="button" id="refresh-btn">立即刷新 / Refresh</button>
          <span class="status-line" id="poll-note">每 2 秒自动更新</span>
        </div>
      </section>

      <section class="card">
        <h2>鉴权设置 <span>Authorization: Bearer</span></h2>
        <div class="subtitle">{auth_hint}</div>
        <div>
          <label for="token-input">可选 Bearer 令牌 / Optional Bearer Token</label>
          <input
            id="token-input"
            type="password"
            autocomplete="off"
            placeholder="留空则不附带 Authorization 头"
          />
        </div>
        <div class="status-line">仅保存在当前页面内存中，不会写入服务器或页面源码。</div>
      </section>
    </div>

    <div class="grid">
      <section class="card">
        <h2>快捷表情 <span>action: emotion</span></h2>
        <div class="btn-row" id="emotion-buttons">
          <button type="button" data-action="emotion" data-name="neutral">
            平静<span class="btn-sub">neutral</span>
          </button>
          <button type="button" data-action="emotion" data-name="happy">
            开心<span class="btn-sub">happy</span>
          </button>
          <button type="button" data-action="emotion" data-name="surprised">
            惊讶<span class="btn-sub">surprised</span>
          </button>
          <button type="button" data-action="emotion" data-name="shy">
            害羞<span class="btn-sub">shy</span>
          </button>
          <button type="button" data-action="emotion" data-name="angry">
            生气<span class="btn-sub">angry</span>
          </button>
        </div>
      </section>

      <section class="card">
        <h2>快捷动作 <span>action: motion</span></h2>
        <div class="btn-row" id="motion-buttons">
          <button type="button" data-action="motion" data-name="nod">
            点头<span class="btn-sub">nod</span>
          </button>
          <button type="button" data-action="motion" data-name="shake">
            摇头<span class="btn-sub">shake</span>
          </button>
          <button type="button" data-action="motion" data-name="sway_lr">
            左右晃<span class="btn-sub">sway_lr</span>
          </button>
          <button type="button" data-action="motion" data-name="bounce_ud">
            上下抖动<span class="btn-sub">bounce_ud</span>
          </button>
        </div>
      </section>
    </div>

    <div class="grid">
      <section class="card">
        <h2>语音播报 <span>action: speak / stop</span></h2>
        <div>
          <label for="speak-text">播报文本 / Speech Text</label>
          <textarea
            id="speak-text"
            rows="2"
            placeholder="输入要朗读的句子..."
          >你好呀，这里是 OpenVTS-Live 本地调试台！</textarea>
        </div>
        <div class="form-row">
          <div>
            <label for="speak-emotion">附带情绪 / Emotion</label>
            <select id="speak-emotion">
              <option value="neutral">neutral (中性)</option>
              <option value="happy">happy (开心)</option>
              <option value="excited">excited (兴奋)</option>
              <option value="friendly">friendly (友好)</option>
              <option value="gentle">gentle (温柔)</option>
              <option value="calm">calm (平静/沉稳)</option>
              <option value="serious">serious (严肃)</option>
              <option value="emphasis">emphasis (强调)</option>
              <option value="surprised">surprised (惊讶)</option>
              <option value="questioning">questioning (疑问)</option>
              <option value="thinking">thinking (思考)</option>
              <option value="sad">sad (委屈/难过)</option>
              <option value="angry">angry (生气)</option>
              <option value="shy">shy (害羞)</option>
              <option value="playful">playful (撒娇/调皮)</option>
              <option value="fearful">fearful (害怕/紧张)</option>
              <option value="disgusted">disgusted (嫌弃/无语)</option>
              <option value="crying">crying (哭腔/哽咽)</option>
              <option value="proud">proud (得意/骄傲)</option>
              <option value="tired">tired (疲惫/困倦)</option>
              <option value="embarrassed">embarrassed (尴尬/窘迫)</option>
              <option value="tsundere">tsundere (傲娇)</option>
              <option value="sarcastic">sarcastic (嘲讽/吐槽)</option>
            </select>
          </div>
          <div>
            <label for="speak-intensity">情绪强度 / Intensity</label>
            <input id="speak-intensity" type="number" min="0.0" max="1.0" step="0.1" value="0.7" />
          </div>
          <div>
            <label for="speak-speed">语速 / Speed</label>
            <input id="speak-speed" type="number" min="0.5" max="2.0" step="0.1" value="1.0" />
          </div>
        </div>
        <div class="btn-row">
          <button type="button" class="primary" id="speak-btn">朗读 / Speak</button>
          <button type="button" class="danger" id="stop-btn">停止播报 / Stop</button>
        </div>
      </section>

      <section class="card">
        <h2>模拟观众弹幕 / 对话 <span>action: message</span></h2>
        <div>
          <label for="msg-user">观众昵称 / Viewer Name</label>
          <input id="msg-user" type="text" value="测试观众" maxlength="64" />
        </div>
        <div>
          <label for="msg-text">弹幕内容 / Message Content</label>
          <textarea id="msg-text" rows="2" placeholder="模拟一条弹幕或聊天消息..."></textarea>
        </div>
        <div class="btn-row">
          <button type="button" class="primary" id="msg-btn">发送模拟弹幕 / Send Message</button>
        </div>
      </section>
    </div>

    <section class="card">
      <h2>操作日志 <span>Client Feedback</span></h2>
      <div id="log-box">就绪 / Ready.</div>
    </section>
  </div>

<script>
  (() => {{
    const connDot = document.getElementById("conn-dot");
    const connText = document.getElementById("conn-text");
    const stService = document.getElementById("st-service");
    const stVts = document.getElementById("st-vts");
    const stEmotion = document.getElementById("st-emotion");
    const stTts = document.getElementById("st-tts");
    const stWs = document.getElementById("st-ws");
    const stClients = document.getElementById("st-clients");
    const pollNote = document.getElementById("poll-note");
    const logBox = document.getElementById("log-box");
    const tokenInput = document.getElementById("token-input");

    const obsLink = document.getElementById("obs-link");
    const obsUrl = window.location.origin + "/obs-subtitle";
    obsLink.href = obsUrl;
    obsLink.textContent = obsUrl;

    const logs = [];
    function appendLog(line) {{
      const ts = new Date().toLocaleTimeString("zh-CN", {{ hour12: false }});
      logs.unshift("[" + ts + "] " + line);
      while (logs.length > 30) logs.pop();
      logBox.textContent = logs.join("\\n");
    }}

    function formatValue(val) {{
      if (val === null || val === undefined) return "-";
      if (typeof val === "object") return JSON.stringify(val);
      return String(val);
    }}

    async function refreshStatus() {{
      try {{
        const resp = await fetch("/api/status", {{ cache: "no-store" }});
        if (!resp.ok) {{
          throw new Error("HTTP " + resp.status);
        }}
        const data = await resp.json();
        const st = data.status || {{}};
        connDot.className = "dot ok";
        connText.textContent = "在线 / Online";
        stService.textContent = data.ok ? "ok" : "error";
        stVts.textContent = formatValue(
          st.vts_connected !== undefined ? st.vts_connected : st.vts
        );
        stEmotion.textContent = formatValue(
          st.active_emotion || (st.vts && st.vts.active_emotion)
        );
        stTts.textContent = formatValue(
          st.tts_speaking !== undefined ? st.tts_speaking : (st.tts && st.tts.speaking)
        );
        stWs.textContent = formatValue(data.subtitle_ws_url);
        const clients = st.subtitle_clients !== undefined
          ? st.subtitle_clients
          : (st.tts && st.tts.subtitle_clients);
        stClients.textContent = formatValue(clients);
        const nowText = new Date().toLocaleTimeString("zh-CN", {{ hour12: false }});
        pollNote.textContent = "已更新 " + nowText;
      }} catch (err) {{
        connDot.className = "dot err";
        connText.textContent = "离线 / Offline";
        pollNote.textContent = "状态获取失败: " + (err && err.message ? err.message : String(err));
      }}
    }}

    async function postAction(payload) {{
      const headers = {{ "Content-Type": "application/json" }};
      const tok = tokenInput.value.trim();
      if (tok) {{
        headers["Authorization"] = "Bearer " + tok;
      }}
      try {{
        const resp = await fetch("/api/action", {{
          method: "POST",
          headers,
          body: JSON.stringify(payload),
        }});
        const data = await resp.json().catch(() => ({{}}));
        if (!resp.ok || !data.ok) {{
          const errMsg = data.error || "unknown";
          appendLog("FAIL " + payload.action + " (HTTP " + resp.status + "): " + errMsg);
          return;
        }}
        appendLog("OK " + payload.action + " -> " + JSON.stringify(data.result || {{}}));
        refreshStatus();
      }} catch (err) {{
        const errMsg = err && err.message ? err.message : String(err);
        appendLog("ERR " + payload.action + ": " + errMsg);
      }}
    }}

    document.getElementById("refresh-btn").addEventListener("click", refreshStatus);

    document.querySelectorAll("#emotion-buttons button").forEach((btn) => {{
      btn.addEventListener("click", () => {{
        postAction({{ action: "emotion", emotion: btn.dataset.name, intensity: 0.85 }});
      }});
    }});

    document.querySelectorAll("#motion-buttons button").forEach((btn) => {{
      btn.addEventListener("click", () => {{
        postAction({{ action: "motion", name: btn.dataset.name, intensity: 0.75, duration: 1.5 }});
      }});
    }});

    document.getElementById("speak-btn").addEventListener("click", () => {{
      const text = document.getElementById("speak-text").value.trim();
      if (!text) {{
        appendLog("提示: 请输入播报文本。");
        return;
      }}
      const emotion = document.getElementById("speak-emotion").value;
      const intensityEl = document.getElementById("speak-intensity");
      const emotion_intensity = intensityEl ? Number(intensityEl.value) : 0.7;
      const speed = Number(document.getElementById("speak-speed").value) || 1.0;
      postAction({{ action: "speak", text, emotion, emotion_intensity, speed }});
    }});

    document.getElementById("stop-btn").addEventListener("click", () => {{
      postAction({{ action: "stop" }});
    }});

    document.getElementById("msg-btn").addEventListener("click", () => {{
      const text = document.getElementById("msg-text").value.trim();
      if (!text) {{
        appendLog("提示: 请输入弹幕内容。");
        return;
      }}
      const user = document.getElementById("msg-user").value.trim() || "匿名观众";
      postAction({{ action: "message", user, text }});
      document.getElementById("msg-text").value = "";
    }});

    refreshStatus();
    setInterval(refreshStatus, 2000);
  }})();
</script>
</body>
</html>
"""


class WebDebugServer:
    """Lightweight pure-stdlib async HTTP/1.1 debug console & OBS subtitle server."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8766,
        subtitle_host: str = "127.0.0.1",
        subtitle_port: int = 8765,
        status_provider: StatusProvider | None = None,
        action_handler: ActionHandler | None = None,
        auth_token: str | None = None,
        max_header_bytes: int = 16384,
        max_body_bytes: int = 65536,
        read_timeout: float = 10.0,
        max_concurrent_clients: int = 64,
    ) -> None:
        cleaned_token = (auth_token or "").strip() or None
        if not _is_loopback_host(host) and cleaned_token is None:
            raise ValueError(
                "auth_token is required when binding WebDebugServer to a non-loopback host."
            )
        if max_header_bytes <= 0:
            raise ValueError("max_header_bytes must be > 0")
        if max_body_bytes <= 0:
            raise ValueError("max_body_bytes must be > 0")
        if max_concurrent_clients <= 0:
            raise ValueError("max_concurrent_clients must be > 0")

        self.host = host
        self._requested_port = int(port)
        self._actual_port: int | None = None
        self.subtitle_host = subtitle_host
        self.subtitle_port = int(subtitle_port)
        self._status_provider = status_provider
        self._action_handler = action_handler
        self._auth_token = cleaned_token
        self.max_header_bytes = int(max_header_bytes)
        self.max_body_bytes = int(max_body_bytes)
        self.read_timeout = max(0.05, float(read_timeout))
        self.max_concurrent_clients = int(max_concurrent_clients)

        self._server: asyncio.AbstractServer | None = None
        self._client_tasks: set[asyncio.Task[None]] = set()
        self._reject_tasks: set[asyncio.Task[None]] = set()

    @property
    def requested_port(self) -> int:
        """Port requested at construction (may be ``0`` for ephemeral binding)."""
        return self._requested_port

    @property
    def actual_port(self) -> int | None:
        """Actual bound TCP port while running, or ``None`` when stopped."""
        return self._actual_port

    @property
    def base_url(self) -> str:
        """Base HTTP URL for this server."""
        port = self._actual_port if self._actual_port is not None else self._requested_port
        return f"http://{_format_host_for_url(self.host)}:{port}"

    @property
    def subtitle_ws_url(self) -> str:
        """WebSocket URL pointing to the configured OBS subtitle broadcaster."""
        return f"ws://{_format_host_for_url(self.subtitle_host)}:{self.subtitle_port}"

    @property
    def obs_subtitle_url(self) -> str:
        """HTTP URL serving the transparent OBS Browser Source subtitle page."""
        return f"{self.base_url}/obs-subtitle"

    @property
    def is_running(self) -> bool:
        """Whether the HTTP server socket is actively listening."""
        return self._server is not None

    @property
    def _extra_secrets(self) -> tuple[str, ...]:
        return (self._auth_token,) if self._auth_token else ()

    async def __aenter__(self) -> WebDebugServer:
        await self.start()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.stop()

    async def start(self) -> None:
        """Bind and start serving local HTTP requests."""
        if self._server is not None:
            return
        self._server = await asyncio.start_server(
            self._accept_client,
            self.host,
            self._requested_port,
        )
        sockets = self._server.sockets
        if not sockets:
            await self.stop()
            raise RuntimeError("WebDebugServer failed to bind a socket.")
        self._actual_port = int(sockets[0].getsockname()[1])
        logger.debug("WebDebugServer listening at %s", self.base_url)

    async def stop(self) -> None:
        """Close the listener socket and drain/cancel all active client tasks."""
        server = self._server
        self._server = None
        self._actual_port = None

        if server is not None:
            server.close()

        tasks = list(self._client_tasks) + list(self._reject_tasks)
        self._client_tasks.clear()
        self._reject_tasks.clear()
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        if server is not None:
            await server.wait_closed()

    def _accept_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        if len(self._client_tasks) >= self.max_concurrent_clients:
            if len(self._reject_tasks) >= self.max_concurrent_clients:
                writer.close()
                return
            task = asyncio.create_task(self._reject_busy(reader, writer))
            self._reject_tasks.add(task)
            task.add_done_callback(self._reject_tasks.discard)
            return
        task = asyncio.create_task(self._handle_client(reader, writer))
        self._client_tasks.add(task)
        task.add_done_callback(self._client_tasks.discard)

    async def _reject_busy(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            await self._send_json(
                writer,
                HTTPStatus.SERVICE_UNAVAILABLE,
                {"ok": False, "error": "Too many concurrent connections"},
            )
            if writer.can_write_eof():
                with contextlib.suppress(ConnectionError, OSError):
                    writer.write_eof()
            # Drain a small slice of inbound bytes so Windows TCP emits FIN instead of RST.
            with contextlib.suppress(TimeoutError, ConnectionError, OSError):
                await asyncio.wait_for(reader.read(4096), timeout=0.05)
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            await self._process_single_request(reader, writer)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("Unhandled error in WebDebugServer client task", exc_info=True)
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    async def _read_headers(
        self,
        reader: asyncio.StreamReader,
        *,
        deadline: float,
    ) -> tuple[bytes, bytes] | tuple[None, None]:
        loop = asyncio.get_running_loop()
        buffer = bytearray()
        while True:
            marker = buffer.find(b"\r\n\r\n")
            if marker != -1:
                header_bytes = bytes(buffer[:marker])
                leftover = bytes(buffer[marker + 4 :])
                return header_bytes, leftover
            if len(buffer) > self.max_header_bytes:
                return None, None
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError("Header read deadline exceeded")
            chunk = await asyncio.wait_for(
                reader.read(min(4096, self.max_header_bytes - len(buffer) + 1)),
                timeout=remaining,
            )
            if not chunk:
                return b"", b""
            buffer.extend(chunk)
            if len(buffer) > self.max_header_bytes and buffer.find(b"\r\n\r\n") == -1:
                return None, None

    async def _process_single_request(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        deadline = asyncio.get_running_loop().time() + self.read_timeout
        try:
            raw_headers, leftover = await self._read_headers(reader, deadline=deadline)
        except TimeoutError:
            await self._send_json(
                writer,
                HTTPStatus.REQUEST_TIMEOUT,
                {"ok": False, "error": "Timeout"},
            )
            return

        if raw_headers is None:
            await self._send_json(
                writer,
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"ok": False, "error": "Request headers too large"},
            )
            return
        if not raw_headers:
            return

        try:
            header_text = raw_headers.decode("latin-1")
        except UnicodeDecodeError:
            await self._send_json(
                writer,
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": "Bad headers"},
            )
            return

        lines = header_text.split("\r\n")
        request_line = lines[0].strip()
        parts = request_line.split(" ")
        if len(parts) != 3:
            await self._send_json(
                writer,
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": "Malformed request line"},
            )
            return

        method, raw_target, version = parts
        if version not in ("HTTP/1.0", "HTTP/1.1") or not raw_target.startswith("/"):
            await self._send_json(
                writer,
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": "Unsupported HTTP request"},
            )
            return

        headers: dict[str, str] = {}
        for line in lines[1:]:
            if ":" not in line:
                await self._send_json(
                    writer,
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "error": "Malformed header line"},
                )
                return
            name, value = line.split(":", 1)
            key = name.strip().lower()
            val = value.strip()
            if key == "content-length" and key in headers and headers[key] != val:
                await self._send_json(
                    writer,
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "error": "Conflicting Content-Length headers"},
                )
                return
            headers[key] = val

        if "transfer-encoding" in headers:
            await self._send_json(
                writer,
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": "Transfer-Encoding is not supported"},
            )
            return

        content_length = 0
        if "content-length" in headers:
            raw_len = headers["content-length"]
            if not (raw_len.isascii() and raw_len.isdigit()):
                await self._send_json(
                    writer,
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "error": "Invalid Content-Length"},
                )
                return
            content_length = int(raw_len)
            if content_length > self.max_body_bytes:
                await self._send_json(
                    writer,
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"ok": False, "error": "Payload too large"},
                )
                return

        try:
            body = await self._read_body(
                reader,
                leftover or b"",
                content_length,
                deadline=deadline,
            )
        except TimeoutError:
            await self._send_json(
                writer,
                HTTPStatus.REQUEST_TIMEOUT,
                {"ok": False, "error": "Timeout"},
            )
            return
        if body is None:
            await self._send_json(
                writer,
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": "Incomplete request body"},
            )
            return

        parsed_url = urlsplit(raw_target)
        path = parsed_url.path or "/"
        query_params = parse_qs(parsed_url.query, keep_blank_values=False)

        allowed_method = _ROUTE_METHODS.get(path)
        if allowed_method is None:
            await self._send_json(writer, HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})
            return
        if method != allowed_method:
            await self._send_json(
                writer,
                HTTPStatus.METHOD_NOT_ALLOWED,
                {"ok": False, "error": "Method not allowed"},
                extra_headers={"Allow": allowed_method},
            )
            return

        if path == "/":
            html = render_debug_console_html(auth_required=self._auth_token is not None)
            await self._send_html(writer, HTTPStatus.OK, html)
            return

        if path == "/obs-subtitle":
            html = _render_obs_subtitle_with_overrides(
                ws_url=self.subtitle_ws_url,
                query_params=query_params,
            )
            await self._send_html(writer, HTTPStatus.OK, html)
            return

        if path == "/api/status":
            await self._handle_status(writer)
            return

        if path == "/api/action":
            await self._handle_action(writer, headers, body)
            return

    async def _read_body(
        self,
        reader: asyncio.StreamReader,
        leftover: bytes,
        content_length: int,
        *,
        deadline: float,
    ) -> bytes | None:
        if content_length == 0:
            return b""
        if len(leftover) >= content_length:
            return leftover[:content_length]
        remaining = content_length - len(leftover)
        time_left = deadline - asyncio.get_running_loop().time()
        if time_left <= 0:
            raise TimeoutError("Body read deadline exceeded")
        try:
            rest = await asyncio.wait_for(reader.readexactly(remaining), timeout=time_left)
        except asyncio.IncompleteReadError:
            return None
        return leftover + rest

    def _is_authorized(self, headers: dict[str, str]) -> bool:
        if self._auth_token is None:
            return True
        auth_header = headers.get("authorization", "")
        parts = auth_header.split(None, 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return False
        provided = parts[1].strip()
        if not provided:
            return False
        return hmac.compare_digest(
            provided.encode("utf-8"),
            self._auth_token.encode("utf-8"),
        )

    async def _handle_status(self, writer: asyncio.StreamWriter) -> None:
        status_payload: Any = {}
        if self._status_provider is not None:
            try:
                raw = self._status_provider()
                if inspect.isawaitable(raw):
                    raw = await raw
                status_payload = _sanitize_value(raw, extra_secrets=self._extra_secrets)
            except Exception as exc:
                safe_err = _sanitize_text(str(exc), extra_secrets=self._extra_secrets)
                logger.warning("WebDebugServer status_provider failed: %s", safe_err)
                await self._send_json(
                    writer,
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"ok": False, "error": f"Status provider error: {safe_err}"},
                )
                return
        await self._send_json(
            writer,
            HTTPStatus.OK,
            {
                "ok": True,
                "subtitle_ws_url": self.subtitle_ws_url,
                "status": status_payload,
            },
        )

    async def _handle_action(
        self,
        writer: asyncio.StreamWriter,
        headers: dict[str, str],
        body: bytes,
    ) -> None:
        if not self._is_authorized(headers):
            await self._send_json(
                writer,
                HTTPStatus.UNAUTHORIZED,
                {"ok": False, "error": "Unauthorized"},
                extra_headers={"WWW-Authenticate": "Bearer"},
            )
            return

        media_type = headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if media_type != "application/json":
            await self._send_json(
                writer,
                HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                {"ok": False, "error": "Content-Type must be application/json"},
            )
            return

        if not body:
            await self._send_json(
                writer,
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": "Empty JSON body"},
            )
            return

        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            await self._send_json(
                writer,
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": "Invalid JSON body"},
            )
            return

        if not isinstance(payload, dict):
            await self._send_json(
                writer,
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": "JSON body must be an object"},
            )
            return

        action = payload.get("action")
        if not isinstance(action, str) or action not in VALID_ACTIONS:
            await self._send_json(
                writer,
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": "Unsupported action"},
            )
            return

        if self._action_handler is None:
            await self._send_json(
                writer,
                HTTPStatus.NOT_IMPLEMENTED,
                {"ok": False, "error": "No action handler configured"},
            )
            return

        try:
            result = self._action_handler(payload)
            if inspect.isawaitable(result):
                result = await result
        except (ValueError, TypeError) as exc:
            safe_err = _sanitize_text(str(exc), extra_secrets=self._extra_secrets)
            await self._send_json(
                writer,
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": safe_err},
            )
            return
        except Exception as exc:
            safe_err = _sanitize_text(str(exc), extra_secrets=self._extra_secrets)
            logger.warning("WebDebugServer action_handler failed: %s", safe_err)
            await self._send_json(
                writer,
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"ok": False, "error": f"Action failed: {safe_err}"},
            )
            return

        await self._send_json(
            writer,
            HTTPStatus.OK,
            {
                "ok": True,
                "result": _sanitize_value(result, extra_secrets=self._extra_secrets),
            },
        )

    async def _send_html(
        self,
        writer: asyncio.StreamWriter,
        status: HTTPStatus,
        html: str,
    ) -> None:
        csp = (
            "default-src 'none'; "
            "script-src 'unsafe-inline'; "
            "style-src 'unsafe-inline'; "
            "connect-src 'self' ws: wss:; "
            "img-src 'self' data:;"
        )
        await self._send_response(
            writer,
            status,
            html.encode("utf-8"),
            content_type="text/html; charset=utf-8",
            extra_headers={
                "Content-Security-Policy": csp,
                "Cache-Control": "no-store",
            },
        )

    async def _send_json(
        self,
        writer: asyncio.StreamWriter,
        status: HTTPStatus,
        payload: dict[str, Any],
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        headers = {"Cache-Control": "no-store"}
        if extra_headers:
            headers.update(extra_headers)
        await self._send_response(
            writer,
            status,
            body,
            content_type="application/json; charset=utf-8",
            extra_headers=headers,
        )

    async def _send_response(
        self,
        writer: asyncio.StreamWriter,
        status: HTTPStatus,
        body: bytes,
        *,
        content_type: str,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        header_lines = [
            f"HTTP/1.1 {status.value} {status.phrase}",
            f"Content-Type: {content_type}",
            f"Content-Length: {len(body)}",
            "Connection: close",
            "X-Content-Type-Options: nosniff",
            "X-Frame-Options: SAMEORIGIN",
            "Referrer-Policy: no-referrer",
        ]
        if extra_headers:
            for key, value in extra_headers.items():
                header_lines.append(f"{key}: {value}")
        raw_head = ("\r\n".join(header_lines) + "\r\n\r\n").encode("latin-1")
        with contextlib.suppress(ConnectionError, OSError):
            writer.write(raw_head)
            writer.write(body)
            await writer.drain()


__all__ = [
    "VALID_ACTIONS",
    "WebDebugServer",
    "render_debug_console_html",
]
