"""Turn raw technical errors into short plain-Chinese guidance for non-technical users.

Raw text should still go to logs / tooltips; only the friendly line goes into primary UI.
"""

from __future__ import annotations

import re

_CJK_RE = re.compile(r"[㐀-鿿]")
_HTTP_CODE_RE = re.compile(
    r"(?:\b(?:http|status(?:[\s_]*code)?|error[\s_]*code|code)\s*[:=]?\s*([1-5]\d\d)\b)"
    r"|(?:\b([1-5]\d\d)\s+(?:unauthorized|forbidden|not\s+found|too\s+many|payment"
    r"|internal|bad\s+gateway|service\s+unavailable|gateway|鉴权))",
    re.I,
)
_LLM_ENVELOPE_RE = re.compile(
    r"^(?:LLM\s+(?:network|API)\s+error(?:\s+HTTP\s+\d+)?(?:\s*\([^)]*\))?:\s*)+",
    re.I,
)
_TECH_JARGON_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:winerror\s*\d*|errno\s*\d*|http\s*\d*|llm|traceback"
    r"|exception|openai_chat|anthropic|httpx|urllib|ssl|socket|connecterror"
    r"|bearer|sk-[a-z0-9_-]{6,})(?![A-Za-z0-9_])",
    re.I,
)
_WINERROR_TIMEOUT_RE = re.compile(r"winerror\s*10060", re.I)
_WINERROR_NETWORK_RE = re.compile(r"winerror\s*(?:10061|10054|11001)", re.I)
_SECRET_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(?<![A-Za-z0-9_])bearer\s+[^\s\"',;&]+"), "[REDACTED]"),
    (re.compile(r"(?i)(?<![A-Za-z0-9_])sk-[A-Za-z0-9_-]{6,}(?![A-Za-z0-9_])"), "[REDACTED]"),
    (
        re.compile(
            r"(?i)(?<![A-Za-z0-9_])((?:api[_-]?key|access_token|token|password|secret)"
            r"\s*[:=]\s*[\"']?)[^\s\"',;&]+"
        ),
        r"\1[REDACTED]",
    ),
    (re.compile(r"(?i)([?&](?:api_?key|key|token|secret)=)[^&\s]+"), r"\1[REDACTED]"),
)


def _redact_secrets(text: str) -> str:
    redacted = text
    for pattern, repl in _SECRET_REDACTION_PATTERNS:
        redacted = pattern.sub(repl, redacted)
    return redacted

FALLBACK_ZH = "出了点问题（详情已写入日志）"
VAULT_NAME_RULE_ZH = '名称里不能有 / \\ : * ? " < > | 这些符号，也不能以点开头'


def _http_status(text: str) -> int | None:
    for m in _HTTP_CODE_RE.finditer(text):
        code = int(next(g for g in m.groups() if g))
        if code in (400, 401, 402, 403, 404, 408, 409, 413, 422, 429) or 500 <= code <= 504:
            return code
    return None


def friendly_error_zh(error: object, *, fallback: str = FALLBACK_ZH) -> str:
    """Map an exception or raw message to a one-line plain-Chinese explanation.

    Messages that are already Chinese (and free of obvious jargon) pass through unchanged.
    """
    exc_name = type(error).__name__ if isinstance(error, BaseException) else ""
    raw = str(error or "").strip()
    text = " ".join(raw.split())
    stripped = _LLM_ENVELOPE_RE.sub("", text).strip()
    safe_stripped = _redact_secrets(stripped)
    low = f"{exc_name} {text}".lower()

    if "unsafe vault name" in low or "vault name" in low:
        if "empty" in low:
            return "名称不能为空"
        if "reserved windows device name" in low:
            return "这个名称是系统保留字（如 CON、NUL、COM1），请换一个"
        return VAULT_NAME_RULE_ZH

    code = _http_status(text)
    if code in (401, 403) or any(
        k in low for k in ("unauthorized", "invalid api key", "invalid_api_key", "authentication")
    ):
        return "密钥不对或已过期，请重新复制粘贴"
    if code == 402 or "insufficient_quota" in low or "quota" in low or "billing" in low:
        return "额度用完了，请到服务商官网充值或换一个密钥"
    if code == 429 or "rate limit" in low or "too many requests" in low:
        return "请求太频繁，稍后再试"
    if code == 404 or "model_not_found" in low or "does not exist" in low:
        return "找不到这个模型，请从下拉框里选一个"
    if code is not None and code >= 500:
        return "服务商那边暂时出错了，稍后再试"
    if _WINERROR_TIMEOUT_RE.search(low) or any(
        k in low for k in ("timeout", "timed out", "readtimeout", "connecttimeout")
    ):
        return "连接超时，请检查网络或接口地址"
    if _WINERROR_NETWORK_RE.search(low) or any(
        k in low
        for k in (
            "connecterror",
            "connection refused",
            "connectionrefused",
            "all connection attempts failed",
            "actively refused",
            "failed to establish",
            "name or service not known",
            "getaddrinfo",
            "nodename nor servname",
            "network is unreachable",
            "network error",
            "connection reset",
            "sslerror",
            "certificate verify failed",
            "目标计算机积极拒绝",
            "无法连接",
        )
    ):
        return "连不上服务器，请检查网络或接口地址"
    if "proxy" in low or any(k in low for k in ("代理失败", "代理连接", "代理错误")):
        return "代理连接失败，请检查代理设置或网络"
    if code == 400:
        if (
            safe_stripped
            and _CJK_RE.search(safe_stripped)
            and not _TECH_JARGON_RE.search(safe_stripped)
        ):
            return f"请求参数或模型名有误：{safe_stripped}"
        return "请求参数或模型名有误，请检查模型名称和接口配置"
    if exc_name == "FileNotFoundError" and any(
        k in low for k in ("pwsh", "powershell", "winerror 2", "no such file")
    ):
        return "缺少安装工具，请重新安装本软件"
    if exc_name in ("ModuleNotFoundError", "ImportError") or "no module named" in low:
        return "缺少运行组件，请先安装或修复语音组件"
    if exc_name == "PermissionError" or "permission denied" in low or "access is denied" in low:
        return "没有写入权限，请换个文件夹或用管理员身份运行"
    if "no space left" in low or "disk full" in low or "errno 28" in low:
        return "磁盘空间不足，请清理后再试"

    if (
        safe_stripped
        and _CJK_RE.search(safe_stripped)
        and not _TECH_JARGON_RE.search(safe_stripped)
    ):
        return safe_stripped
    return fallback


def friendly_name_error_zh(error: object) -> str:
    """Friendly name-validation text that always keeps the 「名称不可用」 prefix."""
    return f"名称不可用：{friendly_error_zh(error, fallback=VAULT_NAME_RULE_ZH)}"


__all__ = [
    "FALLBACK_ZH",
    "VAULT_NAME_RULE_ZH",
    "friendly_error_zh",
    "friendly_name_error_zh",
]
