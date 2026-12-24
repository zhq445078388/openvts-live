"""Local offline Web Debug Console and OBS subtitle HTTP server."""

from openvts_live.web.debug_server import (
    VALID_ACTIONS,
    WebDebugServer,
    render_debug_console_html,
)

__all__ = [
    "VALID_ACTIONS",
    "WebDebugServer",
    "render_debug_console_html",
]
