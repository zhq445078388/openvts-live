"""In-process async Mock VTube Studio WebSocket server for offline testing."""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from openvts_live.vts.client import API_NAME, API_VERSION
from openvts_live.vts.primitives import DEFAULT_BASE_VALUES, PARAMETER_BOUNDS

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RecordedInjectFrame:
    """Single ``InjectParameterDataRequest`` recorded by ``MockVTSServer``."""

    timestamp: float
    face_found: bool
    mode: str
    values: dict[str, float]
    weights: dict[str, float] = field(default_factory=dict)


def _default_parameters() -> list[dict[str, Any]]:
    params: list[dict[str, Any]] = []
    for name, (lo, hi) in PARAMETER_BOUNDS.items():
        default_val = DEFAULT_BASE_VALUES.get(name, 0.0)
        params.append(
            {
                "name": name,
                "added": False,
                "value": default_val,
                "min": lo,
                "max": hi,
                "defaultValue": default_val,
            }
        )
    return params


def _default_custom_parameters() -> list[dict[str, Any]]:
    return [
        {
            "name": "CustomBlush",
            "added": True,
            "value": 0.0,
            "min": 0.0,
            "max": 1.0,
            "defaultValue": 0.0,
            "explanation": "Mock custom blush strength",
        },
        {
            "name": "CustomEarTwitch",
            "added": True,
            "value": 0.0,
            "min": -1.0,
            "max": 1.0,
            "defaultValue": 0.0,
            "explanation": "Mock custom ear twitch",
        },
    ]


class MockVTSServer:
    """Real async WebSocket server speaking VTube Studio Public API v1.0.

    Binds to ``127.0.0.1`` with port ``0`` by default so tests never collide on
    fixed ports. Records injected frames, hotkey triggers, expression toggles,
    and move requests for end-to-end assertions.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        model_id: str = "mock-model-001",
        model_name: str = "Hiyori Mock",
        hotkeys: list[dict[str, Any]] | None = None,
        expressions: list[dict[str, Any]] | None = None,
        default_parameters: list[dict[str, Any]] | None = None,
        custom_parameters: list[dict[str, Any]] | None = None,
        preseeded_custom_params: list[dict[str, Any]] | None = None,
        reject_foreign_custom_inject: bool = False,
    ) -> None:
        self.host = host
        self._requested_port = port
        self._bound_port: int | None = None
        self._server: Server | None = None
        self.reject_foreign_custom_inject = bool(reject_foreign_custom_inject)

        self.model_id = model_id
        self.model_name = model_name
        self.model_loaded = True
        self.model_position: dict[str, float] = {
            "positionX": 0.0,
            "positionY": 0.0,
            "rotation": 0.0,
            "size": 0.0,
        }

        self.default_parameters = (
            list(default_parameters) if default_parameters is not None else _default_parameters()
        )
        if preseeded_custom_params is not None:
            self.custom_parameters = [dict(item) for item in preseeded_custom_params]
        elif custom_parameters is not None:
            self.custom_parameters = [dict(item) for item in custom_parameters]
        else:
            self.custom_parameters = _default_custom_parameters()
        self.hotkeys: list[dict[str, Any]] = (
            list(hotkeys)
            if hotkeys is not None
            else [
                {
                    "name": "Wave",
                    "hotkeyID": "hk-wave-01",
                    "type": "TriggerAnimation",
                    "file": "wave.motion3.json",
                    "description": "Wave hello",
                },
                {
                    "name": "ToggleGlasses",
                    "hotkeyID": "hk-glasses-02",
                    "type": "ToggleExpression",
                    "file": "glasses.exp3.json",
                    "description": "Toggle glasses",
                },
            ]
        )
        self.expressions: list[dict[str, Any]] = (
            list(expressions)
            if expressions is not None
            else [
                {"name": "Blush", "file": "blush.exp3.json", "active": False},
                {"name": "HeartEyes", "file": "heart_eyes.exp3.json", "active": False},
            ]
        )

        self.valid_tokens: set[str] = set()
        self.token_request_count = 0
        self.auth_request_count = 0
        self.created_parameters: list[dict[str, Any]] = []
        self.inject_frames: list[RecordedInjectFrame] = []
        self.triggered_hotkeys: list[dict[str, Any]] = []
        self.expression_events: list[dict[str, Any]] = []
        self.move_requests: list[dict[str, Any]] = []
        self.raw_requests: list[dict[str, Any]] = []
        self.latest_parameters: dict[str, float] = dict(DEFAULT_BASE_VALUES)

    @property
    def port(self) -> int:
        """Actual bound TCP port (available after ``start()``)."""
        if self._bound_port is None:
            raise RuntimeError("MockVTSServer has not been started yet.")
        return self._bound_port

    @property
    def uri(self) -> str:
        """WebSocket URI for clients to connect to."""
        return f"ws://{self.host}:{self.port}"

    def revoke_token(self, token: str) -> None:
        """Invalidate a previously issued auth token to test re-authentication."""
        self.valid_tokens.discard(token)

    async def __aenter__(self) -> MockVTSServer:
        await self.start()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.stop()

    async def start(self) -> None:
        """Start listening on the configured host and port."""
        if self._server is not None:
            return
        self._server = await serve(self._handle_connection, self.host, self._requested_port)
        sockets = self._server.sockets
        if not sockets:
            raise RuntimeError("MockVTSServer failed to bind a socket.")
        sockname = sockets[0].getsockname()
        self._bound_port = int(sockname[1])
        logger.debug("MockVTSServer listening at %s", self.uri)

    async def stop(self) -> None:
        """Stop listening and close active connections."""
        server = self._server
        self._server = None
        if server is not None:
            server.close()
            await server.wait_closed()
        self._bound_port = None

    async def _handle_connection(self, ws: ServerConnection) -> None:
        authenticated = False
        plugin_name = ""
        try:
            async for raw in ws:
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                msg = json.loads(raw)
                self.raw_requests.append(msg)
                response, authenticated, plugin_name = self._dispatch_with_plugin(
                    msg,
                    authenticated,
                    plugin_name,
                )
                await ws.send(json.dumps(response, ensure_ascii=False))
        except ConnectionClosed:
            return

    def _envelope(self, request_id: str, message_type: str, data: dict[str, Any]) -> dict[str, Any]:
        return {
            "apiName": API_NAME,
            "apiVersion": API_VERSION,
            "timestamp": int(time.time() * 1000),
            "messageType": message_type,
            "requestID": request_id,
            "data": data,
        }

    def _error(self, request_id: str, error_id: int, message: str) -> dict[str, Any]:
        return self._envelope(request_id, "APIError", {"errorID": error_id, "message": message})

    def _dispatch(
        self,
        msg: dict[str, Any],
        authenticated: bool,
    ) -> tuple[dict[str, Any], bool]:
        """Backwards-compatible 2-tuple dispatcher used by custom test handlers."""
        resp, next_auth, _ = self._dispatch_with_plugin(msg, authenticated, "")
        return resp, next_auth

    def _dispatch_with_plugin(
        self,
        msg: dict[str, Any],
        authenticated: bool,
        plugin_name: str = "",
    ) -> tuple[dict[str, Any], bool, str]:
        req_id = str(msg.get("requestID", ""))
        msg_type = str(msg.get("messageType", ""))
        data = msg.get("data") or {}
        if not isinstance(data, dict):
            data = {}

        if msg_type == "AuthenticationTokenRequest":
            self.token_request_count += 1
            req_plugin = str(data.get("pluginName") or "").strip()
            plugin_dev = str(data.get("pluginDeveloper") or "").strip()
            if not req_plugin or not plugin_dev:
                return (
                    self._error(req_id, 50, "pluginName and pluginDeveloper are required."),
                    authenticated,
                    plugin_name,
                )
            token = f"mock-token-{self.token_request_count}-{uuid.uuid4().hex[:8]}"
            self.valid_tokens.add(token)
            return (
                self._envelope(
                    req_id,
                    "AuthenticationTokenResponse",
                    {"authenticationToken": token},
                ),
                authenticated,
                req_plugin,
            )

        if msg_type == "AuthenticationRequest":
            self.auth_request_count += 1
            token = str(data.get("authenticationToken") or "")
            req_plugin = str(data.get("pluginName") or plugin_name).strip()
            if token in self.valid_tokens:
                return (
                    self._envelope(
                        req_id,
                        "AuthenticationResponse",
                        {"authenticated": True, "reason": "Token valid."},
                    ),
                    True,
                    req_plugin,
                )
            return (
                self._envelope(
                    req_id,
                    "AuthenticationResponse",
                    {"authenticated": False, "reason": "Token invalid or revoked."},
                ),
                False,
                plugin_name,
            )

        if not authenticated:
            return (
                self._error(req_id, 8, "Session is not authenticated."),
                False,
                plugin_name,
            )

        resp = self._dispatch_authenticated(req_id, msg_type, data, plugin_name)
        return resp, True, plugin_name

    def _dispatch_authenticated(
        self,
        req_id: str,
        msg_type: str,
        data: dict[str, Any],
        plugin_name: str,
    ) -> dict[str, Any]:
        if msg_type == "CurrentModelRequest":
            return self._envelope(
                req_id,
                "CurrentModelResponse",
                {
                    "modelLoaded": self.model_loaded,
                    "modelName": self.model_name,
                    "modelID": self.model_id,
                    "vtsModelName": f"{self.model_name}.vtube.json",
                    "modelPosition": dict(self.model_position),
                },
            )

        if msg_type == "InputParameterListRequest":
            return self._envelope(
                req_id,
                "InputParameterListResponse",
                {
                    "modelLoaded": self.model_loaded,
                    "modelName": self.model_name,
                    "modelID": self.model_id,
                    "defaultParameters": self.default_parameters,
                    "customParameters": self.custom_parameters,
                },
            )

        if msg_type == "ParameterCreationRequest":
            param_name = str(data.get("parameterName") or "").strip()
            if not param_name:
                return self._error(req_id, 350, "parameterName is required.")
            existing_names = {
                str(item.get("name"))
                for item in (*self.default_parameters, *self.custom_parameters)
                if isinstance(item, dict) and "name" in item
            }
            if param_name in existing_names:
                return self._error(req_id, 352, f"Parameter already exists: {param_name}")
            default_val = float(data.get("defaultValue", 0.0))
            entry = {
                "name": param_name,
                "added": True,
                "addedBy": plugin_name or "OpenVTS-Live",
                "value": default_val,
                "min": float(data.get("min", 0.0)),
                "max": float(data.get("max", 1.0)),
                "defaultValue": default_val,
                "explanation": str(data.get("explanation") or param_name),
            }
            self.custom_parameters.append(entry)
            self.created_parameters.append(dict(entry))
            return self._envelope(
                req_id,
                "ParameterCreationResponse",
                {"parameterName": param_name},
            )

        if msg_type == "HotkeysInCurrentModelRequest":
            return self._envelope(
                req_id,
                "HotkeysInCurrentModelResponse",
                {
                    "modelLoaded": self.model_loaded,
                    "modelName": self.model_name,
                    "modelID": self.model_id,
                    "availableHotkeys": self.hotkeys,
                },
            )

        if msg_type == "HotkeyTriggerRequest":
            hotkey_id = str(data.get("hotkeyID") or "")
            match = next((hk for hk in self.hotkeys if hk.get("hotkeyID") == hotkey_id), None)
            if match is None:
                return self._error(req_id, 452, f"Hotkey ID not found: {hotkey_id}")
            self.triggered_hotkeys.append(
                {
                    "timestamp": time.monotonic(),
                    "hotkeyID": hotkey_id,
                    "name": match.get("name"),
                }
            )
            return self._envelope(req_id, "HotkeyTriggerResponse", {"hotkeyID": hotkey_id})

        if msg_type == "ExpressionStateRequest":
            return self._envelope(
                req_id,
                "ExpressionStateResponse",
                {
                    "modelLoaded": self.model_loaded,
                    "modelName": self.model_name,
                    "modelID": self.model_id,
                    "expressions": [dict(expr) for expr in self.expressions],
                },
            )

        if msg_type == "ExpressionActivationRequest":
            expr_file = str(data.get("expressionFile") or "")
            active = bool(data.get("active", True))
            for expr in self.expressions:
                if expr.get("file") == expr_file:
                    expr["active"] = active
                    break
            else:
                return self._error(req_id, 502, f"Expression file not found: {expr_file}")
            self.expression_events.append(
                {
                    "timestamp": time.monotonic(),
                    "expressionFile": expr_file,
                    "active": active,
                }
            )
            return self._envelope(req_id, "ExpressionActivationResponse", {})

        if msg_type == "MoveModelRequest":
            record = dict(data)
            record["timestamp"] = time.monotonic()
            self.move_requests.append(record)
            relative = bool(data.get("valuesAreRelativeToModel", True))
            for key in ("positionX", "positionY", "rotation", "size"):
                if key in data and data[key] is not None:
                    val = float(data[key])
                    if relative:
                        self.model_position[key] = self.model_position.get(key, 0.0) + val
                    else:
                        self.model_position[key] = val
            return self._envelope(req_id, "MoveModelResponse", {})

        if msg_type == "InjectParameterDataRequest":
            param_list = data.get("parameterValues") or []
            if self.reject_foreign_custom_inject:
                foreign_names = {
                    str(item.get("name"))
                    for item in self.custom_parameters
                    if isinstance(item, dict)
                    and item.get("addedBy")
                    and str(item.get("addedBy")) != plugin_name
                }
                rejected = [
                    str(item["id"])
                    for item in param_list
                    if isinstance(item, dict) and str(item.get("id", "")) in foreign_names
                ]
                if rejected:
                    return self._error(
                        req_id,
                        451,
                        f"Cannot inject foreign custom parameter(s): {', '.join(rejected)}",
                    )
            values: dict[str, float] = {}
            weights: dict[str, float] = {}
            for item in param_list:
                if not isinstance(item, dict) or "id" not in item:
                    continue
                pid = str(item["id"])
                val = float(item.get("value", 0.0))
                wt = float(item.get("weight", 1.0))
                values[pid] = val
                weights[pid] = wt
                self.latest_parameters[pid] = val
            self.inject_frames.append(
                RecordedInjectFrame(
                    timestamp=time.monotonic(),
                    face_found=bool(data.get("faceFound", False)),
                    mode=str(data.get("mode", "set")),
                    values=values,
                    weights=weights,
                )
            )
            return self._envelope(req_id, "InjectParameterDataResponse", {})

        return self._error(req_id, 1, f"Unsupported messageType: {msg_type}")


__all__ = ["MockVTSServer", "RecordedInjectFrame"]
