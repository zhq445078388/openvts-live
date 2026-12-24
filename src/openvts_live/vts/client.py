"""Async WebSocket client for VTube Studio Public API v1.0."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, WebSocketException

from openvts_live.models.config import VTSConfig
from openvts_live.models.vts import (
    VTSExpressionInfo,
    VTSHotkeyInfo,
    VTSParameterSpec,
    VTSParameterValue,
)

logger = logging.getLogger(__name__)

API_NAME = "VTubeStudioPublicAPI"
API_VERSION = "1.0"
DEFAULT_PLUGIN_NAME = "OpenVTS-Live"
DEFAULT_PLUGIN_DEVELOPER = "OpenVTS-Live Contributors"


class VTSError(RuntimeError):
    """Base exception for VTube Studio client errors."""


class VTSConnectionError(VTSError):
    """Raised when the WebSocket connection is unavailable or closes unexpectedly."""


class VTSAuthenticationError(VTSError):
    """Raised when plugin token acquisition or authentication fails."""


class VTSAPIError(VTSError):
    """Raised when VTube Studio responds with ``messageType == 'APIError'``."""

    def __init__(self, error_id: int | None, message: str) -> None:
        self.error_id = error_id
        self.api_message = message
        super().__init__(f"VTS APIError ({error_id}): {message}")


@dataclass(slots=True)
class VTSInputParameterList:
    """Structured result from ``InputParameterListRequest``."""

    default_ids: set[str] = field(default_factory=set)
    custom_ids: set[str] = field(default_factory=set)
    custom_owners: dict[str, str] = field(default_factory=dict)
    specs: list[VTSParameterSpec] = field(default_factory=list)

    @property
    def all_ids(self) -> set[str]:
        """Union of default and custom parameter IDs."""
        return self.default_ids | self.custom_ids

    def bounds_map(self) -> dict[str, tuple[float, float]]:
        """Map parameter name to ``(min, max)`` range discovered from VTS."""
        return {spec.name: (spec.min, spec.max) for spec in self.specs}


def _write_token_atomic(path: Path, token: str) -> None:
    """Persist an auth token atomically without logging its contents."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp_path.write_text(token, encoding="utf-8")
    # Windows filesystems may ignore POSIX chmod modes.
    with contextlib.suppress(OSError):
        os.chmod(tmp_path, 0o600)
    os.replace(tmp_path, path)


class VTSClient:
    """Async WebSocket client speaking VTube Studio Public API v1.0.

    Requests are correlated via unique ``requestID`` values resolved by a
    background receive loop, supporting concurrent in-flight requests and
    per-request timeouts.
    """

    def __init__(
        self,
        config: VTSConfig | None = None,
        *,
        host: str | None = None,
        port: int | None = None,
        plugin_name: str | None = None,
        plugin_developer: str | None = None,
        token_path: str | Path | None = None,
        timeout_seconds: float | None = None,
        auto_reconnect: bool | None = None,
    ) -> None:
        if config is not None:
            resolved_host = host if host is not None else config.host
            resolved_port = port if port is not None else config.port
            resolved_plugin_name = plugin_name if plugin_name is not None else config.plugin_name
            resolved_developer = (
                plugin_developer if plugin_developer is not None else config.plugin_developer
            )
            resolved_token_path = Path(token_path) if token_path is not None else Path(
                config.token_path
            )
            resolved_timeout = (
                timeout_seconds if timeout_seconds is not None else config.timeout_seconds
            )
            resolved_auto_reconnect = (
                auto_reconnect if auto_reconnect is not None else config.auto_reconnect
            )
        else:
            resolved_host = host if host is not None else "127.0.0.1"
            resolved_port = port if port is not None else 8001
            resolved_plugin_name = plugin_name if plugin_name is not None else DEFAULT_PLUGIN_NAME
            resolved_developer = (
                plugin_developer if plugin_developer is not None else DEFAULT_PLUGIN_DEVELOPER
            )
            resolved_token_path = (
                Path(token_path) if token_path is not None else Path("data/vts.token")
            )
            resolved_timeout = timeout_seconds if timeout_seconds is not None else 5.0
            resolved_auto_reconnect = auto_reconnect if auto_reconnect is not None else True

        self.host = resolved_host
        self.port = resolved_port
        self.plugin_name = resolved_plugin_name
        self.plugin_developer = resolved_developer
        self.token_path = resolved_token_path
        self.timeout_seconds = float(resolved_timeout)
        self.auto_reconnect = bool(resolved_auto_reconnect)

        self._ws: ClientConnection | None = None
        self._recv_task: asyncio.Task[None] | None = None
        self._pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._send_lock = asyncio.Lock()
        self._connect_lock = asyncio.Lock()
        self._connected = False
        self._authenticated = False
        self._connecting = False

    @property
    def uri(self) -> str:
        """WebSocket endpoint URI."""
        return f"ws://{self.host}:{self.port}"

    @property
    def is_connected(self) -> bool:
        """Whether the underlying WebSocket connection is open."""
        return self._connected and self._ws is not None

    @property
    def is_authenticated(self) -> bool:
        """Whether the current session is authenticated with VTube Studio."""
        return self.is_connected and self._authenticated

    @property
    def is_connecting(self) -> bool:
        """Whether a WebSocket connect/authenticate handshake is currently in flight."""
        return self._connecting

    async def __aenter__(self) -> VTSClient:
        await self.connect()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.close()

    async def connect(
        self,
        *,
        auto_authenticate: bool = True,
        open_timeout: float = 2.0,
        auth_timeout: float | None = None,
    ) -> None:
        """Open the WebSocket connection, start the receive loop, and optionally authenticate.

        Args:
            auto_authenticate: When True, immediately run :meth:`authenticate`.
            open_timeout: Fast timeout (seconds) for the TCP/WebSocket handshake.
            auth_timeout: Generous timeout (seconds) for ``AuthenticationTokenRequest``
                (defaults to ``30.0`` so first-time users can click Allow in VTS).
        """
        async with self._connect_lock:
            if self.is_connected and (self.is_authenticated or not auto_authenticate):
                return
            self._connecting = True
            try:
                if self._ws is not None:
                    await self.close()

                resolved_open_timeout = max(0.01, float(open_timeout))
                logger.info("Connecting to VTube Studio at %s", self.uri)
                try:
                    ws = await connect(
                        self.uri,
                        open_timeout=resolved_open_timeout,
                        close_timeout=min(resolved_open_timeout, 2.0),
                        ping_interval=20.0,
                        ping_timeout=20.0,
                    )
                except (OSError, TimeoutError, WebSocketException) as exc:
                    raise VTSConnectionError(
                        f"Failed to connect to VTube Studio at {self.uri}: {exc}"
                    ) from exc

                self._ws = ws
                self._connected = True
                self._authenticated = False
                self._recv_task = asyncio.create_task(
                    self._recv_loop(), name="vts-recv-loop"
                )

                if auto_authenticate:
                    try:
                        await self.authenticate(timeout=auth_timeout)
                    except BaseException:
                        await self.close()
                        raise
            finally:
                self._connecting = False

    async def close(self) -> None:
        """Close the WebSocket connection and fail any pending requests cleanly."""
        self._connected = False
        self._authenticated = False

        recv_task = self._recv_task
        self._recv_task = None
        if recv_task is not None:
            recv_task.cancel()
            try:
                await recv_task
            except asyncio.CancelledError:
                pass
            except Exception as exc:  # pragma: no cover - defensive cleanup
                logger.debug("VTS receive task exited with error during close: %s", exc)

        ws = self._ws
        self._ws = None
        if ws is not None:
            try:
                await ws.close()
            except Exception as exc:  # pragma: no cover - defensive cleanup
                logger.debug("Ignoring error while closing VTS WebSocket: %s", exc)

        self._fail_pending(VTSConnectionError("VTube Studio connection closed."))

    def _fail_pending(self, exc: BaseException) -> None:
        for req_id, future in list(self._pending.items()):
            self._pending.pop(req_id, None)
            if future.done() or future.cancelled():
                continue
            future.set_exception(exc)
            # Mark exception as retrieved so abandoned waiters don't trigger
            # asyncio "Future exception was never retrieved" warnings; active
            # waiters still receive ``exc`` when they await the future.
            future.exception()

    async def _recv_loop(self) -> None:
        ws = self._ws
        if ws is None:
            return
        try:
            async for raw in ws:
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                try:
                    message = json.loads(raw)
                except json.JSONDecodeError:
                    logger.warning("Ignoring malformed JSON message from VTS.")
                    continue
                if not isinstance(message, dict):
                    continue
                req_id = message.get("requestID")
                if not isinstance(req_id, str):
                    logger.debug("Ignoring unsolicited VTS event: %s", message.get("messageType"))
                    continue
                future = self._pending.pop(req_id, None)
                if future is not None and not future.done():
                    future.set_result(message)
        except asyncio.CancelledError:
            raise
        except ConnectionClosed as exc:
            logger.info("VTube Studio connection closed: code=%s", exc.code)
            self._connected = False
            self._authenticated = False
            self._fail_pending(VTSConnectionError(f"VTS WebSocket closed: {exc}"))
        except Exception as exc:
            logger.warning("VTube Studio receive loop terminated unexpectedly: %s", exc)
            self._connected = False
            self._authenticated = False
            self._fail_pending(VTSConnectionError(f"VTS receive loop error: {exc}"))

    async def request(
        self,
        message_type: str,
        data: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Send a VTS Public API v1.0 request and return the response ``data`` dict."""
        if not self.is_connected or self._ws is None:
            raise VTSConnectionError("Not connected to VTube Studio.")

        req_id = f"openvts-{uuid.uuid4().hex}"
        payload: dict[str, Any] = {
            "apiName": API_NAME,
            "apiVersion": API_VERSION,
            "requestID": req_id,
            "messageType": message_type,
        }
        if data is not None:
            payload["data"] = data

        loop = asyncio.get_running_loop()
        future: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[req_id] = future

        encoded = json.dumps(payload, ensure_ascii=False)
        wait_timeout = self.timeout_seconds if timeout is None else float(timeout)

        try:
            async with self._send_lock:
                if self._ws is None:
                    raise VTSConnectionError("Not connected to VTube Studio.")
                await self._ws.send(encoded)
            response = await asyncio.wait_for(future, timeout=wait_timeout)
        except TimeoutError as exc:
            raise VTSConnectionError(
                f"Timed out waiting for VTS response to {message_type} after {wait_timeout:.2f}s"
            ) from exc
        except ConnectionClosed as exc:
            self._connected = False
            self._authenticated = False
            raise VTSConnectionError(
                f"Connection closed while sending {message_type}: {exc}"
            ) from exc
        finally:
            self._pending.pop(req_id, None)

        resp_type = response.get("messageType")
        resp_data = response.get("data")
        if not isinstance(resp_data, dict):
            resp_data = {}

        if resp_type == "APIError":
            raise VTSAPIError(
                error_id=resp_data.get("errorID"),
                message=str(resp_data.get("message", "Unknown VTS API error")),
            )
        return resp_data

    def _load_saved_token(self) -> str | None:
        if not self.token_path.is_file():
            return None
        try:
            token = self.token_path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            logger.warning("Failed to read VTS token file %s: %s", self.token_path, exc)
            return None
        return token or None

    async def _try_authenticate_token(self, token: str) -> tuple[bool, str]:
        data = await self.request(
            "AuthenticationRequest",
            {
                "pluginName": self.plugin_name,
                "pluginDeveloper": self.plugin_developer,
                "authenticationToken": token,
            },
        )
        ok = bool(data.get("authenticated"))
        reason = str(data.get("reason", ""))
        return ok, reason

    async def authenticate(self, *, timeout: float | None = None) -> None:
        """Authenticate using a saved token if valid, else request and persist a new one."""
        resolved_auth_timeout = 30.0 if timeout is None else max(0.05, float(timeout))
        saved_token = self._load_saved_token()
        if saved_token is not None:
            logger.info("Attempting VTS authentication using stored token at %s", self.token_path)
            try:
                ok, reason = await self._try_authenticate_token(saved_token)
            except VTSAPIError as exc:
                logger.warning("Stored VTS token rejected (%s); requesting new token.", exc)
                ok = False
                reason = exc.api_message
            if ok:
                self._authenticated = True
                logger.info("Authenticated with VTube Studio using stored token.")
                return
            logger.warning(
                "Stored VTS token was not accepted (reason=%s); requesting a new token.",
                reason or "rejected",
            )

        logger.info("Requesting new VTube Studio auth token for plugin '%s'.", self.plugin_name)
        token_data = await self.request(
            "AuthenticationTokenRequest",
            {
                "pluginName": self.plugin_name,
                "pluginDeveloper": self.plugin_developer,
            },
            timeout=resolved_auth_timeout,
        )
        new_token = str(token_data.get("authenticationToken") or "").strip()
        if not new_token:
            raise VTSAuthenticationError(
                "VTube Studio returned an empty authenticationToken."
            )

        _write_token_atomic(self.token_path, new_token)
        logger.info("Saved new VTube Studio auth token to %s.", self.token_path)

        ok, reason = await self._try_authenticate_token(new_token)
        if not ok:
            raise VTSAuthenticationError(
                f"VTube Studio authentication failed after token issuance: {reason or 'unknown'}"
            )
        self._authenticated = True
        logger.info("Authenticated with VTube Studio.")

    async def get_current_model(self) -> dict[str, Any]:
        """Query metadata for the currently loaded Live2D model."""
        return await self.request("CurrentModelRequest")

    async def get_input_parameters(self, timeout: float = 5.0) -> VTSInputParameterList:
        """Query default/custom input parameters including plugin ownership metadata."""
        data = await self.request("InputParameterListRequest", timeout=timeout)
        default_ids: set[str] = set()
        custom_ids: set[str] = set()
        custom_owners: dict[str, str] = {}
        specs: list[VTSParameterSpec] = []

        for group_key, is_custom in (("defaultParameters", False), ("customParameters", True)):
            raw_list = data.get(group_key) or []
            if not isinstance(raw_list, list):
                continue
            for item in raw_list:
                if not isinstance(item, dict) or "name" not in item:
                    continue
                name = str(item["name"])
                owner = str(item.get("addedBy") or item.get("CreatedBy") or "").strip()
                added_flag = bool(item.get("added", is_custom))
                if is_custom:
                    custom_ids.add(name)
                    if owner:
                        custom_owners[name] = owner
                else:
                    default_ids.add(name)
                specs.append(
                    VTSParameterSpec(
                        name=name,
                        min=float(item.get("min", 0.0)),
                        max=float(item.get("max", 1.0)),
                        default_value=float(item.get("defaultValue", 0.0)),
                        value=float(item["value"]) if item.get("value") is not None else None,
                        added=added_flag,
                        added_by=owner,
                        explanation=str(item.get("explanation", "")),
                    )
                )
        return VTSInputParameterList(
            default_ids=default_ids,
            custom_ids=custom_ids,
            custom_owners=custom_owners,
            specs=specs,
        )

    async def list_input_parameters(self) -> list[VTSParameterSpec]:
        """Return default and custom input parameters available on the current model."""
        return (await self.get_input_parameters()).specs

    async def create_custom_parameter(
        self,
        name: str,
        *,
        min_value: float,
        max_value: float,
        default_value: float = 0.0,
        explanation: str = "",
        timeout: float = 5.0,
    ) -> bool:
        """Create a custom input parameter via ``ParameterCreationRequest``.

        Returns ``True`` when created successfully, or ``False`` (with a warning
        logged to ``stderr``) if the parameter already exists or the API rejects
        the request. Never raises unhandled exceptions into the 60Hz loop.
        """
        param_name = name.strip()
        if not param_name:
            logger.warning("Refusing to create custom VTS parameter with an empty name.")
            return False
        payload = {
            "parameterName": param_name,
            "explanation": explanation or param_name,
            "min": float(min_value),
            "max": float(max_value),
            "defaultValue": float(default_value),
        }
        try:
            await self.request("ParameterCreationRequest", payload, timeout=timeout)
            return True
        except VTSAPIError as exc:
            logger.warning(
                "Could not create VTS custom parameter '%s' (%s); continuing without overwriting.",
                param_name,
                exc,
            )
            return False
        except Exception as exc:
            logger.warning(
                "Failed to send ParameterCreationRequest for '%s': %s",
                param_name,
                exc,
            )
            return False

    async def list_hotkeys(self) -> list[VTSHotkeyInfo]:
        """Return hotkeys configured on the active model."""
        data = await self.request("HotkeysInCurrentModelRequest")
        raw_list = data.get("availableHotkeys") or []
        hotkeys: list[VTSHotkeyInfo] = []
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            hotkey_id = str(item.get("hotkeyID") or "")
            name = str(item.get("name") or "")
            if not hotkey_id and not name:
                continue
            hotkeys.append(
                VTSHotkeyInfo(
                    hotkey_id=hotkey_id,
                    name=name,
                    type=str(item.get("type") or ""),
                    file=str(item.get("file") or ""),
                    description=str(item.get("description") or ""),
                )
            )
        return hotkeys

    async def list_expressions(self) -> list[VTSExpressionInfo]:
        """Return expression files and active states on the current model."""
        data = await self.request("ExpressionStateRequest", {"details": True})
        raw_list = data.get("expressions") or []
        expressions: list[VTSExpressionInfo] = []
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            file_name = str(item.get("file") or "")
            name = str(item.get("name") or file_name)
            if not file_name and not name:
                continue
            expressions.append(
                VTSExpressionInfo(
                    name=name,
                    file=file_name,
                    active=bool(item.get("active", False)),
                )
            )
        return expressions

    async def activate_expression(
        self,
        expression_file: str,
        active: bool = True,
    ) -> dict[str, Any]:
        """Activate or deactivate a ``.exp3.json`` expression file."""
        return await self.request(
            "ExpressionActivationRequest",
            {"expressionFile": expression_file, "active": bool(active)},
        )

    async def trigger_hotkey(self, hotkey_id_or_name: str) -> dict[str, Any]:
        """Trigger a hotkey resolved by ID, exact name, or case-insensitive name."""
        target = hotkey_id_or_name.strip()
        if not target:
            raise ValueError("hotkey_id_or_name must be non-empty.")

        resolved_id = target
        hotkeys = await self.list_hotkeys()
        for hk in hotkeys:
            if hk.hotkey_id == target:
                resolved_id = hk.hotkey_id
                break
        else:
            for hk in hotkeys:
                if hk.name == target:
                    resolved_id = hk.hotkey_id
                    break
            else:
                target_lower = target.casefold()
                for hk in hotkeys:
                    if hk.name.casefold() == target_lower:
                        resolved_id = hk.hotkey_id
                        break

        return await self.request("HotkeyTriggerRequest", {"hotkeyID": resolved_id})

    async def move_model(
        self,
        x: float | None = None,
        y: float | None = None,
        rotation: float | None = None,
        size: float | None = None,
        duration: float = 0.5,
        relative: bool = True,
    ) -> dict[str, Any]:
        """Move, rotate, or resize the currently loaded VTube Studio model."""
        payload: dict[str, Any] = {
            "timeInSeconds": max(0.0, float(duration)),
            "valuesAreRelativeToModel": bool(relative),
        }
        if x is not None:
            payload["positionX"] = float(x)
        if y is not None:
            payload["positionY"] = float(y)
        if rotation is not None:
            payload["rotation"] = float(rotation)
        if size is not None:
            payload["size"] = float(size)
        return await self.request("MoveModelRequest", payload)

    async def inject_parameters(
        self,
        values: list[VTSParameterValue],
        *,
        face_found: bool = True,
        mode: str = "set",
        timeout: float = 0.8,
    ) -> dict[str, Any]:
        """Inject one frame of tracking parameter values into VTube Studio.

        Defaults to a sub-second ``timeout=0.8`` honoring VTube Studio's 1-second
        parameter injection rule so a stalled response cannot freeze the 60Hz loop.
        """
        if mode not in ("set", "add"):
            raise ValueError(f"Unsupported inject mode '{mode}'; expected 'set' or 'add'.")
        parameter_values = [
            {"id": item.id, "value": float(item.value), "weight": float(item.weight)}
            for item in values
        ]
        return await self.request(
            "InjectParameterDataRequest",
            {
                "faceFound": bool(face_found),
                "mode": mode,
                "parameterValues": parameter_values,
            },
            timeout=timeout,
        )


__all__ = [
    "API_NAME",
    "API_VERSION",
    "DEFAULT_PLUGIN_DEVELOPER",
    "DEFAULT_PLUGIN_NAME",
    "VTSAPIError",
    "VTSAuthenticationError",
    "VTSClient",
    "VTSConnectionError",
    "VTSError",
    "VTSInputParameterList",
]
