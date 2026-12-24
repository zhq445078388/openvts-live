"""OpenVTS-Live always-on MCP server package."""

from openvts_live.mcp_server.admin_providers import (
    ConfigAdminBackend,
    RepositoryConfigAdminBackend,
    RepositoryWorkspaceAssetBackend,
    StubConfigAdminBackend,
    StubWorkspaceAssetBackend,
    WorkspaceAssetBackend,
)
from openvts_live.mcp_server.protocols import (
    MemoryConsolidationBackend,
    PersonaEditProvider,
    RepositoryPersonaEditProvider,
    StubMemoryBackend,
    StubPersonaEditProvider,
    StubTTSBackend,
    StubVTSBackend,
    TTSBackend,
    VTSBackend,
)
from openvts_live.mcp_server.server import (
    create_mcp_server,
    create_streamable_http_app,
    run_stdio,
    run_streamable_http,
)

__all__ = [
    "ConfigAdminBackend",
    "MemoryConsolidationBackend",
    "PersonaEditProvider",
    "RepositoryConfigAdminBackend",
    "RepositoryPersonaEditProvider",
    "RepositoryWorkspaceAssetBackend",
    "StubConfigAdminBackend",
    "StubMemoryBackend",
    "StubPersonaEditProvider",
    "StubTTSBackend",
    "StubVTSBackend",
    "StubWorkspaceAssetBackend",
    "TTSBackend",
    "VTSBackend",
    "WorkspaceAssetBackend",
    "create_mcp_server",
    "create_streamable_http_app",
    "run_stdio",
    "run_streamable_http",
]
