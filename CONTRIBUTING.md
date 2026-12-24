# Contributing to OpenVTS-Live

Thank you for contributing to **OpenVTS-Live**! This guide covers local development setup, quality checks, engineering constraints, and the pull request checklist.

## Development Setup

### Prerequisites

- Python **3.11+** (3.11 and 3.12 are tested in CI)
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`
- Git

### Clone & Install

```bash
git clone https://github.com/OpenVTS-Live/OpenVTS-Live.git
cd OpenVTS-Live

uv venv
uv pip install -e ".[desktop,audio,danmaku,dev]"
```

On headless Linux systems, install the Qt runtime libraries needed for offscreen PySide6 tests:

```bash
sudo apt-get update
sudo apt-get install -y libegl1 libxkbcommon0 libgl1 libdbus-1-3 libfontconfig1
```

## Running Verification Checks

Run all checks locally before opening a pull request:

```bash
# Lint & formatting checks
ruff check src tests

# Full test suite (offscreen Qt mode for GUI tests)
QT_QPA_PLATFORM=offscreen pytest -q

# CLI environment check without requiring a live VTube Studio instance
openvts-live doctor --skip-vts
```

On Windows PowerShell:

```powershell
$env:QT_QPA_PLATFORM="offscreen"
.venv\Scripts\pytest.exe -q
.venv\Scripts\ruff.exe check src tests
.venv\Scripts\openvts-live.exe doctor --skip-vts
```

## Engineering Guidelines

1. **Pure-CPU Local-First Core**: Core runtime features (TTS, VAD, STT, lip-sync, memory, 60Hz VTS parameter mixing) must run on pure CPU without requiring CUDA, ROCm, or Vulkan. GPU support may only ever be an optional plugin or backend.
2. **Non-Destructive VTube Studio Integration**: Never modify users' `.vtube.json` or VTube Studio config files. Support both `ios` (default) and `vbridger` tracking profiles cleanly.
3. **No Secret Leakage**:
   - Never commit `data/`, `.env`, API keys, cookies, or `vts.token` files.
   - Route user-facing URLs, errors, and CLI diagnostics containing potential credentials through `redact_secret()` from `openvts_live.llm.sniffer`.
   - Keep `mcp` `stdio` mode stdout completely clean — log exclusively to `stderr`.
4. **Loopback Defaults**: Bind local servers (MCP HTTP, OBS subtitle WebSocket, Web Debug Console) to `127.0.0.1` by default. Non-loopback exposure must remain opt-in and guarded appropriately.
5. **AGPL-3.0 Compatibility**: OpenVTS-Live is licensed under **GNU AGPL-3.0-or-later** ([LICENSE](LICENSE)). New dependencies must be license-compatible (e.g., MIT, BSD, Apache-2.0, LGPL, or GPL/AGPL-3.0-compatible). Avoid introducing proprietary or source-restricted dependencies into core extras.
6. **Platform Compliance & Voice Ethics**: Do not add anti-bot/CAPTCHA bypasses, automated scraping circumvention, or unauthorized voice-cloning features. See [SECURITY.md](SECURITY.md) for details.
7. **Minimal, Focused Changes**: Follow repository conventions (`line-length = 100`, Ruff rules `E, F, I, UP, B, SIM`, Python 3.11+ typing syntax). Add or update unit tests alongside behavioral changes.

## Pull Request Checklist

- [ ] Changes stay focused and include tests for new or changed behavior.
- [ ] `ruff check src tests` passes with zero errors.
- [ ] `QT_QPA_PLATFORM=offscreen pytest -q` passes.
- [ ] `openvts-live doctor --skip-vts` succeeds.
- [ ] No API keys, cookies, tokens, `data/` artifacts, or personal paths are included in the diff.
- [ ] Any new dependency is compatible with `AGPL-3.0-or-later` and documented in `pyproject.toml`.
- [ ] Documentation (`README.md`, `README_ZH.md`, `docs/`) is updated if CLI flags, config fields, or user workflows changed.

## Code of Conduct & Support

Be respectful, constructive, and concrete in issues and reviews. For security vulnerabilities, please follow [SECURITY.md](SECURITY.md) instead of filing a public issue.
