# Security & Ethics Policy

## Reporting a Vulnerability

If you discover a security vulnerability in **OpenVTS-Live**, please **do not** disclose it in a public GitHub issue or pull request.

Instead, report it privately using one of the following channels:

1. **GitHub Security Advisories** (preferred): Open a private advisory in the repository's **Security → Advisories** tab.
2. Include, where possible:
   - Affected version / commit and operating system
   - Steps to reproduce or a minimal proof of concept
   - Potential impact (e.g., credential exposure, unauthorized local control, remote code execution)

Please avoid testing vulnerabilities against third-party live streams, APIs, or users without explicit permission.

## Local-First Security Defaults

OpenVTS-Live is designed to run locally on the streamer's machine:

- **Loopback-Only Binding**: All local services default to `127.0.0.1` so they are unreachable from the LAN or public internet unless explicitly reconfigured:
  - VTube Studio Public API client target: `127.0.0.1:8001`
  - MCP Streamable HTTP server: `127.0.0.1:8765` (configure a distinct `--port` such as `8767` when running alongside the subtitle server)
  - OBS subtitle WebSocket broadcaster: `127.0.0.1:8765`
  - Local Web Debug Console & `/obs-subtitle` HTTP server: `127.0.0.1:8766`
- **Optional Bearer Auth**: When exposing the Web Debug Console beyond localhost or automating it locally, use bearer-token authentication for mutating API endpoints (`POST /api/action`).
- **Input & Payload Hygiene**: Local HTTP debug endpoints enforce strict header and body size limits and validate JSON payloads.
- **No Unsolicited Telemetry**: OpenVTS-Live does not send analytics or telemetry. Outbound network calls happen only to services you explicitly configure (LLM API endpoint, Bilibili/Douyin danmaku sources, or model downloads).

## Credential Handling

- All runtime configuration and secrets (LLM API keys, Bilibili Open Live keys/auth codes, Bilibili cookies, VTube Studio plugin tokens) are stored locally in `data/config.yaml` and `data/vts.token`.
- **`data/` is ignored in [.gitignore](.gitignore)** — never commit `data/`, `.env`, `*.token`, or log files containing request payloads.
- Rotate any API key, cookie, or auth code immediately if it is accidentally pasted into an issue, screenshot, livestream overlay, or Git commit.
- Built-in diagnostics (`openvts-live doctor`) and log redaction helpers (`redact_secret`) strip known secret values from summaries, but you should still inspect logs before sharing them publicly.

## Platform & Voice Ethics Disclaimer

### Livestream Platform Compliance

- **Passive Observation Only**: The Douyin CDP bridge (`douyin_mode: cdp_bridge`) only passively observes data already rendered in your own local browser session. OpenVTS-Live does **not** inject automated interactions, spam comments, or spoof viewer identity.
- **No Anti-Bot or CAPTCHA Bypass**: OpenVTS-Live does not bypass CAPTCHAs, proof-of-work challenges, rate limits, authentication walls, or anti-bot protections on any platform. Always comply with the terms of service of Bilibili, Douyin, YouTube, Twitch, and any other platform you stream on.
- **API Keys & Official Channels**: Prefer official platform APIs (such as Bilibili Open Live) when available.

### Voice Synthesis & Likeness Ethics

- **Original Voice Blending First**: OpenVTS-Live's Voice Mixer is built around blending **Kokoro v1.1-zh** built-in voices and optional reference characteristics to craft **original** virtual character voices.
- **No Unauthorized Impersonation**: Do **not** use this software to clone, impersonate, or replicate a real person's voice, identity, or likeness without their explicit, informed consent. Clearly disclose when a broadcast or voice is AI-generated where required by platform rules or local law.

### License & Copyleft Notice

OpenVTS-Live is distributed under the **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)** ([LICENSE](LICENSE)). The software is provided "as is", without warranty of any kind. If you modify and offer OpenVTS-Live as a network service, you must make the corresponding source code available under the same AGPL-3.0 terms.
