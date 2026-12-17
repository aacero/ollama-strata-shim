<div align="center">
  <a href="https://aacero.github.io/blog/">
    <img src="docs/media/la-owl.png" alt="The Lapsed Academic's Workbench" width="200">
  </a>

  <h1>ollama-strata-shim</h1>

  <p>Lightweight Ollama-to-OpenAI/Strata API proxy with KV affinity, auto-failover, tool calling &amp; Chromium PNA support</p>

  <p>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-3fb950" alt="License: MIT"></a>
    <a href="https://aacero.github.io/blog/"><img src="https://img.shields.io/badge/Blog-The%20Lapsed%20Academic's%20Workbench-58a6ff" alt="Blog"></a>
  </p>
</div>

A lightweight, high-performance API proxy that translates native **Ollama REST API** endpoints (`/api/tags`, `/api/version`, `/api/show`, `/api/chat`, `/api/generate`) into standard **OpenAI Chat Completions** (`/v1/chat/completions`, `/v1/models`).

Originally built to connect mobile apps, PWAs, and local tools expecting an Ollama daemon (such as [SciREPL](https://github.com/s243a/SciREPL), Open WebUI, and IDE extensions) to [Strata](https://github.com/Niko1221/Strata), `llama-server`, or `vLLM` without running multiple inference engines simultaneously.

---

## Key Features

- **Multi-Backend Load Balancing, Conversation Affinity & Failover:** Supports pooling multiple Strata / OpenAI-compatible peer nodes (e.g. `llama` + `alpaca`) via `STRATA_PEERS` or `--peers`:
  - **Conversation Cache Affinity:** Hashes the root conversation prefix (`system` + initial `user` message) and pins multi-turn sessions to the same healthy backend so Strata's 8 GiB `--conversation-cache-mib` KV cache stays warm across follow-up turns.
  - **Least-Connections Spillover:** When the primary node is busy serving an in-flight generation, concurrent independent requests automatically spill over to an idle healthy peer.
  - **Zero-Downtime Failover:** Background health probing (`/v1/models` every 15s) plus instant per-request retry across peers on connection errors or HTTP 5xx responses.
  - **Observability:** Exposes `/api/backends` (and `/health`) returning live health, latency, in-flight count, request/failover totals, and active affinity sessions, and sets `X-Strata-Backend` on responses.
- **Full Streaming & Non-Streaming Translation:** Seamlessly bridges Server-Sent Events (SSE) from OpenAI backends into Ollama NDJSON streams (`/api/chat` and `/api/generate`).
- **Chromium Private Network Access (PNA) Compliant:** Implements `Access-Control-Allow-Private-Network: true` and preflight handling. Prevents `TypeError: Failed to fetch` errors when secure WebViews, PWAs (`https://localhost`), or browser clients make requests to local network/loopback daemons.
- **Thinking / Reasoning Passthrough:** Extracts reasoning tokens (`reasoning_content`) from models like Qwen 2.5/3 or DeepSeek-R1 and maps them into Ollama's `message.thinking` delta streams.
- **Bi-Directional Tool Calling Support:** Fully translates `tools`, `tool_choice`, and `tool_calls` across streaming (SSE-to-NDJSON) and non-streaming modes. Automatically handles multi-turn conversation history by normalizing stringified/dict tool arguments and correlating synthesized `tool_call_id`s with Ollama `role: "tool"` responses.
- **Flexible Path Routing:** Automatically normalizes paths whether the client posts to root (`/`), `/chat/completions`, or standard `/v1/*` routes.
- **Dynamic Model Discovery:** Queries the underlying backend's `/v1/models` and exposes active models plus standard aliases (`default:latest`, `qwen2.5-coder:32b`, etc.) in `/api/tags` and `/api/ps`.

---

## Architecture

```
[Mobile App / WebView / PWA / IDE / Agent]
               │ (Ollama REST: /api/chat, /api/tags, or OpenAI /v1/*)
               ▼
     [ollama-strata-shim]  (:11434)
        ├──► Primary Backend (e.g. http://127.0.0.1:8081)
        └──► Peer Failover / Spillover (e.g. http://100.69.69.40:8081)
```

---

## Quick Start

### Run with `uv` (Instant, No Installation)
```bash
uv run --with fastapi --with "uvicorn[standard]" --with httpx shim.py
```

### Installation with `pip`
```bash
pip install -e .
ollama-strata-shim --host 0.0.0.0 --port 11434 --peers http://127.0.0.1:8081,http://100.69.69.40:8081
```

---

## Configuration

All configuration options support environment variables with sensible defaults:

| Option | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--host` | `SHIM_HOST` | `0.0.0.0` | IP/Interface to bind |
| `--port` | `SHIM_PORT` | `11434` | Port to listen on (standard Ollama port) |
| Primary URL | `STRATA_BASE_URL` | `http://127.0.0.1:8081` | Primary OpenAI-compatible backend URL |
| `--peers` | `STRATA_PEERS` | *(empty)* | Comma-separated ordered list of backend URLs for load balancing & failover |
| Health Interval | `SHIM_HEALTH_INTERVAL` | `15.0` | Seconds between background `/v1/models` health probes |
| Affinity TTL | `SHIM_AFFINITY_TTL` | `3600.0` | Seconds to retain multi-turn conversation-to-backend affinity |

Optional request header:
- `X-Strata-Peer: <url-or-ip>` — Force a request to try a specific configured peer first.

---

## Running as a systemd User Service

To run automatically in the background across reboots:

1. Copy or symlink `systemd/ollama-strata-shim.service` to `~/.config/systemd/user/`:
   ```bash
   mkdir -p ~/.config/systemd/user
   cp systemd/ollama-strata-shim.service ~/.config/systemd/user/
   ```
2. Optional: configure `STRATA_PEERS` (e.g. via `Environment="STRATA_PEERS=http://127.0.0.1:8081,http://100.69.69.40:8081"`).
3. Enable and start:
   ```bash
   systemctl --user daemon-reload
   systemctl --user enable --now ollama-strata-shim.service
   ```
4. Check status and backend pool health:
   ```bash
   systemctl --user status ollama-strata-shim.service
   curl -s http://127.0.0.1:11434/api/backends | jq .
   ```

---

## Configuring Zed AI (Agent Mode & Tool Calling)

To use local models hosted on Strata through `ollama-strata-shim` in Zed's Agent panel (with file editing, terminal execution, and search tools):

In `~/.config/zed/settings.json`:

```json
{
  "language_models": {
    "ollama": {
      "api_url": "http://127.0.0.1:11434",
      "auto_discover": false,
      "available_models": [
        {
          "name": "qwen2.5-coder:32b",
          "display_name": "Qwen 2.5 Coder 32B (Strata)",
          "max_tokens": 32768,
          "supports_tools": true,
          "supports_thinking": true,
          "supports_images": false
        }
      ]
    }
  }
}
```

> **Note:** If connecting from another machine on your local network/Tailscale, replace `127.0.0.1` with the host's LAN or Tailscale IP (e.g. `http://llama:11434`).

---

## License

MIT License. See [LICENSE](LICENSE) for details.
