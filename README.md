# qwen-colab-bridge

Local HTTPS **Antigravity Enterprise Gateway** (`wireProtocol: "openai"`) that connects the Google Antigravity desktop app and `agy` CLI to an Ollama model running on your Google Colab Tesla T4 via `ssh colab-t4`.

For remote runtime setup instructions, see [COLAB_T4_SETUP.md](COLAB_T4_SETUP.md).

## Quickstart

```bash
git clone https://github.com/mkunz7/qwen-colab-bridge.git
cd qwen-colab-bridge

# 1. Generate local CA/TLS certs, API key, and update ~/.gemini/config/config.json
uv run qwen-colab-bridge setup

# 2. Start the local HTTPS gateway (auto-manages the SSH tunnel to colab-t4)
uv run qwen-colab-bridge serve
```

Then **fully quit and reopen Antigravity (`Cmd+Q`)** (and sign out of your Google Account under Account Settings if needed so Enterprise Gateway mode takes effect), or test via `agy` CLI:

```bash
eval "$(uv --directory /path/to/qwen-colab-bridge run qwen-colab-bridge env)"
agy -p "Hello from Colab T4"
```

## Other Commands

```bash
# Check local certs, config.json, /healthz, and remote Colab Ollama status
uv run qwen-colab-bridge status

# Temporarily disable without removing config
uv run qwen-colab-bridge disable

# Restore ~/.gemini/config/config.json to its exact pre-bridge backup
uv run qwen-colab-bridge unsetup
```
