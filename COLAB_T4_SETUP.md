# Colab T4 Setup Guide

This guide covers provisioning a Google Colab Tesla T4 runtime (15,360 MiB VRAM) and running Ollama on it for `qwen-colab-bridge`.

https://github.com/blankhoney/qwen4-g4-turbo Qwen 4 35b abliterated is a better choice, but I couldn't get a 96gb colab G4 reservation

## 1. Provision & configure `ssh colab-t4`

Install `google-colab-cli` (with `keyrings.alt` on headless Linux/WSL2 so OAuth credentials persist across sessions):

```bash
uv tool install --force --with keyrings.alt google-colab-cli
colab login
```

Create/connect a T4 runtime and verify SSH access (`colab-t4` in `~/.ssh/config`):

```bash
ssh colab-t4 "nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader"
# Expected: Tesla T4, 15360 MiB, ~14913 MiB
```

## 2. Install `zstd` and Ollama on `colab-t4`

`zstd` is required to extract Ollama's Linux archive:

```bash
ssh colab-t4 "sudo apt-get update -qq && sudo apt-get install -y -qq zstd && curl -fsSL https://ollama.com/install.sh | sh"
```

## 3. Start Ollama with 100K context & `q8_0` KV cache

Colab containers do not run `systemd`, so start `ollama serve` in the background with Flash Attention and `q8_0` KV cache quantization:

```bash
ssh colab-t4 "nohup env OLLAMA_CONTEXT_LENGTH=102400 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve >/tmp/ollama.log 2>&1 </dev/null &"
```

## 4. Pull a T4-sized model

- **Recommended (fast + native tool calling + 100K context)**:
  ```bash
  ssh colab-t4 "ollama pull hf.co/mradermacher/Qwen3.8-9B-Distill-uncensored-heretic-GGUF:Q4_K_M"
  ```
  Uses ~8,133 MiB / 15,360 MiB VRAM (`100% GPU`) at `102,400` context with native `tools`, `thinking`, `completion`, and `vision`.

- **Alternative (27B at 32K context, ~7.4 tok/s)**:
  ```bash
  ssh colab-t4 "ollama pull hf.co/unsloth/Qwen3.8-27B-GGUF:UD-IQ3_XXS"
  ```
  Uses ~12,493 MiB / 15,360 MiB VRAM (`100% GPU`) at `32,768` context (`OLLAMA_CONTEXT_LENGTH=32768`).

Verify GPU residency on the T4:

```bash
ssh colab-t4 "ollama ps && nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader"
```
