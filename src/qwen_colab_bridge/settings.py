"""Antigravity ~/.gemini/config/config.json management with backup & restore."""

from __future__ import annotations

import json
import os
import secrets
from pathlib import Path
from typing import Any

DEFAULT_GATEWAY_LISTEN = "127.0.0.1:8444"
DEFAULT_PUBLIC_MODEL_ID = "qwen3.8-9b-uncensored"
DEFAULT_OLLAMA_MODEL = "hf.co/mradermacher/Qwen3.8-9B-Distill-uncensored-heretic-GGUF:Q4_K_M"


def get_bridge_config_dir() -> Path:
    override = os.environ.get("QWEN_COLAB_BRIDGE_CONFIG_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "qwen-colab-bridge"


def get_antigravity_config_path() -> Path:
    override = os.environ.get("AGY_SETTINGS_PATH", "").strip()
    if override:
        return Path(override).expanduser()
    gemini_home = os.environ.get("GEMINI_HOME", "").strip()
    base = Path(gemini_home).expanduser() if gemini_home else (Path.home() / ".gemini")
    return base / "config" / "config.json"


def _write_json_atomic(path: Path, data: dict[str, Any], mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    encoded = (json.dumps(data, indent=2) + "\n").encode("utf-8")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        os.write(fd, encoded)
    finally:
        os.close(fd)
    os.replace(tmp, path)


def load_or_create_bridge_state(bridge_dir: Path, force_rotate_key: bool = False) -> dict[str, Any]:
    bridge_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(bridge_dir, 0o700)
    state_path = bridge_dir / "bridge.json"
    state: dict[str, Any] = {}
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            state = {}
    if force_rotate_key or not state.get("apiKey"):
        state["apiKey"] = f"agy_qw_{secrets.token_hex(32)}"
    state.setdefault("listen", DEFAULT_GATEWAY_LISTEN)
    state.setdefault("sshHost", os.environ.get("QWEN_COLAB_SSH_HOST", "colab-t4"))
    state.setdefault("ollamaModel", DEFAULT_OLLAMA_MODEL)
    state.setdefault("publicModelId", DEFAULT_PUBLIC_MODEL_ID)
    state.setdefault("numCtx", 102400)
    _write_json_atomic(state_path, state, mode=0o600)
    return state


def apply_setup(
    *,
    settings_path: Path,
    backup_path: Path,
    gateway_url: str,
    api_key: str,
    ca_cert_path: Path,
    public_model_id: str = DEFAULT_PUBLIC_MODEL_ID,
    num_ctx: int = 8192,
) -> None:
    existed = settings_path.exists()
    existing_mode = 0o600
    root: dict[str, Any] = {}
    if existed:
        existing_mode = settings_path.stat().st_mode & 0o777
        root = json.loads(settings_path.read_text(encoding="utf-8"))

    if not backup_path.exists():
        backup = {
            "targetPath": str(settings_path),
            "fileExisted": existed,
            "fileMode": existing_mode,
            "hadGateway": "gateway" in root,
            "gateway": root.get("gateway"),
            "hadCaCertPath": "caCertPath" in root,
            "caCertPath": root.get("caCertPath"),
            "hadModels": "models" in root,
            "models": root.get("models"),
        }
        _write_json_atomic(backup_path, backup, mode=0o600)

    clean_url = gateway_url.strip().rstrip("/")
    if clean_url.endswith("/v1"):
        clean_url = clean_url[:-3].rstrip("/")

    gw = dict(root.get("gateway") or {})
    gw["enabled"] = True
    gw["url"] = clean_url
    gw["apiKey"] = api_key
    gw["wireProtocol"] = "openai"
    root["gateway"] = gw
    root["caCertPath"] = str(ca_cert_path)

    models = dict(root.get("models") or {})
    models["defaultModelId"] = public_model_id
    models["list"] = [
        {
            "modelId": public_model_id,
            "displayName": "Qwen3.8-9B Uncensored (Colab T4)",
            "description": "Qwen3.8-9B-Distill-uncensored-heretic Q4_K_M running on Google Colab Tesla T4 via Ollama (tools + 100K ctx)",
            "provider": "ollama-colab",
            "maxTokens": max(num_ctx, 128000),
            "maxOutputTokens": 16384,
            "supportsThinking": False,
            "supportsImages": True,
            "supportsPdf": False,
        }
    ]
    root["models"] = models
    _write_json_atomic(settings_path, root, mode=existing_mode or 0o600)


def disable_gateway(settings_path: Path) -> bool:
    if not settings_path.exists():
        return False
    mode = settings_path.stat().st_mode & 0o777
    root = json.loads(settings_path.read_text(encoding="utf-8"))
    gw = root.get("gateway")
    if isinstance(gw, dict):
        gw["enabled"] = False
        root["gateway"] = gw
        _write_json_atomic(settings_path, root, mode=mode or 0o600)
        return True
    return False


def unsetup_gateway(settings_path: Path, backup_path: Path) -> str:
    if not backup_path.exists():
        return "No backup found; nothing restored."
    backup = json.loads(backup_path.read_text(encoding="utf-8"))
    if not backup.get("fileExisted"):
        if settings_path.exists():
            settings_path.unlink()
        backup_path.unlink(missing_ok=True)
        return f"Removed {settings_path} (did not exist before setup)."

    if not settings_path.exists():
        return f"{settings_path} does not exist."

    mode = backup.get("fileMode") or (settings_path.stat().st_mode & 0o777) or 0o600
    root = json.loads(settings_path.read_text(encoding="utf-8"))

    for key, had_key, val_key in [
        ("gateway", "hadGateway", "gateway"),
        ("caCertPath", "hadCaCertPath", "caCertPath"),
        ("models", "hadModels", "models"),
    ]:
        if backup.get(had_key):
            root[key] = backup.get(val_key)
        else:
            root.pop(key, None)

    _write_json_atomic(settings_path, root, mode=mode)
    backup_path.unlink(missing_ok=True)
    return f"Restored {settings_path} to pre-bridge state."
