"""CLI entrypoint for qwen-colab-bridge."""

from __future__ import annotations

import argparse
import json
import shlex
import ssl
import subprocess
import sys
import urllib.request

import uvicorn

from qwen_colab_bridge.gateway import create_app
from qwen_colab_bridge.settings import (
    DEFAULT_GATEWAY_LISTEN,
    apply_setup,
    disable_gateway,
    get_antigravity_config_path,
    get_bridge_config_dir,
    load_or_create_bridge_state,
    unsetup_gateway,
)
from qwen_colab_bridge.tlsutil import ensure_tls_certs
from qwen_colab_bridge.tunnel import SSHTunnelManager


def _cmd_setup(args: argparse.Namespace) -> int:
    bridge_dir = get_bridge_config_dir()
    state = load_or_create_bridge_state(bridge_dir, force_rotate_key=args.rotate_key)
    if args.listen:
        state["listen"] = args.listen
    ca_cert_path, _, _ = ensure_tls_certs(bridge_dir, force=args.regen_certs)
    settings_path = get_antigravity_config_path()
    backup_path = bridge_dir / "gemini_config_backup.json"
    gateway_url = f"https://{state['listen']}"

    apply_setup(
        settings_path=settings_path,
        backup_path=backup_path,
        gateway_url=gateway_url,
        api_key=state["apiKey"],
        ca_cert_path=ca_cert_path,
        public_model_id=state["publicModelId"],
        num_ctx=int(state["numCtx"]),
    )
    print(f"Configured Antigravity Enterprise Gateway in {settings_path}")
    print(f"  Gateway URL : {gateway_url}")
    print(f"  CA Cert     : {ca_cert_path}")
    print(f"  Model ID    : {state['publicModelId']} -> {state['ollamaModel']}")
    print("\nNext: run `qwen-colab-bridge serve` and restart Antigravity (Cmd+Q).")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    bridge_dir = get_bridge_config_dir()
    state = load_or_create_bridge_state(bridge_dir)
    listen = args.listen or state["listen"] or DEFAULT_GATEWAY_LISTEN
    host, _, port_str = listen.rpartition(":")
    host = host or "127.0.0.1"
    port = int(port_str)

    ca_cert_path, cert_path, key_path = ensure_tls_certs(bridge_dir)
    tunnel = SSHTunnelManager(
        ssh_host=args.ssh_host or state["sshHost"],
        remote_port=args.remote_port,
    )
    # Pre-warm the SSH tunnel and keep the model resident in T4 VRAM.
    try:
        upstream_url = tunnel.ensure_url()
        print(f"SSH tunnel ready: {upstream_url} -> {tunnel.ssh_host}:127.0.0.1:{tunnel.remote_port}")
        req = urllib.request.Request(
            f"{upstream_url}/api/generate",
            data=json.dumps({"model": state["ollamaModel"], "prompt": "", "keep_alive": "30m"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=240) as resp:
            resp.read()
        print(f"Model warmed in T4 VRAM: {state['ollamaModel']}")
    except Exception as exc:
        print(f"Warning: pre-warm failed (will retry on request): {exc}", file=sys.stderr)

    app = create_app(
        api_key=state["apiKey"],
        tunnel=tunnel,
        public_model_id=state["publicModelId"],
        ollama_model=state["ollamaModel"],
        num_ctx=int(state["numCtx"]),
    )
    print(f"Serving qwen-colab-bridge on https://{host}:{port} (CA: {ca_cert_path})")
    uvicorn.run(
        app,
        host=host,
        port=port,
        ssl_certfile=str(cert_path),
        ssl_keyfile=str(key_path),
        log_level="info",
    )
    return 0


def _cmd_disable(_args: argparse.Namespace) -> int:
    settings_path = get_antigravity_config_path()
    if disable_gateway(settings_path):
        print(f"Disabled gateway in {settings_path}")
    else:
        print(f"No gateway config found in {settings_path}")
    return 0


def _cmd_unsetup(_args: argparse.Namespace) -> int:
    bridge_dir = get_bridge_config_dir()
    settings_path = get_antigravity_config_path()
    backup_path = bridge_dir / "gemini_config_backup.json"
    print(unsetup_gateway(settings_path, backup_path))
    return 0


def _cmd_env(args: argparse.Namespace) -> int:
    bridge_dir = get_bridge_config_dir()
    state = load_or_create_bridge_state(bridge_dir)
    ca_cert_path = bridge_dir / "ca.pem"
    if args.unset:
        for var in [
            "AGY_LLM_GATEWAY_URL",
            "AGY_LLM_GATEWAY_API_KEY",
            "AGY_LLM_GATEWAY_WIRE_PROTOCOL",
            "NODE_EXTRA_CA_CERTS",
        ]:
            print(f"unset {var}")
        return 0

    vars_map = {
        "AGY_LLM_GATEWAY_URL": f"https://{state['listen']}",
        "AGY_LLM_GATEWAY_API_KEY": state["apiKey"],
        "AGY_LLM_GATEWAY_WIRE_PROTOCOL": "openai",
        "NODE_EXTRA_CA_CERTS": str(ca_cert_path),
    }
    for k, v in vars_map.items():
        print(f"export {k}={shlex.quote(v)}")
    return 0


def _cmd_status(_args: argparse.Namespace) -> int:
    bridge_dir = get_bridge_config_dir()
    state = load_or_create_bridge_state(bridge_dir)
    settings_path = get_antigravity_config_path()
    ca_cert_path = bridge_dir / "ca.pem"

    print(f"Bridge dir   : {bridge_dir}")
    print(f"CA cert      : {ca_cert_path} ({'exists' if ca_cert_path.exists() else 'missing'})")
    print(f"Config path  : {settings_path}")
    if settings_path.exists():
        cfg = json.loads(settings_path.read_text(encoding="utf-8"))
        gw = cfg.get("gateway", {})
        print(f"  enabled    : {gw.get('enabled')}")
        print(f"  url        : {gw.get('url')}")
        print(f"  wireProto  : {gw.get('wireProtocol')}")
        print(f"  defaultMod : {(cfg.get('models') or {}).get('defaultModelId')}")

    health_url = f"https://{state['listen']}/healthz"
    if ca_cert_path.exists():
        try:
            ctx = ssl.create_default_context(cafile=str(ca_cert_path))
            with urllib.request.urlopen(health_url, context=ctx, timeout=2) as resp:
                print(f"Healthz      : {resp.read().decode()}")
        except Exception as exc:
            print(f"Healthz      : offline ({exc})")

    try:
        proc = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", state["sshHost"], "ollama ps"],
            capture_output=True,
            text=True,
            timeout=8,
            check=True,
        )
        print(f"Colab Ollama :\n{proc.stdout.strip()}")
    except Exception as exc:
        print(f"Colab Ollama : unreachable ({exc})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="qwen-colab-bridge")
    sub = parser.add_subparsers(dest="command", required=True)

    p_setup = sub.add_parser("setup", help="Generate certs/key and configure ~/.gemini/config/config.json")
    p_setup.add_argument("--listen", default=None, help="Gateway listen address (default 127.0.0.1:8444)")
    p_setup.add_argument("--rotate-key", action="store_true", help="Rotate local gateway API key")
    p_setup.add_argument("--regen-certs", action="store_true", help="Regenerate local CA and TLS certs")
    p_setup.set_defaults(func=_cmd_setup)

    p_serve = sub.add_parser("serve", help="Run the local HTTPS Antigravity Enterprise Gateway")
    p_serve.add_argument("--listen", default=None, help="Listen host:port (default 127.0.0.1:8444)")
    p_serve.add_argument("--ssh-host", default=None, help="SSH host alias (default colab-t4)")
    p_serve.add_argument("--remote-port", type=int, default=11434, help="Remote Ollama port (default 11434)")
    p_serve.set_defaults(func=_cmd_serve)

    p_disable = sub.add_parser("disable", help="Set gateway.enabled = false in config.json")
    p_disable.set_defaults(func=_cmd_disable)

    p_unsetup = sub.add_parser("unsetup", help="Restore config.json to pre-bridge backup")
    p_unsetup.set_defaults(func=_cmd_unsetup)

    p_env = sub.add_parser("env", help="Print AGY_LLM_GATEWAY_* shell exports")
    p_env.add_argument("--unset", action="store_true", help="Print unset statements")
    p_env.set_defaults(func=_cmd_env)

    p_status = sub.add_parser("status", help="Show bridge, config, healthz, and Colab Ollama status")
    p_status.set_defaults(func=_cmd_status)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
