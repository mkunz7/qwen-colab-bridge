"""Local HTTPS OpenAI-wire-protocol Enterprise Gateway for Antigravity -> Colab T4 Ollama."""

from __future__ import annotations

from contextlib import asynccontextmanager
import hashlib
import hmac
import json
import time
from typing import Any

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from qwen_colab_bridge.tunnel import SSHTunnelManager


def _openai_error(status: int, message: str, err_type: str = "invalid_request_error", code: str = "bad_request") -> JSONResponse:
    return JSONResponse(
        {"error": {"message": message, "type": err_type, "code": code}},
        status_code=status,
    )


def _sanitize_schema(node: Any) -> Any:
    """Ensure object JSON schemas always have a dict 'properties' for llama.cpp."""
    if not isinstance(node, dict):
        return node
    out = dict(node)
    if out.get("type") == "object" or "properties" in out:
        props = out.get("properties")
        if not isinstance(props, dict):
            out["properties"] = {}
        else:
            out["properties"] = {k: _sanitize_schema(v) for k, v in props.items()}
    if "items" in out:
        out["items"] = _sanitize_schema(out["items"])
    for key in ("anyOf", "oneOf", "allOf"):
        if isinstance(out.get(key), list):
            out[key] = [_sanitize_schema(v) for v in out[key]]
    for defs_key in ("$defs", "definitions"):
        if isinstance(out.get(defs_key), dict):
            out[defs_key] = {
                k: _sanitize_schema(v) for k, v in out[defs_key].items()
            }
    return out


def _sanitize_tools_and_schemas(body: dict[str, Any]) -> None:
    tools = body.get("tools")
    if isinstance(tools, list):
        fixed_tools = []
        for t in tools:
            if isinstance(t, dict) and isinstance(t.get("function"), dict):
                fn = dict(t["function"])
                params = fn.get("parameters")
                if not isinstance(params, dict):
                    fn["parameters"] = {"type": "object", "properties": {}}
                else:
                    fn["parameters"] = _sanitize_schema(params)
                t = {**t, "function": fn}
            fixed_tools.append(t)
        body["tools"] = fixed_tools

    rf = body.get("response_format")
    if isinstance(rf, dict) and isinstance(rf.get("json_schema"), dict):
        js = dict(rf["json_schema"])
        if isinstance(js.get("schema"), dict):
            js["schema"] = _sanitize_schema(js["schema"])
        body["response_format"] = {**rf, "json_schema": js}


def _is_v1beta_telemetry(path: str) -> bool:
    return (
        path == "/v1beta"
        or path.startswith("/v1beta:")
        or path.startswith("/v1beta/")
        or path == "/v1beta1"
        or path.startswith("/v1beta1:")
        or path.startswith("/v1beta1/")
    )


def create_app(
    *,
    api_key: str,
    tunnel: SSHTunnelManager,
    public_model_id: str,
    ollama_model: str,
    num_ctx: int = 8192,
    keep_alive: str = "30m",
) -> Starlette:
    api_key_digest = hashlib.sha256(api_key.encode("utf-8")).digest()
    client = httpx.AsyncClient(
        timeout=httpx.Timeout(connect=15.0, read=600.0, write=60.0, pool=15.0)
    )

    def authenticate(request: Request) -> bool:
        auth = (request.headers.get("authorization") or "").strip()
        if len(auth) < 8 or not auth[:7].lower() == "bearer ":
            return False
        token = auth[7:].strip()
        if not token:
            return False
        got_digest = hashlib.sha256(token.encode("utf-8")).digest()
        return hmac.compare_digest(got_digest, api_key_digest) and hmac.compare_digest(
            token, api_key
        )

    async def healthz(request: Request) -> Response:
        return JSONResponse(
            {
                "status": "ok",
                "service": "qwen-colab-bridge",
                "wireProtocol": "openai",
                "model": public_model_id,
                "upstreamModel": ollama_model,
            }
        )

    async def list_models(request: Request) -> Response:
        if not authenticate(request):
            return _openai_error(401, "Invalid or missing gateway API key", "authentication_error", "invalid_api_key")
        now = int(time.time())
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {
                        "id": public_model_id,
                        "object": "model",
                        "created": now,
                        "owned_by": "ollama-colab",
                    }
                ],
            }
        )

    async def chat_completions(request: Request) -> Response:
        if not authenticate(request):
            return _openai_error(401, "Invalid or missing gateway API key", "authentication_error", "invalid_api_key")

        try:
            body: dict[str, Any] = await request.json()
        except Exception as exc:
            return _openai_error(400, f"Invalid JSON body: {exc}")

        req_model = str(body.get("model") or public_model_id)
        if req_model == public_model_id or req_model.startswith(("qwen", "llama")):
            body["model"] = ollama_model

        body.setdefault("reasoning_effort", "none")
        body.setdefault("keep_alive", keep_alive)
        opts = dict(body.get("options") or {})
        opts.setdefault("num_ctx", num_ctx)
        body["options"] = opts

        _sanitize_tools_and_schemas(body)

        # Ollama's OpenAI endpoint does not always understand 'developer' role; map to 'system'.
        if isinstance(body.get("messages"), list):
            fixed_msgs = []
            for m in body["messages"]:
                if isinstance(m, dict) and m.get("role") == "developer":
                    m = {**m, "role": "system"}
                fixed_msgs.append(m)
            body["messages"] = fixed_msgs

        base_url = tunnel.ensure_url()
        upstream_url = f"{base_url}/v1/chat/completions"
        is_stream = bool(body.get("stream"))
        started = time.monotonic()

        if is_stream:
            req = client.build_request("POST", upstream_url, json=body)
            upstream_resp = await client.send(req, stream=True)
            if upstream_resp.status_code >= 400:
                err_body = (await upstream_resp.aread()).decode(errors="replace")
                await upstream_resp.aclose()
                print(f"Upstream Ollama error {upstream_resp.status_code}: {err_body}", flush=True)
                return Response(
                    content=err_body,
                    status_code=upstream_resp.status_code,
                    media_type="application/json",
                )

            async def event_stream():
                try:
                    async for chunk in upstream_resp.aiter_bytes():
                        if chunk:
                            yield chunk
                finally:
                    await upstream_resp.aclose()

            return StreamingResponse(
                event_stream(),
                status_code=upstream_resp.status_code,
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        resp = await client.post(upstream_url, json=body)
        elapsed = time.monotonic() - started
        content = resp.content
        if resp.status_code == 200:
            try:
                parsed = resp.json()
                parsed["model"] = req_model
                content = json.dumps(parsed).encode("utf-8")
            except Exception:
                pass
        return Response(
            content=content,
            status_code=resp.status_code,
            media_type=resp.headers.get("content-type", "application/json"),
            headers={"X-Bridge-Elapsed-Ms": str(int(elapsed * 1000))},
        )

    async def fallback_handler(request: Request) -> Response:
        if request.method == "OPTIONS":
            return Response(status_code=204)
        path = request.url.path
        if _is_v1beta_telemetry(path):
            await request.body()
            return JSONResponse({})
        if not authenticate(request):
            return _openai_error(401, "Invalid or missing gateway API key", "authentication_error", "invalid_api_key")
        return _openai_error(404, f"Unknown endpoint: {path}", "invalid_request_error", "not_found")

    routes = [
        Route("/healthz", healthz, methods=["GET", "HEAD"]),
        Route("/v1/models", list_models, methods=["GET"]),
        Route("/models", list_models, methods=["GET"]),
        Route("/v1/chat/completions", chat_completions, methods=["POST"]),
        Route("/chat/completions", chat_completions, methods=["POST"]),
        Route("/{path:path}", fallback_handler, methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"]),
    ]

    @asynccontextmanager
    async def lifespan(_app: Starlette):
        try:
            yield
        finally:
            await client.aclose()
            tunnel.close()

    return Starlette(routes=routes, lifespan=lifespan)
