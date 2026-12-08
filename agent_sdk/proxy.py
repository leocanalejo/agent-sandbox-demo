"""Credential proxy for the SDK agent.

It runs OUTSIDE the agent's container and is the only thing that knows the API key.
The agent points here with ANTHROPIC_BASE_URL and sends requests without credentials;
the proxy drops any credential they carry, adds the real key and forwards
only to the Anthropic API.

Usage, from the project root:
    python -m agent_sdk.proxy
Optional variables: PROXY_HOST (127.0.0.1 by default) and PROXY_PORT (8080).
"""
import logging
import os
import time

import httpx
import uvicorn
from dotenv import load_dotenv
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.requests import Request
from starlette.responses import PlainTextResponse, Response, StreamingResponse
from starlette.routing import Route

load_dotenv()

UPSTREAM = "https://api.anthropic.com"   # the ONLY possible destination: the agent only chooses the path
API_KEY = os.environ["ANTHROPIC_API_KEY"]

# Allowed paths (by prefix). It starts closed: /v1/messages also covers /v1/messages/count_tokens.
# If the agent requests anything else, it shows up in the log as BLOCKED and you decide whether to open it.
ALLOWED_PREFIXES = ("/v1/messages",)

# "Hop-by-hop" headers: they describe this HTTP connection, not the content. They are not forwarded either way.
HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-connection", "transfer-encoding",
    "te", "trailer", "upgrade", "content-length",
}
# From the incoming request, also: the host (the proxy's, not the API's) and any credential.
DROP_REQUEST_HEADERS = HOP_BY_HOP | {"host", "x-api-key", "authorization", "proxy-authorization"}

logging.basicConfig(level=logging.INFO, format="%(asctime)s [proxy] %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("proxy")

# A single client for the whole process: it reuses the TLS connection to the API.
# timeout=None because a streaming response can last a long time.
client = httpx.AsyncClient(base_url=UPSTREAM, timeout=None)


async def proxy(request: Request) -> Response:
    start = time.monotonic()
    method, path = request.method, request.url.path

    # 1. Path allowlist: anything not allowed does not even leave the proxy.
    if not path.startswith(ALLOWED_PREFIXES):
        logger.warning("BLOCKED %s %s", method, path)
        return PlainTextResponse(f"Path not allowed by the proxy: {path}\n", status_code=403)

    # 2. Headers: all of the agent's except the dropped ones, plus the real key.
    headers = {k: v for k, v in request.headers.items() if k.lower() not in DROP_REQUEST_HEADERS}
    headers["x-api-key"] = API_KEY

    # 3. Forward in streaming mode: send(stream=True) returns as soon as the response
    #    headers arrive, without waiting for the body.
    upstream_request = client.build_request(
        method, path, params=request.query_params, headers=headers, content=await request.body(),
    )
    try:
        upstream = await client.send(upstream_request, stream=True)
    except httpx.HTTPError as e:
        logger.error("ERROR %s %s -> %s", method, path, type(e).__name__)
        return PlainTextResponse("The proxy could not connect to the API.\n", status_code=502)

    # 4. Log: method, path, status and time to headers. Never the key or the headers.
    logger.info("%s %s -> %d (%.0f ms)", method, path, upstream.status_code, (time.monotonic() - start) * 1000)

    # 5. Return the response as it arrives. aiter_raw() passes the bytes as they are
    #    (not decompressed, so content-encoding stays true); BackgroundTask closes
    #    the connection to the API when streaming ends.
    response_headers = {k: v for k, v in upstream.headers.items() if k.lower() not in HOP_BY_HOP}
    return StreamingResponse(
        upstream.aiter_raw(),
        status_code=upstream.status_code,
        headers=response_headers,
        background=BackgroundTask(upstream.aclose),
    )


async def healthz(request: Request) -> Response:
    """For the compose healthcheck: answers without touching the API or the key."""
    return PlainTextResponse("ok\n")


app = Starlette(routes=[
    Route("/healthz", healthz, methods=["GET"]),   # goes first: otherwise the catch-all route takes it
    Route("/{path:path}", proxy, methods=["GET", "POST"]),
])

if __name__ == "__main__":
    # 127.0.0.1 by default: on your Mac, 0.0.0.0 would expose the proxy (and your key) to the whole local network.
    uvicorn.run(
        app,
        host=os.getenv("PROXY_HOST", "127.0.0.1"),
        port=int(os.getenv("PROXY_PORT", "8080")),
        log_level="warning",   # the proxy logs each request; uvicorn only errors
    )
