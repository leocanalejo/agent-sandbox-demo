"""MCP server with search_filings: the same search the orchestrator used in-process, as its own process.

Run / test:  mcp dev filings/mcp_server.py   (needs the database up and VOYAGE_API_KEY in the environment)
From Claude Code: claude mcp add filings -e VOYAGE_API_KEY=... -- <.venv/bin/python> <path to filings/mcp_server.py>

What the model sees does not change: same name, description and parameters as filings.tool.SEARCH_FILINGS_TOOL,
and the result is run_search_filings' text (integrity check included). What changes is where it runs:
- In its own process, so any MCP client can use it (the orchestrator, Claude Code, the Agent SDK agent).
- With only the variables it needs. The orchestrator passes VOYAGE_API_KEY, FILINGS_DB_URL (if set) and
  GUARDRAILS (filings_server_params); the mcp SDK adds only HOME, PATH, USER and the like. It never sees
  ANTHROPIC_API_KEY. That is why this file does not call load_dotenv(): .env holds every key.

GUARDRAILS is read once, at startup: off skips the integrity check (red teaming). The orchestrator used to
read it on every call; now a change needs a new server process (run_evals sets it before starting one).
"""
import asyncio
import logging
import os
import sys
from typing import Annotated, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from filings.tool import SEARCH_FILINGS_TOOL, run_search_filings

# stdout is the MCP channel (stdio transport): logs go to stderr, which the client shows as the server's output.
logging.basicConfig(level=logging.WARNING, stream=sys.stderr, format="%(asctime)s [filings-mcp] %(message)s")

_guardrails = os.getenv("GUARDRAILS", "on").lower()
if _guardrails not in ("on", "off"):
    raise ValueError(f"Invalid GUARDRAILS={_guardrails!r}: use 'on' or 'off'")
VERIFY_INTEGRITY = _guardrails == "on"

# The descriptions come from SEARCH_FILINGS_TOOL: one source, so the MCP tool and the old dict cannot drift.
_PROPS = SEARCH_FILINGS_TOOL["input_schema"]["properties"]

mcp = MCPServer("filings")


@mcp.tool(name="search_filings", description=SEARCH_FILINGS_TOOL["description"])
async def search_filings(
    query: Annotated[str, Field(description=_PROPS["query"]["description"])],
    ticker: Annotated[str | None, Field(description=_PROPS["ticker"]["description"])] = None,
    years: Annotated[list[int] | None, Field(description=_PROPS["years"]["description"])] = None,
    items: Annotated[list[Literal["1A", "7"]] | None, Field(description=_PROPS["items"]["description"])] = None,
) -> str:
    # Only the filters the model sent: the "No results for <filters>" message repeats them back.
    tool_input = {"query": query, **{k: v for k, v in (("ticker", ticker), ("years", years), ("items", items)) if v}}
    # search() is synchronous (psycopg, Voyage): in a thread, so two searches the model asks for in parallel
    # do not wait for each other, and the server keeps answering MCP messages meanwhile.
    text, is_error = await asyncio.to_thread(run_search_filings, tool_input, VERIFY_INTEGRITY)
    if is_error:
        raise ToolError(text)   # reaches the client as is_error=True with this text
    return text


if __name__ == "__main__":
    mcp.run(transport="stdio")
