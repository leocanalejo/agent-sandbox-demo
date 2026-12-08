import asyncio
import os
from pathlib import Path
import textwrap
from typing import Protocol

from e2b_code_interpreter import AsyncSandbox
from dotenv import load_dotenv
load_dotenv()

MAX_OUTPUT_LENGTH = 2000  # Max length of stdout, stderr, error, result to return to the model

def _run_code_tool(output_and_state: str) -> dict:
    """Builds the run_code tool definition for the API.

    Everything is shared by both backends except the output and state lines,
    which depend on how each one executes (Jupyter in E2B, `python -` in Docker).
    """
    return {
        "name": "run_code",
        "description": (
            "Runs Python code in an isolated sandbox, without internet access. "
            "pandas and numpy are installed.\n"
            "Data: /home/user/data/<ticker_lowercase>_us_d.csv. spy_us_d.csv is the market benchmark, for questions like 'did KO beat SPY?'\n"
            "Columns: Date,Open,High,Low,Close,Volume\n"
            + output_and_state +
            "Watch out:\n"
            "- The last row of each CSV may be an unfinished session (partial prices): "
            "exclude it from calculations and say so in the answer.\n"
            "- Each ticker starts on a different date. When comparing tickers, use only the common period; "
            "if the requested period starts before the first data point, say from which date you calculated.\n"
            "- Open/High/Low/Close are already adjusted for splits and dividends: use Close for returns. "
            "There is no Adj Close column.\n"
            "- Volume may be empty: do not assume it is numeric without cleaning it.\n"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python code to run.",
                },
            },
            "required": ["code"],
        },
    }


class Sandbox(Protocol):
    """What the orchestrator needs from a sandbox, whatever the backend.

    It is like a Java interface, but structural: a class satisfies it if it has
    these members, without inheriting from anything. Only the type checker uses it.
    """
    tool: dict

    async def run_code(self, code: str) -> tuple[str, bool]: ...

    async def close(self) -> None: ...


class CodeSandbox:
    """E2B backend: remote microVM with a Jupyter kernel (state persists between calls)."""

    tool = _run_code_tool(
        "Output: show the result with print or leave it as the last expression. "
        f"Print only what is needed: each part of the output is cut at {MAX_OUTPUT_LENGTH} characters.\n"
        "State: variables persist between calls, so there is no need to reload the CSVs. "
        "If the code fails you will see the error: fix it and run it again.\n"
    )

    def __init__(self):
        self.sbx = None

    async def run_code(self, code: str) -> tuple[str, bool]:
        """Runs the code and returns (text for the model, had_error)."""
        await self._ensure()
        execution = await self.sbx.run_code(textwrap.dedent(code), timeout=30)
        text = self._format(execution)
        return text, bool(execution.error)


    async def close(self) -> None:
        """Kills the sandbox if one is alive."""
        if self.sbx:
            await self.sbx.kill()
            self.sbx = None

    async def _ensure(self) -> None:
        """Creates a sandbox if none is alive."""
        if not self.sbx or not await self.sbx.is_running():
            # Limits: set by the default template (measured: 2 vCPU, 2048 MB, no swap).
            # Passing memory_mb/cpu_count to create() returns 400 "Resizable templates are not
            # enabled for your team", so they cannot be changed from here.
            # A memory bomb ends in MemoryError, which the model sees in [error].
            sbx = await AsyncSandbox.create(
                timeout=300,
                allow_internet_access=False,
            )
            data_dir = Path(__file__).resolve().parent.parent / "data"
            files = [
                {"path": f"/home/user/data/{csv.name}", "data": csv.read_bytes()}
                for csv in data_dir.glob("*_us_d.csv")
            ]
            await sbx.files.write_files(files, gzip=True)
            self.sbx = sbx
        else:
            await self.sbx.set_timeout(300)  # Reset timeout on each use

    def _format(self, execution) -> str:
        """Returns a text for the model from the execution.
            Includes the [stdout], [result], [stderr] and [error] labels as appropriate."""
        parts = []
        if execution.logs.stdout:
            parts.append(f"[stdout]\n{self._truncate_head(''.join(execution.logs.stdout))}")
        else:
            parts.append("[stdout]\n'no output'")

        if execution.text:
            parts.append(f"[result]\n{self._truncate_head(execution.text)}")
        else:
            parts.append("[result]\n'no result'")

        if execution.logs.stderr:
            parts.append(f"[stderr]\n{self._truncate_head(''.join(execution.logs.stderr))}")
        else:
            parts.append("[stderr]\n'no error output'")

        if execution.error:
            parts.append(f"[error]\n{execution.error.name}: {execution.error.value}\n{self._truncate_tail(execution.error.traceback)}")
        else:
            parts.append("[error]\n'no error'")

        return "\n".join(parts)

    @staticmethod
    def _truncate_head(text: str) -> str:
        """Truncates a text to MAX_OUTPUT_LENGTH characters, keeping the beginning and adding '...' at the end if cut"""
        if len(text) > MAX_OUTPUT_LENGTH:
            return text[:MAX_OUTPUT_LENGTH] + f"...truncated, {len(text) - MAX_OUTPUT_LENGTH} more characters omitted..."
        return text

    @staticmethod
    def _truncate_tail(text: str) -> str:
        """Truncates a text to MAX_OUTPUT_LENGTH characters, keeping the end and adding '...' at the beginning if cut"""
        if len(text) > MAX_OUTPUT_LENGTH:
            return f"...truncated, {len(text) - MAX_OUTPUT_LENGTH} more characters omitted...\n" + text[-MAX_OUTPUT_LENGTH:]
        return text


DOCKER_IMAGE = "run-code-sandbox"  # built with: docker build -t run-code-sandbox docker/
DOCKER_TIMEOUT = 30          # seconds, enforced by `timeout` inside the container
DOCKER_MEMORY = "512m"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Hardening flags. They go BEFORE the image name: what comes after the image
# is the command that runs inside the container.
DOCKER_FLAGS = [
    "--rm",                                   # delete the container when it finishes
    "-i",                                     # open stdin: the code goes through it
    "--network", "none",                      # no network
    "--read-only",                            # read-only filesystem...
    "--tmpfs", "/tmp:size=64m",               # ...except /tmp, in memory and capped
    "--user", "1000:1000",                    # no root (the image's user)
    "--cap-drop", "ALL",                      # no Linux capabilities
    "--security-opt", "no-new-privileges",    # no privilege escalation (setuid)
    "--memory", DOCKER_MEMORY,                # memory cap...
    "--memory-swap", DOCKER_MEMORY,           # ...equal to the total: no swap
    "--cpus", "1",
    "--pids-limit", "64",                     # stops fork bombs
    "-v", f"{DATA_DIR}:/home/user/data:ro",   # CSVs read-only, same path as in E2B
]

# Exit codes the model would not know how to interpret on its own.
EXIT_CODE_MESSAGES = {
    124: f"The maximum time of {DOCKER_TIMEOUT} s was exceeded and the process was terminated.",
    137: f"The process was killed by the system, probably for exceeding the memory limit ({DOCKER_MEMORY}).",
}


class DockerSandbox:
    """Same interface as CodeSandbox, but each run_code runs in a new, hardened
    Docker container. There is no state between calls."""

    tool = _run_code_tool(
        "Output: show everything with print; the last expression is NOT shown on its own. "
        f"Print only what is needed: each part of the output is cut at {MAX_OUTPUT_LENGTH} characters.\n"
        "State: each run starts from scratch and variables do NOT persist between calls, "
        "so each piece of code has to load the CSVs it uses. "
        f"Limits: {DOCKER_TIMEOUT} s and {DOCKER_MEMORY} of memory. "
        "If the code fails you will see the error: fix it and run it again.\n"
    )

    async def run_code(self, code: str) -> tuple[str, bool]:
        """Runs the code and returns (text for the model, had_error)."""
        proc = await asyncio.create_subprocess_exec(
            "docker", "run", *DOCKER_FLAGS, DOCKER_IMAGE,
            "timeout", str(DOCKER_TIMEOUT), "python", "-",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            # Extra margin over the inner timeout, in case Docker itself hangs.
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(textwrap.dedent(code).encode()),
                timeout=DOCKER_TIMEOUT + 30,
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            return "[error]\nDocker did not respond in time; the code did not finish.", True

        text = self._format(
            stdout.decode(errors="replace"),
            stderr.decode(errors="replace"),
            proc.returncode,
        )
        return text, proc.returncode != 0

    async def close(self) -> None:
        """Nothing to close: each container deletes itself (--rm)."""

    @staticmethod
    def _format(stdout: str, stderr: str, returncode: int) -> str:
        """Same labels as CodeSandbox, so the model sees the same thing on both backends."""
        parts = [
            f"[stdout]\n{CodeSandbox._truncate_head(stdout) if stdout else 'no output'}",
            # The Python traceback goes to stderr: cut it at the beginning so the last line is not lost.
            f"[stderr]\n{CodeSandbox._truncate_tail(stderr) if stderr else 'no error output'}",
        ]
        if returncode != 0:
            extra = EXIT_CODE_MESSAGES.get(returncode, "")
            parts.append(f"[error]\nexit code {returncode}. {extra}".rstrip())
        return "\n".join(parts)

SANDBOXES = {"e2b": CodeSandbox, "docker": DockerSandbox}


def make_sandbox(kind: str | None = None) -> Sandbox:
    """Creates the sandbox chosen by parameter or by the SANDBOX variable (e2b by default)."""
    kind = (kind or os.getenv("SANDBOX", "e2b")).lower()
    if kind not in SANDBOXES:
        raise ValueError(f"Unknown SANDBOX: {kind!r}. Options: {', '.join(SANDBOXES)}")
    return SANDBOXES[kind]()
