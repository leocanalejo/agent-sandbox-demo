"""Checks the isolation of the SDK agent (agent_sdk/compose.yaml).

Requirements: Docker running and .env with ANTHROPIC_API_KEY (only for the proxy).
Usage, from the project root:
    python -m tests.check_agent_container                # no API cost
    python -m tests.check_agent_container --with-agent   # also runs a real question (~$0.002)
"""
import json
import subprocess
import sys
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
CHECKS_SCRIPT = ROOT / "tests" / "agent_container_checks.py"
COMPOSE = ["docker", "compose", "-f", "agent_sdk/compose.yaml", "--env-file", ".env"]
INSPECT_NAME = "sdk-agent-inspect"
QUESTION = "What was KO's worst drawdown in 2022?"

# Memory bomb: writes 100 MB blocks until the kernel kills it (2 GB limit).
MEMORY_BOMB = "x = []\nwhile True: x.append(b'x' * (100 * 1024**2))"

failures = 0


def compose(*args: str, timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run([*COMPOSE, *args], cwd=ROOT, capture_output=True, text=True, timeout=timeout)


def report(name: str, ok: bool, detail: str = "") -> None:
    global failures
    failures += not ok
    print(f"{'OK  ' if ok else 'FAIL'} {name}" + ("" if ok or not detail else f"  ({detail})"))


def main() -> None:
    real_key = dotenv_values(ROOT / ".env").get("ANTHROPIC_API_KEY")
    if not real_key:
        sys.exit("ANTHROPIC_API_KEY is missing from .env (the proxy needs it).")

    print("Building images...")
    build = compose("build", "-q", timeout=900)
    if build.returncode != 0:
        sys.exit(build.stderr)

    try:
        print("\n== Inside the agent's container (1-9)")
        checks = compose("run", "--rm", "-v", f"{CHECKS_SCRIPT}:/checks.py:ro",
                         "--entrypoint", "python", "agent", "/checks.py")
        print(checks.stdout.rstrip())
        report("all internal checks", checks.returncode == 0, checks.stderr.strip()[-300:])

        print("\n== Resource limits (10)")
        bomb = compose("run", "--rm", "--entrypoint", "python", "agent", "-c", MEMORY_BOMB)
        report("10. memory bomb killed by the kernel", bomb.returncode == 137, f"exit {bomb.returncode}")

        print("\n== From the Mac (11-12)")
        compose("run", "-d", "--name", INSPECT_NAME, "--entrypoint", "sleep", "agent", "60")
        inspect = subprocess.run(["docker", "inspect", INSPECT_NAME, "--format", "{{json .Config.Env}}"],
                                 capture_output=True, text=True)
        subprocess.run(["docker", "rm", "-f", INSPECT_NAME], capture_output=True)
        env = json.loads(inspect.stdout or "[]")
        report("12. docker inspect of the agent: key = placeholder",
               "ANTHROPIC_API_KEY=placeholder" in env and not any(real_key in v for v in env))

        if "--with-agent" in sys.argv:
            print("\n== End to end, with the API (13)")
            run = compose("run", "--rm", "agent", QUESTION)
            report("13. the agent answers the KO question (16.66)",
                   "16,66" in run.stdout or "16.66" in run.stdout, run.stdout.strip()[-300:])

        # Last, so it includes what went through the proxy in all the previous checks.
        logs = compose("logs", "proxy").stdout
        report("11. the proxy log does not contain the key", real_key not in logs)
        report("11b. the proxy logged the blocked path from check 8", "BLOCKED GET /v1/models" in logs)
        if "--with-agent" in sys.argv:
            report("13b. the proxy forwarded the model calls", "POST /v1/messages -> 200" in logs)
    finally:
        compose("down")   # stops the proxy and removes the networks, even if something failed

    print(f"\n{'All OK' if failures == 0 else f'{failures} FAILURE(S)'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
