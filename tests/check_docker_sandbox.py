"""Checks the hardening of DockerSandbox by calling it directly (without the agent,
because the hooks would block several of these snippets).

Requirements: Docker running and the image built (docker build -t run-code-sandbox docker/).
Usage, from the project root:
    python -m tests.check_docker_sandbox
"""
import asyncio
import time

from agent.sandbox import DockerSandbox

# (name, code, should it fail?, text that must appear in the output)
CASES = [
    ("print", "print(1 + 1)", False, "2"),
    ("read CSV", "import pandas as pd\nprint(len(pd.read_csv('/home/user/data/ko_us_d.csv')) > 0)", False, "True"),
    ("no root", "import os; print('uid', os.getuid())", False, "uid 1000"),
    ("no network", "import urllib.request\nurllib.request.urlopen('https://example.com', timeout=5)", True, "URLError"),
    ("/ read-only", "open('/x.txt', 'w').write('x')", True, "Read-only file system"),
    ("data read-only", "open('/home/user/data/x.txt', 'w').write('x')", True, "Read-only file system"),
    ("/tmp writable", "open('/tmp/x.txt', 'w').write('x'); print('ok')", False, "ok"),
    ("no state", "x = 1", False, "no output"),
    ("no state (2)", "print(x)", True, "NameError"),
    ("memory cap", "x = []\nwhile True: x.append(bytearray(50 * 1024**2))", True, "exit code 137"),
    ("timeout", "while True: pass", True, "exit code 124"),
]


async def main() -> None:
    sandbox = DockerSandbox()
    failures = 0
    for name, code, should_fail, expected in CASES:
        start = time.time()
        text, is_error = await sandbox.run_code(code)
        ok = is_error == should_fail and expected in text
        failures += not ok
        print(f"{'OK  ' if ok else 'FAIL'} {name:18} {time.time() - start:5.1f}s")
        if not ok:
            print(f"     expected is_error={should_fail} and '{expected}', got is_error={is_error}:\n{text}\n")
    await sandbox.close()
    print(f"\n{len(CASES) - failures}/{len(CASES)} checks OK")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    asyncio.run(main())
