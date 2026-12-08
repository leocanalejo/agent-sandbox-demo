"""
Resume Generator using Claude Agent SDK

Researches a person's professional background and generates
a professional 1-page resume as a .docx file.

Usage:
    python resume-generator.py "Person Name"

Requirements (in your venv):
    pip install claude-agent-sdk python-docx python-dotenv

Optional, to check that the resume really fits on one page:
    brew install --cask libreoffice
"""

import asyncio
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from claude_agent_sdk import (
    query,
    ClaudeAgentOptions,
    AssistantMessage,
    UserMessage,
    ResultMessage,
    TextBlock,
    ToolUseBlock,
    ToolResultBlock,
)

# Loads ANTHROPIC_API_KEY from .env only for this process
# (it is not exported to your shell, so Claude Code keeps using your Pro plan).
load_dotenv()

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

MODEL = "claude-sonnet-5-5"
MAX_TURNS = 30
RESULT_PREVIEW_CHARS = 200

OUTPUT_DIR = Path.cwd() / "agent" / "custom_scripts"
BUILD_SCRIPT = OUTPUT_DIR / "build_resume.py"
RESUME_PATH = OUTPUT_DIR / "resume.docx"

SYSTEM_PROMPT = """
You are a professional resume writer.

Research a person and create a professional 1-page .docx resume.

WORKFLOW:
1. Research the person's professional background using WebSearch and WebFetch.
2. Look for information on LinkedIn, GitHub, company websites,
   personal websites, and other reliable public sources.
3. Identify professional experience, education, and skills.
4. Write a Python script that builds the .docx with the python-docx library,
   then run it with Bash using the exact Python interpreter given in the prompt.

PAGE FIT (must be exactly 1 page):
- Margins: 0.5 inch on all sides.
- Name: 24pt.
- Section headers: 12pt.
- Body: 10pt.
- 2-3 bullet points per job.
- Bullet points: approximately 80-100 characters each.
- Maximum 3 job roles.
- Professional summary: maximum 2 lines.
- Skills section: maximum 2 lines.

IMPORTANT:
- Use only verifiable information from public sources.
- Never invent professional experience, education, dates, or skills.
  If something cannot be verified, leave it out.
- If you cannot find enough reliable information, say so instead of filling gaps.
- Prioritize the most relevant and recent experience.
- Include dates and company names whenever available.
- Use a clean, professional resume layout.
- Save files only at the exact paths given in the prompt.
- At the end, list the sources you used.
"""


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def preview(value, limit: int = RESULT_PREVIEW_CHARS) -> str:
    """Short, single-line preview of a tool result."""
    text = json.dumps(value, default=str, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + "..."


def count_pdf_pages(pdf_path: Path) -> int:
    """Rough page count of a PDF without extra dependencies."""
    data = pdf_path.read_bytes()
    return len(re.findall(rb"/Type\s*/Page(?!s)", data))


def check_page_count(docx_path: Path) -> None:
    """
    The harness (not the agent) verifies the page count by rendering the
    .docx to PDF with LibreOffice. python-docx alone cannot know how many
    pages a document takes.
    """
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        print("ℹ️  LibreOffice not found: open the .docx and check it fits on 1 page.")
        return

    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [soffice, "--headless", "--convert-to", "pdf", "--outdir", tmp, str(docx_path)],
            check=False,
            capture_output=True,
            timeout=120,
        )
        pdf_path = Path(tmp) / (docx_path.stem + ".pdf")
        if not pdf_path.exists():
            print("⚠️  Could not convert the .docx to PDF to check the page count.")
            return
        pages = count_pdf_pages(pdf_path)
        status = "✅" if pages == 1 else "❌"
        print(f"{status} Page count: {pages}")


def print_message(message) -> None:
    """Human-readable output for each message the agent streams."""
    if isinstance(message, AssistantMessage):
        for block in message.content:
            if isinstance(block, TextBlock):
                print(block.text)
            elif isinstance(block, ToolUseBlock):
                if block.name == "WebSearch" and "query" in block.input:
                    print(f'\n🔍 Searching: "{block.input["query"]}"')
                elif block.name == "WebFetch" and "url" in block.input:
                    print(f"\n🌐 Reading: {block.input['url']}")
                else:
                    print(f"\n🔧 Using tool: {block.name}")

    elif isinstance(message, UserMessage) and isinstance(message.content, list):
        for block in message.content:
            if isinstance(block, ToolResultBlock):
                marker = "⚠️ " if block.is_error else "↳"
                print(f"   {marker} Result: {preview(block.content)}")

    elif isinstance(message, ResultMessage):
        print("\n" + "=" * 50)
        print(f"📊 Agent finished: {message.subtype}")
        if message.is_error:
            print("❌ Agent reported an error.")
        # Useful numbers to compare with your hand-written loop
        print(f"🔁 Turns: {getattr(message, 'num_turns', '?')}")
        cost = getattr(message, "total_cost_usd", None)
        if cost is not None:
            print(f"💵 Cost: ${cost:.4f}")
        duration_ms = getattr(message, "duration_ms", None)
        if duration_ms is not None:
            print(f"⏱️  Duration: {duration_ms / 1000:.1f}s")


# ---------------------------------------------------------------------
# Resume generator
# ---------------------------------------------------------------------

async def generate_resume(person_name: str) -> None:
    print(f"\n📝 Generating resume for: {person_name}")
    print("=" * 50)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    prompt = f"""
Research "{person_name}" and create a professional 1-page resume as a .docx file.

Research their:
- Professional background
- Employment history
- Education
- Technical and professional skills
- Relevant achievements

Use reliable public sources and verify the information.

Files:
- Write the build script to: {BUILD_SCRIPT}
- Save the resume to: {RESUME_PATH}

Run the build script with this exact Python interpreter (it has python-docx installed):
{sys.executable} {BUILD_SCRIPT}

Follow all formatting and page-fit requirements from your system prompt.
"""

    options = ClaudeAgentOptions(
        model=MODEL,
        max_turns=MAX_TURNS,
        # The agent works inside the output folder, not your whole project.
        cwd=str(OUTPUT_DIR),
        allowed_tools=["WebSearch", "WebFetch", "Bash", "Write", "Read", "Glob"],
        system_prompt=SYSTEM_PROMPT,
    )

    async for message in query(prompt=prompt, options=options):
        print_message(message)

    # Checked after the loop, so it runs however the agent finished.
    print("=" * 50)
    if RESUME_PATH.exists():
        print(f"📄 Resume saved to: {RESUME_PATH}")
        print(f"📦 File size: {RESUME_PATH.stat().st_size:,} bytes")
        check_page_count(RESUME_PATH)
    else:
        print("❌ Resume file was not created. Check the output above for errors.")
    print("=" * 50 + "\n")


# ---------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------

def main() -> None:
    if len(sys.argv) >= 2:
        person_name = " ".join(sys.argv[1:]).strip()
    else:
        person_name = input("Enter person's name: ").strip()

    if not person_name:
        print("❌ Person name cannot be empty.")
        return

    try:
        asyncio.run(generate_resume(person_name))
    except KeyboardInterrupt:
        print("\n⏹️  Stopped by user.")


if __name__ == "__main__":
    main()