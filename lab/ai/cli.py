"""One call of the Claude Code CLI in print mode (existing login; no API key is stored)."""
from __future__ import annotations

import os
import subprocess
import tempfile

CLI = os.environ.get("LAB_AI_CLI", "/root/.local/bin/claude")
MODEL = os.environ.get("LAB_AI_MODEL", "sonnet")


def ask(prompt: str, *, model: str | None = None, tools: tuple[str, ...] = (), timeout: int = 900) -> str:
    """Return the model's text answer. ``tools`` empty = no tools at all (plain text answer)."""
    cmd = [CLI, "-p", "--model", model or MODEL, "--output-format", "text", "--strict-mcp-config",
           "--tools", ",".join(tools)]                     # "" = no tool at all
    if tools:
        cmd += ["--allowedTools", ",".join(tools)]
    with tempfile.TemporaryDirectory(prefix="lab_ai_") as d:        # no CLAUDE.md / project context
        r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=timeout, cwd=d,
                           env=dict(os.environ, HOME=os.environ.get("HOME", "/root")))
    if r.returncode != 0:
        raise RuntimeError(f"claude cli rc={r.returncode}: {(r.stderr or r.stdout)[-400:]}")
    return r.stdout.strip()
