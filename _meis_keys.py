"""Centralised API-key loader.

Resolution order (first hit wins):
  1. ``RUOLI_*`` env vars from ``~/.api_keys`` (the user's shared
     setup; sourced by .bashrc so already in env in interactive
     shells, but we also parse the file directly for non-login
     subprocesses).
  2. Legacy ``OPENAI_API_KEY`` / ``GEMINI_API_KEY`` env vars or a
     ``.env`` next to this file.

Usage:
  from _meis_keys import GPT_KEY, GEMINI_KEY, CLAUDE_KEY, RUOLI_BASE_URL
"""

from __future__ import annotations

import os
from pathlib import Path


def _load_dotfile(path: Path) -> None:
    """Parse `KEY=val` and `export KEY=val` lines into os.environ."""
    if not path.exists():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        k, _, v = line.partition("=")
        v = v.strip().strip('"').strip("'")
        os.environ.setdefault(k.strip(), v)


# 1. ~/.api_keys (RUOLI_*) — primary
_load_dotfile(Path.home() / ".api_keys")

# 2. legacy MEIS/.env (OPENAI_API_KEY, GEMINI_API_KEY) — fallback
try:
    from dotenv import load_dotenv  # type: ignore
    _ENV_PATH = Path(__file__).resolve().parent / ".env"
    if _ENV_PATH.exists():
        load_dotenv(_ENV_PATH)
except ImportError:
    _load_dotfile(Path(__file__).resolve().parent / ".env")


def _resolve(*names: str) -> str | None:
    for n in names:
        v = os.environ.get(n)
        if v:
            return v
    return None


def _require(*names: str) -> str:
    v = _resolve(*names)
    if not v:
        raise RuntimeError(
            f"Required env var(s) {names!r} not set. "
            f"Add to ~/.api_keys (RUOLI_*) or MEIS/.env."
        )
    return v


GPT_KEY = _require("RUOLI_GPT_KEY", "OPENAI_API_KEY")
GEMINI_KEY = _require("RUOLI_GEMINI_KEY", "GEMINI_API_KEY")
CLAUDE_KEY = _resolve("RUOLI_CLAUDE_KEY", "ANTHROPIC_API_KEY")  # optional
RUOLI_BASE_URL = (_resolve("RUOLI_BASE_URL", "OPENAI_BASE_URL")
                  or "https://ruoli.dev")
# Always expose the OpenAI-compatible /v1 endpoint
if not RUOLI_BASE_URL.rstrip("/").endswith("/v1"):
    RUOLI_BASE_URL = RUOLI_BASE_URL.rstrip("/") + "/v1"
