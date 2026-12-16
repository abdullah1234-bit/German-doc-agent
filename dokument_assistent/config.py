"""All settings in one place. Values can be overridden with environment variables or a local .env file."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Load a local .env file if present (tiny parser, no extra dependency).
# Your API key lives only there or in your shell, never in the code.
_env = ROOT / ".env"
if _env.exists():
    for line in _env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())

# --- Which model provider runs extraction and the agent ---
PROVIDER = os.getenv("DOKU_PROVIDER", "gemini").lower()  # "gemini" or "claude"

# Flash-Lite has its own free daily quota, separate from Flash, so it is the default.
GEMINI_MODEL = os.getenv("DOKU_GEMINI_MODEL", "gemini-3.5-flash-lite")
CLAUDE_MODEL = os.getenv("DOKU_CLAUDE_MODEL", "claude-opus-5-5")

# --- Data folders ---
DATA_DIR = Path(os.getenv("DOKU_DATA", str(ROOT / "data")))
SYNTH_DIR = DATA_DIR / "synthetic"   # generated eval set (not committed, rebuilt from a seed)
SAMPLES_DIR = ROOT / "samples"        # a few committed fictional PDFs for the demo
