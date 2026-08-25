"""Shared bits for the examples: import path, sample media, result printing.

Importing this module makes ``src/`` importable, so the examples run with
``python examples/01_text_basic.py`` even without ``pip install -e .``.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# Public sample media from the Gemma cookbook — no local files needed.
SAMPLE_IMAGE = (
    "https://raw.githubusercontent.com/google-gemma/cookbook/refs/heads/main/"
    "apps/sample-data/GoldenGate.png"
)
SAMPLE_AUDIO = (
    "https://raw.githubusercontent.com/google-gemma/cookbook/refs/heads/main/"
    "apps/sample-data/journal1.wav"
)


def show(title: str, result) -> None:
    """Print a GenerationResult with its reasoning and cost."""
    print(f"\n=== {title} ===")
    if result.thinking:
        print(f"[thinking]\n{result.thinking}\n")
    print(result.text)
    print(
        f"\n-- {result.input_tokens} in / {result.output_tokens} out "
        f"in {result.latency_s:.1f}s"
    )
