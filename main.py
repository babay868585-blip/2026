#!/usr/bin/env python3
"""Development entry point for the 2026 voice assistant.

Prefer ``python -m assistant_2026`` after installing the project, or run this
script directly from the repository root:

    python main.py console
    python main.py dev
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from assistant_2026.agent import main  # noqa: E402

if __name__ == "__main__":
    main()
