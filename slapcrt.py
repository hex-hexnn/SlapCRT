#!/usr/bin/env python3
"""
Convenient launcher script for the SlapCRT (`slapcrt`) project.
It automatically adds the `src/` directory to the import path, so you can run the
application directly from the repository root:

    python slapcrt.py --mock
    python slapcrt.py --mock --demo
    python slapcrt.py auth
    python slapcrt.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from slapcrt.cli.main import main_entry  # noqa: E402

if __name__ == "__main__":
    main_entry()
