"""Make the scripts of `analysis/` importable by the tests (they are scripts, not an installed package)."""

import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent
if str(PAPER) not in sys.path:
    sys.path.insert(0, str(PAPER))
