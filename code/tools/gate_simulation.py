"""Simulate the complete gate procedure of PROTOCOL A0.7 (selection on validation, fixed-order gate on test).

    python tools/gate_simulation.py [--config analysis/gate_simulation.config.json] [--n-sims 2000] [--grid]

Item counts come from items/MANIFEST.json. Every other parameter is in the JSON config; the defaults are PLACEHOLDERS.
All logic is in the package `soup_analysis`, which runs its own selection and gate functions on simulated data.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from soup_analysis.cli import gate_simulation_main

if __name__ == "__main__":
    raise SystemExit(gate_simulation_main())
