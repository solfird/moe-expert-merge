"""Print every table and count of the report from the per-item record files (PROTOCOL section 9).

    python tools/make_tables.py --role validation [--write-selection]
    python tools/make_tables.py --role test

Markdown goes to stdout, JSON to analysis/tables.<role>.json. The test role runs the gate with the selection read from
the committed analysis/selection.json. All logic is in the package `soup_analysis`.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from soup_analysis.cli import make_tables_main

if __name__ == "__main__":
    raise SystemExit(make_tables_main())
