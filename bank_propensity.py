"""
Term-Deposit Propensity Model (UCI Bank Marketing dataset, 41,188 customer contacts)
Goal: rank customers by likelihood of subscribing so campaigns can target the best deciles.
Run:  python bank_propensity.py
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bank_propensity.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
