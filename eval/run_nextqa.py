#!/usr/bin/env python3
"""NExT-QA runner: same protocol and CSV schema as run_egoschema.py (questions JSONL carries a `type` column)."""
import sys

import run_egoschema

if __name__ == "__main__":
    sys.exit(run_egoschema.main())
