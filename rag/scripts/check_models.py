"""Confirm every configured model is live. Prints a T1 readiness log and saves it.

Usage (from rag/):  python -m scripts.check_models
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone

from app.config import ConfigError, settings
from app.diagnostics import run_checks


def main() -> int:
    try:
        results = run_checks()
    except ConfigError as e:
        print(f"CONFIG ERROR: {e}")
        return 2

    print(f"{'Role':<11} {'Provider':<11} {'Model':<42} {'OK?':<5} {'ms':>6}  Notes")
    print("-" * 100)
    for r in results:
        print(f"{r.role:<11} {r.provider:<11} {r.model:<42} {'OK' if r.ok else 'FAIL':<5} {r.ms:>6}  {r.note}")

    out = settings().data_dir / "readiness_log.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "results": [r.__dict__ for r in results]}, indent=2))
    print(f"\nSaved {out}")
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
