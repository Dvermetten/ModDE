"""Add new regression cases from a freshly generated snapshot to a stored one.

New modules add regression cases. On Windows the snapshot is regenerated locally; the Linux and
macOS snapshots come from the CI artifacts (`regression-snapshot-<os>-py<version>`), which contain *all*
cases. This tool copies only the cases that the stored snapshot lacks, and reports existing cases
that differ (beyond the test tolerance, or in the last bits), so that an unintended behaviour
change is not merged by accident.

    python tools/merge_snapshot.py path/to/artifact/snapshot_linux-gcc.json
    python tools/merge_snapshot.py new.json --into tests/regression/snapshot_linux-gcc.json

By default the target is the snapshot of the same name in tests/regression/. Existing cases are
never overwritten; with differences beyond the tolerance the tool stops without writing.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RTOL = 1e-6  # as tests/test_regression.py


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("new", type=Path, help="freshly generated snapshot (e.g. a CI artifact)")
    ap.add_argument("--into", type=Path, help="stored snapshot (default: tests/regression/<same name>)")
    args = ap.parse_args(argv)
    target = args.into or ROOT / "tests" / "regression" / args.new.name
    new = json.loads(args.new.read_text(encoding="utf-8"))
    old = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}

    def close(a, b):  # the comparison of tests/test_regression.py
        return len(a) == len(b) and all(
            x == y or (math.isfinite(y) and abs(y - x) <= RTOL * max(1.0, abs(x))) for x, y in zip(a, b))

    added = [k for k in new if k not in old]
    removed = [k for k in old if k not in new]
    beyond = [k for k in old if k in new and not close(old[k], new[k])]
    last_bits = [k for k in old if k in new and old[k] != new[k] and k not in beyond]
    print(f"{target.name}: {len(added)} new case(s): {', '.join(added) or '-'}")
    if last_bits:
        print(f"  last-bit differences (within tolerance, stored values kept): {', '.join(last_bits)}")
    if removed:
        print(f"  cases only in the stored snapshot (kept): {', '.join(removed)}")
    if beyond:
        print(f"  DIFFERENT beyond the tolerance: {', '.join(beyond)}; not merged. Regenerate the "
              "whole snapshot if the change is intended.", file=sys.stderr)
        return 1
    order = list(new) + removed
    merged = {k: (old[k] if k in old else new[k]) for k in order}
    target.write_text(json.dumps(merged, indent=1), encoding="utf-8")
    print(f"  wrote {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
