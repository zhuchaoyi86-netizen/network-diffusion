"""Compare generated CSV data with the published reference runs."""
import csv
from pathlib import Path
from math import isclose

ROOT = Path(__file__).resolve().parents[1]


def equal(a, b):
    if a == b:
        return True
    try:
        return isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-12)
    except ValueError:
        return False


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.reader(f))


def verify():
    for name in ("exp1_summary.csv", "exp2_summary.csv", "exp3_summary.csv",
                 "seeding/summary.csv", "seeding/runs.csv"):
        ref = ROOT / "reference" / name
        new = ROOT / "results" / (name if "/" in name else "tables/" + name)
        expected, actual = read(ref), read(new)
        if not expected or len(expected) != len(actual):
            raise SystemExit(f"Unexpected row count in {new}")
        for i, (left, right) in enumerate(zip(expected, actual), 1):
            if len(left) != len(right) or not all(map(equal, left, right)):
                raise SystemExit(f"Mismatch in {name}, row {i}")
        print(f"OK  {name}  ({len(actual)-1} rows)")


if __name__ == "__main__":
    verify()
