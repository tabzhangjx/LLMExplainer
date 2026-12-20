"""Inspect a released response log without sending requests or assuming sample order."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .LLM_solution import parse_grade

DEFAULT = Path(__file__).resolve().parents[1] / "data/12_04_2023_17-40-06LLM_log_gpt35.json"


def summarize(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("Expected an array of [class label, response] pairs")
    counts = Counter()
    for _, response in rows:
        try:
            counts[parse_grade(response)] += 1
        except ValueError:
            continue
    return {
        "responses": len(rows),
        "grades": dict(sorted(counts.items())),
        "unparsed": len(rows) - sum(counts.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT)
    print(json.dumps(summarize(parser.parse_args().path), indent=2))


if __name__ == "__main__":
    main()
