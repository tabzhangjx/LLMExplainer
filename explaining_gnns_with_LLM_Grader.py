"""Compatibility entry point for the original MUTAG experiment."""
import sys
from experiments.cli import main


def runs():
    return main(["explain", "--dataset", "mutag"])


if __name__ == "__main__":
    main(["explain", "--dataset", "mutag", *sys.argv[1:]])
