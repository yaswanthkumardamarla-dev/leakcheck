"""leakcheck: measure how much personal data an inversion attack recovers from text embeddings.

usage: leakcheck <command> [options]     (leakcheck <command> -h for a command's options)

commands:
  run        attack synthetic PII records, with and without defenses, and save the results
  report     turn a finished run into a self-contained HTML report
  invert     attack sentences of your own and print what comes back
  breakdown  print a run's recovery rates by value format, as markdown tables
  rescore    re-grade a finished run with the current scorer
"""
from __future__ import annotations

import importlib
import sys

from leakcheck import __version__

COMMANDS = {"run": "leakcheck.run", "report": "leakcheck.report", "invert": "leakcheck.invert",
            "breakdown": "leakcheck.breakdown", "rescore": "leakcheck.rescore"}


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__.strip())
        return
    if argv[0] in ("-V", "--version"):
        print(f"leakcheck {__version__}")
        return
    command, rest = argv[0], argv[1:]
    if command not in COMMANDS:
        sys.exit(f"leakcheck: unknown command {command!r}; one of: {', '.join(COMMANDS)}")
    importlib.import_module(COMMANDS[command]).main(rest)  # imported lazily: only run and invert load models


if __name__ == "__main__":
    main()
