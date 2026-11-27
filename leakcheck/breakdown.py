"""Break a finished run down by value format, as markdown tables.

    leakcheck breakdown results/gpu-1000.json [--setting defense=none,steps=20,beam=1]

Splits dates by how they're written, amounts by meaningful digits, and the rest by record type, to show
which formats leak.
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


def group_of(kind: str, value: str, parts: list[str], domain: str) -> str:
    if kind == "date":
        if re.match(r"[A-Za-z]", value):
            return "in words (March 3, 2024)"
        return "ISO (2024-03-03)" if value[4] == "-" else "US numeric (03/03/2024)"
    if kind == "amount":
        # Meaningful digits: every digit of an amount with cents; otherwise all but trailing zeros
        # ($130,000 has 2, $480.37 has 5).
        digits = parts[0]
        n = len(digits.replace(".", "")) if "." in digits else len(digits.rstrip("0") or "0")
        return f"{min(n, 5)}{'+' if n >= 5 else ''} meaningful digits"
    return domain


def main(argv: list[str] | None = None):
    p = argparse.ArgumentParser(prog="leakcheck breakdown", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("summary", type=Path)
    p.add_argument("--setting", help="default: the undefended 20-step setting")
    args = p.parse_args(argv)

    raw = args.summary.parent / "raw" / args.summary.stem / "guesses.jsonl"
    if args.setting is None:
        settings = json.loads(args.summary.read_text(encoding="utf-8"))["settings"]
        args.setting = next(k for k in ("defense=none,steps=20,beam=1", "steps=20,beam=1") if k in settings)
    groups = defaultdict(lambda: defaultdict(list))
    for line in raw.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["setting"] != args.setting:
            continue
        for f, level in zip(row["fields"], row["levels"]):
            groups[f["kind"]][group_of(f["kind"], f["value"], f["parts"], row["domain"])].append(level)

    for kind in ("name", "date", "amount", "email", "phone"):
        print(f"\n**{kind}** ({args.setting})\n")
        print("| group | n | exact | partial or better |\n|---|---:|---:|---:|")
        for group, levels in sorted(groups[kind].items(), key=lambda kv: (len(kv[0]), kv[0])):
            n = len(levels)
            print(f"| {group} | {n} | {levels.count('exact') / n:.1%} | {(n - levels.count('none')) / n:.1%} |")


if __name__ == "__main__":
    main()
