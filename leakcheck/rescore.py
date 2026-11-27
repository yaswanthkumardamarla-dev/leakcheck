"""Re-score a finished run with the current scorer, without inverting anything again.

    leakcheck rescore results/gpu-1000.json

Reads results/raw/<name>/guesses.jsonl next to the summary, recomputes every field's level and each
setting's summary, and rewrites both files. Timings and config are kept.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from leakcheck.pii import Field, Record
from leakcheck.score import score_record, summarize


def record_of(row: dict) -> Record:
    return Record(row["domain"], row["text"], tuple(Field(f["kind"], f["value"], tuple(f["parts"])) for f in row["fields"]))


def rescore(summary_path: Path) -> dict:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    guesses_path = summary_path.parent / "raw" / summary_path.stem / "guesses.jsonl"
    rows = [json.loads(line) for line in guesses_path.read_text(encoding="utf-8").splitlines() if line]

    by_setting = defaultdict(list)
    for row in rows:
        row["levels"] = [fr.level for fr in score_record(record_of(row), row["guess"])]
        by_setting[row["setting"]].append(row)

    for key, setting_rows in by_setting.items():
        result = summarize([record_of(r) for r in setting_rows], [r["guess"] for r in setting_rows])
        old = summary["settings"].get(key, {})
        summary["settings"][key] = {**result, **{k: old[k] for k in old if k not in result}}

    guesses_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None):
    p = argparse.ArgumentParser(prog="leakcheck rescore", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("summaries", nargs="+", type=Path, help="run summaries, e.g. results/gpu-1000.json")
    for path in p.parse_args(argv).summaries:
        before = json.loads(Path(path).read_text(encoding="utf-8"))["settings"]
        after = rescore(Path(path))["settings"]
        print(path)
        for key in after:
            for kind, new in after[key]["by_kind"].items():
                old = before.get(key, {}).get("by_kind", {}).get(kind, {})
                if old and (old["exact"], old["partial_or_better"]) != (new["exact"], new["partial_or_better"]):
                    print(f"  {key} {kind}: exact {old['exact']:.1%} -> {new['exact']:.1%}, "
                          f"partial+ {old['partial_or_better']:.1%} -> {new['partial_or_better']:.1%}")


if __name__ == "__main__":
    main()
