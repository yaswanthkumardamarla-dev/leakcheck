"""Run the attack on synthetic PII records and save every guess plus a per-field summary.

    python -m scripts.run_eval --records 500 --steps 0,20,50 --name first-gpu

Writes, under --out (default results/):
  raw/<name>/guesses.jsonl   one line per record and setting: text, fields, guess (rescorable later)
  <name>.json                config, timings, and summarize() for each setting

Results are written after every setting, so a run cut short keeps what it finished.
"""
import argparse
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

import torch

from leakcheck import __version__
from leakcheck.attack import DEVICE, GTREmbedder, Inverter
from leakcheck.pii import generate
from leakcheck.score import score_record, summarize


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records", type=int, default=500)
    p.add_argument("--steps", default="0,20,50", help="comma-separated correction step counts")
    p.add_argument("--beam", type=int, default=1, help="sequence beam width (paper's best: 8; slower)")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default=time.strftime("run-%Y%m%d-%H%M%S"))
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    steps_list = [int(s) for s in args.steps.split(",")]

    raw_dir = args.out / "raw" / args.name
    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out / f"{args.name}.json"
    guesses_path = raw_dir / "guesses.jsonl"
    guesses_path.unlink(missing_ok=True)

    t = time.time()
    embedder, inverter = GTREmbedder(), Inverter()
    load_s = time.time() - t
    records = generate(args.records, seed=args.seed, count_tokens=lambda s: len(embedder.tokenizer(s).input_ids))
    emb = embedder.embed([r.text for r in records])

    summary = {
        "config": {**vars(args), "out": str(args.out), "steps": steps_list, "leakcheck_version": __version__},
        "environment": {
            "device": DEVICE,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch": torch.__version__,
            "python": platform.python_version(),
        },
        "load_seconds": round(load_s, 1),
        "settings": {},
    }
    print(f"loaded in {load_s:.0f}s on {summary['environment']['gpu'] or DEVICE}; {len(records)} records", flush=True)

    for steps in steps_list:
        key = f"steps={steps},beam={args.beam}"
        t = time.time()
        guesses = []
        for i in range(0, len(records), args.batch):
            guesses += inverter.invert(emb[i : i + args.batch], steps=steps, beam_width=args.beam)
            print(f"  {key}: {len(guesses)}/{len(records)} ({time.time() - t:.0f}s)", flush=True)
        seconds = time.time() - t

        with guesses_path.open("a", encoding="utf-8") as f:
            for record, guess in zip(records, guesses):
                row = {"setting": key, **asdict(record), "guess": guess,
                       "levels": [fr.level for fr in score_record(record, guess)]}
                f.write(json.dumps(row) + "\n")

        result = summarize(records, guesses)
        result["seconds"] = round(seconds, 1)
        summary["settings"][key] = result
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        rates = "  ".join(f"{k} {v['exact']:.0%}/{v['partial_or_better']:.0%}" for k, v in result["by_kind"].items())
        print(f"{key} done in {seconds:.0f}s | exact/partial+: {rates} | any exact {result['any_exact']:.0%}", flush=True)

    print(f"\nwrote {summary_path} and {guesses_path}")


if __name__ == "__main__":
    main()
