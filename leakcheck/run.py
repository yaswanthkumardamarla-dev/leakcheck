"""Run the attack on synthetic PII records, with and without defenses, and save every guess.

    leakcheck run --records 1000 --steps 20 --defenses none,noise:0.5,int8,binary --name defenses

Writes, under --out (default results/):
  raw/<name>/guesses.jsonl   one line per record and setting: text, fields, guess (rescorable later)
  <name>.json                config, timings, summarize() for each setting, and with --utility the
                             search quality (SciFact nDCG@10) each defense leaves

Results are written after every setting, so a run cut short keeps what it finished.
"""
import argparse
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

import torch

from leakcheck import __version__, defenses, utility
from leakcheck.attack import DEVICE, GTREmbedder, Inverter
from leakcheck.pii import generate
from leakcheck.score import score_record, summarize


def invert_fitting_memory(inverter, emb: torch.Tensor, steps: int, beam: int) -> list[str]:
    """Invert a batch; if the GPU runs out of memory, split it in half and retry each half. Beam search
    needs far more memory per sentence, so a batch size that fits without it may not fit with it."""
    try:
        return inverter.invert(emb, steps=steps, beam_width=beam)
    except torch.OutOfMemoryError:
        if len(emb) == 1:
            raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        half = len(emb) // 2
        print(f"    out of GPU memory at {len(emb)} sentences; retrying as {half} + {len(emb) - half}", flush=True)
        return invert_fitting_memory(inverter, emb[:half], steps, beam) + invert_fitting_memory(inverter, emb[half:], steps, beam)


def main(argv: list[str] | None = None):
    p = argparse.ArgumentParser(prog="leakcheck run", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records", type=int, default=500)
    p.add_argument("--steps", default="20", help="comma-separated correction step counts")
    p.add_argument("--beam", type=int, default=1, help="sequence beam width (paper's best: 8; slower)")
    p.add_argument("--defenses", default="none", help=f"comma-separated, from: {', '.join(defenses.SPECS)}")
    p.add_argument("--utility", action="store_true", help="also measure each defense's search quality on SciFact")
    p.add_argument("--utility-docs", type=int, default=None, help="smaller SciFact corpus, for quick checks")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default=time.strftime("run-%Y%m%d-%H%M%S"))
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args(argv)
    steps_list = [int(s) for s in args.steps.split(",")]
    defense_list = args.defenses.split(",")
    for spec in defense_list:  # fail on a typo now, not an hour in
        defenses.apply(spec, torch.zeros(2, 2))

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
        "config": {**vars(args), "out": str(args.out), "steps": steps_list, "defenses": defense_list,
                   "leakcheck_version": __version__},
        "environment": {
            "device": DEVICE,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch": torch.__version__,
            "python": platform.python_version(),
        },
        "load_seconds": round(load_s, 1),
        "utility": {},
        "settings": {},
    }
    save = lambda: summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"loaded in {load_s:.0f}s on {summary['environment']['gpu'] or DEVICE}; {len(records)} records", flush=True)

    if args.utility:
        t = time.time()
        bench = utility.load_scifact(args.utility_docs)
        doc_emb = embedder.embed(bench.doc_texts)
        query_emb = embedder.embed(bench.query_texts)
        clean = utility.ndcg_at_10(query_emb, doc_emb, bench)
        for spec in defense_list:
            score = utility.ndcg_at_10(query_emb, defenses.apply(spec, doc_emb, args.seed), bench)
            summary["utility"][spec] = {"ndcg@10": round(score, 4), "vs_none": round(score / clean, 4)}
            print(f"  search quality with {spec}: nDCG@10 {score:.3f} ({score / clean:.0%} of undefended)", flush=True)
        summary["utility_benchmark"] = {"name": "SciFact", "docs": len(bench.doc_ids), "queries": len(bench.query_ids),
                                        "seconds": round(time.time() - t, 1)}
        save()

    for spec in defense_list:
        stored = defenses.apply(spec, emb, args.seed)
        for steps in steps_list:
            key = f"defense={spec},steps={steps},beam={args.beam}"
            t = time.time()
            guesses = []
            for i in range(0, len(records), args.batch):
                guesses += invert_fitting_memory(inverter, stored[i : i + args.batch], steps, args.beam)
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
            save()

            rates = "  ".join(f"{k} {v['exact']:.0%}/{v['partial_or_better']:.0%}" for k, v in result["by_kind"].items())
            print(f"{key} done in {seconds:.0f}s | exact/partial+: {rates} | any exact {result['any_exact']:.0%}", flush=True)

    print(f"\nwrote {summary_path} and {guesses_path}")


if __name__ == "__main__":
    main()
