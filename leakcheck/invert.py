"""Attack sentences of your own: embed each, invert the embedding, and print what comes back.

    leakcheck invert "Called Dana Reyes at 415-555-0199 about the $1,250 refund."
    leakcheck invert --file notes.txt --defense noise:0.5

Each sentence should fit in 32 tokens, the length the pretrained inverter was trained on; longer ones
are cut there. On CPU, expect several seconds per sentence at 20 correction steps.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from leakcheck import defenses
from leakcheck.pii import MAX_TOKENS, generate
from leakcheck.score import token_f1

# Quantization and binary storage are calibrated over a whole stored set, so a handful of sentences
# is defended alongside this many synthetic ones, as it would be inside a real database.
CALIBRATION_RECORDS = 256


def main(argv: list[str] | None = None):
    p = argparse.ArgumentParser(prog="leakcheck invert", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("texts", nargs="*", help="sentences to attack")
    p.add_argument("--file", type=Path, help="a text file with one sentence per line")
    p.add_argument("--steps", type=int, default=20, help="correction steps (default 20)")
    p.add_argument("--defense", default="none", help=f"apply a defense first, from: {', '.join(defenses.SPECS)}")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--show-steps", action="store_true", help="print the guess after every correction step")
    args = p.parse_args(argv)

    texts = list(args.texts)
    if args.file:
        texts += [line.strip() for line in args.file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not texts:
        p.error("give sentences to attack, or --file")
    defenses.apply(args.defense, torch.zeros(2, 2))  # fail on a typo before loading models

    from leakcheck.attack import GTREmbedder, Inverter  # slow: loads torch models

    embedder, inverter = GTREmbedder(), Inverter()
    emb = embedder.embed(texts)
    if args.defense in ("int8", "int4", "binary"):
        calibration = embedder.embed([r.text for r in generate(CALIBRATION_RECORDS, seed=args.seed + 1)])
        stored = defenses.apply(args.defense, torch.cat([emb, calibration]), args.seed)[: len(texts)]
    else:
        stored = defenses.apply(args.defense, emb, args.seed)
    if args.show_steps:
        for step, step_guesses in inverter.invert_steps(stored, steps=args.steps):
            for i, g in enumerate(step_guesses):
                prefix = f"[{i + 1}] " if len(texts) > 1 else ""
                print(f"step {step:>2}  {prefix}{' '.join(g.split())}", flush=True)
        guesses = step_guesses
    else:
        guesses = inverter.invert(stored, steps=args.steps)

    for text, guess in zip(texts, guesses):
        n_tokens = len(embedder.tokenizer(text).input_ids)
        print(f"\noriginal:  {text}")
        print(f"recovered: {' '.join(guess.split())}")
        note = f"  (longer than {MAX_TOKENS} tokens: {n_tokens}; recovery is cut short)" if n_tokens > MAX_TOKENS else ""
        print(f"word overlap {token_f1(text, guess):.0%}{note}")


if __name__ == "__main__":
    main()
