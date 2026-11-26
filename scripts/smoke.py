"""Check the pipeline runs end to end: generate a few PII records, embed, invert, score, print."""
import json
import sys
import time

from leakcheck.attack import GTREmbedder, Inverter
from leakcheck.pii import generate
from leakcheck.score import score_record, summarize

N = int(sys.argv[1]) if len(sys.argv) > 1 else 6

if __name__ == "__main__":
    t = time.time()
    embedder, inverter = GTREmbedder(), Inverter()
    print(f"loaded in {time.time() - t:.0f}s")

    records = generate(N, seed=0, count_tokens=lambda s: len(embedder.tokenizer(s).input_ids))
    emb = embedder.embed([r.text for r in records])
    for steps in (0, 5):
        t = time.time()
        guesses = inverter.invert(emb, steps=steps)
        print(f"\n--- {steps} correction steps, {time.time() - t:.0f}s")
        for record, guess in zip(records, guesses):
            marks = " ".join(f"{fr.kind}={fr.level}" for fr in score_record(record, guess))
            print(f"  orig:  {record.text}\n  guess: {guess}\n         {marks}")
        print(json.dumps(summarize(records, guesses), indent=2))
