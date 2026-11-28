"""Build the static replay demo: run the real attack on synthetic sentences, save every correction step,
and write demo/index.html with the results embedded.

    python demo/build.py            # about 5 minutes on CPU

The page needs no server: it replays what this script recorded. For the live version, where visitors
type their own sentence, run space/app.py.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from leakcheck import __version__, defenses
from leakcheck.attack import GTREmbedder, Inverter
from leakcheck.pii import generate
from leakcheck.score import score_record, token_f1

HERE = Path(__file__).parent
ROOT = HERE.parent
N_SENTENCES, STEPS, SEED = 20, 20, 7
DEFENSES = [("none", "No defense"), ("noise:0.5", "Noise 0.5"), ("noise:1", "Noise 1")]


def main():
    embedder, inverter = GTREmbedder(), Inverter()
    records = generate(N_SENTENCES, seed=SEED, count_tokens=lambda s: len(embedder.tokenizer(s).input_ids))
    emb = embedder.embed([r.text for r in records])

    utility = json.loads((ROOT / "results" / "defenses-1000.json").read_text(encoding="utf-8"))["utility"]
    runs = {}
    for spec, _ in DEFENSES:
        t = time.time()
        steps = list(inverter.invert_steps(defenses.apply(spec, emb, SEED), steps=STEPS))
        runs[spec] = steps
        print(f"{spec}: {STEPS} steps in {time.time() - t:.0f}s", flush=True)

    data = {
        "version": __version__,
        "steps": STEPS,
        "defenses": [{"id": spec, "label": label, "search": round(utility[spec]["vs_none"] * 100)}
                     for spec, label in DEFENSES],
        "records": [],
    }
    for i, record in enumerate(records):
        entry = {"domain": record.domain, "text": record.text,
                 "fields": [{"kind": f.kind, "value": f.value} for f in record.fields], "runs": {}}
        for spec, _ in DEFENSES:
            entry["runs"][spec] = []
            for _, guesses in runs[spec]:
                guess = " ".join(guesses[i].split())
                levels = [fr.level for fr in score_record(record, guess)]
                entry["runs"][spec].append({"g": guess, "l": levels, "f1": round(token_f1(record.text, guess), 3)})
        data["records"].append(entry)

    # Open on the sentence that leaks most without a defense (most values exact at the last step).
    data["records"].sort(key=lambda e: -e["runs"]["none"][-1]["l"].count("exact"))

    # Inside <script>, "</" would end the tag early; escaping the slash keeps the JSON identical.
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = (HERE / "template.html").read_text(encoding="utf-8").replace("/*DATA*/null", payload)
    (HERE / "index.html").write_text(page, encoding="utf-8")
    print(f"wrote {HERE / 'index.html'} ({len(page) // 1024} KB)")


if __name__ == "__main__":
    main()
