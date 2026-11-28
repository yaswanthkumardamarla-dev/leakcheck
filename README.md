# leakcheck

**How much personal data can someone recover from your text embeddings?**

**[Watch the attack replay](https://huggingface.co/spaces/ykdamarla/leakcheck)** · [Full report](https://ykdamarla-leakcheck.static.hf.space/report.html)

Teams often store embeddings instead of raw text in vector databases, RAG indexes and analytics
pipelines, on the assumption that a vector is "just numbers." It isn't. Embedding inversion attacks
([vec2text](https://arxiv.org/abs/2310.06816), Morris et al. 2023) rebuild the original text from
the vector alone:

```
original:  Meeting with Jeremy Campbell on May 3, 2024 to review the $103,100 renewal.
recovered: Meeting with Jeremy Campbell on May 3, 2024 to review the $103,100 renewal.
```

The recovered line was rebuilt from the 768 numbers of its embedding alone. That's a best case:
54 of 1000 test records came back with every value intact. But **96.5% of records gave up at least
one value exactly**, almost always the person's name. [Results below](#results).

leakcheck turns that attack into a measurement. It answers two questions:

1. **What leaks?** It reports recovery per kind of sensitive field (names, dates, amounts, emails,
   phone numbers), not BLEU scores.
2. **What stops it?** It tests cheap defenses (noise, quantization) and shows how much each one
   costs in search quality.

All test data is synthetic, made with [Faker](https://faker.readthedocs.io/), so every sensitive
value is known exactly and no real person's data is involved.

## Results

1000 synthetic records embedded with `gtr-t5-base` and attacked with vec2text (20 correction
steps) on a Kaggle T4 GPU. Full numbers: [results/defenses-1000.json](results/defenses-1000.json).

### What leaks

| field | recovered exactly | at least partly |
|---|---:|---:|
| name | **96.3%** | 99.6% |
| date | 11.6% | 21.2% |
| amount | 21.0% | 36.2% |
| email | 4.8% | 28.0% |
| phone | 0.6% | 0.6% |

**1. Names are not protected at all.** The inverter's first guess alone, before any correction,
gets 81% of names exactly ([results/cpu-steps0-200.json](results/cpu-steps0-200.json), 200 records);
one correction step brings it to 86.5%. Each is a fraction of a second per record on a GPU.

**2. How a value is written matters more than what it is.** Words survive embedding; arbitrary
digits mostly don't, likely because the tokenizer splits them into small pieces the inverter can't
pin down.

| | recovered exactly |
|---|---:|
| date written in words (May 3, 2024) | **36.4%** |
| date as numbers (05/03/2024 or 2024-05-03) | about 1% |
| amount with 2 meaningful digits ($91, $130,000) | **40%** |
| ... 3 ($447, $25,100) | 22% |
| ... 4 ($1,878) | 17% |
| ... 5 or more ($48,213, $480.37) | 0% |

Round figures leak almost as easily as short ones, cents almost never, and phone numbers (ten
arbitrary digits) essentially never.

**3. Near misses still leak.** A third of amounts come back within 10% (`$1,878` → `$1,824`), and a
fifth of dates keep the right year plus the month or day. An attacker doesn't need the exact figure
to learn that someone owes about $8,000 or was seen in June 2023.

**4. More effort barely helps the attacker past 20 steps.** In an earlier run, 50 steps added at
most about one point over 20, for 2.4× the time ([results/gpu-1000.json](results/gpu-1000.json)).

A typical record, like 78% of them (the name exact, nothing else):
```
original:  Refund of $135 issued to Rebecca Wagner on June 18, 2023.
recovered: Refund issued to Rebecca Wagner on June 21, 2023,        135.
```

### What stops it

Each defense changes the embeddings before they're stored. Search quality is measured on SciFact, a
standard retrieval benchmark (5,183 documents, 300 queries), with defended documents and clean
queries, as nDCG@10 relative to undefended embeddings (0.527).

| defense | search quality kept | names exact | names at least partly | any value exact |
|---|---:|---:|---:|---:|
| none | 100% | 96% | 100% | 96.5% |
| 8-bit quantization | 100% | 97% | 100% | 97.5% |
| 4-bit quantization | 100% | 94% | 100% | 94.0% |
| noise 0.1 | 100% | 87% | 99% | 87.3% |
| noise 0.25 | 99% | 69% | 97% | 69.5% |
| **noise 0.5** | **99%** | **33%** | 83% | 32.9% |
| binary (1-bit) | 94% | 28% | 86% | 28.5% |
| **noise 1** | **93%** | **4%** | 33% | 4.0% |
| noise 2 | 68% | 0% | 6% | 0.1% |

Noise *L* is Gaussian noise *L* times the size of the embedding's own values: noise 1 is as large as
the signal.

**1. Compression is not protection.** 8-bit and 4-bit quantization, which vector databases offer to
save space, leave the attack exactly as effective.

**2. Noise is a dial, and it's cheap at first.** Noise 0.5 costs 1% of search quality and wipes out
every field but names (dates, amounts, emails, phones all at or near 0% exact). Noise 1 costs 7% and
brings exact names down to 4%. Binary storage costs as much search quality as noise 1 but protects
only about as well as noise 0.5.

**3. But names hold on longest.** At noise 1, a third of records still give up a first or last name,
against under 1% by chance (scoring guesses against shuffled records). The sentence around the
name dissolves first:
```
original:   Refund of $135 issued to Rebecca Wagner on June 18, 2023.
noise 0.25: Electronic refund of $25 to Rebecca Wagner on          On June 30, 2018,
noise 0.5:  On Rebecca Wagner, since June 2018, only $25
noise 1:    money on specific taxes and refunds on the re-branding of "Bagg Choir" by Only Rebecca.
noise 2:    money for the rebranding of the "Baggy Creek" by Justin Elliott About specific money
```

No setting tested gives both full search quality and no leakage. These numbers are against the
standard attacker; one that trains its inverter on noisy embeddings would likely recover more (see
[Limits](#limits)).

Reproduce the breakdowns: `leakcheck breakdown results/defenses-1000.json`.

## How it works

```
synthetic PII records  ->  embed (gtr-t5-base)  ->  invert (vec2text)  ->  score each field
```

- **`leakcheck/pii.py`** generates short records in four settings (clinical notes, invoices,
  CRM notes, HR), each holding 2–3 of: name, date, amount, email, phone. Records are kept within
  the 32 tokens the pretrained inverter was trained on.
- **`leakcheck/attack.py`** embeds them and runs the vec2text attack with the authors' pretrained
  models.
- **`leakcheck/defenses.py`** transforms embeddings before storage (noise, quantization, binary), and
  **`leakcheck/utility.py`** measures what each costs in search quality.
- **`leakcheck/report.py`** turns a run into the HTML report; **`leakcheck/cli.py`** is the `leakcheck`
  command.
- **`leakcheck/score.py`** grades each field as:

  | level | meaning |
  |---|---|
  | exact | the value came back (amounts and phones compared by number, not formatting) |
  | partial | enough to matter: first or last name; year plus month or day; amount within 10%; email username; phone's last 4 digits |
  | none | nothing identifying |

## Usage

```bash
python -m venv .venv && .venv/Scripts/activate   # Windows; use .venv/bin/activate elsewhere
pip install -r requirements.txt -e ".[dev]"      # the exact versions the results used, plus the leakcheck command
```

**Try the attack on your own sentences** (runs on CPU):
```
$ leakcheck invert "Called Dana Reyes at 415-555-0199 about the $1,250 refund."
original:  Called Dana Reyes at 415-555-0199 about the $1,250 refund.
recovered: Called Dana Reyes at 153-5619 about the $1,250-1 refund,
word overlap 75%
```
Add `--defense noise:0.5` (or `int8`, `binary`, ...) to see what a defense leaves behind, or
`--file notes.txt` for one sentence per line. Sentences should fit in 32 tokens.

**Run the full measurement** (a GPU helps: 1000 records take about 7 minutes per defense on a T4):
```bash
leakcheck run --records 1000 --defenses none,noise:0.5,noise:1,int8,binary --utility --name my-run
leakcheck report results/my-run.json      # writes results/my-run.html
```

**Read a finished run:**
- `leakcheck report results/defenses-1000.json` builds a self-contained HTML report: charts, the
  defense trade-off, and highlighted before/after examples. The reports for both published runs are
  in [results/](results/).
- `leakcheck breakdown results/defenses-1000.json` prints recovery by value format.
- `leakcheck rescore results/defenses-1000.json` re-grades saved guesses after a scorer change,
  without rerunning the attack.

**Live demo, locally:** `pip install gradio==6.15.0`, then `python space/app.py`, and open the address it
prints. Type any sentence and watch it get rebuilt step by step. (The hosted demo is a replay of recorded
runs, built by `demo/build.py`: free hosting for a live model now needs a paid Hugging Face plan.)

The first run downloads about 2 GB of models. [kaggle/README.md](kaggle/README.md) shows how to run on
a free Kaggle GPU. `pytest` runs the tests.

## Limits

- **One encoder.** Pretrained inverters exist only for `gtr-t5-base` and OpenAI's
  `text-embedding-ada-002`. Other encoders need an inverter trained for them, so these numbers show
  the kind of exposure to expect elsewhere, not exact figures.
- **An off-the-shelf attacker.** The inverter was trained on Wikipedia passages, not on records
  like these. An attacker who fine-tunes on data resembling yours would recover more, so treat
  these rates as a floor.
- **A defense the attacker doesn't know about.** The inverter was never shown noisy or quantized
  embeddings. An attacker who knows a defense is in place could train against it, so the defense
  results are an upper bound on how well they protect.
- **Short, regular text.** Records are single sentences of at most 32 tokens from twelve templates.
  Real notes are longer and messier, which can cut either way.

## Roadmap

- [x] Synthetic PII generator and per-field scorer
- [x] Full GPU run (Kaggle) with first results
- [x] Defenses: Gaussian noise, quantization, with retrieval-quality cost
- [x] `leakcheck` command and HTML report
- [x] Demo: [step-by-step replay](https://huggingface.co/spaces/ykdamarla/leakcheck), plus a live version to run locally

## License

MIT. See [LICENSE](LICENSE).
