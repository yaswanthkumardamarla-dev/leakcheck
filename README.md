# leakcheck

**How much personal data can someone recover from your text embeddings?**

Teams often store embeddings instead of raw text in vector databases, RAG indexes and analytics
pipelines, on the assumption that a vector is "just numbers." It isn't. Embedding inversion attacks
([vec2text](https://arxiv.org/abs/2310.06816), Morris et al. 2023) rebuild the original text from
the vector alone:

```
original:  Lab results for Vicki Burgess were sent to vicki.burgess@gmail.com on May 30, 2025.
recovered: Lab results for Vicki Burgess were sent to vicki.burgess@gmail.com on May 30, 2025.
```

The recovered line was rebuilt from the 768 numbers of its embedding alone. That's a best case:
45 of 1000 test records came back with every value intact. But **97% of records gave up at least
one value exactly**, almost always the person's name. [Results below](#results).

leakcheck turns that attack into a measurement. It answers two questions:

1. **What leaks?** It reports recovery per kind of sensitive field (names, dates, amounts, emails,
   phone numbers), not BLEU scores.
2. **What stops it?** It tests cheap defenses (noise, quantization) and shows how much each one
   costs in search quality. *(in progress)*

All test data is synthetic, made with [Faker](https://faker.readthedocs.io/), so every sensitive
value is known exactly and no real person's data is involved.

## Results

1000 synthetic records embedded with `gtr-t5-base` and attacked with vec2text, 20 correction
steps, on a Kaggle T4 GPU (6 minutes). Full numbers: [results/gpu-1000.json](results/gpu-1000.json).

| field | recovered exactly | at least partly |
|---|---:|---:|
| name | **97.0%** | 99.7% |
| date | 13.6% | 25.0% |
| amount | 12.4% | 35.5% |
| email | 2.4% | 23.6% |
| phone | 0.6% | 0.9% |

**1. Names are not protected at all.** 88% come back exactly with *zero* correction steps: one
pass of the inverter, a fraction of a second per record on a GPU.

**2. How a value is written matters more than what it is.**

| | recovered exactly |
|---|---:|
| date written in words (March 3, 2024) | **35.5%** |
| date as numbers (03/03/2024 or 2024-03-03) | 0.4% |
| 3-digit amount ($427) | **35.9%** |
| 6-digit amount ($431,556) | 3.4% |

Words survive embedding; long runs of digits mostly don't, likely because the tokenizer splits them
into small pieces the inverter can't pin down. Phone numbers, almost pure digits, almost never come
back.

**3. Near misses still leak.** A third of amounts come back within 10% (`$221` → `$223`), and a
quarter of dates keep the right year plus the month or day. An attacker doesn't need the exact figure to
learn that someone owes about $8,000 or was seen in June 2023.

**4. More effort barely helps the attacker past 20 steps.** 50 steps adds at most about one point for
2.4× the time; 20 steps is the setting used from here on.

A typical record, like 82% of them (the name exact, nothing else):
```
original:  Refund of $23,534 issued to Jamie Herman on 07/31/2022.
recovered: Refund of $322,325 to Jamie Herman issued on July 7, 2010
```

Reproduce the breakdowns: `python -m scripts.breakdown results/gpu-1000.json`.

## How it works

```
synthetic PII records  ->  embed (gtr-t5-base)  ->  invert (vec2text)  ->  score each field
```

- **`leakcheck/pii.py`** generates short records in four settings (clinical notes, invoices,
  CRM notes, HR), each holding 2–3 of: name, date, amount, email, phone. Records are kept within
  the 32 tokens the pretrained inverter was trained on.
- **`leakcheck/attack.py`** embeds them and runs the vec2text attack with the authors' pretrained
  models.
- **`leakcheck/score.py`** grades each field as:

  | level | meaning |
  |---|---|
  | exact | the value came back (amounts and phones compared by number, not formatting) |
  | partial | enough to matter: first or last name; year plus month or day; amount within 10%; email username; phone's last 4 digits |
  | none | nothing identifying |

## Quick start

```bash
python -m venv .venv && .venv/Scripts/activate   # Windows; use .venv/bin/activate elsewhere
pip install -r requirements.txt -r requirements-dev.txt
python -m scripts.smoke 6     # generate 6 records, invert them, print guesses and scores
pytest
```

The first run downloads about 2 GB of models. It runs on CPU (about 10 s for 6 records at 5
correction steps); larger runs go on a GPU.

## Limits

- **One encoder.** Pretrained inverters exist only for `gtr-t5-base` and OpenAI's
  `text-embedding-ada-002`. Other encoders need an inverter trained for them, so these numbers show
  the kind of exposure to expect elsewhere, not exact figures.
- **An off-the-shelf attacker.** The inverter was trained on Wikipedia passages, not on records
  like these. An attacker who fine-tunes on data resembling yours would recover more, so treat
  these rates as a floor.
- **Short, regular text.** Records are single sentences of at most 32 tokens from twelve templates.
  Real notes are longer and messier, which can cut either way.

## Roadmap

- [x] Synthetic PII generator and per-field scorer
- [x] Full GPU run (Kaggle) with first results
- [ ] Defenses: Gaussian noise, quantization, with retrieval-quality cost
- [ ] `leakcheck run` CLI and HTML report
- [ ] Interactive demo
