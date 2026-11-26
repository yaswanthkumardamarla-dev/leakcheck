# leakcheck

**How much personal data can someone recover from your text embeddings?**

Teams often store embeddings instead of raw text in vector databases, RAG indexes and analytics
pipelines, on the assumption that a vector is "just numbers." It isn't. Embedding inversion attacks
([vec2text](https://arxiv.org/abs/2310.06816), Morris et al. 2023) rebuild the original text from
the vector alone:

```
original:  Refund of $8,815 issued to Rebecca Wagner on 12/03/2024.
recovered: Refund of $8,815 issued to Rebecca Wagner on 24 March 2015 on      .
```

The name and the amount came back exactly. That pair came from the embedding alone, with no access
to the text (a 6-record smoke run, not a benchmark result).

leakcheck turns that attack into a measurement. It answers two questions:

1. **What leaks?** It reports recovery per kind of sensitive field (names, dates, amounts, emails,
   phone numbers), not BLEU scores.
2. **What stops it?** It tests cheap defenses (noise, quantization) and shows how much each one
   costs in search quality. *(in progress)*

All test data is synthetic, made with [Faker](https://faker.readthedocs.io/), so every sensitive
value is known exactly and no real person's data is involved.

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

Pretrained inverters exist only for `gtr-t5-base` and OpenAI's `text-embedding-ada-002`. Other
encoders need an inverter trained for them. Results here measure the risk for those encoders; they
show the kind of exposure to expect elsewhere, not exact numbers.

## Roadmap

- [x] Synthetic PII generator and per-field scorer
- [ ] Full GPU run (Kaggle) with first results
- [ ] Defenses: Gaussian noise, quantization, with retrieval-quality cost
- [ ] `leakcheck run` CLI and HTML report
- [ ] Interactive demo
