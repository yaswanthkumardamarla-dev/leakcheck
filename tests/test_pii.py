import re

import pytest

from leakcheck.pii import AMOUNTS, DOMAINS, KINDS, MAX_TOKENS, TEMPLATES, _ascii, generate


def test_generates_requested_count_across_all_domains():
    records = generate(60, seed=1)
    assert len(records) == 60
    assert {r.domain for r in records} == set(DOMAINS)


def test_same_seed_same_records_and_different_seed_differs():
    assert generate(20, seed=7) == generate(20, seed=7)
    assert generate(20, seed=7) != generate(20, seed=8)


def test_every_field_value_appears_verbatim_in_its_text():
    for record in generate(200, seed=2):
        assert record.fields
        for field in record.fields:
            assert field.kind in KINDS
            assert field.value in record.text


def test_every_kind_is_covered():
    kinds = {f.kind for r in generate(100, seed=3) for f in r.fields}
    assert kinds == set(KINDS)


def test_email_is_built_from_the_records_name():
    for record in generate(200, seed=4):
        by_kind = {f.kind: f for f in record.fields}
        if "email" in by_kind and "name" in by_kind:
            first, last = (_ascii(p) for p in by_kind["name"].parts)
            local = by_kind["email"].parts[0]
            assert local in (f"{first[0]}{last}", f"{first}.{last}", f"{first}{last[0]}")


def test_domains_filter():
    records = generate(10, seed=5, domains=("hr",))
    assert {r.domain for r in records} == {"hr"}


def test_long_records_are_redrawn_to_fit():
    # A fake counter that calls any text containing "@" too long: email templates must keep
    # redrawing and finally fail, others pass.
    def count(text):
        return 99 if "@" in text else 10

    with pytest.raises(ValueError, match="never fits"):
        generate(50, seed=6, count_tokens=count)
    no_email = tuple(d for d in DOMAINS if not any("{email}" in t for t in TEMPLATES[d]))
    assert generate(10, seed=6, domains=no_email, count_tokens=count)


def test_real_tokenizer_keeps_every_text_within_the_inverters_limit():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("sentence-transformers/gtr-t5-base", local_files_only=True)
    except OSError:
        pytest.skip("gtr-t5-base tokenizer not cached")
    count = lambda text: len(tok(text).input_ids)
    for record in generate(300, seed=0, count_tokens=count):
        assert count(record.text) <= MAX_TOKENS


def test_every_amount_template_has_a_plausible_range_and_stays_in_it():
    amount_templates = {t for ts in TEMPLATES.values() for t in ts if "{amount}" in t}
    assert set(AMOUNTS) == amount_templates
    for record in generate(400, seed=9):
        amounts = [f for f in record.fields if f.kind == "amount"]
        if not amounts:
            continue
        (template,) = [t for t in amount_templates if _fits(t, record.text)]
        low, high, step = AMOUNTS[template]
        dollars = float(amounts[0].parts[0])
        assert low - step <= dollars <= high + step
        if step > 1:  # rounded ranges (salaries, renewals) never carry cents
            assert dollars % step == 0


def _fits(template, text):
    """text is template with its placeholders filled in."""
    pattern = re.escape(template)
    for kind in KINDS:
        pattern = pattern.replace(re.escape("{" + kind + "}"), ".+?")
    return re.fullmatch(pattern, text) is not None
