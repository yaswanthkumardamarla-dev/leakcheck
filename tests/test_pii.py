import pytest

from leakcheck.pii import DOMAINS, KINDS, MAX_TOKENS, TEMPLATES, _ascii, generate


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
