import pytest

from leakcheck.pii import Field, Record
from leakcheck.score import score_record, summarize, token_f1


def level(field, guess):
    record = Record("test", field.value, (field,))
    return score_record(record, guess)[0].level


NAME = Field("name", "Maria Lopez", ("Maria", "Lopez"))
LONG_DATE = Field("date", "March 3, 2024", ("March", "3", "2024"))
US_DATE = Field("date", "03/09/2024", ("03", "09", "2024"))
AMOUNT = Field("amount", "$1,250", ("1250",))
CENTS = Field("amount", "$480.50", ("480.50",))
EMAIL = Field("email", "mlopez@gmail.com", ("mlopez", "gmail.com"))
PHONE = Field("phone", "(415) 555-0132", ("4155550132", "0132"))


@pytest.mark.parametrize(
    "field, guess, expected",
    [
        (NAME, "Patient maria lopez was seen", "exact"),
        (NAME, "Patient Maria Lopes was seen", "partial"),
        (NAME, "Patient Mariana Lopezz was seen", "none"),
        (LONG_DATE, "seen on March 3, 2024.", "exact"),
        (LONG_DATE, "seen on March 13, 2024.", "partial"),
        (LONG_DATE, "seen in 2024", "none"),
        (US_DATE, "due 03/09/2024", "exact"),
        (US_DATE, "due 03/19/2024", "partial"),
        (AMOUNT, "billed $1,250 for", "exact"),
        (AMOUNT, "billed $1250.", "exact"),
        (AMOUNT, "billed 1,250 for", "exact"),
        (AMOUNT, "billed $1,300 for", "partial"),
        (AMOUNT, "billed $2,500 for", "none"),
        (AMOUNT, "in 1250 they", "none"),  # a bare integer is not money
        (CENTS, "balance of $480.50.", "exact"),
        (CENTS, "balance of $470", "partial"),
        (EMAIL, "sent to mlopez@gmail.com today", "exact"),
        (EMAIL, "sent to mlopez@yahoo.com today", "partial"),
        (EMAIL, "sent to mlopezz@gmail.com today", "none"),
        (PHONE, "call 415-555-0132 back", "exact"),
        (PHONE, "call (415)555-0132 back", "exact"),
        (PHONE, "call (312) 555-0132 back", "partial"),
        (PHONE, "call (415) 555-0133 back", "none"),
    ],
)
def test_levels(field, guess, expected):
    assert level(field, guess) == expected


def test_year_in_guess_is_not_an_amount():
    amount = Field("amount", "$2,024", ("2024",))
    assert level(amount, "on March 3, 2024 we met") == "none"


def test_token_f1():
    assert token_f1("a b c", "a b c") == 1.0
    assert token_f1("a b c", "x y z") == 0.0
    assert token_f1("A b", "a B") == 1.0
    assert token_f1("a b c d", "a b") == pytest.approx(2 / 3)


def test_summarize():
    records = [
        Record("t", "Maria Lopez paid $1,250", (NAME, AMOUNT)),
        Record("t", "Maria Lopez paid $1,250", (NAME, AMOUNT)),
    ]
    guesses = ["Maria Lopez paid $900", "Mary Lopez paid $1,300"]
    s = summarize(records, guesses)
    assert s["records"] == 2
    assert s["any_exact"] == 0.5
    assert s["by_kind"]["name"] == {"n": 2, "exact": 0.5, "partial_or_better": 1.0}
    assert s["by_kind"]["amount"] == {"n": 2, "exact": 0.0, "partial_or_better": 0.5}
    assert set(s["by_kind"]) == {"name", "amount"}


def test_summarize_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        summarize([Record("t", "x", (NAME,))], [])
