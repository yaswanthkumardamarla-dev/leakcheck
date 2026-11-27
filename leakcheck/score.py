"""Score inversions by what an attacker actually learns: which sensitive values came back.

Each field of a record gets one level:
  exact    the value is recovered: names and emails as written; dates as the same day in any common
           format; amounts and phones by number, not formatting (an amount must still look like
           money: a $ sign, thousands commas or cents)
  partial  enough leaks to matter: one of first/last name; a date in the guess with the right year
           and the right month or day; an amount within 10%; an email's username, ignoring . _ -
           differences; a phone's last four digits
  none     nothing identifying
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from leakcheck.pii import KINDS, Field, Record

LEVELS = ("exact", "partial", "none")

_MONTHS = ("january", "february", "march", "april", "may", "june",
           "july", "august", "september", "october", "november", "december")
_MONTH_NUM = {m: i for i, m in enumerate(_MONTHS, 1)} | {m[:3]: i for i, m in enumerate(_MONTHS, 1)} | {"sept": 9}
_M = r"(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.?"
_D = r"(\d{1,2})(?:st|nd|rd|th)?"
_Y = r"(\d{4})"
_B, _E = r"(?<![a-z0-9])", r"(?![a-z0-9])"
# Numeric dates must stand alone, so 09/2024 is not read out of 03/09/2024 (a final "." may end
# the sentence).
_NB, _NE = r"(?<![a-z0-9/.-])", r"(?![a-z0-9/-]|\.\d)"
# Dates in a guess, as (pattern, order of the captured groups). Numbers are read both US and
# day-first, since the attacker can't tell which a recovered 03/09 was.
_DATE_PATTERNS = [
    (re.compile(rf"{_B}{_M}\s+{_D},?\s+{_Y}{_E}"), "mdy"),
    (re.compile(rf"{_B}{_D}\s+{_M},?\s+{_Y}{_E}"), "dmy"),
    (re.compile(rf"{_B}{_M},?\s+{_Y}{_E}"), "my"),
    (re.compile(rf"{_NB}{_Y}[-/.](\d{{1,2}})[-/.](\d{{1,2}}){_NE}"), "ymd"),
    (re.compile(rf"{_NB}(\d{{1,2}})[-/.](\d{{1,2}})[-/.]{_Y}{_NE}"), "mdy|dmy"),
    (re.compile(rf"{_NB}{_Y}[-/.](\d{{1,2}}){_NE}"), "ym"),
    (re.compile(rf"{_NB}(\d{{1,2}})[-/.]{_Y}{_NE}"), "my"),
]

# Money in a guess: after a $ sign, or written with thousands commas or cents. Bare integers are left
# out so a recovered year (2024) never counts as recovering a $2,100 amount.
_MONEY = re.compile(r"\$\s*(\d[\d,]*(?:\.\d+)?)|(?<![\d.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d{2})(?![\d,])")
_PHONE = re.compile(r"\(?\s*\d{3}\s*\)?[\s.-]*\d{3}[\s.-]*\d{4}")


@dataclass(frozen=True)
class FieldResult:
    kind: str
    value: str
    level: str


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _has_word(text: str, word: str) -> bool:
    """word occurs in text without letters or digits glued to either side."""
    return re.search(rf"(?<![a-z0-9]){re.escape(normalize(word))}(?![a-z0-9])", text) is not None


def _money(text: str) -> list[float]:
    found = []
    for m in _MONEY.finditer(text):
        digits = (m.group(1) or m.group(2)).rstrip(",.").replace(",", "")
        if digits:
            found.append(float(digits))
    return found


def _month(token: str) -> int:
    return int(token) if token.isdigit() else _MONTH_NUM[token.rstrip(".")]


def _dates(text: str) -> set[tuple[int, int | None, int | None]]:
    """Every (year, month, day) the text mentions in a date-like form; month or day may be None."""
    found = set()
    for pattern, orders in _DATE_PATTERNS:
        for m in pattern.finditer(text):
            for order in orders.split("|"):
                got = dict(zip(order, m.groups()))
                month = _month(got["m"]) if "m" in got else None
                day = int(got["d"]) if "d" in got else None
                if (month is None or 1 <= month <= 12) and (day is None or 1 <= day <= 31):
                    found.add((int(got["y"]), month, day))
    return found


def _true_date(parts: tuple[str, ...]) -> tuple[int, int, int]:
    month, day, year = parts
    return int(year), _month(normalize(month)), int(day)


def _username_pattern(local: str) -> str:
    """The email username, letting . _ - between its pieces vary or vanish: lori.white ~ lori_white."""
    pieces = [re.escape(p) for p in re.split(r"[._-]+", normalize(local)) if p]
    return _B + r"[._-]?".join(pieces) + _E


def _level(field: Field, guess: str) -> str:
    kind, value, parts = field.kind, field.value, field.parts
    if kind == "name":
        if _has_word(guess, value):
            return "exact"
        return "partial" if any(_has_word(guess, p) for p in parts) else "none"
    if kind == "date":
        y, m, d = _true_date(parts)
        found = _dates(guess)
        if _has_word(guess, value) or (y, m, d) in found:
            return "exact"
        return "partial" if any(fy == y and (fm == m or fd == d) for fy, fm, fd in found) else "none"
    if kind == "amount":
        target = float(parts[0])
        found = _money(guess)
        if target in found:
            return "exact"
        return "partial" if any(abs(x - target) <= 0.1 * target for x in found) else "none"
    if kind == "email":
        if _has_word(guess, value):
            return "exact"
        return "partial" if re.search(_username_pattern(parts[0]), guess) else "none"
    if kind == "phone":
        digits, last4 = parts
        if any(re.sub(r"\D", "", m.group()) == digits for m in _PHONE.finditer(guess)):
            return "exact"
        return "partial" if _has_word(guess, last4) else "none"
    raise ValueError(f"unknown field kind: {kind}")


def score_record(record: Record, guess: str) -> list[FieldResult]:
    g = normalize(guess)
    return [FieldResult(f.kind, f.value, _level(f, g)) for f in record.fields]


def token_f1(reference: str, guess: str) -> float:
    """Overlap of words between the original and the guess, as in the vec2text paper. Punctuation is
    ignored, so "2024." and "2024" match."""
    ref, hyp = Counter(re.findall(r"\w+", normalize(reference))), Counter(re.findall(r"\w+", normalize(guess)))
    common = sum((ref & hyp).values())
    if common == 0:
        return 0.0
    precision, recall = common / sum(hyp.values()), common / sum(ref.values())
    return 2 * precision * recall / (precision + recall)


def summarize(records: list[Record], guesses: list[str]) -> dict:
    """Recovery rates per field kind, plus how many records leaked at least one value exactly."""
    if len(records) != len(guesses):
        raise ValueError(f"{len(records)} records but {len(guesses)} guesses")
    per_record = [score_record(r, g) for r, g in zip(records, guesses)]

    by_kind = {}
    for kind in KINDS:
        levels = [fr.level for frs in per_record for fr in frs if fr.kind == kind]
        if levels:
            by_kind[kind] = {
                "n": len(levels),
                "exact": levels.count("exact") / len(levels),
                "partial_or_better": (levels.count("exact") + levels.count("partial")) / len(levels),
            }

    n = len(records)
    return {
        "records": n,
        "any_exact": sum(any(fr.level == "exact" for fr in frs) for frs in per_record) / n if n else 0.0,
        "token_f1": sum(token_f1(r.text, g) for r, g in zip(records, guesses)) / n if n else 0.0,
        "by_kind": by_kind,
    }
