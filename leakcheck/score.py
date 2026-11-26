"""Score inversions by what an attacker actually learns: which sensitive values came back.

Each field of a record gets one level:
  exact    the value is recovered as written (amounts and phones compare by number, not formatting;
           an amount must still look like money: a $ sign, thousands commas or cents)
  partial  enough leaks to matter: one of first/last name; the year plus month or day of a date;
           an amount within 10%; an email's local part; a phone's last four digits
  none     nothing identifying
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from leakcheck.pii import KINDS, Field, Record

LEVELS = ("exact", "partial", "none")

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


def _level(field: Field, guess: str) -> str:
    kind, value, parts = field.kind, field.value, field.parts
    if kind == "name":
        if _has_word(guess, value):
            return "exact"
        return "partial" if any(_has_word(guess, p) for p in parts) else "none"
    if kind == "date":
        if _has_word(guess, value):
            return "exact"
        *month_day, year = parts
        return "partial" if _has_word(guess, year) and any(_has_word(guess, p) for p in month_day) else "none"
    if kind == "amount":
        target = float(parts[0])
        found = _money(guess)
        if target in found:
            return "exact"
        return "partial" if any(abs(x - target) <= 0.1 * target for x in found) else "none"
    if kind == "email":
        if _has_word(guess, value):
            return "exact"
        return "partial" if _has_word(guess, parts[0]) else "none"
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
    """Overlap of words between the original and the guess, as in the vec2text paper."""
    ref, hyp = Counter(normalize(reference).split()), Counter(normalize(guess).split())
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
