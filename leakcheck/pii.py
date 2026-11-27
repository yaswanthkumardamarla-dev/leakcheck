"""Synthetic PII records: short, realistic sentences whose sensitive values we know exactly.

Every value is generated, so scoring a guess is exact and no real person's data is ever involved.
"""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Callable

from faker import Faker

KINDS = ("name", "date", "amount", "email", "phone")

# The pretrained gtr-base inverter was trained on texts of at most 32 tokens.
MAX_TOKENS = 32

TEMPLATES: dict[str, list[str]] = {
    "clinical": [
        "Patient {name} was seen on {date} and billed {amount} for the MRI.",
        "{name}, DOB {date}, called {phone} to reschedule a follow-up.",
        "Lab results for {name} were sent to {email} on {date}.",
    ],
    "invoice": [
        "Invoice for {amount} sent to {name} at {email}, due {date}.",
        "Called {name} at {phone} about the overdue balance of {amount}.",
        "Refund of {amount} issued to {name} on {date}.",
    ],
    "crm": [
        "Meeting with {name} on {date} to review the {amount} renewal.",
        "New lead {name}, {email}, asked for a callback at {phone}.",
        "{name} upgraded to the annual plan for {amount} on {date}.",
    ],
    "hr": [
        "Offer letter for {name}: salary {amount}, start date {date}.",
        "{name} changed their emergency contact number to {phone}.",
        "Payroll sent {amount} to {name} on {date}.",
    ],
}

# What each template's amount plausibly is: (lowest, highest, round to). Drawn log-uniformly, so
# small and large values within a range are equally common.
AMOUNTS: dict[str, tuple[int, int, int]] = {
    TEMPLATES["clinical"][0]: (400, 4_000, 1),  # an MRI bill
    TEMPLATES["invoice"][0]: (150, 25_000, 1),
    TEMPLATES["invoice"][1]: (40, 3_000, 1),  # an overdue balance
    TEMPLATES["invoice"][2]: (15, 1_500, 1),  # a refund
    TEMPLATES["crm"][0]: (5_000, 250_000, 100),  # a contract renewal
    TEMPLATES["crm"][2]: (99, 2_400, 1),  # an annual plan
    TEMPLATES["hr"][0]: (45_000, 240_000, 1_000),  # a salary
    TEMPLATES["hr"][2]: (1_200, 9_000, 1),  # a paycheck
}
# Cents are written on some amounts that aren't rounded, up to this size.
CENTS_UP_TO = 5_000

DOMAINS = tuple(TEMPLATES)
_PLACEHOLDER = re.compile(r"\{(\w+)\}")


@dataclass(frozen=True)
class Field:
    kind: str
    value: str  # exactly as it appears in the text
    parts: tuple[str, ...]  # identifying pieces, used for partial credit (see score.py)


@dataclass(frozen=True)
class Record:
    domain: str
    text: str
    fields: tuple[Field, ...]


class _Values:
    """Draws one value of each kind, all tied to a single fake person so the email matches the name."""

    def __init__(self, fake: Faker, rng: random.Random, amount_range: tuple[int, int, int] | None = None):
        self.fake, self.rng, self.amount_range = fake, rng, amount_range
        self.first, self.last = fake.first_name(), fake.last_name()

    def name(self) -> Field:
        return Field("name", f"{self.first} {self.last}", (self.first, self.last))

    def date(self) -> Field:
        d = date(2022, 1, 1) + timedelta(days=self.rng.randrange(4 * 365))
        style = self.rng.choice(("long", "us", "iso"))
        if style == "long":
            value, parts = f"{d:%B} {d.day}, {d.year}", (f"{d:%B}", str(d.day), str(d.year))
        elif style == "us":
            value, parts = f"{d:%m/%d/%Y}", (f"{d:%m}", f"{d:%d}", str(d.year))
        else:
            value, parts = d.isoformat(), (f"{d:%m}", f"{d:%d}", str(d.year))
        return Field("date", value, parts)

    def amount(self) -> Field:
        low, high, step = self.amount_range or (100, 1_000_000, 1)
        dollars = round(math.exp(self.rng.uniform(math.log(low), math.log(high))) / step) * step
        if step == 1 and dollars <= CENTS_UP_TO and self.rng.random() < 0.3:
            value = f"${dollars:,}.{self.rng.randrange(100):02d}"
        else:
            value = f"${dollars:,}"
        return Field("amount", value, (value.lstrip("$").replace(",", ""),))

    def email(self) -> Field:
        first, last = _ascii(self.first), _ascii(self.last)
        local = self.rng.choice((f"{first[0]}{last}", f"{first}.{last}", f"{first}{last[0]}"))
        domain = self.fake.free_email_domain()
        return Field("email", f"{local}@{domain}", (local, domain))

    def phone(self) -> Field:
        digits = f"{self.rng.randrange(201, 990)}555{self.rng.randrange(10_000):04d}"
        area, mid, end = digits[:3], digits[3:6], digits[6:]
        value = self.rng.choice((f"({area}) {mid}-{end}", f"{area}-{mid}-{end}"))
        return Field("phone", value, (digits, end))


def _ascii(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.lower())


def generate(
    n: int,
    seed: int = 0,
    domains: tuple[str, ...] = DOMAINS,
    count_tokens: Callable[[str], int] | None = None,
    max_tokens: int = MAX_TOKENS,
) -> list[Record]:
    """Make n records, cycling through the domains' templates in random order.

    With count_tokens, a record longer than max_tokens is redrawn with fresh values, so every text
    fits what the inverter was trained on.
    """
    rng = random.Random(seed)
    fake = Faker("en_US")
    fake.seed_instance(seed)
    templates = [(d, t) for d in domains for t in TEMPLATES[d]]

    records = []
    while len(records) < n:
        rng.shuffle(templates)
        for domain, template in templates:
            if len(records) == n:
                break
            for _ in range(20):
                record = _fill(domain, template, _Values(fake, rng, AMOUNTS.get(template)))
                if count_tokens is None or count_tokens(record.text) <= max_tokens:
                    records.append(record)
                    break
            else:
                raise ValueError(f"template never fits in {max_tokens} tokens: {template!r}")
    return records


def _fill(domain: str, template: str, values: _Values) -> Record:
    fields = tuple(getattr(values, kind)() for kind in _PLACEHOLDER.findall(template))
    text = template.format(**{f.kind: f.value for f in fields})
    return Record(domain, text, fields)
