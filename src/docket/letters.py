"""Claim letters written by a model, and how to check them (lesson 5.4).

`describe_credit_note` writes the claim as a template, so it has one right answer. A letter
drafted by a model does not: there are many good ones. What can still be checked exactly is
checked in code: no amount that is not in the credit note, every SKU of the credit note named,
no SKU that is not in it. What cannot (tone, clarity, asking for the credit) goes to a judge,
and the judge is measured too.

The letter goes out to the supplier, so it is in English, like the template: a product
decision of lesson 2.7. The instructions to the models are data: Spanish.
"""

import json
import re
from collections.abc import Sequence, Set
from dataclasses import dataclass
from decimal import Decimal

from pydantic import BaseModel, TypeAdapter

from docket.comparison import CreditNote, NotDelivered
from docket.documents import Sku


class FactLine(BaseModel, frozen=True, extra="forbid"):
    sku: Sku
    units: int
    amount: Decimal


class CreditNoteFacts(BaseModel, frozen=True, extra="forbid"):
    """A credit note as the bench stores it, to rebuild the domain value."""

    lines: tuple[FactLine, ...]
    total: Decimal

    def to_credit_note(self) -> CreditNote:
        return CreditNote(
            tuple(NotDelivered(line.sku, line.units, line.amount) for line in self.lines),
            self.total,
        )


AMOUNT = re.compile(r"\d+[.,]\d{2}\b")
SKU_LIKE = re.compile(r"\b[a-z0-9]+(?:-[a-z0-9]+)+\b")


def facts(note: CreditNote) -> str:
    """The credit note as the JSON the writer and the judge receive: amounts as text."""
    return json.dumps(
        {
            "lines": [
                {"sku": line.sku, "units": line.units, "amount": f"{line.amount:.2f}"}
                for line in note.lines
            ],
            "total": f"{note.total:.2f}",
        }
    )


def _amount(text: str) -> Decimal:
    return Decimal(text.replace(",", "."))


def letter_problems(letter: str, note: CreditNote, catalog: Set[Sku]) -> tuple[str, ...]:
    """What a letter gets wrong that code can tell: invented amounts, SKUs missing or extra.

    An extra SKU is one of the catalog that the credit note does not have. Matching the shape of
    a SKU is not enough: "fac-2291" or "non-delivery" have it too.
    """
    known = {line.amount for line in note.lines} | {note.total}
    skus = {line.sku for line in note.lines}
    found: list[str] = []
    for match in AMOUNT.findall(letter):
        if _amount(match) not in known:
            found.append(f"amount {match} is not in the credit note")
    found.extend(f"missing {sku}" for sku in sorted(skus) if sku not in letter.lower())
    found.extend(
        f"unexpected {sku}"
        for sku in sorted(set(SKU_LIKE.findall(letter.lower())))
        if sku in catalog and sku not in skus
    )
    return tuple(found)


class LabelledLetter(BaseModel, frozen=True, extra="forbid"):
    """A letter of the bench, with what a person decided about it (lesson 5.4)."""

    name: str
    credit_note: CreditNoteFacts
    letter: str
    judge_passes: bool
    """Whether it meets the judge's rubric (tone, clarity, asking for the credit)."""
    flaw: str
    """What is wrong with it, and whose job it is to catch it ("code: ..." or "judge: ...")."""


def parse_letters(text: str) -> tuple[LabelledLetter, ...]:
    return TypeAdapter(tuple[LabelledLetter, ...]).validate_json(text)


@dataclass(frozen=True, slots=True)
class Verdict:
    """What a judge said about a letter: whether it passes the rubric, and why not."""

    passes: bool
    reason: str


@dataclass(frozen=True, slots=True)
class JudgeQuality:
    """How a judge's verdicts line up with a person's, over labelled letters (lesson 5.4)."""

    agree: int
    false_passes: int
    """Letters the person failed and the judge passed: bad letters it would let out."""
    false_fails: int
    total: int
    person_passes: int


def judge_quality(verdicts: Sequence[tuple[bool, bool]]) -> JudgeQuality:
    """The quality of a judge from (judge passes, person passes) pairs."""
    agree = sum(judge == person for judge, person in verdicts)
    false_passes = sum(judge and not person for judge, person in verdicts)
    false_fails = sum(person and not judge for judge, person in verdicts)
    person_passes = sum(person for _, person in verdicts)
    return JudgeQuality(agree, false_passes, false_fails, len(verdicts), person_passes)


def usable(quality: JudgeQuality) -> bool:
    """Whether a judge can be trusted with the letters it judges: it lets no bad letter out, and
    it agrees with the person more often than a judge that always says the same thing would."""
    constant = max(quality.person_passes, quality.total - quality.person_passes)
    return quality.false_passes == 0 and quality.agree > constant
