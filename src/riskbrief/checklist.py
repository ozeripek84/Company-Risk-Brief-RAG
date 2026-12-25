"""Twelve points that a reader of an annual report looks for: the evidence, or "not found in the report".

The model must copy the words that prove a point. Code looks them up in the passage, and the checker asks if
the passage supports the point itself: a report that only warns of a lawsuit does not say that there is one.
"""

import re
from dataclasses import dataclass

from .check import Checker, named
from .data import Passage, years
from .search import Index, only

NOT_FOUND = "Not found in the report."


@dataclass(frozen=True)
class Item:
    id: str
    name: str
    states: str  # what the report must say, {c} is the company
    search: str


ITEMS = [
    Item(
        "customer",
        "Large customer",
        "One customer accounts for 10% or more of the sales of {c}.",
        "one customer accounted for more than 10% of net sales, concentration of customers",
    ),
    Item(
        "supplier",
        "Single supplier",
        "{c} buys something important from a single supplier or very few suppliers.",
        "we depend on a single source or limited number of suppliers",
    ),
    Item(
        "lawsuit",
        "Lawsuit or investigation",
        "A lawsuit or an investigation against {c} is pending.",
        "legal proceedings, complaint filed against the company, investigation, plaintiffs",
    ),
    Item(
        "debt",
        "Debt that falls due",
        "Debt of {c} matures in a stated year, with the amount.",
        "maturities of long-term debt by year, senior notes due, credit facility matures",
    ),
    Item(
        "covenant",
        "Broken covenant",
        "{c} did not comply with a covenant of its debt, or received a waiver.",
        "not in compliance with covenant, waiver, amendment of credit agreement, default",
    ),
    Item(
        "concern",
        "Going concern",
        "There is substantial doubt that {c} can continue as a going concern.",
        "substantial doubt about ability to continue as a going concern",
    ),
    Item(
        "auditor",
        "Change of auditor",
        "{c} changed its independent auditor.",
        "changes in and disagreements with accountants, dismissal and appointment of independent auditor",
    ),
    Item(
        "weakness",
        "Material weakness",
        "{c} found a material weakness in its internal control over financial reporting.",
        "material weakness in internal control over financial reporting was identified",
    ),
    Item(
        "impairment",
        "Write-down of goodwill",
        "{c} recorded an impairment of goodwill in the latest year.",
        "goodwill impairment charge recorded during the year",
    ),
    Item(
        "breach",
        "Cyber attack",
        "{c} was hit by a cyber attack or a data breach.",
        "we experienced a cybersecurity incident, unauthorized access, data breach occurred",
    ),
    Item(
        "restructuring",
        "Restructuring",
        "{c} is cutting jobs or closing sites under a restructuring plan.",
        "restructuring charges, severance, workforce reduction, plant closure",
    ),
    Item(
        "deal",
        "Sale or merger",
        "{c} agreed to be sold, to merge, or to sell a part of its business.",
        "merger agreement, agreement to sell business, divestiture, held for sale",
    ),
]
SYSTEM = """You look for one point in numbered passages of an annual report, and in nothing else. The point counts
only if a passage states it as a fact about this company. A warning that it could happen, a definition or a general
remark does not count. If a passage states it, give the number of the passage and copy the words that prove it, exactly and
in at most 40 words. If no passage states it, give 0 and an empty quote."""
FORM = {
    "type": "object",
    "properties": {"passage": {"type": "integer"}, "quote": {"type": "string"}},
    "required": ["passage", "quote"],
    "additionalProperties": False,
}
SHOWN = 5  # passages


@dataclass
class Evidence:
    item: Item
    source: Passage | None = None
    quote: str = ""
    problem: str = ""  # why the check rejects it


def plain(text: str) -> str:
    return re.sub(r"\W+", " ", text.casefold()).strip()


def fill(model, index: Index, company: str) -> list[Evidence]:
    year = years(company)[-1]
    out = []
    for item in ITEMS:
        found = index.search(item.search, only(company, year), SHOWN)
        text = "\n".join(f"[{i}] {p.title}\n{p.text}" for i, p in enumerate(found, 1))
        point = item.states.format(c=company)
        reply = model.complete(SYSTEM, f"{text}\n\nThe point: {point}", FORM)
        number, quote = reply["passage"], reply["quote"].strip()
        known = 1 <= number <= len(found)
        out.append(Evidence(item, found[number - 1], quote) if known else Evidence(item))
    return out


def check(evidence: list[Evidence], company: str, checker: Checker) -> list[Evidence]:
    for e in evidence:
        if e.source and not (plain(e.quote) and plain(e.quote) in plain(f"{e.source.title} {e.source.text}")):
            e.problem = "the quote is not in the passage"
        elif e.source and not checker.supports(named(e.source), e.item.states.format(c=company)):
            e.problem = "the passage does not state it"
    return evidence
