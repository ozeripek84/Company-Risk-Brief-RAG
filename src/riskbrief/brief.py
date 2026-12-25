"""The brief: four parts with fixed names, short sentences, and sources for each of them.

Three ways to write it:
whole     the model reads the risks and the discussion of the latest report and the risks of the year before
search    it reads only passages that a search found and the changes that code found, and cites them
checked   the same sentences, but only those that their sources support
"""

import re
from dataclasses import dataclass, field

from . import changes
from .check import Checker, problem
from .data import Passage, passages, sentences, years
from .search import Index, only

PARTS = {
    "changes": "What changed in the risks",
    "risks": "Main risks",
    "growth": "Signs of growth",
    "questions": "Open questions",
}
SETUPS = ("whole", "search", "checked")
NOTHING = "No source found."
MOST = 6  # changes in a brief
EACH = {"risks": 4, "growth": 4, "questions": 4}  # sentences
LONG = 400  # characters of a row; a small model that ignores "one sentence" would never end without it
KINDS = {"new": "New", "removed": "Removed", "changed": "Changed"}
ASKED = {
    "risks": [
        "demand for our products could fall, loss of important customers",
        "supply chain, manufacturing or operations could be interrupted",
        "our debt, refinancing and liquidity",
        "laws, regulation, tariffs, lawsuits and investigations",
        "competition, technology and cyber attacks",
    ],
    "growth": [
        "net sales or revenue increased compared with the year before because of",
        "new products, acquisitions, investments and expansion that support growth",
        "orders, backlog, outlook and expected demand",
        "operating income and margin compared with the year before",
    ],
    "questions": [
        "the outcome cannot be predicted or estimated",
        "critical accounting estimates that depend on uncertain assumptions",
        "debt that matures and must be repaid or refinanced",
        "we may not realize the expected benefits of the plan, restructuring or acquisition",
    ],
}
SECTIONS = {"risks": ("1A",), "growth": ("1", "7"), "questions": ("1A", "3", "7", "9A")}
TASK = {
    "changes": """Below are the changes in the risk factors of {company} between its report filed in {before} and its
report filed in {year}, each with numbered passages. Write one sentence for each change, in the same order. Say what the
risk or the added text is about, in plain words. Do not write that something is new, removed or changed: a label
says that already.""",
    "risks": """Write the {n} main risks of {company}, one sentence each: what could happen, and what it would do to the
company.""",
    "growth": """Write {n} sentences about signs of growth, or of shrinking, at {company}: sales, profit, orders, new
products, investments. Give the numbers that the passages give.""",
    "questions": """Name {n} things that the report of {company} leaves open and that a careful reader would ask the
management about. For each, give one sentence about the company that says what is uncertain, then the question.""",
}
RULES = """You write a short brief about a company from numbered passages of its annual reports, and from nothing
else. Every sentence states one thing that a passage says, in at most 30 words. Start from the company and call it by
its name in every sentence, never "it", "we" or "the company". Do not write about passages or reports. Copy numbers
exactly as the passage gives them, and never compute new ones. Give the number of the passage that says it as the
source. Give two only if the sentence needs both. If the passages do not say enough, write fewer sentences."""
SHOWN = 900  # characters of a passage in the prompt


@dataclass
class Claim:
    part: str
    text: str
    sources: list[Passage] = field(default_factory=list)
    kind: str = ""  # of a change
    question: str = ""
    problem: str = ""  # why the check rejects it


FIELDS = {
    "text": {"type": "string", "maxLength": LONG},
    "sources": {"type": "array", "items": {"type": "integer"}},
    "question": {"type": "string", "maxLength": LONG},
    "kind": {"type": "string", "enum": list(KINDS)},
}


def listed(*names: str, most: int = MOST) -> dict:
    """The form of an answer: a list of sentences with these fields."""
    row = {
        "type": "object",
        "properties": {name: FIELDS[name] for name in names},
        "required": list(names),
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"sentences": {"type": "array", "items": row, "maxItems": most}},
        "required": ["sentences"],
        "additionalProperties": False,
    }


def claims(part: str, rows: list[dict], shown: list[Passage]) -> list[Claim]:
    """One claim for each sentence, also if the model put several into one row.

    Repetitions are dropped, and the end of a row that the limit cut in the middle of a sentence.
    """
    out: dict[str, Claim] = {}
    for row in rows:
        cited = [shown[n - 1] for n in dict.fromkeys(row.get("sources", [])) if 1 <= n <= len(shown)]
        texts = sentences(" ".join(row["text"].split()))
        if len(row["text"]) >= LONG and not re.search(r"[.!?][\"”’)]*$", texts[-1]):
            texts.pop()
        for text in texts:
            out.setdefault(text, Claim(part, text, cited, row.get("kind", "")))
        if texts and row.get("question"):
            out[texts[-1]].question = row["question"].strip()
    return list(out.values())


def main_changes(company: str, before: int, year: int) -> list[changes.Change]:
    """New and removed risks first, then the changed ones; those with the most text first."""
    found = changes.compare(*(changes.risks(passages(company, y, "1A")) for y in (before, year)))
    return sorted(found, key=lambda c: c.kind == "changed")


def write_changes(model, name: str, before: int, year: int, found: list[changes.Change]) -> list[Claim]:
    shown: list[Passage] = []
    kinds: list[str] = []
    lines = []
    for i, change in enumerate(found[:MOST], 1):
        lines.append(f"Change {i}: {LABEL[change.kind].format(before=before, year=year)}")
        for said in (change.added, change.dropped):
            texts: dict[Passage, str] = {}
            for sentence, passage in said:
                texts[passage] = f"{texts.get(passage, '')} {sentence}".strip()
            for passage, text in list(texts.items())[:2]:
                shown.append(passage)
                kinds.append(change.kind)
                where = f"({passage.year} report) " if change.kind == "changed" else ""
                lines.append(f"[{len(shown)}] {where}{text[:SHOWN]}")
    if not shown:
        return []
    task = TASK["changes"].format(company=name, before=before, year=year)
    out = ask(model, "changes", "\n".join(lines), task, shown)
    for claim in out:
        if claim.sources:
            claim.kind = kinds[shown.index(claim.sources[0])]
    return out


LABEL = {
    "new": "a risk that only the {year} report has",
    "removed": "a risk that only the {before} report has",
    "changed": "a risk that both reports have; this text is only in one of them",
}


def ask(model, part: str, text: str, task: str, shown: list[Passage]) -> list[Claim]:
    form = listed("text", "sources", *["question"] * (part == "questions"), most=EACH.get(part, MOST))
    return claims(part, model.complete(RULES, f"{text}\n\n{task}", form)["sentences"], shown)


def write(model, index: Index, company: str, name: str = "") -> list[Claim]:
    """The setup `search`: every sentence with its sources, nothing checked.

    With another name the model is asked about a company whose reports it does not get, as a control.
    """
    *_, before, year = years(company)
    name = name or company
    out = write_changes(model, name, before, year, main_changes(company, before, year))
    for part, questions in ASKED.items():
        found = index.several(questions, only(company, year, SECTIONS[part]), 2)
        text = "\n".join(f"[{i}] {p.title}\n{p.text[:SHOWN]}" for i, p in enumerate(found, 1))
        if found:
            out += ask(model, part, text, TASK[part].format(company=name, n=EACH[part]), found)
    return out


def by_search(model, index: Index, company: str) -> list[Claim]:
    """What changed, without the comparison in code: the model gets passages of both years and has to see it."""
    *_, before, year = years(company)
    found = [p for y in (before, year) for p in index.several(ASKED["risks"], only(company, y, ("1A",)), 2)]
    text = "\n".join(f"[{i}] ({p.year} report) {p.title}\n{p.text[:SHOWN]}" for i, p in enumerate(found, 1))
    task = GUESS.format(company=company, before=before, year=year, n=MOST)
    reply = model.complete(RULES, f"{text}\n\n{task}", listed("text", "sources", "kind"))
    return claims("changes", reply["sentences"], found)


GUESS = """These passages come from the risk factors of {company} in its report filed in {before} and in its report
filed in {year}. Write up to {n} sentences about what changed: risks that are new in {year}, risks that were removed, and
risks that both reports have but that changed. For each, give the kind."""
WHOLE = """You write a short brief about a company from its annual reports, and from nothing else. Every sentence
states one thing that a report says, in at most 30 words. Start from the company and call it by its name in every
sentence, never "it", "we" or "the company". Do not write about reports. Copy numbers exactly as the report gives them,
and never compute new ones. If the reports do not say enough, write fewer sentences. Put one sentence into each entry
of a list, and do not repeat one."""


def whole_text(company: str) -> str:
    *_, before, year = years(company)
    out = []
    for y, section, name in (
        (year, "1A", "risk factors"),
        (year, "7", "discussion"),
        (before, "1A", "risk factors"),
    ):
        out.append(f"=== {company}, report filed in {y}: {name} ===")
        title = ""
        for p in passages(company, y, section):
            out += [p.title] * (p.title != title and not p.text.startswith(p.title)) + [p.text]
            title = p.title
    return "\n".join(out)


def write_whole(model, company: str) -> list[Claim]:
    """The setup `whole`: no search, no sources."""
    *_, before, year = years(company)
    tasks = {
        "changes": GUESS.replace("These passages come from", "Compare").format(
            company=company, before=before, year=year, n=MOST
        )
    } | {part: TASK[part].format(company=company, n=EACH[part]) for part in ASKED}
    form = {
        "type": "object",
        "properties": {
            part: listed(
                "text",
                *{"changes": ["kind"], "questions": ["question"]}.get(part, []),
                most=EACH.get(part, MOST),
            )["properties"]["sentences"]
            for part in PARTS
        },
        "required": list(PARTS),
        "additionalProperties": False,
    }
    task = "\n".join(f'"{part}": {text}' for part, text in tasks.items())
    reply = model.complete(
        WHOLE, f"{whole_text(company)}\n\nWrite the four parts of the brief.\n{task}", form
    )
    return [claim for part in PARTS for claim in claims(part, reply[part], [])]


def check(claims: list[Claim], checker: Checker, company: str = "") -> list[Claim]:
    """Every sentence needs the support of its sources, and they must be reports of the company of the brief."""
    for claim in claims:
        if company and any(p.company != company for p in claim.sources):
            claim.problem = "the source is about another company"
        else:
            claim.problem = problem(claim.text, claim.sources, checker)
    return claims
