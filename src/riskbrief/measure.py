"""The measurement in two steps.

`draft` needs a language model: it writes the briefs of a company in every setup and stores the sentences
with the ids of their sources, unchecked. `score` needs none: it checks the stored sentences and compares them
with labels.
"""

import json

from . import brief, checklist
from .data import ROOT, companies
from .llm import LLMError, Spent, connect
from .search import Encoder, Index, indexed

RESULTS = ROOT / "evals" / "results"
DRAFTS = RESULTS / "drafts"


def row(claim: brief.Claim) -> dict:
    out = {"part": claim.part, "text": claim.text, "sources": [p.id for p in claim.sources]}
    return out | {k: v for k in ("kind", "question") if (v := getattr(claim, k))}


def other(company: str) -> str:
    """The company whose reports the model gets in the control: the next one of the same part."""
    part = companies()[company]["part"]
    names = [name for name, row in companies().items() if row["part"] == part]
    return names[(names.index(company) + 1) % len(names)]


def drafts(model, index: Index, company: str) -> dict:
    jobs = {
        "search": lambda: [row(c) for c in brief.write(model, index, company)],
        "guess": lambda: [row(c) for c in brief.by_search(model, index, company)],
        "checklist": lambda: [
            {"item": e.item.id, "source": e.source and e.source.id, "quote": e.quote}
            for e in checklist.fill(model, index, company)
        ],
        "whole": lambda: [row(c) for c in brief.write_whole(model, company)],
        # Last, because it replaces the index.
        "other": lambda: [
            row(c)
            for c in brief.write(
                model, Index(indexed(other(company)), index.encoder), other(company), name=company
            )
        ],
    }
    out = {"company": company, "model": model.model}
    for name, job in jobs.items():
        model.spent = Spent()
        try:
            rows = job()
        except LLMError as error:
            rows = []
            print(company, name, error, flush=True)
        spent = {k: round(v) for k, v in vars(model.spent).items()}
        out[name] = {"spent": spent, "rows": rows}
        print(company, name, spent, len(rows), flush=True)
    return out


def stored(company: str) -> dict:
    file = DRAFTS / f"{company.lower().replace(' ', '-')}.json"
    return json.loads(file.read_text(encoding="utf-8"))


def stored_claims(company: str, setup: str) -> list[brief.Claim]:
    known = {p.id: p for p in indexed(other(company) if setup == "other" else company)}
    return [
        brief.Claim(**r | {"sources": [known[i] for i in r["sources"]]})
        for r in stored(company)[setup]["rows"]
    ]


def draft(names: list[str]) -> None:
    model = connect()
    for company in names or list(companies()):
        out = drafts(model, Index(indexed(company), Encoder()), company)
        DRAFTS.mkdir(parents=True, exist_ok=True)
        file = DRAFTS / f"{company.lower().replace(' ', '-')}.json"
        file.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
