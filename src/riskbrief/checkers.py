"""Which checker, and from which score on? Chosen on sentences of the companies for tuning.

`draw` takes sentences from the drafts: those of the setup `search` with the passages that they cite, those of
the setup `whole` with the passages that a search finds for them. A label says if the passages support the
sentence. `run` scores them with every checker, `score` compares the scores with the labels.
"""

import json
import random

from . import measure
from .check import MODELS, Checker, Judge, named, unknown_numbers
from .data import ROOT, companies, sentences, years
from .search import Encoder, Index, indexed, only

SIZE = 60
SAMPLE = ROOT / "evals" / "labels" / "tune.jsonl"
SCORES = measure.RESULTS / "checkers.json"


def draw() -> list[dict]:
    rows = []
    encoder = Encoder()
    for company in (c for c, row in companies().items() if row["part"] == "tune"):
        index = Index(indexed(company), encoder)
        for setup in ("search", "whole"):
            for i, r in enumerate(measure.stored(company)[setup]["rows"]):
                sources = r["sources"] or [p.id for p in evidence(index, company, r)]
                rows.append(
                    {"company": company, "setup": setup, "row": i, "text": r["text"], "sources": sources}
                )
    return random.Random(16).sample(rows, min(SIZE, len(rows)))


def evidence(index: Index, company: str, row: dict, limit: int = 2) -> list:
    """The passages that fit a sentence best. A removed risk is in the older report."""
    *_, before, year = years(company)
    section = ("1A",) if row["part"] in ("changes", "risks") else ("1A", "7")
    return index.search(
        row["text"], only(company, before if row.get("kind") == "removed" else year, section), limit
    )


def sources(row: dict) -> list:
    known = {p.id: p for p in indexed(row["company"])}
    return [known[i] for i in row["sources"]]


def run(names: list[str]) -> None:
    """Scores of the sample: the worst sentence counts, as in a brief."""
    out = json.loads(SCORES.read_text()) if SCORES.exists() else {}
    rows = [json.loads(line) for line in SAMPLE.read_text(encoding="utf-8").splitlines()]
    out["numbers"] = [float(not unknown_numbers(r["text"], sources(r))) for r in rows]
    for name in names or [*MODELS, "judge"]:
        checker = Judge() if name == "judge" else Checker(name)
        out[name] = [
            round(min(checker.score("\n".join(map(named, sources(r))), s) for s in sentences(r["text"])), 4)
            for r in rows
        ]
        print(name, out[name], flush=True)
    SCORES.parent.mkdir(parents=True, exist_ok=True)
    SCORES.write_text(json.dumps(out, indent=1) + "\n")
