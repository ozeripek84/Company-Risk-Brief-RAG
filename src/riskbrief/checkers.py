"""Which checker, and from which score on? Chosen on sentences of the companies for tuning.

`draw` takes sentences from the drafts: those of the setup `search` with the passages that they cite, those of
the setup `whole` with the passages that a search finds for them. A label says if the passages support the
sentence. The second sample has every point of the checklist that the model claimed for these companies.
`run` scores both samples with every checker, `score` compares the scores with the labels.
"""

import json
import random

from . import checklist, measure
from .check import MODELS, Checker, Judge, named, unknown_numbers
from .data import ROOT, companies, years
from .search import Encoder, Index, indexed, only

SIZE = 60
SAMPLES = {
    "sentences": ROOT / "evals" / "labels" / "tune.jsonl",
    "points": ROOT / "evals" / "labels" / "tune-points.jsonl",
}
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


def rows(name: str) -> list[dict]:
    return [json.loads(line) for line in SAMPLES[name].read_text(encoding="utf-8").splitlines()]


def questions(name: str) -> list[tuple[str, str]]:
    """Source and sentence of a sample. For the checklist the sentence is the point itself."""
    states = {item.id: item.states for item in checklist.ITEMS}
    return [
        ("\n".join(map(named, sources(r))), r.get("text") or states[r["item"]].format(c=r["company"]))
        for r in rows(name)
    ]


def run(names: list[str]) -> None:
    """Scores of both samples."""
    out = json.loads(SCORES.read_text()) if SCORES.exists() else {}
    out["numbers"] = {
        "sentences": [float(not unknown_numbers(r["text"], sources(r))) for r in rows("sentences")]
    }
    asked = {name: questions(name) for name in SAMPLES}
    for name in names or [*MODELS, "judge"]:
        checker = Judge() if name == "judge" else Checker(name)
        out[name] = {k: [round(checker.score(*q), 4) for q in qs] for k, qs in asked.items()}
        print(name, out[name], flush=True)
    SCORES.parent.mkdir(parents=True, exist_ok=True)
    SCORES.write_text(json.dumps(out, indent=1) + "\n")


def limit(scores: list[float], truth: list[bool]) -> float:
    """The threshold with the best balance: share of true sentences kept plus share of false ones rejected."""
    ordered = sorted(set(scores))
    between = [0.0, *((a + b) / 2 for a, b in zip(ordered, ordered[1:], strict=False)), 1.01]
    return max(between, key=lambda t: balance(scores, truth, t))


def balance(scores: list[float], truth: list[bool], least: float) -> float:
    kept = [s >= least for s, t in zip(scores, truth, strict=True) if t]
    rejected = [s < least for s, t in zip(scores, truth, strict=True) if not t]
    return sum(kept) / len(kept) + sum(rejected) / len(rejected)


def ranking(scores: list[float], truth: list[bool]) -> float:
    """How often does a true sentence get a higher score than a false one? 0.5 is chance (this is the AUC)."""
    yes = [s for s, t in zip(scores, truth, strict=True) if t]
    no = [s for s, t in zip(scores, truth, strict=True) if not t]
    return sum((a > b) + (a == b) / 2 for a in yes for b in no) / (len(yes) * len(no))


def score() -> dict:
    """Every checker at its best threshold. A sentence must also pass the check of the numbers in code."""
    found = json.loads(SCORES.read_text())
    out = {}
    for sample in SAMPLES:
        truth = [r["supported"] for r in rows(sample)]
        out[sample] = {"size": len(truth), "supported": sum(truth), "checkers": {}}
        for name in (n for n in found if sample in found[n]):
            scores = found[name][sample]
            passed = found["numbers"][sample] if sample == "sentences" else [1.0] * len(truth)
            joined = [s * n for s, n in zip(scores, passed, strict=True)]
            least = limit(joined, truth) if name in MODELS else 0.5
            out[sample]["checkers"][name] = {
                "least": round(least, 3),
                "auc": round(ranking(scores, truth), 3),
                "false let through": sum(s >= least and not t for s, t in zip(joined, truth, strict=True)),
                "true rejected": sum(s < least and t for s, t in zip(joined, truth, strict=True)),
            }
    return out
