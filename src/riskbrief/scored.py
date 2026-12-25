"""Everything that is measured without a language model, from the stored drafts and the labels.

Labels of a sentence (`evals/labels/sentences.jsonl`), given without seeing what the checker said:
cited    the cited passage says it
report   the cited passage does not say it, or none is cited, but the reports do
none     the reports do not say it
question the model wrote a question in place of a sentence; it is not counted

A sentence about a change also makes a claim by the heading it stands under: new, removed or changed. Where
the reports contradict that heading, `whole` has the label none and `search`, whose label is about the cited
passage, has `"heading": false`.
"""

import json
import time

from . import brief, checkers, checklist, compared, controls, measure, page
from .check import DEFAULT, MODELS, Checker
from .data import ROOT, companies, passages, years
from .search import Encoder, Index, indexed, only
from .with_langchain import LangChainIndex

LABELS = compared.LABELS
RUNS = ROOT / "evals" / "runs"
WRITTEN = ("search", "whole")  # `checked` is `search` without the sentences that fail


def names(part: str) -> list[str]:
    return [name for name, row in companies().items() if row["part"] == part]


def lines(name: str) -> list[dict]:
    return [json.loads(line) for line in (LABELS / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


def sentences(company: str, checker: Checker, labels: dict) -> tuple[list[dict], float]:
    """The verdict on every sentence of the setups, next to its label, and the seconds of the check.

    `labels`: by company, setup and row the label, and if the heading is right.
    """
    out, seconds = [], 0.0
    for setup in WRITTEN:
        claims = measure.stored_claims(company, setup)
        started = time.perf_counter()
        if setup != "whole":  # it cites nothing, so nothing can be checked
            brief.check(claims, checker, company)
        seconds += (time.perf_counter() - started) * (setup == "search")
        for i, c in enumerate(claims):
            row = {"company": company, "setup": setup, "row": i, "part": c.part}
            label, heading = labels[company, setup, i]
            if label != "question":
                out.append(row | {"label": label, "heading": heading, "problem": c.problem})
    return out, seconds


def points(company: str, truth: dict, proofs: dict) -> list[dict]:
    """The checklist: what the model claimed, what is left after the check, and what the report says.

    `proves`: a label that says if the quote of the model proves the point.
    """
    known = {p.id: p for p in indexed(company)}
    items = {item.id: item for item in checklist.ITEMS}
    found = [
        checklist.Evidence(items[r["item"]], known.get(r["source"]), r["quote"])
        for r in measure.stored(company)["checklist"]["rows"]
    ]
    checklist.check(found)
    return [
        {
            "company": company,
            "item": e.item.id,
            "claimed": e.source is not None,
            "proves": proofs.get((company, e.item.id)),
            "problem": e.problem,
            **truth[company, e.item.id],
        }
        for e in found
    ]


def same_with_langchain(indexes: dict[str, Index]) -> dict:
    """Every search of the briefs and the checklists, in plain code and through LangChain."""
    searches = same = 0
    for company, index in indexes.items():
        other, year = LangChainIndex(index), years(company)[-1]
        wanted = [
            (q, only(company, year, brief.SECTIONS[part])) for part, qs in brief.ASKED.items() for q in qs
        ]
        wanted += [(item.search, only(company, year)) for item in checklist.ITEMS]
        for text, where in wanted:
            searches += 1
            same += index.search(text, where, 5) == other.search(text, where, 5)
    return {"searches": searches, "same passages in the same order": same}


def coverage(company: str, labels: dict) -> list[dict]:
    """New and removed risks of the latest report, confirmed by a label, and the sentences that tell them."""
    before, year = years(company)[-2:]
    truth = compared.labels()
    out = []
    for (name, b, y, side, place), label in truth.items():
        if (name, b, y, label) == (company, before, year, "absent"):
            title = brief.changes.risks(passages(company, b if side == "old" else y, "1A"))[place].title
            kind = "removed" if side == "old" else "new"
            row = {"company": company, "kind": kind, "place": place, "title": title[:80]}
            out.append(row | {"told in": labels[company, side, place]})
    return out


def save(name: str, found: dict | list) -> None:
    measure.RESULTS.mkdir(parents=True, exist_ok=True)
    (measure.RESULTS / f"{name}.json").write_text(json.dumps(found, ensure_ascii=False, indent=1) + "\n")


def write_run(name: str, rows: list[dict], settings: dict) -> None:
    """The same result for the dashboard and the release gate of rag-evalkit.

    A sentence stands for a question. It is "answerable" if its source says it, and "answered" if the brief
    shows it, so the refusal accuracy is the share of unsupported sentences that stay out.
    """
    lines_ = []
    for r in rows:
        true, kept = r["label"] == "cited", name == "search" or not r["problem"]
        row = {"id": f"{r['company']}/{r['row']}", "slice": r["part"], "group": r["company"]}
        row |= {"answerable": true, "answered": kept} | ({"correct": kept} if true else {})
        lines_.append("  " + json.dumps(row))
    head = {
        "project": "company-risk-brief",
        "name": name,
        "date": time.strftime("%Y-%m-%d"),
        "set": "sentences-of-ten-briefs",
        "baseline": name == "search",
        "settings": settings,
    }
    RUNS.mkdir(parents=True, exist_ok=True)
    rows_ = ",\n".join(lines_)
    text = f'{json.dumps(head, indent=1)[:-2]},\n "rows": [\n{rows_}\n ]\n}}\n'
    (RUNS / f"{name}.json").write_text(text, encoding="utf-8")


def score() -> None:
    save("changes", compared.score())
    save("checkers-chosen", checkers.score())
    checker, encoder = Checker(), Encoder()
    labels = {
        (r["company"], r["setup"], r["row"]): (r["label"], r.get("heading", True)) for r in lines("sentences")
    }
    truth = {(r["company"], r["item"]): {k: r[k] for k in ("stated", "evidence")} for r in lines("checklist")}
    told = {(r["company"], r["side"], r["place"]): r["told in"] for r in lines("covered")}
    proofs = {(r["company"], r["item"]): r["proves"] for r in lines("evidence")}
    rows, items, risks, control, seconds, indexes = [], [], [], [], {}, {}
    for company in names("test"):
        indexes[company] = index = Index(indexed(company), encoder)
        mine, seconds[company] = sentences(company, checker, labels)
        rows += mine
        items += points(company, truth, proofs)
        risks += coverage(company, told)
        for kind, claims in controls.sets(company, index).items():
            brief.check(claims, checker, company if kind == "other company, guard on" else "")
            control += [
                {"company": company, "control": kind, "text": c.text, "problem": c.problem} for c in claims
            ]
        print(company, len(mine), round(seconds[company], 1), flush=True)
    model, first = MODELS[DEFAULT], names("test")[0]
    spent = {
        c: {k: v["spent"] for k, v in measure.stored(c).items() if isinstance(v, dict)} for c in names("test")
    }
    save(
        "briefs",
        {
            "checker": {"model": model.name, "least": model.least},
            "sentences": rows,
            "main changes": risks,
            "spent": spent,
            "check seconds": {k: round(v, 1) for k, v in seconds.items()},
            "example": page.brief(first, brief.check(measure.stored_claims(first, "search"), checker, first)),
        },
    )
    cited = [r for r in rows if r["setup"] == "search"]
    write_run("search", cited, {"check": "none"})
    write_run("checked", cited, {"check": model.name, "least": model.least})
    save("checklist", items)
    save("controls", control)
    save("langchain", same_with_langchain(indexes))
