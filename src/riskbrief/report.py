"""Write the README tables from evals/results. `check` fails if they are out of date."""

import json
import re
from collections import Counter
from fractions import Fraction

from rag_evalkit.metrics import interval, sign_flip

from . import data, measure
from .check import DEFAULT, MODELS

README = data.ROOT / "README.md"
FILES = ("changes", "checkers-chosen", "briefs", "checklist", "controls", "langchain")
SETUPS = {
    "whole": "(a) The model reads the whole reports",
    "search": "(b) Search, sentences with sources",
    "checked": "(c) Search, sentences with checked sources",
}
METHODS = {
    "sentences": "Sentence by sentence (used here)",
    "embeddings": "Embedding of the whole risk",
    "titles": "Same title or not",
}
CONTROLS = {
    "other company": "Reports of another company, only the text is checked",
    "other company, guard on": "Reports of another company, as in the program",
    "sources shuffled": "Sources swapped between sentences",
    "number changed": "One number changed",
    "meaning turned": "One word turned into its opposite",
    "invented": "Invented events, with the passage that fits best",
}
CHECKERS = {
    "numbers": "Only the numbers, in code",
    "guard": "faithfulness-guard-32m",
    "spans": "groundedness-guard-small",
    "nli": "nli-deberta-v3-base",
    "judge": "The language model itself (`qwen3.5:4b`)",
}


def load() -> dict:
    return {
        name: json.loads((measure.RESULTS / f"{name}.json").read_text(encoding="utf-8")) for name in FILES
    }


def claim(*facts: bool) -> None:
    """The sentences below are written for these results. If new results contradict one, stop."""
    if not all(facts):
        raise ValueError(f"sentence {[i for i, f in enumerate(facts) if not f]} of a block is no longer true")


def table(head: list[str], rows: list[list[str]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def ranged(part: int, whole: int) -> str:
    low, high = (100 * limit for limit in interval(part, whole))
    return f"{part} of {whole}: {100 * part / whole:.0f}% ({low:.0f}-{high:.0f})"


def probability(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.1 else f"p = {p:.2f}"


def shown(found: dict, setup: str) -> list[dict]:
    """The sentences that a reader of the brief gets."""
    rows = [
        r for r in found["briefs"]["sentences"] if r["setup"] == ("search" if setup == "checked" else setup)
    ]
    return [r for r in rows if not r["problem"]] if setup == "checked" else rows


def told(found: dict, setup: str) -> list[bool]:
    """For every risk that is really new or removed: is there a sentence about it?"""
    kept = {(r["company"], r["row"]) for r in shown(found, setup)}
    name = "search" if setup == "checked" else setup
    return [
        any((risk["company"], i) in kept for i in risk["told in"][name])
        for risk in found["briefs"]["main changes"]
    ]


def share_of(rows: list[dict], *labels: str) -> int:
    """How many have one of these labels. "cited" and "report" together: the reports say it, heading included."""
    whole = len(labels) > 1
    return sum(r["label"] in labels and (r["heading"] or not whole) for r in rows)


def difference(found: dict, a: str, b: str, *labels: str) -> float:
    """p-value, paired by company: is the share of sentences with these labels different in a and b?"""
    gaps = []
    for company in found["briefs"]["spent"]:
        x, y = ([r for r in shown(found, s) if r["company"] == company] for s in (a, b))
        if x and y:
            gaps.append(Fraction(share_of(x, *labels), len(x)) - Fraction(share_of(y, *labels), len(y)))
    return sign_flip(gaps)


def spent(found: dict, setup: str) -> dict[str, float]:
    """Means over the companies."""
    name = "search" if setup == "checked" else setup
    of = [s[name] for s in found["briefs"]["spent"].values()]
    out = {k: sum(s[k] for s in of) / len(of) for k in ("read", "written", "seconds")}
    checks = found["briefs"]["check seconds"].values()
    return out | {"check": sum(checks) / len(checks) if setup == "checked" else 0}


def setups(found: dict) -> str:
    rows = []
    for setup, name in SETUPS.items():
        mine, risks = shown(found, setup), told(found, setup)
        cited = ranged(share_of(mine, "cited"), len(mine)) if setup != "whole" else "cites nothing"
        rows.append(
            [
                name,
                str(len(mine)),
                cited,
                ranged(share_of(mine, "cited", "report"), len(mine)),
                f"{sum(risks)} of {len(risks)}",
            ]
        )
    head = ["", "Sentences", "Its own source says it", "The reports say it", "New and removed risks told"]
    return table(head, rows)


def cost(found: dict) -> str:
    rows = []
    for setup, name in SETUPS.items():
        s = spent(found, setup)
        rows.append(
            [
                name,
                f"{s['read']:,.0f}",
                f"{s['written']:,.0f}",
                f"{s['seconds'] / 60:.0f}",
                f"{s['check']:.0f}" if s["check"] else "",
            ]
        )
    return table(
        ["Per brief", "Tokens read", "Tokens written", "Minutes of the model", "Seconds of the check"], rows
    )


def changes(found: dict) -> str:
    rows = [
        [name, str(m["flagged"]), f"{100 * m['precision']:.0f}%", f"{100 * m['recall']:.0f}%"]
        for key, name in METHODS.items()
        for m in [found["changes"]["methods"][key]]
    ]
    return table(["", "Risks called new or removed", "New risks: precision", "New risks: recall"], rows)


def checkers(found: dict) -> str:
    chosen, points_ = (found["checkers-chosen"][k] for k in ("sentences", "points"))
    claim(chosen["checkers"][DEFAULT]["least"] == MODELS[DEFAULT].least)  # the program uses this threshold
    true, false = chosen["supported"], chosen["size"] - chosen["supported"]
    rows = []
    for key, name in CHECKERS.items():
        c, p = chosen["checkers"][key], points_["checkers"].get(key)
        if key in MODELS:
            name = f"[{name}](https://huggingface.co/{MODELS[key].name})" + ", used here" * (key == DEFAULT)
        rows.append(
            [
                name,
                f"{c['auc']:.2f}",
                f"{c['false let through']} of {false}",
                f"{c['true rejected']} of {true}",
                f"{p['auc']:.2f}" if p else "",
            ]
        )
    head = ["", "Sentences: AUC", "False ones let through", "True ones rejected", "Checklist: AUC"]
    claim(all(0.4 < c["auc"] < 0.65 for c in points_["checkers"].values()))
    return f"""{table(head, rows)}

Measured on {chosen["size"]} sentences and {points_["size"]} points of the checklist, all from the four companies for tuning. AUC
is how often a true sentence gets a higher score than a false one: 1 is perfect, 0.5 is a guess. The threshold of each
small model is the best one for these same sentences, so on new ones expect less. On the points of the checklist all of
them were close to guessing. The checklist therefore only uses the lookup in code."""


def controls(found: dict) -> str:
    rows = []
    for key, name in CONTROLS.items():
        mine = [r for r in found["controls"] if r["control"] == key]
        by = Counter("number" if r["problem"].startswith("number") else r["problem"] for r in mine)
        rows.append(
            [name, str(len(mine)), str(by["number"]), str(by["the source does not say this"]), str(by[""])]
        )
    return table(["", "Sentences", "Rejected by the numbers", "Rejected by the checker", "Got through"], rows)


def points(found: dict) -> str:
    rows = []
    for name, kept in (
        ("The model alone", lambda r: r["claimed"]),
        ("With the quote looked up", lambda r: r["claimed"] and not r["problem"]),
    ):
        mine = [r for r in found["checklist"] if r["stated"] is not None]
        yes, no = [r for r in mine if r["stated"]], [r for r in mine if not r["stated"]]
        rows.append(
            [
                name,
                f"{sum(bool(kept(r) and r['proves']) for r in yes)} of {len(yes)}",
                f"{sum(not kept(r) for r in no)} of {len(no)}",
                str(sum(bool(kept(r) and not r["proves"]) for r in mine)),
            ]
        )
    head = [
        "",
        "Point is in the report: evidence found",
        "Point is not in the report: “not found”",
        "Wrong evidence shown",
    ]
    return table(head, rows)


def example(found: dict) -> str:
    """The brief of the first company of the test, whatever it looks like."""
    return re.sub(r"^#+ (.*)$", r"**\1**", found["briefs"]["example"], flags=re.M).strip()


BLOCKS = {
    "setups": setups,
    "cost": cost,
    "changes": changes,
    "checkers": checkers,
    "controls": controls,
    "points": points,
    "example": example,
}


def render(text: str, found: dict) -> str:
    for name, block in BLOCKS.items():
        pattern = rf"(<!-- {name} -->\n).*?(<!-- /{name} -->)"
        if len(re.findall(pattern, text, re.S)) != 1:
            raise ValueError(f"the README needs one block {name!r}")
        text = re.sub(pattern, lambda m, b=block: m[1] + b(found) + "\n" + m[2], text, flags=re.S)
    return text


def write() -> int:
    README.write_text(render(README.read_text(encoding="utf-8"), load()), encoding="utf-8")
    return 0


def check() -> int:
    text = README.read_text(encoding="utf-8")
    if render(text, load()) != text:
        print("the README does not match evals/results: run `brief report`")
        return 1
    print(f"{len(BLOCKS)} blocks of the README match evals/results")
    return 0
