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
PARTS = ("changes", "risks", "growth", "questions")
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


def count(found: dict, setup: str, *parts: str) -> tuple[int, int]:
    """Sentences of these parts that the reports contradict or do not contain, and all of them."""
    rows = [r for r in shown(found, setup) if r["part"] in parts]
    return len(rows) - share_of(rows, "cited", "report"), len(rows)


def verdicts(found: dict) -> dict[str, int]:
    """What the check did with the sentences of setup (b)."""
    rows = shown(found, "search")
    good, bad = [[r for r in rows if (r["label"] == "cited") == x] for x in (True, False)]
    return {
        "good": len(good),
        "good lost": sum(bool(r["problem"]) for r in good),
        "bad": len(bad),
        "bad stopped": sum(bool(r["problem"]) for r in bad),
    }


def headline(found: dict) -> str:
    v, (wrong, all_) = verdicts(found), count(found, "whole", *PARTS)
    changes_, _ = count(found, "whole", "changes")
    claim(v["bad stopped"] > 0.6 * v["bad"], v["good lost"] < 0.3 * v["good"], changes_ > wrong / 2)
    return f"""**Result.** A small model wrote {v["good"] + v["bad"]} sentences and named a source for each. {v["bad"]} of them say something that the source
does not. The check stopped {v["bad stopped"]} of these {v["bad"]}. The price: it also threw out {v["good lost"]} of the {v["good"]} good ones.
The same model with the whole reports in front of it was wrong in {wrong} of {all_} sentences, most of them about what
changed between the years."""


def findings(found: dict) -> str:
    p, by = difference(found, "search", "checked", "cited"), []
    for company in found["briefs"]["spent"]:
        x, y = ([r for r in shown(found, s) if r["company"] == company] for s in ("search", "checked"))
        by.append(share_of(y, "cited") / len(y) - share_of(x, "cited") / len(x))
    (a, a_all), (b, b_all), (c, c_all) = (count(found, s, "changes") for s in SETUPS)
    (d, d_all), (e, e_all) = (count(found, s, *PARTS[1:]) for s in ("whole", "search"))
    risks = {s: sum(told(found, s)) for s in SETUPS}
    guessed = sum(bool(r["told in"]["guess"]) for r in found["briefs"]["main changes"])
    whole = difference(found, "whole", "search", "cited", "report")
    removed = len(shown(found, "search")) - len(shown(found, "checked"))
    claim(p < 0.05, a / a_all > 1.5 * b / b_all, b / b_all > c / c_all, abs(d / d_all - e / e_all) < 0.05)
    claim(guessed == 0, risks["search"] > risks["checked"] > risks["whole"], whole > 0.1)
    return f"""- **The check helps, at a price.** The share of sentences that their own source supports rose in {sum(x > 0 for x in by)} of {len(by)} companies
  and fell slightly in {sum(x < 0 for x in by)} ({probability(p)}, paired by company). But a checked brief is shorter: {removed} sentences are gone, and
  {verdicts(found)["good lost"]} of them were fine.
- **“What changed” is the hard part.** There the model with the whole reports was wrong in {a} of {a_all} sentences, for example
  by calling a risk new that the report before had too. With the comparison in code it was wrong in {b} of {b_all}, after the
  check in {c} of {c_all}. In the other three parts (a) and (b) were alike: {100 * (1 - d / d_all):.0f}% and {100 * (1 - e / e_all):.0f}% true. Over all parts, the
  difference between (a) and (b) is not proven ({probability(whole)}).
- **Code finds the changes, the model does not.** Ten risks were really new or really gone. Setup (b) told {risks["search"]} of them and
  (a) {risks["whole"]}. When the model got only search results of both years and had to find the changes itself, it told {guessed or "none"}.
- **Ten companies, one draft each, several tests.** The p-values are not corrected for the number of tests. Read them as
  hints."""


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
    head = ["Per brief", "Tokens read", "Tokens written", "Minutes of the model", "Seconds of the check"]
    a, b, c = (spent(found, setup) for setup in SETUPS)
    read = [s["whole"]["read"] for s in found["briefs"]["spent"].values()]
    claim(c["check"] < 5, a["read"] > 5 * b["read"])
    return f"""{table(head, rows)}

Means over ten companies, on a GitHub machine with four cores and no graphics card. All setups of a company ran on the
same machine. Setup (a) read {min(read):,} to {max(read):,} tokens per brief, {a["read"] / b["read"]:.0f} times as many as search, and took {a["seconds"] / b["seconds"]:.0f} times as long. The
check adds about {max(1, round(c["check"]))} second and needs no language model."""


def changes(found: dict) -> str:
    rows = [
        [name, str(m["flagged"]), f"{100 * m['precision']:.0f}%", f"{100 * m['recall']:.0f}%"]
        for key, name in METHODS.items()
        for m in [found["changes"]["methods"][key]]
    ]
    c = found["changes"]
    flagged, others = c["flagged and labelled"], c["not flagged and labelled"]
    old, mine, near = flagged["old"], c["methods"]["sentences"], c["methods"]["embeddings"]
    claim(others["missed"] == 0, old["absent"] < sum(old.values()) / 2)
    claim(near["precision"] > mine["precision"], near["recall"] < mine["recall"])
    return f"""{table(["", "Risks called new or removed", "New risks: precision", "New risks: recall"], rows)}

The risk sections of ten companies, two pairs of years each, have {c["risks"]:,} risks. Labels were given to all {mine["flagged"]} that the code calls
new or removed and to {others["sampled"]} others drawn at random, of which none was really new or removed. Embeddings are slightly more
precise, but miss some new risks. The weak side of the code is removed risks: only {old["absent"]} of the {sum(old.values())} it calls removed are
really gone. The others were reworded or moved."""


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
    rows, through = [], {}
    for key, name in CONTROLS.items():
        mine = [r["problem"] for r in found["controls"] if r["control"] == key]
        by = Counter("number" if p.startswith("number") else p for p in mine)
        kinds = ("the source is about another company", "number", "the source does not say this", "")
        claim(set(by) <= set(kinds))
        rows.append([name, str(len(mine)), *(str(by[k]) for k in kinds)])
        through[key] = by[""], len(mine)
    alone, all_ = through.pop("other company")
    claim(alone > 0.1 * all_, through["other company, guard on"][0] == 0)
    claim(sum(n for n, _ in through.values()) <= 1)
    head = ["", "Sentences", "Rejected: company", "Rejected: numbers", "Rejected: checker", "Got through"]
    return f"""{table(head, rows)}

The first row is why the program compares the company in code. Reports say “we”, so a sentence about one company often
fits the passage of another: the checker alone let {alone} of {all_} through."""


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
    mine = [r for r in found["checklist"] if r["stated"] is not None and r["claimed"]]
    gone, left = [[r for r in mine if bool(r["problem"]) == x] for x in (True, False)]
    wrong = sum(not r["proves"] for r in left)
    claim(wrong > len(left) / 3)
    return f"""{table(head, rows)}

The lookup stops every quote that is not in the report: {len(gone)} of {len(mine)}, of which {sum(r["proves"] for r in gone)} were right answers that the model had shortened or
given the wrong number. What is left is not reliable: {wrong} of {len(left)} quotes are real but do not prove the point. For Costco the
evidence for “depends on a single supplier” was “We do not obtain a significant portion of merchandise from any one
supplier.” Use the checklist as a list of places to read, not as answers."""


def checks(found: dict) -> str:
    lang, turn = found["langchain"], found["changes"]["years swapped"]
    claim(
        lang["searches"] == lang["same passages in the same order"], turn["changes"] == turn["turned around"]
    )
    return f"""- **LangChain gives the same.** All {lang["searches"]} searches behind the briefs and checklists return the same passages in the same
  order through `langchain-qdrant` and in plain code.
- **Years swapped.** With the two years in the wrong order, all {turn["changes"]} changes turned around: new became removed, and the
  reverse.
- **Labels first.** The labels of the test were committed before the checker ran on these sentences.
- **Every push** compares this file with the stored results and runs a release gate, which fails if the check stops
  fewer than 70% of the unsupported sentences or keeps fewer than 75% of the good ones. It also proves that the gate
  stops a brief without the check."""


def failures(found: dict) -> str:
    rows = {(r["company"], r["row"]): r for r in shown(found, "search")}
    v = verdicts(found)
    headed = [r for r in shown(found, "search") if r["part"] == "changes"]
    wrong = [r for r in headed if not r["heading"]]
    kept = sum(not r["problem"] for r in wrong)
    examples = {key: rows[key] for key in (("U.S. Steel", 11), ("Luxfer", 4), ("Lifeway Foods", 7))}
    claim(kept > 0, all(r["label"] == "cited" for r in examples.values()))
    claim([bool(r["problem"]) for r in examples.values()] == [True, False, False])
    return f"""- **The checker rejects plain facts.** Of the {v["good lost"]} good sentences it threw out, some stand in the passage almost word for
  word, such as “Income tax expense for U.S. Steel was $54 million in 2024 compared to $152 million in 2023.”
- **It cannot see a wrong heading.** {len(wrong)} of {len(headed)} sentences about changes stood under “New”, “Removed” or “Changed” although the
  reports say otherwise, usually because a risk was only reworded. {kept} of them are still in the checked briefs, because
  the checker compares a sentence with its passage, not with the other year.
- **Old text sounds current.** Under “Changed” the model may quote text that only the older report has, without saying that
  it is gone. The checked brief of Luxfer describes the Russian invasion of Ukraine, which the risks of 2025 no longer
  mention.
- **Amounts lose their unit.** Many reports print amounts in thousands or millions and say so once. The brief copies
  “net sales of $186,820”, and the check agrees, because the passage has the same words."""


def example(found: dict) -> str:
    """The brief of the first company of the test, whatever it looks like."""
    return re.sub(r"^#+ (.*)$", r"**\1**", found["briefs"]["example"], flags=re.M).strip()


BLOCKS = {
    "headline": headline,
    "setups": setups,
    "findings": findings,
    "cost": cost,
    "changes": changes,
    "checkers": checkers,
    "controls": controls,
    "points": points,
    "checks": checks,
    "failures": failures,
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
