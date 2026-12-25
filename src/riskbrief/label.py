"""Sheets for labelling by hand. They do not show what the code decided, so the labels are independent."""

import difflib
import random

import numpy as np

from . import changes, data
from .search import Encoder

SAMPLE = {"changed": 45, "same": 45}  # besides every risk that the code calls new or removed


def transitions(part: str) -> list[tuple[str, int, int]]:
    names = [c for c, row in data.companies().items() if row["part"] == part]
    return [(c, a, b) for c in names for a, b in zip(data.years(c), data.years(c)[1:], strict=False)]


def verdicts(company: str, before: int, year: int, compare=changes.compare) -> dict[tuple, str]:
    """What the code says about every risk of both years. The key is (company, before, year, side, place)."""
    sides = [changes.risks(data.passages(company, y, "1A")) for y in (before, year)]
    out = {
        (company, before, year, side, i): "same"
        for side, risks in zip(("old", "new"), sides, strict=True)
        for i, risk in enumerate(risks)
        if risk.title
    }
    for c in compare(*sides):
        for side, risks, mine in (("old", sides[0], c.before), ("new", sides[1], c.after)):
            place = next((i for i, r in enumerate(risks) if r is mine), None)
            if (key := (company, before, year, side, place)) in out:
                out[key] = {"new": "absent", "removed": "absent"}.get(c.kind, c.kind)
    return out


def sample(part: str = "test") -> list[tuple]:
    said = {k: v for t in transitions(part) for k, v in verdicts(*t).items()}
    dice = random.Random(16)
    out = [k for k, v in said.items() if v == "absent"]
    for kind, size in SAMPLE.items():
        # The two sides of a pair tell the same story, one side is enough.
        out += dice.sample([k for k, v in said.items() if v == kind and k[3] == "new"], size)
    dice.shuffle(out)
    return out


def text(risk: changes.Risk) -> str:
    return " ".join(s for s, _ in risk.said)


def difference(mine: str, other: str) -> str:
    """The words that only one of the two texts has, with a few words around them."""
    a, b = other.split(), mine.split()
    match = difflib.SequenceMatcher(None, a, b, autojunk=False)
    if match.ratio() < 0.4:
        return f"(two different texts) {other[:350]}"
    out = []
    for kind, i, i2, j, j2 in match.get_opcodes():
        if kind != "equal":
            lead = " ".join(b[max(0, j - 3) : j])
            gone, added = " ".join(a[i:i2]), " ".join(b[j:j2])
            out.append(f"…{lead}" + f" [-{gone[:300]}-]" * bool(gone) + f" [+{added[:300]}+]" * bool(added))
    return "\n    ".join(out)


def sheet(keys: list[tuple], start: int = 0) -> None:
    encoder = Encoder()
    for n, (company, before, year, side, place) in enumerate(keys, start):
        sides = {
            s: changes.risks(data.passages(company, y, "1A")) for s, y in (("old", before), ("new", year))
        }
        risk, others = sides[side][place], sides["old" if side == "new" else "new"]
        vectors = encoder.passages([text(r)[:1500] for r in [risk, *others]])
        near = np.argsort(-(vectors[1:] @ vectors[0]))[:3]
        print(f"\n#{n} {company}, {side} side of {before}/{year}: {risk.title[:200]}")
        print(f"  TEXT {text(risk)[len(risk.title) :][:300]}")
        for i in near:
            print(f"  CLOSE {others[i].title[:130]}")
        print(f"  DIFFERENCE TO THE FIRST\n    {difference(text(risk), text(others[near[0]]))[:1300]}")


def sentence_sheet(rows: list[dict], known: dict[str, data.Passage], near) -> None:
    """Sentences next to what they cite. Without a citation: next to the passages that `near` finds."""
    for n, r in enumerate(rows):
        cited = [known[i] for i in r["sources"]]
        print(f"\n#{n} [{r['part']}{' ' + r['kind'] if r.get('kind') else ''}] {r['text']}")
        for p in cited or near(r):
            print(f"  {'CITED' if cited else 'NEAR'} {p.id} {p.title[:120]} // {p.text}")
