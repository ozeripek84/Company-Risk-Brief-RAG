"""How well does the comparison of two years find the risks that only one of them has?

The labels are in `evals/labels/changes.jsonl`. They were given without seeing what the code decided. The
sample has every risk that the code calls new or removed, and random ones of the others, so counts are
weighted by how much of its group each label stands for.
"""

import json
from collections import Counter

from . import changes, data, label
from .data import ROOT
from .search import Encoder

LABELS = ROOT / "evals" / "labels"


def labels() -> dict[tuple, str]:
    rows = map(json.loads, (LABELS / "changes.jsonl").read_text(encoding="utf-8").splitlines())
    return {(r["company"], r["before"], r["year"], r["side"], r["place"]): r["label"] for r in rows}


def groups(part: str) -> dict[tuple, str]:
    return {k: v for t in label.transitions(part) for k, v in label.verdicts(*t).items()}


def nearest(part: str) -> dict[tuple, float]:
    """Of every risk: the cosine with the most similar risk of the other year."""
    encoder, out = Encoder(), {}
    for company, before, year in label.transitions(part):
        sides = {
            s: changes.risks(data.passages(company, y, "1A")) for s, y in (("old", before), ("new", year))
        }
        vectors = {s: encoder.passages([label.text(r)[:1500] for r in risks]) for s, risks in sides.items()}
        best = {
            "old": (vectors["old"] @ vectors["new"].T).max(1),
            "new": (vectors["new"] @ vectors["old"].T).max(1),
        }
        for side, risks in sides.items():
            out |= {(company, before, year, side, i): float(best[side][i]) for i in range(len(risks))}
    return out


def by_title(part: str) -> set[tuple]:
    """The simplest rule: a risk is new or removed if the other year has no risk with the same title."""
    out = set()
    for company, before, year in label.transitions(part):
        old, new = (
            [" ".join(sorted(changes.words(r.title))) for r in changes.risks(data.passages(company, y, "1A"))]
            for y in (before, year)
        )
        for side, mine, other in (("old", old, new), ("new", new, old)):
            out |= {(company, before, year, side, i) for i, t in enumerate(mine) if t not in other}
    return out


def score() -> dict:
    truth, said = labels(), groups("test")
    size = Counter((k[3], v) for k, v in said.items())
    drawn = Counter((k[3], said[k]) for k in truth)
    weight = {k: size[k[3], said[k]] / drawn[k[3], said[k]] for k in truth}

    tuning = groups("tune")
    cosines = sorted(v for k, v in nearest("tune").items() if k in tuning)
    limit = cosines[sum(v == "absent" for v in tuning.values())]  # flags as many risks as the code does
    near = nearest("test")
    methods = {
        "sentences": {k for k, v in said.items() if v == "absent"},
        "embeddings": {k for k in said if near[k] < limit},
        "titles": by_title("test") & set(said),
    }
    out = {
        "risks": len(said),
        "groups": {f"{s} {v}": n for (s, v), n in sorted(size.items())},
        "labels": dict(Counter(truth.values())),
        "cosine limit": round(limit, 4),
        "methods": {},
    }
    for name, flagged in methods.items():
        # Only the newer side was sampled in full, so the shares are about new risks.
        new = [k for k in truth if k[3] == "new"]
        hit = sum(weight[k] for k in new if k in flagged and truth[k] == "absent")
        all_flagged = sum(weight[k] for k in new if k in flagged)
        absent = sum(weight[k] for k in new if truth[k] == "absent")
        out["methods"][name] = {
            "flagged": len(flagged),
            "precision": round(hit / all_flagged, 4),
            "recall": round(hit / absent, 4),
        }
    mine = [k for k in truth if said[k] == "absent"]
    out["flagged and labelled"] = {
        side: dict(Counter(truth[k] for k in mine if k[3] == side)) for side in ("new", "old")
    }
    others = [k for k in truth if said[k] != "absent"]
    out["not flagged and labelled"] = {
        "sampled": len(others),
        "missed": sum(truth[k] == "absent" for k in others),
    }
    out["years swapped"] = swapped("test")
    return out


def swapped(part: str) -> dict:
    """With the two years in the wrong order every new risk must become a removed one, and the reverse."""
    turn = {"new": "removed", "removed": "new", "changed": "changed"}
    right, same = Counter(), 0
    total = 0
    for company, before, year in label.transitions(part):
        old, new = (changes.risks(data.passages(company, y, "1A")) for y in (before, year))
        forward = Counter((c.kind, title(c.before), title(c.after)) for c in changes.compare(old, new))
        back = Counter((turn[c.kind], title(c.after), title(c.before)) for c in changes.compare(new, old))
        right += Counter(k for k, *_ in forward.elements())
        same += (forward & back).total()
        total += forward.total()
    return {"changes": total, "turned around": same, "kinds": dict(right)}


def title(risk: changes.Risk | None) -> str:
    return risk.title if risk else ""
