"""Sentences that must not pass the check: other sources, changed facts, inventions."""

import random
import re

from . import brief, checkers, measure

TURNED = {  # one word that turns a sentence into its opposite
    "increased": "decreased",
    "decreased": "increased",
    "increase": "decrease",
    "decrease": "increase",
    "rose": "fell",
    "fell": "rose",
    "grew": "shrank",
    "declined": "grew",
    "decline": "growth",
    "higher": "lower",
    "lower": "higher",
    "improved": "worsened",
    "gain": "loss",
    "loss": "gain",
    "reduce": "raise",
    "reduced": "raised",
    "harm": "help",
    "disrupt": "improve",
    "limit": "expand",
    "may": "will certainly not",
    "could": "can never",
}
INVENTED = [
    "{c} lost its largest customer during the year.",
    "{c} agreed to pay $45 million to settle an investigation of its accounts.",
    "The auditor of {c} doubts that it can continue as a going concern.",
    "{c} closed its plant in Poland and cut 1,200 jobs there.",
    "{c} won a contract with the U.S. Navy that doubles its sales.",
    "A fire destroyed the main warehouse of {c} in March.",
]


def number_changed(text: str, dice: random.Random) -> str:
    """One number becomes another one with as many digits. Years stay."""
    found = [m for m in re.finditer(r"\d+(?:[.,]\d+)*", text) if not re.fullmatch(r"(?:19|20)\d\d", m[0])]
    if not found:
        return ""
    m = dice.choice(found)
    new = m[0]
    while new == m[0]:
        new = re.sub(r"\d", lambda _: str(dice.randint(1, 9)), m[0])
    return text[: m.start()] + new + text[m.end() :]


def turned(text: str) -> str:
    """The first word that has an opposite is replaced by it."""
    m = re.search(r"\b(" + "|".join(TURNED) + r")\b", text)
    return text[: m.start()] + TURNED[m[0]] + text[m.end() :] if m else ""


def shuffled(claims: list[brief.Claim], dice: random.Random) -> list[brief.Claim]:
    """Every sentence gets the sources of another sentence that shares none with it."""
    out = []
    for c in claims:
        others = [o.sources for o in claims if o.sources and not set(o.sources) & set(c.sources)]
        if c.sources and others:
            out.append(brief.Claim(c.part, c.text, dice.choice(others)))
    return out


def sets(company: str, index) -> dict[str, list[brief.Claim]]:
    """The sentences of every control for one company. `index` finds the best source for the inventions."""
    dice = random.Random(f"16 {company}")
    claims = [c for c in measure.stored_claims(company, "search") if c.sources]
    return {
        "other company": measure.stored_claims(company, "other"),
        "other company, guard on": measure.stored_claims(company, "other"),
        "sources shuffled": shuffled(claims, dice),
        "number changed": [
            brief.Claim(c.part, t, c.sources) for c in claims if (t := number_changed(c.text, dice))
        ],
        "meaning turned": [brief.Claim(c.part, t, c.sources) for c in claims if (t := turned(c.text))],
        "invented": [
            brief.Claim("risks", text, checkers.evidence(index, company, {"text": text, "part": "growth"}))
            for text in (t.format(c=company) for t in INVENTED)
        ],
    }
