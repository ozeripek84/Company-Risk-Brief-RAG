"""What changed in the risk factors between two reports. Code decides, a language model only words it.

Every sentence of one year looks for its best counterpart anywhere in the risk section of the other year, by
the share of words that both have; rare words weigh more, and numbers count as one word. A risk of which most
words have no counterpart is new. A risk that is not new but has sentences without a counterpart has changed.
Risks that disappeared are found by the same rule with the years swapped, so swapping the years swaps "new"
and "removed" and nothing else.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .data import Passage, sentences

ALIKE = 0.5  # least similarity of two sentences that say the same
NEW = 0.6  # least share of words without a counterpart in a new risk
TELLING = 4  # words of a sentence that counts as a change, without the PHRASES that every report repeats
STOP = frozenset(
    "a an and any are as at be been by can could for from had has have if in into is it its may might not of "
    "on or our ours over such that the their them these they this those to us was we were which will with "
    "would you your".split()
)
PHRASES = frozenset(
    "ability above addition adverse adversely affect affected business cash company condition conditions "
    "could effect event events factors financial flows following foregoing future harm harmed impact include "
    "including material materially negative negatively operating operations other prospects result results "
    "risk risks significant significantly stock subject".split()
)


Said = list[tuple[str, Passage]]  # sentences and where they stand


@dataclass
class Risk:
    title: str
    said: Said = field(default_factory=list)  # the title first


@dataclass
class Change:
    kind: str  # new, removed, changed
    before: Risk | None
    after: Risk | None
    added: Said
    dropped: Said

    @property
    def size(self) -> int:
        """Words that only one of the two years has."""
        return sum(len(s.split()) for s, _ in [*self.added, *self.dropped])


def risks(passages: list[Passage]) -> list[Risk]:
    out: list[Risk] = []
    for p in passages:
        if not out or p.title != out[-1].title:
            repeated = not p.title or p.text.startswith(p.title)
            out.append(Risk(p.title, [] if repeated else [(p.title, p)]))
        out[-1].said += [(s, p) for s in sentences(p.text)]
    return out


def words(sentence: str) -> frozenset[str]:
    text = re.sub(r"[$€£]?\d[\d,.]*%?", " # ", sentence.casefold().replace("’", "'"))
    return frozenset(w.removesuffix("'s") for w in re.findall(r"[a-z][a-z'-]*|#", text)) - STOP


def similarity(a: list[frozenset[str]], b: list[frozenset[str]]) -> np.ndarray:
    """Weighted Dice of every sentence of a with every sentence of b."""
    counts = Counter(w for s in [*a, *b] for w in s)
    place = {w: i for i, w in enumerate(sorted(counts))}
    weight = np.array([math.log(1 + (len(a) + len(b)) / counts[w]) for w in place])
    x, y = (np.zeros((len(side), len(place))) for side in (a, b))
    for matrix, side in ((x, a), (y, b)):
        for row, s in enumerate(side):
            matrix[row, [place[w] for w in s]] = 1
    x, y = x * np.sqrt(weight), y * np.sqrt(weight)
    size = (x**2).sum(1)[:, None] + (y**2).sum(1)[None, :]
    return 2 * (x @ y.T) / np.maximum(size, 1e-9)


def compare(old: list[Risk], new: list[Risk]) -> list[Change]:
    sides = [[(s, p, i) for i, risk in enumerate(risks_) for s, p in risk.said] for risks_ in (old, new)]
    alike = similarity(*([words(s) for s, _, _ in side] for side in sides))
    gone, partner_of_old = lonely(old, sides[0], sides[1], alike)
    fresh, partner_of_new = lonely(new, sides[1], sides[0], alike.T)
    out = [Change("removed", old[i], None, [], gone[i]) for i, p in enumerate(partner_of_old) if p is None]
    out += [Change("new", None, new[i], fresh[i], []) for i, p in enumerate(partner_of_new) if p is None]
    pairs: dict[tuple[int, int], Change] = {}
    for i, p in enumerate(partner_of_old):
        if p is not None and gone[i]:
            pairs[i, p] = Change("changed", old[i], new[p], [], gone[i])
    for i, p in enumerate(partner_of_new):
        if p is not None and fresh[i]:
            pairs.setdefault((p, i), Change("changed", old[p], new[i], [], [])).added = fresh[i]
    return sorted([*out, *pairs.values()], key=lambda c: -c.size)


def lonely(
    risks_: list[Risk], mine: list, others: list, alike: np.ndarray
) -> tuple[list[Said], list[int | None]]:
    """For every risk: its sentences without a counterpart, and its partner in the other year if any."""
    best, where = alike.max(1), alike.argmax(1)
    alone: list[Said] = [[] for _ in risks_]
    shared = [Counter() for _ in risks_]  # words in common, for each risk of the other year
    total = [0] * len(risks_)
    for row, (sentence, passage, i) in enumerate(mine):
        size = len(sentence.split())
        total[i] += size
        if best[row] >= ALIKE:
            shared[i][others[where[row]][2]] += size
        elif len(words(sentence) - PHRASES - {"#"}) >= TELLING:
            alone[i].append((sentence, passage))
    partners = [
        max(sorted(shared[i]), key=shared[i].get) if sum(shared[i].values()) > (1 - NEW) * total[i] else None
        for i in range(len(risks_))
    ]
    return alone, partners
