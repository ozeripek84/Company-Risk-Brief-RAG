"""What changed in the risk factors between two reports. Code decides, a language model only words it.

Every sentence of one year looks for its best counterpart anywhere in the risk section of the other year, by
the share of words that both have; rare words weigh more, and numbers count as one word. A risk of which most
words have no counterpart is new, unless its title has one. A risk that is not new but has sentences without a
counterpart has changed.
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
    gone, after = lonely(old, sides[0], sides[1], alike)
    fresh, before = lonely(new, sides[1], sides[0], alike.T)
    # A risk that grew or shrank a lot is found from one side only.
    after, before = completed(after, before), completed(before, after)
    out = [Change("removed", old[i], None, [], gone[i]) for i, j in enumerate(after) if j is None]
    out += [Change("new", None, new[j], fresh[j], []) for j, i in enumerate(before) if i is None]
    pairs: dict[tuple[int, int], Change] = {}
    for i, j in enumerate(after):
        if j is not None and gone[i]:
            pairs[i, j] = Change("changed", old[i], new[j], [], gone[i])
    for j, i in enumerate(before):
        if i is not None and fresh[j]:
            pairs.setdefault((i, j), Change("changed", old[i], new[j], [], [])).added = fresh[j]
    return sorted([*out, *pairs.values()], key=lambda c: -c.size)


def completed(mine: list[int | None], others: list[int | None]) -> list[int | None]:
    return [others.index(i) if j is None and i in others else j for i, j in enumerate(mine)]


def lonely(
    risks_: list[Risk], mine: list, others: list, alike: np.ndarray
) -> tuple[list[Said], list[int | None]]:
    """For every risk: its sentences without a counterpart, and its partner in the other year if any."""
    best, where = alike.max(1, initial=0), alike.argmax(1) if alike.size else []
    alone: list[Said] = [[] for _ in risks_]
    shared = [Counter() for _ in risks_]  # words in common, for each risk of the other year
    total = [0] * len(risks_)
    named: list[int | None] = [None] * len(risks_)  # the risk with a similar title
    titles = {n for n, (_, _, i) in enumerate(others) if not n or others[n - 1][2] != i}
    for row, (sentence, passage, i) in enumerate(mine):
        size = len(sentence.split())
        first = not total[i]
        total[i] += size
        if best[row] >= ALIKE:
            partner = others[where[row]][2]
            shared[i][partner] += size
            if first and risks_[i].title and where[row] in titles:
                named[i] = partner
        elif len(words(sentence) - PHRASES - {"#"}) >= TELLING:
            alone[i].append((sentence, passage))
    partners = [
        max(sorted(shared[i]), key=shared[i].get)
        if sum(shared[i].values()) > (1 - NEW) * total[i]
        else named[i]
        for i in range(len(risks_))
    ]
    return alone, partners
