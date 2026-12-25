"""What a reader sees: labels, links to the originals, and no sentence that the check rejected."""

from riskbrief import checklist, page
from riskbrief.brief import NOTHING, Claim
from riskbrief.data import passages


def test_a_rejected_sentence_is_not_in_the_brief(acme):
    first, *_ = passages(acme, 2025, "1A")
    good = Claim("changes", "Tariffs of 25% could raise costs.", [first], "new")
    bad = Claim("risks", "Acme lost a lawsuit.", [first], problem="the source does not say this")
    text = page.brief(acme, [good, bad])
    assert "- **New:** Tariffs of 25% could raise costs. [1]" in text
    assert "lawsuit" not in text
    assert f"- {NOTHING} One sentence was left out: the source does not say this." in text
    assert text.count(NOTHING) == 3  # the rejected one, and two parts without any sentence
    assert (
        "https://www.sec.gov/Archives/edgar/data/7/000000000725000001/0000000007-25-000001-index.htm" in text
    )


def test_a_point_without_good_evidence_is_not_found(acme):
    first, *_ = passages(acme, 2025, "1A")
    item = checklist.ITEMS[0]
    kept, dropped, none = (
        checklist.Evidence(item, first, "18% of our sales"),
        checklist.Evidence(item, first, "invented words", "the quote is not in the passage"),
        checklist.Evidence(item),
    )
    lines = page.checklist(acme, [kept, dropped, none]).splitlines()[-3:]
    assert '"18% of our sales" [2025 report]' in lines[0]
    assert all(line.endswith(checklist.NOT_FOUND) for line in lines[1:])
