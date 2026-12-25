"""The measurement of the comparison: groups for the sample, and the control with swapped years."""

from collections import Counter

from riskbrief import compared, label


def test_every_risk_gets_one_verdict(acme):
    said = label.verdicts(acme, 2024, 2025)
    assert Counter((k[3], v) for k, v in said.items()) == {
        ("old", "same"): 1,
        ("old", "absent"): 1,
        ("old", "changed"): 1,
        ("new", "same"): 1,
        ("new", "absent"): 1,
        ("new", "changed"): 1,
    }


def test_swapping_the_years_swaps_new_and_removed(acme):
    assert compared.swapped("test") == {
        "changes": 3,
        "turned around": 3,
        "kinds": {"new": 1, "removed": 1, "changed": 1},
    }


def test_a_risk_with_other_words_in_its_title_counts_as_new_for_the_simple_rule(acme):
    assert {k[3] for k in compared.by_title("test")} == {"old", "new"}
    assert len(compared.by_title("test")) == 2


def test_the_difference_shows_only_the_words_that_changed():
    assert (
        label.difference("sales fell by 5% in Europe", "sales fell by 3% in Europe")
        == "…sales fell by [-3%-] [+5%+]"
    )
