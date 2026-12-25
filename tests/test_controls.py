"""The controls really change what they say they change."""

import random

from riskbrief import controls
from riskbrief.brief import Claim
from riskbrief.check import unknown_numbers
from riskbrief.data import passages


def test_a_changed_number_is_caught_by_code(acme):
    first, *_ = passages(acme, 2025, "1A")
    text = "In 2024 the largest customer accounted for 18% of sales."
    assert not unknown_numbers(text, [first])
    for seed in range(20):
        new = controls.number_changed(text, random.Random(seed))
        assert "2024" in new and new != text and unknown_numbers(new, [first])
    assert controls.number_changed("No number since 2024.", random.Random(1)) == ""


def test_a_turned_sentence_says_the_opposite():
    assert controls.turned("Net sales increased in 2024.") == "Net sales decreased in 2024."
    assert controls.turned("Net sales were stable.") == ""


def test_shuffled_sources_come_from_other_sentences(acme):
    a, b, *_ = passages(acme, 2025, "1A")
    out = controls.shuffled([Claim("risks", "x", [a]), Claim("risks", "y", [b])], random.Random(1))
    assert [c.sources for c in out] == [[b], [a]]
