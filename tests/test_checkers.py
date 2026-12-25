"""How a checker and its threshold are chosen."""

from riskbrief import checkers

SCORES = [0.9, 0.8, 0.7, 0.2, 0.1]


def test_the_threshold_lies_between_true_and_false_sentences():
    assert checkers.limit(SCORES, [True, True, True, False, False]) == (0.7 + 0.2) / 2


def test_a_useless_score_is_no_better_than_chance():
    assert checkers.ranking([0.5] * 4, [True, False, True, False]) == 0.5
    assert checkers.ranking(SCORES, [True, True, True, False, False]) == 1
