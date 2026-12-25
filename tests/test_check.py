import pytest

from riskbrief import check
from riskbrief.data import Passage

SOURCE = Passage(
    "Acme",
    2025,
    "7",
    1,
    "Net sales",
    "In millions | Net sales $ 1,250.4 $ 1,100.2 | Our net sales rose 13.7% because of two customers. We owe "
    "$1.5 billion.",
)


@pytest.mark.parametrize(
    ("sentence", "unknown"),
    [
        ("Net sales were $1,250.4 million in 2024.", []),
        ("Net sales were about $1.25 billion.", []),  # rounded
        ("Net sales rose 13.7 percent.", []),
        ("Net sales rose by 14%.", []),
        ("Two customers matter, and Acme owes $1,500 million.", []),
        ("Net sales were $1,205.4 million.", ["1205.4 million"]),
        ("Net sales were $1,250.4 billion.", ["1250.4 billion"]),
        ("Net sales rose 13.7 million.", ["13.7 million"]),
        ("Net sales rose by $150.2 million.", ["150.2 million"]),  # computed by the model
        ("Three customers matter.", ["3"]),
        ("Net sales will rise in 2027.", ["2027"]),
    ],
)
def test_numbers_must_be_in_the_source(sentence, unknown):
    assert check.unknown_numbers(sentence, [SOURCE]) == unknown


def test_the_source_speaks_about_the_company_by_name():
    assert check.named(SOURCE).endswith(
        "Acme's net sales rose 13.7% because of two customers. Acme owe $1.5 billion."
    )


class Yes:
    def supports(self, source, sentence):
        return "tariffs" not in sentence


def test_a_sentence_needs_a_source_its_numbers_and_the_support_of_the_source():
    assert check.problem("Net sales rose 13.7%.", [SOURCE], Yes()) == ""
    assert check.problem("Net sales rose 13.7%.", [], Yes()) == "no source"
    assert check.problem("Net sales rose 99%.", [SOURCE], Yes()) == "number not in the source: 99 %"
    assert check.problem("Acme fears tariffs.", [SOURCE], Yes()) == "the source does not say this"
