from riskbrief import data


def test_titles_stand_above_their_paragraphs_and_broken_lines_are_joined(acme):
    found = data.passages(acme, 2025, "1A")
    assert [p.title for p in found] == [
        "We depend on a few customers.",
        "New tariffs could raise the price of our imports.",
        "We rely on suppliers of rare metals.",
    ]
    assert found[-1].text.endswith(
        "In March, one of these suppliers filed for bankruptcy and closed its smelter."
    )
    assert found[-1].id == "2025/1A/3"


def test_the_lines_of_a_table_stay_together(acme):
    table, text = data.passages(acme, 2025, "7")
    assert table.text == "In millions 2024 2023 | Net sales $ 1,250.4 $ 1,100.2"
    assert text.title == "Net sales"


def test_sentences_do_not_end_at_an_abbreviation():
    text = "Acme Inc. sells to the U.S. Government. It has 2.5 million users (e.g. Shops). Sales fell."
    assert data.sentences(text) == [
        "Acme Inc. sells to the U.S. Government.",
        "It has 2.5 million users (e.g. Shops).",
        "Sales fell.",
    ]


def test_a_long_paragraph_is_cut_between_sentences():
    pieces = data.cut("This sentence has six words. " * 100)
    assert len(pieces) > 2 and all(len(p) <= data.LONGEST and p.endswith("words.") for p in pieces)


def test_the_link_leads_to_the_filing(acme):
    assert data.link(acme, 2025) == (
        "https://www.sec.gov/Archives/edgar/data/7/000000000725000001/0000000007-25-000001-index.htm"
    )


def test_an_empty_section_has_no_passages(acme):
    assert data.passages(acme, 2025, "2") == []
