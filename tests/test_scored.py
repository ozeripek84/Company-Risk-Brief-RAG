"""From labels and verdicts to the numbers of the README."""

import json

import pytest
from rag_evalkit.metrics import score

from riskbrief import measure, report, scored


def row(company, i, label, problem="", setup="search", heading=True):
    place = {"company": company, "setup": setup, "row": i, "part": "risks"}
    return place | {"label": label, "heading": heading, "problem": problem}


SENTENCES = [
    row("A", 0, "cited"),
    row("A", 1, "none", "the source does not say this"),
    row("A", 2, "report"),
    row("B", 0, "cited", "number not in the source: 5"),
    row("A", 0, "report", setup="whole"),
    row("B", 0, "none", setup="whole"),
]
SPENT = {"read": 100, "written": 10, "seconds": 60}
FOUND = {
    "briefs": {
        "sentences": SENTENCES,
        "main changes": [
            {"company": "A", "told in": {"whole": [], "search": [1], "guess": []}},
            {"company": "A", "told in": {"whole": [0], "search": [0, 1], "guess": []}},
        ],
        "spent": {c: {"whole": SPENT | {"read": 900}, "search": SPENT} for c in "AB"},
        "check seconds": {"A": 1.0, "B": 3.0},
    },
    "checklist": [
        {"stated": True, "claimed": True, "proves": True, "problem": ""},
        {"stated": True, "claimed": True, "proves": True, "problem": "the quote is not in the passage"},
        {"stated": False, "claimed": True, "proves": False, "problem": "the quote is not in the passage"},
        {"stated": False, "claimed": True, "proves": False, "problem": ""},
        {"stated": False, "claimed": False, "proves": None, "problem": ""},
        {"stated": None, "claimed": False, "proves": None, "problem": ""},
    ],
}


def test_a_checked_brief_has_only_the_sentences_that_passed():
    whole, search, checked = report.setups(FOUND).splitlines()[2:]
    assert "| 2 | cites nothing | 1 of 2" in whole and whole.endswith("1 of 2 |")
    assert "| 4 | 2 of 4" in search and search.endswith("2 of 2 |")
    # One rejected sentence was the only one about the first risk.
    assert "| 2 | 1 of 2" in checked and "| 2 of 2" in checked and checked.endswith("1 of 2 |")


def test_a_sentence_under_a_wrong_heading_is_in_its_source_but_not_true():
    rows = [row("A", 0, "cited"), row("A", 1, "cited", heading=False), row("A", 2, "report")]
    assert report.share_of(rows, "cited") == 2
    assert report.share_of(rows, "cited", "report") == 2


def test_the_checklist_counts_evidence_and_silence():
    alone, checked = report.points(FOUND).splitlines()[2:4]
    assert alone == "| The model alone | 2 of 2 | 1 of 3 | 2 |"
    assert checked == "| With the quote looked up | 1 of 2 | 2 of 3 | 1 |"


def test_the_parts_of_a_brief_are_counted_on_their_own():
    assert report.count(FOUND, "search", "risks") == (1, 4)
    assert report.count(FOUND, "checked", "risks") == (0, 2)
    assert report.count(FOUND, "search", "changes") == (0, 0)
    assert report.verdicts(FOUND) == {"good": 2, "good lost": 1, "bad": 2, "bad stopped": 1}


def test_the_cost_of_the_check_is_a_mean():
    assert report.cost(FOUND).splitlines()[4].endswith("| 100 | 10 | 1 | 2 |")


def test_the_run_files_fit_the_release_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(scored, "RUNS", tmp_path)
    for name in ("search", "checked"):
        scored.write_run(name, SENTENCES[:4], {})
    before, after = (
        score(json.loads((tmp_path / f"{n}.json").read_text())["rows"]) for n in ("search", "checked")
    )
    assert (before["accuracy"], before["refusal_accuracy"]) == (1, 0)
    assert (after["accuracy"], after["refusal_accuracy"]) == (0.5, 0.5)


def test_a_sentence_of_the_readme_must_stay_true():
    report.claim(True, True)
    with pytest.raises(ValueError, match=r"\[1\]"):
        report.claim(True, False)


def test_a_stored_draft_finds_its_passages_again(acme, tmp_path, monkeypatch):
    draft = {"search": {"rows": [{"part": "risks", "text": "Tariffs.", "sources": ["2025/1A/2"]}]}}
    (tmp_path / "acme.json").write_text(json.dumps(draft))
    monkeypatch.setattr(measure, "DRAFTS", tmp_path)
    (found,) = measure.stored_claims(acme, "search")
    assert found.sources[0].id == "2025/1A/2" and "tariffs of 25%" in found.sources[0].text
