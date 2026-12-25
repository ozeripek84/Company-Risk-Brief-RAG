"""Writing: what the model sees, which sources a sentence keeps, and every way to bring a model."""

import json

import pytest

from riskbrief import brief, changes, checklist, llm
from riskbrief.data import passages


class Search:
    """A search that returns the first passages that pass the filter."""

    def __init__(self, found):
        self.all = found

    def search(self, text, where, limit):
        wanted = {c.key: c.match for c in where.must}
        year = wanted["year"].value
        sections = wanted["section"].any if "section" in wanted else None
        return [p for p in self.all if p.year == year and (not sections or p.section in sections)][:limit]

    def several(self, texts, where, each):
        return self.search("", where, each * len(texts))


@pytest.fixture
def index(acme):
    return Search([p for y in (2024, 2025) for s in ("1A", "7") for p in passages(acme, y, s)])


def prompts(server):
    return [body["messages"][1]["content"] for _, _, body in server.seen]


def test_the_model_words_the_changes_and_code_labels_them(server, acme):
    server.output = {
        "sentences": [
            {"text": "Tariffs of 25% on steel could raise costs.", "sources": [1]},
            {"text": "A pandemic could close factories.", "sources": [2, 9]},
            {"text": "Nothing to cite.", "sources": []},
        ]
    }
    found = brief.main_changes(acme, 2024, 2025)
    out = brief.write_changes(llm.connect(), acme, 2024, 2025, found)
    kinds = [c.kind for c in found]
    assert [c.kind for c in out] == [*kinds[:2], ""]
    assert [[p.year for p in c.sources] for c in out[:2]] == [
        [2025 if k == "new" else 2024] for k in kinds[:2]
    ]  # a number that no passage has is dropped
    (prompt,) = prompts(server)
    assert "[3] (2025 report) In March, one of these suppliers filed for bankruptcy" in prompt
    assert "Our largest customer" not in prompt  # only its numbers changed


def test_every_sentence_is_a_claim_of_its_own():
    rows = [
        {"text": "Acme grew. Acme borrowed $5 million.", "question": "From whom?"},
        {"text": "Acme grew. "},
        {"text": ""},
    ]
    out = brief.claims("growth", rows, [])
    assert [(c.text, c.question) for c in out] == [
        ("Acme grew.", ""),
        ("Acme borrowed $5 million.", "From whom?"),
    ]


def test_a_sentence_that_the_limit_cut_is_dropped():
    long = "Acme sells pipes. Acme " + "really " * 60
    assert [c.text for c in brief.claims("risks", [{"text": long[: brief.LONG]}], [])] == [
        "Acme sells pipes."
    ]
    assert brief.claims("risks", [{"text": long[18 : 18 + brief.LONG]}], []) == []


def test_the_whole_reports_go_in_without_a_search(server, acme):
    server.output = {
        "changes": [{"text": "Tariffs are new.", "kind": "new"}],
        "risks": [{"text": "Tariffs."}],
        "growth": [],
        "questions": [{"text": "It imports steel.", "question": "How much?"}],
    }
    out = brief.write_whole(llm.connect(), acme)
    assert [(c.part, c.kind, c.question) for c in out] == [
        ("changes", "new", ""),
        ("risks", "", ""),
        ("questions", "", "How much?"),
    ]
    (prompt,) = prompts(server)
    assert prompt.index("filed in 2025: risk factors") < prompt.index("1,250.4") < prompt.index("COVID-19")


def test_a_full_brief_has_four_parts(server, acme, index):
    server.output = {"sentences": [{"text": "Acme says so.", "sources": [1], "question": "Why?"}]}
    out = brief.write(llm.connect(), index, acme)
    assert [c.part for c in out] == list(brief.PARTS)
    assert all(c.sources for c in out)


def test_the_control_asks_about_a_company_that_the_reports_are_not_about(server, acme, index):
    brief.write(llm.connect(), index, acme, name="Other Corp")
    assert len(server.seen) == 4
    for prompt in prompts(server):
        assert "Other Corp" in prompt and "Acme" not in prompt


class Never:
    def supports(self, source, sentence):
        return False


class Always:
    def supports(self, source, sentence):
        return True


def test_a_report_of_another_company_is_no_source(acme):
    source = passages(acme, 2025, "1A")[0]
    claims = [brief.Claim("risks", "Other Corp depends on a few customers.", [source])]
    assert brief.check(claims, Always(), "Other Corp")[0].problem == "the source is about another company"
    assert brief.check(claims, Always(), acme)[0].problem == ""


def test_a_point_needs_the_exact_words_and_a_passage_that_states_it(server, acme, index):
    server.output = {"passage": 1, "quote": "largest customer accounted for 18% of our sales"}
    found = checklist.check(checklist.fill(llm.connect(), index, acme), acme, Always())
    assert len(found) == 12 and all(e.source.id == "2025/1A/1" and not e.problem for e in found)
    assert {e.problem for e in checklist.check(found, acme, Never())} == {"the passage does not state it"}
    server.output = {"passage": 1, "quote": "a customer that nobody mentioned"}
    found = checklist.check(checklist.fill(llm.connect(), index, acme), acme, Always())
    assert {e.problem for e in found} == {"the quote is not in the passage"}
    server.output = {"passage": 0, "quote": ""}
    assert not any(e.source for e in checklist.fill(llm.connect(), index, acme))


@pytest.mark.parametrize(
    ("file", "path", "key", "model"),
    [
        ("", "/v1/chat/completions", "ollama", "qwen3.5:4b"),
        (
            "LLM_PROVIDER=openai\nLLM_MODEL=mine\nOPENAI_BASE_URL={url}/v1\nOPENAI_API_KEY=secret",
            "/v1/chat/completions",
            "secret",
            "mine",
        ),
        ("LLM_PROVIDER=anthropic\nANTHROPIC_API_KEY=secret", "/v1/messages", "secret", "claude-opus-5-6"),
    ],
)
def test_every_provider_works_from_the_env_file(server, tmp_path, monkeypatch, file, path, key, model):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", server.url)
    (tmp_path / ".env").write_text(file.format(url=server.url))
    connected = llm.connect()
    assert connected.complete("rules", "text", brief.listed("text")) == {"sentences": []}
    ((asked, given, body),) = server.seen
    assert (asked, given, body["model"]) == (path, key, model)
    assert json.dumps(brief.listed("text"))[1:40] in json.dumps(body)
    assert ('"maxItems": 6' in json.dumps(body)) == (path != "/v1/messages")  # that API rejects it
    assert (connected.spent.calls, connected.spent.read, connected.spent.written) == (1, 10, 5)


def test_a_reply_that_was_cut_off_or_is_no_json_is_an_error(server):
    server.stop = "length"
    with pytest.raises(llm.LLMError, match="length"):
        llm.connect().complete("rules", "text", brief.listed("text"))
    server.stop, server.output = None, "Sure!"
    with pytest.raises(llm.LLMError, match="JSON"):
        llm.connect().complete("rules", "text", brief.listed("text"))


def test_an_unknown_provider_is_an_error(server, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "other")
    with pytest.raises(llm.LLMError, match="other"):
        llm.connect()
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    with pytest.raises(llm.LLMError, match="LLM_MODEL"):
        llm.connect()


def test_changes_come_before_edits(acme):
    assert [c.kind == "changed" for c in brief.main_changes(acme, 2024, 2025)] == [False, False, True]
    assert changes.risks([]) == []
