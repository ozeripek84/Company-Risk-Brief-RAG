import json

from riskbrief import locate


def test_the_byte_range_of_every_report_leads_back_to_its_line(tmp_path, monkeypatch, capsys):
    reports = [
        {"filename": "1_10-K_2024_a.json", "section_1": "Büro", "section_1A": "Risks – many"},
        {"filename": "2_10-K_2024_b.json", "section_1": None, "section_1A": ""},
    ]
    raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in reports).encode()
    (tmp_path / "part.jsonl").write_bytes(raw)
    monkeypatch.setattr(locate, "FILES", tmp_path.as_uri())
    locate.locate("part.jsonl")
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [json.loads(raw[r["start"] :][: r["bytes"]]) for r in rows] == reports
    assert rows[0]["characters"] == {"1": 4, "1A": 12}
