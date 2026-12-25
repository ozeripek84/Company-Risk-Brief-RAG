"""Find the byte range of every annual report in the big files of the dataset, by reading them once.

The dataset has SEC annual reports (form 10-K), already cut into their sections, in files of up to 1.9 GB.
With the byte ranges of a few reports, everybody else downloads only those lines. This script is needed only
to choose other companies:

    python src/riskbrief/locate.py 2025/test.jsonl >> located.jsonl       (each file of each year)
    python src/riskbrief/locate.py located.jsonl NXP:1413447:Netherlands:test … > src/riskbrief/reports.json
"""

import hashlib
import json
import sys
import urllib.request

DATASET = "seanm924/edgar-corpus-extended"
REVISION = "9e21ca8441b3ed3e2be323004db2be04256281d6"
FILES = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}"
AGENT = {"User-Agent": "portfolio-research-script/0.1"}


def locate(file: str) -> None:
    start = 0
    with urllib.request.urlopen(urllib.request.Request(f"{FILES}/{file}", headers=AGENT)) as lines:
        for line in lines:
            report = json.loads(line)
            row = {
                "file": file,
                "start": start,
                "bytes": len(line),
                "report": report["filename"],
                "characters": {k[8:]: len(v or "") for k, v in report.items() if k.startswith("section_")},
                "begins": " ".join((report["section_1"] or "")[:300].split()),
            }
            print(json.dumps(row, ensure_ascii=False))
            start += len(line)


def download(place: dict) -> bytes:
    """One line of a file."""
    wanted = f"bytes={place['start']}-{place['start'] + place['bytes'] - 1}"
    asked = urllib.request.Request(f"{FILES}/{place['file']}", headers=AGENT | {"Range": wanted})
    with urllib.request.urlopen(asked, timeout=120) as reply:
        return reply.read(place["bytes"])


def choose(located: str, chosen: list[str]) -> None:
    with open(located, encoding="utf-8") as lines:
        rows = [json.loads(line) for line in lines]
    out = []
    for name, cik, country, part in (c.split(":") for c in chosen):
        reports = {}
        for row in rows:
            number, form, year, accession = row["report"].removesuffix(".json").split("_")
            if (number, form) == (cik, "10-K"):
                place = {k: row[k] for k in ("file", "start", "bytes")}
                reports[year] = place | {
                    "accession": accession,
                    "sha256": hashlib.sha256(download(place)).hexdigest(),
                }
        out.append(
            {
                "company": name,
                "cik": cik,
                "country": country,
                "part": part,
                "reports": dict(sorted(reports.items())),
            }
        )
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if len(sys.argv) == 2:
        locate(sys.argv[1])
    else:
        choose(sys.argv[1], sys.argv[2:])
