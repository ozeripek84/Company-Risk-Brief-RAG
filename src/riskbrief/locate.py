"""Find the byte range of every annual report in the big files of the dataset, by reading them once.

The dataset has SEC annual reports (form 10-K), already cut into their sections, in files of up to 1.9 GB.
With the byte ranges of a few reports, everybody else downloads only those lines. This script is needed only
to choose other companies.
"""

import json
import sys
import urllib.request

DATASET = "seanm924/edgar-corpus-extended"
REVISION = "9e21ca8441b3ed3e2be323004db2be04256281d6"
FILES = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}"
AGENT = {"User-Agent": "portfolio-research-script/0.1"}


def main(file: str) -> None:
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


if __name__ == "__main__":
    main(sys.argv[1])
