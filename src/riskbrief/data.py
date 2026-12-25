"""The annual reports: download the chosen ones, and cut them into numbered passages.

`reports.json` says where each report is in the dataset. Only these lines are downloaded, about 0.4 MB each.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from .locate import download

ROOT = Path(__file__).parents[2]
CACHE = ROOT / ".cache"
LONGEST = 1200  # characters of a passage; a longer paragraph is cut between two sentences
SECTIONS = {
    "1": "Business",
    "1A": "Risk factors",
    "2": "Properties",
    "3": "Legal proceedings",
    "5": "Market for the shares",
    "7": "Management's discussion",
    "7A": "Market risk",
    "8": "Financial statements",
    "9": "Change of auditor",
    "9A": "Controls",
    "9B": "Other information",
}


@dataclass(frozen=True)
class Passage:
    company: str
    year: int  # in which the report was filed
    section: str
    number: int
    title: str  # the risk or the heading above it
    text: str

    @property
    def id(self) -> str:
        return f"{self.year}/{self.section}/{self.number}"


@cache
def companies() -> dict[str, dict]:
    rows = json.loads((Path(__file__).parent / "reports.json").read_text(encoding="utf-8"))
    return {row["company"]: row for row in rows}


def years(company: str) -> list[int]:
    return sorted(map(int, companies()[company]["reports"]))


def report(company: str, year: int) -> dict[str, str]:
    """The sections of one report."""
    place = companies()[company]["reports"][str(year)]
    file = CACHE / "reports" / f"{place['sha256'][:16]}.json"
    if not file.exists():
        raw = download(place)
        if hashlib.sha256(raw).hexdigest() != place["sha256"]:
            raise ValueError(f"the report of {company} for {year} is not the one that was measured")
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(raw)
    row = json.loads(file.read_text(encoding="utf-8"))
    return {name: row.get(f"section_{name}") or "" for name in SECTIONS}


def link(company: str, year: int) -> str:
    """The original on the site of the SEC."""
    row = companies()[company]
    number = row["reports"][str(year)]["accession"]
    return (
        f"https://www.sec.gov/Archives/edgar/data/{row['cik']}/{number.replace('-', '')}/{number}-index.htm"
    )


ENDS = re.compile(r"[.!?:;][\"”’)]*$")
BULLET = re.compile(r"^\s*(?:[•●▪■◦·*–—-]|\(?(?:[a-z]|[ivx]{1,4}|\d{1,2})[.)])\s*(?=\S)")
SHORT = (
    r"\b(?:Inc|Corp|Co|Ltd|No|Nos|vs|Mr|Ms|Dr|St|approx|e\.g|i\.e|etc|al|U\.S|U\.K|E\.U|N\.V|S\.A|[A-Z])\.$"
)


def sentences(text: str) -> list[str]:
    out = [""]
    for piece in re.split(r"(?<=[.!?])(?=[\"”’)]*\s+[\"“‘(]*[A-Z0-9])|(?<=[;:])(?=\s*[•●▪■])", text):
        joined = f"{out[-1]}{piece}"
        if not out[-1] or re.search(SHORT, out[-1]) or not re.search(r"\w", piece):
            out[-1] = joined
        else:
            out.append(piece)
    return [s.strip() for s in out if s.strip()]


def figures(line: str) -> bool:
    """A line of a table: numbers and no sentence."""
    return bool(re.search(r"\d", line)) and not ENDS.search(line) and len(re.findall(r"[A-Za-z]+", line)) < 15


def blocks(text: str) -> list[str]:
    """The paragraphs of a section: page breaks repaired, bullets with the paragraph above, tables whole."""
    out: list[str] = []
    table = False  # is the last block a table?
    for line in text.split("\n")[1:]:  # the first line is the name of the section
        line = " ".join(line.split())
        if not re.search(r"[A-Za-z]{2}", line):  # page numbers, rules
            continue
        if figures(line):
            if table and len(out[-1]) + len(line) < LONGEST:
                out[-1] += f" | {line}"
            else:
                out.append(line)
            table = True
            continue
        broken = out and not table and not ENDS.search(out[-1]) and re.match(r"[a-z(,]", line)
        listed = out and not table and BULLET.match(line)
        if broken or listed:
            out[-1] += " " + line
        else:
            out.append(line)
        table = False
    return out


def heading(block: str, after: str | None) -> bool:
    """One sentence, or none, above a longer paragraph."""
    if (
        after is None
        or len(block) > 450
        or block.endswith((":", ";"))
        or BULLET.search(block)
        or " | " in block
    ):
        return False
    return len(sentences(block)) == 1 and (
        not (ENDS.search(block) or figures(block)) or len(after) > len(block)
    )


def passages(company: str, year: int, section: str) -> list[Passage]:
    parts = blocks(report(company, year)[section])
    if not parts:  # some reports only name a section
        return []
    above = [heading(block, after) for block, after in zip(parts, [*parts[1:], None], strict=True)]
    # Some reports have no line of its own for each risk. Then the first sentence of a paragraph is the title.
    inline = section == "1A" and sum(len(p.split()) for p in parts) > 700 * max(1, sum(above))
    out: list[Passage] = []
    title = ""
    for block, is_title in zip(parts, above, strict=True):
        if is_title or (inline and len(block.split()) > 40):
            title = sentences(block)[0]
        if not is_title or inline:
            for piece in cut(block):
                out.append(Passage(company, year, section, len(out) + 1, title, piece))
    return out


def cut(block: str) -> list[str]:
    out = [""]
    for sentence in sentences(block):
        if out[-1] and len(out[-1]) + len(sentence) > LONGEST:
            out.append("")
        out[-1] = f"{out[-1]} {sentence}".strip()
    return out
