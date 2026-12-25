"""A brief or a checklist as Markdown, with a link to the original report behind every source."""

from .brief import KINDS, NOTHING, PARTS, Claim
from .checklist import NOT_FOUND, Evidence
from .data import SECTIONS, Passage, link, years

ADVICE = "This is a summary of public reports, not investment advice."


def brief(company: str, claims: list[Claim]) -> str:
    """A sentence with a problem stays out. In its place the brief says that no source was found, and why."""
    *_, before, year = years(company)
    sources: list[Passage] = []
    lines = [f"# {company}: the report filed in {year}, compared with {before}", "", ADVICE]
    for part, name in PARTS.items():
        lines += ["", f"## {name}", ""]
        mine = [c for c in claims if c.part == part]
        for claim in mine:
            if claim.problem:
                lines.append(f"- {NOTHING} One sentence was left out: {claim.problem}.")
                continue
            sources += [p for p in claim.sources if p not in sources]
            label = f"**{KINDS[claim.kind]}:** " if claim.kind else ""
            numbers = "".join(f"[{sources.index(p) + 1}]" for p in claim.sources)
            question = f" *{claim.question}*" if claim.question else ""
            lines.append(f"- {label}{claim.text} {numbers}{question}")
        if not mine:
            lines.append(f"- {NOTHING}")
    lines += ["", "## Sources", ""]
    lines += [f"{i}. {source(p)}" for i, p in enumerate(sources, 1)]
    return "\n".join(lines) + "\n"


def source(p: Passage) -> str:
    where = f"[{p.year} report]({link(p.company, p.year)}), {SECTIONS[p.section]}, passage {p.number}"
    return f'{where}: "{short(p.title or p.text)}"'


def short(text: str, size: int = 100) -> str:
    return text if len(text) <= size else f"{text[:size].rsplit(' ', 1)[0]} …"


def checklist(company: str, evidence: list[Evidence]) -> str:
    lines = [f"# {company}: checklist for the report filed in {years(company)[-1]}", "", ADVICE, ""]
    for e in evidence:
        found = e.source and not e.problem
        lines.append(f"- **{e.item.name}:** " + (f'"{e.quote}" {source(e.source)}' if found else NOT_FOUND))
    return "\n".join(lines) + "\n"
