"""The command line: a brief, a checklist or a list of changes for one company, and the measurement."""

import argparse
import sys

from . import brief, checklist, page
from .data import companies, years


def index(company: str):
    from .search import Encoder, Index, indexed

    return Index(indexed(company), Encoder())


def show_changes(company: str) -> None:
    *_, before, year = years(company)
    for change in brief.main_changes(company, before, year):
        risk = change.after or change.before
        print(f"{change.kind:8} {change.size:5} words  {page.short(risk.title)}")


def write(company: str, stored: bool) -> None:
    from .check import Checker

    if stored:
        from .measure import stored_claims

        claims = stored_claims(company, "search")
    else:
        from .llm import connect

        claims = brief.write(connect(), index(company), company)
    print(page.brief(company, brief.check(claims, Checker(), company)))


def fill(company: str) -> None:
    from .check import Checker
    from .llm import connect

    found = checklist.fill(connect(), index(company), company)
    print(page.checklist(company, checklist.check(found, company, Checker())))


def main() -> None:
    parser = argparse.ArgumentParser(prog="brief", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    helps = {
        "changes": "risks that are new, removed or changed since the report before (no language model)",
        "write": "the brief, only with sentences that their sources support",
        "checklist": "twelve points, each with evidence or 'not found'",
    }
    for name, text in helps.items():
        c = commands.add_parser(name, help=text)
        c.add_argument("company", choices=list(companies()), metavar="company", help=", ".join(companies()))
        if name == "write":
            c.add_argument("--stored", action="store_true", help="check the stored draft, no language model")
    c = commands.add_parser("draft", help="the briefs of the measurement, unchecked (needs a language model)")
    c.add_argument("companies", nargs="*", metavar="company")
    c = commands.add_parser("checkers", help="scores of several checkers on the sentences for tuning")
    c.add_argument("names", nargs="*", metavar="checker", help="guard, spans, nli, judge (default: all)")
    commands.add_parser("score", help="check and score the stored drafts (no language model)")
    commands.add_parser("report", help="write the tables of the README from evals/results")
    commands.add_parser("check", help="fail if the tables of the README do not match evals/results")
    args = parser.parse_args()
    if args.command == "changes":
        show_changes(args.company)
    elif args.command == "write":
        write(args.company, args.stored)
    elif args.command == "checklist":
        fill(args.company)
    elif args.command == "draft":
        from .measure import draft

        draft(args.companies)
    elif args.command == "checkers":
        from .checkers import run

        run(args.names)
    elif args.command in ("report", "check"):
        from . import report  # rag-evalkit is only installed for development

        sys.exit(report.write() if args.command == "report" else report.check())
    else:
        from .scored import score

        score()
