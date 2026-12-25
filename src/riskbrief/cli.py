"""The command line: `brief changes`, `brief write`, `brief checklist`, and the measurement."""

import argparse

from .data import companies


def main() -> None:
    parser = argparse.ArgumentParser(prog="brief", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    c = commands.add_parser("draft", help="the briefs of the measurement, unchecked (needs a language model)")
    c.add_argument("company", nargs="*", choices=[[], *companies()])
    args = parser.parse_args()
    if args.command == "draft":
        from .measure import draft

        draft(args.company)
