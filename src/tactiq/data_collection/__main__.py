"""Run the FBref collector as a Python module."""

from __future__ import annotations

import argparse
import logging
import sys

from .collector import FBrefCollector
from .config import DEFAULT_LEAGUES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect authorized FBref player and team season statistics."
    )
    parser.add_argument(
        "--league",
        action="append",
        dest="leagues",
        choices=sorted(DEFAULT_LEAGUES.values()),
        help="FBref competition identifier; repeat to collect multiple leagues.",
    )
    parser.add_argument(
        "--season",
        required=True,
        help='Season identifier accepted by SoccerData, e.g. "2025-26".',
    )
    parser.add_argument(
        "--entity",
        choices=("all", "players", "teams"),
        default="all",
        help="Which season-stat tables to collect (default: all).",
    )
    parser.add_argument(
        "--include-schedule",
        action="store_true",
        help="Also collect the competition fixture list.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    leagues = args.leagues or list(DEFAULT_LEAGUES.values())
    entities = ("players", "teams") if args.entity == "all" else (args.entity,)

    total: list[dict] = []
    for league in leagues:
        collector = FBrefCollector(league=league, season=args.season)
        total.extend(
            collector.run(
                entities=entities,
                include_schedule=args.include_schedule,
            )
        )

    print(f"\nCollected {len(total)} tables.")
    for item in total:
        print(
            f"- {item['entity']}/{item['stat_type']}: "
            f"{item['rows']} rows for {item['league']} ({item['season']})"
        )

    return 0 if total else 1


if __name__ == "__main__":
    sys.exit(main())
