import os
from argparse import ArgumentParser
from datetime import date

from dotenv import load_dotenv

FOLLOWUP_DAYS = 14


def date_range_arguments(description: str) -> tuple[date, date]:
    parser = ArgumentParser(description=description)
    parser.add_argument("--start", required=True, type=date.fromisoformat, help="First UTC date")
    parser.add_argument("--end", required=True, type=date.fromisoformat, help="Last UTC date")
    args = parser.parse_args()
    if args.end < args.start:
        parser.error("--end must be on or after --start")
    return args.start, args.end


def data_root() -> str:
    load_dotenv()
    return os.getenv("DATA_ROOT", "./data").rstrip("/") or "."
