import os
from argparse import ArgumentParser, Namespace
from datetime import date

from dotenv import load_dotenv

FOLLOWUP_DAYS = 14


def date_range_parser(description: str) -> ArgumentParser:
    parser = ArgumentParser(description=description)
    parser.add_argument("--start", required=True, type=date.fromisoformat, help="First UTC date")
    parser.add_argument("--end", required=True, type=date.fromisoformat, help="Last UTC date")
    return parser


def parse_date_range(parser: ArgumentParser, argv: list[str] | None = None) -> Namespace:
    args = parser.parse_args(argv)
    if args.end < args.start:
        parser.error("--end must be on or after --start")
    return args


def date_range_arguments(description: str) -> tuple[date, date]:
    args = parse_date_range(date_range_parser(description))
    return args.start, args.end


def data_root() -> str:
    load_dotenv()
    return os.getenv("DATA_ROOT", "./data").rstrip("/") or "."


def kafka_bootstrap() -> str:
    load_dotenv()
    return os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")


def kafka_topic_gkg() -> str:
    load_dotenv()
    return os.getenv("KAFKA_TOPIC_GKG", "gdelt.gkg")
