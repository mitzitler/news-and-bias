"""Create a no-copy local input view for a measured clean run (dates are archive dates)."""

import argparse
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", required=True, type=Path, help="Data root with downloaded raw files"
    )
    parser.add_argument("--destination", required=True, type=Path, help="New benchmark data root")
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    args = parser.parse_args()
    if args.end < args.start:
        parser.error("--end must not precede --start")
    source = args.source.resolve()
    first = datetime.combine(args.start, time.min, tzinfo=UTC)
    files = [
        source
        / "raw/gdelt_history"
        / (first + timedelta(minutes=15 * i)).strftime("%Y%m%d%H%M%S.gkg.csv.zip")
        for i in range(96 * ((args.end - args.start).days + 1))
    ]
    missing = [p.name for p in files if not p.is_file() or p.stat().st_size == 0]
    if missing:
        raise SystemExit(f"Missing {len(missing)} archive slots; first: {missing[0]}")
    if not (source / "raw/noaa").is_dir():
        raise SystemExit("NOAA inputs are missing")
    destination = args.destination.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    raw = destination / "raw"
    (raw / "gdelt_history").mkdir(parents=True)
    (raw / "noaa").symlink_to(source / "raw/noaa", target_is_directory=True)
    for path in files:
        (raw / "gdelt_history" / path.name).symlink_to(path)
    print(f"Prepared {len(files)} archive links in {destination}; NOAA inputs shared read-only")


if __name__ == "__main__":
    main()
