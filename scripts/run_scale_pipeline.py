"""Measure one local pipeline stage, retain its log, and enforce a free-disk reserve."""

import argparse
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from datetime import UTC, date, datetime
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("backfill", "clean", "join"))
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    parser.add_argument("--master", default="local[2]")
    parser.add_argument("--driver-memory", default="4g")
    parser.add_argument("--shuffle-partitions", type=int, default=8)
    parser.add_argument("--reserve-gib", type=float, default=12)
    args = parser.parse_args()
    if args.end < args.start or args.shuffle_partitions < 1 or args.reserve_gib < 0:
        parser.error("Invalid date range, shuffle count, or disk reserve")
    root = args.data_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    logs = root / "measurements"
    logs.mkdir(exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    log_path = logs / f"{args.stage}-{stamp}.log"
    metadata_path = log_path.with_suffix(".json")
    repo = Path(__file__).resolve().parents[1]
    command = [sys.executable, "-u", "-m", f"news_and_bias.batch.{args.stage}"]
    if args.stage != "clean":
        command += ["--start", str(args.start), "--end", str(args.end)]
    env = os.environ.copy()
    env.update(
        DATA_ROOT=str(root),
        PYTHONPATH=str(repo / "src"),
        PYSPARK_PYTHON=sys.executable,
        PYSPARK_SUBMIT_ARGS=(
            f"--master {args.master} --driver-memory {args.driver_memory} "
            f"--conf spark.sql.shuffle.partitions={args.shuffle_partitions} "
            "--conf spark.ui.enabled=false pyspark-shell"
        ),
    )
    reserve = args.reserve_gib * 1024**3
    if shutil.disk_usage(root).free < reserve:
        raise SystemExit("Insufficient free space for the requested disk reserve")
    started = time.perf_counter()
    record = {
        "stage": args.stage,
        "started_utc": stamp,
        "start": str(args.start),
        "end": str(args.end),
        "data_root": str(root),
        "master": args.master,
        "driver_memory": args.driver_memory,
        "shuffle_partitions": args.shuffle_partitions,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip(),
        "git_dirty": bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True)
        ),
    }
    print(f"Starting {args.stage}; log: {log_path}", flush=True)
    with log_path.open("w") as output:
        process = subprocess.Popen(
            command,
            cwd=repo,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while process.poll() is None:
                if shutil.disk_usage(root).free < reserve:
                    record["stopped_reason"] = "Free space fell below reserve"
                    os.killpg(process.pid, signal.SIGTERM)
                    break
                time.sleep(2)
            process.wait(timeout=30)
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=30)
            raise
        finally:
            files = list((root / "raw/gdelt_history").glob("*.gkg.csv.zip"))
            record.update(
                elapsed_seconds=round(time.perf_counter() - started, 3),
                returncode=process.returncode,
                archive_files=len(files),
                archive_bytes=sum(p.stat().st_size for p in files),
                free_disk_bytes=shutil.disk_usage(root).free,
            )
            metadata_path.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2), flush=True)
    raise SystemExit(process.returncode or (1 if record.get("stopped_reason") else 0))


if __name__ == "__main__":
    main()
