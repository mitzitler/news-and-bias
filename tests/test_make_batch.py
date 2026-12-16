import re
import shutil
import subprocess
from pathlib import Path

import pytest

from news_and_bias.batch.join import parse_args

ROOT = Path(__file__).resolve().parents[1]


def test_join_run_id_names_the_output():
    args = parse_args(["--start", "2025-07-01", "--end", "2025-07-31", "--run-id", "abc_1"])
    assert args.run_id == "abc_1"
    assert parse_args(["--start", "2025-07-01", "--end", "2025-07-31"]).run_id is None


@pytest.mark.parametrize("bad", ["../other", "a/b", "", "x" * 65])
def test_join_run_id_cannot_leave_the_range_directory(bad):
    with pytest.raises(SystemExit):
        parse_args(["--start", "2025-07-01", "--end", "2025-07-31", "--run-id", bad])


def batch_plan(*extra: str) -> str:
    if shutil.which("make") is None:
        pytest.skip("make is not installed")
    return subprocess.run(
        ["make", "-n", "batch", "START=2025-07-01", "END=2025-07-31", *extra],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def test_batch_loads_the_run_its_join_wrote():
    # A run with a newer mtime (copied, restored or from another join) must not be picked:
    # the loader gets the exact run-<id> this join was told to write.
    plan = batch_plan()
    join_id = re.search(r"batch\.join .*--run-id (\w+)", plan).group(1)
    load_path = re.search(r"load-historical[\s\S]*?--input (.+)", plan).group(1)
    assert load_path.rstrip('"').endswith(f"/2025-07-01_2025-07-31/run-{join_id}")
    assert "ls -t" not in plan


def test_batch_run_id_can_be_set():
    plan = batch_plan("RUN_ID=fixed")
    assert "--run-id fixed" in plan
    assert "/run-fixed" in plan
