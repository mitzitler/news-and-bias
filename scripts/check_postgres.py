"""Run the test suite with a temporary copy of the Compose Postgres service."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from psycopg.conninfo import make_conninfo


def main() -> int:
    repoRoot = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        ["docker", "compose", "config", "--format", "json"],
        cwd=repoRoot,
        check=True,
        capture_output=True,
        text=True,
    )
    service = json.loads(result.stdout)["services"]["postgres"]
    service.pop("networks", None)
    service["ports"] = [{"target": 5432, "published": "0", "host_ip": "127.0.0.1"}]
    settings = service["environment"]
    projectName = f"news-bias-test-{uuid4().hex[:10]}"
    with TemporaryDirectory(prefix="news_bias_postgres_") as tempDir:
        configPath = Path(tempDir) / "compose.json"
        configPath.write_text(
            json.dumps({"services": {"postgres": service}, "volumes": {"pgdata": {}}}),
            encoding="utf-8",
        )
        composeArgs = ["docker", "compose", "-p", projectName, "-f", str(configPath)]
        try:
            subprocess.run(
                [*composeArgs, "up", "-d", "--wait", "postgres"], cwd=repoRoot, check=True
            )
            endpoint = subprocess.run(
                [*composeArgs, "port", "postgres", "5432"],
                cwd=repoRoot,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            environment = dict(os.environ)
            environment["POSTGRES_TEST_DSN"] = make_conninfo(
                host="127.0.0.1",
                port=endpoint.rsplit(":", 1)[1],
                dbname=settings["POSTGRES_DB"],
                user=settings["POSTGRES_USER"],
                password=settings["POSTGRES_PASSWORD"],
            )
            return subprocess.run(
                [sys.executable, "-m", "pytest", "-q", *sys.argv[1:]],
                cwd=repoRoot,
                env=environment,
            ).returncode
        finally:
            # This project name and volume belong only to this test run.
            subprocess.run([*composeArgs, "down", "--volumes"], cwd=repoRoot, check=True)


if __name__ == "__main__":
    raise SystemExit(main())
