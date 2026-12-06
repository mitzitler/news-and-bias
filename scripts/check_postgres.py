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
    repo_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        ["docker", "compose", "config", "--format", "json"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    service = json.loads(result.stdout)["services"]["postgres"]
    service.pop("networks", None)
    service["ports"] = [{"target": 5432, "published": "0", "host_ip": "127.0.0.1"}]
    settings = service["environment"]
    project_name = f"news-bias-test-{uuid4().hex[:10]}"
    with TemporaryDirectory(prefix="news_bias_postgres_") as temp_dir:
        config_path = Path(temp_dir) / "compose.json"
        config_path.write_text(
            json.dumps({"services": {"postgres": service}, "volumes": {"pgdata": {}}}),
            encoding="utf-8",
        )
        compose_args = ["docker", "compose", "-p", project_name, "-f", str(config_path)]
        try:
            subprocess.run(
                [*compose_args, "up", "-d", "--wait", "postgres"], cwd=repo_root, check=True
            )
            endpoint = subprocess.run(
                [*compose_args, "port", "postgres", "5432"],
                cwd=repo_root,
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
                cwd=repo_root,
                env=environment,
            ).returncode
        finally:
            # Best-effort cleanup so a teardown error never masks the test outcome.
            subprocess.run(
                [*compose_args, "down", "--volumes"],
                cwd=repo_root,
                check=False,
            )


if __name__ == "__main__":
    raise SystemExit(main())
