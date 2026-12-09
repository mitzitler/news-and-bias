from pathlib import Path

import pytest

from news_and_bias.ingest import poller


class StopRunError(Exception):
    """Breaks out of poller.run's endless loop once the test has seen enough."""


def test_failed_publish_retries_the_same_file_before_moving_on(monkeypatch):
    # file A fails to publish once; meanwhile file B is the newest on GDELT
    newest = iter(
        [
            {"timestamp": "20251202101500", "url": "https://x/20251202101500.gkg.csv.zip"},
            {"timestamp": "20251202103000", "url": "https://x/20251202103000.gkg.csv.zip"},
        ]
    )
    published, saved = [], []
    failures = {"20251202101500": 1}

    def publish(path, producer):
        timestamp = path.name.split(".")[0]
        if failures.get(timestamp):
            failures[timestamp] -= 1
            raise RuntimeError("broker down")
        published.append(timestamp)
        return 1

    def save(timestamp):
        saved.append(timestamp)
        if len(saved) == 2:
            raise StopRunError

    monkeypatch.setattr(poller, "make_producer", lambda: None)
    monkeypatch.setattr(poller, "poll", lambda last_seen: next(newest))
    monkeypatch.setattr(poller, "do_download", lambda info: Path(info["url"].rsplit("/", 1)[-1]))
    monkeypatch.setattr(poller, "publish_file", publish)
    monkeypatch.setattr(poller, "save_last_seen", save)
    monkeypatch.setattr(poller.time, "sleep", lambda seconds: None)

    with pytest.raises(StopRunError):
        poller.run(last_seen="20251202100000")

    assert published == ["20251202101500", "20251202103000"]
    assert saved == ["20251202101500", "20251202103000"]
