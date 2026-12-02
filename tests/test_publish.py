import json
from zipfile import ZipFile

import pytest

from news_and_bias.ingest.poller import load_last_seen, save_last_seen
from news_and_bias.ingest.publish import publish_file
from news_and_bias.parsing import gkg_message


class FakeProducer:
    """Stands in for confluent_kafka.Producer and reports each delivery right away."""

    def __init__(self, error=None):
        self.sent = []
        self.error = error

    def produce(self, topic, key, value, on_delivery):
        self.sent.append((topic, key, json.loads(value)))
        on_delivery(self.error, None)

    def poll(self, timeout):
        return 0

    def flush(self, timeout):
        return 0


def gkg_row(record_id="20251202101500-0", collection="1"):
    fields = [""] * 27
    fields[0:5] = [record_id, "20251202101500", collection, "example.com", "https://example.com/a"]
    fields[7] = "NATURAL_DISASTER_FLOODS;TAX_FNCACT"
    fields[10] = "2#Texas, United States#US#USTX##31.1#-97.6#TX#33"
    fields[15] = "-3.1,1.2,4.3,5.5,20.1,0,412"
    return "\t".join(fields)


def write_zip(path, *lines):
    with ZipFile(path, "w") as archive:
        archive.writestr("20251202101500.gkg.csv", "\n".join(lines) + "\n")
    return path


def test_gkg_message_keeps_raw_fields_and_skips_non_web_rows():
    assert gkg_message(gkg_row()) == {
        "gkg_record_id": "20251202101500-0",
        "seen_at_utc": "2025-12-02T10:15:00+00:00",
        "source_name": "example.com",
        "url": "https://example.com/a",
        "themes": "NATURAL_DISASTER_FLOODS;TAX_FNCACT",
        "locations": "2#Texas, United States#US#USTX##31.1#-97.6#TX#33",
        "tone": "-3.1,1.2,4.3,5.5,20.1,0,412",
    }
    assert gkg_message(gkg_row(collection="2")) is None
    assert gkg_message("too\tfew\tfields") is None


def test_publish_file_sends_one_keyed_message_per_row(tmp_path):
    path = write_zip(tmp_path / "x.gkg.csv.zip", gkg_row("a"), "bad row", gkg_row("b"))
    producer = FakeProducer()

    assert publish_file(path, producer, topic="test.gkg") == 2
    assert [(topic, key) for topic, key, _ in producer.sent] == [
        ("test.gkg", b"a"),
        ("test.gkg", b"b"),
    ]
    assert producer.sent[0][2]["url"] == "https://example.com/a"


def test_publish_file_raises_when_kafka_reports_a_failure(tmp_path):
    path = write_zip(tmp_path / "x.gkg.csv.zip", gkg_row())

    with pytest.raises(RuntimeError, match="Kafka publish failed"):
        publish_file(path, FakeProducer(error="broker down"), topic="test.gkg")


def test_last_seen_survives_a_restart(tmp_path):
    state = tmp_path / "state/last_seen.txt"

    assert load_last_seen(state) is None
    save_last_seen("20251202101500", state)
    assert load_last_seen(state) == "20251202101500"
