"""Send each row of a downloaded GKG file to Kafka as one JSON message."""

import json
from pathlib import Path

from confluent_kafka import Producer

from news_and_bias.config import kafka_bootstrap, kafka_topic_gkg
from news_and_bias.parsing import gkg_lines, gkg_message


def make_producer() -> Producer:
    return Producer(
        {
            "bootstrap.servers": kafka_bootstrap(),
            "compression.type": "lz4",
            "linger.ms": 50,
            # give up on a message after 30s, so a failed file is retried as a whole
            # and nothing stale is still queued when it is
            "message.timeout.ms": 30_000,
        }
    )


def publish_file(path: Path, producer: Producer, topic: str | None = None) -> int:
    """Publish every web-sourced row in a GKG zip; return how many were sent."""
    topic = topic or kafka_topic_gkg()
    failures = []

    def on_delivery(error, _message):
        if error is not None:
            failures.append(error)

    sent = 0
    for line in gkg_lines(Path(path).read_bytes()):
        message = gkg_message(line)
        if message is None:
            continue
        key = message["gkg_record_id"].encode()
        value = json.dumps(message).encode()
        while True:
            try:
                producer.produce(topic, key=key, value=value, on_delivery=on_delivery)
                break
            except BufferError:
                # the producer's local queue is full, so let it send some first
                producer.poll(1)
        producer.poll(0)
        sent += 1

    unsent = producer.flush(60)
    if unsent or failures:
        reason = failures[0] if failures else f"{unsent} messages still queued"
        raise RuntimeError(f"Kafka publish failed for {Path(path).name}: {reason}")
    return sent
