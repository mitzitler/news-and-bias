import time
from pathlib import Path

import requests  # type: ignore

from news_and_bias.config import data_root
from news_and_bias.ingest.download import do_download
from news_and_bias.ingest.publish import make_producer, publish_file

# gdelt's most recent data's header txt
LASTUPDATE_URL = "https://data.gdeltproject.org/gdeltv2/lastupdate.txt"

# the timestamp of the last published file, so a restart doesn't publish it twice
STATE_FILE = Path(data_root()) / "state/poller_last_seen.txt"


def load_last_seen(path=STATE_FILE):
    if not path.exists():
        return None
    return path.read_text().strip() or None


def save_last_seen(timestamp, path=STATE_FILE):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(timestamp)


def check_ready(last_seen=None, kind="gkg"):
    try:
        response = requests.get(LASTUPDATE_URL, timeout=30)
        response.raise_for_status()
    except requests.RequestException:
        return None

    for line in response.text.strip().splitlines():
        size, md5, url = line.split()
        if f".{kind}" not in url:
            continue

        # the url also gives timestamp ..
        url = url.replace("http://", "https://")
        timestamp = url.rsplit("/", 1)[-1].split(".")[0]

        if last_seen and timestamp <= last_seen:
            return None

        try:
            if requests.head(url, timeout=30).status_code != 200:
                return None
        except requests.RequestException:
            return None

        return {"timestamp": timestamp, "url": url, "md5": md5, "bytes": int(size)}


def poll(last_seen=None, interval=60, timeout=20 * 60):
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        result = check_ready(last_seen=last_seen)
        if result:
            return result
        time.sleep(interval)

    raise TimeoutError(f"Condition was not met within {timeout} seconds.")


def run(last_seen=None):
    last_seen = last_seen or load_last_seen()
    producer = make_producer()
    # the file being worked on; only cleared once it's published, so a failure
    # retries this file instead of polling again and jumping to a newer one
    file_info = None

    while True:
        if file_info is None:
            try:
                file_info = poll(last_seen=last_seen)
            except TimeoutError:
                print("no new file in 20 minutes, still waiting")
                continue

        try:
            path = do_download(file_info)
        except (ValueError, requests.RequestException) as err:
            print(f"download failed, will retry: {err}")
            time.sleep(60)
            continue

        print(f"saved {path}")

        # if kafka is down, retry the same file; the zip is already on disk
        try:
            count = publish_file(path, producer)
        except RuntimeError as err:
            print(f"publish failed, will retry: {err}")
            time.sleep(60)
            continue

        print(f"published {count} rows from {path.name}")
        last_seen = file_info["timestamp"]
        save_last_seen(last_seen)
        file_info = None


if __name__ == "__main__":
    run()
