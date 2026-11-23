import hashlib
from pathlib import Path

import requests  # type: ignore

# hardcoded for this MVP, later will use config file
RAW_DIR = Path("data/raw/gdelt")


def raw_path(file_info, destination=RAW_DIR):
    url = file_info["url"]
    filename = url.rsplit("/", 1)[-1]
    return destination / filename


def md5_matches(content, expected_md5):
    return hashlib.md5(content).hexdigest() == expected_md5


def do_download(file_info, destination=RAW_DIR):
    path = raw_path(file_info, destination)

    # already saved earlier, so no need to download again
    if path.exists():
        return path

    response = requests.get(file_info["url"], timeout=120)
    response.raise_for_status()
    content = response.content

    # a broken download should stop here, not get saved
    if not md5_matches(content, file_info["md5"]):
        raise ValueError(f"md5 mismatch for {file_info['url']}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)

    return path
