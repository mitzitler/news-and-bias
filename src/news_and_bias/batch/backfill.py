"""Download a bounded historical sample of 15-minute GKG and yearly NOAA files."""

import re
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from news_and_bias.config import FOLLOWUP_DAYS, data_root, date_range_arguments

GDELT = "https://data.gdeltproject.org/gdeltv2"
NOAA = "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/"


def session_with_retries() -> requests.Session:
    session = requests.Session()
    retry = Retry(total=2, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def download(item: tuple[str, Path]) -> tuple[int | None, str] | None:
    url, path = item
    if path.is_file() and path.stat().st_size:
        return None
    temp_path = None
    try:
        with (
            session_with_retries() as session,
            session.get(url, stream=True, timeout=(10, 90)) as response,
        ):
            response.raise_for_status()
            with NamedTemporaryFile(dir=path.parent, delete=False) as destination:
                temp_path = Path(destination.name)
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    destination.write(chunk)
            temp_path.replace(path)
    except requests.RequestException as error:
        status = error.response.status_code if error.response is not None else None
        return status, f"{path.name}: {error}"
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return None


def main() -> None:
    start, end = date_range_arguments(__doc__)
    root = data_root()
    if "://" in root:
        raise SystemExit("Use a local DATA_ROOT for the archive downloader.")
    noaa_dir = Path(root) / "raw/noaa"
    gdelt_dir = Path(root) / "raw/gdelt_history"
    noaa_dir.mkdir(parents=True, exist_ok=True)
    gdelt_dir.mkdir(parents=True, exist_ok=True)

    # Include the adjacent calendar year when a local NOAA timestamp could cross New Year in UTC.
    first_year = (start - timedelta(days=FOLLOWUP_DAYS + 1)).year
    last_year = (end + timedelta(days=1)).year
    with session_with_retries() as session:
        response = session.get(NOAA, timeout=30)
        response.raise_for_status()
    listing = response.text
    for year in range(first_year, last_year + 1):
        versions = re.findall(rf"StormEvents_details-ftp_v1\.0_d{year}_c\d{{8}}\.csv\.gz", listing)
        if not versions:
            if start.year <= year <= end.year:
                raise SystemExit(f"No NOAA Storm Events Details file is available for {year}.")
            continue
        newest = max(versions)
        error = download((NOAA + newest, noaa_dir / newest))
        if error:
            raise SystemExit(error[1])
        print(f"NOAA input: {newest}")

    first_slot = datetime.combine(start, time.min, tzinfo=UTC)
    slots = 96 * ((end - start).days + 1 + FOLLOWUP_DAYS)
    names = (
        (first_slot + timedelta(minutes=15 * i)).strftime("%Y%m%d%H%M%S.gkg.csv.zip")
        for i in range(slots)
    )
    downloads = ((f"{GDELT}/{name}", gdelt_dir / name) for name in names)
    with ThreadPoolExecutor(max_workers=8) as pool:
        errors = [error for error in pool.map(download, downloads) if error]
    missing = [message for status, message in errors if status == 404]
    failures = [message for status, message in errors if status != 404]
    for message in missing:
        print(f"GDELT slot returned 404: {message}")
    for message in failures:
        print(f"GDELT download failed: {message}")
    print(f"GDELT slots on disk: {slots - len(errors)}/{slots}")
    if failures:
        raise SystemExit("Rerun to retry failed downloads. The join flags partial archive days.")


if __name__ == "__main__":
    main()
