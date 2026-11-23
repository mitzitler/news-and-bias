import time
import requests # type: ignore

# gdelt's most recent data's header txt
LASTUPDATE_URL = "https://data.gdeltproject.org/gdeltv2/lastupdate.txt"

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

def poll(last_seen=None, interval=60, timeout=20*60):
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        result = check_ready(last_seen=last_seen)
        if result:
            return result
        time.sleep(interval)

    raise TimeoutError(f"Condition was not met within {timeout} seconds.")

