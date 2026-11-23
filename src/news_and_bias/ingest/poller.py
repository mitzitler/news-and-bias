import time

def check_ready():
    # check
    return False

def poll(interval=2, timeout=30):
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        result = check_ready()
        if result:
            return result
        time.sleep(interval)

    raise TimeoutError(f"Condition was not met within {timeout} seconds.")

