"""Retry transient Windows upload locks without changing source permissions."""
import time


def open_upload(opener, *args):
    for attempt in range(10):
        try:
            return opener(*args)
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(min(0.2 * 1.5 ** attempt, 1.0))
