"""A small thread-safe time-limited cache for web-service results (errors are never cached)."""
from __future__ import annotations

import functools
import threading
import time
from collections import OrderedDict


def ttl_cache(seconds: float, maxsize: int = 256):
    def decorator(fn):
        store: OrderedDict = OrderedDict()
        lock = threading.Lock()

        @functools.wraps(fn)
        def wrapper(*args):
            now = time.monotonic()
            with lock:
                hit = store.get(args)
                if hit is not None and now - hit[0] < seconds:
                    store.move_to_end(args)
                    return hit[1]
            value = fn(*args)
            with lock:
                store[args] = (now, value)
                store.move_to_end(args)
                while len(store) > maxsize:
                    store.popitem(last=False)
            return value

        wrapper.cache_clear = store.clear
        return wrapper

    return decorator
