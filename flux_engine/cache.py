"""Small bounded in-process LRU. Cache ownership must be scoped to one model."""
from collections import OrderedDict
from threading import RLock

class BoundedCache:
    def __init__(self, max_bytes, max_entries=32):
        if max_bytes < 0 or max_entries < 0:
            raise ValueError('cache limits must be nonnegative')
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self._items = OrderedDict()
        self._bytes = 0
        self._lock = RLock()

    def get_or_compute(self, key, build, measure):
        # Serialize cache misses too, so concurrent callers do not duplicate a build.
        with self._lock:
            if key in self._items:
                value, size = self._items.pop(key)
                self._items[key] = (value, size)
                return value, True
            value = build()
            size = measure(value)
            if not isinstance(size, int) or size < 0:
                raise ValueError('cache size must be a nonnegative integer')
            if size <= self.max_bytes and self.max_entries:
                while self._items and (len(self._items) >= self.max_entries or self._bytes + size > self.max_bytes):
                    _, (_, old_size) = self._items.popitem(last=False)
                    self._bytes -= old_size
                self._items[key] = (value, size)
                self._bytes += size
            return value, False

    def clear(self):
        with self._lock:
            self._items.clear()
            self._bytes = 0

    def stats(self):
        with self._lock:
            return {'entries': len(self._items), 'bytes': self._bytes}

def reuse_steps(predict, steps):
    """Wrap one request's predictor: at `steps`, return the previous output without running it."""
    step, last = 0, None
    def inner(**kwargs):
        nonlocal step, last
        if step not in steps or last is None:
            last = predict(**kwargs)
        step += 1
        return last
    return inner
