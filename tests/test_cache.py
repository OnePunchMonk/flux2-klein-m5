import threading
import unittest
from flux_engine.cache import BoundedCache

class CacheTests(unittest.TestCase):
    def test_hits_lru_and_limits(self):
        c = BoundedCache(4, 2)
        def get(key, value): return c.get_or_compute(key, lambda: value, len)
        self.assertEqual(get('a', b'aa'), (b'aa', False))
        self.assertEqual(get('b', b'bb'), (b'bb', False))
        self.assertEqual(get('a', b'xx'), (b'aa', True))
        self.assertEqual(get('c', b'cc'), (b'cc', False))
        self.assertEqual(get('b', b'bb'), (b'bb', False))
        self.assertEqual(c.stats(), {'entries': 2, 'bytes': 4})
        c.clear()
        self.assertEqual(c.stats(), {'entries': 0, 'bytes': 0})

    def test_oversize_and_failures_not_cached(self):
        c = BoundedCache(1)
        self.assertEqual(c.get_or_compute('a', lambda: b'aa', len), (b'aa', False))
        self.assertEqual(c.stats()['entries'], 0)
        def fail(): raise RuntimeError('failure')
        with self.assertRaises(RuntimeError): c.get_or_compute('x', fail, len)
        self.assertEqual(c.stats()['entries'], 0)

    def test_parallel_same_key_builds_once(self):
        c = BoundedCache(10)
        calls = []
        barrier = threading.Barrier(8)
        def run():
            barrier.wait()
            c.get_or_compute('key', lambda: (calls.append(1) or b'a'), len)
        threads = [threading.Thread(target=run) for _ in range(8)]
        for t in threads: t.start()
        for t in threads: t.join()
        self.assertEqual(len(calls), 1)
        self.assertEqual(c.stats()['entries'], 1)

if __name__ == '__main__': unittest.main()
