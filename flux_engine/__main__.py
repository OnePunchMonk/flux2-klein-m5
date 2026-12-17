"""Line-oriented local CLI: one JSON request and response per line on stdin/stdout."""
import argparse
import json
import sys
from .engine import KleinEngine

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-mb', type=int, default=64)
    args = parser.parse_args()
    if args.cache_mb < 0: parser.error('--cache-mb must be nonnegative')
    engine = KleinEngine(cache_bytes=args.cache_mb * 1_000_000)
    for line in sys.stdin:
        try:
            data = json.loads(line)
            if not isinstance(data, dict): raise ValueError('request must be a JSON object')
            result = engine.generate(**data)
            print(json.dumps({'ok': True, **result}), flush=True)
        except (ValueError, TypeError, OSError, json.JSONDecodeError) as exc:
            print(json.dumps({'ok': False, 'error': str(exc)}), flush=True)

if __name__ == '__main__': main()
