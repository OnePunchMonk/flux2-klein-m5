"""Line-oriented local CLI: one JSON request and response per line on stdin/stdout."""
import argparse
import json
import sys
from .engine import KleinEngine

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-mb', type=int, default=64)
    parser.add_argument('--quantize', type=int, choices=[3,4,5,6,8], default=None, help='mflux weight quantization on load')
    parser.add_argument('--model-path', default=None, help='local mflux-compatible checkpoint or saved model path')
    parser.add_argument('--retain-mlx-cache', action='store_true', help='experimental, slower in one pilot')
    parser.add_argument('--taef2', action='store_true', help='lossy, faster decoder; needs the taef2 extra')
    args = parser.parse_args()
    if args.cache_mb < 0: parser.error('--cache-mb must be nonnegative')
    engine = KleinEngine(cache_bytes=args.cache_mb * 1_000_000, quantize=args.quantize, model_path=args.model_path, retain_mlx_cache=args.retain_mlx_cache, taef2=args.taef2)
    for line in sys.stdin:
        try:
            data = json.loads(line)
            if not isinstance(data, dict): raise ValueError('request must be a JSON object')
            result = engine.generate(**data)
            print(json.dumps({'ok': True, **result}), flush=True)
        except (ValueError, TypeError, OSError, json.JSONDecodeError) as exc:
            print(json.dumps({'ok': False, 'error': str(exc)}), flush=True)

if __name__ == '__main__': main()
