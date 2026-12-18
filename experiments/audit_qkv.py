#!/usr/bin/env python3
"""Read-only safetensors metadata audit for Klein Q4 dual-stream Q/K/V."""
import argparse
import json
from pathlib import Path
from safetensors import safe_open


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path, help='local mflux saved Klein Q4 directory')
    args = parser.parse_args()
    root = args.checkpoint / 'transformer'
    index = json.loads((root / 'model.safetensors.index.json').read_text())['weight_map']
    groups = []
    for block in range(5):
        for stream, prefixes in [('image', ['to_q','to_k','to_v']),
                                 ('text', ['add_q_proj','add_k_proj','add_v_proj'])]:
            entries = {}
            for prefix in prefixes:
                components = {}
                for part in ('weight','scales','biases'):
                    key = f'transformer_blocks.{block}.attn.{prefix}.{part}'
                    with safe_open(root / index[key], framework='numpy') as f:
                        tensor = f.get_slice(key)
                        components[part] = {'shape': tensor.get_shape(), 'dtype': tensor.get_dtype()}
                entries[prefix] = components
            signatures = list(entries.values())
            compatible = signatures[1:] == signatures[:-1]
            groups.append({'block':block, 'stream':stream, 'metadata_matches':compatible, 'tensors':entries})
    report = {'checkpoint':str(args.checkpoint), 'groups':groups,
              'note':'Equal metadata is necessary only; it does not establish packing compatibility, output parity, or speed.'}
    print(json.dumps(report, indent=2))
    return 0 if all(x['metadata_matches'] for x in groups) else 1

if __name__ == '__main__':
    raise SystemExit(main())
