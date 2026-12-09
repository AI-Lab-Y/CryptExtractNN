"""Export a saved recovered network to ordinary float64 weight matrices.

This utility reads recovered_network.json only. It is not part of recovery,
does not access target weights, and does not align parameters to ground truth.
Public RoPE constants remain in the target metadata/target.npz.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def export(network, output):
    layers = json.loads(Path(network).read_text(encoding='utf-8'))
    arrays = {}
    for ell, layer in enumerate(layers):
        for h, head in enumerate(layer['heads']):
            for key in ('Q', 'K', 'V', 'O'):
                arrays[f'layer_{ell}_head_{h}_{key}'] = np.asarray(head[key], dtype=np.float64)
        arrays[f'layer_{ell}_gate'] = np.stack([u['g'] for u in layer['units']]).astype(np.float64)
        arrays[f'layer_{ell}_up'] = np.stack([u['u'] for u in layer['units']]).astype(np.float64)
        arrays[f'layer_{ell}_down'] = np.stack([u['down'] for u in layer['units']], axis=1).astype(np.float64)
    if not arrays or any(not np.all(np.isfinite(a)) for a in arrays.values()):
        raise ValueError('Expected a nonempty recovered network with finite parameters')
    output = Path(output)
    if output.suffix != '.npz':
        raise ValueError('Output filename must end in .npz')
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite an existing file: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    return {key: list(value.shape) for key, value in arrays.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--network', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.network, args.output), indent=2))
