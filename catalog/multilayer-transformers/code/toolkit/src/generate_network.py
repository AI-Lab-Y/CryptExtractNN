"""Reproducible target generation and evaluation-only target-file access.

Recoverers never receive target arrays, metadata, or paths. Float64 coefficients
are generated once and reused by float64 and mp80 oracle arithmetic.
"""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from configuration import (Architecture, PARAMETER_NAMES, configuration_hash,
                           target_configuration, validate_generation)
from model import rotation


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(temporary, path)


def weight_hash(arrays):
    digest = hashlib.sha256()
    for key in sorted(arrays):
        array = np.ascontiguousarray(arrays[key], dtype=np.float64)
        digest.update(key.encode() + b'\0')
        digest.update(str(array.shape).encode() + b'\0float64\0')
        digest.update(array.astype('<f8', copy=False).tobytes())
    return digest.hexdigest()


def arrays_to_layers(arrays, architecture):
    a = architecture if isinstance(architecture, Architecture) else Architecture(**architecture)
    result = []
    for ell in range(a.layers):
        prefix = f'layer_{ell}'
        heads = [{key: arrays[f'{prefix}_head_{h}_{key}'] for key in ('Q', 'K', 'V', 'O')}
                 for h in range(a.heads)]
        gate, up, down = [arrays[f'{prefix}_{key}'] for key in ('gate', 'up', 'down')]
        units = [{'g': gate[j], 'u': up[j], 'down': down[:, j]} for j in range(a.d_ff)]
        result.append({'heads': heads, 'units': units})
    return result


def parameter_distributions(architecture, generation):
    """Return the exact sampling law used for each parameter family.

    Floats are sampled from a mathematical distribution and represented as
    float64. This is not uniform sampling of float64 bit patterns. The seed
    controls weights only; public RoPE constants are deterministic.
    """
    a = architecture if isinstance(architecture, Architecture) else Architecture(**architecture)
    a.validate()
    validate_generation(generation)
    distribution = generation['distribution']
    gain = float(generation.get('gain', 1.0))
    scale = float(generation['scale'])
    multipliers = generation.get('parameter_multipliers', {})
    # Preserve the original code's exact order of floating point operations.
    base_std = {'Q': a.d_model**-0.5, 'K': a.d_model**-0.5,
                'V': a.d_model**-0.5, 'O': (a.heads*a.d_head)**-0.5,
                'gate': a.d_model**-0.5, 'up': a.d_model**-0.5,
                'down': a.d_ff**-0.5}
    laws = {}
    for key in PARAMETER_NAMES:
        multiplier = float(multipliers.get(key, 1.0))
        amplitude = (base_std[key]*gain if distribution == 'fan_in_normal' else scale)*multiplier
        if not np.isfinite(amplitude) or amplitude <= 0:
            raise ValueError(f'effective sampling scale for {key} must be finite and positive')
        laws[key] = {'distribution': 'uniform' if distribution == 'uniform' else 'normal',
                     'mean': 0.0, 'parameter_multiplier': multiplier,
                     'standard_deviation': amplitude/np.sqrt(3.) if distribution == 'uniform' else amplitude}
        if distribution == 'uniform':
            laws[key].update(low=-amplitude, high=amplitude, half_width=amplitude,
                             interval='low inclusive, high exclusive (subject to float64 rounding)')
        if distribution == 'fan_in_normal':
            laws[key].update(fan_in=a.d_ff if key == 'down' else a.d_model,
                             gain=gain, legacy_scale_ignored=True)
    return laws


def generate_arrays(architecture, seed, generation):
    a = architecture if isinstance(architecture, Architecture) else Architecture(**architecture)
    a.validate()
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError('weight seed must be a nonnegative integer')
    # Explicit algorithm, rather than relying on a future default_rng default.
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    arrays = {}
    laws = parameter_distributions(a, generation)
    std = {key: law['standard_deviation'] for key, law in laws.items()}
    def draw(key, shape):
        law = laws[key]
        if law['distribution'] == 'uniform':
            values = rng.uniform(law['low'], law['high'], shape)
        else:
            values = rng.normal(0, std[key], shape)
        values = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError(f'generated {key} contains nonfinite values; reduce the sampling scale')
        return values
    for ell in range(a.layers):
        prefix = f'layer_{ell}'
        for head in range(a.heads):
            for key, shape in [('Q', (a.d_head, a.d_model)), ('K', (a.d_head, a.d_model)),
                               ('V', (a.d_head, a.d_model)), ('O', (a.d_model, a.d_head))]:
                arrays[f'{prefix}_head_{head}_{key}'] = draw(key, shape)
        for key, shape in [('gate', (a.d_ff, a.d_model)), ('up', (a.d_ff, a.d_model)),
                           ('down', (a.d_model, a.d_ff))]:
            arrays[f'{prefix}_{key}'] = draw(key, shape)
    angles = np.asarray([generation['rope_base']**(-2*i/a.d_head) for i in range(a.d_head//2)], dtype=np.float64)
    arrays['rope_angles'] = angles
    arrays['R'] = np.asarray(rotation(angles), dtype=np.float64)
    return arrays, std


def generate_target(config, architecture, seed, directory):
    """Return (layers, public R, metadata); create or verify a target artifact."""
    a = architecture if isinstance(architecture, Architecture) else Architecture(**architecture)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    spec = target_configuration(config, a, seed)
    spec_hash = configuration_hash(spec)
    target_file, metadata_file = directory/'target.npz', directory/'target_metadata.json'
    if target_file.exists() and metadata_file.exists():
        metadata = json.loads(metadata_file.read_text())
        if metadata['target_configuration_sha256'] != spec_hash:
            raise ValueError(f'Target configuration differs from existing artifact: {directory}')
        with np.load(target_file, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        if any(value.dtype != np.float64 for value in arrays.values()):
            raise ValueError('Stored target contains non-float64 coefficients')
        if weight_hash(arrays) != metadata['weights_sha256']:
            raise ValueError('Stored target weight hash mismatch')
    else:
        arrays, std = generate_arrays(a, seed, config['generation'])
        temporary = target_file.with_name(f'target.{os.getpid()}.tmp.npz')
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, target_file)
        metadata = {'schema_version': 1, 'access_policy': 'generation and evaluation only; never passed to recovery',
                    'target_configuration': spec, 'target_configuration_sha256': spec_hash,
                    'weights_sha256': weight_hash(arrays), 'npz_sha256': hashlib.sha256(target_file.read_bytes()).hexdigest(),
                    'weight_hash_format': 'sorted key NUL shape NUL float64 NUL C-order little-endian f8 bytes; includes public RoPE',
                    'standard_deviation_by_parameter': std,
                    'distribution_by_parameter': parameter_distributions(a, config['generation']),
                    'random_generator': 'numpy.random.Generator(numpy.random.PCG64(seed))',
                    'sampling_semantics': 'Independent distribution samples represented as float64; not uniformly sampled float64 bit patterns. RoPE constants are deterministic.',
                    'draw_order': 'layer; head; Q,K,V,O; gate matrix,up matrix,down matrix',
                    'rope_angles': arrays['rope_angles'].tolist(),
                    'array_shapes': {key: list(value.shape) for key, value in arrays.items()},
                    'numpy_version': np.__version__}
        atomic_json(metadata_file, metadata)
    return arrays_to_layers(arrays, a), arrays['R'], metadata


def posthoc_target_checks(layers, R, architecture):
    """Empirical target checks for reporting only, never decoder decisions."""
    a = architecture if isinstance(architecture, Architecture) else Architecture(**architecture)
    matrix_records = []
    shapes_ok, finite, float64 = True, True, True
    gates, ups, downs = [], [], []
    for ell, layer in enumerate(layers):
        shapes_ok &= len(layer['heads']) == a.heads and len(layer['units']) == a.d_ff
        for h, head in enumerate(layer['heads']):
            for key in ('Q', 'K', 'V', 'O'):
                value = head[key]
                expected = (a.d_model, a.d_head) if key == 'O' else (a.d_head, a.d_model)
                shapes_ok &= value.shape == expected
                finite &= bool(np.all(np.isfinite(value)))
                float64 &= value.dtype == np.float64
                s = np.linalg.svd(value, compute_uv=False)
                matrix_records.append({'layer': ell, 'head': h, 'parameter': key,
                                       'singular_values': s.tolist(), 'rank': int(np.linalg.matrix_rank(value)),
                                       'expected_rank': a.d_head})
        for unit in layer['units']:
            for key in ('g', 'u', 'down'):
                value = unit[key]
                shapes_ok &= value.shape == (a.d_model,)
                finite &= bool(np.all(np.isfinite(value)))
                float64 &= value.dtype == np.float64
            gates.append(unit['g']); ups.append(unit['u']); downs.append(unit['down'])
    gates, ups, downs = map(np.asarray, (gates, ups, downs))
    unit_gates = gates/np.linalg.norm(gates, axis=1, keepdims=True)
    cosines = np.abs(unit_gates @ unit_gates.T)
    np.fill_diagonal(cosines, -np.inf)
    plane_smin = [float(np.linalg.svd(np.stack((g, u)), compute_uv=False)[-1]) for g, u in zip(gates, ups)]
    return {'access_policy': 'posthoc evaluation only; not proof of all genericity assumptions',
            'all_public_shapes_match': bool(shapes_ok), 'all_weights_finite': bool(finite),
            'all_weights_float64': bool(float64), 'head_matrix_spectra': matrix_records,
            'all_head_matrices_full_rank': all(x['rank'] == x['expected_rank'] for x in matrix_records),
            'minimum_gate_norm': float(np.linalg.norm(gates, axis=1).min()),
            'minimum_up_norm': float(np.linalg.norm(ups, axis=1).min()),
            'minimum_down_norm': float(np.linalg.norm(downs, axis=1).min()),
            'maximum_distinct_absolute_gate_cosine': float(cosines.max()),
            'minimum_gate_up_plane_singular_value': min(plane_smin),
            'rope_orthogonality_error': float(np.linalg.norm(R.T @ R - np.eye(a.d_head))),
            'attention_total_heads_le_d': a.total_heads <= a.d_model,
            'eq37_necessary_dimension_r_squared_le_symmetric_dimension': a.d_head**2 <= a.d_model*(a.d_model+1)//2,
            'not_checked': 'Paper genericity is not certified by these empirical finite-precision checks.'}


if __name__ == '__main__':
    from run_suite import main
    main(force_generate_only=True)
