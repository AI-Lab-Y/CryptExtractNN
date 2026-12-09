"""Deterministic generator regression checks. No recovery or oracle queries.

Run from any directory: python /path/to/validation/check_generation.py
"""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
from configuration import (Architecture, configuration_hash, load_configuration,
                           target_configuration, validate_configuration)
from generate_network import (generate_arrays, generate_target, parameter_distributions,
                              weight_hash)


def run():
    config = load_configuration(ROOT/'examples/original_12_cases.json')
    architectures = {a['name']: a for a in config['architectures']}
    records = []
    fingerprints = json.loads((ROOT/'validation/original_target_fingerprints.json').read_text())
    for fixture in fingerprints['fixtures']:
        a = Architecture(**architectures[fixture['name']])
        arrays, _ = generate_arrays(a, fixture['seed'], config['generation'])
        assert weight_hash(arrays) == fixture['weights_sha256'], fixture['name']
        assert configuration_hash(target_configuration(config, a, fixture['seed'])) == fixture['target_configuration_sha256']
        records.append({'architecture': a.name, 'seed': fixture['seed'], 'weights_and_config_match': True})
    a = Architecture(**config['architectures'][1])
    checks = []
    for distribution in ('fan_in_normal', 'normal', 'uniform', 'uniform_scale_normal'):
        gen = deepcopy(config['generation']); gen.update(distribution=distribution, scale=.2)
        if distribution == 'fan_in_normal': gen['gain'] = 1.25
        first, std = generate_arrays(a, 351, gen)
        repeat, _ = generate_arrays(a, 351, gen)
        changed, _ = generate_arrays(a, 352, gen)
        assert weight_hash(first) == weight_hash(repeat)
        assert weight_hash(first) != weight_hash(changed)
        assert all(v.dtype == np.float64 and np.all(np.isfinite(v)) for v in first.values())
        weights = {k:v for k,v in first.items() if k not in ('R', 'rope_angles')}
        if distribution == 'uniform':
            assert all(np.all(v >= -.2) and np.all(v <= .2) for v in weights.values())
            assert all(np.isclose(s, .2/np.sqrt(3)) for s in std.values())
        varied = deepcopy(gen); varied['parameter_multipliers'] = {'gate': 2.0}
        amplified, _ = generate_arrays(a, 351, varied)
        for key, value in first.items():
            if key.endswith('_gate'):
                np.testing.assert_allclose(amplified[key], 2*value, rtol=5e-16, atol=0)
            else:
                assert np.array_equal(amplified[key], value), key
        checks.append({'distribution': distribution, 'repeat_identical': True,
                       'different_seed_changes_weights': True, 'selective_multiplier_verified': True})
    # Legacy alias has always meant a Gaussian with a uniform scale, NOT a uniform law.
    normal = deepcopy(config['generation']); normal.update(distribution='normal', scale=.27)
    legacy = dict(normal, distribution='uniform_scale_normal')
    assert weight_hash(generate_arrays(a, 7, normal)[0]) == weight_hash(generate_arrays(a, 7, legacy)[0])
    # Metadata accurately records the law, and files are reused only for the same target spec.
    uniform_config = deepcopy(config); uniform_config['generation'].update(distribution='uniform', scale=.125)
    with tempfile.TemporaryDirectory() as folder:
        _, _, meta = generate_target(uniform_config, a, 8, Path(folder)/'target')
        _, _, loaded = generate_target(uniform_config, a, 8, Path(folder)/'target')
        assert meta == loaded
        assert meta['distribution_by_parameter']['gate']['half_width'] == .125
        assert np.isclose(meta['standard_deviation_by_parameter']['gate'], .125/np.sqrt(3))
        changed_config = deepcopy(uniform_config); changed_config['generation']['scale'] = .25
        try: generate_target(changed_config, a, 8, Path(folder)/'target')
        except ValueError: pass
        else: raise AssertionError('different generation spec reused an old target')
    bad_generations = [
        {'scale':float('nan')}, {'scale':float('inf')}, {'scale':0}, {'gain':-1},
        {'eps_norm':float('nan')}, {'rope_base':1}, {'parameter_multipliers':{'gate':0}},
        {'parameter_multipliers':{'gat':1}}, {'distribution':'unknown'},
        {'distribution':'normal', 'gain':2}, {'scale':True},
    ]
    for bad in bad_generations:
        c = deepcopy(config); c['generation'].update(bad)
        try: validate_configuration(c)
        except ValueError: pass
        else: raise AssertionError(f'accepted invalid generation: {bad}')
    c = deepcopy(config); c['ffn']['tau'] = float('inf')
    try: validate_configuration(c)
    except ValueError: pass
    else: raise AssertionError('nonfinite decoder option accepted')
    return {'status':'passed', 'scope':'Generator only, no black-box queries or recovery',
            'legacy_cases':records, 'distribution_checks':checks,
            'metadata_roundtrip_and_stale_target_guard':True,
            'rejected_invalid_generation_cases':len(bad_generations),
            'nonfinite_other_options_rejected':True,
            'numpy_version':np.__version__}


if __name__ == '__main__':
    result = run()
    output = ROOT/'validation/generation_checks.json'
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps(result, indent=2, ensure_ascii=False))
