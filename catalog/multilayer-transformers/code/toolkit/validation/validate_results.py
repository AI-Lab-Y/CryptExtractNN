"""Independent, posthoc checks of recovered parameter invariants and networks.

Recovery code is never imported. Truth is read only in this evaluator; no
results from this file are passed back into recovery. Only a saved recovered
order is evaluated as a complete network. Run after the selected cases finish.
"""
import argparse
import collections
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from independent_forward import (converted, evaluate_pool, full_network,
                                  relative, token_loop_attention, unit_loop_ffn)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def weight_hash(arrays):
    digest = hashlib.sha256()
    for key in sorted(arrays):
        value = np.ascontiguousarray(arrays[key], dtype=np.float64)
        digest.update(key.encode() + b'\0')
        digest.update(str(value.shape).encode() + b'\0float64\0')
        digest.update(value.astype('<f8', copy=False).tobytes())
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def resolve_target(report, targets):
    """Resolve only inside the caller-supplied target tree, never a report path.

    Support the original flat layout and the toolkit's one-level target
    configuration hash directory. Matching metadata is followed by full
    byte/array-hash checks in evaluate_case. Ambiguous duplicates are rejected.
    """
    targets = Path(targets).resolve()
    folder = targets/report['architecture']['name']/f"seed_{report['target_seed']}"
    candidates = [folder/'target.npz', *sorted(folder.glob('*/target.npz'))]
    matches = []
    for candidate in candidates:
        if not candidate.is_file():
            continue
        resolved = candidate.resolve()
        if not resolved.is_relative_to(targets):
            raise ValueError(f'Target escapes the supplied target tree: {candidate}')
        metadata_file = candidate.with_name('target_metadata.json')
        if not metadata_file.is_file() or not metadata_file.resolve().is_relative_to(targets):
            continue
        metadata = json.loads(metadata_file.read_text())
        if metadata.get('weights_sha256') != report.get('weights_sha256'):
            continue
        expected_spec = report.get('target_configuration_sha256')
        if expected_spec is not None and metadata.get('target_configuration_sha256') != expected_spec:
            continue
        matches.append((resolved, metadata))
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one matching target below {folder}; found {len(matches)}. '
                         'Use the run\'s targets directory and remove ambiguous duplicate copies.')
    return matches[0]


def ffn_invariants(truth, recovered, assignment):
    rows = []
    for i, j in enumerate(assignment):
        a, b = recovered[i], truth[j]
        ag, bg = a['g'], b['g']
        au, bu = a['u'], b['u']
        ad, bd = a['down'], b['down']
        agn, bgn = ag/np.linalg.norm(ag), bg/np.linalg.norm(bg)
        # Orthogonal projection avoids cancellation in sqrt(1-cosine**2)
        # when recovered directions agree to much better than sqrt(eps).
        direction_sine = float(np.linalg.norm(agn-bgn*float(agn@bgn)))
        rows.append({'recovered_index': i, 'true_index': j,
                     'gate_relative_error': relative(ag, bg),
                     'gate_direction_sine': direction_sine,
                     'down_up_outer_product_relative_error': relative(np.outer(ad, au), np.outer(bd, bu))})
    return {'equivalence': 'Direct signed gate; outer(down,up) removes reciprocal up/down scaling.',
            'maximum_gate_relative_error': max(x['gate_relative_error'] for x in rows),
            'maximum_down_up_outer_product_relative_error': max(x['down_up_outer_product_relative_error'] for x in rows),
            'per_unit': rows}


def head_invariants(truth, recovered, assignment, R):
    rows = []
    for i, j in enumerate(assignment):
        a, b = recovered[i], truth[j]
        scores = []
        for lag in range(12):
            rotation = np.linalg.matrix_power(R, -lag)
            scores.append(relative(a['Q'].T @ rotation @ a['K'], b['Q'].T @ rotation @ b['K']))
        rows.append({'recovered_index': i, 'true_index': j,
                     'OV_relative_error': relative(a['O'] @ a['V'], b['O'] @ b['V']),
                     'Q_transpose_R_minus_lag_K_relative_errors': scores,
                     'maximum_score_matrix_relative_error': max(scores)})
    return {'equivalence': 'OV and Q^T R^(-lag) K, lag 0..11; no elementwise Q/K/V/O equality is assumed.',
            'maximum_OV_relative_error': max(x['OV_relative_error'] for x in rows),
            'maximum_score_matrix_relative_error': max(x['maximum_score_matrix_relative_error'] for x in rows),
            'per_head': rows}


def evaluate_case(case, targets, evaluation_seed):
    report = json.loads((case/'report.json').read_text())
    if report['status'] == 'running':
        return {'case_directory': str(case), 'status': 'not_evaluated_running'}
    a = report['architecture']
    cfg = json.loads((case/'configuration.json').read_text())
    target, meta = resolve_target(report, targets)
    with np.load(target, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    assert all(value.dtype == np.float64 for value in arrays.values())
    assert weight_hash(arrays) == report['weights_sha256'] == meta['weights_sha256']
    assert sha(target) == meta['npz_sha256']
    layers = []
    for ell in range(a['layers']):
        heads = [{key: arrays[f'layer_{ell}_head_{h}_{key}'] for key in ('Q', 'K', 'V', 'O')}
                 for h in range(a['heads'])]
        units = [{'g': arrays[f'layer_{ell}_gate'][j], 'u': arrays[f'layer_{ell}_up'][j],
                  'down': arrays[f'layer_{ell}_down'][:, j]} for j in range(a['d_ff'])]
        layers.append({'heads': heads, 'units': units})
    R = arrays['R']
    rng = np.random.default_rng(evaluation_seed)
    inputs = [({'n': n, 'scale': scale}, scale*rng.normal(size=(a['d_model'], n)))
              for n in (1, 2, 3, 5, 8, 11) for scale in (.17, .6, 1.7, 6.)]
    output = {'architecture': a, 'target_seed': report['target_seed'],
              'saved_status': report['status'], 'case_directory': str(case),
              'report_sha256': sha(case/'report.json'), 'target_npz_sha256': sha(target),
              'weights_sha256': meta['weights_sha256'], 'all_target_arrays_float64': True,
              'source_files_changed_during_case': report.get('source_files_changed_during_case'),
              'evaluation_seed': evaluation_seed, 'stages': {}, 'parameter_invariants': {}}
    pools = {}
    assignments = {}
    for stage, kind, fn in (('ffn', 'units', unit_loop_ffn),
                             ('attention', 'heads', lambda X, h: token_loop_attention(X, h, R))):
        stage_path = case/f'{stage}.json'
        status = json.loads(stage_path.read_text())['status'] if stage_path.exists() else 'missing'
        output['stages'][stage] = {'saved_status': status}
        if status != 'success':
            continue
        path = case/f'{stage}_components.json'
        pools[kind] = json.loads(path.read_text())
        truth = [item for layer in layers for item in layer[kind]]
        recovered = converted(pools[kind])
        pool_result = evaluate_pool(truth, recovered, inputs, fn)
        output['stages'][stage].update(pool_result)
        output['stages'][stage]['component_file_sha256'] = sha(path)
        assignment = pool_result['single_evaluation_only_assignment_recovered_to_true']
        assignments[kind] = assignment
        output['parameter_invariants'][stage] = (ffn_invariants(truth, recovered, assignment)
            if stage == 'ffn' else head_invariants(truth, recovered, assignment, R))
    order_path = case/'order.json'
    order_record = json.loads(order_path.read_text()) if order_path.exists() else {'status': 'missing'}
    network_path = case/'recovered_network.json'
    if order_record['status'] != 'success' or not network_path.exists():
        output['full_network'] = {'status': 'not_evaluated_missing_recovered_order',
                                  'saved_order_status': order_record['status'],
                                  'truth_order_not_substituted': True}
        return output
    saved = json.loads(network_path.read_text())
    saved = saved.get('layers', saved) if isinstance(saved, dict) else saved
    assert len(saved) == a['layers']
    for layer in saved:
        assert len(layer['heads']) == a['heads'] and len(layer['units']) == a['d_ff']
    for kind in ('heads', 'units'):
        assert collections.Counter(map(canonical, pools[kind])) == collections.Counter(
            canonical(item) for layer in saved for item in layer[kind])
    groups = order_record['diagnostics']['groups']
    H = len(pools['heads'])
    for ell, layer in enumerate(saved):
        assert layer['heads'] == [pools['heads'][i] for i in groups[2*ell]]
        assert layer['units'] == [pools['units'][i-H] for i in groups[2*ell+1]]
    recovered = [{'heads': converted(l['heads']), 'units': converted(l['units'])} for l in saved]
    per_input = []
    for spec, X in inputs:
        truth = full_network(X, layers, R, cfg['generation']['eps_norm'])
        estimate = full_network(X, recovered, R, cfg['generation']['eps_norm'])
        per_input.append({**spec, 'relative_error': relative(estimate, truth),
                          'residual_update_relative_error': relative(estimate-X, truth-X),
                          'maximum_absolute_error': float(np.max(np.abs(estimate-truth)))})
    order_correct = all(assignments['heads'][i]//a['heads'] == ell
                        for ell in range(a['layers']) for i in groups[2*ell]) and all(
                        assignments['units'][i-H]//a['d_ff'] == ell
                        for ell in range(a['layers']) for i in groups[2*ell+1])
    output['full_network'] = {'status': 'evaluated_saved_ordered_network',
        'saved_network_sha256': sha(network_path), 'component_pool_preserved_exactly': True,
        'assembly_matches_saved_recovered_groups': True, 'posthoc_layer_assignment_correct': order_correct,
        'truth_order_not_used_for_assembly': True, 'input_count': len(inputs),
        'maximum_relative_error': max(x['relative_error'] for x in per_input),
        'maximum_residual_update_relative_error': max(x['residual_update_relative_error'] for x in per_input),
        'maximum_absolute_error': max(x['maximum_absolute_error'] for x in per_input), 'per_input': per_input}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, action='append', default=[])
    parser.add_argument('--case', type=Path, action='append', default=[])
    parser.add_argument('--targets', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=20261121)
    args = parser.parse_args()
    cases = list(args.case)
    for directory in args.results:
        cases.extend(p.parent for p in directory.glob('cases/*/*/*/*/report.json'))
    cases = sorted(set(p.resolve() for p in cases))
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        records = [evaluate_case(c, args.targets.resolve(), args.seed) for c in cases]
    output = {'scope': 'Independent posthoc evaluation; never recovery input',
              'forward': 'Independent token-loop attention/unit-loop FFN; no recovery/model imports',
              'arithmetic': 'float64 independent evaluation; exact saved float64 target coefficients',
              'sample_protocol': '24 fresh fixed Gaussian inputs: 6 lengths x 4 scales; seed separate from all recovery seeds',
              'evaluator_sha256': sha(__file__), 'forward_sha256': sha(Path(__file__).with_name('independent_forward.py')),
              'case_count': len(records), 'cases': records, 'elapsed_seconds': time.perf_counter()-started}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    print(json.dumps({'case_count': len(records), 'cases': [{'architecture': r.get('architecture', {}).get('name'),
        'seed': r.get('target_seed'), 'saved_status': r.get('saved_status'), 'full_network': {k: v for k, v in
        r.get('full_network', {}).items() if k not in ('per_input',)}} for r in records]}, indent=2))


if __name__ == '__main__':
    main()
