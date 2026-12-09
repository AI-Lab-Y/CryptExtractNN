#!/usr/bin/env python3
"""Check the seven archived recovery/validation records. Standard library only."""
import argparse
import ast
import csv
import hashlib
import itertools
import json
import math
import struct
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / 'Transformer_Seven_Experiments_Normalized_Queries_20261127.csv'
EVALUATOR_SHA = '52bcbeaf23292c0acba4e8b34be5fffc49ce5f035f1538d85ed70543f6ee0f48'
FORWARD_SHA = '662b7639cac00a3096660c322461173289d753de3779ca0dc9bb4bbbeb514624'
GRID = set(itertools.product([1, 2, 3, 5, 8, 11], [0.17, 0.6, 1.7, 6.0]))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def weight_hash(npz):
    """Original sorted key + shape + type + data convention for these C-order <f8 NPY 1.0 arrays."""
    digest = hashlib.sha256()
    with zipfile.ZipFile(npz) as archive:
        for name in sorted(archive.namelist(), key=lambda n: n[:-4]):
            data = archive.read(name)
            require(name.endswith('.npy') and data[:8] == b'\x93NUMPY\x01\x00', f'{npz}: unexpected format')
            end = 10 + struct.unpack_from('<H', data, 8)[0]
            header = ast.literal_eval(data[10:end].decode('latin-1').strip())
            shape = header['shape']
            require(header['descr'] == '<f8' and not header['fortran_order']
                    and 8 * math.prod(shape) == len(data) - end, f'{npz}: unexpected layout')
            digest.update(name[:-4].encode() + b'\0' + str(shape).encode() + b'\0float64\0')
            digest.update(data[end:])
    return digest.hexdigest()


def check_case(row):
    report_file = ROOT / row['source_report']
    case = report_file.parent
    report = read_json(report_file)
    target = ROOT / 'runs' / report['target_directory'].rsplit('/runs/', 1)[1]
    meta = read_json(target / 'target_metadata.json')
    conf = read_json(case / 'configuration.json')
    arch = report['architecture']
    rid = row['id']
    report_sha = sha(report_file)
    require(report_sha == row['source_report_sha256'], f'{rid}: report mismatch')
    for key, column in [('layers','layers'), ('d_model','width'), ('heads','heads_per_layer'),
                        ('d_head','head_width'), ('d_ff','ffn_per_layer'), ('ffn_k','k')]:
        require(arch[key] == int(row[column]), f'{rid}: {key} mismatch')
    require(int(row['seed']) == report['target_seed'] == meta['target_configuration']['seed'], f'{rid}: seed')
    require(canonical_hash(meta['target_configuration']) == report['target_configuration_sha256']
            == meta['target_configuration_sha256'], f'{rid}: target configuration')
    require(canonical_hash(conf) == report['configuration_sha256'], f'{rid}: suite configuration')
    case_conf = {k:v for k,v in conf.items() if k not in ('architectures','seeds')}
    require(canonical_hash(dict(case_conf, architecture=arch)) == report['case_configuration_sha256'],
            f'{rid}: case configuration')
    npz = target / 'target.npz'
    npz_sha = sha(npz)
    weights_sha = weight_hash(npz)
    require(npz_sha == meta['npz_sha256'] and weights_sha == meta['weights_sha256']
            == report['weights_sha256'], f'{rid}: frozen weights')
    require(report['status'] == 'success' and report['precision'] == 'binary128_mixed', f'{rid}: status/precision')
    require(report['source_hashes_at_start'] == report['source_hashes_at_end']
            and not report['source_files_changed_during_case'], f'{rid}: historical source state')
    for stage in ('ffn','attention','order','heldout'):
        data = read_json(case / f'{stage}.json')
        require(data == report['stages'][stage] and data['status'] == 'success', f'{rid}: {stage} sidecar')
    held = report['stages']['heldout']
    held_queries = sum(held['raw_query_counts'].values())
    recovery_queries = sum(report['raw_query_counts'].values()) - held_queries
    require(held_queries == int(row['heldout_excluded']) and recovery_queries == int(row['raw_recovery']),
            f'{rid}: raw queries')
    held_max = max(e['relative_error'] for e in held['diagnostics']['heldout_errors'])
    require(len(held['diagnostics']['heldout_errors']) == 20 and held_max == held['diagnostics']['max_relative_error'],
            f'{rid}: built-in heldout')
    return {'id':rid,'architecture':arch['name'],'target_seed':report['target_seed'],
            'target_npz_sha256':npz_sha, 'weights_sha256':weights_sha,'report_sha256':report_sha,
            'saved_network_sha256':sha(case / 'recovered_network.json'),
            'ffn_components_sha256':sha(case / 'ffn_components.json'),
            'attention_components_sha256':sha(case / 'attention_components.json'),
            'recovery_queries':recovery_queries,'internal_heldout_count':20,
            'internal_heldout_max_relative_error':held_max}


def check_validator_case(data, run, evaluation_seed):
    rid = run['id']
    for key in ('report_sha256','weights_sha256','target_npz_sha256','target_seed'):
        require(data[key] == run[key], f'{rid}: validator {key}')
    full = data['full_network']
    require(data['evaluation_seed'] == evaluation_seed and data['architecture']['name'] == run['architecture'],
            f'{rid}: validator target/evaluation seed')
    require(full['saved_network_sha256'] == run['saved_network_sha256'], f'{rid}: recovered network')
    for stage in ('ffn','attention'):
        require(data['stages'][stage]['component_file_sha256'] == run[f'{stage}_components_sha256'],
                f'{rid}: {stage} components')
    require(all(full[k] for k in ['component_pool_preserved_exactly','assembly_matches_saved_recovered_groups',
                                  'posthoc_layer_assignment_correct','truth_order_not_used_for_assembly']),
            f'{rid}: saved order')
    points = full['per_input']
    require(len(points) == full['input_count'] == 24 and {(e['n'],e['scale']) for e in points} == GRID,
            f'{rid}: incomplete grid')
    fields = [('maximum_relative_error','relative_error'),
              ('maximum_residual_update_relative_error','residual_update_relative_error'),
              ('maximum_absolute_error','maximum_absolute_error')]
    for total, field in fields:
        values = [e[field] for e in points]
        require(all(math.isfinite(v) and v >= 0 for v in values) and max(values) == full[total],
                f'{rid}: {total}')
    return points


def check():
    with INDEX.open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    require([r['id'] for r in rows] == ['M01','M04','M13','M07','M14','M15','M11'], 'seven-case index')
    result = [check_case(row) for row in rows]
    batches = {}
    for row, run in zip(rows, result):
        batch = row['source_report'].split('/')[1]
        batches.setdefault(batch, {})[run['report_sha256']] = run
    for batch, selected in batches.items():
        custom = batch == 'custom_three_20261122'
        root = ROOT / 'runs' / batch
        ext = root / 'extended_inputs_1200' if custom else ROOT / 'runs' / 'extended_inputs_1200' / batch
        first = 82000001 if custom else 72001
        primary_seed = 82000000 if custom else 20261121
        files = [(primary_seed, root / 'independent_validation.json')]
        files.extend((s, ext / f'seed_{s}.json') for s in range(first, first+50))
        for seed, path in files:
            document = read_json(path)
            require(document['evaluator_sha256'] == EVALUATOR_SHA and document['forward_sha256'] == FORWARD_SHA,
                    f'{path}: validator implementation hashes')
            matched = set()
            for data in document['cases']:
                h = data['report_sha256']
                if h not in selected:
                    continue
                run = selected[h]
                require(h not in matched, f'{path}: duplicate selected target')
                matched.add(h)
                points = check_validator_case(data, run, seed)
                max_rel = max(p['relative_error'] for p in points)
                if seed == primary_seed:
                    run.update(independent_count=24, independent_seed=seed,
                               independent_max_relative_error=max_rel, extended_count=0,
                               extended_seed_range=[first, first+49], extended_max_relative_error=0,
                               extended_max_residual_update_relative_error=0,extended_max_absolute_error=0,
                               extended_inputs_above_1e_3=0)
                else:
                    run['extended_count'] += len(points)
                    run['extended_max_relative_error'] = max(run['extended_max_relative_error'],max_rel)
                    for field in ('residual_update_relative_error','maximum_absolute_error'):
                        key = 'extended_max_' + field.removeprefix('maximum_')
                        run[key] = max(run[key], max(p[field] for p in points))
                    run['extended_inputs_above_1e_3'] += sum(p['relative_error'] > 1e-3 for p in points)
                if seed == primary_seed:
                    inv = data['parameter_invariants']
                    ffn = inv['ffn']['per_unit']
                    att = inv['attention']['per_head']
                    run['independent_parameter_maxima'] = dict(
                        signed_gate=max(e['gate_relative_error'] for e in ffn),
                        down_up_outer_product=max(e['down_up_outer_product_relative_error'] for e in ffn),
                        OV=max(e['OV_relative_error'] for e in att),
                        Q_transpose_R_minus_lag_K=max(max(e['Q_transpose_R_minus_lag_K_relative_errors']) for e in att))
            require(matched == set(selected), f'{path}: missing selected targets')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true', help='print the freshly computed summary as JSON')
    options = parser.parse_args()
    rows = check()
    if options.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
    else:
        require(rows == read_json(ROOT / 'RESULTS.json'), 'RESULTS.json differs from archived observations')
        for row in rows:
            print(f"{row['id']}  OK  {row['recovery_queries']:>8} queries  "
                  f"{row['extended_count']} extended inputs  max rel {row['extended_max_relative_error']:.6g}")
