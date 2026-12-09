"""Public configuration helpers; no target data or recovery imports."""
from copy import deepcopy
from itertools import product
import json
import math
from pathlib import Path
import random
import secrets

from configuration import Architecture, DEFAULT_CONFIG, validate_configuration


def dimension_checks(a):
    a = a if isinstance(a, Architecture) else Architecture(**a).validate()
    k, m, d, H = a.ffn_k, a.total_units, a.d_model, a.total_heads
    D3, D4 = math.comb(k+2, 3), math.comb(k+3, 4)
    lower = max(0, D4-k*(D3-(2*m+k)))
    ffn = 3 <= k <= d-2 and 2*m+k <= D3 and lower <= 2*m+1
    attention = d >= 3 and H <= d and a.d_head**2 <= d*(d+1)//2
    return {'ffn_dimension_checks_pass': ffn,
            'attention_dimension_checks_pass': attention,
            'all_dimension_checks_pass': ffn and attention,
            'ffn_k': k, 'D3': D3, 'D4': D4,
            'target_V3_dimension': 2*m+k, 'target_W4_dimension': 2*m+1,
            'W4_nullity_lower_bound': lower,
            'total_heads': H, 'total_ffn_units': m,
            'total_heads_le_d': H <= d,
            'score_solve_necessary_r_squared_le_d_times_d_plus_1_over_2': a.d_head**2 <= d*(d+1)//2,
            'note': 'Only necessary decoder dimension checks, not a success guarantee; numerical ranks are measured during recovery.'}


def choose_k(layers, d, d_ff):
    """Smallest k allowed by both cubic and quartic dimension inequalities."""
    m = layers*d_ff
    for k in range(3, d-1):
        D3, D4 = math.comb(k+2, 3), math.comb(k+3, 4)
        if 2*m+k <= D3 and max(0, D4-k*(D3-(2*m+k))) <= 2*m+1:
            return k
    # Legal networks may be outside this decoder's scope. Generation remains
    # possible and dimension_checks explicitly reports the obstruction.
    return max(1, d-2)


def architecture(layers=2, d_model=12, heads=3, d_head=4, d_ff=16, ffn_k='auto', name=None):
    if ffn_k is None or str(ffn_k).lower() == 'auto':
        ffn_k = choose_k(layers, d_model, d_ff)
    else:
        ffn_k = int(ffn_k)
    name = name or f'L{layers}_d{d_model}_h{heads}_r{d_head}_ff{d_ff}'
    return Architecture(name, layers, d_model, heads, d_head, d_ff, ffn_k).validate().to_dict()


def stable_defaults():
    c = deepcopy(DEFAULT_CONFIG)
    c['architectures'] = [architecture()]
    c['seeds'] = [0, 1, 2]
    c['precision'] = 'binary128_mixed'
    c['radial']['eta'] = [1024, 2048, 4096, 8192, 16384, 32768]
    c['ffn'].update(tau=.001, cubic_estimator='eight_point',
                    coordinate_cover='overlapping_blocks',
                    gate_scale_measurement='known_down_joint')
    c['resources'].update(stage_timeout_seconds=14400., stage_raw_query_budget=60000000,
                          max_dense_bytes=2*1024**3, progress_interval_seconds=30.)
    return c


def _merge(base, update):
    result = deepcopy(base)
    unknown = set(update)-set(base)
    if unknown:
        raise ValueError(f'Unknown top-level configuration keys: {sorted(unknown)}')
    for key, value in update.items():
        if isinstance(result.get(key), dict) and isinstance(value, dict):
            result[key].update(deepcopy(value))
        else:
            result[key] = deepcopy(value)
    return result


def read_config(path=None):
    c = stable_defaults()
    if path is None:
        return c
    supplied = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(supplied, dict):
        raise ValueError('Configuration must be a JSON object')
    if 'layers' in supplied:
        c['architectures'] = [architecture(**supplied)]
    else:
        c = _merge(c, supplied)
        c['architectures'] = [architecture(**a) for a in c['architectures']]
    return c


def split_values(values, converter=int):
    if values is None:
        return None
    if isinstance(values, str):
        values = [values]
    return [converter(x.strip()) for value in values for x in value.split(',') if x.strip()]


def configure(args):
    c = read_config(getattr(args, 'config', None))
    if getattr(args, 'architectures', None):
        selected = split_values(args.architectures, str)
        known = {a['name'] for a in c['architectures']}
        if not set(selected) <= known:
            raise ValueError(f'Unknown architecture names: {sorted(set(selected)-known)}')
        c['architectures'] = [a for a in c['architectures'] if a['name'] in selected]
    shape_flags = ('layers', 'd_model', 'heads', 'd_head', 'd_ff')
    changes = {key: getattr(args, key) for key in shape_flags if getattr(args, key, None) is not None}
    k = getattr(args, 'ffn_k', None)
    if changes:
        if len(c['architectures']) != 1:
            raise ValueError('Dimension flags require one selected architecture; use --architectures NAME')
        a = dict(c['architectures'][0]); a.update(changes)
        if 'd_model' in changes and 'd_head' not in changes:
            if a['d_model'] % a['heads']:
                raise ValueError('d_model must be divisible by heads to infer d_head')
            a['d_head'] = a['d_model']//a['heads']
        elif 'd_model' not in changes and ('heads' in changes or 'd_head' in changes):
            a['d_model'] = a['heads']*a['d_head']
        if 'd_ff' not in changes and a['d_model'] != c['architectures'][0]['d_model']:
            a['d_ff'] = 2*a['d_model']
        a.pop('name', None); a['ffn_k'] = k or 'auto'
        c['architectures'] = [architecture(**a)]
    elif k is not None:
        c['architectures'] = [architecture(**{**a, 'ffn_k': k}) for a in c['architectures']]
    explicit = getattr(args, 'seeds', None)
    count = getattr(args, 'count', None)
    start = getattr(args, 'seed_start', None)
    random_seeds = getattr(args, 'random_seeds', False)
    if explicit is not None:
        if count is not None or start is not None or random_seeds:
            raise ValueError('--seeds cannot be combined with --count, --seed-start or --random-seeds')
        c['seeds'] = split_values(explicit)
    elif random_seeds:
        if start is not None:
            raise ValueError('--random-seeds cannot be combined with --seed-start')
        count = 3 if count is None else count
        if count < 1 or count > 1000000:
            raise ValueError('--count must lie in 1..1000000')
        selected = set()
        while len(selected) < count:
            selected.add(secrets.randbits(32))
        c['seeds'] = sorted(selected)
    elif count is not None or start is not None:
        count = 3 if count is None else count
        start = 0 if start is None else start
        if count < 1 or start < 0:
            raise ValueError('--count must be positive and --seed-start nonnegative')
        c['seeds'] = list(range(start, start+count))
    distribution = getattr(args, 'distribution', None)
    if distribution:
        c['generation']['distribution'] = distribution
        if distribution != 'fan_in_normal':
            # gain is exclusive to fan-in scaling, unlike per-parameter
            # multipliers which have the same meaning in every distribution.
            c['generation'].pop('gain', None)
    scale = getattr(args, 'scale', None)
    if scale is not None:
        key = 'gain' if c['generation']['distribution'] == 'fan_in_normal' else 'scale'
        c['generation'][key] = scale
    multipliers = getattr(args, 'parameter_multiplier', None)
    if multipliers:
        mapping = dict(c['generation'].get('parameter_multipliers', {}))
        for value in multipliers:
            name, sep, factor = value.partition('=')
            if not sep:
                raise ValueError('--parameter-multiplier requires e.g. gate=0.5')
            mapping[name] = float(factor)
        c['generation']['parameter_multipliers'] = mapping
    for key in ('eps_norm', 'rope_base'):
        value = getattr(args, key, None)
        if value is not None:
            c['generation'][key] = value
    precision = getattr(args, 'precision', None)
    if precision:
        c['precision'] = precision
    if c['precision'] == 'float64' and c['ffn'].get('cubic_estimator') == 'eight_point':
        # The fused eight-point path is high precision. Never silently perform
        # its severe cancellations after rounding raw observations to float64.
        c['ffn']['cubic_estimator'] = 'four_point'
        c['ffn']['tau'] = .003
    stages = getattr(args, 'stages', None)
    if stages:
        c['stages'] = split_values(stages, str)
    resource_flags = {'stage_timeout': 'stage_timeout_seconds', 'query_budget': 'stage_raw_query_budget',
                      'progress_interval': 'progress_interval_seconds'}
    for flag, key in resource_flags.items():
        value = getattr(args, flag, None)
        if value is not None:
            c['resources'][key] = value
    if getattr(args, 'max_memory_mib', None) is not None:
        c['resources']['max_dense_bytes'] = int(args.max_memory_mib*1024**2)
    if getattr(args, 'heldout_count', None) is not None:
        if args.heldout_count < 1:
            raise ValueError('--heldout-count must be positive')
        c['evaluation']['n_sequences'] = args.heldout_count
    if getattr(args, 'error_goal', None) is not None:
        if not math.isfinite(args.error_goal) or args.error_goal <= 0:
            raise ValueError('--error-goal must be positive and finite')
        c['evaluation']['max_relative_error_goal'] = args.error_goal
    return validate_configuration(c)


def sample_architectures(layers, heads, head_dims, expansions, count, seed, legal_only=False):
    """Uniform sample without replacement from an explicit finite candidate grid."""
    candidates = {}
    rejected = []
    for L, h, r, expansion in product(layers, heads, head_dims, expansions):
        d = h*r
        try:
            if not math.isfinite(expansion) or expansion <= 1:
                raise ValueError('FFN expansion factor must exceed one')
            a = architecture(L, d, h, r, math.ceil(expansion*d))
            check = dimension_checks(a)
            if legal_only or check['all_dimension_checks_pass']:
                candidates[a['name']] = a
            else:
                rejected.append(a['name'])
        except (ValueError, TypeError):
            continue
    values = [candidates[key] for key in sorted(candidates)]
    if count < 1 or count > len(values):
        raise ValueError(f'Requested {count} distinct shapes, but only {len(values)} candidates qualify; adjust candidate lists or count')
    selected = random.Random(seed).sample(values, count)
    return selected, {'architecture_seed': seed, 'method': 'uniform without replacement from deduplicated finite candidate grid',
                      'eligible_shape_count': len(values), 'requested_shape_count': count,
                      'legal_only': legal_only, 'dimension_rejected_shape_count': len(set(rejected)),
                      'candidate_layers': layers, 'candidate_heads': heads, 'candidate_head_dims': head_dims,
                      'candidate_ffn_expansions': expansions,
                      'note': 'Architecture sampling is separate from weight seeds. Passing dimension checks does not certify genericity or recovery success.'}
