"""Public, JSON-serializable architecture and finite numerical protocol.

This file contains no target weights. Choices beyond sections 2--6 are explicit.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path


PARAMETER_NAMES = ('Q', 'K', 'V', 'O', 'gate', 'up', 'down')


def _finite_number(value, label, *, minimum=None, strict=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{label} must be a finite number')
    if minimum is not None and (value <= minimum if strict else value < minimum):
        relation = '>' if strict else '>='
        raise ValueError(f'{label} must be {relation} {minimum}')


def validate_generation(generation):
    """Validate without inserting defaults: old target fingerprints stay valid.

    fan_in_normal uses gain/sqrt(fan_in); its historical scale field is ignored.
    normal (legacy alias uniform_scale_normal) uses scale as standard deviation.
    uniform uses scale as symmetric half-width. All have zero population mean.
    """
    allowed = {'distribution', 'scale', 'gain', 'parameter_multipliers', 'dtype',
               'eps_norm', 'rope_base'}
    unknown = set(generation)-allowed
    if unknown:
        raise ValueError(f'Unknown generation keys: {sorted(unknown)}')
    distribution = generation.get('distribution')
    if distribution not in ('fan_in_normal', 'normal', 'uniform', 'uniform_scale_normal'):
        raise ValueError('generation.distribution must be fan_in_normal, normal, or uniform')
    if generation.get('dtype') != 'float64':
        raise ValueError('Target weights must be float64 in every arithmetic mode')
    _finite_number(generation.get('scale'), 'generation.scale', minimum=0, strict=True)
    _finite_number(generation.get('gain', 1.0), 'generation.gain', minimum=0, strict=True)
    if distribution != 'fan_in_normal' and generation.get('gain', 1.0) != 1.0:
        raise ValueError('generation.gain is used only by fan_in_normal; use scale for normal/uniform')
    _finite_number(generation.get('rope_base'), 'generation.rope_base', minimum=1, strict=True)
    _finite_number(generation.get('eps_norm'), 'generation.eps_norm', minimum=0)
    multipliers = generation.get('parameter_multipliers', {})
    if not isinstance(multipliers, dict) or set(multipliers)-set(PARAMETER_NAMES):
        raise ValueError('parameter_multipliers must map a subset of Q,K,V,O,gate,up,down')
    for key, value in multipliers.items():
        _finite_number(value, f'generation.parameter_multipliers.{key}', minimum=0, strict=True)
    return generation


def _reject_nonfinite(value, path='configuration'):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f'{path} must not contain NaN or infinity')
    if isinstance(value, dict):
        for key, item in value.items():
            _reject_nonfinite(item, f'{path}.{key}')
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_nonfinite(item, f'{path}[{index}]')


@dataclass(frozen=True)
class Architecture:
    name: str
    layers: int
    d_model: int
    heads: int
    d_head: int
    d_ff: int
    ffn_k: int

    def validate(self):
        for key in ('layers', 'd_model', 'heads', 'd_head', 'd_ff', 'ffn_k'):
            if not isinstance(getattr(self, key), int) or isinstance(getattr(self, key), bool):
                raise ValueError(f'{key} must be an integer')
        if self.layers < 2:
            raise ValueError('layers must be >= 2')
        if self.heads < 1 or self.d_head < 2 or self.d_head % 2:
            raise ValueError('heads must be positive and d_head must be positive and even')
        if self.heads * self.d_head != self.d_model:
            raise ValueError('heads * d_head must equal d_model')
        if self.d_ff <= self.d_model:
            raise ValueError('d_ff must exceed d_model')
        if self.ffn_k < 1:
            raise ValueError('ffn_k must be positive; decoder applicability is reported separately')
        if not self.name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in self.name):
            raise ValueError('name must contain only letters, digits, underscores and hyphens')
        return self

    @property
    def total_heads(self):
        return self.layers * self.heads

    @property
    def total_units(self):
        return self.layers * self.d_ff

    def to_dict(self):
        return asdict(self)


ARCHITECTURES = [
    Architecture('L6_d20_h2_r10_ff40', 6, 20, 2, 10, 40, 15),
    Architecture('L2_d12_h3_r4_ff16', 2, 12, 3, 4, 16, 8),
    Architecture('L3_d12_h3_r4_ff16', 3, 12, 3, 4, 16, 9),
    Architecture('L2_d16_h2_r8_ff24', 2, 16, 2, 8, 24, 9),
]

DEFAULT_CONFIG = {
    'schema_version': 1,
    'architectures': [a.to_dict() for a in ARCHITECTURES],
    'seeds': [0, 1, 2],
    'precision': 'float64',
    'stages': ['ffn', 'attention', 'order', 'heldout'],
    'generation': {'distribution': 'fan_in_normal', 'scale': 0.3,
                   'dtype': 'float64', 'eps_norm': 0.001,
                   'rope_base': 10000.0},
    'radial': {'eta': [64, 128, 256, 512, 1024, 2048], 'mp_dps': 80},
    'ffn': {'tau': 0.003, 'anchor_sampling': 'sphere', 'query_batch_size': 256},
    'attention': {'step': 0.001, 'derivative': 'richardson', 'rank_rtol': 1e-10},
    'order': {'n_sequences': None, 'derivative_step': 0.0001,
              'rank_rtol': 1e-7, 'binary_threshold': 0.5},
    'evaluation': {'n_sequences': 20, 'lengths': [1, 2, 4, 7],
                   'input_scales': [0.3, 1.0, 3.0], 'max_relative_error_goal': 0.001},
    'probe_seeds': {'ffn': 10000, 'attention': 20000, 'order': 30000, 'evaluation': 40000},
    'resources': {'stage_timeout_seconds': 600.0, 'stage_raw_query_budget': 2000000,
                  'max_dense_bytes': 536870912, 'progress_interval_seconds': 15.0},
}


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def configuration_hash(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _merge(base, update):
    result = deepcopy(base)
    unknown = set(update) - set(result)
    if unknown:
        raise ValueError(f'Unknown configuration keys: {sorted(unknown)}')
    for key, value in update.items():
        if isinstance(result.get(key), dict) and isinstance(value, dict):
            # Numerical recovery options may add supported implementation keys.
            result[key].update(deepcopy(value))
        else:
            result[key] = deepcopy(value)
    return result


def load_configuration(path=None):
    config = deepcopy(DEFAULT_CONFIG)
    if path is not None:
        user = json.loads(Path(path).read_text())
        if 'layers' in user:
            user = {'architectures': [user]}
        config = _merge(config, user)
    return validate_configuration(config)


def validate_configuration(config):
    config = deepcopy(config)
    _reject_nonfinite(config)
    config['architectures'] = [Architecture(**a).validate().to_dict() for a in config['architectures']]
    if not config['architectures']:
        raise ValueError('At least one architecture is required')
    names = [a['name'] for a in config['architectures']]
    if len(set(names)) != len(names):
        raise ValueError('Architecture names must be unique')
    if not config['seeds'] or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in config['seeds']):
        raise ValueError('seeds must be a nonempty list of nonnegative integers')
    if len(set(config['seeds'])) != len(config['seeds']):
        raise ValueError('seeds must not contain duplicates')
    if config['precision'] not in ('float64', 'mp80', 'binary128_mixed'):
        raise ValueError('precision must be float64, mp80, or binary128_mixed')
    if config['precision'] == 'binary128_mixed' and config['ffn'].get('cubic_estimator', 'four_point') not in ('four_point', 'eight_point'):
        raise ValueError('binary128_mixed supports four_point or eight_point cubic estimators')
    if config['precision'] == 'float64' and config['ffn'].get('cubic_estimator', 'four_point') == 'eight_point':
        raise ValueError('eight_point requires binary128_mixed or mp80; float64 uses four_point or chebyshev')
    validate_generation(config['generation'])
    if not config['stages'] or not set(config['stages']) <= {'ffn', 'attention', 'order', 'heldout'}:
        raise ValueError('stages must contain ffn, attention, order or heldout')
    if config['radial']['mp_dps'] != 80:
        raise ValueError('The mp80 protocol requires mp_dps=80')
    eta = config['radial']['eta']
    if len(eta) < 2 or min(eta) <= 0 or len(set(eta)) != len(eta):
        raise ValueError('radial eta must contain distinct positive nodes')
    for key in ('stage_timeout_seconds', 'stage_raw_query_budget', 'max_dense_bytes', 'progress_interval_seconds'):
        if config['resources'][key] <= 0:
            raise ValueError(f'resources.{key} must be positive')
    return config


def ffn_configuration(config, architecture):
    a = architecture if isinstance(architecture, Architecture) else Architecture(**architecture)
    result = deepcopy(config['ffn'])
    result.setdefault('num_directions', 2 * math.comb(a.ffn_k + 2, 3))
    result.setdefault('num_anchors', max(24, math.ceil(2 * a.total_units / a.d_model) + 4))
    return result


def target_configuration(config, architecture, seed):
    a = architecture.to_dict() if isinstance(architecture, Architecture) else dict(architecture)
    # ffn_k, name and arithmetic are not properties of the target function.
    dimensions = {k: a[k] for k in ('layers', 'd_model', 'heads', 'd_head', 'd_ff')}
    return {'architecture': dimensions, 'seed': int(seed), 'generation': deepcopy(config['generation'])}


def expanded_stages(requested):
    selected = set(requested)
    if 'heldout' in selected:
        selected.add('order')
    if 'order' in selected:
        selected.update(('ffn', 'attention'))
    return [s for s in ('ffn', 'attention', 'order', 'heldout') if s in selected]
