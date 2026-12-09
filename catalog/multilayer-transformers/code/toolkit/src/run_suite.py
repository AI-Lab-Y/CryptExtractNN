"""Run public-query recovery with independent, durable per-stage results.

Target generation and posthoc evaluation live here, outside all recoverers.
No failed recovery is filled in from hidden parameters.
"""
import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback
import uuid
try:
    import fcntl
except ImportError:  # Windows: keep an OS-owned lock; never delete others' locks.
    fcntl = None
    import msvcrt
import numpy as np
from scipy.optimize import linear_sum_assignment
from configuration import (Architecture, load_configuration, validate_configuration,
                           configuration_hash, target_configuration,
                           ffn_configuration, expanded_stages)
from generate_network import generate_target, posthoc_target_checks, atomic_json
from model import RawOracle, forward, head_update, unit_update
from radial import RadialOracle
from ffn import recover_ffn
from attention import recover_attention, AttentionRecoveryError
from order import recover_order, ordering_dimensions


def jsonable(value):
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return {'nonfinite_float': str(value)}
    return value


def write_json(path, value):
    atomic_json(path, jsonable(value))


def relative(observed, expected):
    return float(np.linalg.norm(observed-expected)/max(np.linalg.norm(expected), 1e-30))


def evaluate_components(recovered, true, fn, d, rng):
    X = rng.normal(size=(d, 7))
    rc, tr = [fn(X, v) for v in recovered], [fn(X, v) for v in true]
    cost = np.array([[relative(a, b) for b in tr] for a in rc])
    rows, cols = linear_sum_assignment(cost)
    return {'access_policy': 'posthoc matching only; not used by recovery or ordering',
            'evaluation_only_assignment': cols.tolist(),
            'function_relative_errors': cost[rows, cols].tolist(),
            'sum_relative_error': relative(sum(rc), sum(tr))}


class StageBudgetExceeded(RuntimeError):
    pass


class RunInterrupted(KeyboardInterrupt):
    """A caught Ctrl+C whose partial report has already been saved."""
    def __init__(self, report):
        super().__init__('Recovery interrupted; partial report and observations saved')
        self.report = report


def archive_previous_invocation(case_dir, previous_dir):
    """Keep earlier costs and partial stage records before replacing live files."""
    if previous_dir is None or not (previous_dir/'report.json').exists():
        return None
    previous = json.loads((previous_dir/'report.json').read_text())
    identifier = previous.get('invocation_id') or ('legacy_'+hashlib.sha256(
        (previous_dir/'report.json').read_bytes()).hexdigest()[:16])
    destination = case_dir/'invocations'/identifier
    destination.mkdir(parents=True, exist_ok=True)
    # Never rewrite a historical snapshot on repeated resume.
    if not (destination/'report.json').exists():
        if previous.get('status') == 'running':
            previous['previous_status'] = 'running'
            previous['status'] = 'incomplete_interrupted_external'
            previous['query_count_quality'] = 'lower bound from last durable progress; process ended without final accounting'
        write_json(destination/'report.json', previous)
        for filename in ('configuration.json', 'ffn.json', 'attention.json', 'order.json', 'heldout.json'):
            source = previous_dir/filename
            if source.exists():
                write_json(destination/filename, json.loads(source.read_text()))
    return str(destination)


class BudgetedOracle:
    """Raw-only adapter: count individual inputs even when submitted in batches."""
    def __init__(self, raw, resources):
        self.raw, self.resources = raw, resources
        self.stage = None
        self.started = self.last_progress = time.monotonic()
        self.start_counts = self.counts()
        self.progress = None

    def counts(self):
        return {'float64': int(self.raw.calls), 'mp80': int(self.raw.mp_calls)}

    def begin(self, stage, progress):
        self.stage, self.progress = stage, progress
        self.started = self.last_progress = time.monotonic()
        self.start_counts = self.counts()

    def stage_counts(self):
        return {k: self.counts()[k]-self.start_counts[k] for k in self.start_counts}

    def check(self, incoming=0, emit_progress=True):
        elapsed = time.monotonic()-self.started
        counts = self.stage_counts()
        if elapsed > self.resources['stage_timeout_seconds']:
            raise StageBudgetExceeded(f'{self.stage}: wall-clock budget exhausted')
        if sum(counts.values())+incoming > self.resources['stage_raw_query_budget']:
            raise StageBudgetExceeded(f'{self.stage}: raw-query budget exhausted before next batch')
        if emit_progress and self.progress is not None and time.monotonic()-self.last_progress >= self.resources['progress_interval_seconds']:
            self.last_progress = time.monotonic()
            self.progress({'kind': 'raw_query_progress', 'elapsed_seconds': elapsed, 'raw_query_counts': counts})

    def __call__(self, X):
        self.check(1)
        return self.raw(X)

    def query_mp(self, X):
        self.check(1)
        return self.raw.query_mp(X)

    def query_batch(self, X):
        self.check(len(X))
        return self.raw.query_batch(X)

    def query_mp_batch(self, X):
        self.check(len(X))
        return self.raw.query_mp_batch(X)


class BudgetedQuadOracle(BudgetedOracle):
    """Budget fused binary128 observations by their actual raw-map queries."""
    def counts(self):
        return {'float64': 0, 'mp80': 0, 'binary128': int(self.raw.calls)}

    def g0(self, X):
        self.check(len(self.raw.eta))
        return self.raw.g0(X)

    def g0_batch(self, X):
        self.check(len(X)*len(self.raw.eta))
        return self.raw.g0_batch(X)

    def g1(self, X):
        self.check(len(self.raw.eta))
        return self.raw.g1(X)

    def cubic_batch(self, anchor, directions, tau):
        self.check(4*len(directions)*len(self.raw.eta))
        return self.raw.cubic_batch(anchor, directions, tau)

    def cubic_eight_batch(self, anchor, directions, tau):
        self.check(8*len(directions)*len(self.raw.eta))
        return self.raw.cubic_eight_batch(anchor, directions, tau)

    def jacobian_batch(self, anchor_coordinate, n, lags, step, derivative):
        samples = (self.raw.d-1)*len(lags)*(4 if derivative == 'richardson' else 2)
        self.check(samples*len(self.raw.eta))
        return self.raw.jacobian_batch(anchor_coordinate, n, lags, step, derivative)


@contextmanager
def wall_clock_budget(seconds):
    """Signal guard where available; otherwise query/progress checks are used."""
    if not hasattr(signal, 'SIGALRM') or not hasattr(signal, 'setitimer'):
        yield
        return
    def expired(signum, frame):
        raise StageBudgetExceeded('stage wall-clock budget exhausted')
    old_handler = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


def lock_case(stream):
    if fcntl is not None:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    else:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(' ')
            stream.flush()
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)


def unlock_case(stream):
    if fcntl is not None:
        fcntl.flock(stream, fcntl.LOCK_UN)
    else:
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def case_configuration(config, architecture):
    """A case does not change when other seeds/architectures are selected."""
    result = {k: deepcopy(v) for k, v in config.items() if k not in ('seeds', 'architectures')}
    result['architecture'] = architecture.to_dict()
    return result


def compatible_saved_case(parent, config, architecture):
    """Read historical suite-hash paths without renaming or rewriting them."""
    wanted = configuration_hash(case_configuration(config, architecture))
    for config_file in sorted(parent.glob('*/configuration.json')):
        try:
            previous = json.loads(config_file.read_text())
            matching_architectures = [a for a in previous.get('architectures', []) if a.get('name') == architecture.name]
            if matching_architectures != [architecture.to_dict()]:
                continue
            if configuration_hash(case_configuration(previous, architecture)) == wanted and (config_file.parent/'report.json').exists():
                return config_file.parent
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None


def stage_success(diagnostics):
    return diagnostics.get('status') in ('ok', 'success', 'completed')


def restore_components(path):
    return [{k: np.asarray(v, dtype=np.float64) for k, v in item.items()}
            for item in json.loads(Path(path).read_text())]


def source_hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(__file__).parent.iterdir())
            if p.is_file() and p.suffix in ('.py', '.cpp')}


def estimate_order_resources(a, options):
    H, m = a.total_heads, a.total_units
    rows, columns = ordering_dimensions(H, m, a.d_model, options['n_sequences'])
    width = min(rows, columns)
    return {'matrix_shape': [rows, columns], 'matrix_bytes': 8*rows*columns,
            'conservative_dense_working_bytes': 8*(4*rows*columns + rows*width + width*columns),
            'mixed_pair_count': H*m,
            'enough_rows_for_mixed_pairs_necessary_count': rows >= H*m,
            'note': 'Singleton subtraction eliminates FFN-FFN columns; reverse mixed precedence is substituted exactly. Estimate is a guard, not a recovery guarantee.'}


def decoder_preflight(a):
    D3, D4 = math.comb(a.ffn_k+2, 3), math.comb(a.ffn_k+3, 4)
    target_v3, target_w4 = 2*a.total_units+a.ffn_k, 2*a.total_units+1
    w4_lower_bound = max(0, D4-a.ffn_k*(D3-target_v3))
    return {'legal_target_architecture': True,
            'ffn_k_range_supported': 3 <= a.ffn_k <= a.d_model-2,
            'D3': D3, 'D4': D4, 'target_V3': target_v3, 'target_W4': target_w4,
            'V3_target_le_ambient_dimension': target_v3 <= D3,
            'W4_nullity_lower_bound_if_target_V3_reached': w4_lower_bound,
            'W4_target_allowed_by_dimension_bound': w4_lower_bound <= target_w4,
            'attention_completion_necessary_dimension': a.d_head**2 <= a.d_model*(a.d_model+1)//2,
            'attention_dimension_supported': (a.d_model >= 3 and a.total_heads <= a.d_model
                                              and a.d_head**2 <= a.d_model*(a.d_model+1)//2),
            'note': 'These are applicability checks on a specific decoder, not restrictions on legal network generation or sufficient recovery guarantees.'}


def run_one(config, architecture, seed, output, resume=False, skip_existing=False, generate_only=False, targets_dir=None):
    a = Architecture(**architecture).validate()
    target_spec = target_configuration(config, a, seed)
    target_id = configuration_hash(target_spec)
    target_dir = Path(targets_dir)/a.name/f'seed_{seed}' if targets_dir is not None else output/'targets'/a.name/f'seed_{seed}'/target_id[:12]
    layers, R, metadata = generate_target(config, a, seed, target_dir)
    config_id = configuration_hash(case_configuration(config, a))
    case_parent = output/'cases'/a.name/f'seed_{seed}'/config['precision']
    case_dir = case_parent/config_id[:12]
    previous_dir = case_dir if (case_dir/'report.json').exists() else compatible_saved_case(case_parent, config, a)
    case_dir.mkdir(parents=True, exist_ok=True)
    if skip_existing and previous_dir is not None:
        report = json.loads((previous_dir/'report.json').read_text())
        saved_status = str(report.get('status', ''))
        retry_incomplete = resume and (saved_status.startswith('incomplete') or 'interrupt' in saved_status)
        if saved_status != 'running' and not retry_incomplete and (saved_status != 'generated_only' or generate_only):
            print(f'SKIP {a.name} seed={seed}: existing {report.get("status")}', flush=True)
            return report
    lock_file = (case_dir/'case.lock').open('a+')
    try:
        lock_case(lock_file)
    except (BlockingIOError, PermissionError, OSError):
        lock_file.close()
        return {'architecture': a.to_dict(), 'target_seed': seed, 'precision': config['precision'],
                'status': 'incomplete_case_locked', 'case_directory': str(case_dir),
                'reason': 'Another invocation is writing this exact case; no result files were changed.'}
    try:
        return _run_locked(config, a, seed, layers, R, metadata, target_dir, case_dir, resume, generate_only, previous_dir)
    finally:
        unlock_case(lock_file)
        lock_file.close()


def _run_locked(config, a, seed, layers, R, metadata, target_dir, case_dir, resume, generate_only, previous_dir=None):
    started = time.monotonic()
    precision = config['precision']
    previous_snapshot = archive_previous_invocation(case_dir, previous_dir)
    invocation_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:12]
    report = {'schema_version': 2, 'invocation_id': invocation_id,
              'previous_invocation_snapshot': previous_snapshot,
              'architecture': a.to_dict(), 'target_seed': seed,
              'precision': precision, 'configuration_sha256': configuration_hash(config),
              'case_configuration_sha256': configuration_hash(case_configuration(config, a)),
              'target_configuration_sha256': metadata['target_configuration_sha256'],
              'weights_sha256': metadata['weights_sha256'], 'target_directory': str(target_dir),
              'case_directory': str(case_dir), 'source_hashes_at_start': source_hashes(),
              'stage_sources': {'ffn': 'RawOracle -> RadialOracle G0 only',
                                'attention': 'RawOracle -> RadialOracle G0 only',
                                'order': 'RawOracle -> RadialOracle G1 and recovered components only',
                                'heldout': 'raw target map versus recovered network on fresh inputs'},
              'arithmetic_policy': ('exactly lifted float64 target coefficients; IEEE binary128 raw forward, radial extrapolation, FFN sphere/cubic and Attention sphere/Jacobian; observations then rounded to float64 for interpolation, SVD/eig and remaining decoder. This is mixed precision, NOT an end-to-end binary128 solver'
                                    if precision == 'binary128_mixed' else
                                    'float64 target coefficients in all modes; mp80 uses high-precision raw/radial queries and FFN differencing, followed by float64 recovery linear algebra'),
              'resources': deepcopy(config['resources']), 'stages': {}, 'first_failure': None,
              'decoder_preflight': decoder_preflight(a),
              'wall_clock_guard': 'SIGALRM plus query/progress checks' if hasattr(signal, 'SIGALRM') else 'query/progress checks; single BLAS calls cannot be preempted on this platform',
              'status': 'running'}
    report['query_accounting'] = {
        'raw_query_counts': 'Sum of the selected stage records; reused terminal stages retain their original cost. This is not cumulative cost across retries.',
        'raw_query_counts_this_invocation': 'Raw oracle counters in this invocation only; cached observations and reused stages issue no new queries.',
        'history': 'Earlier invocation reports and stage costs are preserved under invocations/. Interrupted external processes provide lower bounds, not exact totals.',
    }
    if resume and previous_dir is not None and (previous_dir/'report.json').exists():
        previous_report = json.loads((previous_dir/'report.json').read_text())
        report['resume_source_directory'] = str(previous_dir)
        report['resume_source_hashes'] = previous_report.get('source_hashes_at_start', {})
    write_json(case_dir/'configuration.json', config)
    write_json(case_dir/'report.json', report)
    print(f'START {a.name} seed={seed} precision={precision} weights={metadata["weights_sha256"][:12]}', flush=True)
    if generate_only:
        report.update(status='generated_only', elapsed_seconds=time.monotonic()-started,
                      posthoc_target_checks=posthoc_target_checks(layers, R, a))
        write_json(case_dir/'report.json', report)
        return report
    if precision == 'binary128_mixed':
        from quad_backend import QuadOracle
        raw = QuadOracle(layers, R, config['generation']['eps_norm'],
                         rope_angles=metadata['rope_angles'], eta=config['radial']['eta'])
        oracle = BudgetedQuadOracle(raw, config['resources'])
        radial = oracle
        g0, g1 = oracle.g0, oracle.g1
        report['binary128_backend'] = raw.precision
        report['stage_sources']['ffn'] = 'binary128 sphere -> raw F at eta nodes -> G0 -> binary128 cubic; float64 decoder'
        report['stage_sources']['attention'] = 'binary128 sphere -> raw F at eta nodes -> G0 -> binary128 Jacobian; float64 decoder'
    else:
        raw = RawOracle(layers, R, config['generation']['eps_norm'], rope_angles=metadata['rope_angles'])
        oracle = BudgetedOracle(raw, config['resources'])
        radial = RadialOracle(oracle, oracle.query_mp, eta=config['radial']['eta'], dps=config['radial']['mp_dps'])
        g0 = radial.g0 if precision == 'float64' else lambda X: np.array(radial.g0_mp(X), dtype=np.float64)
        g1 = radial.g1 if precision == 'float64' else radial.g1_high_precision
    zero_counts = {key: 0 for key in oracle.counts()}
    stages = expanded_stages(config['stages'])
    units, heads, recovered = [], [], None

    def update_accounting():
        report['raw_query_counts'] = {key: sum(r.get('raw_query_counts', {}).get(key, 0)
            for r in report['stages'].values()) for key in oracle.counts()}
        report['raw_query_counts_this_invocation'] = oracle.counts()
        report['elapsed_seconds'] = time.monotonic()-started
        report['elapsed_seconds_this_invocation'] = report['elapsed_seconds']
        report['selected_stage_elapsed_seconds'] = sum(r.get('elapsed_seconds', 0.)
            for r in report['stages'].values())

    def execute(stage, action, components_kind=None):
        stage_file = case_dir/f'{stage}.json'
        component_file = case_dir/f'{stage}_components.json'
        saved_stage_file = stage_file if stage_file.exists() else (previous_dir/f'{stage}.json' if previous_dir else stage_file)
        saved_component_file = component_file if component_file.exists() else (previous_dir/f'{stage}_components.json' if previous_dir else component_file)
        if resume and saved_stage_file.exists():
            prior = json.loads(saved_stage_file.read_text())
            if prior.get('status') in ('success', 'failed', 'unexpected_exception', 'diagnostic_complete'):
                if prior['status'] != 'success' or components_kind is None or saved_component_file.exists():
                    prior['reused_saved_stage'] = True
                    prior['saved_stage_source'] = str(saved_stage_file)
                    report['stages'][stage] = prior
                    components = restore_components(saved_component_file) if components_kind and prior['status'] == 'success' else None
                    if saved_stage_file.parent != case_dir:
                        write_json(stage_file, prior)
                        if components is not None:
                            write_json(component_file, components)
                    print(f'RESUME {a.name} seed={seed} {stage}={prior["status"]}', flush=True)
                    return components, prior
        record = {'stage': stage, 'invocation_id': invocation_id, 'status': 'running', 'elapsed_seconds': 0.0,
                  'raw_query_counts': dict(zero_counts), 'diagnostics': {}}
        progress_event_count = 0
        stage_started = time.monotonic()

        def progress(event):
            nonlocal progress_event_count
            record['elapsed_seconds'] = time.monotonic()-stage_started
            record['raw_query_counts'] = oracle.stage_counts()
            record['latest_progress'] = jsonable(event)
            # Preserve completed spectra if the next numerical stage is interrupted.
            if isinstance(event, dict) and 'diagnostics' in event:
                record['diagnostics'] = event['diagnostics']
            progress_event_count += 1
            with (case_dir/f'{stage}_progress.jsonl').open('a') as stream:
                stream.write(json.dumps(jsonable(event), ensure_ascii=False)+'\n')
            write_json(stage_file, record)
            report['stages'][stage] = record
            update_accounting()
            write_json(case_dir/'report.json', report)
            print(f'PROGRESS {a.name} seed={seed} {stage}: {event.get("kind", event.get("stage", "checkpoint"))} raw={record["raw_query_counts"]} seconds={record["elapsed_seconds"]:.1f}', flush=True)
            oracle.check(emit_progress=False)

        oracle.begin(stage, progress)
        write_json(stage_file, record)
        components = None
        interrupted = False
        try:
            with wall_clock_budget(config['resources']['stage_timeout_seconds']):
                components, diagnostics = action(progress)
            record['diagnostics'] = diagnostics
            diag_status = str(diagnostics.get('status', ''))
            if diag_status.startswith('incomplete') or diag_status == 'cancelled' or diagnostics.get('failure_classification') == 'resource budget exhausted':
                record['status'] = 'incomplete_resource_budget'
            elif diag_status == 'diagnostic_complete':
                record['status'] = 'diagnostic_complete'
            else:
                record['status'] = 'success' if stage_success(diagnostics) else 'failed'
            if components_kind and record['status'] == 'success':
                write_json(component_file, components)
        except AttentionRecoveryError as exc:
            record.update(status='failed', diagnostics=exc.diagnostics, error=str(exc))
        except StageBudgetExceeded as exc:
            record.update(status='incomplete_resource_budget', reason=str(exc),
                          failure_classification='resource limit; no mathematical recovery conclusion')
        except MemoryError as exc:
            record.update(status='incomplete_resource_budget', reason='MemoryError: '+str(exc),
                          failure_classification='resource limit; no mathematical recovery conclusion')
        except KeyboardInterrupt:
            interrupted = True
            record.update(status='incomplete_interrupted', reason='KeyboardInterrupt',
                          query_count_quality='Raw counters captured at interruption; an in-flight native batch may not yet have updated its counter',
                          failure_classification='interrupted; no mathematical recovery conclusion')
        except Exception as exc:
            record.update(status='unexpected_exception', error=str(exc), traceback=traceback.format_exc())
        record['elapsed_seconds'] = time.monotonic()-stage_started
        record['raw_query_counts'] = oracle.stage_counts()
        record['progress_event_count'] = progress_event_count
        write_json(stage_file, record)
        report['stages'][stage] = record
        update_accounting()
        if interrupted:
            report['status'] = 'incomplete_interrupted'
            report['query_count_quality'] = record['query_count_quality']
            report['source_hashes_at_end'] = source_hashes()
            report['source_files_changed_during_case'] = report['source_hashes_at_start'] != report['source_hashes_at_end']
        write_json(case_dir/'report.json', report)
        print(f'STAGE {a.name} seed={seed} {stage}={record["status"]} raw={record["raw_query_counts"]} seconds={record["elapsed_seconds"]:.2f}', flush=True)
        if interrupted:
            raise RunInterrupted(report)
        return components, record

    if 'ffn' in stages:
        fcfg = ffn_configuration(config, a)
        fcfg.update(max_runtime_seconds=config['resources']['stage_timeout_seconds'],
                    max_g0_queries=config['resources']['stage_raw_query_budget']//len(config['radial']['eta']))
        acquisition = {
            'observation_implementation_version': 2,
            'weights_sha256': metadata['weights_sha256'],
            'precision': precision,
            'raw_backend_hashes': {name: report['source_hashes_at_start'][name]
                                  for name in ('quad_backend.py', 'quad_backend.cpp', 'model.py', 'radial.py')},
            'radial': config['radial'],
            'ffn_observation': {name: fcfg.get(name) for name in (
                'tau', 'anchor_sampling', 'num_directions', 'num_anchors',
                'cubic_estimator', 'cubic_fit_radius', 'cubic_fit_degree', 'cubic_fit_nodes')},
            'probe_seed': config['probe_seeds']['ffn'],
        }
        fcfg.update(checkpoint_directory=str(case_dir/'ffn_checkpoints'),
                    observation_protocol_sha256=configuration_hash(acquisition))
        write_json(case_dir/'observation_protocol.json', acquisition)
        if precision == 'float64':
            fcfg['g0_batch'] = radial.g0_batch
        elif precision == 'binary128_mixed':
            cubic = oracle.cubic_eight_batch if fcfg.get('cubic_estimator') == 'eight_point' else oracle.cubic_batch
            fcfg.update(g0_batch=oracle.g0_batch, cubic_batch=cubic)
        else:
            fcfg.update(g0_mp=radial.g0_mp, mp_dps=80)
        def ffn_action(progress):
            return recover_ffn(g0, a.d_model, a.total_units, seed=config['probe_seeds']['ffn'],
                               k=a.ffn_k, config={**fcfg, 'progress_callback': progress})
        units, record = execute('ffn', ffn_action, 'units')
        units = units or []
    if 'attention' in stages:
        def attention_action(progress):
            if (a.total_heads > a.d_model or a.d_model < 3
                    or a.d_head**2 > a.d_model*(a.d_model+1)//2):
                return [], {'status': 'failed', 'stage': 'public dimension applicability',
                            'failure_classification': 'structural applicability obstruction',
                            'failure': 'Section 5 decoder requires d>=3, H_total<=d and d_head^2<=d(d+1)/2 for full-rank symmetric completion; this target remains a valid generated network',
                            'd': a.d_model, 'H_total': a.total_heads}
            return recover_attention(g0, a.d_model, a.total_heads, a.d_head, R,
                                     seed=config['probe_seeds']['attention'],
                                     g0_batch=radial.g0_batch if precision in ('float64', 'binary128_mixed') else None,
                                     jacobian_batch=oracle.jacobian_batch if precision == 'binary128_mixed' else None,
                                     progress=progress, **config['attention'])
        heads, record = execute('attention', attention_action, 'heads')
        heads = heads or []
    if 'order' in stages:
        options = deepcopy(config['order'])
        if options.get('n_sequences') is None:
            columns = a.total_heads*(a.total_heads-1)+a.total_heads*a.total_units
            options['n_sequences'] = max(30, 2*math.ceil(columns/(2*a.d_model)))
        estimate = estimate_order_resources(a, options)
        if not heads or not units:
            record = {'stage': 'order', 'status': 'not_run_prerequisite',
                      'reason': 'Requires successfully recovered heads and FFN units; no true components substituted',
                      'resource_estimate': estimate, 'raw_query_counts': dict(zero_counts), 'elapsed_seconds': 0.0}
            report['stages']['order'] = record
            write_json(case_dir/'order.json', record)
        elif estimate['conservative_dense_working_bytes'] > config['resources']['max_dense_bytes']:
            record = {'stage': 'order', 'status': 'incomplete_resource_budget',
                      'reason': 'Dense ordering system exceeds configured memory guard; solver not started',
                      'resource_estimate': estimate, 'raw_query_counts': dict(zero_counts), 'elapsed_seconds': 0.0,
                      'failure_classification': 'resource limit; no mathematical recovery conclusion'}
            report['stages']['order'] = record
            write_json(case_dir/'order.json', record)
        else:
            recovered, record = execute('order', lambda progress: recover_order(
                g1, heads, units, a.d_model, R, [a.heads]*a.layers, [a.d_ff]*a.layers,
                seed=config['probe_seeds']['order'], progress_callback=progress, **options))
            record['resource_estimate'] = estimate
            if recovered:
                write_json(case_dir/'recovered_network.json', recovered)
            elif record.get('reused_saved_stage') and record['status'] == 'success':
                saved_network_file = case_dir/'recovered_network.json'
                if not saved_network_file.exists() and previous_dir is not None:
                    saved_network_file = previous_dir/'recovered_network.json'
                saved = json.loads(saved_network_file.read_text())
                recovered = [{'heads': [{k: np.asarray(v) for k,v in h.items()} for h in l['heads']],
                              'units': [{k: np.asarray(v) for k,v in u.items()} for u in l['units']]} for l in saved]
                write_json(case_dir/'recovered_network.json', recovered)
            write_json(case_dir/'order.json', record)
    if 'heldout' in stages:
        if not recovered:
            record = {'stage': 'heldout', 'status': 'not_run_prerequisite',
                      'reason': 'Requires a recovered, ordered network; no true components substituted',
                      'raw_query_counts': dict(zero_counts), 'elapsed_seconds': 0.0}
            report['stages']['heldout'] = record
            write_json(case_dir/'heldout.json', record)
        else:
            def heldout_action(progress):
                rng = np.random.default_rng(config['probe_seeds']['evaluation'])
                evaluation, errors = config['evaluation'], []
                for j in range(evaluation['n_sequences']):
                    n = evaluation['lengths'][j % len(evaluation['lengths'])]
                    scale = evaluation['input_scales'][j % len(evaluation['input_scales'])]
                    X = scale*rng.normal(size=(a.d_model, n))
                    target = oracle(X)
                    prediction = forward(X, recovered, R, config['generation']['eps_norm'])
                    errors.append({'n': n, 'scale': scale, 'relative_error': relative(prediction, target),
                                   'max_absolute_error': float(np.max(np.abs(prediction-target))),
                                   'residual_update_relative_error': relative(prediction-X, target-X)})
                maximum = max(e['relative_error'] for e in errors)
                return None, {'status': 'success' if maximum < evaluation['max_relative_error_goal'] else 'failed',
                              'heldout_errors': errors, 'max_relative_error': maximum,
                              'max_residual_update_relative_error': max(e['residual_update_relative_error'] for e in errors),
                              'max_relative_error_goal': evaluation['max_relative_error_goal'],
                              'meets_predeclared_error_goal': maximum < evaluation['max_relative_error_goal']}
            execute('heldout', heldout_action)
    # Hidden-target checks run only after all selected recovery stages are finished.
    rng = np.random.default_rng(config['probe_seeds']['evaluation']+1)
    evaluation = {'target_checks': posthoc_target_checks(layers, R, a)}
    if units:
        evaluation['ffn'] = evaluate_components(units, [u for l in layers for u in l['units']], unit_update, a.d_model, rng)
    if heads:
        evaluation['attention'] = evaluate_components(heads, [h for l in layers for h in l['heads']],
                                                       lambda X,h: head_update(X,h,R), a.d_model, rng)
    write_json(case_dir/'posthoc_evaluation.json', evaluation)
    report['posthoc_evaluation_file'] = str(case_dir/'posthoc_evaluation.json')
    for stage in stages:
        record = report['stages'][stage]
        if report['first_failure'] is None and record['status'] in ('failed', 'unexpected_exception'):
            report['first_failure'] = {'stage': stage, 'status': record['status'],
                                       'reason': record.get('error', record.get('diagnostics', {}).get('failure', record.get('diagnostics', {}).get('first_failure')))}
    statuses = [r['status'] for r in report['stages'].values()]
    if all(s == 'success' for s in statuses):
        report['status'] = 'success' if 'heldout' in stages else 'selected_stages_completed'
    elif any(s == 'unexpected_exception' for s in statuses):
        report['status'] = 'unexpected_exception'
    elif any(s.startswith('incomplete') for s in statuses):
        report['status'] = 'incomplete_resource_budget'
    elif 'diagnostic_complete' in statuses and not any(s == 'failed' for s in statuses):
        report['status'] = 'diagnostic_only'
    else:
        report['status'] = 'failed_observed_recovery_condition'
    update_accounting()
    report['source_hashes_at_end'] = source_hashes()
    report['source_files_changed_during_case'] = report['source_hashes_at_start'] != report['source_hashes_at_end']
    write_json(case_dir/'report.json', report)
    print(f'END {a.name} seed={seed} status={report["status"]} raw={report["raw_query_counts"]} seconds={report["elapsed_seconds"]:.2f}', flush=True)
    return report


def parse_list(values, transform=str):
    return [transform(v) for item in values for v in item.split(',') if v]


def main(force_generate_only=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--architectures', nargs='+')
    for flag in ('layers', 'd-model', 'heads', 'd-head', 'd-ff'):
        parser.add_argument('--'+flag, type=int)
    parser.add_argument('--ffn-k', type=int)
    parser.add_argument('--seeds', nargs='+')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1]/'results')
    parser.add_argument('--targets-dir', type=Path, default=Path(__file__).resolve().parents[1]/'generated')
    parser.add_argument('--precision', choices=['float64', 'mp80', 'binary128_mixed'])
    parser.add_argument('--stages', nargs='+')
    parser.add_argument('--generate-only', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Reuse terminal stages, retry interrupted/resource-limited stages')
    parser.add_argument('--skip-existing', action='store_true', help='Skip any case that already has report.json')
    parser.add_argument('--stage-timeout', type=float)
    parser.add_argument('--raw-query-budget', type=int)
    parser.add_argument('--max-dense-mib', type=float)
    args = parser.parse_args()
    config = load_configuration(args.config)
    if args.architectures:
        requested = parse_list(args.architectures)
        known = {a['name'] for a in config['architectures']}
        if not set(requested) <= known:
            parser.error(f'Unknown architectures: {set(requested)-known}')
        config['architectures'] = [a for a in config['architectures'] if a['name'] in requested]
    overrides = {key: getattr(args, key) for key in ('layers', 'd_model', 'heads', 'd_head', 'd_ff') if getattr(args, key) is not None}
    if overrides:
        if len(config['architectures']) > 1 and args.architectures:
            parser.error('Dimension overrides require a single selected architecture')
        a = dict(config['architectures'][0])
        a.update(overrides)
        a['name'] = f'L{a["layers"]}_d{a["d_model"]}_h{a["heads"]}_r{a["d_head"]}_ff{a["d_ff"]}'
        if args.ffn_k is None and not 3 <= a['ffn_k'] <= a['d_model']-2:
            a['ffn_k'] = max(1, min(a['d_model']-2, max(3, a['ffn_k'])))
        config['architectures'] = [a]
    if args.ffn_k is not None:
        for a in config['architectures']:
            a['ffn_k'] = args.ffn_k
    if args.seeds:
        config['seeds'] = parse_list(args.seeds, int)
    if args.precision:
        config['precision'] = args.precision
    if args.stages:
        config['stages'] = parse_list(args.stages)
    if args.stage_timeout is not None:
        config['resources']['stage_timeout_seconds'] = args.stage_timeout
    if args.raw_query_budget is not None:
        config['resources']['stage_raw_query_budget'] = args.raw_query_budget
    if args.max_dense_mib is not None:
        config['resources']['max_dense_bytes'] = int(args.max_dense_mib*1024**2)
    config = validate_configuration(config)
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+str(os.getpid())+'_'+uuid.uuid4().hex[:8]
    run_dir = output/'runs'/run_id
    run_dir.mkdir(parents=True)
    write_json(run_dir/'configuration.json', config)
    summary = {'run_id': run_id, 'configuration_sha256': configuration_hash(config),
               'precision': config['precision'], 'results': [], 'status': 'running'}
    for architecture in config['architectures']:
        for seed in config['seeds']:
            try:
                report = run_one(config, architecture, seed, output, args.resume, args.skip_existing,
                                 args.generate_only or force_generate_only, args.targets_dir.expanduser().resolve())
            except RunInterrupted as exc:
                summary['results'].append(exc.report)
                summary['status'] = 'incomplete_interrupted'
                write_json(run_dir/'summary.json', summary)
                print(f'INTERRUPTED {run_dir/"summary.json"}', flush=True)
                raise SystemExit(130)
            except Exception as exc:
                report = {'architecture': architecture, 'target_seed': seed, 'precision': config['precision'],
                          'status': 'unexpected_exception', 'error': str(exc), 'traceback': traceback.format_exc()}
                print(report['traceback'], flush=True)
                write_json(run_dir/f'error_{architecture["name"]}_seed_{seed}.json', report)
            summary['results'].append(report)
            write_json(run_dir/'summary.json', summary)
    summary['status'] = 'all_selected_cases_recorded'
    write_json(run_dir/'summary.json', summary)
    print(f'SUMMARY {run_dir/"summary.json"}', flush=True)


if __name__ == '__main__':
    main()
