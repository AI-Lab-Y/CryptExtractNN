"""Bounded independent checks of portable precision and observation resume.

No complete recovery success is claimed by these runtime checks. The raw
precision comparison uses an actual generated target through raw F -> G0.
The resume fixture supplies zero cubic observations deliberately; its decoder
must fail V3, while acquisition counts and cache integrity can still be tested.
"""
import argparse
from contextlib import redirect_stdout
from copy import deepcopy
import io
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('QUAD_THREADS', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

import numpy as np
from ffn import _Probes, recover_ffn
from configuration import Architecture, DEFAULT_CONFIG, validate_configuration
from generate_network import generate_arrays, arrays_to_layers, weight_hash
from model import RawOracle
from radial import RadialOracle


def precision_check():
    from quad_backend import QuadOracle
    a = Architecture('runtime_fixture', 2, 12, 3, 4, 16, 8)
    generation = {'distribution': 'fan_in_normal', 'scale': .3,
                  'dtype': 'float64', 'eps_norm': .001, 'rope_base': 10000.}
    arrays, _ = generate_arrays(a, 74021, generation)
    layers = arrays_to_layers(arrays, a)
    eta = [1024, 2048, 4096, 8192, 16384, 32768]
    raw = RawOracle(layers, arrays['R'], .001, rope_angles=arrays['rope_angles'])
    radial = RadialOracle(raw, raw.query_mp, eta=eta, dps=80)
    native = QuadOracle(layers, arrays['R'], .001,
                        rope_angles=arrays['rope_angles'], eta=eta)
    rng = np.random.default_rng(430250)
    anchor = np.zeros(a.d_model)
    anchor[a.ffn_k:] = rng.normal(size=a.d_model-a.ffn_k)
    anchor *= np.sqrt(a.d_model)/np.linalg.norm(anchor)
    directions = np.zeros((4, a.d_model))
    directions[:, :a.ffn_k] = rng.normal(size=(4, a.ffn_k))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    probes = _Probes(radial.g0, a.d_model, .001, g0_mp=radial.g0_mp,
                     mp_dps=80, cubic_points=8)
    started = time.perf_counter()
    portable = probes.cubics(anchor, directions)
    compiled = native.cubic_eight_batch(anchor, directions, .001)
    error = float(np.linalg.norm(portable-compiled)/np.linalg.norm(compiled))
    assert error < 1e-12, error
    assert raw.mp_calls == 192 and raw.calls == 0, {'mp80': raw.mp_calls, 'float64': raw.calls}
    assert probes.mp_calls == 32, probes.mp_calls
    assert native.calls == 192, native.calls
    return {'status': 'pass', 'scope': 'four raw-derived cubic directions, not full recovery',
            'weights_sha256': weight_hash(arrays), 'mp_decimal_digits': 80,
            'quad_significand_bits': native.precision['significand_bits'],
            'both_observation_outputs': 'float64 after complete high-precision difference',
            'relative_difference': error, 'mp80_raw_queries': raw.mp_calls,
            'binary128_raw_queries': native.calls,
            'elapsed_seconds': time.perf_counter()-started}


def checkpoint_check():
    d, m, k, nanchors, ndirections = 6, 1, 3, 4, 20
    queried_directions = []

    def fake_cubics(anchor, directions, tau):
        queried_directions.append(len(directions))
        return np.zeros((len(directions), d))

    def unavailable_value(_):
        raise AssertionError('V3 fixture must not reach completion queries')

    with tempfile.TemporaryDirectory(prefix='recovery_resume_fixture_') as tmp:
        cfg = {'tau': .001, 'anchor_sampling': 'sphere',
               'num_anchors': nanchors, 'num_directions': ndirections,
               'cubic_estimator': 'eight_point', 'cubic_batch': fake_cubics,
               'checkpoint_directory': tmp, 'observation_protocol_sha256': 'test-protocol-A',
               'query_batch_size': 256, 'diagnostic_stop_after': 'V3'}

        def interrupt_after_first_anchor(event):
            if event.get('event') == 'anchor_complete' and event.get('anchor') == 1:
                raise KeyboardInterrupt('intentional checkpoint fixture interruption')

        interrupted = False
        try:
            recover_ffn(unavailable_value, d, m, seed=101, k=k,
                        config={**cfg, 'progress_callback': interrupt_after_first_anchor})
        except KeyboardInterrupt:
            interrupted = True
        assert interrupted
        first = sum(queried_directions)
        assert first == ndirections, first
        saved_before_resume = sorted(p.name for p in Path(tmp).rglob('*.npz'))
        assert saved_before_resume, 'first completed anchor must already be durable'

        queried_directions.clear()
        _, resumed = recover_ffn(unavailable_value, d, m, seed=101, k=k, config=cfg)
        resumed_count = sum(queried_directions)
        assert resumed_count == (nanchors-1)*ndirections, resumed_count
        assert resumed['status'] == 'failed' and 'V3 dimension' in resumed['failure']

        queried_directions.clear()
        _, cached = recover_ffn(unavailable_value, d, m, seed=101, k=k, config=cfg)
        assert sum(queried_directions) == 0
        assert cached['status'] == 'failed' and 'V3 dimension' in cached['failure']

        queried_directions.clear()
        _, rejected = recover_ffn(unavailable_value, d, m, seed=101, k=k,
                                 config={**cfg, 'observation_protocol_sha256': 'different-target-protocol'})
        assert sum(queried_directions) == 0
        assert rejected['status'] == 'failed' and 'checkpoint' in rejected['failure']

        queried_directions.clear()
        _, rejected_seed = recover_ffn(unavailable_value, d, m, seed=102, k=k, config=cfg)
        assert sum(queried_directions) == 0
        assert rejected_seed['status'] == 'failed' and 'checkpoint' in rejected_seed['failure']
        return {'status': 'pass', 'scope': 'synthetic zero-cubic acquisition fixture; decoder failure expected',
                'first_run_directions': first, 'resumed_new_directions': resumed_count,
                'third_run_new_directions': 0, 'full_required_directions': nanchors*ndirections,
                'first_anchor_saved_before_interrupt': saved_before_resume,
                'stale_protocol_rejected_without_query': True,
                'different_query_seed_rejected_without_query': True,
                'raw_network_queries': 0,
                'resume_checkpoint_record': resumed['locals'][0].get('observation_checkpoint')}


def accounting_check():
    """Interrupt between completed queries and verify retry/reuse provenance."""
    import run_suite
    a = Architecture('accounting_fixture', 2, 8, 2, 4, 12, 3)
    config = deepcopy(DEFAULT_CONFIG)
    config.update(architectures=[a.to_dict()], seeds=[0], stages=['ffn'], precision='float64')
    config = validate_configuration(config)
    expected = len(config['radial']['eta'])
    original = run_suite.recover_ffn
    recovery_calls = []

    def one_query_then_interrupt(g0, d, m, **kwargs):
        recovery_calls.append('interrupted')
        g0(np.ones((d, 1)))
        raise KeyboardInterrupt('intentional accounting fixture interruption')

    def one_query_then_fail(g0, d, m, **kwargs):
        recovery_calls.append('failed')
        g0(np.ones((d, 1)))
        return [], {'status': 'failed', 'failure': 'intentional runtime fixture failure'}

    output_log = io.StringIO()
    with tempfile.TemporaryDirectory(prefix='recovery_accounting_fixture_') as tmp, redirect_stdout(output_log):
        try:
            run_suite.recover_ffn = one_query_then_interrupt
            try:
                run_suite.run_one(config, a.to_dict(), 0, Path(tmp))
            except run_suite.RunInterrupted as exc:
                first = exc.report
            else:
                raise AssertionError('run_one must propagate its saved interrupted report')
            assert first['status'] == first['stages']['ffn']['status'] == 'incomplete_interrupted'
            assert first['raw_query_counts_this_invocation']['float64'] == expected
            assert first['raw_query_counts']['float64'] == expected
            assert first['stages']['ffn']['raw_query_counts']['float64'] == expected
            case_dir = Path(first['case_directory'])
            assert json.loads((case_dir/'report.json').read_text())['status'] == 'incomplete_interrupted'
            assert json.loads((case_dir/'ffn.json').read_text())['raw_query_counts']['float64'] == expected

            run_suite.recover_ffn = one_query_then_fail
            second = run_suite.run_one(config, a.to_dict(), 0, Path(tmp), resume=True, skip_existing=True)
            assert second['status'] == 'failed_observed_recovery_condition'
            assert second['raw_query_counts_this_invocation']['float64'] == expected
            assert second['raw_query_counts']['float64'] == expected
            first_history = json.loads((Path(second['previous_invocation_snapshot'])/'report.json').read_text())
            assert first_history['invocation_id'] == first['invocation_id']
            assert first_history['status'] == 'incomplete_interrupted'
            assert first_history['raw_query_counts_this_invocation']['float64'] == expected

            third = run_suite.run_one(config, a.to_dict(), 0, Path(tmp), resume=True)
            assert third['raw_query_counts_this_invocation']['float64'] == 0
            assert third['raw_query_counts']['float64'] == expected
            assert third['stages']['ffn']['raw_query_counts']['float64'] == expected
            assert third['stages']['ffn']['elapsed_seconds'] == second['stages']['ffn']['elapsed_seconds']
            assert third['stages']['ffn']['reused_saved_stage'] is True
            assert recovery_calls == ['interrupted', 'failed'], recovery_calls
            history = [json.loads(p.read_text()) for p in (case_dir/'invocations').glob('*/report.json')]
            assert len(history) == 2
            assert sum(v['raw_query_counts_this_invocation']['float64'] for v in history) == 2*expected
            assert 'not cumulative' in third['query_accounting']['raw_query_counts']

            # A killed process cannot expose counters after its last durable write.
            # Its archived report must identify that uncertainty explicitly.
            external_dir = Path(tmp)/'external_process_fixture'
            external_dir.mkdir()
            stale = {'invocation_id': 'external_fixture', 'status': 'running',
                     'raw_query_counts_this_invocation': {'float64': 3, 'mp80': 0}}
            (external_dir/'report.json').write_text(json.dumps(stale))
            snapshot = Path(run_suite.archive_previous_invocation(external_dir, external_dir))
            archived_external = json.loads((snapshot/'report.json').read_text())
            assert archived_external['status'] == 'incomplete_interrupted_external'
            assert 'lower bound' in archived_external['query_count_quality']
            assert archived_external['raw_query_counts_this_invocation']['float64'] == 3
            stale['raw_query_counts_this_invocation']['float64'] = 99
            (external_dir/'report.json').write_text(json.dumps(stale))
            run_suite.archive_previous_invocation(external_dir, external_dir)
            assert json.loads((snapshot/'report.json').read_text()) == archived_external
            return {'status': 'pass', 'scope': 'artificial recovery interruption and terminal-stage reuse',
                    'invocation_new_raw_queries': [expected, expected, 0],
                    'selected_stage_raw_queries': [expected, expected, expected],
                    'preserved_history_invocations': len(history),
                    'preserved_history_raw_queries': 2*expected,
                    'preserved_reused_stage_seconds': True,
                    'caught_interrupt_has_terminal_incomplete_report': True,
                    'resume_with_skip_existing_retries_incomplete': True,
                    'external_interrupt_history_marked_lower_bound': True,
                    'historical_snapshot_immutable': True,
                    'query_accounting_explicitly_non_cumulative': True}
        finally:
            run_suite.recover_ffn = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', choices=['precision','checkpoint','accounting','all'], default='all')
    parser.add_argument('--output', type=Path, default=Path(__file__).with_suffix('.json'))
    args = parser.parse_args()
    source_files = ['ffn.py', 'run_suite.py', 'configuration.py', 'generate_network.py',
                    'model.py', 'radial.py', 'quad_backend.py', 'quad_backend.cpp']
    result = {'scope': 'runtime implementation checks, not full network recovery experiment',
              'validated_source_sha256': {name: hashlib.sha256((ROOT/'src'/name).read_bytes()).hexdigest()
                                          for name in source_files},
              'test_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if args.only in ('precision', 'all'): result['precision'] = precision_check()
    if args.only in ('checkpoint', 'all'): result['checkpoint'] = checkpoint_check()
    if args.only in ('accounting', 'all'): result['accounting'] = accounting_check()
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
