"""No-query integration checks for the packaged CLI and compiler cache.

The optional --native-build-race check requires the GCC binary128 backend.
All target and compiler artifacts are confined to a temporary directory.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))


def cli(arguments, expected=0):
    result = subprocess.run([sys.executable, str(ROOT/'toolkit.py'), *arguments],
                            capture_output=True, text=True, encoding='utf-8',
                            env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
    if result.returncode != expected:
        raise AssertionError({'arguments': arguments, 'returncode': result.returncode,
                              'stdout': result.stdout, 'stderr': result.stderr})
    return result


def hashes(folder):
    return sorted((json.loads(p.read_text())['target_configuration']['seed'],
                   json.loads(p.read_text())['weights_sha256'])
                  for p in folder.glob('targets/*/seed_*/*/target_metadata.json'))


def check(native_build_race=False):
    checks = {}
    with tempfile.TemporaryDirectory(prefix='recovery_release_integration_') as name:
        temporary = Path(name)
        dimensions = ['--layers', '2', '--d-model', '4', '--heads', '2',
                      '--d-head', '2', '--d-ff', '6', '--count', '3', '--seed-start', '11',
                      '--distribution', 'uniform', '--scale', '.125']
        first, replay = temporary/'first', temporary/'replay'
        cli(['generate', *dimensions, '--output', str(first)])
        config = json.loads((first/'resolved_config.json').read_text())
        assert config['seeds'] == [11, 12, 13]
        assert len(hashes(first)) == 3 and len({h for _,h in hashes(first)}) == 3
        rows = json.loads((first/'summary.json').read_text())
        assert rows['full_network_successes'] == 0
        assert rows['status_counts'] == {'generated_only': 3}
        cli(['generate', '--config', str(first/'resolved_config.json'), '--output', str(replay)])
        assert hashes(first) == hashes(replay)
        cli(['generate', *dimensions, '--output', str(first)])
        assert hashes(first) == hashes(replay)
        import numpy as np
        from configuration import Architecture
        from generate_network import generate_arrays, weight_hash
        for target in first.glob('targets/*/seed_*/*/target.npz'):
            meta = json.loads(target.with_name('target_metadata.json').read_text())
            arrays, _ = generate_arrays(Architecture(**config['architectures'][0]),
                                       meta['target_configuration']['seed'], config['generation'])
            assert weight_hash(arrays) == meta['weights_sha256']
            with np.load(target, allow_pickle=False) as saved:
                assert all(saved[k].dtype == np.float64 and np.array_equal(saved[k], arrays[k])
                           for k in saved.files)
                weights = [saved[k] for k in saved.files if k not in ('R','rope_angles')]
                assert all(np.all(a >= -.125) and np.all(a <= .125) for a in weights)
        checks.update(legal_inapplicable_target_generation=True,
                      three_float64_seeds_distinct=True, saved_configuration_exact_replay=True,
                      repeated_generation_reuses_exact_targets=True,
                      stored_arrays_match_direct_seeded_generator=True,
                      uniform_interval_verified=True)

        blocked = temporary/'one_head'
        cli(['run', '--layers', '2', '--d-model', '12', '--heads', '1', '--d-head', '12',
             '--d-ff', '16', '--count', '1', '--precision', 'mp80', '--output', str(blocked)], expected=3)
        summary = json.loads((blocked/'summary.json').read_text())
        assert summary['status_counts'] == {'not_run_dimension_preflight': 1}
        assert summary['rows'][0]['raw_queries'] == 0
        from run_suite import decoder_preflight
        one_head = Architecture('one_head', 2, 12, 1, 12, 16, 8)
        preflight = decoder_preflight(one_head)
        assert not preflight['attention_completion_necessary_dimension']
        assert not preflight['attention_dimension_supported']
        checks['one_head_completion_obstruction_rejected_before_queries'] = True
        checks['cli_and_runtime_preflight_agree'] = True

        if native_build_race:
            import quad_backend
            build = temporary/'concurrent_native_build'; build.mkdir()
            shutil.copy2(ROOT/'src/quad_backend.cpp', build/'quad_backend.cpp')
            old_here = quad_backend.HERE
            quad_backend.HERE = build
            try:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    built = list(pool.map(lambda _: quad_backend.build_library(), range(2)))
                assert built[0] == built[1] and built[0].is_file()
                native = ctypes.CDLL(str(built[0]))
                assert native.quad_mantissa_bits() == 113 and native.quad_precision_probe()
                assert not list(build.glob('*.tmp.so'))
                checks['concurrent_native_build_atomic_and_loadable'] = True
                checks['compiler_temporary_files_cleaned'] = True
            finally:
                quad_backend.HERE = old_here
    return {'status': 'passed', 'scope': 'release integration; no recovery and no raw queries',
            'raw_queries_added': 0, 'checks': checks,
            'validated_source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (ROOT/'toolkit.py', ROOT/'src/toolkit_config.py', ROOT/'src/quad_backend.py', ROOT/'src/run_suite.py')},
            'test_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-build-race', action='store_true')
    parser.add_argument('--output', type=Path, default=Path(__file__).with_suffix('.json'))
    args = parser.parse_args()
    output = check(args.native_build_race)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(output, indent=2))
