"""Read-only evaluator tests: relocated hashed targets and ambiguity rejection.

This script accepts an existing report directory and a flat target tree. It
creates a temporary relocated copy, performs one independent evaluation, and
never queries or imports the recovery implementation.
"""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

from validate_results import evaluate_case, resolve_target


def check(case, targets):
    report = json.loads((case/'report.json').read_text())
    original, metadata = resolve_target(report, targets)
    checks = {}
    with tempfile.TemporaryDirectory(prefix='recovery_evaluator_relocated_') as name:
        root = Path(name)
        new_targets = root/'renamed_targets'
        # Include all available original targets to exercise selection among
        # architectures and random seeds, not a hardcoded single-file lookup.
        for file in targets.glob('*/seed_*/target.npz'):
            meta = json.loads(file.with_name('target_metadata.json').read_text())
            folder = new_targets/file.parent.parent.name/file.parent.name/meta['target_configuration_sha256'][:12]
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, folder/'target.npz')
            shutil.copy2(file.with_name('target_metadata.json'), folder/'target_metadata.json')
        relocated_case = root/'renamed_results'/'case'
        shutil.copytree(case, relocated_case, ignore=shutil.ignore_patterns('ffn_checkpoints', '*_progress.jsonl', '*.lock'))
        saved = json.loads((relocated_case/'report.json').read_text())
        saved['target_directory'] = '/nonexistent/old/machine/target'
        (relocated_case/'report.json').write_text(json.dumps(saved))
        selected, _ = resolve_target(saved, new_targets)
        checks['hashed_target_selected_inside_supplied_tree'] = selected.is_relative_to(new_targets)
        result = evaluate_case(relocated_case, new_targets, 20261121)
        checks['relocated_full_network_error'] = result['full_network']['maximum_relative_error']
        checks['relocated_layer_assignment_correct'] = result['full_network']['posthoc_layer_assignment_correct']
        duplicate = selected.parent.parent/'duplicate'
        shutil.copytree(selected.parent, duplicate)
        try:
            resolve_target(saved, new_targets)
        except ValueError:
            checks['ambiguous_duplicate_rejected'] = True
        else:
            raise AssertionError('duplicate matching target accepted')
        shutil.rmtree(duplicate)
        try:
            resolve_target(report, root/'empty')
        except ValueError:
            checks['absolute_report_path_not_used_as_fallback'] = True
        else:
            raise AssertionError('report absolute path used as fallback')
        escaped = root/'escaping_targets'/report['architecture']['name']/f"seed_{report['target_seed']}"
        escaped.mkdir(parents=True)
        try:
            (escaped/'target.npz').symlink_to(original)
            (escaped/'target_metadata.json').symlink_to(original.with_name('target_metadata.json'))
        except (OSError, NotImplementedError) as exc:
            # Native Windows can require developer mode or privileges to
            # create symlinks. Report this coverage gap instead of failing
            # otherwise portable relocation/ambiguity tests.
            checks['escaping_symlink_rejected'] = 'not_tested_symlink_unavailable'
            checks['symlink_test_skip_reason'] = str(exc)
        else:
            try:
                resolve_target(report, root/'escaping_targets')
            except ValueError:
                checks['escaping_symlink_rejected'] = True
            else:
                raise AssertionError('target symlink escaped supplied tree')
    return {'scope':'Relocated independent evaluator test; no new recovery or raw queries',
            'raw_queries_added':0, 'checks':checks}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', type=Path, required=True)
    p.add_argument('--targets', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    output = check(args.case.resolve(), args.targets.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2)+'\n')
    print(json.dumps(output, indent=2))
