#!/usr/bin/env python3
"""Generate float64 Transformer targets and run the paper-only recovery toolkit."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import csv
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import traceback
import uuid

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'src'))
from toolkit_config import configure, dimension_checks, sample_architectures, split_values

VERSION = '20261121.1'


def save_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    os.replace(temporary, path)


def set_threads(count):
    if count < 1:
        raise ValueError('--threads must be positive')
    for name in ('QUAD_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = str(count)


def doctor(precision='binary128_mixed', compile_native=True):
    missing = []
    versions = {}
    for name in ('numpy', 'scipy', 'mpmath', 'threadpoolctl'):
        try:
            present = importlib.util.find_spec(name) is not None
            versions[name] = importlib.metadata.version(name) if present else None
        except (ImportError, importlib.metadata.PackageNotFoundError):
            versions[name] = None
        if versions[name] is None:
            missing.append(name)
    checks = {'toolkit_version': VERSION, 'python': sys.version.split()[0], 'platform': platform.platform(),
              'requested_precision': precision, 'packages': versions, 'missing_packages': missing,
              'target_weight_dtype': 'float64', 'recovery_linear_algebra': 'float64',
              'threads': int(os.environ.get('QUAD_THREADS', '1')), 'status': 'ready'}
    if sys.version_info < (3, 11):
        checks['status'] = 'not_ready'; checks['python_requirement'] = 'Python 3.11+ for pinned dependencies; tested with Python 3.12'
    if missing:
        checks['status'] = 'not_ready'
        checks['installation_command'] = f'"{sys.executable}" -m pip install -r "{ROOT / "requirements.txt"}"'
    if precision == 'binary128_mixed':
        compiler = shutil.which('g++'); checks['g++'] = compiler
        if os.name == 'nt':
            checks['status'] = 'not_ready'
            checks['native_backend_note'] = 'Use Linux/WSL for GCC __float128; native Windows can select --precision mp80 (slower).'
        elif compiler is None:
            checks['status'] = 'not_ready'
            checks['native_backend_note'] = 'GCC g++, libquadmath and OpenMP are required; install your platform compiler or select --precision mp80.'
        elif checks['status'] == 'ready' and compile_native:
            try:
                from quad_backend import _load, build_library
                library = _load()
                bits = int(library.quad_mantissa_bits())
                probe = bool(library.quad_precision_probe())
                checks['binary128'] = {'significand_bits': bits, 'roundoff_probe_passed': probe,
                                       'library': str(build_library()), 'raw_network_queries': 0}
                if bits != 113 or not probe:
                    checks['status'] = 'not_ready'
            except Exception as exc:
                checks['status'] = 'not_ready'
                checks['native_backend_error'] = str(exc)
                if isinstance(exc, subprocess.CalledProcessError):
                    checks['compiler_stderr'] = (exc.stderr or b'').decode(errors='replace')[-3000:]
    elif precision == 'mp80':
        checks['observation_arithmetic'] = 'mpmath 80 decimal digits (approximately 269 significand bits) raw/radial and FFN stencil arithmetic; Attention differences follow float64 G0 observations; final linear algebra remains float64'
        checks['native_backend_note'] = 'No C++ compiler needed; high-precision raw queries are slower.'
        checks['validation_scope'] = 'Portable backend spot checks passed; full mp80 recovery suite has not been validated.'
    else:
        checks['observation_arithmetic'] = 'float64 experimental control; not the stable high-precision benchmark protocol'
    return checks


def print_configuration(c):
    print(f"精度: {c['precision']}；参数: float64；分布: {c['generation']['distribution']}")
    print(f"每个规模的参数种子: {c['seeds']}；总网络数: {len(c['architectures'])*len(c['seeds'])}")
    for a in c['architectures']:
        check = dimension_checks(a)
        print(f"  {a['name']}  k={a['ffn_k']}  维数检查={'通过' if check['all_dimension_checks_pass'] else '不满足当前恢复器'}")
    print('维数检查仅用于预检，恢复时仍须通过实际数值秩和输出验证。', flush=True)


def row_from_report(report, path=None):
    stages = report.get('stages', {})
    return {'architecture': report.get('architecture', {}).get('name'),
            'seed': report.get('target_seed'), 'status': report.get('status', 'unknown'),
            **{stage: stages.get(stage, {}).get('status', 'not_run') for stage in ('ffn','attention','order','heldout')},
            'maximum_relative_error': stages.get('heldout', {}).get('diagnostics', {}).get('max_relative_error'),
            'raw_queries': sum(report.get('raw_query_counts', {}).values()),
            'raw_query_counts': report.get('raw_query_counts', {}),
            'elapsed_seconds': report.get('elapsed_seconds'),
            'weights_sha256': report.get('weights_sha256'),
            'configuration_sha256': report.get('case_configuration_sha256'),
            'report_path': str(path) if path else str(Path(report['case_directory'])/'report.json') if report.get('case_directory') else None}


def summarize_rows(rows):
    return {'case_count': len(rows), 'status_counts': dict(Counter(r['status'] for r in rows)),
            'full_network_successes': sum(r['status']=='success' for r in rows),
            'rows': rows,
            'note': 'generated_only and selected_stages_completed are not full-network recovery successes; incomplete/resource-limited runs are not mathematical failures.'}


def write_summary(path, rows):
    data = summarize_rows(rows); save_json(path, data)
    if rows:
        with Path(path).with_suffix('.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return data


def exit_status(rows):
    statuses = [r['status'] for r in rows]
    if any(s in ('failed_observed_recovery_condition', 'unexpected_exception', 'failed') for s in statuses):
        return 1
    if any(s.startswith('incomplete') or s in ('running', 'interrupted', 'not_run_dimension_preflight') for s in statuses):
        return 3
    return 0 if statuses and all(s in ('success','selected_stages_completed','generated_only','diagnostic_only') for s in statuses) else 1


def execute(args):
    from configuration import expanded_stages
    c = configure(args)
    output = args.output.expanduser().resolve()
    if args.fresh:
        output /= 'fresh_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:6]
    output.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]
    run_dir = output/'invocations'/run_id
    save_json(run_dir/'configuration.json', c); save_json(output/'resolved_config.json', c)
    checks = {a['name']: dimension_checks(a) for a in c['architectures']}
    save_json(run_dir/'dimension_preflight.json', checks)
    print_configuration(c)
    if args.command == 'run':
        d = doctor(c['precision']); save_json(run_dir/'environment.json', d)
        if d['status'] != 'ready':
            print(json.dumps(d, indent=2, ensure_ascii=False)); return 2
    from run_suite import run_one
    rows = []; selected = expanded_stages(c['stages'])
    try:
        for a in c['architectures']:
            check = checks[a['name']]
            blocked = (('ffn' in selected and not check['ffn_dimension_checks_pass']) or
                       ('attention' in selected and not check['attention_dimension_checks_pass']))
            for seed in c['seeds']:
                if args.command == 'run' and blocked and not args.try_inapplicable:
                    report = {'architecture': a, 'target_seed': seed, 'status': 'not_run_dimension_preflight',
                              'reason': 'Public dimensions do not satisfy necessary decoder checks; use generate for targets or --try-inapplicable for explicit diagnostics',
                              'dimension_checks': check, 'raw_query_counts': {}}
                    save_json(run_dir/f"preflight_{a['name']}_seed_{seed}.json", report)
                else:
                    try:
                        report = run_one(c, a, seed, output, resume=not args.fresh, skip_existing=not args.fresh,
                                         generate_only=args.command=='generate', targets_dir=None)
                    except Exception as exc:
                        report = {'architecture': a, 'target_seed': seed, 'status': 'unexpected_exception',
                                  'error': str(exc), 'traceback': traceback.format_exc(), 'raw_query_counts': {}}
                        save_json(run_dir/f"error_{a['name']}_seed_{seed}.json", report)
                        print(report['traceback'], file=sys.stderr)
                rows.append(row_from_report(report))
                write_summary(run_dir/'summary.json', rows); write_summary(output/'summary.json', rows)
    except KeyboardInterrupt as exc:
        if hasattr(exc, 'report'):
            rows.append(row_from_report(exc.report))
            write_summary(run_dir/'summary.json', rows); write_summary(output/'summary.json', rows)
        save_json(run_dir/'interruption.json', {'status': 'user_interrupted', 'completed_case_count': len(rows),
                  'note': 'Any unfinished case remains incomplete. Reuse the same command/output to resume checkpoints.'})
        print('\n已中断。已完成结果和观测缓存保留；用相同命令及输出目录可续跑。', file=sys.stderr)
        return 130
    result = summarize_rows(rows)
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}, ensure_ascii=False, indent=2))
    print(f'结果目录: {output}\n汇总: {output / "summary.csv"}', flush=True)
    code = exit_status(rows)
    if args.command == 'run' and args.verify:
        if any(output.glob('cases/*/*/*/*/report.json')):
            validation_code = verify(output, None, args.verification_seed, None)
            code = 1 if 1 in (code, validation_code) else max(code, validation_code)
        else:
            print('没有已执行案例可独立验证；维数预检结果已保存。')
    return code


def verify(output, targets, seed, error_goal):
    output = Path(output).expanduser().resolve()
    targets = Path(targets).expanduser().resolve() if targets else output/'targets'
    result_file = output/'independent_validation.json'
    records = list(output.glob('cases/*/*/*/*/report.json'))
    if not records:
        raise ValueError(f'No case reports found under {output / "cases"}')
    cmd = [sys.executable, str(ROOT/'validation/validate_results.py'), '--results', str(output),
           '--targets', str(targets), '--output', str(result_file), '--seed', str(seed)]
    completed = subprocess.run(cmd)
    if completed.returncode:
        return completed.returncode
    result = json.loads(result_file.read_text(encoding='utf-8'))
    judged = []; failures = 0; incomplete = 0
    for row in result['cases']:
        full = row.get('full_network', {})
        if full.get('status') != 'evaluated_saved_ordered_network':
            incomplete += 1; status = 'not_evaluated_complete_network'; goal = None
        else:
            cfg = json.loads((Path(row['case_directory'])/'configuration.json').read_text(encoding='utf-8'))
            goal = error_goal if error_goal is not None else cfg['evaluation']['max_relative_error_goal']
            passed = (math.isfinite(full['maximum_relative_error']) and full['maximum_relative_error'] < goal and
                      full['posthoc_layer_assignment_correct'] and full['component_pool_preserved_exactly'] and
                      full['assembly_matches_saved_recovered_groups'])
            status = 'passed' if passed else 'failed'; failures += not passed
        judged.append({'case_directory': row['case_directory'], 'status': status,
                       'maximum_relative_error': full.get('maximum_relative_error'), 'error_goal': goal})
    assessment = {'case_count': len(judged), 'independently_passed': len(judged)-failures-incomplete,
                  'failed': failures, 'incomplete': incomplete, 'cases': judged,
                  'criteria': '24 new inputs below the declared output error goal; correct layer assignment; exact preserved component pool and assembly. Parameter invariant errors are reported in independent_validation.json.'}
    save_json(output/'independent_validation_summary.json', assessment)
    print(json.dumps(assessment, indent=2, ensure_ascii=False))
    return 1 if failures else 3 if incomplete else 0


def add_configuration_flags(parser):
    parser.add_argument('--config', type=Path, help='完整JSON配置或仅含网络维度的JSON')
    parser.add_argument('--architectures', nargs='+', help='从配置选择规模名称，可用逗号分隔')
    for flag in ('layers','d-model','heads','d-head','d-ff'):
        parser.add_argument('--'+flag, type=int)
    parser.add_argument('--ffn-k', help='auto（默认）或显式切向维数')
    parser.add_argument('--count', type=int, help='每个规模的随机参数样本数；无配置时默认3')
    parser.add_argument('--seed-start', '--seed', type=int, help='连续参数种子的起点，默认0')
    parser.add_argument('--seeds', nargs='+', help='显式种子，例如 --seeds 0 1 2 或 --seeds 0,1,2')
    parser.add_argument('--random-seeds', action='store_true', help='随机选参数种子并保存，便于之后复现')
    parser.add_argument('--distribution', choices=['fan_in_normal','normal','uniform','uniform_scale_normal'])
    parser.add_argument('--scale', type=float, help='fan_in_normal的gain；normal的标准差；uniform的半宽')
    parser.add_argument('--parameter-multiplier', action='append', help='参数类额外倍数，可重复，例如 gate=0.5、down=2')
    parser.add_argument('--eps-norm', type=float)
    parser.add_argument('--rope-base', type=float)
    parser.add_argument('--precision', choices=['binary128_mixed','mp80','float64'])
    parser.add_argument('--stages', nargs='+', help='ffn attention order heldout；默认完整流程')
    parser.add_argument('--stage-timeout', type=float, help='每个阶段最大秒数，默认14400')
    parser.add_argument('--query-budget', type=int, help='每阶段原始查询预算，默认60000000')
    parser.add_argument('--max-memory-mib', type=float, help='稠密排序工作区预算MiB，默认2048')
    parser.add_argument('--progress-interval', type=float)
    parser.add_argument('--heldout-count', type=int)
    parser.add_argument('--error-goal', type=float)
    parser.add_argument('--threads', type=int, default=2, help='高精度查询和BLAS线程数，默认2')


def parser():
    p = argparse.ArgumentParser(description='Transformer参数恢复工具包：生成随机网络、恢复、独立验证。默认小规模；主网络请显式选择。')
    p.add_argument('--version', action='version', version=VERSION)
    commands = p.add_subparsers(dest='command', required=True)
    d = commands.add_parser('doctor', help='检查依赖及高精度后端（不产生网络查询）')
    d.add_argument('--precision', choices=['binary128_mixed','mp80','float64'], default='binary128_mixed')
    d.add_argument('--threads', type=int, default=2); d.add_argument('--save', type=Path)
    for name in ('config', 'generate', 'run'):
        sub = commands.add_parser(name, help={'config':'保存可编辑配置，不运行网络','generate':'仅生成原始网络参数','run':'生成或复用网络，并执行恢复测试'}[name])
        add_configuration_flags(sub)
        if name == 'config':
            sub.add_argument('--save', type=Path, default=Path('my_config.json'))
        else:
            sub.add_argument('--output', type=Path, default=Path('runs/default'))
            sub.add_argument('--fresh', action='store_true', help='创建新的结果子目录，不覆盖已有实验')
            sub.add_argument('--try-inapplicable', action='store_true', help='显式尝试未通过维数预检的恢复器，仍保留真实检查')
            if name == 'run':
                sub.add_argument('--verify', action='store_true', help='完成后再用独立实现测试24个新输入')
                sub.add_argument('--verification-seed', type=int, default=20261121)
    random_config = commands.add_parser('random-config', help='从候选网格随机抽取不同规模，并保存配置')
    add_configuration_flags(random_config)
    random_config.add_argument('--shape-count', type=int, default=4)
    random_config.add_argument('--architecture-seed', type=int, default=20261121)
    random_config.add_argument('--layers-options', nargs='+', default=['2,3,4'])
    random_config.add_argument('--heads-options', nargs='+', default=['2,3'])
    random_config.add_argument('--head-dims', nargs='+', default=['4,6,8,10'])
    random_config.add_argument('--ffn-expansions', nargs='+', default=['1.5,2,3'])
    random_config.add_argument('--legal-only', action='store_true', help='只检查合法网络结构，允许超出当前恢复器维数范围')
    random_config.add_argument('--save', type=Path, default=Path('random_networks.json'))
    s = commands.add_parser('summary', help='汇总已保存的案例，不启动测试')
    s.add_argument('--output', type=Path, default=Path('runs/default'))
    v = commands.add_parser('verify', help='独立检验保存的恢复网络与参数等价量')
    v.add_argument('--output', type=Path, default=Path('runs/default'))
    v.add_argument('--targets', type=Path); v.add_argument('--verification-seed', type=int, default=20261121)
    v.add_argument('--error-goal', type=float); v.add_argument('--threads', type=int, default=1)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if hasattr(args, 'threads'):
            set_threads(args.threads)
        if args.command == 'doctor':
            result = doctor(args.precision)
            if args.save: save_json(args.save, result)
            print(json.dumps(result, indent=2, ensure_ascii=False)); return 0 if result['status']=='ready' else 2
        if args.command in ('generate','run'):
            return execute(args)
        if args.command == 'config':
            c = configure(args); save_json(args.save, c); print_configuration(c)
            print(f'配置已保存: {args.save.resolve()}'); return 0
        if args.command == 'random-config':
            if args.architecture_seed < 0:
                raise ValueError('--architecture-seed must be nonnegative')
            unused = [name for name in ('layers', 'd_model', 'heads', 'd_head', 'd_ff', 'ffn_k', 'architectures')
                      if getattr(args, name, None) is not None]
            if unused:
                raise ValueError('random-config uses grid options and automatic k; fixed shape options are unsupported: '+
                                 ', '.join('--'+name.replace('_', '-') for name in unused))
            c = configure(args)
            shapes, sampling = sample_architectures(split_values(args.layers_options), split_values(args.heads_options),
                split_values(args.head_dims), split_values(args.ffn_expansions, float),
                args.shape_count, args.architecture_seed, args.legal_only)
            c['architectures'] = shapes
            save_json(args.save, c); save_json(args.save.with_suffix('.sampling.json'), sampling)
            print_configuration(c); print(f'配置已保存: {args.save.resolve()}'); return 0
        if args.command == 'summary':
            output = args.output.expanduser().resolve()
            files = sorted(output.glob('cases/*/*/*/*/report.json'))
            if not files: raise ValueError(f'No case reports under {output / "cases"}')
            rows = [row_from_report(json.loads(f.read_text(encoding='utf-8')), f) for f in files]
            result = write_summary(output/'summary_all.json', rows)
            print(json.dumps(result, ensure_ascii=False, indent=2)); return 0
        if args.command == 'verify':
            if args.error_goal is not None and (not math.isfinite(args.error_goal) or args.error_goal <= 0):
                raise ValueError('--error-goal must be positive and finite')
            return verify(args.output, args.targets, args.verification_seed, args.error_goal)
    except (ValueError, TypeError, OSError, ImportError, json.JSONDecodeError) as exc:
        print(f'错误: {exc}', file=sys.stderr)
        if isinstance(exc, ImportError):
            print('请先运行 python toolkit.py doctor，并按 README 安装所需依赖。', file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print('\n已中断。', file=sys.stderr); return 130
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
