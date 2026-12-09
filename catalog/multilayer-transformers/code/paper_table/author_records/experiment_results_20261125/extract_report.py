#!/usr/bin/env python3
"""Reproduce tables from the supplied Markdown report, without opening its links.

Run from any working directory: python /path/to/extract_report.py
Only the sibling source_report.md is used as evidence. Reported decimals retain
the report's displayed precision; this is not extraction of full-precision logs.
"""
from pathlib import Path
import csv
import hashlib
import json
import re
import statistics

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'source_report.md'
TEXT = SOURCE.read_text(encoding='utf-8-sig')
LINES = TEXT.splitlines()


def number(value):
    match = re.search(r'[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?', value)
    if match is None:
        raise ValueError(value)
    token = match[0].replace(',', '')
    return float(token) if '.' in token or 'e' in token.lower() else int(token)


def cell_list(line):
    return [x.strip() for x in line.strip().strip('|').split('|')]


tables = []
section = ''
for i, line in enumerate(LINES):
    if line.startswith('#'):
        section = line.lstrip('#').strip()
    if not (line.startswith('|') and i + 1 < len(LINES)
            and LINES[i + 1].startswith('| ---')):
        continue
    j = i + 2
    rows = []
    while j < len(LINES) and LINES[j].startswith('|'):
        rows.append({'line': j + 1, 'cells': cell_list(LINES[j])})
        j += 1
    tables.append({'section': section, 'header_line': i + 1,
                   'header': cell_list(line), 'rows': rows})


def one_table(predicate):
    selected = [t for t in tables if predicate(t)]
    assert len(selected) == 1, selected
    return selected[0]


architecture = one_table(lambda t: t['header'][0] == '模型编号')
records = {}
provenance = {}


def cite(run_id, field_group, table, row):
    provenance.setdefault(run_id, {})[field_group] = {
        'source': 'source_report.md', 'section': table['section'],
        'header_line': table['header_line'], 'row_line': row['line']}


for row in architecture['rows']:
    cells = row['cells']
    ids = re.findall(r'M\d{2}', cells[0])
    if len(ids) == 2:
        ids = [f'M{i:02}' for i in range(int(ids[0][1:]), int(ids[1][1:]) + 1)]
    seeds = [int(x.strip()) for x in cells[8].split('/')]
    assert len(seeds) == len(ids)
    L, d, h, r, ffn, k = map(int, cells[2:8])
    for run_id, seed in zip(ids, seeds):
        records[run_id] = {
            'run_id': run_id, 'target_id': run_id, 'structure': cells[1],
            'layers_L': L, 'input_width_d': d, 'heads_per_layer': h,
            'head_width': r, 'ffn_units_per_layer': ffn,
            'total_heads_H': L*h, 'total_ffn_units_m': L*ffn,
            'local_dimension_k': k, 'seed': seed,
            'run_scope': 'resumed_invocation_only' if run_id == 'M10' else 'complete_run',
            'reported_status': 'success', 'precision': 'binary128_mixed',
            'binary128_backend_threads': 4,
            'default_output_input_count': 20, 'extended_output_input_count': 1200,
            'aligned_output_input_count': 24,
        }
        cite(run_id, 'architecture', architecture, row)

for table in tables:
    header = table['header']
    if header[:3] == ['编号', '结构', 'seed']:
        for row in table['rows']:
            c = row['cells']
            records[c[0]].update(elapsed_case_seconds=number(c[3]),
                raw_F_queries_including_default_validation=number(c[4]),
                output_default_max_relative=number(c[5]))
            cite(c[0], 'main_run', table, row)
    elif header[:3] == ['编号', '结构', '运行时间 秒']:
        for row in table['rows']:
            c = row['cells']
            records[c[0]].update(elapsed_case_seconds=number(c[2]),
                raw_F_queries_including_default_validation=number(c[3]),
                output_default_max_relative=number(c[4]),
                output_extended_max_relative=number(c[5]))
            cite(c[0], 'main_run', table, row)

repeat_table = one_table(lambda t: t['header'][:2] == ['运行', '运行时间 秒'])
repeat_row = repeat_table['rows'][1]
repeat_cells = repeat_row['cells']
records['R11'] = dict(records['M11'])
records['R11'].update(run_id='R11', target_id='M11', run_scope='complete_repeat_with_local_timing',
    elapsed_case_seconds=number(repeat_cells[1]),
    raw_F_queries_including_default_validation=number(repeat_cells[2]),
    output_default_max_relative=number(repeat_cells[3]),
    extended_output_input_count=None)
provenance['R11'] = {'architecture_inherited_from_target': 'M11'}
cite('R11', 'main_run', repeat_table, repeat_row)

# Header-driven mappings are applied only to tables containing numeric metrics.
field_map = {
    '扩展1200相对最大值': 'output_extended_max_relative',
    '默认与扩展相对最大值': 'output_default_and_extended_max_relative',
    '原恢复绝对最大值': 'output_default_and_extended_max_absolute',
    '默认与扩展绝对最大值': 'output_default_and_extended_max_absolute',
    '对齐24输入相对最大值': 'output_aligned24_max_relative',
    '对齐后相对原模型最大误差': 'output_aligned24_max_relative',
    '对齐前后输出最大相对变化': 'alignment_output_max_relative_change',
    '不变量最大相对变化': 'alignment_invariants_max_relative_change',
    '总体相对误差': 'parameters_aggregate_relative_frobenius',
    '总体参数相对误差': 'parameters_aggregate_relative_frobenius',
    '矩阵相对误差最大值': 'parameters_max_matrix_relative_frobenius',
    '头或单元相对误差最大值': 'parameters_max_head_or_unit_relative_frobenius',
    '逐元素绝对误差最大值': 'parameters_max_absolute',
    'Q单独最大误差': 'Q_max_relative_frobenius',
    'K单独最大误差': 'K_max_relative_frobenius',
    'Q单独最大相对误差': 'Q_max_relative_frobenius',
    'K单独最大相对误差': 'K_max_relative_frobenius',
    'QK联合最大误差': 'QK_joint_max_relative_frobenius',
    'QK联合最大相对误差': 'QK_joint_max_relative_frobenius',
    '比较的打分矩阵数': 'QK_score_matrix_count',
    '打分矩阵数': 'QK_score_matrix_count',
    'FFN批量调用': 'native_api_FFN_batch_calls',
    'FFN偶部标量调用': 'native_api_FFN_even_scalar_calls',
    'Attention调用': 'native_api_attention_calls',
    'Order调用': 'native_api_order_calls',
    'heldout调用': 'native_api_default_validation_calls',
    '合计': 'native_api_total_calls_including_default_validation',
}
for family in ['Q', 'K', 'V', 'O', 'gate', 'up', 'down']:
    field_map[family + '绝对最大值'] = family + '_max_absolute'
for family in ['V', 'O', 'gate', 'up', 'down']:
    field_map[family + '相对最大值'] = family + '_max_head_or_unit_relative_frobenius'

for table in tables:
    header = table['header']
    if header[0] != '编号':
        continue
    for row in table['rows']:
        run_id = row['cells'][0]
        if run_id not in records:
            continue
        for label, value in zip(header[1:], row['cells'][1:]):
            if label not in field_map:
                continue
            key = field_map[label]
            parsed = number(value)
            if key in records[run_id]:
                assert records[run_id][key] == parsed, (run_id, key)
            records[run_id][key] = parsed
            cite(run_id, key, table, row)
        # The original-12 relative family table has unqualified family names.
        if header == ['编号', 'V', 'O', 'gate', 'up', 'down']:
            for label, value in zip(header[1:], row['cells'][1:]):
                records[run_id][label + '_max_head_or_unit_relative_frobenius'] = number(value)
            cite(run_id, 'relative_V_O_gate_up_down', table, row)

for record in records.values():
    record['raw_F_recovery_queries_this_invocation'] = (
        record['raw_F_queries_including_default_validation'] - 20)
    record['raw_F_query_scope'] = record['run_scope']
    record['QK_lag_min'] = 0
    record['QK_lag_max'] = 11
    assert record['QK_score_matrix_count'] == 12 * record['total_heads_H']
    assert record['parameters_max_absolute'] == max(
        record[family + '_max_absolute'] for family in ['Q', 'K', 'V', 'O', 'gate', 'up', 'down'])
    native_sum = sum(record['native_api_' + name] for name in (
        'FFN_batch_calls', 'FFN_even_scalar_calls', 'attention_calls',
        'order_calls', 'default_validation_calls'))
    assert native_sum == record['native_api_total_calls_including_default_validation']
    if record['run_id'] != 'R11':
        assert record['output_default_and_extended_max_relative'] == max(
            record['output_default_max_relative'], record['output_extended_max_relative'])
assert len(records) == 16
assert records['M10']['run_scope'] == 'resumed_invocation_only'
assert 'output_extended_max_relative' not in records['R11']

# Group costs exclude the resumed M10 invocation. Accuracy includes every target.
group_ranges = [(1, 3), (4, 6), (7, 9), (10, 12), (13, 13), (14, 14), (15, 15)]
groups = []
for start, end in group_ranges:
    group = [records[f'M{i:02}'] for i in range(start, end + 1)]
    complete = [r for r in group if r['run_scope'] == 'complete_run']
    elapsed = [r['elapsed_case_seconds'] for r in complete]
    query_values = sorted(set(r['raw_F_recovery_queries_this_invocation'] for r in complete))
    assert len(query_values) == 1
    group_record = {key: group[0][key] for key in (
        'structure', 'layers_L', 'input_width_d', 'heads_per_layer', 'head_width',
        'ffn_units_per_layer', 'total_heads_H', 'total_ffn_units_m', 'local_dimension_k')}
    group_record.update(
        run_ids=';'.join(r['run_id'] for r in group), target_count=len(group),
        fresh_cost_run_ids=';'.join(r['run_id'] for r in complete),
        fresh_elapsed_median_seconds=statistics.median(elapsed),
        fresh_elapsed_min_seconds=min(elapsed), fresh_elapsed_max_seconds=max(elapsed),
        fresh_recovery_raw_F_queries_per_target=query_values[0],
        output_default_and_extended_max_relative=max(r['output_default_and_extended_max_relative'] for r in group),
        output_default_and_extended_max_absolute=max(r['output_default_and_extended_max_absolute'] for r in group),
        parameters_max_absolute=max(r['parameters_max_absolute'] for r in group),
        parameters_aggregate_relative_frobenius_max=max(r['parameters_aggregate_relative_frobenius'] for r in group),
        QK_joint_max_relative_frobenius=max(r['QK_joint_max_relative_frobenius'] for r in group))
    groups.append(group_record)

history_table = one_table(lambda t: t['header'][:2] == ['记录', '状态'])
history = [{
    'description_as_reported': row['cells'][0], 'status_as_reported': row['cells'][1],
    'elapsed_seconds_as_reported': number(row['cells'][2]),
    'raw_F_queries_as_reported': number(row['cells'][3]), 'source_line': row['line'],
} for row in history_table['rows']]

notes = {
    'evidence_scope': 'Only source_report.md was read; linked original logs, parameter files, source code, and full-precision JSON were not opened.',
    'precision_of_this_extraction': 'Decimals have only the displayed precision in the supplied report (typically seven significant digits; seconds three decimals).',
    'notation_mapping': 'Report m is per-layer FFN width. This extraction names it ffn_units_per_layer; manuscript total m=L*ffn_units_per_layer and H=L*heads_per_layer.',
    'target_count': 15, 'record_count_including_repeat': 16,
    'success_scope': 'Saved success records under the report\'s default relative-output threshold 1e-3, not a first-attempt success rate or a universal recovery guarantee.',
    'precision': 'binary128_mixed: black-box forwards and related differences use IEEE binary128; later interpolation/decompositions largely float64. Extended validation uses independent float64 forwards on saved float64 coefficients.',
    'threads': '4 is binary128_backend.threads, not confirmation that every solver/BLAS stage used four threads.',
    'default_output_validation': {'inputs': 20, 'lengths': [1, 2, 4, 7], 'scales': [0.3, 1, 3]},
    'extended_output_validation': {'inputs_per_target': 1200, 'seed_batches': 50, 'inputs_per_batch': 24, 'lengths': [1, 2, 3, 5, 8, 11], 'scales': [0.17, 0.6, 1.7, 6]},
    'union_output_error_scope': 'Maximum of saved default and extended results, which use different inputs and arithmetic; not a newly recomputed uniform-precision 1220-input benchmark.',
    'aligned_output_validation': 'Separate 24-input check; not merged into original-model 1220-input errors.',
    'time_scope': 'Recorded case elapsed time; excludes separate 1200-input validation and parameter alignment. Not recovery-only linear-algebra time.',
    'query_scope': 'Raw F counts measure full-sequence forward equivalents and include radial/difference nodes plus 20 default heldout queries; not the native API call count. Recovery queries here are raw F minus 20 for the same invocation.',
    'M10': 'Resumed invocation reused all 56 cached local anchors. Main row time and queries exclude their history. Historical saved counts have in-flight-batch uncertainty; their sum is not an exact fresh-run benchmark.',
    'R11': 'Separate complete repeat of target M11 with local timing; not a sixteenth target. No 1200-input report; missing extended/union metrics remain blank/null.',
    'QK_joint': 'Maximum relative Frobenius error of Q^T R^(-lag) K over all layers, heads and lags 0..11, following report convention.',
    'parameters_aggregate': 'Relative Frobenius error after flattening all learnable aligned parameters; max absolute is over all individual learnable entries. Public RoPE constants excluded.',
    'alignment': 'Within-layer permutations and legal inverse-paired coordinate/scaling changes; no layer-order permutation; Q/K changes commute with public RoPE. Alignment uses original parameters only for post-recovery comparison.',
}


def write_csv(filename, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (ROOT / filename).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


write_csv('per_run_results.csv', list(records.values()))
write_csv('grouped_results.csv', groups)
write_csv('M10_history_as_reported.csv', history)
payload = {
    'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    'notes': notes, 'per_run_results': list(records.values()),
    'grouped_results': groups, 'M10_history_as_reported': history,
    'field_provenance': provenance,
}
(ROOT / 'results.json').write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

readme = '''# Experimental results imported from the supplied report

This directory preserves the supplied report and a reproducible transcription of
its tables. It is not an audit of the original source code, run logs, saved model
parameters, or report-linked `D:/` files. No recovery or model validation was run.

- `source_report.md`: byte-for-byte copy of the supplied Markdown report.
- `extract_report.py`: parses that report, applies the explicit notation mapping,
  checks table arithmetic, and regenerates all derived files in this directory.
- `per_run_results.csv`: M01–M15 plus separate repeated run R11; missing extended
  results for R11 are blank. Raw F recovery queries are this invocation's reported
  raw count minus the 20 default validation queries.
- `grouped_results.csv`: seven architecture groups. M10 contributes to accuracy
  maxima but is excluded from fresh-run time/query statistics. R11 is excluded
  from these distinct-target groups.
- `M10_history_as_reported.csv`: historical saved invocation counts, including
  the report's explicitly uncertain cumulative count; not a fresh-run benchmark.
- `results.json`: all results, field-level source lines, and detailed metric notes.
- `SHA256SUMS`: hashes of the source, script, and generated artifacts.

Run `python extract_report.py` to regenerate. A successful extraction checks all
16 rows' API call totals and seven-family maximum absolute errors, the union
relative maxima for M01–M15, and the 12-lag QK matrix counts. These checks only
verify internal consistency of the report transcription.

Report notation `m` means per-layer FFN width; the CSV records this as
`ffn_units_per_layer`. Manuscript totals are `total_ffn_units_m = L * width`
and `total_heads_H = L * heads_per_layer`.

All values retain only the report's displayed precision. `binary128_mixed`
is mixed arithmetic; four threads refers to the binary128 backend. Output union
maxima combine saved default and expanded results with different precision/input
protocols. The 24-input aligned checks remain separate. Fifteen saved success
records are not a first-attempt success-rate estimate or a theorem guarantee.
'''
(ROOT / 'README.md').write_text(readme, encoding='utf-8')
hashed_names = ['source_report.md', 'extract_report.py', 'per_run_results.csv',
                'grouped_results.csv', 'M10_history_as_reported.csv', 'results.json', 'README.md']
(ROOT / 'SHA256SUMS').write_text(''.join(
    hashlib.sha256((ROOT / name).read_bytes()).hexdigest() + '  ' + name + '\n'
    for name in hashed_names), encoding='ascii')
print(json.dumps({'source_sha256': payload['source_sha256'], 'runs': len(records),
                  'distinct_targets': 15, 'groups': len(groups),
                  'files': hashed_names + ['SHA256SUMS']}, indent=2))
