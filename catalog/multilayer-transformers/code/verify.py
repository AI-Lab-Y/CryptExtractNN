"""Check the archived Table 5 inputs, outputs, source identities and published values."""
import csv
import hashlib
import json
import subprocess
import sys
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def same(actual, expected, context):
    if actual != expected:
        raise ValueError(f'{context}: expected {expected!r}, got {actual!r}')


def verify_files():
    lines = (ROOT / 'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    for line in lines:
        expected, path = line.split('  ', 1)
        same(sha256(ROOT / path), expected, path)
    print(f'Checked {len(lines)} archive file checksums.', flush=True)


def verify_source():
    records = read_csv(ROOT / 'provenance/source_checks_all_15.csv')
    same(len(records), 15, 'historical primary reports')
    for row in records:
        path = ROOT / row['bundle_report_path']
        same(sha256(path), row['report_sha256'], path)
        report = json.loads(path.read_bytes())
        before = report['source_hashes_at_start']
        same(len(before), 14, path)
        same(before, report['source_hashes_at_end'], path)
        for name, expected in before.items():
            same(sha256(ROOT / 'toolkit/src' / name), expected, f'{path.name}: {name}')
    print('Checked 14 recovery source hashes at the start and end of all 15 saved cases.', flush=True)


def verify_numbers():
    paper = ROOT / 'paper_table'
    runs = ROOT / 'selected_runs'
    subprocess.run([sys.executable, str(paper / 'verify_table5.py')], check=True)
    raw = subprocess.check_output([sys.executable, str(runs / 'check_runs.py'), '--json'])
    records = json.loads(raw)
    same(records, json.loads((runs / 'RESULTS.json').read_bytes()), 'raw per-input results')
    published = read_csv(paper / 'table5_crosscheck.csv')
    same([r['id'] for r in records], [r['run_id'] for r in published], 'Table 5 row IDs')
    for raw_case, row in zip(records, published):
        rid = row['run_id']
        report = json.loads((runs / row['source_report_path']).read_bytes())
        config = json.loads((ROOT / 'table5_configs' / (rid + '.json')).read_bytes())
        original = json.loads((runs / row['source_report_path']).with_name('configuration.json').read_bytes())
        expected = dict(original, architectures=[report['architecture']], seeds=[report['target_seed']])
        same(config, expected, f'{rid} single-case configuration')
        same(raw_case['report_sha256'], row['indexed_sha256'], rid)
        same(raw_case['recovery_queries'], int(row['published_recovery_F']), rid)
        internal = report['stages']['heldout']['diagnostics']['heldout_errors']
        abs20 = max(p['max_absolute_error'] for p in internal)
        same(len(internal) + raw_case['extended_count'], 1220, rid)
        maximum = Decimal(str(max(abs20, raw_case['extended_max_absolute_error'])))
        published_error = maximum.quantize(Decimal(1).scaleb(maximum.adjusted() - 3), rounding=ROUND_CEILING)
        same(published_error, Decimal(row['published_output_abs']), f'{rid} published output error')
        same(f"{float(maximum):.6e}", f"{float(row['output_abs_max_1220']):.6e}", f'{rid} historical output error')
        print(f"{rid}  {raw_case['recovery_queries']:>9,} queries  max abs error on 1,220 inputs {maximum:.6e}")
    print('OK. All seven paper rows agree with the archive.')


if __name__ == '__main__':
    verify_files()
    verify_source()
    verify_numbers()
