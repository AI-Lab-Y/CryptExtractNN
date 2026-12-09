"""CLI regression checks; temporary files only, no raw recovery queries.

Run from the package root: python validation/test_cli.py
"""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import toolkit
from toolkit_config import architecture, configure, dimension_checks, sample_architectures


def options(*values):
    return toolkit.parser().parse_args(values)


class ConfigurationTests(unittest.TestCase):
    def test_small_defaults_are_explicit_and_reproducible(self):
        c = configure(options('config'))
        self.assertEqual(c['seeds'], [0, 1, 2])
        self.assertEqual(c['architectures'], [architecture()])
        self.assertEqual(c['precision'], 'binary128_mixed')
        self.assertEqual(c['ffn']['cubic_estimator'], 'eight_point')
        self.assertTrue(dimension_checks(c['architectures'][0])['all_dimension_checks_pass'])

    def test_requested_six_layer_network_and_seed_control(self):
        c = configure(options('config', '--layers', '6', '--d-model', '20', '--heads', '2',
                              '--d-head', '10', '--d-ff', '40', '--count', '3', '--seed-start', '7'))
        a = c['architectures'][0]
        self.assertEqual((a['layers'], a['d_model'], a['d_head'], a['d_ff'], a['ffn_k']), (6, 20, 10, 40, 15))
        self.assertEqual(c['seeds'], [7, 8, 9])
        self.assertTrue(dimension_checks(a)['all_dimension_checks_pass'])
        c = configure(options('config', '--seeds', '2,9', '11'))
        self.assertEqual(c['seeds'], [2, 9, 11])
        with self.assertRaises(ValueError):
            configure(options('config', '--seeds', '0,1', '--count', '3'))

    def test_legal_generation_is_distinct_from_decoder_applicability(self):
        tiny = architecture(2, 4, 2, 2, 6)
        self.assertFalse(dimension_checks(tiny)['all_dimension_checks_pass'])
        single_head = architecture(2, 12, 1, 12, 16)
        check = dimension_checks(single_head)
        self.assertTrue(check['total_heads_le_d'])
        self.assertFalse(check['score_solve_necessary_r_squared_le_d_times_d_plus_1_over_2'])
        self.assertFalse(check['attention_dimension_checks_pass'])

    def test_scale_has_distribution_specific_semantics(self):
        fan = configure(options('config', '--scale', '0.75', '--parameter-multiplier', 'down=2'))
        self.assertEqual(fan['generation']['gain'], .75)
        self.assertEqual(fan['generation']['scale'], .3)  # Legacy field remains inert for fan-in.
        self.assertEqual(fan['generation']['parameter_multipliers'], {'down': 2.})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'fan.json'; path.write_text(json.dumps(fan))
            for distribution in ('normal', 'uniform'):
                c = configure(options('config', '--config', str(path), '--distribution', distribution, '--scale', '0.2'))
                self.assertNotIn('gain', c['generation'])
                self.assertEqual(c['generation']['scale'], .2)
                self.assertEqual(c['generation']['parameter_multipliers'], {'down': 2.})

    def test_random_shape_seed_is_independent_of_weight_seed(self):
        first, info = sample_architectures([2, 3, 4], [2, 3], [4, 6, 8, 10], [1.5, 2, 3], 4, 20261121)
        again, _ = sample_architectures([2, 3, 4], [2, 3], [4, 6, 8, 10], [1.5, 2, 3], 4, 20261121)
        self.assertEqual(first, again)
        self.assertEqual(len({a['name'] for a in first}), 4)
        self.assertTrue(all(dimension_checks(a)['all_dimension_checks_pass'] for a in first))
        self.assertGreater(info['eligible_shape_count'], 4)
        with self.assertRaises(ValueError):
            sample_architectures([2], [1], [12], [2], 1, 0)
        legal, _ = sample_architectures([2], [1], [12], [2], 1, 0, legal_only=True)
        self.assertFalse(dimension_checks(legal[0])['all_dimension_checks_pass'])

    def test_fixed_shape_options_never_silently_ignored_by_sampler(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(StringIO()), redirect_stdout(StringIO()):
            save = Path(tmp)/'random.json'
            code = toolkit.main(['random-config', '--ffn-k', '8', '--save', str(save)])
            self.assertEqual(code, 2)
            self.assertFalse(save.exists())

    def test_random_parameter_seeds_are_saved(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            save = Path(tmp)/'config.json'
            with patch('toolkit_config.secrets.randbits', side_effect=[7, 7, 11, 19]):
                self.assertEqual(toolkit.main(['config', '--random-seeds', '--count', '3', '--save', str(save)]), 0)
            self.assertEqual(json.loads(save.read_text())['seeds'], [7, 11, 19])


class StatusTests(unittest.TestCase):
    def test_status_codes_distinguish_failure_incomplete_and_partial_success(self):
        self.assertEqual(toolkit.exit_status([{'status': 'success'}]), 0)
        self.assertEqual(toolkit.exit_status([{'status': 'generated_only'}]), 0)
        self.assertEqual(toolkit.exit_status([{'status': 'incomplete_resource_budget'}]), 3)
        self.assertEqual(toolkit.exit_status([{'status': 'failed_observed_recovery_condition'}]), 1)
        self.assertEqual(toolkit.exit_status([{'status': 'incomplete_resource_budget'},
                                              {'status': 'failed_observed_recovery_condition'}]), 1)
        data = toolkit.summarize_rows([{'status': 'success'}, {'status': 'selected_stages_completed'},
                                      {'status': 'generated_only'}])
        self.assertEqual(data['full_network_successes'], 1)

    def test_interrupted_report_is_included_in_suite_summary(self):
        from run_suite import RunInterrupted
        report = {'architecture': architecture(), 'target_seed': 0,
                  'status': 'incomplete_interrupted', 'raw_query_counts': {'binary128': 42}}
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            with patch('toolkit.doctor', return_value={'status': 'ready'}), \
                 patch('run_suite.run_one', side_effect=RunInterrupted(report)):
                code = toolkit.main(['run', '--output', tmp])
            self.assertEqual(code, 130)
            result = json.loads((Path(tmp)/'summary.json').read_text())
            self.assertEqual(result['case_count'], 1)
            self.assertEqual(result['rows'][0]['status'], 'incomplete_interrupted')
            self.assertEqual(result['rows'][0]['raw_queries'], 42)

    def test_dimension_preflight_with_verify_does_not_claim_failure(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            with patch('toolkit.doctor', return_value={'status': 'ready'}), patch('run_suite.run_one') as recover:
                code = toolkit.main(['run', '--layers', '2', '--heads', '1', '--d-head', '12',
                                     '--d-ff', '16', '--count', '1', '--verify', '--output', tmp])
            self.assertEqual(code, 3)
            recover.assert_not_called()
            result = json.loads((Path(tmp)/'summary.json').read_text())
            self.assertEqual(result['rows'][0]['status'], 'not_run_dimension_preflight')
            self.assertEqual(result['rows'][0]['raw_queries'], 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
