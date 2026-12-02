"""Fresh-run entropy, independent validation spacing and resume inheritance."""

import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from deep_rl_for_swarms.mappo_tools import (
    _scipy_dll_directory, _select_test_checkpoints, resume_training,
    test_all_checkpoints, validate_test_interval)


class CandidateSpacingTests(unittest.TestCase):
    def sources(self, steps, origin=0):
        config = {'continuation': {'source_step': origin}} if origin else {}
        return [dict(step=step, config=config) for step in steps]

    def test_interval_rounding_no_drift_and_endpoints(self):
        sources = self.sources([8, 12, 16, 24, 32, 36])
        selected, info = _select_test_checkpoints(sources, 10)
        self.assertEqual([s['step'] for s in selected], [8, 12, 24, 32, 36])
        self.assertEqual(info['skipped_steps'], [16])
        # With sparse checkpoints, crossing several boundaries selects one model.
        selected, _ = _select_test_checkpoints(self.sources([4, 32, 36]), 10)
        self.assertEqual([s['step'] for s in selected], [4, 32, 36])
        selected, _ = _select_test_checkpoints(self.sources([8, 16, 20]), 100)
        self.assertEqual([s['step'] for s in selected], [8, 20])
        selected, _ = _select_test_checkpoints(self.sources([8]), 10)
        self.assertEqual([s['step'] for s in selected], [8])

    def test_run_local_origin_all_mode_and_invalid_intervals(self):
        sources = self.sources([1202816, 1254016, 1303168, 1403520, 1454720, 1604224, 1702816], 1202816)
        selected, info = _select_test_checkpoints(sources, 200000)
        self.assertEqual([s['step'] for s in selected], [1202816, 1403520, 1604224, 1702816])
        self.assertEqual(info['origin_step'], 1202816)
        selected, info = _select_test_checkpoints(sources, 0)
        self.assertEqual(selected, sources)
        self.assertEqual(info['skipped_steps'], [])
        for interval in (-1, 1.5, True, float('nan')):
            with self.assertRaises(ValueError):
                validate_test_interval(interval)


class FreshTrainingOptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dll = _scipy_dll_directory()
        cls.dll.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.dll.__exit__(None, None, None)

    def test_cli_parses_entropy_and_independent_intervals_and_rejects_invalid_values(self):
        from deep_rl_for_swarms import run_multiagent_mappo as runner
        with patch.object(runner, 'train') as train, patch('sys.argv', [
                'train', '--num-timesteps', '10240000', '--entropy-coef', '0.01',
                '--entropy-coef-schedule', 'cosine', '--min-entropy-coef', '0.001',
                '--checkpoint-interval', '50000', '--eval-interval', '100000',
                '--test-interval', '200000']):
            runner.main()
            settings = train.call_args[1]
            self.assertEqual(settings['entropy_coef'], .01)
            self.assertEqual(settings['entropy_coef_schedule'], 'cosine')
            self.assertEqual(settings['min_entropy_coef'], .001)
            self.assertEqual(settings['test_interval'], 200000)
            self.assertEqual(settings['checkpoint_interval'], 50000)
            self.assertEqual(settings['eval_interval'], 100000)
        for args in [['--entropy-coef=-1'], ['--entropy-coef=nan'], ['--entropy-coef=inf'],
                     ['--test-interval=-1'], ['--min-entropy-coef=.1'], ['--min-entropy-coef=nan']]:
            with patch.object(runner, 'train') as train, patch('sys.argv', ['train'] + args), \
                    patch('sys.stderr', new_callable=io.StringIO):
                with self.assertRaises(SystemExit) as error:
                    runner.main()
                self.assertEqual(error.exception.code, 2)
                train.assert_not_called()

    def test_entropy_reaches_real_training_auto_validation_filters_without_deleting_and_resume_inherits(self):
        from deep_rl_for_swarms.run_multiagent_mappo import train
        from deep_rl_for_swarms.rl_algo import mappo
        from deep_rl_for_swarms.common.mappo_evaluation import make_scenarios
        settings = dict(nr_pursuers=10, nr_evaders=1, obs_mode='sum_obs_no_ori',
                        comm_radius=200 * np.sqrt(2), world_size=100,
                        distance_bins=8, bearing_bins=8, torus=True, dynamics='unicycle')
        suite = make_scenarios(settings, 30000, 2)
        for scene in suite['scenarios']:
            scene['initial_state'] = {
                'pursuer_states': [[30 + 2.1 * np.cos(i * 2 * np.pi / 10),
                                    30 + 2.1 * np.sin(i * 2 * np.pi / 10), float(i)]
                                   for i in range(10)], 'evader_states': [[30., 30.]]}
        score = dict(mean_episode_return=0., std_episode_return=0., success_rate=0.,
                     mean_minimum_distance=1., mean_final_distance=2.)

        def config(run):
            return json.loads((run / 'config.json').read_text(encoding='utf-8'))

        with tempfile.TemporaryDirectory(prefix='mappo_options_tests_') as directory:
            suite_path = Path(directory) / 'suite.json'
            suite_path.write_text(json.dumps(suite))
            with patch.object(mappo, '_evaluate', return_value=score), \
                    patch.object(mappo, 'learn', autospec=True, side_effect=mappo.learn) as learn:
                run = Path(train(12, directory, rollout_steps=4, minibatch_steps=4, epochs=1,
                                 eval_interval=4, checkpoint_interval=4, eval_episodes=1,
                                 entropy_coef=.001, capture_bonus=1., test_interval=10,
                                 test_episodes=2, test_scenarios=str(suite_path), test_workers=1))
                self.assertEqual(learn.call_args[1]['entropy_coef'], .001)
                resumed = Path(resume_training(run / '12', 4, test=False, entropy_coef=.002, test_interval=20))
                inherited = Path(resume_training(resumed / '16', 4, test=False))
            self.assertEqual(config(run)['training']['entropy_coef'], .001)
            self.assertEqual(config(run)['test']['checkpoint_interval'], 10)
            self.assertEqual(config(run)['test']['models'], 'interval')
            report = run / 'test/validation_2_seed30000'
            metadata = json.loads((report / 'metadata.json').read_text())
            self.assertEqual(metadata['status'], 'complete')
            self.assertEqual(metadata['candidate_selection']['selected_steps'], [4, 12])
            self.assertEqual(metadata['candidate_selection']['skipped_steps'], [8])
            self.assertTrue(all((run / str(step) / 'model.index').is_file() for step in (4, 8, 12)))
            with (report / 'summary.csv').open(newline='') as source:
                self.assertEqual({int(row['step']) for row in csv.DictReader(source)}, {4, 12})
            original_report = (report / 'summary.csv').read_bytes()
            # Standalone test-all continues to mean ALL unless explicitly filtered.
            all_models = test_all_checkpoints(run, test_episodes=2, test_scenarios=str(suite_path),
                                              workers=1, output_dir=Path(directory) / 'all_models',
                                              reuse_report=report)
            self.assertEqual({row['step'] for row in all_models['rows']}, {4, 8, 12})
            self.assertEqual(len(all_models['metadata']['reused_checkpoints']), 2)
            self.assertEqual((report / 'summary.csv').read_bytes(), original_report)
            for continued in (resumed, inherited):
                self.assertEqual(config(continued)['training']['entropy_coef'], .002)
                self.assertEqual(config(continued)['test']['checkpoint_interval'], 20)
            self.assertEqual(config(inherited)['continuation']['training_overrides'], {})
            before = set(Path(directory).iterdir())
            for options in [dict(entropy_coef=-1), dict(entropy_coef=float('nan')), dict(test_interval=-1)]:
                with self.assertRaises(ValueError):
                    train(4, directory, **options)
            with self.assertRaises(ValueError):
                resume_training(run / '12', 4, test_interval=-1)
            self.assertEqual(set(Path(directory).iterdir()), before)


if __name__ == '__main__':
    unittest.main()
