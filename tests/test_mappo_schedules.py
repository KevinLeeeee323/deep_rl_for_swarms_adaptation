"""Cosine endpoints, partial rollouts, and resumed Adam updates."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from deep_rl_for_swarms.mappo_schedules import (
    entropy_coef_for_update, learning_rate_for_update, validate_entropy_coef, validate_learning_rate)
from deep_rl_for_swarms.mappo_tools import _scipy_dll_directory, resolve_checkpoint, resume_training


class ScheduleMathTests(unittest.TestCase):
    def test_entropy_endpoints_midpoint_zero_weight_and_constant_mode(self):
        weights = [entropy_coef_for_update(.01, 'cosine', .001, i, 5) for i in range(5)]
        self.assertEqual(weights[0], .01)
        self.assertAlmostEqual(weights[2], .0055)
        self.assertEqual(weights[-1], .001)
        self.assertTrue(all(a >= b for a, b in zip(weights, weights[1:])))
        self.assertEqual(entropy_coef_for_update(.01, 'cosine', .001, 0, 1), .01)
        self.assertEqual(entropy_coef_for_update(0., 'cosine', 0., 4, 5), 0.)
        self.assertEqual([entropy_coef_for_update(.001, 'constant', 0., i, 5) for i in range(5)],
                         [.001] * 5)

    def test_invalid_entropy_schedules_are_rejected(self):
        for start, schedule, minimum in [(-1., 'constant', 0.), (.01, 'unknown', 0.),
                                          (.01, 'cosine', -.001), (.01, 'cosine', .02),
                                          (float('nan'), 'constant', 0.), (.01, 'cosine', float('inf'))]:
            with self.assertRaises(ValueError):
                validate_entropy_coef(start, schedule, minimum)
        with self.assertRaises(ValueError):
            entropy_coef_for_update(.01, 'constant', 0., 1, 1)

    def test_cosine_endpoints_midpoint_monotonicity_and_single_update(self):
        rates = [learning_rate_for_update(3e-4, 'cosine', 1e-5, index, 5) for index in range(5)]
        self.assertAlmostEqual(rates[0], 3e-4)
        self.assertAlmostEqual(rates[2], 1.55e-4)
        self.assertAlmostEqual(rates[-1], 1e-5)
        self.assertTrue(all(a >= b for a, b in zip(rates, rates[1:])))
        self.assertEqual(learning_rate_for_update(3e-4, 'cosine', 0., 0, 1), 3e-4)
        self.assertEqual(learning_rate_for_update(3e-4, 'cosine', 0., 4, 5), 0.)
        self.assertEqual([learning_rate_for_update(3e-4, 'constant', 1e-5, i, 5) for i in range(5)],
                         [3e-4] * 5)

    def test_invalid_settings_are_rejected(self):
        for initial, schedule, minimum in [(0., 'cosine', 0.), (float('inf'), 'constant', 0.),
                                           (3e-4, 'unknown', 0.), (3e-4, 'cosine', -1.),
                                           (3e-4, 'cosine', 1e-3), (3e-4, 'cosine', float('nan'))]:
            with self.subTest(initial=initial, schedule=schedule, minimum=minimum):
                with self.assertRaises(ValueError):
                    validate_learning_rate(initial, schedule, minimum)


class SchedulePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = _scipy_dll_directory()
        cls.context.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None, None, None)

    def test_actual_adam_rate_and_restart_over_new_continuation_budget(self):
        import tensorflow as tf
        from deep_rl_for_swarms.run_multiagent_mappo import train
        metrics = dict(mean_episode_return=0., std_episode_return=0., success_rate=0.,
                       mean_minimum_distance=1., mean_final_distance=2.)
        original_run = tf.Session.run
        optimizer_rates = []
        optimizer_entropy_weights = []

        def observed_run(session, fetches, feed_dict=None, **kwargs):
            # Read the scalar wired into TF1's real Adam apply op, independently
            # of the CSV logging. Each minibatch update must receive that rate.
            if isinstance(fetches, list) and feed_dict is not None and any(
                    getattr(key, 'name', '') == 'learning_rate:0' for key in feed_dict):
                adam_ops = [op for op in session.graph.get_operations()
                            if op.type in ('ApplyAdam', 'ResourceApplyAdam')]
                if adam_ops:
                    optimizer_rates.append(float(original_run(session, adam_ops[0].inputs[5], feed_dict)))
                    weight = session.graph.get_tensor_by_name('entropy_coef:0')
                    optimizer_entropy_weights.append(float(original_run(session, weight, feed_dict)))
                    # Prove the real Adam update depends on this placeholder,
                    # rather than merely checking a fed/logged unused scalar.
                    pending, seen = [adam_ops[0]], set()
                    while pending:
                        op = pending.pop()
                        if op in seen:
                            continue
                        seen.add(op)
                        pending.extend(tensor.op for tensor in op.inputs)
                        pending.extend(op.control_inputs)
                    self.assertIn(weight.op, seen)
            return original_run(session, fetches, feed_dict=feed_dict, **kwargs)

        def log_rows(directory):
            with (directory / 'progress.csv').open(newline='') as stream:
                return list(csv.DictReader(stream))

        with tempfile.TemporaryDirectory(prefix='mappo_schedule_tests_') as directory:
            with patch('deep_rl_for_swarms.rl_algo.mappo._evaluate', return_value=metrics), \
                    patch.object(tf.Session, 'run', observed_run):
                source = Path(train(10, directory, rollout_steps=4, minibatch_steps=2, epochs=2,
                                    eval_episodes=1, test=False, learning_rate_schedule='cosine',
                                    min_learning_rate=1e-4, entropy_coef=.01,
                                    entropy_coef_schedule='cosine', min_entropy_coef=.001))
                first_rates = list(optimizer_rates)
                first_weights = list(optimizer_entropy_weights)
                optimizer_rates[:] = []
                optimizer_entropy_weights[:] = []
                continued = Path(resume_training(source / '10', 10, test=False,
                                                 learning_rate=2e-4, min_learning_rate=5e-5,
                                                 capture_bonus=100., entropy_coef=.02, min_entropy_coef=.002))
                resumed_rates = list(optimizer_rates)
                resumed_weights = list(optimizer_entropy_weights)
                inherited = Path(resume_training(continued / '20', 4, test=False))
            np.testing.assert_allclose(first_rates, [3e-4] * 4 + [2e-4] * 4 + [1e-4] * 2, rtol=1e-6)
            np.testing.assert_allclose(resumed_rates, [2e-4] * 4 + [1.25e-4] * 4 + [5e-5] * 2, rtol=1e-6)
            np.testing.assert_allclose(first_weights, [.01] * 4 + [.0055] * 4 + [.001] * 2, rtol=1e-6)
            np.testing.assert_allclose(resumed_weights, [.02] * 4 + [.011] * 4 + [.002] * 2, rtol=1e-6)
            np.testing.assert_allclose([float(r['LearningRate']) for r in log_rows(source)],
                                       [3e-4, 2e-4, 1e-4])
            np.testing.assert_allclose([float(r['LearningRate']) for r in log_rows(continued)],
                                       [2e-4, 1.25e-4, 5e-5])
            self.assertEqual(float(log_rows(inherited)[0]['LearningRate']), 2e-4)
            self.assertEqual(float(log_rows(inherited)[0]['EntropyCoef']), .02)
            np.testing.assert_allclose([float(r['EntropyCoef']) for r in log_rows(source)], [.01, .0055, .001])
            np.testing.assert_allclose([float(r['EntropyCoef']) for r in log_rows(continued)], [.02, .011, .002])
            config = json.loads((continued / 'config.json').read_text())
            self.assertEqual(config['training']['learning_rate_schedule'], 'cosine')
            self.assertEqual(config['reward']['capture_bonus'], 100.)
            self.assertEqual(config['learning_rate_schedule_runtime']['planned_updates'], 3)
            self.assertEqual(config['training']['entropy_coef_schedule'], 'cosine')
            self.assertEqual(config['entropy_coef_schedule_runtime']['planned_updates'], 3)
            original = tf.train.NewCheckpointReader(str(source / '10/model'))
            np.testing.assert_allclose(
                [float(log_rows(source)[-1]['ActionStd1']), float(log_rows(source)[-1]['ActionStd2'])],
                np.exp(original.get_tensor('mappo_policy/pol/logstd')).ravel(), rtol=1e-6)
            baseline = tf.train.NewCheckpointReader(str(continued / '10/model'))
            final = tf.train.NewCheckpointReader(str(continued / '20/model'))
            self.assertEqual(original.get_variable_to_shape_map(), baseline.get_variable_to_shape_map())
            for name in original.get_variable_to_shape_map():
                np.testing.assert_array_equal(original.get_tensor(name), baseline.get_tensor(name))
            self.assertTrue(any(not np.array_equal(baseline.get_tensor(n), final.get_tensor(n))
                                for n in baseline.get_variable_to_shape_map() if '/Adam' in n))
            legacy = resolve_checkpoint(source / '10')
            legacy['config']['training'].pop('learning_rate_schedule')
            legacy['config']['training'].pop('min_learning_rate')
            legacy['config']['training'].pop('entropy_coef_schedule')
            legacy['config']['training'].pop('min_entropy_coef')
            with patch('deep_rl_for_swarms.mappo_tools.resolve_checkpoint', return_value=legacy), \
                    patch('deep_rl_for_swarms.run_multiagent_mappo.train', return_value='checked') as runner:
                resume_training(source / '10', 10, learning_rate_schedule='cosine', min_learning_rate=1e-5,
                                entropy_coef_schedule='cosine', min_entropy_coef=.001)
                changes = runner.call_args[1]['resume']['continuation']['training_overrides']
                self.assertEqual(changes['learning_rate_schedule'], {'from': 'constant', 'to': 'cosine'})
                self.assertEqual(changes['min_learning_rate'], {'from': 0., 'to': 1e-5})
                self.assertEqual(changes['entropy_coef_schedule'], {'from': 'constant', 'to': 'cosine'})
                self.assertEqual(changes['min_entropy_coef'], {'from': 0., 'to': .001})
            before = set(Path(directory).iterdir())
            with self.assertRaises(ValueError):
                resume_training(source / '10', 10, min_learning_rate=1.)
            with self.assertRaises(ValueError):
                resume_training(source / '10', 10, min_entropy_coef=.1)
            self.assertEqual(set(Path(directory).iterdir()), before)


if __name__ == '__main__':
    unittest.main()
