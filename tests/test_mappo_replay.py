"""Replay policy-age screening, fixed update budget and checkpoint integration."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from deep_rl_for_swarms.mappo_replay import (
    RecentRolloutReplay, RolloutBatch, joint_ratio_divergence,
    replay_minibatches, validate_replay)
from deep_rl_for_swarms.mappo_tools import _scipy_dll_directory, resolve_checkpoint, resume_training


def make_batch(identifier, count=4, agents=2):
    return RolloutBatch(np.full((count, agents, 3), identifier),
                        np.full((count, 3), identifier),
                        np.full((count, agents, 2), identifier),
                        np.zeros((count, agents)),
                        np.arange(count) + identifier,
                        np.arange(count) + 10 * identifier)


class ReplayMathTests(unittest.TestCase):
    def test_capacity_snapshots_and_frozen_collection_targets(self):
        old = make_batch(1)
        original_targets = old.returns.copy()
        replay = RecentRolloutReplay(2)
        replay.add(make_batch(0))
        replay.add(old)
        replay.add(make_batch(2))
        pooled, metrics = replay.select(lambda obs, actions: np.zeros(obs.shape[:2]))
        self.assertEqual(metrics['ReplayBufferBatches'], 2)
        self.assertEqual(metrics['ReplayActiveBatches'], 2)
        self.assertEqual(metrics['ReplayHistoricalSteps'], 4)
        np.testing.assert_array_equal(pooled.states[:, 0], [2] * 4 + [1] * 4)
        np.testing.assert_array_equal(pooled.returns[4:], original_targets)
        np.testing.assert_array_equal(pooled.advantages[4:], old.advantages)
        np.testing.assert_array_equal(pooled.log_probs[4:], old.log_probs)
        self.assertFalse(pooled.returns.flags.writeable)
        original = np.arange(4, dtype=np.float32)
        batch = RolloutBatch(old.observations, old.states, old.actions, old.log_probs, original, original)
        original[:] = -100
        np.testing.assert_array_equal(batch.advantages, np.arange(4))

    def test_joint_team_ratio_rejects_small_changes_accumulated_over_agents(self):
        replay = RecentRolloutReplay(2, .1)
        replay.add(make_batch(1, agents=10))
        replay.add(make_batch(2, agents=10))
        # Each marginal moves only 2%, but the team's joint ratio moves 21.9%.
        pooled, metrics = replay.select(lambda obs, actions: np.full(obs.shape[:2], np.log(1.02)))
        self.assertAlmostEqual(metrics['ReplayMaxJointRatioDeviation'], 1.02 ** 10 - 1, places=6)
        self.assertEqual(metrics['ReplayRejectedBatches'], 1)
        self.assertEqual(metrics['ReplayActiveBatches'], 1)
        self.assertEqual(pooled.count, 4)
        np.testing.assert_array_equal(pooled.states[:, 0], np.full(4, 2))

    def test_rejected_batch_does_not_hide_eligible_batch_and_nonfinite_is_rejected(self):
        replay = RecentRolloutReplay(3, .1)
        for identifier in (1, 2, 3):
            replay.add(make_batch(identifier))

        def logp(obs, actions):
            return np.full(obs.shape[:2], 10. if obs[0, 0, 0] == 1 else np.log(1.01))

        pooled, metrics = replay.select(logp)
        self.assertEqual(metrics['ReplayRejectedBatches'], 1)
        np.testing.assert_array_equal(pooled.states[:, 0], [3] * 4 + [2] * 4)
        self.assertLessEqual(metrics['ReplayMaxActiveJointRatioDeviation'], .1)
        for value in (float('nan'), float('inf'), 1e10):
            self.assertEqual(joint_ratio_divergence(np.full((2, 10), value), np.zeros((2, 10))),
                             float('inf'))
        self.assertEqual(joint_ratio_divergence(np.zeros((2, 10)), np.zeros((2, 10))), 0.)
        with self.assertRaises(ValueError):
            joint_ratio_divergence(np.zeros((2, 10)), np.zeros((2, 2)))

    def test_minibatches_cover_pool_once_without_extra_optimizer_updates(self):
        for current, pooled, size in [(2048, 4096, 64), (1, 2049, 64), (5, 9, 3), (7, 7, 3)]:
            batches = replay_minibatches(pooled, current, size)
            self.assertEqual(len(batches), (current + size - 1) // size)
            np.testing.assert_array_equal(np.sort(np.concatenate(batches)), np.arange(pooled))
            self.assertTrue(all(len(batch) > 0 for batch in batches))
        state = np.random.get_state()
        expected_order = np.random.permutation(7)
        np.random.set_state(state)
        actual = replay_minibatches(7, 7, 3)
        for batch, expected in zip(actual, [expected_order[:3], expected_order[3:6], expected_order[6:]]):
            np.testing.assert_array_equal(batch, expected)

    def test_invalid_settings_and_empty_selection(self):
        for settings in [('dqn', 2, .1), ('amber', 0, .1), ('amber', 1.5, .1),
                         ('amber', True, .1), ('none', 2, float('nan')),
                         ('amber', 2, -1.), ('amber', 2, 1.1)]:
            with self.assertRaises(ValueError):
                validate_replay(*settings)
        with self.assertRaises(ValueError):
            RecentRolloutReplay().select(lambda *_: None)


class ReplayPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dll = _scipy_dll_directory()
        cls.dll.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.dll.__exit__(None, None, None)

    def test_real_reuse_partial_rollout_restoration_defaults_and_inheritance(self):
        import tensorflow as tf
        from deep_rl_for_swarms.run_multiagent_mappo import train
        metrics = dict(mean_episode_return=0., std_episode_return=0., success_rate=0.,
                       mean_minimum_distance=1., mean_final_distance=2.)

        def read_config(path):
            return json.loads((path / 'config.json').read_text(encoding='utf-8'))

        def rows(path):
            with (path / 'progress.csv').open(newline='') as source:
                return list(csv.DictReader(source))

        with tempfile.TemporaryDirectory(prefix='mappo_replay_tests_') as directory:
            with patch('deep_rl_for_swarms.rl_algo.mappo._evaluate', return_value=metrics):
                source = Path(train(4, directory, rollout_steps=4, minibatch_steps=3,
                                    epochs=2, eval_episodes=1, test=False))
                options = dict(test=False, seed=7, learning_rate=1e-5)
                normal = Path(resume_training(source / '4', 9, replay_mode='none', **options))
                one = Path(resume_training(source / '4', 9, replay_mode='amber',
                                           replay_max_batches=1, **options))
                replay = Path(resume_training(source / '4', 9, replay_mode='amber',
                                              replay_max_batches=2, replay_max_divergence=1., **options))
                chained = Path(resume_training(replay / '13', 4, test=False))

            # Real actor/critic/Adam tensors restore, and capacity one matches
            # existing MAPPO exactly, including random shuffle and partial tail.
            original = tf.train.NewCheckpointReader(str(source / '4/model'))
            baseline = tf.train.NewCheckpointReader(str(replay / '4/model'))
            plain_final = tf.train.NewCheckpointReader(str(normal / '13/model'))
            one_final = tf.train.NewCheckpointReader(str(one / '13/model'))
            replay_final = tf.train.NewCheckpointReader(str(replay / '13/model'))
            self.assertEqual(original.get_variable_to_shape_map(), baseline.get_variable_to_shape_map())
            for name in original.get_variable_to_shape_map():
                np.testing.assert_array_equal(original.get_tensor(name), baseline.get_tensor(name))
                np.testing.assert_array_equal(plain_final.get_tensor(name), one_final.get_tensor(name),
                                              err_msg='Capacity-one replay changed ' + name)
            for group in ('mappo_policy/pol/', 'central_critic/'):
                self.assertTrue(any(not np.array_equal(plain_final.get_tensor(n), replay_final.get_tensor(n))
                                    for n in original.get_variable_to_shape_map()
                                    if n.startswith(group) and '/Adam' not in n))
            replay_rows = rows(replay)
            self.assertEqual([int(r['ReplayActiveBatches']) for r in replay_rows], [1, 2, 2])
            self.assertEqual([int(r['ReplayHistoricalSteps']) for r in replay_rows], [0, 4, 4])
            self.assertEqual([int(r['ReplayTrainingSteps']) for r in replay_rows], [4, 8, 5])
            self.assertEqual([int(r['OptimizerUpdates']) for r in replay_rows], [4, 4, 2])
            self.assertEqual([int(r['TimestepsThisRun']) for r in replay_rows], [4, 8, 9])
            self.assertEqual([int(r['ReplayBufferBatches']) for r in rows(chained)], [1])
            self.assertEqual(read_config(chained)['training']['replay_mode'], 'amber')
            self.assertEqual(read_config(chained)['training']['replay_max_divergence'], 1.)
            self.assertFalse(read_config(chained)['replay_runtime']['buffer_checkpointed'])
            changes = read_config(replay)['continuation']['training_overrides']
            self.assertEqual(changes['replay_mode'], {'from': 'none', 'to': 'amber'})

            legacy = resolve_checkpoint(source / '4')
            for name in ('replay_mode', 'replay_max_batches', 'replay_max_divergence'):
                legacy['config']['training'].pop(name)
            with patch('deep_rl_for_swarms.mappo_tools.resolve_checkpoint', return_value=legacy), \
                    patch('deep_rl_for_swarms.run_multiagent_mappo.train', return_value='checked') as runner:
                resume_training(source / '4', 4, test=False)
                self.assertEqual(runner.call_args[1]['resume']['training']['replay_mode'], 'none')
                resume_training(source / '4', 4, replay_mode='amber', test=False)
                self.assertEqual(runner.call_args[1]['resume']['continuation']['training_overrides']['replay_mode'],
                                 {'from': 'none', 'to': 'amber'})
            before = set(Path(directory).iterdir())
            for options in [dict(replay_mode='dqn'), dict(replay_max_batches=0),
                            dict(replay_max_divergence=float('inf'))]:
                with self.assertRaises(ValueError):
                    resume_training(source / '4', 4, **options)
            self.assertEqual(set(Path(directory).iterdir()), before)


if __name__ == '__main__':
    unittest.main()
