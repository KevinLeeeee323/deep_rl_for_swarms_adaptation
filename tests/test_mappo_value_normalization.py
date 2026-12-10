"""Normalization invariants, optimizer coordinates and checkpoint integration."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tensorflow as tf
from deep_rl_for_swarms.mappo_value_normalization import ValueNormalizer, clipped_gradients


class ValueNormalizationTests(unittest.TestCase):
    def test_separate_clipping_does_not_shrink_small_actor_for_large_critic(self):
        with tf.Graph().as_default(), tf.Session() as session:
            gradients = [tf.constant([.3]), tf.constant([30.])]
            joint = session.run(clipped_gradients(gradients, 1, 'joint'))
            separate = session.run(clipped_gradients(gradients, 1, 'separate'))
            self.assertAlmostEqual(float(joint[0][0]), .3*.5/np.hypot(.3,30.), places=7)
            self.assertAlmostEqual(float(separate[0][0]), .3, places=7)
            self.assertAlmostEqual(float(separate[1][0]), .5, places=7)

    def test_running_moments_preserve_raw_predictions_and_adam_coordinates(self):
        with tf.Graph().as_default(), tf.Session() as session:
            w = tf.get_variable('w', initializer=[[2.]])
            b = tf.get_variable('b', initializer=[3.])
            hidden = tf.get_variable('hidden', initializer=[1.])
            normalizer = ValueNormalizer(w, b)
            output = normalizer.denormalize(tf.matmul([[4.]], w) + b)
            optimizer = tf.train.AdamOptimizer(.01)
            optimizer.minimize(tf.reduce_sum(w*w) + tf.reduce_sum(b*b) + tf.reduce_sum(hidden*hidden))
            normalizer.bind_optimizer([w, b, hidden], optimizer)
            session.run(tf.global_variables_initializer())
            for variable in [w, b, hidden]:
                for slot in ['m', 'v']:
                    session.run(tf.assign(optimizer.get_slot(variable, slot), tf.ones_like(variable)))
            before = session.run(output)
            mean, std, count = normalizer.update(session, [-4., -2., 2., 4.])
            self.assertAlmostEqual(mean, 0.)
            self.assertAlmostEqual(std, np.sqrt(10.))
            self.assertEqual(count, 4)
            np.testing.assert_allclose(session.run(output), before, atol=1e-5)
            self.assertAlmostEqual(float(session.run(optimizer.get_slot(w, 'm'))[0, 0]), 1/np.sqrt(10), places=6)
            self.assertAlmostEqual(float(session.run(optimizer.get_slot(hidden, 'v'))[0]), .01, places=6)
            mean, std, count = normalizer.update(session, [10., 12.])
            self.assertAlmostEqual(mean, np.mean([-4., -2., 2., 4., 10., 12.]))
            self.assertAlmostEqual(std, np.std([-4., -2., 2., 4., 10., 12.]))
            self.assertEqual(count, 6)
            np.testing.assert_allclose(session.run(output), before, atol=1e-5)
            for targets in [[], [float('nan')]]:
                with self.assertRaises(ValueError): normalizer.update(session, targets)

    def test_all_four_modes_restore_legacy_and_normalized_resume_restores_all_state(self):
        from deep_rl_for_swarms.run_multiagent_mappo import train
        from deep_rl_for_swarms.mappo_tools import resume_training
        score = dict(mean_episode_return=0., std_episode_return=0., success_rate=0.,
                     mean_minimum_distance=1., mean_final_distance=2.)
        with tempfile.TemporaryDirectory() as folder, patch(
                'deep_rl_for_swarms.rl_algo.mappo._evaluate', return_value=score):
            source = Path(train(8, folder, rollout_steps=8, minibatch_steps=4,
                                epochs=1, test=False, eval_episodes=1))
            original = tf.train.NewCheckpointReader(str(source/'8/model'))
            names = original.get_variable_to_shape_map()
            for clipping, normalization in [('joint','none'), ('separate','none'),
                                             ('joint','popart'), ('separate','popart')]:
                run = Path(resume_training(source/'8', 8, test=False,
                           gradient_clipping=clipping, value_normalization=normalization))
                baseline = tf.train.NewCheckpointReader(str(run/'8/model'))
                for name in names:
                    np.testing.assert_array_equal(original.get_tensor(name), baseline.get_tensor(name))
                final = tf.train.NewCheckpointReader(str(run/'16/model'))
                for group in ['mappo_policy/pol/', 'central_critic/']:
                    self.assertTrue(any(not np.array_equal(original.get_tensor(n),final.get_tensor(n))
                                        for n in names if n.startswith(group) and '/Adam' not in n))
                if normalization == 'popart':
                    self.assertEqual(float(final.get_tensor('value_normalizer/count')), 8.)
                    continued = Path(resume_training(run/'16', 4, test=False))
                    saved = tf.train.NewCheckpointReader(str(continued/'16/model'))
                    for name in final.get_variable_to_shape_map():
                        np.testing.assert_array_equal(final.get_tensor(name), saved.get_tensor(name))
                    with self.assertRaises(ValueError):
                        resume_training(run/'16', 4, test=False, value_normalization='none')
                cfg = json.loads((run/'config.json').read_text())
                self.assertEqual(cfg['training']['gradient_clipping'], clipping)
                self.assertEqual(cfg['training']['value_normalization'], normalization)


if __name__ == '__main__':
    unittest.main()
