"""Independent GAE trajectories, worker lifecycle and real parallel continuation."""
import csv
import json
import multiprocessing
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from deep_rl_for_swarms.mappo_sampling import ParallelSampler, trajectory_advantages


SETTINGS = dict(nr_pursuers=10, nr_evaders=1, obs_mode='sum_obs_no_ori', comm_radius=200 * np.sqrt(2),
                world_size=100, distance_bins=8, bearing_bins=8, torus=True, dynamics='unicycle')
SCORE = dict(mean_episode_return=0., std_episode_return=0., success_rate=0.,
             mean_minimum_distance=1., mean_final_distance=2.)


class ParallelSamplingTests(unittest.TestCase):
    def test_gae_never_crosses_environments_or_terminal_boundaries(self):
        from deep_rl_for_swarms.rl_algo.mappo import _advantages
        ids = np.array([0, 1, 0, 1, 0])
        rewards = np.array([1., 10., 2., 20., 3.], dtype=np.float32)
        values = np.array([.1, 1., .2, 2., .3], dtype=np.float32)
        dones = np.array([0., 0., 1., 0., 0.], dtype=np.float32)
        bootstraps = [.4, 3.]
        result = trajectory_advantages(rewards, values, dones, bootstraps, ids, .99, .98)
        for env_id in (0, 1):
            indices = np.flatnonzero(ids == env_id)
            expected = _advantages(rewards[indices], values[indices], dones[indices],
                                   bootstraps[env_id], .99, .98)
            np.testing.assert_allclose(result[indices], expected, rtol=1e-6)
        self.assertAlmostEqual(result[2], rewards[2] - values[2])

    def test_partial_collection_preserves_exact_budget_rng_and_shuts_down(self):
        random_state = np.random.get_state()
        def act(obs, states):
            return np.zeros((len(obs), 2)), np.zeros(len(obs)), np.zeros(len(states))
        with ParallelSampler(SETTINGS, 1., 5, 2) as sampler:
            processes = list(sampler.processes)
            arrays, ids, _, _ = sampler.collect(5, act)
            self.assertEqual(len(arrays[0]), 5)
            self.assertEqual(ids.tolist(), [0, 1, 0, 1, 0])
            self.assertEqual(sampler.seeds, [5, 6])
            _, ids, _, _ = sampler.collect(3, act)
            self.assertEqual(ids.tolist(), [1, 0, 1])
        self.assertTrue(all(not process.is_alive() for process in processes))
        after = np.random.get_state()
        np.testing.assert_array_equal(random_state[1], after[1])
        self.assertEqual(random_state[2:], after[2:])

    def test_worker_initialization_error_is_reported_without_leaking_processes(self):
        before = {p.pid for p in multiprocessing.active_children()}
        with self.assertRaisesRegex(RuntimeError, 'Environment worker failed'):
            ParallelSampler(dict(invalid_argument=True), 0., 1, 2)
        self.assertEqual({p.pid for p in multiprocessing.active_children()}, before)

    def test_parallel_resume_preserves_old_graph_and_updates_exact_combined_budget(self):
        import tensorflow as tf
        from deep_rl_for_swarms.run_multiagent_mappo import train
        from deep_rl_for_swarms.mappo_tools import resume_training
        with tempfile.TemporaryDirectory(prefix='mappo_parallel_train_') as folder, \
                patch('deep_rl_for_swarms.rl_algo.mappo._evaluate', return_value=SCORE):
            source = Path(train(4, folder, rollout_steps=4, minibatch_steps=2, epochs=1,
                                eval_episodes=1, test=False))
            continued = Path(resume_training(source, 10, num_envs=2, test=False))
            old = tf.train.NewCheckpointReader(str(source / '4/model'))
            restored = tf.train.NewCheckpointReader(str(continued / '4/model'))
            self.assertEqual(old.get_variable_to_shape_map(), restored.get_variable_to_shape_map())
            for name in old.get_variable_to_shape_map():
                np.testing.assert_array_equal(old.get_tensor(name), restored.get_tensor(name))
            updated = tf.train.NewCheckpointReader(str(continued / '14/model'))
            for prefix in ('mappo_policy/pol/', 'central_critic/'):
                self.assertTrue(any(not np.array_equal(old.get_tensor(name), updated.get_tensor(name))
                                    for name in old.get_variable_to_shape_map()
                                    if name.startswith(prefix) and '/Adam' not in name))
            self.assertTrue(any(not np.array_equal(old.get_tensor(name), updated.get_tensor(name))
                                for name in old.get_variable_to_shape_map() if '/Adam' in name))
            config = json.loads((continued / 'config.json').read_text())
            self.assertEqual(config['training']['num_envs'], 2)
            self.assertEqual(config['sampling_runtime']['worker_seeds'], [0, 1])
            self.assertFalse(config['sampling_runtime']['sampling_update_overlap'])
            self.assertEqual(config['continuation']['target_total_timesteps'], 14)
            with (continued / 'progress.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(row['TimestepsThisRun']) for row in rows], [4, 8, 10])
            self.assertEqual([int(row['OptimizerUpdates']) for row in rows], [2, 2, 1])
            chained = Path(resume_training(continued, 2, test=False))
            self.assertEqual(json.loads((chained / 'config.json').read_text())['training']['num_envs'], 2)
            self.assertTrue((chained / '16/model.index').is_file())

    def test_invalid_parallel_budget_and_cpu_only_gpu_request_fail_before_writing(self):
        import tensorflow as tf
        from deep_rl_for_swarms.run_multiagent_mappo import train
        with tempfile.TemporaryDirectory() as folder:
            for invalid in (0, -1, True, 1.5, 5):
                with self.assertRaises(ValueError):
                    train(4, folder, rollout_steps=4, num_envs=invalid, test=False)
            if not tf.test.is_built_with_cuda():
                with self.assertRaisesRegex(ValueError, 'no CUDA support'):
                    train(4, folder, device='gpu', test=False)
            self.assertEqual(list(Path(folder).iterdir()), [])


if __name__ == '__main__':
    unittest.main()
