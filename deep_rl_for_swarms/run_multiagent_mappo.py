#!/usr/bin/env python3
import argparse
import datetime
import inspect
import json
import os
import platform
from contextlib import ExitStack

import numpy as np


def train(num_timesteps, log_dir, seed=0, rollout_steps=2048, minibatch_steps=64, epochs=5,
          eval_interval=50_000, eval_episodes=20, eval_seed=10_000,
          test=True, test_seed=30_000, test_scenarios=None, test_episodes=200,
          checkpoint_interval=50_000, resume=None, test_workers=None, capture_bonus=None,
          learning_rate=3e-4, learning_rate_schedule='constant', min_learning_rate=0.0,
          replay_mode='none', replay_max_batches=2, replay_max_divergence=0.1,
          entropy_coef=0.01, test_interval=0,
          entropy_coef_schedule='constant', min_entropy_coef=0.0, num_envs=1, device='cpu',
          gradient_clipping='joint', value_normalization='none'):
    from deep_rl_for_swarms.mappo_eval_pool import evaluation_workers
    from deep_rl_for_swarms.mappo_tools import reward_settings, validate_test_interval
    from deep_rl_for_swarms.mappo_schedules import validate_entropy_coef, validate_learning_rate
    from deep_rl_for_swarms.mappo_replay import validate_replay
    validate_learning_rate(learning_rate, learning_rate_schedule, min_learning_rate)
    validate_replay(replay_mode, replay_max_batches, replay_max_divergence)
    validate_test_interval(test_interval)
    validate_entropy_coef(entropy_coef, entropy_coef_schedule, min_entropy_coef)
    test_workers = evaluation_workers(test_workers)
    if not isinstance(num_envs, int) or isinstance(num_envs, bool) or not 1 <= num_envs <= rollout_steps:
        raise ValueError('num_envs must be between 1 and rollout_steps.')
    if device not in ('cpu', 'gpu'):
        raise ValueError('device must be cpu or gpu.')
    if device == 'gpu':
        os.environ.setdefault('NVIDIA_TF32_OVERRIDE', '0')
    reward = reward_settings(resume['config'] if resume is not None else None, capture_bonus)
    import tensorflow as tf
    if device == 'gpu' and not tf.test.is_built_with_cuda():
        raise ValueError('GPU requested but this TensorFlow build has no CUDA support. Use .venv-gpu.')
    from deep_rl_for_swarms.common import logger
    from deep_rl_for_swarms.common import tf_util as U
    from deep_rl_for_swarms.ma_envs.envs.point_envs.pursuit_evasion import PursuitEvasionEnv
    from deep_rl_for_swarms.rl_algo import mappo
    mappo.validate_update_options(gradient_clipping, value_normalization)

    np.random.seed(seed)
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    log_dir = os.path.join(log_dir, '{}_{}steps'.format(timestamp, num_timesteps))
    os.makedirs(log_dir, exist_ok=False)
    env_settings = dict(nr_pursuers=10, nr_evaders=1, obs_mode='sum_obs_no_ori',
                        comm_radius=200 * np.sqrt(2), world_size=100,
                        distance_bins=8, bearing_bins=8, torus=True,
                        dynamics='unicycle')
    if resume is not None:
        env_settings = resume['config']['environment_settings'].copy()
    env = PursuitEvasionEnv(capture_bonus=reward['capture_bonus'], **env_settings)
    eval_env = None
    try:
        eval_env = PursuitEvasionEnv(capture_bonus=reward['capture_bonus'], **env_settings)
        suite_path = None
        if test:
            from deep_rl_for_swarms.common.mappo_evaluation import load_scenarios
            if set(range(test_seed, test_seed + test_episodes)).intersection(range(eval_seed, eval_seed + eval_episodes)):
                raise ValueError('Test seeds must differ from evaluation seeds.')
            suite, suite_path = load_scenarios(env_settings, test_seed, test_episodes, test_scenarios)
            for scene in suite['scenarios']:
                eval_env.reset(initial_state=scene['initial_state'])
        algorithm_settings = {
            name: parameter.default
            for name, parameter in inspect.signature(mappo.learn).parameters.items()
            if parameter.default is not inspect.Parameter.empty
            and name not in ('eval_env', 'resume_checkpoint', 'initial_timesteps', 'sampler')
        }
        algorithm_settings.update(rollout_steps=rollout_steps, minibatch_steps=minibatch_steps,
                                  epochs=epochs, eval_interval=eval_interval,
                                  eval_episodes=eval_episodes, eval_seed=eval_seed,
                                  checkpoint_interval=checkpoint_interval,
                                  learning_rate=learning_rate, learning_rate_schedule=learning_rate_schedule,
                                  entropy_coef=entropy_coef, entropy_coef_schedule=entropy_coef_schedule,
                                  min_entropy_coef=min_entropy_coef,
                                  min_learning_rate=min_learning_rate,
                                  replay_mode=replay_mode, replay_max_batches=replay_max_batches,
                                  replay_max_divergence=replay_max_divergence, num_envs=num_envs,
                                  gradient_clipping=gradient_clipping, value_normalization=value_normalization)
        if resume is not None:
            algorithm_settings.update(resume['training'])
        planned_updates = (num_timesteps + rollout_steps - 1) // rollout_steps
        config = {
            'algorithm': 'MAPPO', 'environment': 'PursuitEvasionEnv',
            'started_at': datetime.datetime.now().astimezone().isoformat(),
            'run_directory': os.path.abspath(log_dir),
            'num_timesteps': num_timesteps, 'seed': seed,
            'environment_settings': env_settings, 'training': algorithm_settings, 'reward': reward,
            'replay_runtime': {
                'experimental': algorithm_settings['replay_mode'] == 'amber',
                'method': 'AMBER-inspired recent-rollout replay for the existing MAPPO loss',
                'reference': 'https://arxiv.org/abs/1710.04423',
                'capacity_includes_current_rollout': True,
                'batch_filter': 'mean(abs(exp(sum_agents(current_logp - behavior_logp)) - 1))',
                'screening_time': 'before each rollout update; always retain current rollout',
                'targets': 'raw GAE and critic returns frozen at collection; normalize advantages over active pool',
                'minibatches': 'grow with active data; keep current-only optimizer update count',
                'resume_policy': 'empty in-memory buffer; collect new data with this run reward',
                'buffer_checkpointed': False,
                'limitations': 'recency filtering does not fully correct off-policy state distributions or stale GAE'},
            'learning_rate_schedule_runtime': {
                'progress_basis': 'rollout_update_index / max(planned_updates - 1, 1)',
                'planned_updates': planned_updates, 'within_update': 'constant across all epochs and minibatches',
                'resume_policy': 'restart over new budget from configured learning_rate; Adam state is restored',
                'periodic_restarts': False},
            'entropy_coef_schedule_runtime': {
                'progress_basis': 'rollout_update_index / max(planned_updates - 1, 1)',
                'planned_updates': planned_updates,
                'within_update': 'constant across all epochs and minibatches',
                'resume_policy': 'restart over new budget from configured entropy_coef; policy variance is restored',
                'controls': 'entropy regularization weight; action standard deviation remains learned'},
            'environment_runtime': {'timestep_limit': env.timestep_limit,
                                    'capture_radius': env.capture_radius,
                                    'world_dt': env.world.dt, 'action_repeat': env.world.action_repeat,
                                    'observation_shape': [int(size) for size in env.observation_space.shape],
                                    'action_shape': [int(size) for size in env.action_space.shape],
                                    'pursuer_max_linear_velocity': env.agents[0].max_lin_velocity,
                                    'pursuer_max_angular_velocity': env.agents[0].max_ang_velocity,
                                    'evader_max_speed': env.world.scripted_agents[0].max_speed,
                                    'observation_radius': env.obs_radius,
                                    'action_low': env.action_space.low.tolist(),
                                    'action_high': env.action_space.high.tolist()},
            'network': {'actor_hidden_sizes': [64], 'embedding_sizes': [64],
                        'critic_hidden_sizes': [64], 'gradient_clip_norm': 0.5,
                        'activation': 'relu', 'layer_norm': False,
                        'action_distribution': 'diagonal_gaussian',
                        'gaussian_fixed_var': True,
                        'critic_state': 'pursuer poses and velocities, evader position, episode progress',
                        'critic_state_size': env.nr_agents * 6 + env.nr_evaders * 2 + 1,
                        'value_loss_coefficient': 0.5,
                        'advantage_normalization_epsilon': 1e-8},
            'optimizer': {'name': 'Adam', 'beta1': 0.9, 'beta2': 0.999, 'epsilon': 1e-8},
            'update_runtime': {
                'gradient_clipping': algorithm_settings['gradient_clipping'],
                'gradient_clip_norm': 0.5,
                'optimizer': 'one Adam; per-parameter slots; same learning rate',
                'value_normalization': algorithm_settings['value_normalization'],
                'statistics': 'cumulative Welford moments on fresh raw GAE targets; once per rollout',
                'normalization_std_floor': 0.01,
                'output_preservation': 'affine critic head conversion; raw V unchanged at statistics updates',
                'adam_moments': 'rescale critic slots with normalized-loss gradient coordinates',
                'gae_values': 'denormalized raw reward units',
                'critic_parameter_delta': 'optimizer-only; excludes normalization coordinate conversion'},
            'sampling_runtime': {
                'num_envs': num_envs, 'backend': 'spawn_processes' if num_envs > 1 else 'serial',
                'rollout_steps_scope': 'total environment transitions across all environments',
                'per_env_steps_per_full_rollout': {'minimum': rollout_steps // num_envs,
                                                   'maximum': (rollout_steps + num_envs - 1) // num_envs},
                'inference': 'one parent session; batch all active environments',
                'updates': 'synchronous centralized PPO/Adam; no worker gradients',
                'policy_version': 'frozen during all rollout collection; update only after every active environment returns',
                'sampling_update_overlap': False,
                'gae': 'independent per environment; bootstrap partial trajectories',
                'worker_seeds': [(seed + i) % 2**32 for i in range(num_envs)] if num_envs > 1 else [seed]},
            'test': {'enabled': test, 'purpose': 'checkpoint_selection',
                     'episodes': test_episodes, 'seed': test_seed,
                     'scenarios_path': str(suite_path) if suite_path is not None else None,
                     'models': 'all_saved' if test_interval == 0 else 'interval',
                     'checkpoint_interval': test_interval,
                     'always_include': ['earliest_saved', 'latest_saved'],
                     'max_episode_steps': 1024,
                     'artifacts': False, 'actions': 'policy_mean', 'workers': test_workers},
            'checkpoint_policy': {'retained_models': ['periodic', 'monitor_best', 'final', 'resume_baseline'],
                                  'checkpoint_interval': checkpoint_interval,
                                  'selection_metric': ['success_rate', 'mean_minimum_distance', 'mean_final_distance'],
                                  'selection_order': ['descending', 'ascending', 'ascending'],
                                  'best_alias': 'highest_monitor_mean_return',
                                  'selected_alias': 'best_post_training_validation_rank',
                                  'eval_actions': 'policy_mean'},
            'runtime': {'python': platform.python_version(), 'numpy': np.__version__,
                        'tensorflow': tf.__version__, 'processes': num_envs + 1 if num_envs > 1 else 1,
                        'device': device, 'tensorflow_cuda_build': tf.test.is_built_with_cuda(),
                        'nvidia_tf32_override': os.environ.get('NVIDIA_TF32_OVERRIDE'),
                        'tensorflow_intra_op_threads': 1, 'tensorflow_inter_op_threads': 1},
        }
        if resume is not None:
            from deep_rl_for_swarms.mappo_tools import validate_environment
            validate_environment(resume['config'], env, allow_reward_change=True)
            config['continuation'] = resume['continuation']
        with open(os.path.join(log_dir, 'config.json'), 'w', encoding='utf-8') as output:
            json.dump(config, output, indent=2, ensure_ascii=False, allow_nan=False)
        with ExitStack() as resources, tf.Graph().as_default(), U.make_session(num_cpu=1, device=device) as session:
            devices = session.list_devices()
            if device == 'gpu' and not any(d.device_type == 'GPU' for d in devices):
                raise ValueError('GPU requested but no GPU is available to TensorFlow.')
            config['runtime']['devices'] = [d.name for d in devices]
            with open(os.path.join(log_dir, 'config.json'), 'w', encoding='utf-8') as output:
                json.dump(config, output, indent=2, ensure_ascii=False, allow_nan=False)
            sampler = None
            if num_envs > 1:
                from deep_rl_for_swarms.mappo_sampling import ParallelSampler
                sampler = resources.enter_context(ParallelSampler(env_settings, reward['capture_bonus'], seed, num_envs))
            tf.set_random_seed(seed)
            with logger.scoped_configure(dir=log_dir, format_strs=['stdout', 'csv']):
                mappo.learn(
                    env, session, num_timesteps, logger.get_dir(),
                    eval_env=eval_env,
                    resume_checkpoint=resume['checkpoint'] if resume is not None else None,
                    initial_timesteps=resume['step'] if resume is not None else 0,
                    sampler=sampler,
                    **algorithm_settings)
        if test:
            from deep_rl_for_swarms.mappo_tools import test_all_checkpoints
            result = test_all_checkpoints(log_dir, test_seed=test_seed, test_episodes=test_episodes,
                                           test_scenarios=str(suite_path), workers=test_workers,
                                           test_interval=test_interval)
            print('Post-training validation report: {}'.format(result['output_dir']), flush=True)
        return os.path.abspath(log_dir)
    finally:
        env.close()
        if eval_env is not None:
            eval_env.close()


def main():
    parser = argparse.ArgumentParser(description='Train MAPPO on continuous-control PursuitEvasion.')
    parser.add_argument('--num-timesteps', type=int, default=10_000_000)
    parser.add_argument('--rollout-steps', type=int, default=2048)
    parser.add_argument('--minibatch-steps', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--num-envs', type=int, default=1,
                        help='Parallel CPU environments; rollout-steps is the combined step budget (default: 1).')
    parser.add_argument('--device', choices=['cpu', 'gpu'], default='cpu',
                        help='TensorFlow learner device; GPU requires the separate NVIDIA TF1 environment.')
    parser.add_argument('--gradient-clipping', choices=['joint', 'separate'], default='joint')
    parser.add_argument('--value-normalization', choices=['none', 'popart'], default='none')
    parser.add_argument('--eval-interval', type=int, default=50_000,
                        help='Training steps between evaluations, rounded up to an update boundary.')
    parser.add_argument('--eval-episodes', type=int, default=20)
    parser.add_argument('--eval-seed', type=int, default=10_000,
                        help='First seed in the fixed sequence of evaluation episode seeds.')
    parser.add_argument('--no-test', dest='test', action='store_false',
                        help='Skip automatic ranking of all saved models on 200 scenarios (default: enabled).')
    parser.add_argument('--test-seed', type=int, default=30_000)
    parser.add_argument('--test-episodes', type=int, default=200)
    parser.add_argument('--test-scenarios', help='Reusable JSON validation suite matching the test seed/count.')
    parser.add_argument('--test-workers', type=int,
                        help='Post-training CPU evaluation processes (default: up to 32 on Linux, 8 elsewhere); 1 runs serially.')
    parser.add_argument('--test-interval', type=int, default=0,
                        help='Post-training candidate spacing in NEW environment steps; 0 tests all saved models. '
                             'Always include earliest/latest checkpoints; does not run large tests during training.')
    parser.add_argument('--capture-bonus', type=float, default=0.0,
                        help='Shared bonus on true capture; 0 keeps legacy rewards, 1 adds a terminal +1.')
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    parser.add_argument('--entropy-coef', type=float, default=0.01,
                        help='Nonnegative entropy bonus coefficient (default: 0.01).')
    parser.add_argument('--entropy-coef-schedule', choices=['constant', 'cosine'], default='constant',
                        help='Optional entropy-weight decay over this run; default constant preserves legacy behavior.')
    parser.add_argument('--min-entropy-coef', type=float, default=0.0,
                        help='Final entropy weight with cosine decay (default: 0). Does not set action variance.')
    parser.add_argument('--learning-rate-schedule', choices=['constant', 'cosine'], default='constant',
                        help='Cosine decays from --learning-rate to --min-learning-rate over this run.')
    parser.add_argument('--min-learning-rate', type=float, default=0.0)
    parser.add_argument('--replay-mode', choices=['none', 'amber'], default='none',
                        help='Experimental recent-rollout replay; default none keeps standard MAPPO.')
    parser.add_argument('--replay-max-batches', type=int, default=2,
                        help='Recent rollout capacity INCLUDING current rollout (default: 2).')
    parser.add_argument('--replay-max-divergence', type=float, default=0.1,
                        help='Maximum mean absolute joint importance-ratio deviation for old data (default: 0.1).')
    parser.add_argument('--checkpoint-interval', type=int, default=50_000,
                        help='Keep checkpoints every N new training steps and at the final step.')
    parser.add_argument('--log-dir', default='runs/',
                        help='Parent directory for timestamped training runs (default: runs/).')
    args = parser.parse_args()
    from deep_rl_for_swarms.mappo_schedules import validate_entropy_coef, validate_learning_rate
    from deep_rl_for_swarms.mappo_replay import validate_replay
    from deep_rl_for_swarms.mappo_tools import validate_test_interval
    try:
        validate_learning_rate(args.learning_rate, args.learning_rate_schedule, args.min_learning_rate)
        validate_replay(args.replay_mode, args.replay_max_batches, args.replay_max_divergence)
        validate_test_interval(args.test_interval)
        validate_entropy_coef(args.entropy_coef, args.entropy_coef_schedule, args.min_entropy_coef)
    except ValueError as error:
        parser.error(str(error))
    if args.test_workers is not None and args.test_workers < 1:
        parser.error('--test-workers must be positive')
    if not np.isfinite(args.capture_bonus) or args.capture_bonus < 0:
        parser.error('--capture-bonus must be finite and nonnegative')
    for name in ('num_timesteps', 'rollout_steps', 'minibatch_steps', 'epochs',
                 'eval_interval', 'eval_episodes', 'test_episodes', 'checkpoint_interval'):
        if getattr(args, name) < 1:
            parser.error('--' + name.replace('_', '-') + ' must be positive')
    for name, count in (('seed', 1), ('eval_seed', args.eval_episodes), ('test_seed', args.test_episodes)):
        if not 0 <= getattr(args, name) <= 2**32 - count:
            parser.error('--' + name.replace('_', '-') + ' is outside the supported NumPy seed range')
    from deep_rl_for_swarms.mappo_tools import _scipy_dll_directory
    with _scipy_dll_directory():
        train(**vars(args))


if __name__ == '__main__':
    main()
