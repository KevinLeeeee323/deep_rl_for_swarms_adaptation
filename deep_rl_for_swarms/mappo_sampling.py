"""CPU environment processes; inference and all gradient updates stay in the parent."""

import multiprocessing
import traceback

import numpy as np


def global_state(env):
    poses = env.world.agent_states[:, :3]
    velocities = np.vstack([agent.state.p_vel for agent in env.agents])
    state = np.column_stack((poses[:, :2] / env.world_size,
                             np.sin(poses[:, 2]), np.cos(poses[:, 2]), velocities))
    prey = np.empty(0) if env.world.landmark_states is None else (env.world.landmark_states / env.world_size).ravel()
    return np.concatenate((state.ravel(), prey, [env.timestep / env.timestep_limit]))


def trajectory_advantages(rewards, values, dones, bootstraps, env_ids, gamma, lam):
    """Reverse GAE within each environment, including a partial final rollout."""
    advantages = np.empty_like(rewards)
    next_values = np.array(bootstraps, copy=True)
    gae = np.zeros(len(next_values))
    for index in reversed(range(len(rewards))):
        env_id = env_ids[index]
        continuation = 1.0 - dones[index]
        delta = rewards[index] + gamma * continuation * next_values[env_id] - values[index]
        gae[env_id] = delta + gamma * lam * continuation * gae[env_id]
        advantages[index] = gae[env_id]
        next_values[env_id] = values[index]
    return advantages


def _environment_worker(connection, settings, capture_bonus, seed):
    env = None
    try:
        from deep_rl_for_swarms.ma_envs.envs.point_envs.pursuit_evasion import PursuitEvasionEnv
        np.random.seed(seed)
        env = PursuitEvasionEnv(capture_bonus=capture_bonus, **settings)
        env.seed(seed)
        observations = env.reset()
        connection.send(('ok', (observations, global_state(env))))
        episode_return, episode_length = 0.0, 0
        while True:
            command, actions = connection.recv()
            if command == 'close':
                break
            if command != 'step':
                raise ValueError('Unknown environment command: {}'.format(command))
            observations, rewards, done, _ = env.step(actions)
            reward = float(np.mean(rewards))
            episode_return += reward
            episode_length += 1
            completed = (episode_return, episode_length) if done else None
            if done:
                observations = env.reset()
                episode_return, episode_length = 0.0, 0
            connection.send(('ok', (observations, global_state(env), reward, done, completed)))
    except EOFError:
        pass
    except BaseException:
        try:
            connection.send(('error', traceback.format_exc()))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        if env is not None:
            env.close()
        connection.close()


class ParallelSampler:
    """Synchronous environment stepping and batched policy calls; no worker TF state."""

    def __init__(self, settings, capture_bonus, seed, num_envs):
        self.connections, self.processes = [], []
        self.observations, self.states = [], []
        self.num_envs = num_envs
        self.seeds = [(seed + index) % 2**32 for index in range(num_envs)]
        self.cursor = 0
        context = multiprocessing.get_context('spawn')
        from deep_rl_for_swarms.mappo_eval_pool import _child_environment
        try:
            with _child_environment():
                for worker_seed in self.seeds:
                    parent, child = context.Pipe()
                    process = context.Process(target=_environment_worker,
                                              args=(child, settings, capture_bonus, worker_seed), daemon=True)
                    self.connections.append(parent)
                    self.processes.append(process)
                    process.start()
                    child.close()
                for connection in self.connections:
                    observations, state = self._receive(connection)
                    self.observations.append(observations)
                    self.states.append(state)
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _receive(connection):
        if not connection.poll(120):
            raise RuntimeError('Environment worker did not respond within 120 seconds.')
        try:
            status, value = connection.recv()
        except EOFError as error:
            raise RuntimeError('Environment worker exited unexpectedly.') from error
        if status != 'ok':
            raise RuntimeError('Environment worker failed:\n' + value)
        return value

    def collect(self, count, act):
        rows, env_ids, episode_returns, episode_lengths = [], [], [], []
        while len(rows) < count:
            active = [(self.cursor + i) % self.num_envs for i in range(min(self.num_envs, count - len(rows)))]
            obs = np.asarray([self.observations[i] for i in active])
            states = np.asarray([self.states[i] for i in active])
            actions, logp, values = act(np.vstack(obs), states)
            actions = np.asarray(actions).reshape(len(active), len(obs[0]), -1)
            logp = np.asarray(logp).reshape(len(active), len(obs[0]))
            for position, env_id in enumerate(active):
                self.connections[env_id].send(('step', actions[position]))
            for position, env_id in enumerate(active):
                next_obs, next_state, reward, done, completed = self._receive(self.connections[env_id])
                rows.append((obs[position], states[position], actions[position], logp[position],
                             values[position], reward, done))
                env_ids.append(env_id)
                self.observations[env_id], self.states[env_id] = next_obs, next_state
                if completed is not None:
                    episode_returns.append(completed[0])
                    episode_lengths.append(completed[1])
            self.cursor = (active[-1] + 1) % self.num_envs
        arrays = tuple(np.asarray(column, dtype=np.float32) for column in zip(*rows))
        return arrays, np.asarray(env_ids), episode_returns, episode_lengths

    def close(self):
        for connection in self.connections:
            try:
                connection.send(('close', None))
            except (BrokenPipeError, EOFError, OSError):
                pass
        for process in self.processes:
            if process.pid is not None:
                process.join(timeout=3)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=3)
        for connection in self.connections:
            connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
