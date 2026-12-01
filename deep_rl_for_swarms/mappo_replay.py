"""Experimental recent-rollout replay inspired by PPO-AMBER.

Reference: Han and Sung, https://arxiv.org/abs/1710.04423 (sections 4--5).
This adapts its batch selection and fixed update budget to the existing MAPPO
loss. It is not a full off-policy correction or a reproduction of that paper.
"""

from collections import deque
from dataclasses import dataclass, fields
from numbers import Integral

import numpy as np


def validate_replay(mode, max_batches, max_divergence):
    if mode not in ('none', 'amber'):
        raise ValueError('replay_mode must be none or amber.')
    if isinstance(max_batches, bool) or not isinstance(max_batches, Integral) or max_batches < 1:
        raise ValueError('replay_max_batches must be a positive integer, including the current rollout.')
    if not np.isfinite(max_divergence) or not 0 <= max_divergence <= 1:
        raise ValueError('replay_max_divergence must be finite and between zero and one.')


@dataclass(frozen=True)
class RolloutBatch:
    observations: np.ndarray
    states: np.ndarray
    actions: np.ndarray
    log_probs: np.ndarray
    advantages: np.ndarray
    returns: np.ndarray

    def __post_init__(self):
        # Snapshot the generating policy's log probabilities and raw GAE/targets.
        # Later optimization or caller mutation must not rewrite old batches.
        for field in fields(self):
            array = np.array(getattr(self, field.name), dtype=np.float32, copy=True)
            if array.ndim == 0 or not np.all(np.isfinite(array)):
                raise ValueError('Replay arrays must be finite and have a time dimension.')
            array.setflags(write=False)
            object.__setattr__(self, field.name, array)
        if not self.count or any(len(getattr(self, f.name)) != self.count for f in fields(self)):
            raise ValueError('Replay arrays must share a nonempty time dimension.')
        if self.log_probs.ndim != 2 or self.advantages.ndim != 1 or self.returns.ndim != 1:
            raise ValueError('Replay needs per-agent log probabilities and per-step GAE/targets.')
        if (self.observations.ndim < 3 or self.actions.ndim != 3 or self.states.ndim != 2 or
                self.observations.shape[:2] != self.log_probs.shape or
                self.actions.shape[:2] != self.log_probs.shape):
            raise ValueError('Replay observations/actions must keep all agents from each step together.')

    @property
    def count(self):
        return len(self.returns)


def joint_ratio_divergence(current_log_probs, behavior_log_probs):
    """mean(|prod_agents pi_current(a|o)/pi_behavior(a|o) - 1|).

    Check the factorized team's joint action probability, so a modest change in
    every actor is not hidden by averaging marginal ratios. This is a recency
    filter, not a correction for changed state visitation or stale advantages.
    Non-finite/overflowing ratios reject a historical batch instead of hiding it
    behind a numerical clip. Log probabilities refer to the *raw* sampled action.
    """
    current = np.asarray(current_log_probs, dtype=np.float64)
    behavior = np.asarray(behavior_log_probs, dtype=np.float64)
    if current.shape != behavior.shape or current.ndim != 2 or not current.size:
        raise ValueError('Expected matching nonempty [time, agents] log probabilities.')
    if not np.all(np.isfinite(current)) or not np.all(np.isfinite(behavior)):
        return float('inf')
    with np.errstate(over='ignore', invalid='ignore'):
        ratios = np.exp(np.sum(current - behavior, axis=1))
        deviation = np.mean(np.abs(ratios - 1.))
    return float(deviation) if np.isfinite(deviation) else float('inf')


class RecentRolloutReplay:
    def __init__(self, max_batches=2, max_divergence=0.1):
        validate_replay('amber', max_batches, max_divergence)
        self.batches = deque(maxlen=max_batches)
        self.max_divergence = max_divergence

    def add(self, batch):
        self.batches.append(batch)

    def select(self, log_probability):
        """Always use current data; screen each old batch before this update."""
        if not self.batches:
            raise ValueError('Collect the current rollout before selecting replay data.')
        current = self.batches[-1]
        active = [current]
        deviations = []
        accepted_deviations = [0.]
        for batch in list(self.batches)[:-1]:
            deviation = joint_ratio_divergence(
                log_probability(batch.observations, batch.actions), batch.log_probs)
            deviations.append(deviation)
            if deviation <= self.max_divergence:
                active.append(batch)
                accepted_deviations.append(deviation)
        pooled = (current if len(active) == 1 else RolloutBatch(**{
            f.name: np.concatenate([getattr(batch, f.name) for batch in active], axis=0)
            for f in fields(current)}))
        metrics = {
            'ReplayBufferBatches': len(self.batches),
            'ReplayActiveBatches': len(active),
            'ReplayRejectedBatches': len(self.batches) - len(active),
            'ReplayTrainingSteps': pooled.count,
            'ReplayHistoricalSteps': pooled.count - current.count,
            'ReplayMaxJointRatioDeviation': max(deviations, default=0.),
            'ReplayMaxActiveJointRatioDeviation': max(accepted_deviations)}
        return pooled, metrics


def replay_minibatches(pooled_steps, current_steps, minibatch_steps):
    """One shuffled pass, with the same number of updates as current-only PPO.

    Increasing sample count grows each minibatch rather than the optimizer update
    count. Balanced partitions also handle a short final rollout. With no history
    this preserves the existing permutation and minibatch boundaries exactly.
    """
    if not 0 < current_steps <= pooled_steps or minibatch_steps < 1:
        raise ValueError('Invalid replay/current/minibatch step counts.')
    order = np.random.permutation(pooled_steps)
    if pooled_steps == current_steps:
        return [order[offset:offset + minibatch_steps]
                for offset in range(0, pooled_steps, minibatch_steps)]
    updates = (current_steps + minibatch_steps - 1) // minibatch_steps
    return np.array_split(order, updates)
