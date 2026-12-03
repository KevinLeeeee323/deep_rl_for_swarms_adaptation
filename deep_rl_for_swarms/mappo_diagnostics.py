"""Read-only diagnostics on the current rollout, after all PPO epochs."""

import numpy as np


def explained_variance(targets, predictions):
    targets = np.asarray(targets, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    variance = np.var(targets)
    return float(1 - np.var(targets - predictions) / variance) if variance > 0 else float('nan')


def policy_update_metrics(old_logp, new_logp, targets, old_values, new_values, clip):
    """Average per-agent k3 KL estimate and ratio clipping fraction.

    k3 = exp(log_ratio) - 1 - log_ratio, sampled under the rollout policy.
    These are full-current-rollout diagnostics, not minibatch averages or a
    joint-action KL. They do not modify advantages, losses or optimizer steps.
    """
    log_ratio = np.asarray(new_logp, dtype=np.float64) - np.asarray(old_logp, dtype=np.float64)
    with np.errstate(over='ignore', invalid='ignore'):
        kl = np.mean(np.expm1(log_ratio) - log_ratio)
    clipped = (log_ratio < np.log1p(-clip)) | (log_ratio > np.log1p(clip))
    return {'ApproxKL': float(kl), 'ClipFraction': float(np.mean(clipped)),
            'ExplainedVarianceBefore': explained_variance(targets, old_values),
            'ExplainedVariance': explained_variance(targets, new_values)}
