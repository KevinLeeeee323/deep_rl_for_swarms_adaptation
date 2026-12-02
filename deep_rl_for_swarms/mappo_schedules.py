"""Learning-rate and entropy-weight schedules for one MAPPO run budget."""

import math


def validate_learning_rate(learning_rate, schedule, min_learning_rate):
    if schedule not in ('constant', 'cosine'):
        raise ValueError('learning_rate_schedule must be constant or cosine.')
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError('learning_rate must be finite and positive.')
    if not math.isfinite(min_learning_rate) or not 0 <= min_learning_rate <= learning_rate:
        raise ValueError('min_learning_rate must be finite and between zero and learning_rate.')


def learning_rate_for_update(learning_rate, schedule, min_learning_rate, index, updates):
    """First update uses the initial rate; last uses the floor when K > 1.

    A single-update budget uses the initial rate. Rates are constant throughout
    that update's minibatches and epochs; there are no periodic warm restarts.
    """
    validate_learning_rate(learning_rate, schedule, min_learning_rate)
    return _value_for_update(learning_rate, schedule, min_learning_rate, index, updates)


def validate_entropy_coef(entropy_coef, schedule, min_entropy_coef):
    if schedule not in ('constant', 'cosine'):
        raise ValueError('entropy_coef_schedule must be constant or cosine.')
    if not math.isfinite(entropy_coef) or entropy_coef < 0:
        raise ValueError('entropy_coef must be finite and nonnegative.')
    if not math.isfinite(min_entropy_coef) or not 0 <= min_entropy_coef <= entropy_coef:
        raise ValueError('min_entropy_coef must be finite and between zero and entropy_coef.')


def entropy_coef_for_update(entropy_coef, schedule, min_entropy_coef, index, updates):
    """Schedule the entropy bonus weight, not the policy's learned variance."""
    validate_entropy_coef(entropy_coef, schedule, min_entropy_coef)
    return _value_for_update(entropy_coef, schedule, min_entropy_coef, index, updates)


def _value_for_update(initial, schedule, minimum, index, updates):
    if updates < 1 or not 0 <= index < updates:
        raise ValueError('Update index must lie within the planned update count.')
    if schedule == 'constant' or updates == 1 or index == 0:
        return float(initial)
    progress = index / (updates - 1)
    return float(minimum + .5 * (initial - minimum) *
                 (1.0 + math.cos(math.pi * progress)))
