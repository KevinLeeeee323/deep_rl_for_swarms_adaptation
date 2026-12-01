"""Learning-rate schedules for one MAPPO training/continuation budget."""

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
    if updates < 1 or not 0 <= index < updates:
        raise ValueError('Update index must lie within the planned update count.')
    if schedule == 'constant' or updates == 1:
        return float(learning_rate)
    progress = index / (updates - 1)
    return float(min_learning_rate + .5 * (learning_rate - min_learning_rate) *
                 (1.0 + math.cos(math.pi * progress)))
