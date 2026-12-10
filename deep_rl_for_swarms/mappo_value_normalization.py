"""Output-preserving running value normalization for legacy TF1 critics."""
import numpy as np
import tensorflow as tf


def validate_update_options(gradient_clipping, value_normalization):
    if gradient_clipping not in ('joint', 'separate'):
        raise ValueError('gradient_clipping must be joint or separate.')
    if value_normalization not in ('none', 'popart'):
        raise ValueError('value_normalization must be none or popart.')


def clipped_gradients(gradients, actor_count, mode):
    if mode == 'joint':
        return tf.clip_by_global_norm(gradients, 0.5)[0]
    if mode != 'separate':
        raise ValueError('Unknown gradient clipping mode.')
    actor = tf.clip_by_global_norm(gradients[:actor_count], 0.5)[0]
    critic = tf.clip_by_global_norm(gradients[actor_count:], 0.5)[0]
    return actor + critic


class ValueNormalizer:
    """Welford moments; preserve raw V and transform critic Adam moments.

    Statistics are frozen through PPO epochs and updated once per fresh rollout.
    Identity statistics allow all legacy weights and Adam slots to be restored.
    """
    def __init__(self, output_kernel, output_bias):
        self.kernel, self.bias = output_kernel, output_bias
        with tf.variable_scope('value_normalizer'):
            self.count = tf.get_variable('count', initializer=np.float64(0), trainable=False)
            self.mean = tf.get_variable('mean', initializer=np.float64(0), trainable=False)
            self.m2 = tf.get_variable('m2', initializer=np.float64(0), trainable=False)
        self.variables = [self.count, self.mean, self.m2]
        variance = self.m2 / tf.maximum(self.count, 1.)
        self.std = tf.where(self.count > 0, tf.sqrt(tf.maximum(variance, 1e-4)),
                            tf.constant(1., tf.float64))

    def bind_optimizer(self, critic_variables, optimizer):
        # Reuse assign nodes; do not grow the graph on every rollout.
        self.assigned = self.variables + [self.kernel, self.bias]
        self.slot_powers = []
        for variable in critic_variables:
            power = 1 if variable is self.kernel or variable is self.bias else 2
            for name, order in [('m', 1), ('v', 2)]:
                slot = optimizer.get_slot(variable, name)
                if slot is not None:
                    self.assigned.append(slot)
                    self.slot_powers.append(power * order)
        self.inputs = [tf.placeholder(v.dtype.base_dtype, v.shape) for v in self.assigned]
        self.assign = tf.group(*[tf.assign(v, x) for v, x in zip(self.assigned, self.inputs)])

    def normalize(self, values):
        return (values - tf.cast(self.mean, tf.float32)) / tf.cast(self.std, tf.float32)

    def denormalize(self, values):
        return values * tf.cast(self.std, tf.float32) + tf.cast(self.mean, tf.float32)

    def update(self, session, targets):
        targets = np.asarray(targets, dtype=np.float64)
        if targets.size == 0 or not np.all(np.isfinite(targets)):
            raise ValueError('Value normalization requires finite nonempty targets.')
        previous = session.run(self.assigned)
        count, mean, m2 = previous[:3]
        batch_mean = targets.mean()
        delta = batch_mean - mean
        total = count + targets.size
        new_mean = mean + delta * targets.size / total
        new_m2 = m2 + np.sum(np.square(targets - batch_mean)) + delta**2 * count * targets.size / total
        old_std = np.sqrt(max(m2 / count, 1e-4)) if count else 1.
        new_std = np.sqrt(max(new_m2 / total, 1e-4))
        scale = old_std / new_std
        # y_new = scale*y_old + shift leaves std*y + mean unchanged.
        updated = [total, new_mean, new_m2,
                   previous[3] * scale, (old_std * previous[4] + mean - new_mean) / new_std]
        # Under the affine output conversion, normalized-loss gradients scale
        # by scale at the output head, scale**2 in hidden layers.
        updated += [v * scale**p for v, p in zip(previous[5:], self.slot_powers)]
        session.run(self.assign, dict(zip(self.inputs, updated)))
        return float(new_mean), float(new_std), float(total)


def restore_training_checkpoint(session, checkpoint, normalizer=None):
    """Restore every legacy variable; only fresh normalization stats may be absent."""
    names = tf.train.NewCheckpointReader(checkpoint).get_variable_to_shape_map()
    variables = tf.global_variables()
    statistics = {v.op.name for v in normalizer.variables} if normalizer else set()
    saved_statistics = {name for name in names if name.startswith('value_normalizer/')}
    if saved_statistics and not normalizer:
        raise ValueError('Cannot disable value normalization on a normalized checkpoint.')
    if saved_statistics and saved_statistics != statistics:
        raise ValueError('Incomplete value normalization statistics in checkpoint.')
    missing = {v.op.name for v in variables} - set(names)
    if missing - statistics:
        raise ValueError('Checkpoint is missing training variables: {}'.format(sorted(missing - statistics)))
    tf.train.Saver(var_list=[v for v in variables if v.op.name in names]).restore(session, checkpoint)
