"""Independent arithmetic checks for policy and critic update diagnostics."""

import unittest

import numpy as np

from deep_rl_for_swarms.mappo_diagnostics import explained_variance, policy_update_metrics


class DiagnosticTests(unittest.TestCase):
    def test_known_importance_ratios_and_critic_fit(self):
        # Ratios 2, 1/2, 1 give k3 terms that sum to 1/2.
        metrics = policy_update_metrics(np.zeros(3), np.log([2., .5, 1.]),
                                        [1., 2., 3.], [2., 2., 2.], [1., 2., 3.], .2)
        self.assertAlmostEqual(metrics['ApproxKL'], 1. / 6.)
        self.assertAlmostEqual(metrics['ClipFraction'], 2. / 3.)
        self.assertEqual(metrics['ExplainedVarianceBefore'], 0.)
        self.assertEqual(metrics['ExplainedVariance'], 1.)

    def test_asymmetric_ratio_bounds_and_individual_agent_averaging(self):
        ratios = np.array([[.8, 1.2], [.799, 1.201]])
        metrics = policy_update_metrics(np.zeros_like(ratios), np.log(ratios),
                                        [0., 1.], [0., 1.], [0., 1.], .2)
        self.assertEqual(metrics['ClipFraction'], .5)
        unchanged = policy_update_metrics([0., -10.], [0., -10.],
                                          [0., 1.], [0., 1.], [0., 1.], .2)
        self.assertEqual(unchanged['ApproxKL'], 0.)
        self.assertEqual(unchanged['ClipFraction'], 0.)

    def test_explained_variance_distinguishes_residual_variance_from_bias(self):
        self.assertEqual(explained_variance([1., 2., 3.], [3., 4., 5.]), 1.)
        self.assertEqual(explained_variance([1., 2., 3.], [3., 2., 1.]), -3.)

    def test_constant_targets_have_undefined_explained_variance(self):
        self.assertTrue(np.isnan(explained_variance([2., 2.], [1., 2.])))


if __name__ == '__main__':
    unittest.main()
