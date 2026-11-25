"""Checks for HVC scores computed on the fixed initial candidate front."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from scipy.stats.qmc import Sobol

import methods as core


class HVCTests(unittest.TestCase):
    def setUp(self):
        # Maximization front with distinct initial exclusive contributions:
        # [0.015, 0.0651, 0.0143, 0.1178, 0.0252, 0.007].
        self.front = torch.tensor(
            [[0.0, 1.0], [0.21, 0.85], [0.34, 0.54],
             [0.72, 0.43], [0.93, 0.12], [1.0, 0.0]],
            dtype=torch.double,
        )

    def test_batch_uses_initial_contributions_at_q2_and_q4(self):
        # Recomputing contributions after removing the first point would
        # select index 4 next. The initial scores instead select index 1.
        for q, expected in ((1, [3]), (2, [3, 1]), (4, [3, 1, 4, 0])):
            with self.subTest(q=q):
                self.assertEqual(core._hvc_selection(self.front, q).tolist(), expected)

    def test_candidate_normalization_handles_affine_scales(self):
        transformed = self.front * torch.tensor([17.0, 0.03]) + torch.tensor([4.0, -9.0])
        self.assertEqual(core._hvc_selection(transformed, 4).tolist(), [3, 1, 4, 0])

    def test_constant_objective_keeps_the_selection(self):
        front = torch.cat((self.front, torch.ones(6, 1, dtype=torch.double)), dim=1)
        self.assertEqual(core._hvc_selection(front, 4).tolist(), [3, 1, 4, 0])

    def test_reference_with_objective_range_below_normalization_floor(self):
        front = torch.tensor(
            [[0., -0.8], [-3.5e-13, 0.], [-3.5e-13, -1.]],
            dtype=torch.double,
        )
        # Eq. (3.30) maps the tiny range to 0.35. The 1.1 reference
        # then gives the first two candidates contributions 0.105 and 0.6.
        self.assertEqual(core._hvc_selection(front, 1).tolist(), [1])

    def test_duplicate_objective_vectors_keep_original_indices(self):
        front = torch.cat((self.front[:3], self.front[1:2], self.front[3:]), dim=0)
        self.assertEqual(core._hvc_selection(front, 4).tolist(), [4, 1, 5, 0])

    def test_equal_scores_follow_candidate_order_in_exact_and_qmc_selection(self):
        front = torch.tensor(
            [[0., 0.], [1., 1.], [0.8, 0.8], [1., 1.], [0., 1.]],
            dtype=torch.double,
        )
        for nobj in (2, 9):
            with self.subTest(nobj=nobj):
                values = torch.cat((front, front.new_zeros((5, nobj - 2))), dim=1)
                # The first non-dominated copy scores positively. All
                # other rows, including the later copy, remain eligible.
                self.assertEqual(core._hvc_selection(values, 4).tolist(), [1, 0, 2, 3])

    def test_empty_zero_and_complete_candidate_sets(self):
        self.assertEqual(core._hvc_selection(self.front[:0], 2).numel(), 0)
        self.assertEqual(core._hvc_selection(self.front, 0).numel(), 0)
        self.assertEqual(core._hvc_selection(self.front, 10).tolist(), list(range(6)))

    def test_qmc_uses_one_scrambled_base_of_4096_points(self):
        front = torch.cat((self.front, torch.ones(6, 7, dtype=torch.double)), dim=1)
        draws = []

        def make_engine(**kwargs):
            engine = Sobol(**kwargs)
            draw = Mock(wraps=engine.random)
            draws.append(draw)
            return SimpleNamespace(random=draw)

        torch.manual_seed(20261120)
        expected_seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
        with patch.object(core, "Sobol", side_effect=make_engine) as factory:
            torch.manual_seed(20261120)
            selected = core._hvc_selection(front, 2)
            factory.assert_called_once_with(d=9, scramble=True, seed=expected_seed)
        self.assertEqual(len(draws), 1)
        draws[0].assert_called_once_with(4096)
        self.assertEqual(selected.tolist(), [3, 1])
        torch.manual_seed(20261120)
        self.assertTrue(torch.equal(core._hvc_selection(front, 2), selected))

    def test_qmc_maps_the_shared_base_from_each_candidate_toward_reference(self):
        front = torch.tensor([[0., -0.8], [-0.35, 0.]], dtype=torch.double)
        front = torch.cat((front, front.new_zeros((2, 7))), dim=1)
        ref = front.new_full((9,), -1.1)
        base = [[0.1, 0.2] + [0.5] * 7]
        # Eq. (3.34) maps this point to an uncovered part of each
        # candidate's box, so each estimate is the full box volume.
        engine = SimpleNamespace(random=Mock(return_value=base))
        with patch.object(core, "Sobol", return_value=engine), \
                patch.object(core, "HV_QMC_SAMPLES", 1):
            contributions = core._hvc_contributions_qmc(front, ref, seed=1234)
        torch.testing.assert_close(contributions, (front - ref).prod(dim=1))


if __name__ == "__main__":
    unittest.main()
