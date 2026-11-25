"""Regression checks for ParEGO's per-candidate scalarizations."""

import unittest
from unittest.mock import Mock, patch

import torch

import methods as core


class ParEGOTests(unittest.TestCase):
    def test_one_acquisition_per_candidate_with_previous_points_pending(self):
        model = object()
        bounds = torch.tensor([[0.], [1.]], dtype=torch.double)
        train_x, train_y = bounds, -bounds
        proposals = torch.arange(1, 5, dtype=torch.double).unsqueeze(1) / 5

        for q in (1, 2, 4):
            with self.subTest(q=q):
                acquisitions = [Mock(X_pending=None) for _ in range(q)]
                responses = [(point.unsqueeze(0), torch.tensor(1.))
                             for point in proposals[:q]]
                with patch.object(core, "qLogNParEGO", side_effect=acquisitions) as make, \
                        patch("botorch.optim.optimize.optimize_acqf",
                              side_effect=responses) as optimize:
                    batch = core._parego_candidate(model, train_x, train_y, bounds, q)

                torch.testing.assert_close(batch, proposals[:q])
                self.assertEqual(make.call_count, q)
                self.assertEqual(optimize.call_count, q)
                for step, (created, optimized) in enumerate(
                    zip(make.call_args_list, optimize.call_args_list)
                ):
                    self.assertIs(created.kwargs["model"], model)
                    self.assertIs(created.kwargs["X_baseline"], train_x)
                    self.assertIs(optimized.kwargs["acq_function"], acquisitions[step])
                    self.assertEqual(optimized.kwargs["q"], 1)
                    self.assertEqual(optimized.kwargs["num_restarts"], 10)
                    self.assertEqual(optimized.kwargs["raw_samples"], 512)
                    self.assertEqual(optimized.kwargs["options"],
                                     {"batch_limit": 5, "maxiter": 200})
                    pending = acquisitions[step].set_X_pending
                    if step == 0:
                        pending.assert_not_called()
                    else:
                        pending.assert_called_once()
                        torch.testing.assert_close(pending.call_args.args[0], proposals[:step])


if __name__ == "__main__":
    unittest.main()
