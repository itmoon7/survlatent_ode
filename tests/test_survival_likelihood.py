"""From the repository root, run
python -B -m unittest discover -s tests -p test_survival_likelihood.py -v

Synthetic times count discrete intervals. For one draw, [1, B, H, 3] holds
[q1, q2, q0] per interval. Label 0 means censoring. A positive label names
the cause in the last selected interval. The output is the summed natural-log
NLL, before scaling or combining with reconstruction and KL terms.
"""

import math
import unittest

import torch

from lib.utils import get_survival_likelihood


EPS = 1e-5


def competing_loss(logits, labels, mask, w1=1.0, w2=1.0):
    batch = {"labels": torch.tensor(labels, dtype=logits.dtype).view(-1, 1),
             "mask_surv": mask}
    return get_survival_likelihood(
        logits.softmax(-1).unsqueeze(0), batch, surv_est="Hazard", n_events=2,
        event_to_event_weight_dict={1: w1, 2: w2})


def constant_logits(batch_size, dtype=torch.float64):
    q = torch.tensor([0.2, 0.3, 0.5], dtype=dtype)
    return q.log().repeat(batch_size, 3, 1).requires_grad_()


class SurvivalLikelihoodTest(unittest.TestCase):
    def check_loss(self, loss, logits, expected, places=12):
        self.assertAlmostEqual(float(loss), expected, places=places)
        self.assertIsInstance(loss, torch.Tensor)
        self.assertEqual(loss.shape, torch.Size([]))
        self.assertEqual(loss.dtype, logits.dtype)
        self.assertEqual(loss.device, logits.device)
        self.assertTrue(torch.isfinite(loss))
        grad, = torch.autograd.grad(loss, logits)
        self.assertTrue(torch.isfinite(grad).all())
        return grad

    def test_analytical_batches(self):
        c = -math.log(0.5 + EPS)
        a = -math.log(0.2 + EPS)
        b = -math.log(0.3 + EPS)
        # Each pair gives (label, number of selected intervals).
        cases = [
            ("A", [(0, 3)], 1, 3*c),
            ("B", [(1, 2)], 1, c + a),
            ("C", [(1, 2), (2, 3)], 1, 3*c + a + b),
            ("D", [(1, 1)], 1, a),
            ("E", [(0, 3), (1, 2), (2, 1)], 1, 4*c + a + b),
            ("F", [(0, 2), (2, 2), (1, 1)], 1, 3*c + b + a),
            ("G", [(0, 3), (1, 2), (2, 3)], 1, 6*c + a + b),
            ("H", [(0, 3), (1, 2), (2, 3)], 2, 3*c + 2*(c + a) + 2*c + b),
        ]
        for name, rows, weight, expected in cases:
            with self.subTest(case=name):
                labels, lengths = zip(*rows)
                mask = torch.arange(3) < torch.tensor(lengths)[:, None]
                logits = constant_logits(len(rows))
                loss = competing_loss(logits, labels, mask, w1=weight)
                grad = self.check_loss(loss, logits, expected)
                self.assertTrue((grad[~mask] == 0).all())
                for i, (cause, m) in enumerate(rows):
                    # Increasing the correct conditional logit must decrease NLL.
                    before = m - 1 if cause else m
                    self.assertTrue((grad[i, :before, 2] < 0).all())
                    if cause:
                        self.assertLess(grad[i, m - 1, cause - 1], 0)

    def test_landmarks_mask_invariance_and_row_order(self):
        logits = torch.arange(54, dtype=torch.float64).sin().view(3, 6, 3).requires_grad_()
        mask = torch.tensor([[0, 1, 1, 0, 0, 0],
                             [0, 0, 1, 1, 1, 0],
                             [0, 0, 0, 1, 0, 0]], dtype=torch.bool)
        # Explicit selected times and channels, independent of the masking code.
        log_q = (logits.softmax(-1) + EPS).log()
        expected = -(log_q[0, 1, 2] + log_q[0, 2, 2]
                     + 2 * (log_q[1, 2, 2] + log_q[1, 3, 2] + log_q[1, 4, 0])
                     + 3 * log_q[2, 3, 1])
        reference_grad, = torch.autograd.grad(expected, logits)
        changed = logits.detach().clone()
        changed[~mask] += torch.tensor([4., -3., 2.])
        for order in ([0, 1, 2], [2, 0, 1], [1, 2, 0]):
            with self.subTest(order=order):
                # The original row numbers also happen to be the labels.
                loss = competing_loss(logits[order], order, mask[order], 2, 3)
                grad = self.check_loss(loss, logits, expected.item())
                torch.testing.assert_close(grad, reference_grad, rtol=1e-12, atol=1e-12)
                self.assertTrue((grad[~mask] == 0).all())
                perturbed = competing_loss(changed[order], order, mask[order], 2, 3)
                self.assertEqual(loss.item(), perturbed.item())

    def test_survival_sum_and_gradient_across_partitions(self):
        # Reuse the same parent logits and weights for G and its partition A + C.
        logits = constant_logits(3)
        mask = torch.tensor([[1, 1, 1], [1, 1, 0], [1, 1, 1]], dtype=torch.float32)
        full = competing_loss(logits, [0, 1, 2], mask)
        parts = (competing_loss(logits[:1], [0], mask[:1])
                 + competing_loss(logits[1:], [1, 2], mask[1:]))
        self.assertAlmostEqual(float(full), float(parts), places=12)
        torch.testing.assert_close(torch.autograd.grad(full, logits)[0],
                                   torch.autograd.grad(parts, logits)[0])

    def test_empty_mask_rejected(self):
        mask = torch.tensor([[1, 1, 0], [1, 1, 1], [0, 0, 0]])
        for label in (0, 1, 2):
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "mask_surv"):
                competing_loss(constant_logits(3), [0, 1, label], mask)

    def test_float32(self):
        logits = constant_logits(1, torch.float32)
        loss = competing_loss(logits, [2], torch.tensor([[0., 1., 0.]]))
        grad = self.check_loss(loss, logits, -math.log(0.3 + EPS), places=6)
        self.assertLess(grad[0, 1, 1], 0)

    def test_single_event_sigmoid(self):
        logits = torch.tensor([[0.2, 0.4], [0.3, 0.6]], dtype=torch.float64).logit().requires_grad_()
        batch = {"labels": torch.tensor([[0.], [1.]], dtype=logits.dtype),
                 "mask_surv": torch.ones(2, 2)}
        loss = get_survival_likelihood(logits.sigmoid()[None, :, :, None], batch,
                                       surv_est="Hazard", n_events=1)
        expected = -sum(math.log(p + EPS) for p in (0.8, 0.6, 0.7, 0.6))
        self.check_loss(loss, logits, expected)
