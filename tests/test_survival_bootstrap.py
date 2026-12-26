"""Quantile bootstrap SEs on synthetic follow-up in bins. From the root run
python -B -m unittest discover -s tests -p test_survival_bootstrap.py -v
"""

import io
import unittest
import warnings
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import numpy as np

from lib import utils


def outcomes(times, flags=None):
    rows = np.ones(len(times), dtype=[("event", bool), ("time", float)])
    rows["time"] = times
    if flags is not None:
        rows["event"] = flags
    return rows


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(np.random.set_state, np.random.get_state())
        np.random.seed(1991)

    def run_loop(self, inputs, draws=4, brier_only=False):
        # Keep the real bootstrap loop and its independent draw per quantile.
        with warnings.catch_warnings(record=True) as seen, redirect_stderr(io.StringIO()), \
                redirect_stdout(io.StringIO()) as output:
            warnings.simplefilter("always")
            result = utils.perform_bootstrap_quantile({}, inputs, boot_iter=draws, ef_surv=brier_only)
        self.messages = [str(w.message) for w in seen]
        self.output = output.getvalue()
        return result

    def fixed(self, auc, bs):
        # Each row specifies one quantile's four metric results, in draw order.
        rows = outcomes(np.arange(1, 9))
        inputs = {q: (rows, rows, np.linspace(.1, .8, 8), t, None, np.zeros(8))
                  for q, t in [(.25, 3), (.75, 4)][:len(bs)]}

        def metric(values):
            draws = [iter(row) for row in values]

            def evaluate(train, sample, predictions, time):
                value = next(draws[time - 3])
                if isinstance(value, Exception):
                    raise value
                return np.array([value]), np.array([value])
            return evaluate

        with patch.object(utils, "cumulative_dynamic_auc", side_effect=metric(auc)) as roc, \
                patch.object(utils, "brier_score", side_effect=metric(bs)):
            result = self.run_loop(inputs, brier_only=not auc)
            if not auc:
                roc.assert_not_called()
            return result

    def test_valid_control_and_one_unsupported_auc(self):
        valid = [1., 0., 1., 0.]
        scores = [valid, valid]
        control = self.fixed(scores, scores)
        self.assertEqual(control, {"auc": {.25: .5, .75: .5}, "bs": {.25: .5, .75: .5}})
        self.assertEqual(self.messages, [])
        # Unsupported IPCW at one event need not make the Brier result undefined.
        missing = ValueError("censoring survival function is zero at one or more time points")
        changed = self.fixed([[missing, 0., 1., 0.], valid], scores)
        self.assertEqual(changed["auc"][.75], control["auc"][.75])
        self.assertEqual(changed["auc"][.25], .4714)
        self.assertEqual(changed["bs"], control["bs"])
        self.assertEqual(len(self.messages), 1)
        self.assertIn("3/4", self.messages[0])
        self.assertNotIn("Skipping", self.output)

    def test_failures_at_both_quantiles(self):
        missing = ValueError("all samples are censored")
        reduced = [missing, 0., 1., 0.]
        result = self.fixed([reduced, reduced], [[0., 1., 0., 1.], reduced])
        self.assertEqual(result["auc"], {.25: .4714, .75: .4714})
        self.assertEqual(result["bs"], {.25: .5, .75: .4714})

    def test_nonfinite_values_and_brier_only(self):
        result = self.fixed([[0., np.inf, 1., np.nan]], [[np.nan, 0., -np.inf, .5]])
        self.assertEqual(result, {"auc": {.25: .5}, "bs": {.25: .25}})
        missing = ValueError("all times must be within follow-up time of test data: [4; 7[")
        self.assertEqual(self.fixed([], [[0., missing, np.inf, .5]]), {"bs": {.25: .25}})

    def test_insufficient_support_warns_once_per_metric(self):
        missing = ValueError("all samples are censored")
        result = self.fixed([[missing] * 4], [[np.nan, .5, np.nan, np.inf]])
        for metric, count in (("auc", 0), ("bs", 1)):
            self.assertTrue(np.isnan(result[metric][.25]))
            self.assertTrue(any(metric in m and f"{count}/4" in m and "unavailable" in m
                                for m in self.messages))
        self.assertEqual(len(self.messages), 2)

    def test_unexpected_errors_propagate(self):
        with self.assertRaisesRegex(ValueError, "shape"):
            self.fixed([[ValueError("bad shape")] * 4], [[0.] * 4])
        with self.assertRaisesRegex(RuntimeError, "unexpected"):
            self.fixed([], [[RuntimeError("unexpected")] * 4])

    def test_real_metrics_with_censored_resamples(self):
        train = outcomes(np.arange(1, 9))
        test = outcomes([1, 2, 4, 5], [False, True, True, False])
        risk = np.array([.1, .6, .9, .4])
        inputs = {.5: (train, test, risk, 2, None, np.zeros(4))}
        result = self.run_loop(inputs, draws=12)
        # With uncensored training support, IPCW weights are one. The only case
        # by bin 2 has risk .6. Draws without a case can still have valid Brier.
        rng = np.random.RandomState(1991)
        auc, bs = [], []
        for _ in range(12):
            idx = rng.choice(np.arange(4), 4, replace=True)
            t, p = test["time"][idx], risk[idx]
            if not test["event"][idx].any() or not t.min() <= 2 < t.max():
                continue
            if (t == 2).any():
                auc.append(np.mean(p[t > 2] < .6))
            bs.append(np.mean((t == 2) * (1-p)**2 + (t > 2) * p**2))
        self.assertEqual((len(auc), len(bs)), (10, 11))
        self.assertEqual(result["auc"][.5], round(np.std(auc, ddof=0), 4))
        self.assertEqual(result["bs"][.5], round(np.std(bs, ddof=0), 4))
        self.assertEqual(len(self.messages), 2)
        self.assertEqual(np.random.random_sample(), rng.random_sample())
