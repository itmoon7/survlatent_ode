"""Synthetic validation curves in bins. From the repository root run
python -B -m unittest discover -s tests -p test_survival_plotting.py -v
"""

import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import torch
from matplotlib.figure import Figure

from lib import utils


class ValidationPlotTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(utils.plt.close, "all")

    def check_plot(self, k, censored, missing_cause=False):
        labels = [1] * 6 + ([2] * 2 if k == 2 and not missing_cause else []) + [0] * censored
        # Distinct rows and unequal lengths reveal any subject or cause swap.
        risks = [(i + 1) * np.arange(1, 2 + i % 3) / 200 for i in range(len(labels))]
        cifs = [risks, [2 * row for row in risks]]
        survival = [1 - (3 if k == 2 else 1) * row for row in risks]
        starts = torch.arange(len(labels)) + 2
        np.random.seed(1991)
        reference = np.random.RandomState(1991)
        with patch.object(Figure, "savefig", autospec=True) as save, redirect_stdout(io.StringIO()):
            utils.func_plot_survival_curves(survival, cifs if k == 2 else None,
                                            torch.tensor(labels)[:, None], np.ones(len(labels)),
                                            starts, n_events=k, curr_epoch=3, filename_suffix="tiny")
        self.assertEqual(save.call_count, k)
        for cause, call in enumerate(save.call_args_list, 1):
            fig, filename = call.args
            self.assertEqual(filename, f"surv_curves/tiny/surv_curves_3_tiny_event_{cause}.pdf")
            ax = fig.axes[0]
            # Events first, then censorings. Keep the original draws for large groups.
            expected = []
            for flag in (cause, 0):
                rows = np.flatnonzero(np.asarray(labels) == flag)
                if len(rows):
                    expected.extend(reference.choice(rows, min(5, len(rows)), replace=False))
            self.assertEqual(len(ax.lines), len(expected))
            self.assertEqual(ax.get_legend() is not None, bool(expected))
            for line, index in zip(ax.lines, expected):
                values = survival[index] if k == 1 else cifs[cause-1][index]
                np.testing.assert_array_equal(line.get_xdata(), np.arange(1, len(values) + 1))
                np.testing.assert_array_equal(line.get_ydata(), values)
            self.assertIn("bin", ax.get_xlabel().lower())
        self.assertEqual(np.random.random_sample(), reference.random_sample())

    def test_censoring_counts_and_completed_bins(self):
        for k in (1, 2):
            for n in (0, 1, 4, 5, 7):
                with self.subTest(k=k, censored=n):
                    self.check_plot(k, n)

    def test_absent_cause_with_and_without_censoring(self):
        for n in (0, 4):
            with self.subTest(censored=n):
                self.check_plot(2, n, missing_cause=True)
