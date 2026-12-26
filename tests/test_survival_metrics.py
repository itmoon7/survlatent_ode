"""From the repository root run
python -B -m unittest discover -s tests -p test_survival_metrics.py -v

All inputs are synthetic. Follow-up is in bins after the prediction start.
The first curve entry is the probability after one completed interval.
"""

import io
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from itertools import combinations
from unittest.mock import Mock, patch

import numpy as np
import torch
from lifelines.utils import concordance_index
from sksurv.metrics import brier_score, cumulative_dynamic_auc, integrated_brier_score

from lib import utils


def outcomes(n, k=1):
    return (torch.arange(n).remainder(k).add(1).view(-1, 1),
            np.arange(1, n + 1), np.arange(n) % 3)


def structured(data, cause=1):
    labels, times, _ = data
    return np.array(list(zip(labels.flatten().numpy() == cause, times)),
                    dtype=[("event", bool), ("time", float)])


def crossing_curves():
    # Moving from offset 1 to 2 reverses the ranking of the first two events.
    return np.array([[.95, .60, .55, .50, .45, .40, .35, .30]] * 2
                    + [[.95, .90, .40, .35, .30, .25, .20, .15]] * 6)


def quantiles(curves, test=None, **kwargs):
    return utils.get_performance_at_quantiles(
        curves, outcomes(10), outcomes(8) if test is None else test,
        event_time_horizon=(1, 8, 1), **kwargs)[0]


def build(q, starts, k):
    return utils.compute_survival_curves(
        {"hazards_y": q}, {"pred_horizon_idx": [(b, 999) for b in starts]},
        None, None, surv_est="Hazard", n_events=k)


def fixture(k):
    """Support both causes across the full validation quantile window."""
    def batch(n):
        y, t, b = outcomes(n, k)
        return dict(labels=y, remaining_time_to_event=t, end_of_obs_idx=b,
                    event_times=t + b, sample_ids=["s%d" % i for i in range(n)],
                    pred_horizon_idx=[(int(v), int(v + u + 1)) for v, u in zip(b, t)])

    train, test = batch(30), batch(24)
    i = torch.arange(24, dtype=torch.float64)
    # Opposite rankings make a cause-axis swap detectable.
    a, b = .0004 * (24 - i), .0002 * (i + 1)
    p = a[:, None] if k == 1 else torch.stack((a, b, 1 - a - b), 1)
    q = p[None, :, None, :].repeat(1, 1, 182, 1)
    info = dict(best_epoch=3, events_info_train_tuple=(
        train["event_times"], train["labels"], train["remaining_time_to_event"], train["end_of_obs_idx"]))
    return train, test, {"hazards_y": q}, info


def bootstrap_boundary(stats, data, **kwargs):
    # Only replace the 5,000 resamples. Inspect the actual inputs in the tests.
    return {m: dict.fromkeys(data, np.nan) for m in ("auc", "bs")}


class MetricTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(redirect_stderr(io.StringIO()))
        self.bootstrap = stack.enter_context(patch.object(
            utils, "perform_bootstrap_quantile", side_effect=bootstrap_boundary))

    def test_point_scores_and_bootstrap(self):
        stats = quantiles(crossing_curves(), bootstrap=True)
        self.assertEqual(stats["auc"][.25], 1.)
        self.assertAlmostEqual(stats["bs"][.25], .0975)
        payload = self.bootstrap.call_args.args[1]
        self.assertEqual([v[3] for v in payload.values()], [2, 3, 4, 5, 6])
        np.testing.assert_allclose(payload[.25][2], [.4, .4] + [.1] * 6)

    def test_first_completed_interval(self):
        # The earliest event quantile is one bin. All eight first scores tie.
        stats = quantiles(crossing_curves(), horizons=[0., .75], bootstrap=True)
        self.assertEqual(stats["quantile_times"][0.], 1)
        self.assertEqual(stats["auc"][0.], .5)
        np.testing.assert_allclose(self.bootstrap.call_args.args[1][0.][2], [.05] * 8)

    def test_integrated_window(self):
        s = crossing_curves()
        stats = quantiles(s)
        _, mean = cumulative_dynamic_auc(structured(outcomes(10)), structured(outcomes(8)),
                                         1 - s[:, [1, 2, 3, 4]], [2, 3, 4, 5])
        self.assertAlmostEqual(stats["ibs"], .2692708333333333)
        self.assertAlmostEqual(stats["mean_auc"], mean)

    def test_exact_coverage_and_upper_cohort(self):
        s = crossing_curves()
        lengths = [8, 2, 1, 3, 6, 5, 8, 7]
        stats = quantiles([row[:n] for row, n in zip(s, lengths)], bootstrap=True)
        self.assertEqual(stats["num_samples"][.25], 7)
        self.assertEqual(stats["num_samples"][.75], 4)
        point = self.bootstrap.call_args.args[1][.25]
        np.testing.assert_array_equal(point[1]["time"], [1, 2, 4, 5, 6, 7, 8])
        np.testing.assert_array_equal(point[5], outcomes(8)[2][[0, 1, 3, 4, 5, 6, 7]])
        keep = [0, 4, 6, 7]
        ibs = integrated_brier_score(structured(outcomes(10)), structured(outcomes(8))[keep],
                                     s[keep, 1:5], np.arange(2, 6))
        self.assertAlmostEqual(stats["ibs"], ibs)

    def test_invalid_quantile_support(self):
        y, t, starts = outcomes(8)
        for data in [(y, t[:-1], starts), (y, t, starts[:-1]), (y, t[:, None], starts),
                     (y * 0, t, starts), (y, t * .1, starts), (y, t * 0 + 2, starts)]:
            with self.subTest(shape=np.shape(data[1])), self.assertRaises(ValueError):
                quantiles(crossing_curves(), data)
        for curves in (crossing_curves()[:-1], crossing_curves()[:, :1]):
            with self.assertRaises(ValueError):
                quantiles(curves)

    def test_curves_and_horizon_boundary(self):
        q = torch.tensor([.2, .3, .5], dtype=torch.float64).repeat(1, 1, 5, 1)
        q[:, :, :3] = torch.tensor([.8, .1, .1])
        s, f = build(q, [3], 2)
        np.testing.assert_allclose([s[0], f[0][0], f[1][0]], [[.5, .25], [.2, .3], [.3, .45]])
        for h in (1, 2):
            result = utils.compute_harrell_c(s, [1], [1], f, h)
            self.assertEqual(result["c_idx_coverage"], 1)
        with self.assertRaises(ValueError):
            build(q, [3, 3], 2)
        with self.assertRaises(ValueError):
            build(q, [3], 1)  # Multiple channels cannot be flattened into a single timeline.
        q = torch.tensor([.001, .002, .997]).repeat(1, 2, 800, 1)
        q[0, 0, 799] = torch.tensor([.4, .1, .5])
        s, f = build(q, [620, 620], 2)
        self.assertEqual(utils.compute_harrell_c(s, [1, 2], [1, 0], f)["c_idx_event_1"], 1.)
        s, f = build(q, [620, 621], 2)
        result = utils.compute_harrell_c(s, [1, 2], [1, 0], f)
        self.assertEqual(result["c_idx_coverage"], 1)
        for key in ("c_idx_event_1", "c_idx_event_2", "c_idx_any"):
            self.assertTrue(np.isnan(result[key]))
            self.assertIn("coverage", result[key + "_reason"])

    def test_low_risk_float32_tail(self):
        logits = torch.tensor([-9.25, -9.25, 0.], dtype=torch.float32)
        # Recorded NumPy float32 exp(logits) / sum(exp(logits)). Keep the
        # rounding case reproducible when native softmax differs by a bit.
        recorded = torch.tensor([9.609317930880934e-5, 9.609317930880934e-5,
                                 .9998078942298889], dtype=torch.float32)
        for name, p in [("native", logits.softmax(-1)), ("recorded", recorded)]:
            s, f = build(p.repeat(1, 3, 800, 1), [0, 0, 0], 2)
            for n in (180, 800):
                with self.subTest(source=name, length=n):
                    curves = [[row[:n] for row in axis] for axis in f]
                    result = utils.compute_harrell_c([row[:n] for row in s], [10, 20, 30],
                                                     [1, 2, 0], curves, c_index_horizon=180)
                    self.assertEqual(result["c_idx_coverage"], 3)
                    for key in ("c_idx_event_1", "c_idx_event_2", "c_idx_any"):
                        self.assertEqual(result[key], .5)

            # Only the last CIF1 entry changes, well after the scoring horizon.
            bad = np.array(f)
            bad[0, 0, -1] += .001
            self.assertTrue(np.all(np.diff(bad[0, 0]) >= 0))
            self.assertLessEqual(bad[0, 0, -1], 1.)
            with self.assertRaisesRegex(ValueError, "CIFs must equal one"):
                utils.compute_harrell_c(s, [10, 20, 30], [1, 2, 0], bad, 180)

    def test_mass_guard_limits(self):
        # One isolated error in an otherwise exact, monotone joint distribution.
        # Keep the early floor, long-tail cap and strict float64 check distinct.
        for dtype, index, error in [(np.float32, 0, 7e-5), (np.float32, 1999, 1.5e-4),
                                    (np.float64, 799, 1e-9)]:
            with self.subTest(dtype=dtype, index=index):
                s = np.full((1, 2000), .5, dtype=dtype)
                f = np.full((2, 1, 2000), .25, dtype=dtype)
                s[0, index:] -= error
                f[0, 0, index + 1:] += error
                with self.assertRaisesRegex(ValueError, "CIFs must equal one"):
                    utils.compute_harrell_c(s, [10], [1], f, 180)

    def test_competing_pairs_and_mass(self):
        t, y = np.array([5, 3, 7, 9]), np.array([1, 2, 2, 0])
        death = np.array([.2, .7, .5, .1])
        for first, expected in [([.6, .05, .15, .1], [1., 1., 5/6]),
                                ([.15, .05, .4, .1], [.5, 1., 4/6])]:
            f = np.repeat(np.array([first, death])[:, :, None], 10, axis=2)
            s = 1 - f.sum(axis=0)
            result = utils.compute_harrell_c(s, t, torch.tensor(y[:, None]), f, 10)
            self.assertEqual([result[key] for key in ("c_idx_event_1", "c_idx_event_2", "c_idx_any")], expected)
        for flag, expected in [(y == 1, 2), (y == 2, 4), (y != 0, 6)]:
            comparable = 0
            for i, j in combinations(range(4), 2):
                try:
                    concordance_index(t[[i, j]], [0, 1], flag[[i, j]])
                    comparable += 1
                except ZeroDivisionError:
                    pass
            self.assertEqual(comparable, expected)
        f[0, 2] = .60  # Literal swap would require negative event-free survival.
        with self.assertRaises(ValueError):
            utils.compute_harrell_c(1 - f.sum(axis=0), t, y, f, 10)

    def test_single_scores_ties_and_capping(self):
        for times, flags, scores, expected in [
            ([1, 2], [1, 1], [.2, .8], 1.), ([1, 2], [1, 1], [.8, .2], 0.),
            ([1, 2], [1, 0], [.4, .4], .5), ([1, 2], [0, 1], [.2, .8], None),
            ([2, 2], [1, 1], [.2, .8], None), ([2, 2], [1, 0], [.2, .8], 1.),
            ([3, 4], [1, 1], [.2, .8], 1.), ([4, 5], [1, 0], [.2, .8], None),
        ]:
            with self.subTest(times=times, flags=flags, expected=expected):
                result = utils.compute_harrell_c(np.repeat([scores], 3, axis=0).T, times, flags,
                                                 c_index_horizon=3)
                if expected is None:
                    self.assertTrue(np.isnan(result["c_idx"]))
                    self.assertIn("comparable", result["c_idx_reason"])
                else:
                    self.assertEqual(result["c_idx"], expected)

    def test_simultaneous_different_causes(self):
        # Each target ties with a censored comparator. For the composite
        # the two events tie, so neither subject can be ranked first.
        f = np.array([[[.7], [.1]], [[.1], [.7]]])
        result = utils.compute_harrell_c(1 - f.sum(0), [1, 1], [1, 2], f, 1)
        self.assertEqual(result["c_idx_event_1"], 1.)
        self.assertEqual(result["c_idx_event_2"], 1.)
        self.assertTrue(np.isnan(result["c_idx_any"]))
        self.assertIn("comparable", result["c_idx_any_reason"])

    def test_alignment_and_invalid_inputs(self):
        def score(s, t=(2, 1), y=(0, 1), **kw):
            return utils.compute_harrell_c(s, t, y, c_index_horizon=1, **kw)

        curves = [[.2], [.8]]
        keyed = score(curves, sample_ids=["B", "A"], prediction_ids=["A", "B"])
        self.assertEqual(keyed["c_idx"], 1.)
        self.assertEqual(score(curves[::-1])["c_idx"], 1.)
        for bad in (["A", "A"], ["A", " "], ["A", None], ["A"], ["A", "C"]):
            with self.assertRaises(ValueError):
                score(curves, sample_ids=bad, prediction_ids=["A", "B"])
        for h in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                utils.compute_harrell_c(curves, [1, 2], [1, 0], c_index_horizon=h)
        for bad in ([[.1]], [[.2], [np.nan]], [[.1, .2], [.8]], [[1.1], [.8]], [[[.2]], [[.3]]]):
            with self.assertRaises(ValueError):
                score(bad)
        for kw in (dict(y=[0, 1.5]), dict(y=[2, 0]), dict(t=[0, 1]), dict(t=[1]),
                   dict(t=[np.inf, 2]), dict(cs_cif_total=[curves]),
                   dict(cs_cif_total=[.2, .3]),
                   dict(cs_cif_total=[curves, curves])):
            with self.assertRaises(ValueError):
                score(curves, **kw)

    def test_validation_and_notebook_defaults(self):
        # Use the old positional calls, without specifying a C horizon.
        for k in (1, 2):
            train, test, results, info = fixture(k)
            curves = build(results["hazards_y"], test["end_of_obs_idx"], k)
            s, f = (curves, None) if k == 1 else curves
            _, _, perf, quant = utils.get_performance_results(
                None, results, train, test, (1, 182, 1), surv_est="Hazard", n_events=k, validation=True)
            frame = utils.eval_model(info, test, s, None, f, None, 1, 182, 1, k)
            for j in range(k):
                summary = perf if k == 1 else perf[j]
                stats = (quant if k == 1 else quant[j])["point_ests"]
                suffix = "" if k == 1 else "_event_" + str(j + 1)
                with self.subTest(k=k, cause=j + 1, metric="C"):
                    expected = 1. if j == 0 else 0.
                    self.assertEqual(summary["c_idx" if k == 1 else "mean_c_idx"], expected)
                    self.assertEqual(frame.at[0, "c_idx" + suffix], expected)
                    self.assertEqual(summary["c_idx_horizon"], 180)
                    self.assertEqual(frame.at[0, "c_idx_horizon"], 180)
                with self.subTest(k=k, cause=j + 1, metric="legacy"):
                    self.assertEqual(summary["ibs"], stats["ibs"])
                    self.assertEqual(summary["auc"], summary["mean_auc"])
                    for key in ("ibs", "mean_auc"):
                        self.assertAlmostEqual(frame.at[0, key + suffix], round(summary[key], 4))
                    for key in ("c_idx", "bs_censored", "bs_uncensored"):
                        self.assertTrue(np.isnan(stats[key][.25]))
            if k == 2:
                self.assertEqual(len(perf), 2)
                self.assertEqual(perf[0]["c_idx_any"], 1.)
                self.assertNotIn("c_idx_any", perf[1])
                self.assertEqual(frame.at[0, "c_idx_any"], 1.)

    def test_reordered_predictions(self):
        _, test, results, info = fixture(2)
        s, f = build(results["hazards_y"], test["end_of_obs_idx"], 2)
        expected = utils.eval_model(info, test, s, cs_cif_total=f, n_events=2)
        actual = utils.eval_model(info, test, s[::-1], cs_cif_total=[axis[::-1] for axis in f],
                                  n_events=2, prediction_ids=test["sample_ids"][::-1])
        self.assertTrue(expected.equals(actual))
        with self.assertRaises(ValueError):
            utils.eval_model(info, test, s, cs_cif_total=f, n_events=2,
                             prediction_ids=test["sample_ids"][:-1] + ["unknown"])

    def test_cif_directions_and_bootstrap(self):
        _, test, results, info = fixture(2)
        s, f = build(results["hazards_y"], test["end_of_obs_idx"], 2)
        frame = utils.eval_model(info, test, s, cs_cif_total=f, n_events=2)
        for cause, call in enumerate(self.bootstrap.call_args_list, 1):
            train, valid = structured(outcomes(30, 2), cause), structured(outcomes(24, 2), cause)
            # Odd event times give quartiles 6 and 17, even ones 7 and 18.
            lo, hi = 5 + cause, 16 + cause
            risk = np.array([row[lo - 1] for row in f[cause - 1]])
            np.testing.assert_allclose(call.args[1][.25][2], risk)
            np.testing.assert_array_equal(call.args[1][.25][1], valid)
            self.assertEqual(call.args[1][.25][3], lo)
            times = np.arange(lo, hi)
            matrix = np.array([row[lo - 1:hi - 1] for row in f[cause - 1]])
            expected = {"bs 25 percentile": brier_score(train, valid, 1 - risk, lo)[1][0],
                        "auc 25 percentile": cumulative_dynamic_auc(train, valid, risk, lo)[0][0],
                        "ibs": integrated_brier_score(train, valid, 1 - matrix, times),
                        "mean_auc": cumulative_dynamic_auc(train, valid, matrix, times)[1]}
            for key, value in expected.items():
                self.assertAlmostEqual(frame.at[0, key + "_event_" + str(cause)], round(value, 4))

    def test_override_and_unavailable_scores(self):
        for k in (1, 2):
            train, test, results, info = fixture(k)
            curves = build(results["hazards_y"], test["end_of_obs_idx"], k)
            s, f = (curves, None) if k == 1 else curves
            for h in (1, 181):
                _, _, perf, _ = utils.get_performance_results(
                    None, results, train, test, (1, 182, 1), surv_est="Hazard",
                    n_events=k, validation=True, c_index_horizon=h)
                frame = utils.eval_model(info, test, s, cs_cif_total=f, n_events=k, c_index_horizon=h)
                summary = perf if k == 1 else perf[0]
                self.assertEqual(summary["c_idx_horizon"], h)
                self.assertEqual(frame.at[0, "c_idx_horizon"], h)
                self.assertTrue(np.isfinite(summary["mean_auc"]))
                value = summary["c_idx" if k == 1 else "mean_c_idx"]
                if h == 181:
                    self.assertTrue(np.isnan(value))
                    self.assertEqual(frame.at[0, "c_idx_coverage"], 16)
                    self.assertIn("coverage", summary["c_idx_reason"])
                else:
                    self.assertEqual(value, 1.)
                    if k == 2:
                        self.assertTrue(np.isnan(perf[1]["mean_c_idx"]))
                        self.assertIn("comparable", frame.at[0, "c_idx_event_2_reason"])

    def test_primary_history_and_selection(self):
        # Exercise real validation and metric code. Replace only model computation
        # and disk I/O. Prior C is already 1, while prior mean AUC is lower.
        for k in (1, 2):
            train, test, results, _ = fixture(k)
            for data in (train, test):
                x = torch.ones(len(data["labels"]), 2, 1)
                data.update(observed_data=x, observed_mask=x, data_to_predict=x, mask_predicted_data=x,
                            observed_tp=torch.arange(2), observed_tp_unnorm=torch.arange(2),
                            tp_to_predict=torch.arange(182), max_obs_time=2)
            model = Mock()
            model.get_reconstruction_survival.return_value = (x, results["hazards_y"], {})
            model.compute_all_losses.return_value = dict(results, likelihood=torch.tensor(0.),
                                                         survival_loss=torch.tensor(0.))
            for bootstrap in (False, True):
                for existing in (False, True):
                    with self.subTest(k=k, bootstrap=bootstrap, existing=existing), ExitStack() as stack:
                        stack.enter_context(patch("builtins.open", side_effect=lambda *a, **kw: io.BytesIO()))
                        stack.enter_context(patch.object(np, "load", return_value=np.array([[1., 1.], [0., 0.],
                            [.1, .1], [0., 0.], [0., 0.]]), side_effect=None if existing else FileNotFoundError))
                        stack.enter_context(patch.object(utils.pd.DataFrame, "to_csv"))
                        saves = stack.enter_context(patch.object(torch, "save"))
                        history = utils.compute_loss_all_batches(
                            model, iter([train]), iter([test]), {}, 1, torch.device("cpu"),
                            itr=3, filename_suffix="synthetic", optimizer=Mock(), n_events=k,
                            max_pred_window=182, surv_est="Hazard", bootstrap=bootstrap,
                            plot_survival_curves=False)
                        self.assertAlmostEqual(history[2][-1], 1.)
                        self.assertEqual(history[0][-1], 1.)
                        self.assertGreater(history[1][-1], 0.)
                        self.assertEqual(len(history[2]), 3 if existing else 1)
                        self.assertEqual(saves.call_count, 2 if existing else 1)
