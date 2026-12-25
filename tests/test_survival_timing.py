"""From the repository root, run
python -B -m unittest discover -s tests -p test_survival_timing.py -v

Synthetic visits and endpoints are absolute integer bins on a grid of length 8.
Durations count intervals from each visit. The mask starts at the final visit.
"""

import io
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout

import pandas as pd
import torch

from lib import utils


def schema(k):
    return dict(id_col="id", time_col="time", feat_cat=[], feat_cont=["value"],
                event_col="first" if k == 1 else ["first", "second"],
                time_to_event_col="end1" if k == 1 else ["end1", "end2"])


def visits(times, end, key="A", flags=(1, 0), end2=None, offset=10):
    return pd.DataFrame(dict(id=key, time=times, value=[offset + t for t in times],
                             first=flags[0], second=flags[1], end1=end,
                             end2=end + 1 if end2 is None else end2))


def evaluation(frame, k, grid=6, bounds=None):
    if bounds is None:
        bounds = (torch.zeros(1), torch.full((1,), 100.0))
    obj = utils.get_data_obj_merged(
        None, frame, schema(k), process_eval_set=True, n_events=k, max_pred_window=8,
        min_max_tuple=bounds, max_obs_time=grid, device=torch.device("cpu"))
    return utils.get_next_batch(obj["test_dataloader"])


class SurvivalTimingTest(unittest.TestCase):
    def setUp(self):
        streams = ExitStack()
        self.addCleanup(streams.close)
        streams.enter_context(redirect_stdout(io.StringIO()))
        streams.enter_context(redirect_stderr(io.StringIO()))

    def check_record(self, batch, i, durations, active, prediction, label):
        self.assertEqual(batch["event_times"][i].item(), durations[0])
        self.assertEqual(batch["remaining_time_to_event"][i], durations[-1])
        self.assertEqual(batch["labels"][i, 0].item(), label)
        mask = batch["mask_surv"][i]
        self.assertEqual(mask.nonzero().flatten().tolist(), active)
        self.assertEqual(mask.sum().item(), durations[-1])
        self.assertEqual(batch["pred_horizon_idx"][i], prediction)

    def test_visit_relative_durations_and_absolute_grid(self):
        # At and beyond H the event is censored. The auxiliary end can be H+1.
        cases = [
            ([2, 4], 7, [5, 3], [4, 5, 6], (4, 8), 1),
            ([2, 4], 8, [6, 4], [4, 5, 6, 7], (4, 9), 0),
            ([2, 4], 10, [6, 4], [4, 5, 6, 7], (4, 9), 0),
            ([5, 6], 7, [2, 1], [6], (6, 8), 1),
            ([5, 6], 8, [3, 2], [6, 7], (6, 9), 0),
            ([5, 6], 10, [3, 2], [6, 7], (6, 9), 0),
            ([0, 4], 7, [7, 3], [4, 5, 6], (4, 8), 1),
            ([0, 4], 8, [8, 4], [4, 5, 6, 7], (4, 9), 0),
            ([0, 4], 10, [8, 4], [4, 5, 6, 7], (4, 9), 0),
        ]
        for k in (1, 2):
            for times, end, durations, active, prediction, label in cases:
                with self.subTest(k=k, times=times, end=end):
                    frame = visits(times, end)
                    original = frame.copy()
                    raw = utils.pre_process_data(frame, schema(k), n_events=k, max_pred_window=8)
                    self.assertEqual(raw[9][0].tolist(), durations)
                    batch = evaluation(frame, k, grid=times[-1])
                    self.check_record(batch, 0, durations, active, prediction, label)
                    pd.testing.assert_frame_equal(frame, original)

    def test_endpoint_selection(self):
        # The first flag wins a tie. With neither flag the earlier censor wins.
        for flags, end1, end2, label in [
            ((0, 1), 7, 6, 2), ((1, 1), 7, 6, 2), ((1, 1), 6, 7, 1),
            ((1, 1), 6, 6, 1), ((0, 0), 7, 6, 0),
        ]:
            with self.subTest(flags=flags, end1=end1, end2=end2):
                frame = visits([2, 3, 4], end1, flags=flags, end2=end2)
                raw = utils.pre_process_data(frame, schema(2), n_events=2, max_pred_window=8)
                self.assertEqual(raw[9][0].tolist(), [4, 3, 2])
                batch = evaluation(frame, 2)
                self.check_record(batch, 0, [4, 3, 2], [4, 5], (4, 7), label)
        for k in (1, 2):
            for end in (6, 8, 10):
                with self.subTest(k=k, censor=end):
                    batch = evaluation(visits([2, 4], end, flags=(0, 0)), k)
                    stop = min(end, 8)
                    self.check_record(batch, 0, [stop - 2, stop - 4],
                                      list(range(4, stop)), (4, stop + 1), 0)

    def test_exclusions_unchanged(self):
        for k in (1, 2):
            for last, end in [(6, 6), (7, 6), (8, 10)]:
                with self.subTest(k=k, last=last, end=end):
                    with self.assertRaisesRegex(ValueError, "No eligible subjects"):
                        evaluation(visits([2, last], end), k, grid=last)

    def test_inconsistent_prediction_range_rejected(self):
        # Deliberately inconsistent durations put the endpoint before the last visit.
        record = ("A", torch.tensor([2., 6.]), torch.tensor([[1.], [2.]]), torch.ones(2, 1),
                  torch.tensor([0., 0., 0., 0., 0., 0., 1., 0.]), torch.tensor(1.),
                  torch.tensor([1., 1.]))
        with self.assertRaisesRegex(KeyError, "pred_start_idx"):
            utils.variable_time_collate_fn_survival(
                [record], dataset="general", max_obs_time=6, max_pred_window=8,
                data_min=torch.zeros(1), data_max=torch.full((1,), 10.))

    def test_mixed_loaders_and_legacy_rank(self):
        # The middle endpoint lies within both observation grids. Other
        # endpoints reach or exceed the grid. Training includes both causes.
        rows = [visits([0, 4], 7), visits([2, 4], 7, "B", (1, 1), 5, 20),
                visits([5, 6], 10, "C", offset=30)]
        expected = {
            "A": ([7, 3], [4, 5, 6], (4, 8), 1),
            "B": ([3, 1], [4], (4, 6), 2),
            "C": ([3, 2], [6, 7], (6, 9), 0),
        }
        train = pd.concat(rows, ignore_index=True)
        valid = train.assign(id="V" + train.id)
        obj, bounds, grid, weights = utils.get_data_obj_merged(
            train, valid, schema(2), n_events=2, max_pred_window=8,
            device=torch.device("cpu"), param_dics={"batch_size": 3})
        self.assertEqual(weights, {1: 1, 2: 1})
        self.assertEqual(grid, 6)
        batch = utils.get_next_batch(obj["train_dataloader"])
        self.assertEqual(batch["sample_ids"], ["A", "B", "C"])
        # A's initial duration exceeds the observed grid and ranks after B and C.
        self.assertEqual(batch["event_time_idx"].tolist(), [8, 2, 2])
        for i, key in enumerate(batch["sample_ids"]):
            self.check_record(batch, i, *expected[key])
        for maximum in (6, 7):
            with self.subTest(grid=maximum):
                reverse = pd.concat(rows[::-1], ignore_index=True)
                batch = evaluation(reverse, 2, maximum, bounds)
                self.assertEqual(batch["sample_ids"], ["C", "B", "A"])
                for i, key in enumerate(batch["sample_ids"]):
                    self.check_record(batch, i, *expected[key])
                self.assertEqual(batch["event_time_idx"].tolist(), [2, 2, 8 if maximum == 6 else 6])

    def test_curve_starts_at_final_visit(self):
        for k in (1, 2):
            with self.subTest(k=k):
                batch = evaluation(visits([2, 4], 7), k)
                # A different pre-visit hazard exposes a shifted curve start.
                q = torch.tensor([0.5] if k == 1 else [0.2, 0.3, 0.5], dtype=torch.float64)
                hazards = q.repeat(1, 1, 8, 1)
                hazards[:, :, :4] = torch.tensor([1.] if k == 1 else [1., 0., 0.])
                curves = utils.compute_survival_curves(
                    {"hazards_y": hazards}, batch, None, None, surv_est="Hazard", n_events=k)
                survival = curves if k == 1 else curves[0]
                self.assertEqual(survival[0].tolist(), [0.5, 0.25, 0.125, 0.0625])
                if k == 2:
                    self.assertEqual([c[0][0] for c in curves[1]], [0.2, 0.3])

    def test_remaining_time_helper(self):
        # Use the unpruned standard batch. Only the first num_samples count.
        for k in (1, 2):
            for first, end, expected in [(2, 7, 3), (2, 10, 4), (0, 10, 4)]:
                batch = evaluation(pd.concat([visits([first, 4], end), visits([0, 2], 7, "B")]), k)
                for tensor in (False, True):
                    with self.subTest(k=k, first=first, end=end, tensor=tensor):
                        values = utils.get_remaining_time_to_event(batch, 1, torch_ver=tensor)
                        self.assertIsInstance(values, torch.Tensor if tensor else list)
                        self.assertEqual(len(values), 1)
                        self.assertIsInstance(values[0], torch.Tensor)
                        self.assertEqual(values[0].shape, torch.Size([]))
                        self.assertEqual(values[0].dtype, batch["event_times"].dtype)
                        self.assertEqual(values[0].device, batch["event_times"].device)
                        self.assertEqual(values[0].item(), expected)
                        if first == 0:
                            legacy = batch.copy()
                            del legacy["remaining_time_to_event"]
                            fallback = utils.get_remaining_time_to_event(legacy, 2, torch_ver=tensor)
                            self.assertEqual([v.item() for v in fallback], [4, 5])
