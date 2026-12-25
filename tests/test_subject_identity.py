"""From the repository root, run
python -B -m unittest discover -s tests -p test_subject_identity.py -v

Synthetic grouped visits use integer bins and an eight-bin prediction grid.
Each accepted ID must stay in order with its visits, masks and terminal outcome
through preprocessing and the standard CPU loaders, including partial batches.
"""

import io
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout

import numpy as np
import pandas as pd
import torch

from lib import utils


# ID -> (cause, endpoint, visits as (bin, value, second measurement)).
# 005 has a usable earlier visit but remains excluded under the current rule.
SUBJECTS = {
    "001": (1, 0, [(0, 30, 5)]),
    "002": (1, 3, [(0, 40, 14), (1, 41, np.nan)]),
    "003": (2, 4, [(0, 60, 10), (2, 62, 18)]),
    "004": (0, 6, [(0, 70, 12), (1, 71, 16), (2, 72, 20)]),
    "005": (1, 1, [(0, 80, 22), (1, 81, 24)]),
    "006": (2, 0, [(0, 90, 20)]),
    "007": (2, 5, [(0, 95, 12), (2, 97, 10)]),
}


def visits(ids, prefix="", offset=0):
    rows = []
    for subject in ids:
        cause, end, measurements = SUBJECTS[subject]
        for time, value, other in measurements:
            rows.append(dict(subject=prefix + subject, time=time, value=value + offset,
                             other=other, event=int(cause != 0), end=end,
                             first=int(cause == 1), second=int(cause == 2),
                             end1=end if cause != 2 else end + 1,
                             end2=end if cause != 1 else end + 1))
    return pd.DataFrame(rows)


def schema(k):
    return dict(id_col="subject", time_col="time", feat_cont=["value", "other"],
                feat_cat=[], event_col="event" if k == 1 else ["first", "second"],
                time_to_event_col="end" if k == 1 else ["end1", "end2"])


def keyed_visits(keys):
    # Keep the original key types across the three eligible visit blocks.
    frame = visits(["002", "003", "004"])
    frame["subject"] = pd.Series(keys, dtype=object).repeat([2, 2, 3]).to_numpy()
    return frame


def training_loader(keys, k):
    loaders, _, _, _ = utils.get_data_obj_merged(
        keyed_visits(keys), visits(["002", "003", "004"], "V"), schema(k),
        n_events=k, max_pred_window=8, device=torch.device("cpu"), param_dics={"batch_size": 3})
    return loaders["train_dataloader"]


class SubjectIdentityTest(unittest.TestCase):
    def setUp(self):
        streams = ExitStack()
        self.addCleanup(streams.close)
        self.output = streams.enter_context(redirect_stdout(io.StringIO()))
        streams.enter_context(redirect_stderr(io.StringIO()))

    def test_standard_loaders(self):
        ids = ["001", "002", "003", "004"]
        for k in (2, 1):
            options = dict(n_events=k, max_pred_window=8, device=torch.device("cpu"),
                           feat_reconstr=["value"], param_dics={"batch_size": 2})
            loaders, bounds, last, _ = utils.get_data_obj_merged(
                visits(ids), visits(ids, "V", 1), schema(k), **options)
            evaluation = utils.get_data_obj_merged(
                None, visits(ids, "T", 2), schema(k), process_eval_set=True,
                min_max_tuple=bounds, max_obs_time=last, **options)
            self.assertEqual(last, 2)
            self.assertEqual([v.tolist() for v in bounds], [[40, 10], [72, 20]])
            for name, count, prefix, offset in [
                ("train_dataloader", loaders["n_train_batches"], "", 0),
                ("train_dataloader_full_batch", 1, "", 0),
                ("valid_dataloader", loaders["n_valid_batches"], "V", 1),
                ("test_dataloader", evaluation["n_test_batches"], "T", 2),
            ]:
                with self.subTest(causes=k, loader=name):
                    source = evaluation if name == "test_dataloader" else loaders
                    # These generators cycle indefinitely. Read exactly one pass.
                    batches = [utils.get_next_batch(source[name]) for _ in range(count)]
                    sizes = [len(b["sample_ids"]) for b in batches]
                    self.assertEqual(sizes, [2, 1] if name == "train_dataloader" else [3])
                    self.check_records(batches, k, prefix, offset)

    def check_records(self, batches, k, prefix, offset):
        ids = [s for batch in batches for s in batch["sample_ids"]]
        self.assertEqual(ids, [prefix + s for s in ("002", "003", "004")])
        for batch in batches:
            self.assertEqual(batch["observed_tp_unnorm"].tolist(), [0, 1, 2])
            self.assertEqual(batch["observed_tp"].tolist(), [0, 0.5, 1])
            self.assertEqual(batch["tp_to_predict_unnorm"].tolist(), list(range(8)))

        def joined(key):
            return torch.cat([batch[key] for batch in batches])

        # The missing second measurement is distinct from an entirely absent
        # visit. Training minima are observed even when they normalize to zero.
        raw = torch.tensor([[[40, 14], [41, 0], [0, 0]],
                            [[60, 10], [0, 0], [62, 18]],
                            [[70, 12], [71, 16], [72, 20]]], dtype=torch.float32)
        mask = (raw != 0).float()
        raw[:, :, 0] += offset
        values = (raw - torch.tensor([40, 10])) / torch.tensor([32, 10]) * mask
        self.assertTrue(torch.equal(joined("observed_mask"), mask))
        self.assertTrue(torch.equal(joined("observed_data"), values))
        self.assertTrue(torch.equal(joined("mask_predicted_data"), mask[:, :, :1]))
        self.assertTrue(torch.equal(joined("data_to_predict"), values[:, :, :1]))
        self.assertEqual(joined("labels").tolist(), [[1], [k], [0]])
        self.assertEqual(joined("event_times").tolist(), [3, 4, 6])
        self.assertEqual([int(t) for b in batches for t in b["end_of_obs_idx"]], [1, 2, 2])
        self.assertEqual([t for b in batches for t in b["remaining_time_to_event"]], [2, 2, 4])
        self.assertEqual(joined("mask_surv").tolist(),
                         [[0, 1, 1, 0, 0, 0, 0, 0],
                          [0, 0, 1, 1, 0, 0, 0, 0],
                          [0, 0, 1, 1, 1, 1, 0, 0]])

    def test_preprocessor_lengths_and_group_order(self):
        cases = [
            (["002", "003"], ["002", "003"]),
            (["002", "005", "007"], ["002", "007"]),
            (["002", "005", "006", "007"], ["002", "007"]),
            # A trailing exclusion can be hidden by zip even if all emitted IDs match.
            (["002", "003", "005"], ["002", "003"]),
            (["004", "002", "003"], ["004", "002", "003"]),
        ]
        for k in (1, 2):
            for given, expected in cases:
                with self.subTest(causes=k, groups=given):
                    out = utils.pre_process_data(visits(given), schema(k), 8, k)
                    ids, x, _, m, _, ms, t, _, e, dur, _, _ = out
                    self.assertEqual(ids, expected)
                    for field in (x, m, ms, t, e, dur):
                        self.assertEqual(len(field), len(expected))
                    for i, subject in enumerate(expected):
                        cause, end, rows = SUBJECTS[subject]
                        self.assertEqual(t[i].tolist(), [r[0] for r in rows])
                        self.assertEqual(x[i][:, 0].tolist(), [r[1] for r in rows])
                        self.assertEqual(dur[i].tolist(), [end - r[0] for r in rows])
                        self.assertEqual(e[i], min(k, cause))

    def test_no_eligible_subjects(self):
        frame = visits(["001", "005"])
        for k in (1, 2):
            for data in (frame, frame.iloc[:0]):
                with self.subTest(causes=k, rows=len(data)), self.assertRaisesRegex(ValueError, "eligible"):
                    utils.pre_process_data(data, schema(k), 8, k)

    def test_strict_mode_rejects_overlap_without_identifiers(self):
        with self.assertRaises((AssertionError, ValueError)) as error:
            utils.pre_process_data(visits(["001", "002"]), schema(2), 8, 2,
                                   exclude_samples_wo_pred_window=False)
        self.assertNotIn("001", str(error.exception))

    def test_exclusions_report_only_count(self):
        utils.pre_process_data(visits(["001", "002"]), schema(2), 8, 2)
        self.assertNotIn("001", self.output.getvalue())
        self.assertRegex(self.output.getvalue(), r"\b1\b")

    def test_disjoint_visit_blocks_rejected(self):
        # Split 002 around another subject without changing its visit times.
        frame = visits(["002", "003"]).iloc[[0, 2, 3, 1]]
        for k in (1, 2):
            with self.subTest(causes=k), self.assertRaisesRegex(ValueError, "contiguous"):
                utils.pre_process_data(frame, schema(k), 8, k)

    def test_duplicate_export_keys_rejected_before_loading(self):
        for k in (1, 2):
            with self.subTest(causes=k), self.assertRaisesRegex(
                    ValueError, "^Subject IDs must be unique after string conversion$"):
                training_loader([1, "1", "002"], k)

    def test_missing_and_blank_keys_rejected(self):
        for k in (1, 2):
            for case, key in enumerate((None, np.nan, pd.NA, "", " \t ")):
                frame = keyed_visits([key, "second", "third"])
                with self.subTest(causes=k, case=case), self.assertRaisesRegex(
                        ValueError, "^Subject IDs must be present and nonblank$"):
                    utils.pre_process_data(frame, schema(k), 8, k)
            # A missing key partway through a subject must not create a new block.
            frame = keyed_visits([1, 2, 3])
            frame.at[1, "subject"] = None
            with self.subTest(causes=k, later=True), self.assertRaisesRegex(
                    ValueError, "^Subject IDs must be present and nonblank$"):
                utils.pre_process_data(frame, schema(k), 8, k)

    def test_equal_keys_with_different_export_names_rejected(self):
        # Python equality alone can merge adjacent subjects before export.
        for k in (1, 2):
            for case, pair in enumerate(((True, 1), (np.bool_(False), 0), (1, 1.0))):
                with self.subTest(causes=k, case=case), self.assertRaisesRegex(
                        ValueError, "^Equal subject IDs must have identical string representations$"):
                    utils.pre_process_data(keyed_visits([*pair, "third"]), schema(k), 8, k)

    def test_distinct_export_keys_keep_their_visits(self):
        for k in (1, 2):
            for keys, expected in [([1, 2, 3], ["1", "2", "3"]),
                                   (["1", "01", "001"], ["1", "01", "001"]),
                                   ([1, " 1 ", "001"], ["1", " 1 ", "001"])]:
                with self.subTest(causes=k, keys=keys):
                    batch = utils.get_next_batch(training_loader(keys, k))
                    self.assertEqual(batch["sample_ids"], expected)
                    # Undo the known training scaling for the distinctive feature.
                    values = batch["observed_data"][:, :, 0] * 32 + 40
                    seen = batch["observed_mask"][:, :, 0].bool()
                    self.assertEqual([values[i, seen[i]].tolist() for i in range(3)],
                                     [[40, 41], [60, 62], [70, 71, 72]])
