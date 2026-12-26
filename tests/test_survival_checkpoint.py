"""From the repository root run
python -B -m unittest discover -s tests -p test_survival_checkpoint.py -v

Use synthetic two-bin inputs and a one-parameter CPU model. The primary
validation mean AUC selects the earliest winner, published from epoch 3.
"""

import io
import logging
import os
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from lib import utils


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.))

    def forward(self, x):
        return self.weight * x

    def get_min_max_data(self):
        return torch.zeros(1), torch.ones(1)

    def get_reconstruction_survival(self, times, x, *args, **kwargs):
        return x, x, {}

    def compute_all_losses(self, batch, **kwargs):
        return dict(loss=-self.weight, likelihood=torch.tensor(1.), survival_loss=torch.tensor(-2.))


def batch():
    x = torch.ones(1, 2, 1)
    return dict(observed_data=x, observed_mask=x, data_to_predict=x, mask_predicted_data=x,
                observed_tp=torch.arange(2), observed_tp_unnorm=torch.arange(2),
                tp_to_predict=torch.arange(2), end_of_obs_idx=[0], max_obs_time=1,
                event_times=torch.tensor([1.]), labels=torch.ones(1, 1),
                remaining_time_to_event=np.array([1]))


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        tmp = stack.enter_context(tempfile.TemporaryDirectory())
        stack.callback(os.chdir, os.getcwd())
        os.chdir(tmp)
        stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(redirect_stderr(io.StringIO()))
        self.folder = Path("model_performance/smoke")
        self.folder.mkdir(parents=True)
        Path("surv_curves").mkdir()
        self.best = self.folder / "best_model.pt"
        self.latest = self.folder / "latest_model.pt"
        self.model = TinyModel()
        self.optimizer = torch.optim.Adamax(self.model.parameters(), lr=.1)
        self.weights = {}
        self.epoch = 0
        # Supply fixed evaluation inputs. History, optimizer, serialization
        # and the production checkpoint loader are real.
        stack.enter_context(patch.object(utils, "get_performance_results", new=self.scores))

    def scores(self, *args, **kwargs):
        other = self.epoch / 10
        primary = dict(mean_auc=self.auc, c_idx=other, mean_c_idx=other, ibs=1-other)
        secondary = dict(primary, mean_auc=other)
        return None, None, primary if kwargs["n_events"] == 1 else [primary, secondary], {}

    def check_file(self, path, epoch):
        self.assertTrue(path.is_file(), path.name)
        fresh = TinyModel()
        info = utils.get_ckpt_model(str(path), fresh, torch.device("cpu"))
        self.assertEqual(fresh.weight.item(), self.weights[epoch])
        self.assertEqual(fresh(2.).item(), 2 * self.weights[epoch])
        self.assertEqual(info["max_obs_time"], 1)
        self.assertEqual(info["events_info_train_tuple"][0].item(), 1.)
        if path == self.best:
            self.assertEqual(info["best_epoch"], epoch)
            self.assertFalse((self.folder / ".pending_best.pt").exists())
        else:
            state = torch.load(path, map_location="cpu")
            self.assertEqual(state["itr"], epoch)
            self.assertEqual(state["optimizer_state_dict"]["state"][0]["step"].item(), epoch)

    def step(self, auc, k=1):
        self.epoch += 1
        self.auc = auc
        self.optimizer.zero_grad()
        (-self.model.weight).backward()
        self.optimizer.step()
        self.weights[self.epoch] = self.model.weight.item()
        utils.compute_loss_all_batches(
            self.model, iter([batch()]), iter([batch()]), {}, 1, torch.device("cpu"),
            itr=self.epoch, filename_suffix="smoke", optimizer=self.optimizer, n_events=k,
            min_max_data_tuple=self.model.get_min_max_data(), plot_survival_curves=False)
        self.check_file(self.latest, self.epoch)
        if self.epoch < 3:
            self.assertFalse(self.best.exists())

    def test_c2a_first_epoch_wins_despite_secondary_improvement(self):
        for auc in (.5247190694590863, .5241115130703173, .5125174050536054):
            self.step(auc, k=2)
        self.check_file(self.best, 1)
        self.assertNotEqual(self.weights[1], self.weights[3])

    def test_second_epoch_wins_below_display_precision(self):
        for auc in (.60001, .60002, .60002):
            self.step(auc)
        self.check_file(self.best, 2)

    def test_third_epoch_tie_then_strict_improvement(self):
        for auc in (.5, .6, .7):
            self.step(auc)
        self.check_file(self.best, 3)
        self.step(.7)
        self.check_file(self.best, 3)
        self.step(.700001)
        self.check_file(self.best, 5)
        self.step(.4)
        self.check_file(self.best, 5)

    def test_restart_after_epoch_two(self):
        self.step(.8)
        self.step(.8)
        # Restore fresh weights and let the real resume path restore Adamax.
        fresh = TinyModel()
        utils.get_ckpt_model(str(self.latest), fresh, torch.device("cpu"))
        state = torch.load(self.latest, map_location="cpu")
        data = dict(n_train_batches=1, train_dataloader=iter([batch()]),
                    train_dataloader_full_batch=iter([batch()]), valid_dataloader=iter([batch()]), attr=[])
        self.epoch, self.auc = 3, .6
        logger = logging.getLogger()
        handlers, level = logger.handlers[:], logger.level
        try:
            utils.train_surv_model(fresh, data, dict(niters=1, lr=.1), device=torch.device("cpu"),
                                   run_id="smoke", train_info=state, max_pred_window=2)
        finally:
            for handler in logger.handlers[:]:
                if handler not in handlers:
                    logger.removeHandler(handler)
                    handler.close()
            logger.setLevel(level)
        self.weights[3] = fresh.weight.item()
        self.check_file(self.latest, 3)
        self.check_file(self.best, 1)

    def test_missing_legacy_winner_is_not_relabelled(self):
        self.step(.8)
        self.step(.7)
        (self.folder / ".pending_best.pt").unlink(missing_ok=True)
        with self.assertWarnsRegex(RuntimeWarning, "unavailable"):
            self.step(.6)
        self.assertFalse(self.best.exists())
        self.step(.9)
        self.check_file(self.best, 4)

    def test_stale_candidate_disagrees_with_history(self):
        self.step(.8)
        self.step(.7)
        path = self.folder / "model_performance_0_smoke.npy"
        history = np.load(path)
        history[2, 0] = .9
        np.save(path, history)
        with self.assertWarnsRegex(RuntimeWarning, "unavailable"):
            self.step(.6)
        self.assertFalse(self.best.exists())

    def test_fresh_run_cannot_inherit_old_history(self):
        self.step(.9)
        self.epoch = 0
        with self.assertRaises(FileExistsError):
            self.step(.4)


class RunDirectoryTests(unittest.TestCase):
    """Exercise the real save path from an initially empty working directory."""

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        tmp = stack.enter_context(tempfile.TemporaryDirectory())
        stack.callback(os.chdir, os.getcwd())
        os.chdir(tmp)
        stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(redirect_stderr(io.StringIO()))
        logger = logging.getLogger()
        handlers, level = logger.handlers[:], logger.level

        @stack.callback
        def restore_logging():
            for handler in logger.handlers[:]:
                if handler not in handlers:
                    logger.removeHandler(handler)
                    handler.close()
            logger.setLevel(level)

        self.model = TinyModel()
        self.score = stack.enter_context(patch.object(utils, "get_performance_results",
                                                     side_effect=self.evaluate))

    @staticmethod
    def evaluate(*args, **kwargs):
        # Stand in for validation's plot write without rendering a figure.
        run = kwargs["filename_suffix"]
        plot = Path("surv_curves", run, f"surv_curves_1_{run}_event_1.pdf")
        plot.write_bytes(b"new plot")
        return None, None, dict(mean_auc=.8, c_idx=.5, ibs=.2), {}

    def train(self, run):
        data = dict(n_train_batches=1, train_dataloader=iter([batch()]),
                    train_dataloader_full_batch=iter([batch()]), valid_dataloader=iter([batch()]), attr=[])
        utils.train_surv_model(self.model, data, dict(niters=1, lr=.1), device=torch.device("cpu"),
                               run_id=run, max_pred_window=2)

    def test_clean_start(self):
        self.assertEqual(list(Path.cwd().iterdir()), [])
        self.train("first")
        folder = Path("model_performance/first")
        self.assertIn("utils.py", Path("logs/utils_first.log").read_text())
        self.assertTrue(Path("surv_curves/first/surv_curves_1_first_event_1.pdf").is_file())
        self.assertEqual(torch.load(folder / "latest_model.pt", map_location="cpu")["itr"], 1)
        self.assertTrue((folder / ".pending_best.pt").is_file())
        self.assertFalse((folder / "best_model.pt").exists())

    def test_empty_directories_and_distinct_runs(self):
        for parent in ("model_performance", "surv_curves"):
            Path(parent, "first").mkdir(parents=True)
        self.train("first")
        # A second fit in the same kernel must not append to the earlier log.
        old = {p: p.read_bytes() for p in Path.cwd().rglob("*") if p.is_file()}
        self.train("second")
        self.assertTrue(Path("model_performance/second/latest_model.pt").is_file())
        self.assertTrue(Path("logs/utils_second.log").is_file())
        for path, contents in old.items():
            self.assertEqual(path.read_bytes(), contents, path.name)

    def test_collision_precedes_logging_training_and_validation(self):
        Path("logs").mkdir()
        for i, trigger in enumerate(("model_performance_0_old0.npy", "latest_model.pt",
                                     "best_model.pt", ".pending_best.pt")):
            with self.subTest(trigger=trigger):
                run = f"old{i}"
                mark = Path("model_performance", run, trigger)
                log = Path("logs", f"utils_{run}.log")
                plot = Path("surv_curves", run, f"surv_curves_1_{run}_event_1.pdf")
                mark.parent.mkdir(parents=True)
                plot.parent.mkdir(parents=True)
                for path in (mark, log, plot):
                    path.write_bytes(b"preserve")
                weight = self.model.weight.item()
                self.score.reset_mock()
                with patch.object(utils, "get_logger", wraps=utils.get_logger) as logger, \
                        patch.object(self.model, "compute_all_losses", wraps=self.model.compute_all_losses) as loss:
                    with self.assertRaises(FileExistsError):
                        self.train(run)
                self.assertEqual([p.read_bytes() for p in (mark, log, plot)], [b"preserve"] * 3)
                self.assertEqual(self.model.weight.item(), weight)
                logger.assert_not_called()
                loss.assert_not_called()
                self.score.assert_not_called()

    def test_direct_validation_rejects_before_reading_loaders(self):
        folder = Path("model_performance/old")
        folder.mkdir(parents=True)
        (folder / "best_model.pt").write_bytes(b"preserve")
        # Empty iterators would raise StopIteration if the check came too late.
        with self.assertRaises(FileExistsError):
            utils.compute_loss_all_batches(self.model, iter([]), iter([]), {}, 1, torch.device("cpu"),
                                           itr=1, filename_suffix="old")
        self.score.assert_not_called()
