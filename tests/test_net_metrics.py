"""Unit tests for the net-passage metrics (eval_count §3.1/3.2) and the
post-hoc scorer scripts/net_count_eval.py (§3.3).

run: cd $LADS_REPO && python -m unittest tests.test_net_metrics -v
(stdlib + numpy only — passes under the system python3 as well).
"""
from __future__ import annotations

import csv
import importlib.util
import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "models"))
from eval_count import nane_per_clip, net_error_stats  # noqa: E402


def _load_net_count_eval():
    spec = importlib.util.spec_from_file_location(
        "net_count_eval", _ROOT / "scripts" / "net_count_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


nce = _load_net_count_eval()

# Two hand-checkable clips:
#   clip A: pred (3 up, 0 dn) vs true (2 up, 1 dn) -> D = 3 - 1 = +2, net = 1, tot = 3
#   clip B: pred (1 up, 1 dn) vs true (1 up, 0 dn) -> D = 0 - 1 = -1, net = 1, tot = 1
_PU, _GU, _PD, _GD = [3, 1], [2, 1], [0, 1], [1, 0]


class NetErrorStatsTest(unittest.TestCase):
    def test_hand_values(self):
        s = net_error_stats(_PU, _GU, _PD, _GD)
        self.assertAlmostEqual(s["net_mae"], 1.5)
        self.assertAlmostEqual(s["net_rmse"], math.sqrt((4 + 1) / 2))
        self.assertAlmostEqual(s["net_bias"], 0.5)
        # |D|/max(|net|,1): 2/1 and 1/1
        self.assertAlmostEqual(s["net_rel_mean"], 1.5)
        # |pred_tot - tot|/max(tot,1): |3-3|/3 = 0 and |2-1|/1 = 1
        self.assertAlmostEqual(s["tot_rel_mean"], 0.5)
        # sum|D| / sum|net| = 3 / 2
        self.assertAlmostEqual(s["nane_overall"], 1.5)
        # only clip A has gt_dn > 0: 2 / 1
        self.assertAlmostEqual(s["nane_dnclips"], 2.0)
        self.assertEqual(set(s), {"net_mae", "net_rmse", "net_bias",
                                  "net_rel_mean", "tot_rel_mean",
                                  "nane_overall", "nane_dnclips"})

    def test_rel_floor(self):
        # zero-net clip: |D| / max(0, floor) — plain L1 at floor 1, halved at 2
        s1 = net_error_stats([2], [1], [0], [1], rel_floor=1.0)
        s2 = net_error_stats([2], [1], [0], [1], rel_floor=2.0)
        self.assertAlmostEqual(s1["net_rel_mean"], 2.0)
        self.assertAlmostEqual(s2["net_rel_mean"], 1.0)
        # floor also applies to tot_rel_mean: |2 - 2| = 0 either way here,
        # so use a zero-fish clip: pred tot 3 vs true 0 -> 3/1 vs 3/2
        z1 = net_error_stats([3], [0], [0], [0], rel_floor=1.0)
        z2 = net_error_stats([3], [0], [0], [0], rel_floor=2.0)
        self.assertAlmostEqual(z1["tot_rel_mean"], 3.0)
        self.assertAlmostEqual(z2["tot_rel_mean"], 1.5)

    def test_nane_dnclips_nan_without_dn_clips(self):
        s = net_error_stats([3, 1], [2, 1], [0, 0], [0, 0])
        self.assertTrue(math.isnan(s["nane_dnclips"]))
        self.assertTrue(math.isfinite(s["nane_overall"]))

    def test_nane_overall_inf_on_all_zero_net(self):
        # up == dn on every clip: sum|net| == 0 -> inf, not a crash
        s = net_error_stats([1, 0], [1, 2], [0, 0], [1, 2])
        self.assertEqual(s["nane_overall"], float("inf"))
        # those clips also all have gt_dn > 0, so the companion is inf too
        self.assertEqual(s["nane_dnclips"], float("inf"))
        # the floored per-clip form stays finite: D = (1-0)-(1-1) = 1 and
        # D = (0-0)-(2-2) = 0, each over floor 1 -> mean 0.5
        self.assertAlmostEqual(s["net_rel_mean"], 0.5)

    def test_nane_cannot_cancel(self):
        # +2 and -2 net errors: nMNE would cancel to 0, nANE does not
        s = net_error_stats([4, 0], [2, 2], [0, 0], [0, 0])
        self.assertAlmostEqual(s["net_bias"], 0.0)
        self.assertAlmostEqual(s["nane_overall"], 1.0)

    def test_direction_blind_predictor_shows_in_dnclips(self):
        # A predictor that reports TOTAL as net (all mass upstream): on the
        # up-only clip it is exact; the dn clip is where the error lives.
        s = net_error_stats([10, 2], [10, 0], [0, 0], [0, 2])
        self.assertAlmostEqual(s["nane_overall"], 4 / 12)
        self.assertAlmostEqual(s["nane_dnclips"], 4 / 2)


class NanePerClipTest(unittest.TestCase):
    def test_values(self):
        self.assertAlmostEqual(nane_per_clip(3, 2, 0, 1), 2.0)
        self.assertAlmostEqual(nane_per_clip(1, 1, 1, 0), 1.0)
        self.assertAlmostEqual(nane_per_clip(0, 0, 3, 3), 0.0)
        # net direction matters: true net -2, pred net -3 -> 1/2
        self.assertAlmostEqual(nane_per_clip(0, 0, 3, 2), 0.5)

    def test_inf_on_zero_net(self):
        self.assertEqual(nane_per_clip(1, 0, 0, 0), float("inf"))
        self.assertEqual(nane_per_clip(0, 1, 2, 1), float("inf"))


def _write_pred_csv(path: Path, rows: list[tuple]) -> None:
    """rows: (stem, true_up, true_dn, pred_up, pred_dn)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stem", "camera", "true_up", "true_dn", "pred_up",
                    "pred_dn", "n_frames"])
        for stem, gu, gd, pu, pd_ in rows:
            w.writerow([stem, "Channel", gu, gd, pu, pd_, 100])


# Final test CSV: the two hand clips above (nANE 1.5, nANE_dn 2.0).
_FINAL_TEST = [("A", 2, 1, 3, 0), ("B", 1, 0, 1, 1)]
# Final val CSV: one clip with net error 1 on net 4 -> nANE 0.25.
_FINAL_VAL = [("V", 4, 0, 5, 0)]
# Per-epoch val: nANE 1.0 / 0.25 / 0.5 -> argmin epoch 1.
_EPOCH_VAL = {0: [("V", 4, 0, 8, 0)],
              1: [("V", 4, 0, 5, 0)],
              2: [("V", 4, 0, 6, 0)]}
# Per-epoch test: distinct nANE per epoch so the picked file is identifiable.
_EPOCH_TEST = {0: [("T", 2, 0, 2, 0)],   # 0.0
               1: [("T", 2, 0, 3, 0)],   # 0.5
               2: [("T", 2, 0, 4, 0)]}   # 1.0


class NetCountEvalTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.run = Path(self._tmp.name) / "runA"
        _write_pred_csv(self.run / "test_predictions_final.csv", _FINAL_TEST)
        _write_pred_csv(self.run / "val_predictions_final.csv", _FINAL_VAL)
        for ep, rows in _EPOCH_VAL.items():
            _write_pred_csv(self.run / "data" / f"val_predictions_epoch{ep:03d}.csv", rows)
        for ep, rows in _EPOCH_TEST.items():
            _write_pred_csv(self.run / "data" / f"test_predictions_epoch{ep:03d}.csv", rows)
        (self.run / "metrics.json").write_text(json.dumps({"selected_epoch": 2}))

    def tearDown(self):
        self._tmp.cleanup()

    def _main(self, argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            res = nce.main(argv)
        return res, buf.getvalue()

    def test_final_csv_default_test(self):
        res, out = self._main([str(self.run)])
        self.assertEqual(len(res), 1)
        r = res[0]
        self.assertEqual(r["bucket"], "test")
        self.assertEqual(r["n"], 2)
        self.assertEqual(r["epoch"], "2")           # from metrics.json
        self.assertAlmostEqual(r["nane_overall"], 1.5)
        self.assertAlmostEqual(r["nane_dnclips"], 2.0)
        self.assertAlmostEqual(r["net_mae"], 1.5)
        self.assertAlmostEqual(r["net_bias"], 0.5)
        self.assertIn("nMANE", out)
        self.assertIn("runA", out)
        self.assertNotIn("mean +/- std", out)       # single run: no footer
        self.assertFalse((self.run / "net_metrics.json").exists())

    def test_bucket_val_forced_and_fallback(self):
        res, _ = self._main([str(self.run), "--bucket", "val"])
        self.assertEqual(res[0]["bucket"], "val")
        self.assertAlmostEqual(res[0]["nane_overall"], 0.25)
        # without a test CSV the default falls back to val
        (self.run / "test_predictions_final.csv").unlink()
        res, _ = self._main([str(self.run)])
        self.assertEqual(res[0]["bucket"], "val")
        # a forced test bucket must skip rather than fall back
        with self.assertRaises(SystemExit):
            self._main([str(self.run), "--bucket", "test"])

    def test_select_epoch_by_nane_picks_argmin(self):
        res, out = self._main([str(self.run), "--select-epoch-by", "nANE"])
        r = res[0]
        self.assertEqual(r["epoch"], "1")
        self.assertEqual(r["bucket"], "test")
        self.assertEqual(r["source_csv"], "data/test_predictions_epoch001.csv")
        self.assertAlmostEqual(r["nane_overall"], 0.5)   # epoch-1 TEST file
        self.assertIn("argmin = epoch 1", out)
        self.assertIn("searched epochs 0-2", out)

    def test_select_epoch_skips_when_test_epoch_csv_absent(self):
        (self.run / "data" / "test_predictions_epoch001.csv").unlink()
        with self.assertRaises(SystemExit):
            self._main([str(self.run), "--select-epoch-by", "nANE"])

    def test_select_epoch_skips_without_finite_val_nane(self):
        for ep in _EPOCH_VAL:
            _write_pred_csv(self.run / "data" / f"val_predictions_epoch{ep:03d}.csv",
                            [("V", 1, 1, 2, 0)])      # zero net -> inf
        with self.assertRaises(SystemExit):
            self._main([str(self.run), "--select-epoch-by", "nANE"])

    def test_write_and_multi_run_footer(self):
        run_b = Path(self._tmp.name) / "runB"
        _write_pred_csv(run_b / "test_predictions_final.csv", [("A", 2, 0, 3, 0)])
        res, out = self._main([str(Path(self._tmp.name) / "run*"), "--write"])
        self.assertEqual([r["run"] for r in res], ["runA", "runB"])
        self.assertIn("mean +/- std (n=2)", out)
        nm = json.loads((run_b / "net_metrics.json").read_text())
        self.assertAlmostEqual(nm["nane_overall"], 0.5)
        self.assertTrue(math.isnan(nm["nane_dnclips"]))
        self.assertEqual(nm["epoch"], "final")       # no metrics.json in runB
        # metrics.json of runA is untouched by --write
        self.assertEqual(json.loads((self.run / "metrics.json").read_text()),
                         {"selected_epoch": 2})


if __name__ == "__main__":
    unittest.main()
