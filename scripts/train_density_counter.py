"""Multi-clip count-loss training for the two-submodel DensityCounter.

Reads a train/val/test split from data/splits/<name>.json and evaluates on val
every epoch. LR halves on plateau, early-stops after N epochs without val
improvement.

`val` is for model selection only. The reported checkpoint is the epoch with
the best val nMAE (--select-metric, default nMAE), NOT the best val loss; the
LR scheduler and early stop still gate on the smoother log-MSE.

If the split JSON also carries a `test` list, it is evaluated every epoch and
logged under test_* columns in train_history.csv — report-only, gating nothing.
Splits under $LADS_DATA/splits all carry one: `test` is the set
every experiments_table.tsv number should come from, and nothing selects on it.
When test clips come from a different dataset than train/val (e.g. CFC26
train/val vs. LAD test), set `test_source` in the JSON and pass
--test-kymo-root.

Final reported metrics (from the selected val epoch):
  val_up_mse — mean over val clips of (pred_up - cve_up)^2
  val_dn_mse — mean over val clips of (pred_dn - cve_dn)^2
  val_{up,dn,total}_mae — per-clip MAE. total = up+dn per clip so a clip with
    1 upstream + 1 downstream fish contributes total=2.
  val_{up,dn,total}_rmse — per-clip RMSE, same total convention.
  val_net_{mae,rmse,bias}, val_net_rel_mean, val_tot_rel_mean,
  val_nane_overall, val_nane_dnclips — NET passage (up - dn) errors; see
    NET_METRICS. Reported for every run, selectable via --select-metric nANE.

Flow estimator (--output-mode flow, --loss-form net_rel*): the head emits a
SIGNED per-frame flow f(t) in fish/s (f>0 upstream, f<0 downstream; one fish's
presence integrates to +1 / -1, an up-then-back fish to a +1 and a -1 lobe).
The public prediction stays (B, 2, T) = (relu(f), relu(-f)), so every metric
above still computes from the same rows. CAVEAT: under a net-only loss pred_up
and pred_dn are NOT identified (only their difference is constrained), and the
relu split cannot hold up and dn mass in the same frame, so the flow head's
up/dn counts are lower bounds under opposite-direction overlap; --loss-form
net_rel+tot restores identification (net + total pin up and dn).

Usage:
  python scripts/train_density_counter.py \
      --split data/splits/cve_scale_train10.json \
      --fusion-type mlp_concat \
      --epochs 100 --lr 3e-4
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1]))
from paths import CFC26_DATA, LADS_DATA

import argparse
import csv
import functools
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.signal import find_peaks
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "models"))
sys.path.insert(0, str(_ROOT))
from density_counter import (  # noqa: E402
    BACKBONES,
    KymographDensityDataset, DensityCounter, collate_pad,
    build_clip_records, build_camera_month_rel_err,
    directional_count_loss, adapt_state_dict, weighted_directional_loss,
    tile_edges_s, cluster_edges_s, window_true_counts, edges_to_frame_index,
    windowed_count_loss,
    net_flow_loss, total_count_rel_loss, flow_frame_loss, flow_from_pred,
)
from eval_count import (  # noqa: E402
    nmae_per_clip, nmae_overall, nmne_overall, nmane_overall, cfc26_net_metrics, mae_rmse,
    wrae_overall, plot_per_camera_errors, net_error_stats, nane_per_clip,
)


# --------------------------------------------------------------------------
# Metric families
# --------------------------------------------------------------------------
# The up/dn/total metric names every report shares, in the order they appear in
# train_history.csv and metrics.json. The ORDER is load-bearing: it fixes the
# CSV column layout that scripts/build_experiments_table.py and friends read.
LINEAR_METRICS = ("up_mse", "dn_mse",
                  "up_mae", "dn_mae", "total_mae",
                  "up_rmse", "dn_rmse", "total_rmse",
                  "up_wrae", "dn_wrae", "total_wrae")
LOG_METRICS = ("up_log_mse", "dn_log_mse", "up_log_mae", "dn_log_mae")
# Net-passage (up - dn) error family, computed by eval_count.net_error_stats
# for every run. A separate tuple: its history columns are APPENDED after the
# existing layout, never interleaved. "nane_overall" (CFC26 Eq. 4 nANE =
# sum|D| / sum|net|, non-cancelling unlike nMNE/nMANE) is its own key, like
# "nmae_overall". nane_dnclips restricts that ratio to clips with gt_dn > 0:
# downstream is ~4% of CVe events, so a direction-blind predictor reporting
# TOTAL as net already scores nANE ~0.06 on v2_tier_cve val (0.08 train /
# 0.09 test) and only nane_dnclips can show the sign was learned. Report it
# wherever nANE is reported.
NET_METRICS = ("net_mae", "net_rmse", "net_bias", "net_rel_mean",
               "tot_rel_mean", "nane_dnclips")

# Model-selection approaches: each keeps its own best checkpoint, saved as
# model_best_<key>.pt when its val metric improves. All lower-is-better.
#
# Two distinct roles, deliberately decoupled:
#   --select-metric — which checkpoint IS the trained model. Defaults to nMAE
#     because nMAE is the metric the experiments are judged on; the loss is
#     only a surrogate for it, and the two routinely pick different epochs
#     (seed 0: nMAE picked epoch 24, logmse epoch 15).
#   GATE_SELECTOR — drives the LR plateau scheduler. Stays on the smooth
#     training-aligned log-MSE, which is what sched.step() consumes. The one
#     exception is the flow estimator: under --loss-form net_rel / net_rel+tot
#     the count objective is gone, so _gate_selector swaps the gate to the
#     val net_rel_mean ("netrel") — the same principle, training-aligned.
#   --early-stop-metric — drives ONLY the early-stop patience counter, and
#     defaults to the LR gate (_gate_selector: GATE_SELECTOR, or "netrel"
#     under the net_rel loss forms) so existing runs are unchanged. It was long
#     assumed nMAE was "too jumpy for patience counters" (being a ratio of sums
#     dominated by high-count clips); measured on the three CFC26->LAD100 seeds
#     that is backwards — nMAE's median epoch-to-epoch |relative change| is
#     0.4/0.5/4.8% against log-MSE's 1.1/1.8/10.1%, i.e. 2-3x SMOOTHER in every
#     seed. Summing over clips is what damps it. Gating the stop on log-MSE at
#     patience 20 discarded the reported nMAE checkpoint on 2 of those 3 seeds
#     (log-MSE bottoms out 9-35 epochs earlier than nMAE); gating on nMAE kept
#     it on all 3. Prefer --early-stop-metric nMAE when --select-metric is nMAE.
#   nANE / netrel — the flow-estimator pair. "nANE" is the reported net count
#     error (ratio of sums, dominated by the ~5 highest-|net| val clips);
#     "netrel" is the trained per-clip relative net error floored at 1 fish
#     (net_error_stats' net_rel_mean), which the LR gate uses under the
#     net_rel loss forms — see _gate_selector. Non-finite scores (nANE is inf
#     when the bucket's sum|net| is 0) never count as an improvement.
SELECTORS = {
    "logmse": lambda vm: vm["up_log_mse"] + vm["dn_log_mse"],
    "logMAE": lambda vm: vm["up_log_mae"] + vm["dn_log_mae"],
    "nMAE":   lambda vm: vm["nmae_overall"],
    "nANE":   lambda vm: vm["nane_overall"],
    "netrel": lambda vm: vm["net_rel_mean"],
}
GATE_SELECTOR = "logmse"
# metrics.json "scheduler_gate" label per gate selector.
GATE_LABELS = {
    "logmse": "val_log_mse (up+dn)",
    "netrel": "val_net_rel_mean (per-clip |net err| / max(|net|, floor))",
}

LOSS_FORMS = ("count", "net_rel", "net_rel+tot", "count+net_rel")

# Per-camera beta-binomial intra-clip correlation of fish direction on the
# 1,752 CVe clips (latex/fish_stats/data/results_direction.json,
# b_binomial_split.betabin_camera_p.<camera>.rho; fish_stats.pdf Table 1).
# Used by --v2-direction hybrid_neff (the effective-mark direction prior): n marks carry the direction
# information of n / (1 + (n - 1) rho) independent ones. POOLED is the
# fish-agnostic mean of the five, for a camera outside the table.
DIRECTION_RHO = {"LeftNear": 0.3515, "LeftFar": 0.1982, "Channel": 0.4216,
                 "RightNear": 0.2651, "RightFar": 0.1976}
DIRECTION_RHO_POOLED = 0.2868


def _gate_selector(loss_form: str) -> str:
    """The SELECTORS key the LR-plateau scheduler consumes for a loss form.

    Training-aligned per the principle above: the val loss-as-metric. Under
    the net_rel forms that is the floor-damped per-clip relative net error
    ("netrel"), NOT nANE — a ratio of sums that ~5 clips dominate. The
    count+net_rel form keeps the count gate, since its count term is intact.
    """
    return "netrel" if loss_form in ("net_rel", "net_rel+tot") else GATE_SELECTOR


def _improved(score: float, best: float) -> bool:
    """Lower-is-better improvement test shared by every selector. Non-finite
    scores are explicitly "no improvement" (inf < inf is False anyway, but
    nan would silently never compare — say it)."""
    return bool(np.isfinite(score)) and score < best - 1e-8

BUCKET_LABELS = ["0", "1-2", "3-9", "10-29", "30-99", "100-299", "300+"]

PEAK_THRESHOLD_MODES = ("relative", "absolute")
# Guards the relative mode against firing on float noise in a clip whose
# predicted density is essentially zero: with amax≈0 the height collapses to
# this floor, which nothing crosses, so _peak_sum correctly returns 0.
_PEAK_ABS_FLOOR = 1e-4


def _count_bucket(total_count: int) -> int:
    """Bucket a clip's total (up+dn) CVe count into a log-ish bin.
    Boundaries chosen for interpretability and roughly balanced widths
    at Kenai's typical count range (0 - ~1000)."""
    if total_count == 0: return 0
    if total_count <= 2: return 1
    if total_count <= 9: return 2
    if total_count <= 29: return 3
    if total_count <= 99: return 4
    if total_count <= 299: return 5
    return 6


# --------------------------------------------------------------------------
# Split + record plumbing
# --------------------------------------------------------------------------

def _load_split(path: Path):
    """Return (train_stems, val_stems, test_stems, test_source, test_labels,
    cal_stems, tier_map).

    `test` is optional — an absent/empty key yields an empty set and test-time
    evaluation is skipped. `test_source` ("cfc26"|"lad") says which record
    builder the test stems need; it defaults to whatever train/val use.
    `test_label_source` ("cve"|"adfg_extrap") says which labels to score test
    against — the 10k splits set "cve" while training on adfg_extrap. Both are
    defaults only; the matching CLI flag wins if passed.

    v2 day-blocked splits (setup/splits/build_v2_daysplit.py and the
    build_v2_variants.py arms) additionally carry a `cal` bucket — the
    conformal-calibration holdout, never trained or selected on — and a label
    tier + interval bounds per clip. Those come back as `cal_stems` and
    `tier_map`: stem -> {tier, lo, hi, wlo, whi, mlo, mhi} (hi/whi/mhi = -1
    means an unbounded upper end; wlo/whi are the conformal-widened band
    bounds; mlo/mhi the MLE-prior 99.99 % band carried by the CI-Gaussian
    split, setup/splits/build_v2_ci_gauss.py -- they default to lo/hi where a
    split does not carry them; clo/chi/cmu/csd the cluster-calibrated 95 %
    band, predictive mean and sd of setup/splits/build_v2_ci_cluster.py --
    clo/chi default to lo/hi, cmu/csd to None; mmed/amed the predictive
    medians of the MLE-prior and flat-prior F-cap predictives, carried by
    v2_tier_cve_ciband_median.json for --v2-gauss-centre median, default
    None; tlo/thi/tmed the 95 % band and predictive median of the
    clustered-arrivals (Thomas process) model, setup/splits/build_v2_ci_thomas.py
    -- tlo/thi (95 %) and t99lo/t99hi (99.99 %) default to lo/hi, tmed to None).
    Both are empty for v1 splits.
    """
    d = json.loads(path.read_text())
    def _stems(key):
        return {c["video_file"].rsplit(".", 1)[0] for c in d.get(key) or []}
    tier_map = {}
    for bucket in ("train", "cal", "val", "test"):
        for c in d.get(bucket) or []:
            if "tier" in c:
                tier_map[c["video_file"].rsplit(".", 1)[0]] = {
                    "tier": c["tier"], "lo": c["lo"], "hi": c["hi"],
                    "wlo": c.get("wlo", c["lo"]), "whi": c.get("whi", c["hi"]),
                    "mlo": c.get("mlo", c["lo"]), "mhi": c.get("mhi", c["hi"]),
                    "clo": c.get("clo", c["lo"]), "chi": c.get("chi", c["hi"]),
                    "cmu": c.get("cmu"), "csd": c.get("csd"),
                    "mmed": c.get("mmed"), "amed": c.get("amed"),
                    "tlo": c.get("tlo", c["lo"]), "thi": c.get("thi", c["hi"]),
                    "t99lo": c.get("t99lo", c["lo"]), "t99hi": c.get("t99hi", c["hi"]),
                    "tmed": c.get("tmed"), "tmean": c.get("tmean"),
                    "m95lo": c.get("m95lo", c["lo"]), "m95hi": c.get("m95hi", c["hi"]),
                    "m95med": c.get("m95med")}
    return (_stems("train"), _stems("val"), _stems("test"),
            d.get("test_source") or "", d.get("test_label_source") or "",
            _stems("cal"), tier_map)


def _effective_fps(native_fps: float, target_fps: float) -> float:
    step = max(1, int(round(native_fps / target_fps)))
    return native_fps / step


def _use_cve_label(rec: dict, label_source: str) -> bool:
    """Whether this clip's label comes from CVe clicks rather than the F-cap
    extrapolation. "cve_else_fcap" prefers the CVe re-annotation wherever it
    exists and falls back to the extrapolation otherwise."""
    return (label_source == "cve"
            or (label_source in ("cve_else_fcap", "adfg_raw")
                and rec.get("has_cve")))


def _true_counts(rec: dict, label_source: str) -> tuple[float, float]:
    """Integer per-direction ground-truth count for one clip.

    Not the sum of the constructed density target — that clips overlapping
    Gaussians and understates dense clips.
    """
    if _use_cve_label(rec, label_source):
        return (float(sum(1 for e in rec["events_cve"] if e.direction == "up")),
                float(sum(1 for e in rec["events_cve"] if e.direction == "dn")))
    if label_source in ("adfg_raw", "adfg_raw_all"):
        # Count up to t_F: the reviewer's RECORDED marks per direction (kings included; equal
        # to the ADFG header Upstream=/Downstream= totals on every v3 train clip),
        # never the F-cap extrapolation. Under --prefix-end last_small only the
        # marks inside the reviewed window count. Pair with --count-prefix-mask so
        # the predicted count is integrated over the same window.
        ev = rec.get("events_adfg") or []
        end_frame = rec.get("prefix_end_frame")    # set under --prefix-end last_small
        if end_frame is not None:
            # frame axis, like the window; an ADFG event without a Frame# (none
            # on this corpus) falls back to its wall-clock time vs prefix_end_s
            end_s = rec.get("prefix_end_s")
            ev = [e for e in ev
                  if (getattr(e, "frame", None) is not None and e.frame <= end_frame)
                  or (getattr(e, "frame", None) is None and end_s is not None
                      and e.t_s <= end_s)]
        return (float(sum(1 for e in ev if e.direction == "up")),
                float(sum(1 for e in ev if e.direction == "dn")))
    if rec.get("fcap_point_up") is not None:
        # TailFill mean (--fcap-point thomas_mean): the clustered-arrivals mean, split by
        # direction; a float, so it must not go through the int() below.
        return float(rec["fcap_point_up"]), float(rec["fcap_point_dn"])
    return float(int(rec["extrap_up"] or 0)), float(int(rec["extrap_dn"] or 0))


def _clip_events(rec: dict, label_source: str) -> list:
    """The event list the window ground truth is counted from.

    Mirrors _true_counts: windows must be built from the SAME events the
    clip-level count loss is scored against, or the two terms would pull
    towards different totals. Only the CVe/crossing branch has per-event
    times at all -- the F-cap extrapolation is a per-clip scalar with no time
    axis, so a clip whose label comes from it cannot be windowed and returns
    None to mark itself un-windowable.
    """
    if _use_cve_label(rec, label_source):
        return rec["events_cve"]
    return None


def _build_windows(recs: list[dict], n_frames: list[int], fps: list[float],
                   args, phase_s: float = 0.0):
    """Per-batch window tensors for windowed_count_loss.

    Returns (win_true (B, 2, W), edge_idx (B, W+1) long, win_mask (B, W) bool)
    padded to the batch's widest window count. Clips whose label source has no
    per-event times get a single whole-clip window, which reduces their
    contribution to exactly the clip-level count loss.
    """
    edges_per, true_per = [], []
    for rec, nf, f in zip(recs, n_frames, fps):
        events = _clip_events(rec, args.label_source)
        if events is None:
            e = tile_edges_s(nf, f, 0.0)
        elif args.window_mode == "cluster":
            e = cluster_edges_s(rec.get("track_spans") or [], nf, f,
                                gap_s=args.window_cluster_gap)
        else:
            e = tile_edges_s(nf, f, args.count_window_seconds, phase_s=phase_s)
        edges_per.append((e, nf, f))
        true_per.append(window_true_counts(events or [], e))
    W = max(t.shape[1] for t in true_per)
    B = len(recs)
    win_true = np.zeros((B, 2, W), dtype=np.float32)
    edge_idx = np.zeros((B, W + 1), dtype=np.int64)
    win_mask = np.zeros((B, W), dtype=bool)
    for i, ((e, nf, f), t) in enumerate(zip(edges_per, true_per)):
        w = t.shape[1]
        win_true[i, :, :w] = t
        idx = edges_to_frame_index(e, f, nf)
        edge_idx[i, :w + 1] = idx
        # Pad by repeating the last edge: the padded windows have zero width
        # and are masked out anyway, but a repeated edge keeps edge_idx
        # non-decreasing so the cumsum difference can never go negative.
        edge_idx[i, w + 1:] = idx[-1]
        win_mask[i, :w] = True
    return (torch.from_numpy(win_true), torch.from_numpy(edge_idx),
            torch.from_numpy(win_mask))


def _make_loader(dataset: KymographDensityDataset, batch_size: int,
                 num_workers: int, shuffle: bool, sampler=None) -> DataLoader:
    """Wrap dataset in a DataLoader with collate_pad and optional worker pool.

    pin_memory=True speeds up host→device transfer when num_workers>0. The
    dataset is picklable (plain dicts / paths / floats), so multiprocessing
    workers can each open PNGs in parallel — the main bottleneck at bs>1.

    sampler (mass sampling): an explicit torch Sampler; DataLoader forbids it together
    with shuffle=True, so shuffle is forced off when one is given. None (the
    default) leaves the loader exactly as before.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(shuffle if sampler is None else False),
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_pad,
        pin_memory=(num_workers > 0),
        persistent_workers=(num_workers > 0),
    )


def _to_device(batch: dict, device) -> dict:
    """Move all tensor values in a collated batch dict onto `device`."""
    return {
        k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
        for k, v in batch.items()
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _col(history: list[dict], key: str) -> list[float]:
    """One per-epoch column of `history` as floats, aligned to the epoch axis.

    Missing, blank, and None entries become nan: epochs that skipped the test
    eval carry no test_* keys, rows replayed from train_history.csv on resume
    carry strings (blank on runs that predate a column), and csv.DictReader
    fills a short row — a run killed mid-write — with None.
    """
    out = []
    for row in history:
        v = row.get(key, "")
        if v is None or isinstance(v, str):
            v = (v or "").strip()
            out.append(float(v) if v else float("nan"))
        else:
            out.append(float(v))
    return out


# --------------------------------------------------------------------------
# Peak / confidence diagnostic
# --------------------------------------------------------------------------

def _peak_height(density_1d: np.ndarray, peak_threshold: float,
                 mode: str = "absolute") -> float:
    """Resolve the absolute `height` handed to find_peaks.

    "absolute" is the historical behaviour: a fixed density amplitude (0.15)
    regardless of the clip's scale. That silently zeroes the whole
    peak/confidence diagnostic for models trained on sparse count regimes — a
    model whose density never rises above ~0.01 never registers a single peak,
    so ratio_up is 0 for every clip and corr(ratio, |err|) is NaN. Observed on
    the pre-Aug→Aug time split: pred_peaks_up was identically 0 at every epoch.

    "relative" scales the threshold by the clip's own peak amplitude, removing
    that amplitude dependence — but it does NOT yield a usable confidence
    signal: 0.15*amax is always below amax, so at least one peak is found by
    construction, and the ±3σ union window then covers essentially all the
    mass. Measured on the preAug→Aug checkpoint: ratio_up mean 0.999, median
    1.000 across all 100 val clips — saturated at 1, where absolute was stuck
    at 0. The dense regime under absolute does spread (0.100–0.992, std 0.234).

    Both modes are therefore flawed in opposite directions: absolute conflates
    "concentrated" with "large" (it zeroes 44/100 clips even in a dense
    regime), relative discards amplitude and saturates. A genuine fix needs a
    threshold-free concentration measure (Gini / normalized entropy). Default
    stays "absolute" so runs remain comparable.
    """
    if mode == "absolute":
        return peak_threshold
    if mode != "relative":
        raise ValueError(f"peak_threshold_mode must be one of "
                         f"{PEAK_THRESHOLD_MODES}, got {mode!r}")
    amax = float(density_1d.max()) if density_1d.size else 0.0
    return max(peak_threshold * amax, _PEAK_ABS_FLOOR)


def _find_density_peaks(density_1d: np.ndarray, fps: float,
                        peak_threshold: float, peak_threshold_mode: str,
                        min_peak_distance_s: float,
                        sigma_s: float) -> tuple[np.ndarray, int]:
    """Peak indices plus the half-width (in frames) of each peak's ±3σ window."""
    peaks, _ = find_peaks(
        density_1d,
        height=_peak_height(density_1d, peak_threshold, peak_threshold_mode),
        distance=max(1, int(round(min_peak_distance_s * fps))))
    return peaks, max(1, int(round(3.0 * sigma_s * fps)))


def _peak_sum(density_1d: np.ndarray, fps: float,
              peak_threshold: float = 0.15,
              peak_threshold_mode: str = "absolute",
              min_peak_distance_s: float = 1.0,
              sigma_s: float = 1.0) -> float:
    """Integrated count from detected peaks only: sum density under the UNION
    of ±3σ neighborhoods around each find_peaks hit — each frame counted at
    most once. Compare to total sum/fps — the ratio peaks / all is a natural
    confidence signal (mass concentrated at peaks vs diffuse background),
    bounded to [0, 1].

    Summing each peak's window independently instead double-counts density
    when peaks are <2·half_window apart; on dense cap-hit clips that pushed the
    ratio to 6-7× (nonsense as a fraction). Hence the union mask.
    """
    peaks, half_window = _find_density_peaks(
        density_1d, fps, peak_threshold, peak_threshold_mode,
        min_peak_distance_s, sigma_s)
    if len(peaks) == 0:
        return 0.0
    mask = np.zeros(len(density_1d), dtype=bool)
    for pk in peaks:
        mask[max(0, pk - half_window):min(len(density_1d), pk + half_window)] = True
    return float(density_1d[mask].sum() / fps)


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------

def _net_summary_line(m: dict) -> str:
    """One print line of the net-passage family of an _eval() metrics dict.
    nANE(dn clips) is nan when the bucket has no downstream clip."""
    return (f"  net MAE/RMSE/bias = {m['net_mae']:.3f}/{m['net_rmse']:.3f}/"
            f"{m['net_bias']:+.3f}  nANE = {m['nane_overall']:.4f}  "
            f"nANE(dn clips) = {m['nane_dnclips']:.4f}  "
            f"net_rel_mean = {m['net_rel_mean']:.4f}  "
            f"tot_rel_mean = {m['tot_rel_mean']:.4f}")


def _count_error_stats(rows: list[dict]) -> dict:
    """Count-space MSE and log1p-space MSE/MAE aggregated over `rows`."""
    pu = np.array([r["pred_up"] for r in rows], dtype=float)
    tu = np.array([r["true_up"] for r in rows], dtype=float)
    pd_ = np.array([r["pred_dn"] for r in rows], dtype=float)
    td = np.array([r["true_dn"] for r in rows], dtype=float)
    lu_p, lu_t = np.log1p(np.maximum(pu, 0.0)), np.log1p(tu)
    ld_p, ld_t = np.log1p(np.maximum(pd_, 0.0)), np.log1p(td)
    return {
        "up_mse": float(np.mean((pu - tu) ** 2)),
        "dn_mse": float(np.mean((pd_ - td) ** 2)),
        "up_log_mse": float(np.mean((lu_p - lu_t) ** 2)),
        "dn_log_mse": float(np.mean((ld_p - ld_t) ** 2)),
        "up_log_mae": float(np.mean(np.abs(lu_p - lu_t))),
        "dn_log_mae": float(np.mean(np.abs(ld_p - ld_t))),
    }


def _eval(model, dataset, records: list[dict], device,
          target_fps: float,
          plots_dir: Path | None = None,
          batch_size: int = 1,
          num_workers: int = 0,
          label_source: str = "cve",
          peak_threshold: float = 0.15,
          peak_threshold_mode: str = "absolute",
          flow_panel: bool = False,
          net_rel_floor: float = 1.0) -> tuple[list[dict], dict]:
    """Forward pass over every clip in `dataset`. Returns (rows, metrics).

    rows carry (stem, camera, true_up, true_dn, pred_up, pred_dn,
    pred_peaks_up, pred_peaks_dn, ratio_up, ratio_dn) per clip, then the net
    columns (pred_net, true_net, net_err = pred_net - true_net, nane = the
    per-clip |net_err| / |true_net|, blank when true_net == 0). The
    ratio = Σ_peaks / max(Σ_all_over_fps, eps) is a label-free confidence
    signal: near 1 means mass is concentrated at detected peaks; << 1 means
    the density is spread diffusely.

    metrics carry LINEAR/LOG_METRICS, nmae/nmne/nmane_overall, and for every
    run NET_METRICS + nane_overall (net_error_stats, rel_floor =
    net_rel_floor). pred_net = pred_up - pred_dn: for the flow head that is
    sum f / fps exactly; for the 2-channel heads it is the net density. Under
    a net-only loss the flow head's pred_up / pred_dn are lower bounds (see
    the module docstring), so read the up/dn columns of such runs with care.

    If plots_dir is not None, save a per-clip prediction plot to
    plots_dir/{stem}_val_pred.png — 2 panels, or 3 with flow_panel (signed
    flow + cumulative net). Only enable this for the final eval — skipped
    during in-epoch val to avoid the slowdown.
    """
    model.eval()
    rows = []
    # Sequential DataLoader, so batches arrive in `records` order; look records
    # up by stem anyway to stay robust to worker interleaving.
    loader = _make_loader(dataset, batch_size=batch_size,
                          num_workers=num_workers, shuffle=False)
    stem_to_rec = {r["stem"]: r for r in records}
    with torch.no_grad():
        for b in loader:
            b = _to_device(b, device)
            pred_batch = model(b["xt"], b["yt"], b["camera_id"],
                               b["y_meter_range"], aux=b.get("aux"))
            # Per-sample so per-clip metrics / plots / peaks stay intact.
            for k, stem in enumerate(b["stems"]):
                rec = stem_to_rec[stem]
                camera = b["cameras"][k]
                fps = _effective_fps(rec["frame_rate"], target_fps)
                n_frames = int(b["n_frames"][k])
                pred = pred_batch[k:k + 1, :, :n_frames]
                pred_up_arr = pred[0, 0].cpu().numpy()
                pred_dn_arr = pred[0, 1].cpu().numpy()
                pred_up = float(pred_up_arr.sum() / fps)
                pred_dn = float(pred_dn_arr.sum() / fps)
                true_up, true_dn = _true_counts(rec, label_source)

                # Mirrors the dataset's target-construction sigma: F-cap
                # corrected clips get wider Gaussians (2.5 s) because their
                # event times are reconstructed, not clicked.
                sigma_s = 2.5 if int(rec["fcap_correction_applied"]) == 1 else 1.0
                peaks_up = _peak_sum(pred_up_arr, fps, sigma_s=sigma_s,
                                     peak_threshold=peak_threshold,
                                     peak_threshold_mode=peak_threshold_mode)
                peaks_dn = _peak_sum(pred_dn_arr, fps, sigma_s=sigma_s,
                                     peak_threshold=peak_threshold,
                                     peak_threshold_mode=peak_threshold_mode)
                eps = 1e-6
                ratio_up = peaks_up / max(pred_up, eps)
                ratio_dn = peaks_dn / max(pred_dn, eps)
                nmae = nmae_per_clip(pred_up, true_up, pred_dn, true_dn)
                pred_net = pred_up - pred_dn
                true_net = true_up - true_dn
                nane = nane_per_clip(pred_up, true_up, pred_dn, true_dn)
                rows.append({
                    "stem": stem,
                    "camera": camera,
                    "true_up": true_up, "true_dn": true_dn,
                    "pred_up": pred_up, "pred_dn": pred_dn,
                    "pred_peaks_up": peaks_up, "pred_peaks_dn": peaks_dn,
                    "ratio_up": ratio_up, "ratio_dn": ratio_dn,
                    # T_i for WRAE weighting (Eq. 9 of OMAN paper)
                    "n_frames": n_frames,
                    # inf on zero-gt clips would poison downstream mean() — store blank
                    "nmae": nmae if np.isfinite(nmae) else "",
                    # Net passage; nane is inf on zero-net clips — blank, as nmae.
                    "pred_net": pred_net, "true_net": true_net,
                    "net_err": pred_net - true_net,
                    "nane": nane if np.isfinite(nane) else "",
                })

                if plots_dir is not None:
                    nmae_str = (f"nMAE={nmae:.3f}" if np.isfinite(nmae)
                                else f"nMAE=inf (gt=0, FP={pred_up + pred_dn:.1f})")
                    _save_val_pred_plot(
                        stem=stem, camera=camera,
                        pred=pred[0].cpu().numpy(),
                        target=b["target"][k, :, :n_frames].cpu().numpy(),
                        ev_up=[e.t_s for e in rec["events_cve"] if e.direction == "up"],
                        ev_dn=[e.t_s for e in rec["events_cve"] if e.direction == "dn"],
                        fps=fps, sigma_s=sigma_s,
                        peak_threshold=peak_threshold,
                        peak_threshold_mode=peak_threshold_mode,
                        title_extra=(f"  |  {nmae_str}  |  confidence up={ratio_up:.2f} "
                                     f"dn={ratio_dn:.2f}"),
                        out_path=plots_dir / f"{stem}_val_pred.png",
                        flow_panel=flow_panel, true_net=true_net,
                    )

    pred_ups = [r["pred_up"] for r in rows]
    true_ups = [r["true_up"] for r in rows]
    pred_dns = [r["pred_dn"] for r in rows]
    true_dns = [r["true_dn"] for r in rows]
    stats = _count_error_stats(rows)
    mr = mae_rmse(pred_ups, true_ups, pred_dns, true_dns)
    wr = wrae_overall(pred_ups, true_ups, pred_dns, true_dns,
                      clip_lengths=[r["n_frames"] for r in rows])
    merged = {**stats, **mr, **wr}
    metrics = {k: merged[k] for k in (*LINEAR_METRICS, *LOG_METRICS)}
    metrics["nmae_overall"] = nmae_overall(pred_ups, true_ups, pred_dns, true_dns)
    # CFC26 net-movement metrics (CFC26.pdf Eq. 4): signed net error and its
    # dominant-direction-signed variant. Not in the history CSV (its column
    # layout is load-bearing) — metrics.json + prints only.
    metrics["nmne_overall"] = nmne_overall(pred_ups, true_ups, pred_dns, true_dns)
    metrics["nmane_overall"] = nmane_overall(pred_ups, true_ups, pred_dns, true_dns)
    # CFC26-literal nMNE/nMANE (image left/right via each clip's camera upstream
    # direction) -- the evaluation basis since 2026-09-14. nan for cameras with
    # no known orientation (e.g. CFC26 strata), never a mis-oriented number.
    metrics.update(cfc26_net_metrics(pred_ups, true_ups, pred_dns, true_dns,
                                     [r["camera"] for r in rows]))
    # Net-passage family, every run: NET_METRICS + the non-cancelling nANE.
    net = net_error_stats(pred_ups, true_ups, pred_dns, true_dns,
                          rel_floor=net_rel_floor)
    for k in NET_METRICS:
        metrics[k] = net[k]
    metrics["nane_overall"] = net["nane_overall"]
    return rows, metrics


def _per_camera(rows: list[dict], net_rel_floor: float = 1.0) -> dict:
    per = defaultdict(list)
    for r in rows:
        per[r["camera"]].append(r)
    out = {}
    for cam, rs in per.items():
        pu = [r["pred_up"] for r in rs]; tu = [r["true_up"] for r in rs]
        pd_ = [r["pred_dn"] for r in rs]; td = [r["true_dn"] for r in rs]
        stats = _count_error_stats(rs)
        out[cam] = {
            "n": len(rs),
            "up_mse": stats["up_mse"],
            "dn_mse": stats["dn_mse"],
            **mae_rmse(pu, tu, pd_, td),
            **wrae_overall(pu, tu, pd_, td,
                           clip_lengths=[r.get("n_frames", 1) for r in rs]),
            **net_error_stats(pu, tu, pd_, td, rel_floor=net_rel_floor),
        }
    return out


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------

def _save_val_pred_plot(stem: str, camera: str,
                        pred: np.ndarray, target: np.ndarray,
                        ev_up: list[float], ev_dn: list[float],
                        fps: float, sigma_s: float,
                        out_path: Path,
                        peak_threshold: float = 0.15,
                        peak_threshold_mode: str = "absolute",
                        min_peak_distance_s: float = 1.0,
                        title_extra: str = "",
                        flow_panel: bool = False,
                        true_net: float | None = None) -> None:
    """Per-clip 2-panel plot: upstream + downstream density prediction overlaid
    on target, event ticks, per-peak local counts, and totals.

    flow_panel adds a THIRD panel (sharex) with the signed flow
    f = pred[0] - pred[1] (blue above 0, orange below), up click ticks above
    the axis / dn ticks below, the cumulative net sum f / fps on a twin axis,
    and a "net pred | net true | nANE_clip" box. true_net defaults to the
    tick counts (len(ev_up) - len(ev_dn)); the caller passes the label it
    scored against when that differs (F-cap extrapolated labels). With
    flow_panel=False the 2-panel figure is exactly as before.
    """
    t = np.arange(pred.shape[1]) / fps

    n_panels = 3 if flow_panel else 2
    fig, axes = plt.subplots(n_panels, 1,
                             figsize=(14, 6.5 if n_panels == 2 else 9.5),
                             sharex=True, gridspec_kw={"hspace": 0.30})
    for ax, ch, lbl, color, evs, tgt in [
        (axes[0], 0, "upstream", "#1f77b4", ev_up, target[0]),
        (axes[1], 1, "downstream", "#ff7f0e", ev_dn, target[1]),
    ]:
        ax.plot(t, tgt, color=color, ls="--", lw=1.0, alpha=0.55,
                label=f"{lbl} target")
        ax.plot(t, pred[ch], color=color, lw=1.4, label=f"{lbl} pred")
        for ev in evs:
            ax.axvline(ev, color=color, ls=":", alpha=0.35, lw=0.8)

        peaks, half_window = _find_density_peaks(
            pred[ch], fps, peak_threshold, peak_threshold_mode,
            min_peak_distance_s, sigma_s)
        # Build a union mask over ±half_window neighborhoods and count each
        # frame once. Per-peak annotations show the unique contribution: the
        # density under [pk-half, pk+half] not already claimed by an earlier
        # peak's window. Sum of unique contributions == Σ_peaks (union), so the
        # annotations and the summary line agree.
        claimed = np.zeros(pred.shape[1], dtype=bool)
        for pk in peaks:
            lo = max(0, pk - half_window)
            hi = min(pred.shape[1], pk + half_window)
            unique_c = float(pred[ch, lo:hi][~claimed[lo:hi]].sum()) / fps
            claimed[lo:hi] = True
            ax.annotate(f"{unique_c:.1f}",
                        xy=(pk / fps, pred[ch, pk]),
                        xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8,
                        color=color, weight="bold",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white",
                                  ec=color, lw=0.6, alpha=0.85))
        total_pred = pred[ch].sum() / fps
        peak_count = float(pred[ch, claimed].sum()) / fps if claimed.any() else 0.0
        ax.text(
            0.005, 0.98,
            (f"{lbl}:  Σ_all/fps = {total_pred:.2f}  |  "
             f"Σ_peaks (union) = {peak_count:.2f}  |  "
             f"ratio = {peak_count / max(total_pred, 1e-6):.2f}  |  "
             f"N_true = {len(evs)}"),
            transform=ax.transAxes, ha="left", va="top",
            fontsize=9, color=color,
            bbox=dict(boxstyle="round,pad=0.3", fc="white",
                      ec=color, lw=0.7, alpha=0.9),
        )
        ax.set_ylabel(lbl)
        ax.set_ylim(-0.05, 1.1)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=9)
    if flow_panel:
        _draw_flow_panel(axes[2], t, pred, ev_up, ev_dn, fps,
                         true_net=(float(len(ev_up) - len(ev_dn))
                                   if true_net is None else float(true_net)))
    axes[-1].set_xlabel("seconds from clip start")
    # title_extra is where nMAE + confidence live; already formatted by caller.
    axes[0].set_title(
        f"{camera}  {stem}  —  final directional predictions vs target "
        f"(n_up={len(ev_up)}, n_dn={len(ev_dn)}){title_extra}",
        fontsize=10,
    )
    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def _draw_flow_panel(ax, t: np.ndarray, pred: np.ndarray,
                     ev_up: list[float], ev_dn: list[float], fps: float,
                     true_net: float) -> None:
    """The signed-flow panel of _save_val_pred_plot. f = pred[0] - pred[1]
    is exactly the flow head's output (relu(f) - relu(-f) == f); for the
    2-channel heads it is the net density. y is autoscaled to f with room
    above / below for the click ticks."""
    f = pred[0] - pred[1]
    ax.fill_between(t, f, 0.0, where=f > 0, color="#1f77b4", alpha=0.55,
                    lw=0, label="flow > 0 (upstream)")
    ax.fill_between(t, f, 0.0, where=f < 0, color="#ff7f0e", alpha=0.55,
                    lw=0, label="flow < 0 (downstream)")
    ax.plot(t, f, color="black", lw=0.6, alpha=0.6)
    ax.axhline(0.0, color="gray", lw=0.8)
    lo = min(float(f.min()), 0.0)
    hi = max(float(f.max()), 0.0)
    span = max(hi - lo, 1e-3)
    pad = 0.18 * span
    if ev_up:
        ax.eventplot(ev_up, lineoffsets=hi + pad / 2, linelengths=pad * 0.8,
                     colors="#1f77b4", lw=1.8, label="up clicks")
    if ev_dn:
        ax.eventplot(ev_dn, lineoffsets=lo - pad / 2, linelengths=pad * 0.8,
                     colors="#ff7f0e", lw=1.8, label="dn clicks")
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_ylabel("signed flow (fish/s)")
    ax.grid(True, alpha=0.3)

    cum = np.cumsum(f) / fps
    ax2 = ax.twinx()
    ax2.plot(t, cum, color="#2ca02c", ls="--", lw=1.2, label="cumulative net")
    ax2.set_ylabel("cumulative net (fish)", color="#2ca02c")
    ax2.tick_params(axis="y", labelcolor="#2ca02c")

    pred_net = float(cum[-1]) if len(cum) else 0.0
    nane_clip = (abs(pred_net - true_net) / abs(true_net)
                 if true_net != 0 else float("inf"))
    nane_str = (f"{nane_clip:.3f}" if np.isfinite(nane_clip)
                else f"inf (net=0, |err|={abs(pred_net - true_net):.2f})")
    ax.text(0.005, 0.98,
            f"net pred = {pred_net:.2f}  |  net true = {true_net:g}  |  "
            f"nANE_clip = {nane_str}",
            transform=ax.transAxes, ha="left", va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black",
                      lw=0.7, alpha=0.9))
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)


def _plot_training_curves(history: list[dict], out_path: Path, *,
                          has_test: bool, test_source: str, n_test: int,
                          best_epoch: int) -> None:
    n_panels = 4 if has_test else 3
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 4))

    # Left panel: like-for-like comparison in log-space, count-only.
    # train_log_loss is a per-clip mean-over-directions (what
    # directional_count_loss returns); val_log_loss_sum is the sum
    # (up_log_mse + dn_log_mse), so halve val/test to match train's units.
    axes[0].plot(_col(history, "train_log_loss"), label="train (count-only, log)")
    axes[0].plot([v / 2.0 for v in _col(history, "val_log_loss_sum")],
                 label="val (count-only, log)")
    axes[0].plot(_col(history, "train_loss_total"),
                 label="train (total optimizer loss)",
                 color="gray", linestyle=":", alpha=0.7)
    axes[0].plot(_col(history, "val_optimizer_count"),
                 label="val (count-mix ≈ optimizer w/o reg)",
                 color="darkgray", linestyle="--", alpha=0.8)
    if has_test:
        axes[0].plot([v / 2.0 for v in _col(history, "test_log_loss_sum")],
                     label="test (count-only, log)", color="C3", alpha=0.9)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("log-space MSE (per direction)")
    axes[0].set_title("Loss curves — like-for-like log-space")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(_col(history, "val_up_mse"), label="val up MSE (count-space)",
                 color="C0")
    axes[1].plot(_col(history, "val_dn_mse"), label="val dn MSE (count-space)",
                 color="C1")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("MSE (count², log y-axis)")
    axes[1].set_title("Val per-direction MSE (reporting)"); axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(_col(history, "lr"), color="C2")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("epoch"); axes[2].set_ylabel("learning rate")
    axes[2].set_title("LR schedule (plateau)"); axes[2].grid(True, alpha=0.3)

    if has_test:
        ax = axes[3]
        ax.plot(_col(history, "test_total_mae"), color="C3",
                label="test total MAE")
        ax.set_xlabel("epoch"); ax.set_ylabel("total MAE (counts)", color="C3")
        ax.tick_params(axis="y", labelcolor="C3")
        ax.grid(True, alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(_col(history, "test_nmae_overall"), color="C4", ls="--",
                 label="test nMAE")
        ax2.set_ylabel("nMAE", color="C4")
        ax2.tick_params(axis="y", labelcolor="C4")
        if best_epoch >= 0:
            ax.axvline(best_epoch, color="gray", ls=":", lw=1,
                       label=f"best-val epoch ({best_epoch})")
        ax.set_title(f"Test ({test_source}, n={n_test}) per epoch")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")

    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def _plot_val_scatter(rows: list[dict], nmae: float, out_path: Path,
                      nane: float = float("nan")) -> None:
    """Predicted vs true per-direction counts, coloured by camera, plus a
    third panel of predicted vs true NET (up - dn) passage."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5))
    cams = [r["camera"] for r in rows]
    for ax, direction in zip(axes[:2], ["up", "dn"]):
        xs = np.array([r[f"true_{direction}"] for r in rows])
        ys = np.array([r[f"pred_{direction}"] for r in rows])
        for cam in sorted(set(cams)):
            m = np.array([c == cam for c in cams])
            ax.scatter(xs[m], ys[m], alpha=0.7, s=32, label=cam)
        top = max(xs.max(), ys.max(), 1.0) * 1.05
        ax.plot([0, top], [0, top], "--", color="gray", linewidth=1)
        ax.set_xlabel(f"true {direction} (CVe)")
        ax.set_ylabel(f"predicted {direction}")
        ax.set_title(f"{direction}stream — val (n={len(xs)})")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    ax = axes[2]
    xs = np.array([r["true_up"] - r["true_dn"] for r in rows])
    ys = np.array([r["pred_up"] - r["pred_dn"] for r in rows])
    for cam in sorted(set(cams)):
        m = np.array([c == cam for c in cams])
        ax.scatter(xs[m], ys[m], alpha=0.7, s=32, label=cam)
    lo = min(xs.min(), ys.min(), 0.0) * 1.05
    top = max(xs.max(), ys.max(), 1.0) * 1.05
    ax.plot([lo, top], [lo, top], "--", color="gray", linewidth=1)
    ax.axhline(0.0, color="gray", lw=0.5, alpha=0.5)
    ax.axvline(0.0, color="gray", lw=0.5, alpha=0.5)
    ax.set_xlabel("true net (up - dn)")
    ax.set_ylabel("predicted net")
    ax.set_title(f"net passage — val (n={len(xs)})")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.suptitle(f"val_scatter — overall nMAE = {nmae:.3f} | nANE = {nane:.3f}",
                 fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


def _plot_confidence(rows: list[dict], out_path: Path) -> tuple[float, float]:
    """Confidence analysis — ratio = Σ_peaks / Σ_all_over_fps.

    1.0 = all predicted mass sits at detected peaks (tight localization);
    << 1 = mass is diffuse background noise. Correlated against error to see
    whether it is a useful confidence signal. Returns the two Pearson r's.
    """
    ratios_up = np.array([r["ratio_up"] for r in rows])
    ratios_dn = np.array([r["ratio_dn"] for r in rows])
    err_up = np.array([abs(r["pred_up"] - r["true_up"]) for r in rows])
    err_up_log = np.array([abs(np.log1p(max(r["pred_up"], 0)) -
                               np.log1p(r["true_up"])) for r in rows])
    cams = [r["camera"] for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].hist(ratios_up, bins=25, color="#1f77b4", alpha=0.7,
                 edgecolor="black", label="up")
    axes[0].hist(ratios_dn, bins=25, color="#ff7f0e", alpha=0.5,
                 edgecolor="black", label="dn")
    axes[0].axvline(1.0, color="gray", ls="--", lw=1,
                    label="ratio=1 (fully peaked)")
    axes[0].set_xlabel("Σ_peaks / Σ_all_over_fps")
    axes[0].set_ylabel("val clips")
    axes[0].set_title("Confidence distribution (val)")
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    corrs = []
    for ax, err, ylabel, title in [
        (axes[1], err_up, "|pred_up − true_up|  (linear)",
         "Confidence vs. absolute error — up"),
        (axes[2], err_up_log, "|log1p(pred_up) − log1p(true_up)|",
         "Confidence vs. log-space error — up"),
    ]:
        for cam in sorted(set(cams)):
            m = np.array([c == cam for c in cams])
            ax.scatter(ratios_up[m], err[m], s=32, alpha=0.7, label=cam)
        ax.set_xlabel("up confidence (ratio_up)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        r = np.corrcoef(ratios_up, err)[0, 1] if len(ratios_up) > 1 else 0.0
        corrs.append(r)
        ax.text(0.02, 0.98, f"Pearson r = {r:+.3f}",
                transform=ax.transAxes, va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.9),
                fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
    axes[1].set_yscale("symlog", linthresh=1)

    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    return corrs[0], corrs[1]


# --------------------------------------------------------------------------
# Loss terms
# --------------------------------------------------------------------------

def _mv_consistency(xt_emb, yt_emb, mask, variant="teacher", n_events=None):
    """Multi-view consistency: make the yt view's per-frame activity profile
    co-vary with xt's, so both views agree on WHEN something is happening.

    The original formulation (probability-normalize each view's norm trace
    over T frames, squared diff, mean over frames) was double-normalized:
    its theoretical maximum is 2/T (~7e-4 at T~3000) and typical values are
    ~1/T^2 — it printed as mv=0.0000 and contributed no usable gradient at
    any weight. Replaced 2026-08-21 with 1 - Pearson correlation between
    the two views' embedding-norm traces: bounded [0, 2], T-invariant,
    scale-invariant per trace (safe with un-normalized no-LN embeddings),
    and maximal (~2) for a suppression-coded yt branch whose trace
    anti-correlates with xt's — exactly the failure this term targets.

    variant="teacher": the xt trace is detached, so the reliable view
    teaches yt without being dragged toward it. variant="symmetric":
    gradient flows into both views.

    Zero-event clips are excluded via n_events (B,) when given — a flat xt
    trace makes the correlation pure noise. xt_emb/yt_emb (B, embed_dim, T),
    mask (B, T). Returns a scalar."""
    # Zero out padded frames pre-norm; padding then contributes nothing.
    m = mask.unsqueeze(1).float()                                  # (B, 1, T)
    xt_int = (xt_emb * m).norm(dim=1)                              # (B, T)
    yt_int = (yt_emb * m).norm(dim=1)                              # (B, T)
    if variant == "teacher":
        xt_int = xt_int.detach()
    mf = mask.float()
    cnt = mf.sum(dim=1).clamp(min=1.0)                             # (B,)

    def _center(v):
        mu = (v * mf).sum(dim=1, keepdim=True) / cnt.unsqueeze(1)
        return (v - mu) * mf                                       # 0 on padding

    xc, yc = _center(xt_int), _center(yt_int)
    cov = (xc * yc).sum(dim=1)
    denom = (xc.pow(2).sum(dim=1).sqrt()
             * yc.pow(2).sum(dim=1).sqrt()).clamp(min=1e-6)
    loss_b = 1.0 - cov / denom                                     # (B,)
    if n_events is not None:
        keep = (n_events > 0).float()
        return (loss_b * keep).sum() / keep.sum().clamp(min=1.0)
    return loss_b.mean()


def _tv(pred, mask):
    """Total variation over the predicted density. pred (B, 2, T), mask (B, T).
    Only counts diffs where both endpoints are valid — padding always trails."""
    diffs = (pred[:, :, 1:] - pred[:, :, :-1]).abs()               # (B, 2, T-1)
    valid = (mask[:, 1:] & mask[:, :-1]).float().unsqueeze(1)      # (B, 1, T-1)
    return (diffs * valid).sum() / valid.expand_as(diffs).sum().clamp(min=1e-6)


def _count_loss(pred, tgt, weight, fps, true_counts, mask, sigma, args,
                mix_weights, windows=None):
    """The count objective. `windows` is (win_true, edge_idx, win_mask) when
    windowed counting is on.

    With --window-loss-mode replace the windowed term IS this loss; with 'add'
    it rides on top of the unchanged clip-level term. The same --linear-log-mix
    weights apply to both, so an arm differs from baseline only in the window
    width. One window per clip makes the two paths numerically identical, which
    is what the identity case is for.
    """
    if windows is not None and args.window_loss_mode == "replace":
        # --window-loss-weight scales the term in BOTH modes. It matters in
        # 'replace' too: per-window counts are small, so their squared errors
        # are one to two orders of magnitude below the clip-level term's, and
        # an unscaled swap quietly drops the effective learning rate on the
        # count objective (measured: train loss 37.9 -> 1.6 at epoch 0 on the
        # same data).
        return args.window_loss_weight * _windowed_term(
            pred, weight, fps, windows, args, mix_weights)
    base = _clip_count_loss(pred, tgt, weight, fps, true_counts, mask, sigma,
                            args, mix_weights)
    if windows is not None:
        base = base + args.window_loss_weight * _windowed_term(
            pred, weight, fps, windows, args, mix_weights)
    return base


def _windowed_term(pred, weight, fps, windows, args, mix_weights):
    win_true, edge_idx, win_mask = windows
    def _w(scale):
        return windowed_count_loss(pred, win_true, edge_idx, win_mask, weight,
                                   fps=fps, scale=scale,
                                   fish_weight=args.window_fish_weight)
    if mix_weights is not None:
        return mix_weights[0] * _w("linear") + mix_weights[1] * _w("log")
    return _w("log" if args.loss_scale == "log" else args.loss_scale)


def _clip_count_loss(pred, tgt, weight, fps, true_counts, mask, sigma, args,
                     mix_weights):
    if mix_weights is not None:
        lin = directional_count_loss(pred, tgt, weight, mask=mask, fps=fps,
                                     scale="linear", true_counts=true_counts)
        log = directional_count_loss(pred, tgt, weight, mask=mask, fps=fps,
                                     scale="log", true_counts=true_counts,
                                     sigma=sigma, tol=args.loss_tol,
                                     inside_weight=args.loss_inside_weight)
        return mix_weights[0] * lin + mix_weights[1] * log
    return directional_count_loss(pred, tgt, weight, mask=mask, fps=fps,
                                  scale=("log" if sigma is not None
                                         else args.loss_scale),
                                  true_counts=true_counts,
                                  sigma=sigma, tol=args.loss_tol,
                                  inside_weight=args.loss_inside_weight)


def _interval_term(pred, mask, fps, recs, aug_dup, aug_ddn, device,
                   direction="none", direction_weight=1.0, flipped=False,
                   mode="hinge", gauss_z=1.96, gauss_sigma_floor=1.0,
                   gauss_space="linear"):
    """Interval-censored count loss for v2 band / lower_bound tier clips.

    mode="hinge" (--v2-loss interval): the predicted TOTAL count (up+dn —
    the extrapolated bounds carry no direction) is hinged against the
    clip's [v2_lo, v2_hi] in log1p space: zero loss anywhere inside the
    interval, squared log-distance to the nearest edge outside it.

    mode="gaussian" (--v2-loss gaussian, the CI-Gaussian
    arms): the interval is read as the central
    (1 - alpha) band of a Gaussian on the total — centre c = (lo + hi)/2
    (or, under --v2-gauss-centre median, the predictive median stored on the
    record as v2_gc with v2_gsd = the same half-width / z),
    sd = max((hi - lo)/2 / z_{1-alpha/2}, floor) — and the clip pays the
    Gaussian negative log-likelihood 0.5 * ((tot - c)/sd)^2. The penalty is
    zero only at the band centre and grows quadratically, so a prediction
    inside the band still has a gradient toward the centre (the hinge has
    none), while a wide band (a soft label) weighs less than a narrow one
    (1/sd^2). At the band edge the penalty is z^2/2 (7.6 for a 99.99 % band,
    1.9 for a 95 % one). gauss_space="linear" works on the count itself
    (the space the band was constructed in; the floor is in fish);
    "log" applies the same construction to log1p(count) with the floor in
    log1p units. An unbounded upper end (v2_hi = -1) has no centre and keeps
    the one-sided log1p hinge below lo.

    v2_hi = -1 encodes an unbounded upper end (stopped-early clips are
    floors, not intervals). Augmentation deltas shift the bounds along with
    the clip's fish content. Totals are flip-invariant, so the spatial flip
    augment needs no special-casing. Returns the mean over the batch's
    interval clips (zero tensor if none).

    direction="hybrid" adds, on the same clips, the directional
    evidence the OBSERVED marks actually carry — never the extrapolation:
      floors  relu(log1p(marks_up) - log1p(pred_up))^2 (+ dn) — one-sided,
              as hard as the tier's total floor (recorded clicks are real
              fish, so each direction must reach at least its own marks);
      ratio   conf * (pred_up/(tot) - p_obs)^2 with the Beta-smoothed
              observed fraction p_obs = (m_up+1)/(m_up+m_dn+2) and
              conf = (m_up+m_dn)/(m_up+m_dn+2) — a 5-up/0-dn window is
              evidence for mostly-up, not proof of zero-down (the
              Beta-thinning lesson of the grid-CI work).
    NOTE: not flip-safe on its own — the caller must swap the per-clip mark
    counts when the spatial flip augment fires (it swaps pred's channels).
    """
    sel = torch.tensor([1.0 if r.get("v2_iv") else 0.0 for r in recs],
                       device=device, dtype=torch.float32)
    if sel.sum() == 0:
        return pred.sum() * 0.0
    cnt = (pred * mask.unsqueeze(1)).sum(dim=2) / fps.unsqueeze(1)   # (B, 2)
    cnt = cnt.clamp(min=0.0)
    tot = cnt.sum(dim=1)                                             # (B,)
    delta = torch.tensor([float(u) + float(d) for u, d in zip(aug_dup, aug_ddn)],
                         device=device, dtype=torch.float32)
    lo = torch.tensor([float(r.get("v2_lo") or 0.0) for r in recs],
                      device=device, dtype=torch.float32) + delta
    hi_raw = torch.tensor([float(-1.0 if r.get("v2_hi") is None else r["v2_hi"])
                           for r in recs], device=device, dtype=torch.float32)
    hi = torch.where(hi_raw >= 0, hi_raw + delta, hi_raw)
    lt = torch.log1p(tot)
    below = torch.relu(torch.log1p(lo.clamp(min=0.0)) - lt)
    above = torch.where(hi >= 0,
                        torch.relu(lt - torch.log1p(hi.clamp(min=0.0))),
                        torch.zeros_like(lt))
    if mode == "gaussian":
        bounded = hi_raw >= 0          # unbounded = stored -1, never an aug shift
        lo_c, hi_c = lo.clamp(min=0.0), hi.clamp(min=0.0)
        if gauss_space == "log":
            u, a, b = lt, torch.log1p(lo_c), torch.log1p(hi_c)
        else:
            u, a, b = tot, lo_c, hi_c
        centre = 0.5 * (a + b)
        sd = (0.5 * (b - a) / gauss_z).clamp(min=gauss_sigma_floor)
        # --band-bounds cluster: the split stores the calibrated
        # predictive mean / sd in count space; use them as they are (the
        # augmentation delta shifts the mean with the clip's fish content).
        has_gc = torch.tensor([r.get("v2_gc") is not None for r in recs],
                              device=device)
        if bool(has_gc.any()):
            if gauss_space != "linear":
                raise ValueError("stored Gaussian centre/sd are count-space")
            gc = torch.tensor([float(r["v2_gc"]) if r.get("v2_gc") is not None
                               else 0.0 for r in recs],
                              device=device, dtype=torch.float32) + delta
            gsd = torch.tensor([float(r["v2_gsd"]) if r.get("v2_gsd") is not None
                                else 1.0 for r in recs],
                               device=device, dtype=torch.float32)
            centre = torch.where(has_gc, gc, centre)
            sd = torch.where(has_gc, gsd.clamp(min=gauss_sigma_floor), sd)
        gauss = 0.5 * ((u - centre) / sd) ** 2
        # unbounded clips (floors) keep the one-sided hinge below lo
        per = torch.where(bounded, gauss, below ** 2)
    elif mode == "hinge":
        per = below ** 2 + above ** 2
    elif mode == "direction_only":
        # Negative-binomial clip likelihood (--clip-likelihood negbin): the band's total is supervised by
        # the censored NB NLL instead; only the direction block below stays.
        per = torch.zeros_like(lt)
    else:
        raise ValueError(f"unknown interval mode {mode!r}")
    if direction in ("hybrid", "hybrid_neff"):
        m_up = torch.tensor([float(r.get("v2_marks_up") or 0.0) for r in recs],
                            device=device, dtype=torch.float32)
        m_dn = torch.tensor([float(r.get("v2_marks_dn") or 0.0) for r in recs],
                            device=device, dtype=torch.float32)
        m_up = m_up + torch.tensor([float(u) for u in aug_dup], device=device)
        m_dn = m_dn + torch.tensor([float(d) for d in aug_ddn], device=device)
        if flipped:                    # spatial flip swapped pred's channels
            m_up, m_dn = m_dn, m_up
        floor_up = torch.relu(torch.log1p(m_up.clamp(min=0.0))
                              - torch.log1p(cnt[:, 0])) ** 2
        floor_dn = torch.relu(torch.log1p(m_dn.clamp(min=0.0))
                              - torch.log1p(cnt[:, 1])) ** 2
        n_m = (m_up + m_dn).clamp(min=0.0)
        if direction == "hybrid_neff":
            # Effective-mark direction prior: directions come in runs (beta-binomial intra-clip
            # correlation rho per camera), so n marks are worth
            # n_eff = n / (1 + (n - 1) rho) independent ones -- at most ~1/rho.
            # The observed fraction is smoothed and trusted at n_eff.
            rho = torch.tensor([DIRECTION_RHO.get(r.get("camera"),
                                                  DIRECTION_RHO_POOLED)
                                for r in recs], device=device,
                               dtype=torch.float32)
            n_eff = n_m / (1.0 + (n_m - 1.0).clamp(min=0.0) * rho)
            p_hat = m_up.clamp(min=0.0) / n_m.clamp(min=1.0)
            p_obs = (n_eff * p_hat + 1.0) / (n_eff + 2.0)
            conf = n_eff / (n_eff + 2.0)
        else:
            p_obs = (m_up.clamp(min=0.0) + 1.0) / (n_m + 2.0)
            conf = n_m / (n_m + 2.0)
        frac = cnt[:, 0] / (tot + 1e-6)
        per = per + direction_weight * (floor_up + floor_dn
                                        + conf * (frac - p_obs) ** 2)
    per = per * sel
    return per.sum() / sel.sum()


# --------------------------------------------------------------------------
# Interval-censored negative-binomial clip likelihood
# (--clip-likelihood negbin). One likelihood over every supervision type:
# exact counts pay the NB NLL, band / lower_bound clips pay the censored
# NLL -log P(lo <= K <= hi) of their total. NB(mean mu, dispersion phi),
# var = mu + mu^2 / phi; phi is a learned scalar (log_phi).
# --------------------------------------------------------------------------

def _nb_logpmf(k, mu, phi):
    """log NB(k; mu, phi) with the mean/dispersion parametrisation; k may be
    non-integer (extrapolated labels) -- lgamma handles it. Broadcasts."""
    return (torch.lgamma(k + phi) - torch.lgamma(phi) - torch.lgamma(k + 1.0)
            + phi * (torch.log(phi) - torch.log(phi + mu))
            + k * (torch.log(mu) - torch.log(phi + mu)))


def _negbin_exact_nll(pred, cmask, fps, true_counts, clip_w, phi):
    """The EXACT clip term: per-direction NB NLL of the integrated count
    (same integral as directional_count_loss with `cmask`), mean over the
    two directions, then the same clip_w-weighted mean over the batch that
    directional_count_loss ends with. clip_w = w_count, so v2 interval
    clips (weight 0) and windowless prefix clips are excluded as today."""
    mu = ((pred * cmask.unsqueeze(1).to(pred.dtype)).sum(dim=2)
          / fps.unsqueeze(1)) + 1e-6                                 # (B, 2)
    y = true_counts.to(pred.device).float().clamp(min=0.0)           # (B, 2)
    per_clip = (-_nb_logpmf(y, mu, phi)).mean(dim=1)                 # (B,)
    return (clip_w * per_clip).sum() / clip_w.sum().clamp(min=1e-6)


def _negbin_interval_nll(pred, mask, fps, recs, aug_dup, aug_ddn, clip_w,
                         phi, device, grid_max):
    """The CENSORED term for v2_iv clips on the TOTAL mu_tot = mu_up + mu_dn
    (the bounds carry no direction; same integral as _interval_term).
    [lo, hi] come from v2_lo / v2_hi with the aug delta exactly as
    _interval_term builds them (hi_raw < 0 = unbounded). With a = ceil(lo),
    b = floor(hi):
      bounded, b <= grid_max :  logmass = logsumexp_{k=a..b} logpmf(k)
      unbounded or b > grid_max: logmass = logsumexp_{k=a..K} logpmf(k), the
                                 upper tail summed directly to
                                 K = min(a + mu + 12 sd, grid_max)
                                 (a = 0 -> logmass ~ 0)
    on one integer grid k = 0..K masked with a large negative fill. Returns the clip_w-weighted mean of -logmass over
    the v2_iv clips (zero tensor if the batch has none)."""
    sel = torch.tensor([1.0 if r.get("v2_iv") else 0.0 for r in recs],
                       device=device, dtype=torch.float32)
    if sel.sum() == 0:
        return pred.sum() * 0.0
    cnt = (pred * mask.unsqueeze(1)).sum(dim=2) / fps.unsqueeze(1)   # (B, 2)
    mu_tot = cnt.clamp(min=0.0).sum(dim=1) + 1e-6                    # (B,)
    delta = torch.tensor([float(u) + float(d) for u, d in zip(aug_dup, aug_ddn)],
                         device=device, dtype=torch.float32)
    lo = torch.tensor([float(r.get("v2_lo") or 0.0) for r in recs],
                      device=device, dtype=torch.float32) + delta
    hi_raw = torch.tensor([float(-1.0 if r.get("v2_hi") is None else r["v2_hi"])
                           for r in recs], device=device, dtype=torch.float32)
    hi = torch.where(hi_raw >= 0, hi_raw + delta, hi_raw)
    a = torch.ceil(lo.clamp(min=0.0)).long()                          # (B,)
    b = torch.floor(hi.clamp(min=0.0)).long()
    b = torch.maximum(b, a)        # [a, b] empty after rounding -> the point a
    bounded = (hi >= 0) & (b <= int(grid_max))
    # Upper tails are SUMMED on the grid, never taken as 1 - CDF(a-1): in float32
    # that difference saturates at 13.8 nats with a zero (or, from rounding noise
    # amplified by 1/P, wrong-signed) gradient once P(K >= a) < 1e-6, i.e.
    # exactly when a floor is violated most. The tail runs to a + mu + 12 sd
    # (sd^2 = mu + mu^2/phi), capped at grid_max; a beyond the grid sums from
    # the grid's end. Grid size is decided by the selected (v2_iv) rows only.
    a = a.clamp(max=int(grid_max))
    with torch.no_grad():
        sd = torch.sqrt(mu_tot + mu_tot * mu_tot / phi)
        k_u = (a.float() + mu_tot + 12.0 * sd).ceil().long().clamp(max=int(grid_max))
    need = torch.where(bounded, b, torch.maximum(k_u, a))
    need = torch.where(sel > 0, need, torch.zeros_like(need))
    K = int(min(max(int(need.max().item()), 0), int(grid_max)))
    k = torch.arange(K + 1, device=device, dtype=torch.float32)       # (K+1,)
    lp = _nb_logpmf(k.unsqueeze(0), mu_tot.unsqueeze(1), phi)        # (B, K+1)
    kk = torch.arange(K + 1, device=device).unsqueeze(0)              # (1, K+1)
    neg = torch.full_like(lp, -1e30)
    upper = torch.where(bounded, b, torch.full_like(b, K)).unsqueeze(1)
    in_mass = (kk >= a.unsqueeze(1)) & (kk <= upper)
    logmass = torch.logsumexp(torch.where(in_mass, lp, neg), dim=1)
    w = clip_w * sel
    return (w * (-logmass)).sum() / w.sum().clamp(min=1e-6)


def _fit_conformal(val_rows: list[dict], cal_rows: list[dict],
                   test_rows: list[dict], alpha: float) -> dict:
    """Deployment band for the trained counter (see math/conformal.pdf).

    1. A single scale shift delta in log1p space is fitted on VAL (part of
       the model, like checkpoint selection).
    2. Split-conformal q-hat on CAL: scores |log1p(y) - (log1p(pred)+delta)|,
       q-hat = the ceil((n+1)(1-alpha))-th smallest. CAL is day-disjoint from
       train/val/test, so the scores are honest.
    3. The band [expm1(c - q), expm1(c + q)] around c = log1p(pred)+delta is
       scored on TEST: coverage should land near 1-alpha in-domain; under a
       deliberate shift (v2 temporal / LOCO arms) the coverage DROP is the
       shift measure. Point metrics are deliberately untouched.
    """
    import math as _math

    def _tots(rows):
        return (np.array([r["pred_up"] + r["pred_dn"] for r in rows], float),
                np.array([r["true_up"] + r["true_dn"] for r in rows], float))

    vp, vt = _tots(val_rows)
    delta = float(np.mean(np.log1p(vt) - np.log1p(np.maximum(vp, 0.0))))
    cp, ct = _tots(cal_rows)
    scores = np.sort(np.abs(np.log1p(ct)
                            - (np.log1p(np.maximum(cp, 0.0)) + delta)))
    n = len(scores)
    k = int(_math.ceil((n + 1) * (1 - alpha)))
    qhat = float(scores[k - 1]) if 0 < k <= n else float("inf")
    out = {"alpha": alpha, "scale_delta_log1p": delta, "n_cal": n, "k": k,
           "qhat": qhat,
           "cal_coverage_insample": float(np.mean(scores <= qhat))}
    if test_rows:
        tp, tt = _tots(test_rows)
        centre = np.log1p(np.maximum(tp, 0.0)) + delta
        lo = np.maximum(np.expm1(centre - qhat), 0.0)
        hi = (np.expm1(centre + qhat) if np.isfinite(qhat)
              else np.full_like(centre, np.inf))
        inside = (tt >= lo - 1e-9) & (tt <= hi + 1e-9)
        out.update(test_n=len(tt),
                   test_coverage=float(np.mean(inside)),
                   test_median_width=(float(np.median(hi - lo))
                                      if np.isfinite(qhat) else float("inf")))
    return out


def _set_prior_output_bias(model, train_records: list[dict], args) -> tuple:
    """--output-bias-init prior: start the untrained model at the training set's
    mean density per direction instead of the activation's value at 0.

    With default init the final layer's pre-activation sits near 0, so the
    sigmoid head starts at ~0.5 fish/s on every frame: ~300 fish per direction
    on a 10-min clip against a mean of a few. The first updates then drive the
    logits deep into the sigmoid's flat tail, the suspected cause of the
    all-zero collapse on 574-clip seeds. Setting the output bias to the
    inverse activation of the mean rate (the RetinaNet prior init) removes
    that overshoot. Only the final bias changes and no RNG is consumed, so
    every other weight is bit-identical to the default init at the same seed.

    The rate is fish/s per direction (the density's unit: count = sum(d)/fps),
    pooled over train clips as sum(count) / sum(duration), with the counts
    from the same _true_counts the loss uses. Duration is adfg_total_frames /
    frame_rate where known, else the nominal 600 s.
    """
    if args.output_mode not in ("directional", "directional_softplus"):
        raise SystemExit(f"--output-bias-init prior supports --output-mode "
                         f"directional / directional_softplus, not {args.output_mode!r}")
    if args.head_type not in ("mlp", "cnn"):
        raise SystemExit(f"--output-bias-init prior supports --head-type mlp / cnn, "
                         f"not {args.head_type!r}")
    counts = np.zeros(2, dtype=np.float64)
    dur_s = 0.0
    for rec in train_records:
        up, dn = _true_counts(rec, args.label_source)
        counts += (up, dn)
        tf, fr = rec.get("adfg_total_frames"), float(rec.get("frame_rate") or 0)
        dur_s += float(tf) / fr if (tf and fr > 0) else 600.0
    rate = np.clip(counts / max(dur_s, 1e-6), 1e-6, 1.0 - 1e-6)     # fish/s, (up, dn)
    if args.output_mode == "directional":
        bias = np.log(rate / (1.0 - rate))                           # logit
    else:
        bias = np.log(np.expm1(rate))                                # inverse softplus
    last = [m for m in model.fusion.modules() if isinstance(m, torch.nn.Conv1d)][-1]
    assert last.out_channels == 2 and last.bias is not None, \
        f"unexpected output layer {last}"
    with torch.no_grad():
        last.bias.copy_(torch.as_tensor(bias, dtype=last.bias.dtype))
    return tuple(float(r) for r in rate), tuple(float(b) for b in bias)


def _bucket_weights(train_records: list[dict]) -> dict[str, float]:
    """Per-clip multiplier 1/bucket_freq, normalized so the mean weight is 1.
    Layers on top of the dataset's existing clip_weight (F-cap + camera-month
    rel_err)."""
    stem_to_bucket = {
        rec["stem"]: _count_bucket(sum(1 for e in (rec.get("events_cve") or [])
                                       if e.direction in ("up", "dn")))
        for rec in train_records
    }
    freqs = Counter(stem_to_bucket.values())
    raw = {b: 1.0 / n for b, n in freqs.items()}
    scale = float(np.mean([raw[stem_to_bucket[r["stem"]]] for r in train_records]))
    print("Count-bucket weighting (normalized so mean = 1):")
    for b in sorted(freqs):
        print(f"  bucket {b} [{BUCKET_LABELS[b]:>7}]  n={freqs[b]:>4}  "
              f"weight={raw[b] / scale:.3f}")
    return {s: raw[b] / scale for s, b in stem_to_bucket.items()}


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------

def _spt_view_loss(logits, events, fmask, col, sigma_rows, flipped):
    """count+xyt: spatial cross-entropy for ONE view.

    logits (B, 2, H, T) from the view's spatial head; events: per-item (N, 5)
    tables [frame, dir, xt row, yt row, sigma_t frames] from the dataset; col = 2
    (xt) or 3 (yt). For direction d the target is the 2-D Gaussian sum
    A(y, t) = sum_i w_i(t) g_i(y), w_i(t) = exp(-(t - t_i)^2 / 2 sigma_t^2) and g_i
    the row Gaussian normalised over H. At each frame the head's softmax over H
    is scored against A(., t) / W(t) (W = sum_i w_i), weighted by min(W, 1): a
    factorised 2-D Gaussian likelihood whose temporal factor is the frame loss's
    target. Frames outside frame_valid (cap-hit prefix masking) are skipped.
    A spatial flip mirrors the rows and swaps up/dn."""
    B, _, H, T = logits.shape
    dev = logits.device
    tot = logits.new_zeros(())
    wsum = logits.new_zeros(())
    t_idx = torch.arange(T, device=dev, dtype=torch.float32)
    y_idx = torch.arange(H, device=dev, dtype=torch.float32)
    for b in range(B):
        ev = events[b]
        if ev is None or ev.numel() == 0:
            continue
        ev = ev.to(dev)
        ev = ev[~torch.isnan(ev[:, col])]
        if ev.numel() == 0:
            continue
        rows = ev[:, col]
        dirs = ev[:, 1].long()
        if flipped:
            rows = (H - 1) - rows
            dirs = 1 - dirs
        logp_all = torch.log_softmax(logits[b], dim=1)          # (2, H, T)
        for d in (0, 1):
            m = dirs == d
            if not bool(m.any()):
                continue
            t_i, y_i, s_t = ev[m, 0], rows[m], ev[m, 4].clamp(min=0.5)
            wt = torch.exp(-0.5 * ((t_idx[None, :] - t_i[:, None])
                                   / s_t[:, None]) ** 2)         # (N, T)
            g = torch.exp(-0.5 * ((y_idx[None, :] - y_i[:, None])
                                  / sigma_rows) ** 2)            # (N, H)
            g = g / g.sum(dim=1, keepdim=True).clamp(min=1e-12)
            W = wt.sum(dim=0)                                    # (T,)
            valid = (W > 1e-3) & fmask[b, :T]
            if not bool(valid.any()):
                continue
            A = g.t() @ wt[:, valid]                             # (H, Tv)
            ce = -(A * logp_all[d][:, valid]).sum(dim=0) / W[valid]
            w = W[valid].clamp(max=1.0)
            tot = tot + (w * ce).sum()
            wsum = wsum + w.sum()
    if float(wsum) <= 0:
        return None
    return tot / wsum


def _train_one_epoch(model, loader, opt, device, stem_to_rec, args, *,
                     bucket_weight_per_stem, mix_weights,
                     use_features, phase_s=0.0,
                     on_step=None, log_phi=None
                     ) -> tuple[float, float, float, float, float, float, float,
                                float, float, "float | None"]:
    """One pass over the train loader. Returns
    (total_loss, log_only_loss, mv_term, tv_term, frame_term, net_term,
    flow_frame_term, interval_term, kings_term, nb_phi), each a mean over
    steps. net_term is the UNWEIGHTED
    relative net term(s) that entered the loss (net_flow_loss, plus
    total_count_rel_loss under net_rel+tot; 0 under --loss-form count);
    flow_frame_term the unweighted flow_frame_loss (0 when off).
    interval_term the v2 interval / CI-Gaussian term averaged over the band
    steps only (0 when off; see the train_interval history column); under
    --clip-likelihood negbin it is the censored NB NLL plus the direction
    evidence on those steps. kings_term (later large fish as a floor, --prefix-kings floor) is the
    unweighted post-window king floor averaged over the steps that carried
    one (0 when off). nb_phi is the NB dispersion at the end of the epoch
    (None when --clip-likelihood mse). log_only_loss is the isolated
    log-space count MSE, except under negbin where it is the exact NB NLL
    that entered the loss.

    log_phi (--clip-likelihood negbin): the learnable NB log-dispersion scalar, or None.

    on_step: optional callback invoked after every optimizer step, as
    on_step(step_index_within_epoch, running_stats). Returning True asks the
    epoch to stop early — used by --eval-every-iters so a run can evaluate and
    early-stop *inside* an epoch. With 6512 clips at batch size 1 an epoch is
    ~2.8 h of training, so epoch granularity is far too coarse to stop on.
    """
    model.train()
    window_on = (args.count_window_seconds > 0 or args.window_mode == "cluster")
    step_losses, step_log, step_mv, step_tv, step_fl = [], [], [], [], []
    step_net, step_ff, step_iv = [], [], []
    step_kings = []                       # --prefix-kings floor: steps that carried a king floor
    step_spt = []                         # count+xyt: steps that carried a crossing

    def _phi_now():
        return (float(log_phi.exp().clamp(0.05, 1e4).item())
                if log_phi is not None else None)

    for b in loader:
        b = _to_device(b, device)
        recs_i = [stem_to_rec[s] for s in b["stems"]]

        fps_vec = torch.tensor(
            [_effective_fps(r["frame_rate"], args.target_fps) for r in recs_i],
            device=device, dtype=torch.float32)

        # Target per clip, plus that target's log-space uncertainty. sigma is
        # chosen per clip to match whichever label _true_counts picked.
        counts = [_true_counts(r, args.label_source) for r in recs_i]
        # Augmented items edited their clip's fish content; the deltas ride
        # in the batch (0.0 for originals) and correct the clip-level labels.
        n_ups = [c[0] + float(d) for c, d in zip(counts, b["aug_dup"])]
        n_dns = [c[1] + float(d) for c, d in zip(counts, b["aug_ddn"])]
        sigma_vec = None
        if args.loss_sigma_weight:
            sigma_vec = torch.tensor(
                [args.sigma_cve if _use_cve_label(r, args.label_source)
                 else max(float(r.get("cal_sd_log") or 0.0), args.sigma_floor)
                 for r in recs_i],
                device=device, dtype=torch.float32)

        # Spatial-flip augmentation, one coin toss for the whole batch (same
        # semantics as before at bs=1, and safe since batches are camera-mixed
        # random draws). xt/yt are (B, C, H, T) with the spatial axis at dim=2;
        # flipping xt's spatial dim reverses the beam-crossing slope → up ↔ dn.
        # Flip yt too so mv-consistency doesn't fight the augment.
        flipped = (args.flip_augment_prob > 0 and
                   np.random.random() < args.flip_augment_prob)
        if flipped:
            b["xt"] = torch.flip(b["xt"], dims=[2])
            b["yt"] = torch.flip(b["yt"], dims=[2])
            b["target"] = torch.flip(b["target"], dims=[1])
            n_ups, n_dns = n_dns, n_ups

        if use_features:
            pred, feats = model(b["xt"], b["yt"], b["camera_id"],
                                b["y_meter_range"], return_features=True,
                                aux=b.get("aux"))
        else:
            pred = model(b["xt"], b["yt"], b["camera_id"], b["y_meter_range"],
                         aux=b.get("aux"))
            feats = None

        tgt, mask = b["target"], b["mask"]
        # Frame-level terms are additionally gated by frame_valid: on cap-hit
        # ADFG-truth clips the recorded clicks are exhaustive only up to the
        # last click, so frames past it carry NO frame-level supervision in
        # either direction (see KymographDensityDataset). All-ones elsewhere;
        # the prefix end is --prefix-end (last click, or the last small mark of count up to t_F).
        # --count-prefix-mask gates the clip COUNT integral by it as well.
        fmask = mask & b.get("frame_valid", mask)
        cmask = fmask if args.count_prefix_mask else mask
        true_counts = torch.tensor(list(zip(n_ups, n_dns)),
                                   device=device, dtype=torch.float32)

        weight = b["weight"]
        if bucket_weight_per_stem:
            weight = weight * torch.tensor(
                [bucket_weight_per_stem[r["stem"]] for r in recs_i],
                device=device, dtype=weight.dtype)

        windows = None
        if window_on:
            # Windows are built AFTER the flip augment: a spatial flip swaps
            # up/dn but leaves the time axis alone, so the edges are unchanged
            # and only the two channels of win_true trade places.
            windows = _build_windows(
                recs_i, [int(n) for n in b["n_frames"]],
                [_effective_fps(r["frame_rate"], args.target_fps)
                 for r in recs_i],
                args, phase_s=phase_s)
            if flipped:
                windows = (windows[0].flip(1), windows[1], windows[2])
            windows = tuple(t.to(device) for t in windows)
        # v2 interval tiers (band / lower_bound): their extrapolated totals are
        # BOUNDS, not targets — exclude them from the point-count loss (weight
        # 0) and supervise them with the interval hinge instead. Their frame
        # loss below still runs on recorded clicks, frame_valid-masked.
        iv_any = (args.v2_loss in ("interval", "gaussian")
                  and any(r.get("v2_iv") for r in recs_i))
        w_count = weight
        # Interval hinge added to the count loss (--v2-interval-additive): keep the count loss on band clips
        # (their extrapolated totals as point targets) and add the band term.
        if iv_any and not args.v2_interval_additive:
            w_count = weight * torch.tensor(
                [0.0 if r.get("v2_iv") else 1.0 for r in recs_i],
                device=device, dtype=weight.dtype)
        if args.count_prefix_mask:
            # no valid frame (a masked clip with no recorded click) = no count
            # evidence at all: weight 0, not a zero-gradient (0 - y)^2 constant
            w_count = w_count * fmask.any(dim=1).to(w_count.dtype)
        # The clip-level objective, by --loss-form. The net / total relative
        # terms take w_count, so v2 interval clips (net label unknown) are
        # masked out of them exactly as they are from the count term.
        net_val = ff_val = 0.0
        nb_exact_val = None
        phi = None
        if args.clip_likelihood == "negbin":
            # --clip-likelihood negbin: the exact NB NLL replaces the squared-error clip term
            # (validated at startup: --loss-form count, no windows, no sigma).
            phi = log_phi.exp().clamp(0.05, 1e4)
            loss = _negbin_exact_nll(pred, cmask, fps_vec, true_counts,
                                     w_count, phi)
            nb_exact_val = loss.item()
        elif args.loss_form == "count":
            loss = _count_loss(pred, tgt, w_count, fps_vec, true_counts, cmask,
                               sigma_vec, args, mix_weights, windows=windows)
        else:
            nw = args.net_loss_weight
            net_t = net_flow_loss(pred, w_count, mask=mask, fps=fps_vec,
                                  true_counts=true_counts,
                                  rel_floor=args.net_rel_floor)
            net_val = net_t.item()
            if args.loss_form == "net_rel":
                # The user's loss: |pred_net - true_net| / max(|true_net|, floor)
                # REPLACES the count objective (windowed term, linear/log
                # mix and sigma band included).
                loss = nw * net_t
            elif args.loss_form == "net_rel+tot":
                # Identification companion: net + total pin up and dn.
                tot_t = total_count_rel_loss(pred, w_count, mask=mask,
                                             fps=fps_vec,
                                             true_counts=true_counts,
                                             rel_floor=args.net_rel_floor)
                loss = nw * (net_t + tot_t)
                net_val = net_val + tot_t.item()
            else:   # count+net_rel
                loss = _count_loss(pred, tgt, w_count, fps_vec, true_counts,
                                   cmask, sigma_vec, args, mix_weights,
                                   windows=windows) + nw * net_t
        iv_val = 0.0
        if iv_any and args.clip_likelihood == "negbin":
            # --clip-likelihood negbin: the censored NB NLL of the band total replaces the hinge;
            # the --v2-direction evidence (observed-mark floors + ratio) is
            # kept through the direction_only mode. train_interval logs
            # their sum on these steps.
            iv_t = _negbin_interval_nll(
                pred, mask, fps_vec, recs_i, b["aug_dup"], b["aug_ddn"],
                weight, phi, device, args.nb_grid_max)
            if args.v2_direction != "none":
                iv_t = iv_t + _interval_term(
                    pred, mask, fps_vec, recs_i, b["aug_dup"], b["aug_ddn"],
                    device, direction=args.v2_direction,
                    direction_weight=args.v2_direction_weight,
                    flipped=flipped, mode="direction_only")
            loss = loss + args.interval_weight * iv_t
            iv_val = iv_t.item()
        elif iv_any:
            iv_t = _interval_term(
                pred, mask, fps_vec, recs_i, b["aug_dup"], b["aug_ddn"], device,
                direction=args.v2_direction,
                direction_weight=args.v2_direction_weight, flipped=flipped,
                mode=("gaussian" if args.v2_loss == "gaussian" else "hinge"),
                gauss_z=args.v2_gauss_z,
                gauss_sigma_floor=args.v2_gauss_sigma_floor,
                gauss_space=args.v2_gauss_space)
            loss = loss + args.interval_weight * iv_t
            iv_val = iv_t.item()
        # Later large fish as a floor (--prefix-kings floor): kings the reviewer marked AFTER the
        # prefix window are exact evidence in the censored region -- per
        # direction the predicted count over the post-window frames must
        # reach at least their number (one-sided log1p floor, the same form
        # as _interval_term's floor_up/floor_dn). NOTE: the count integral
        # (cmask = fmask) covers the reviewed window PLUS the
        # --count-prefix-margin-s margin, while `post` starts right after the
        # window, so the two overlap on the margin frames; documented, not
        # fixed. Augmented items (pasted fish of unknown size/time) are
        # excluded -- these arms run aug_multiplier 1, so that never fires.
        kings_val = None
        if args.prefix_kings == "floor":
            T = pred.shape[2]
            fps_py = [_effective_fps(r["frame_rate"], args.target_fps)
                      for r in recs_i]
            pe_s = [r.get("prefix_end_s") for r in recs_i]
            # clips without a window (None) get end = T: no post frame at all
            end_idx = torch.tensor(
                [int(round(float(p) * f)) if p is not None else T
                 for p, f in zip(pe_s, fps_py)], device=device)
            t_idx = torch.arange(T, device=device)
            post = mask & (t_idx.unsqueeze(0) > end_idx.unsqueeze(1))   # (B, T)
            c_post = ((pred * post.unsqueeze(1).to(pred.dtype)).sum(dim=2)
                      / fps_vec.unsqueeze(1)).clamp(min=0.0)            # (B, 2)
            k_up = torch.tensor([float(r.get("kings_post_up") or 0)
                                 for r in recs_i],
                                device=device, dtype=torch.float32)
            k_dn = torch.tensor([float(r.get("kings_post_dn") or 0)
                                 for r in recs_i],
                                device=device, dtype=torch.float32)
            if flipped:                # the flip swapped pred's channels
                k_up, k_dn = k_dn, k_up
            sel_k = torch.tensor(
                [1.0 if (p is not None
                         and not _use_cve_label(r, args.label_source)
                         and (float(r.get("kings_post_up") or 0)
                              + float(r.get("kings_post_dn") or 0)) > 0
                         and float(du) == 0.0 and float(dd) == 0.0) else 0.0
                 for r, p, du, dd in zip(recs_i, pe_s, b["aug_dup"], b["aug_ddn"])],
                device=device, dtype=torch.float32)
            if sel_k.sum() > 0:
                term_k = (torch.relu(torch.log1p(k_up)
                                     - torch.log1p(c_post[:, 0])) ** 2
                          + torch.relu(torch.log1p(k_dn)
                                       - torch.log1p(c_post[:, 1])) ** 2)
                kings_t = (term_k * sel_k).sum() / sel_k.sum()
                loss = loss + args.prefix_kings_weight * kings_t
                kings_val = kings_t.item()
        mv_val = tv_val = fl_val = 0.0
        if args.frame_loss_weight > 0:
            fl = weighted_directional_loss(pred, tgt, weight, mask=fmask)
            loss = loss + args.frame_loss_weight * fl
            fl_val = fl.item()
        if args.flow_frame_weight > 0:
            # L1 between the signed flow and the Hann presence target the
            # dataset built from the same clicks. A spatial flip swaps up and
            # dn, i.e. negates the flow, so negate the target with it.
            ft = b["flow_target"]
            if flipped:
                ft = -ft
            ff = flow_frame_loss(pred, ft, weight, mask=fmask)
            loss = loss + args.flow_frame_weight * ff
            ff_val = ff.item()
        spt_val = None
        if args.spt_sup and "spt_events" in b:
            from models.density_counter import CANONICAL_MPP as _MPP
            sig_rows = float(args.spt_sigma_m) / float(_MPP)
            parts = [v for v in (
                _spt_view_loss(feats["xt_spatial"], b["spt_events"], fmask, 2,
                               sig_rows, flipped),
                _spt_view_loss(feats["yt_spatial"], b["spt_events"], fmask, 3,
                               sig_rows, flipped)) if v is not None]
            if parts:
                spt_t = sum(parts) / len(parts)
                loss = loss + args.spt_weight * spt_t
                spt_val = spt_t.item()
        if args.mv_consistency_weight > 0:
            n_ev = torch.tensor([u + d for u, d in zip(n_ups, n_dns)],
                                device=device, dtype=torch.float32)
            mv = _mv_consistency(feats["xt_embedding"], feats["yt_embedding"],
                                 mask, variant=args.mv_variant, n_events=n_ev)
            loss = loss + args.mv_consistency_weight * mv
            mv_val = mv.item()
        if args.fused_aux_weight > 0:
            fa = weighted_directional_loss(feats["fused_aux_pred"], tgt,
                                           weight, mask=fmask)
            loss = loss + args.fused_aux_weight * fa
        if args.idle_suppress_weight > 0:
            # Idle frames: no event mass in the Gaussian target on either
            # direction channel. Penalize mean |view_fused| there so the
            # cheap state is dark water and fish must be coded bright.
            # frame_valid-gated: past t_F on cap-hit clips "no target mass"
            # does not mean idle.
            idle = (b["target"].sum(dim=1) < 0.01) & fmask      # (B, T)
            denom = idle.float().sum().clamp(min=1.0)
            isp = (feats["view_fused"].abs().mean(dim=1)
                   * idle.float()).sum() / denom
            loss = loss + args.idle_suppress_weight * isp
        if args.tv_weight > 0:
            tv = _tv(pred, mask)
            loss = loss + args.tv_weight * tv
            tv_val = tv.item()

        # Isolated log-space count loss for like-for-like comparison against
        # val_log_mse; doesn't participate in backward. `sigma` is deliberately
        # NOT passed — the tolerance-band term would rescale this number, and it
        # must stay comparable across runs with and without --loss-sigma-weight.
        # Clip weights ARE applied (the same `weight` the optimizer loss uses).
        # --clip-likelihood negbin: the column carries the exact NB NLL
        # that entered the loss instead (documented in history_fields).
        if nb_exact_val is not None:
            step_log.append(nb_exact_val)
        else:
            with torch.no_grad():
                step_log.append(directional_count_loss(
                    pred, tgt, weight, mask=cmask, fps=fps_vec, scale="log",
                    true_counts=true_counts).item())

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(model.parameters()) + ([log_phi] if log_phi is not None else []),
            args.grad_clip)
        opt.step()
        step_losses.append(loss.item())
        step_mv.append(mv_val)
        step_tv.append(tv_val)
        step_fl.append(fl_val)
        step_net.append(net_val)
        step_ff.append(ff_val)
        if iv_any:                 # band steps only: the per-band-clip level
            step_iv.append(iv_val)
        if kings_val is not None:  # --prefix-kings floor: steps with a post-window king floor
            step_kings.append(kings_val)
        if spt_val is not None:    # count+xyt: steps whose clip had a located crossing
            step_spt.append(spt_val)

        if on_step is not None:
            stats = (float(np.mean(step_losses)), float(np.mean(step_log)),
                     float(np.mean(step_mv)) if step_mv else 0.0,
                     float(np.mean(step_tv)) if step_tv else 0.0,
                     float(np.mean(step_fl)) if step_fl else 0.0,
                     float(np.mean(step_net)) if step_net else 0.0,
                     float(np.mean(step_ff)) if step_ff else 0.0,
                     float(np.mean(step_iv)) if step_iv else 0.0,
                     float(np.mean(step_kings)) if step_kings else 0.0,
                     _phi_now(),
                     float(np.mean(step_spt)) if step_spt else 0.0)
            if on_step(len(step_losses), stats):
                # Callback asked to stop. model.train() is restored by the
                # callback after its eval, but return here so the caller sees
                # the partial-epoch stats rather than running to the end.
                break

    return (float(np.mean(step_losses)), float(np.mean(step_log)),
            float(np.mean(step_mv)) if step_mv else 0.0,
            float(np.mean(step_tv)) if step_tv else 0.0,
            float(np.mean(step_fl)) if step_fl else 0.0,
            float(np.mean(step_net)) if step_net else 0.0,
            float(np.mean(step_ff)) if step_ff else 0.0,
            float(np.mean(step_iv)) if step_iv else 0.0,
            float(np.mean(step_kings)) if step_kings else 0.0,
            _phi_now(),
            float(np.mean(step_spt)) if step_spt else 0.0)


def _val_metrics_from_history(row: dict) -> dict:
    """The slice of an _eval() metrics dict that SELECTORS need, read back out
    of a train_history.csv row. A blank or missing column (histories written
    before the net columns existed) reads as nan, which every selector
    treats as "no improvement"."""
    keys = ("up_log_mse", "dn_log_mse", "up_log_mae", "dn_log_mae",
            "nmae_overall", "nane_overall", "net_rel_mean")
    out = {}
    for k in keys:
        v = row.get(f"val_{k}", "")
        if v is None or isinstance(v, str):
            v = (v or "").strip()
            out[k] = float(v) if v else float("nan")
        else:
            out[k] = float(v)
    return out


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=Path,
                    default=_ROOT / "data/splits/10train_100val.json")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=1,
                    help="Number of clips per training/eval batch. Different "
                         "clips have different effective fps; the loss uses "
                         "a per-sample fps vector so heterogeneous batches "
                         "are correct.")
    ap.add_argument("--num-workers", type=int, default=0,
                    help="DataLoader worker processes for parallel kymograph "
                         "decode. Default 0 (main-thread, backwards-compat). "
                         "Set to ~cpus_per_task on HPC for large-data runs.")
    ap.add_argument("--test-every-n-epochs", type=int, default=1,
                    help="score the test bucket every N epochs (default 1). "
                         "Test gates nothing, so a large test set can be "
                         "scored rarely: at 1744 clips a per-epoch test eval "
                         "costs more wall-clock than the training. The last "
                         "epoch and the post-loop final eval always run.")
    ap.add_argument("--test-label-source",
                    choices=("cve", "adfg_extrap", "cve_else_fcap", "adfg_raw",
                             "adfg_raw_all"),
                    default=None,
                    help="label source for the `test` bucket only; defaults to "
                         "--label-source. Set 'cve' alongside "
                         "--label-source adfg_extrap for the 10k runs: they "
                         "train and select on ADFG-extrapolated per-clip totals "
                         "(the only labels the 10k pool has) but report against "
                         "CVe clicks, so their nMAE sits on the same yardstick "
                         "as every other row in experiments_table.tsv.")
    ap.add_argument("--loss-sigma-weight", action="store_true",
                    help="Tolerance-band loss: divide the log-space error by "
                         "each clip's calibrated target sd and apply "
                         "inside_w*z^2 + max(0,|z|-tol)^2. Inside the band the "
                         "penalty is weak; outside it grows steeply. Implies "
                         "--loss-scale log. Sigma comes from fcap_cal_sd_log "
                         "(floored at --sigma-floor) for F-cap targets, and "
                         "--sigma-cve for CVe targets. See "
                         "fcap_extrapolation_math_poisson.md §16.")
    ap.add_argument("--interval-weight", type=float, default=1.0,
                    help="Weight of the band-tier count term for v2 "
                         "band/lower_bound tier clips: the interval hinge "
                         "(--v2-loss interval: zero loss inside the clip's "
                         "[lo, hi], squared log1p hinge outside) or the "
                         "CI-Gaussian NLL (--v2-loss gaussian), including the "
                         "--v2-direction terms. Only active on v2 splits "
                         "carrying tier fields.")
    ap.add_argument("--band-bounds",
                    choices=("conformal", "analytic", "asymmetric", "mle9999",
                             "cluster", "thomas", "thomas9999",
                             "asymmetric_thomas", "asymmetric_thomas9999",
                             "mle95", "asymmetric_mle95"),
                    default="conformal",
                    help="Which stored bounds the band tier trains against: "
                         "'conformal' (default) = [wlo, whi], the analytic 95%% "
                         "band widened by the split's label q-hat both ways — "
                         "measured: this zeroes the LOWER edge on 81%% of band "
                         "clips, so the all-zero predictor sits inside the "
                         "no-penalty zone; 'analytic' = the raw [exact_lo, "
                         "exact_hi]; 'asymmetric' (recommended) = analytic "
                         "lower edge + conformal upper [lo, whi] — the band's "
                         "misses are overwhelmingly truth ABOVE the band, and "
                         "the lower edge is grounded in observed marks; "
                         "'mle9999' = [mlo, mhi], the 99.99%% band under the "
                         "MLE Beta prior on p carried by the CI-Gaussian split "
                         "(setup/splits/build_v2_ci_gauss.py); the trainer "
                         "refuses a split whose band clips do not carry it; "
                         "'cluster' = [clo, chi], the 95%% band of the "
                         "cluster-calibrated NB remainder model "
                         "(setup/splits/build_v2_ci_cluster.py), and under "
                         "--v2-loss gaussian the Gaussian uses the stored "
                         "predictive mean cmu and sd csd directly (no "
                         "midpoint, no z; the sd floor still applies). "
                         "Refused on a split without cmu/csd. "
                         "'thomas' = [tlo, thi], the 95%% band of the "
                         "clip total under the clustered-arrivals model "
                         "(Thomas process, geometric cluster sizes; "
                         "setup/splits/build_v2_ci_thomas.py); with "
                         "--v2-gauss-centre median the centre is its stored "
                         "predictive median tmed, sd = half-width / z as "
                         "for the grid bands. Refused on a split without tlo/thi/tmed. "
                         "'thomas9999' = [t99lo, t99hi], the SAME clustered-arrivals "
                         "predictive cut at 99.99%% instead of 95%% (median width 33 "
                         "fish against 14): same centre tmed, wider band, so the only "
                         "change is the per-clip weight 1/sd^2. Pair it with "
                         "--v2-gauss-coverage 0.9999 (z = 3.89), as 'mle9999' does for the "
                         "grid band. "
                         "'asymmetric_thomas' / 'asymmetric_thomas9999' = the "
                         "'asymmetric' recipe with a clustered-arrivals ceiling "
                         "instead of the conformal one: the analytic lower edge "
                         "[lo] with the Thomas 95%% [thi] or 99.99%% [t99hi] upper "
                         "edge. The lower edge stays grounded in the marks the "
                         "reviewer actually made, so the no-penalty zone never "
                         "reaches zero; only the ceiling changes.")
    ap.add_argument("--v2-loss", choices=("interval", "point", "gaussian"),
                    default="interval",
                    help="How v2 band/lower_bound tiers are supervised: "
                         "'interval' (default) = the interval-censored hinge; "
                         "'point' = treat the ADFG extrapolated totals as exact "
                         "point targets (the v1-style baseline arm; add "
                         "--loss-sigma-weight on top for the tolerance-band "
                         "arm); 'gaussian' = the CI-Gaussian loss: "
                         "the band is the central --v2-gauss-coverage "
                         "interval of a Gaussian on the total, and the clip "
                         "pays its negative log-likelihood — zero at the band "
                         "centre, quadratic outward, so predictions inside "
                         "the band still carry a gradient. Ignored on v1 "
                         "splits.")
    ap.add_argument("--v2-gauss-coverage", type=float, default=0.95,
                    help="--v2-loss gaussian: the nominal coverage the stored "
                         "band represents; sd = half-width / z_(1-(1-cov)/2). "
                         "0.9999 for --band-bounds mle9999 (z=3.89), 0.95 for "
                         "the conformal band (z=1.96).")
    ap.add_argument("--v2-gauss-sigma-floor", type=float, default=1.0,
                    help="--v2-loss gaussian: minimum sd (fish for "
                         "--v2-gauss-space linear, log1p units for log). "
                         "At the default 1 fish a zero-width band is no "
                         "stiffer than the recipe's own linear MSE term.")
    ap.add_argument("--v2-gauss-centre", choices=("midpoint", "median"),
                    default="midpoint",
                    help="--v2-loss gaussian: where the Gaussian's minimum "
                         "sits. 'midpoint' (default) = (lo + hi)/2 of the "
                         "band; 'median' = the median of the predictive "
                         "distribution the band was cut from (mmed for "
                         "--band-bounds mle9999, tmed for thomas, amed for "
                         "analytic / conformal / asymmetric; carried by "
                         "data/splits/v2_tier_cve_ciband_median.json and "
                         "the thomas split). The sd "
                         "is unchanged (band half-width / z). The F-cap "
                         "predictive is right-skewed, so the midpoint sits "
                         "above the truth.")
    ap.add_argument("--v2-gauss-space", choices=("linear", "log"),
                    default="linear",
                    help="--v2-loss gaussian: the space the Gaussian lives "
                         "in. 'linear' (default) = the count itself, the "
                         "space the bands were constructed in; 'log' = the "
                         "same construction on log1p(count), whose midpoint "
                         "is the geometric centre (a conformal band with a "
                         "zero lower edge then centres far below the truth).")
    ap.add_argument("--v2-direction", choices=("none", "hybrid", "hybrid_neff"),
                    default="none",
                    help="Directional evidence for v2 interval-tier "
                         "clips — one-sided log1p floors at each direction's "
                         "OBSERVED mark count plus a Beta-smoothed observed-"
                         "ratio prior. Uses recorded clicks only, never the "
                         "extrapolation. Only active with --v2-loss interval "
                         "or gaussian. 'hybrid_neff' (the effective-mark direction prior) keeps the floors "
                         "but treats the n marks as n_eff = n / (1 + (n-1) "
                         "rho_camera) independent ones in the ratio prior "
                         "(smoothing and confidence), rho = the per-camera "
                         "beta-binomial intra-clip correlation of direction "
                         "from latex/fish_stats (DIRECTION_RHO): directions "
                         "come in runs, so n marks carry at most ~1/rho "
                         "marks' worth of evidence about the split.")
    ap.add_argument("--v2-direction-weight", type=float, default=1.0,
                    help="Weight of the --v2-direction terms inside the "
                         "interval loss (multiplied by --interval-weight).")
    ap.add_argument("--v2-interval-additive", action="store_true",
                    help="Band hinge ADDED to the point loss: keep the "
                         "clip count loss ON for v2 band / lower_bound clips "
                         "(their extrapolated per-direction counts as point "
                         "targets under the label source, exactly as "
                         "--v2-loss point does) and ADD the --v2-loss "
                         "interval / gaussian term at --interval-weight on "
                         "top, instead of zeroing the count weight on those "
                         "clips. Default off = the interval term REPLACES the "
                         "point loss on them (r2a). Requires --v2-loss "
                         "interval or gaussian.")
    ap.add_argument("--conformal-alpha", type=float, default=0.05,
                    help="Miscoverage level of the deployment band fitted on "
                         "the v2 `cal` bucket after training (coverage target "
                         "= 1 - alpha, reported on test).")
    ap.add_argument("--loss-tol", type=float, default=1.0,
                    help="Half-width of the free zone in sigma units "
                         "(default 1.0 = +-1 sigma, about 3.2x wide). 1.96 "
                         "would be the 95%% band but is ~10x wide — too much "
                         "unconstrained range.")
    ap.add_argument("--loss-inside-weight", type=float, default=0.25,
                    help="Weight on the quadratic INSIDE the tolerance band "
                         "(default 0.25). 0 makes it a hard dead zone with no "
                         "gradient there; 1.0 recovers plain sigma-weighted MSE.")
    ap.add_argument("--sigma-cve", type=float, default=0.15,
                    help="Log-space target sd for clips labelled from CVe "
                         "(default 0.15). CVe is ground truth, so this is a "
                         "small floor, not a measurement. Lower values weight "
                         "CVe-labelled clips more heavily against F-cap ones.")
    ap.add_argument("--sigma-floor", type=float, default=0.472,
                    help="Minimum log-space sd for F-cap targets (default "
                         "0.472 — the measured expert-vs-CVe disagreement on "
                         "NON-cap-hit clips, i.e. the annotation noise floor).")
    ap.add_argument("--geometry-agnostic", action="store_true",
                    help="Zero y_meter_range for every clip. Combined with "
                         "--camera-agnostic this removes ALL camera/geometry "
                         "conditioning (does the counter need a "
                         "per-camera representation, or is it universal?).")
    ap.add_argument("--camera-agnostic", action="store_true",
                    help="Map every clip -- train, val AND test -- to the single "
                         "'unknown' camera slot, so the camera embedding carries no "
                         "site information. Required for any row whose train and test "
                         "corpora use DISJOINT camera slots (e.g. Kenai -> non-Kenai): "
                         "with per-camera slots the test clips look up an embedding row "
                         "that received no gradient during training, so the score "
                         "reflects that row's random init rather than transfer. Also "
                         "the honest setting for a new deployment, which has no "
                         "per-camera row to look up.")
    ap.add_argument("--fcap-point", choices=("extrap", "thomas_mean"),
                    default="extrap",
                    help="Count label on F-cap (band-tier) TRAIN clips without CVe. "
                         "'extrap' (default) = round(s*T/t_F)+kings per direction "
                         "(extrapolated_expert_*). 'thomas_mean' (TailFill mean counts) = the "
                         "clustered-arrivals predictive mean tmean of "
                         "setup/splits/build_v2_ci_thomas.py (clip total, kings "
                         "included): kings stay in their own direction and the rest "
                         "is split by the clip's small-mark direction fraction. Val, "
                         "cal and test labels are unchanged, so selection pairs with "
                         "the 'extrap' arm. Needs a split whose band clips carry tmean.")
    ap.add_argument("--label-source",
                    choices=("cve", "adfg_extrap", "cve_else_fcap", "adfg_raw",
                             "adfg_raw_all"),
                    default="cve",
                    help="Which clip-level count to use as the training label. "
                         "'cve' (default) counts CVe click events per direction. "
                         "'adfg_extrap' uses extrapolated_expert_*_count_per_clip "
                         "from the master CSV — set this to train on the 10k "
                         "stratified sample where clips have ADFG but no CVe. "
                         "'cve_else_fcap' takes CVe wherever the clip has it and "
                         "falls back to the extrapolation otherwise. "
                         "'adfg_raw' (count up to t_F) routes like cve_else_fcap but falls "
                         "back to the RAW recorded ADFG marks per direction "
                         "(kings included, never extrapolated); pair with "
                         "--count-prefix-mask and --truth cve_else_adfg so the "
                         "count integral covers the same prefix the label does.")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--target-fps", type=float, default=5.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--count-prefix-mask", action="store_true",
                    help="integrate the predicted clip count over mask & "
                         "frame_valid instead of the padding mask, so on "
                         "prefix-masked clips (CSV cap-hit, v2 band / "
                         "lower_bound tiers) NO count supervision reaches "
                         "frames past the prefix end (--prefix-end) + margin "
                         "(raw recorded count vs the prefix integral). "
                         "Clips with no valid frame get count weight 0. Needs "
                         "--truth cve_else_adfg (forced on v2 splits); under "
                         "--truth cve frame_valid is all-ones and this is a "
                         "no-op. Off (default) = unchanged full-clip integral.")
    ap.add_argument("--frame-loss-weight", type=float, default=0.0,
                    help="Weight of a PER-FRAME directional density loss "
                         "(weighted_directional_loss vs the click-time "
                         "Gaussian target) ADDED to the count objective. "
                         "0 (default) = off, the count-only baseline. This is "
                         "the time-localization supervision arm: the count "
                         "loss only constrains the integral, so mass drifts "
                         "to track onset; this term demands it at crossings.")
    ap.add_argument("--target-clamp-max", type=str, default="1.0",
                    help="Clamp for the per-frame Gaussian target. Default "
                         "1.0 (sigmoid-compatible, unchanged behavior). "
                         "'none' = unclamped: overlapping events supervise "
                         "peaks >1 — pair with --output-mode "
                         "directional_softplus.")
    ap.add_argument("--output-bias-init", choices=("none", "prior"), default="none",
                    help="'prior': set the output layer's bias so the untrained "
                         "model predicts the training set's mean density per "
                         "direction (RetinaNet prior init) instead of ~0.5 fish/s "
                         "per frame. Targets the all-zero collapse of 574-clip "
                         "seeds. 'none' (default) = the frozen runs' init.")
    ap.add_argument("--output-mode",
                    choices=("directional", "directional_softplus", "flow"),
                    default="directional",
                    help="Final head activation. 'directional' (default) caps "
                         "each frame's density at 1.0 via sigmoid — integral "
                         "<= clip-seconds per direction, a structural ceiling "
                         "behind the dense-clip undercount. "
                         "'directional_softplus' is the same 2-channel head "
                         "with unbounded positive output. 'flow' is a single "
                         "SIGNED per-frame flow f (fish/s, >0 upstream, <0 "
                         "downstream) exposed as (relu(f), relu(-f)) so every "
                         "consumer sees the usual 2 channels; pair with "
                         "--loss-form net_rel*. Under a net-only loss its "
                         "up/dn counts are lower bounds (see module doc).")
    # ---- flow estimator ----------------------------------------------------
    ap.add_argument("--loss-form", choices=LOSS_FORMS, default="count",
                    help="Clip-level objective. 'count' (default): the "
                         "existing count loss (windowed term, linear/log mix, "
                         "sigma band). 'net_rel': REPLACES it with "
                         "--net-loss-weight * net_flow_loss, the per-clip "
                         "|pred_net - true_net| / max(|true_net|, "
                         "--net-rel-floor) (pred_net = sum f / fps). "
                         "'net_rel+tot': net_rel plus the same relative loss "
                         "on the TOTAL count, which pins up = (tot+net)/2 and "
                         "dn = (tot-net)/2 (net alone leaves sum|f| free). "
                         "'count+net_rel': the count loss plus the weighted "
                         "net term. net_rel and net_rel+tot gate the LR "
                         "scheduler on val net_rel_mean instead of log-MSE; "
                         "count+net_rel keeps the log-MSE gate.")
    ap.add_argument("--net-loss-weight", type=float, default=1.0,
                    help="weight on the net (and total) relative terms under "
                         "the net_rel loss forms.")
    ap.add_argument("--net-rel-floor", type=float, default=1.0,
                    help="floor (fish) on the denominator of both relative "
                         "terms: |true_net| for net_rel, true_total for +tot. "
                         "Needed because 263/669 CVe train clips have "
                         "true_net == 0 — there the term is plain L1 on false "
                         "net flow. The same floor feeds the reported "
                         "net_rel_mean / tot_rel_mean metrics.")
    ap.add_argument("--flow-frame-weight", type=float, default=0.0,
                    help="weight of an L1 per-frame term between the signed "
                         "flow f = pred_up - pred_dn and a signed Hann "
                         "presence target (+1 area per upstream fish over "
                         "its presence interval, -1 per downstream; see "
                         "density_counter.flow_target). 0 (default) = off. "
                         "The flow-head replacement for --frame-loss-weight, "
                         "whose 2-channel Gaussian target can put mass on "
                         "both channels in one frame — which relu(f)/relu(-f) "
                         "can never fit. On v2 splits this forces --truth "
                         "cve_else_adfg exactly as --frame-loss-weight does "
                         "(else non-CVe clips get an all-zero target with an "
                         "all-ones frame_valid).")
    ap.add_argument("--flow-span-s", type=float, default=6.0,
                    help="presence span (s) of the Hann window one click "
                         "expands to in the flow frame target. Default 6 = "
                         "2 * _TILE_HALF_S, the repo's single-fish tile "
                         "width — a PRIOR, not a measurement; CFC26 "
                         "track_spans override it where recorded. Only used "
                         "with --flow-frame-weight > 0.")
    ap.add_argument("--fusion-no-layernorm", action="store_true",
                    help="Drop the per-timestep LayerNorm inside "
                         "ViewCrossAttention. The LN standardizes the fused "
                         "vector's scale, erasing the amplitude that encodes "
                         "simultaneous-fish load (raw features scale 3.26x "
                         "at 3+ fish; post-LN fused only 1.32x).")
    ap.add_argument("--head-skip", choices=("none", "norms", "full"),
                    default="none",
                    help="Amplitude skip past fusion into the output head: "
                         "'norms' = per-view raw-feature L2 norms (2 ch), "
                         "'full' = both raw feature maps (2*feat ch).")
    ap.add_argument("--fusion-type",
                    choices=("cross_attention", "mlp_concat", "early_concat"),
                    default="mlp_concat",
                    help="xt/yt fusion. cross_attention: per-timestep 2-token "
                         "attention (the paper's). mlp_concat: plain channel "
                         "concat. early_concat (fusion ablation): NO late fusion -- the two "
                         "views are stacked along the height axis and ONE "
                         "submodel reads the joint kymograph; incompatible with "
                         "--mv-consistency-weight > 0 (no per-view embedding), "
                         "--head-skip and --spt-sup.")
    # Backbone ablation. 'cnn' is the salmon-scale CNN every earlier run
    # trained; the others replace it per view (models/density_counter.py
    # make_backbone). Patch grid and bf16 apply to the token backbones only.
    ap.add_argument("--backbone", choices=BACKBONES, default="cnn",
                    help="per-view feature extractor: cnn (default, the paper's "
                         "salmon-scale CNN, 0.8M/view) | vit_d128x4 (ViT, "
                         "~1.0M/view) | vit_d384x12 (ViT-S shaped, ~22M/view) | "
                         "convnext_d384x18 (isotropic ConvNeXt, ~22M/view, the "
                         "ViT's conv-mixing twin on the same token grid)")
    ap.add_argument("--patch-h", type=int, default=64,
                    help="token backbones: patch height in px at the canonical "
                         "0.0073 m/px (64 px ~ 0.47 m)")
    ap.add_argument("--patch-t", type=int, default=8,
                    help="token backbones: patch length in frames at the "
                         "effective fps (8 frames = 1.6 s at 5 fps); the "
                         "branch returns to full T by a learned depthwise "
                         "transposed conv")
    ap.add_argument("--backbone-weights", type=str, default=None,
                    help="Path of released DINOv2 weights to load into every "
                         "view branch before training (patch kernel pseudo-inverse-"
                         "resized to --patch-h x --patch-t). Default: "
                         "models/weights/dinov2_vits14_pretrain.pth for --backbone "
                         "dinov2_vits14, none otherwise; 'none' trains that layout "
                         "from scratch.")
    ap.add_argument("--backbone-lr-mult", type=float, default=1.0,
                    help="DINOv2-pretrained variant: learning-rate multiplier for the view branches "
                         "(*.branch.* parameters), a separate Adam group at "
                         "lr * mult; 1.0 keeps the single-group optimizer.")
    ap.add_argument("--backbone-amp", choices=("none", "bf16"), default="none",
                    help="token backbones only: run the token stack under bf16 "
                         "autocast so attention uses the flash kernel (fp32 "
                         "attention on 16k tokens is 4-5x slower). Inputs, the "
                         "returned feature map and everything downstream stay "
                         "fp32. No effect on --backbone cnn.")
    ap.add_argument("--head-type",
                    choices=("mlp", "cnn", "rnn", "transformer"),
                    default="mlp",
                    help="architecture of the final head that maps the fused "
                         "(xt, yt) embedding at each timestep to per-direction "
                         "density. 'mlp' (default, per-timestep 1x1 conv MLP) "
                         "reproduces prior behavior. 'cnn' adds a temporal "
                         "receptive field via 1D conv. 'rnn' uses a "
                         "bidirectional GRU. 'transformer' uses self-attention "
                         "over time.")
    ap.add_argument("--head-cnn-kernel", type=int, default=7,
                    help="temporal kernel size when --head-type=cnn.")
    ap.add_argument("--head-rnn-layers", type=int, default=2,
                    help="GRU layers when --head-type=rnn.")
    ap.add_argument("--head-rnn-unidirectional", action="store_true",
                    help="use a unidirectional GRU when --head-type=rnn "
                         "(default: bidirectional).")
    ap.add_argument("--head-transformer-layers", type=int, default=2,
                    help="encoder layers when --head-type=transformer.")
    ap.add_argument("--head-transformer-heads", type=int, default=4,
                    help="attention heads when --head-type=transformer.")
    ap.add_argument("--loss-scale", choices=("linear", "log"),
                    default="log",
                    help="'linear' — MSE on raw counts (heavy clips dominate). "
                         "'log' (default) — MSE on log1p(count) so a 900-fish "
                         "outlier and a 5-fish clip get comparable gradient "
                         "weight. Reported metrics stay in linear space. "
                         "Ignored if --linear-log-mix is set.")
    ap.add_argument("--linear-log-mix", type=str, default=None,
                    help="if set, use both linear and log count losses in a "
                         "weighted mix. Format 'α:β' (floats) — total loss = "
                         "α*linear_MSE + β*log_MSE. E.g. '0.5:1.0' gives log "
                         "twice the weight of linear. Overrides --loss-scale.")
    ap.add_argument("--clip-likelihood", choices=("mse", "negbin"), default="mse",
                    help="The clip-level count likelihood. 'mse' "
                         "(default) = the existing squared-error count loss "
                         "(--loss-scale / --linear-log-mix / sigma band). "
                         "'negbin' = one negative-binomial likelihood over "
                         "every supervision type: EXACT clips pay the NB NLL "
                         "of their per-direction counts (mean over the two "
                         "directions, weighted-mean over the batch as the MSE "
                         "term is); v2 band / lower_bound clips pay the "
                         "interval-CENSORED NLL of their TOTAL, "
                         "-log P(lo <= K <= hi) (hi = -1 = unbounded), with "
                         "the --v2-direction evidence kept and the hinge "
                         "dropped; the dispersion phi is a learned scalar "
                         "(--nb-dispersion-init). Requires --loss-form count, "
                         "no windowed counting and no --loss-sigma-weight; "
                         "--linear-log-mix / --loss-scale are inert.")
    ap.add_argument("--nb-dispersion-init", type=float, default=10.0,
                    help="Negative-binomial clip likelihood: initial NB dispersion phi (var = mu + mu^2/phi; "
                         "phi -> inf is Poisson). Learned as log phi in a "
                         "second optimizer param group at --lr, clamped to "
                         "[0.05, 1e4].")
    ap.add_argument("--nb-grid-max", type=int, default=4096,
                    help="Negative-binomial clip likelihood: largest count on the integer grid the censored "
                         "NB mass is summed over. A bounded band whose upper "
                         "edge exceeds it is treated as unbounded (1 - P(K < "
                         "lo)); the v3 band split has whi up to 4495.")
    ap.add_argument("--sample-weight", choices=("none", "mass", "density_match"),
                    default="none",
                    help="Density-balanced sampling: how train clips are "
                         "drawn. 'none' (default) = uniform shuffle. 'mass' = "
                         "WeightedRandomSampler with replacement, one epoch = "
                         "len(train) draws, clip weight (1 + n_up + n_dn) ** "
                         "--sample-weight-power with (n_up, n_dn) the clip's "
                         "TRAINING label (_true_counts under --label-source: "
                         "CVe counts on CVe clips, the extrapolated / raw "
                         "label elsewhere). 4,515 of the 10,568 v3 train clips "
                         "are labelled empty; this moves gradient toward the "
                         "dense regime the metric is decided in. The loss is "
                         "unchanged. Requires --aug-multiplier 1. "
                         "'density_match' (density-matched sampling) = the same sampler, but clip i "
                         "is drawn so that the fish-per-minute histogram of the "
                         "SAMPLED stream equals a reference histogram "
                         "(--sample-weight-ref): clips are binned on their "
                         "training-label fish per minute (label total over the "
                         "clip's nominal length, lads_clip_seconds in the ref), "
                         "and each bin's reference share is split equally over "
                         "the LADS clips in it; a bin the reference occupies "
                         "but the corpus does not is dropped and reported.")
    ap.add_argument("--sample-weight-ref", type=Path, default=None,
                    help="Density-matched sampling: JSON written by setup/splits/build_cfc26_density_ref.py "
                         "(keys edges_fish_per_min [bin edges, last bin open], "
                         "p_ref [reference share per bin], lads_clip_seconds). "
                         "Required with --sample-weight density_match.")
    ap.add_argument("--spt-sup", action="store_true",
                    help="count+xyt (spatiotemporal) supervision: a spatial localiser head "
                         "on each view's full-height feature map, trained with a "
                         "2-D Gaussian around every crossing (its frame and its "
                         "kymograph row: the CVe click's x/y, or ADFG's range R), "
                         "on top of the frame loss. The crossing need only be in "
                         "the right neighbourhood: sigma_t is the frame loss's, "
                         "sigma_space is --spt-sigma-m.")
    ap.add_argument("--spt-weight", type=float, default=1.0,
                    help="count+xyt: weight of the spatial term (mean of the xt and yt "
                         "views' cross-entropies).")
    ap.add_argument("--spt-sigma-m", type=float, default=0.3,
                    help="count+xyt: spatial Gaussian sd in metres on the kymograph's "
                         "spatial axis (rows = metres / canonical mpp). 0.3 m is "
                         "about half a small salmon.")
    ap.add_argument("--sample-weight-power", type=float, default=0.5,
                    help="Mass sampling: exponent p in (1 + n_up + n_dn) ** p for "
                         "--sample-weight mass (0 = uniform, 1 = proportional "
                         "to label mass + 1).")
    ap.add_argument("--count-bucket-weight", action="store_true",
                    help="reweight each train clip's loss by 1 / bucket "
                         "frequency in the training set. Buckets are "
                         "log-scale count bins (see _count_bucket). "
                         "Normalized so mean per-clip weight = 1. Layers "
                         "on top of the dataset's existing clip_weight() "
                         "(F-cap + camera-month reliability).")
    ap.add_argument("--mv-consistency-weight", type=float, default=0.0,
                    help="weight on multi-view consistency regularizer: "
                         "1 - Pearson corr between the xt and yt embedding "
                         "norm traces, so both views agree on WHEN activity "
                         "happens (label-free; zero-event clips skipped). "
                         "Try 0.05-0.2 as a starting point.")
    ap.add_argument("--aug-multiplier", type=int, default=1,
                    help="virtual TRAIN-set expansion factor k: the train "
                         "dataset exposes k*N items; items past N are "
                         "deterministic per-index augmented variants (paste "
                         "1-4 real single-fish tiles with exact +1 labels, "
                         "or surgically remove one MOT track). Val/test "
                         "never augmented. Requires --truth cve and no "
                         "--aux-root (aux features describe the unedited "
                         "video).")
    ap.add_argument("--aug-mot-root", type=Path, default=None,
                    help="MOT gt.txt root (kenai-*-stratum*/<stem>/gt.txt) "
                         "enabling the track-removal op; without it only "
                         "tile-paste augmentation runs.")
    ap.add_argument("--aug-mode", choices=("uniform", "cluster"),
                    default="uniform",
                    help="how tile paste places its 1-4 fish. "
                         "'uniform' (default, the original op): independent "
                         "uniform times, all upstream, yt rolled 15-45%% of "
                         "the range axis with p=0.5. 'cluster': the SAME "
                         "1-4 count law, but the fish are grouped into "
                         "Thomas clusters (new cluster w.p. 1/m_camera) whose "
                         "offspring sit at N(0, sigma_camera) s from a "
                         "uniform parent time, the parent's range drawn from "
                         "the camera's train CVe click ranges and offspring "
                         "within the camera's measured near-in-time range "
                         "spread, and a whole cluster downstream with the "
                         "camera's train downstream fraction (xt tile "
                         "flipped). sigma/m from latex/fish_stats "
                         "(density_counter.THOMAS_*).")
    ap.add_argument("--aug-donor-tolerance-px", type=int, default=-1,
                    help="tile-paste donor matching. -1 (default) = the "
                         "original rule: exact post-resample (H_xt, H_yt) "
                         "match among 25 random donors (pastes into ~30%% of "
                         "augmented items on v2_tier_cve). N >= 0 = index "
                         "donors by height and use any within N px on both "
                         "views, rows cropped / zero-padded at the far end "
                         "(at 2 px, 96.7%% of v2_tier_cve train clips have a "
                         "donor).")
    ap.add_argument("--prefix-end", choices=("last_click", "last_small"),
                    default="last_click",
                    help="where the prefix window of a masked (cap-hit / band / "
                         "lower_bound) clip ends. 'last_click' (default, the "
                         "frame-loss design) = the last recorded mark of any size. "
                         "'last_small' (count up to t_F) = the last recorded small (< 75 cm) "
                         "mark, located by its ARIS Frame# (the kymograph axis; the "
                         "file's wall-clock Time drifts from it by the dropped "
                         "frames): the F-th small when the F-cap fired, the last one "
                         "marked otherwise -- the split builder's t5. Kings marked "
                         "later never extend it, and --label-source adfg_raw counts "
                         "only marks inside it. Needs a v2/v3 split (tier map).")
    ap.add_argument("--count-prefix-margin-s", type=float, default=None,
                    help="seconds of frame_valid kept past the prefix end (default "
                         "None = 2*sigma_s_cap = 5 s, the frame-loss margin). Count up to t_F "
                         "uses 2.5 s: keeps ~84%% of the last small's predicted mass "
                         "while halving the unmarked arrivals the count integral "
                         "sees on dense clips.")
    ap.add_argument("--prefix-kings", choices=("drop", "floor"), default="drop",
                    help="Later large fish: what to do with KINGS (>= 75 cm ADFG marks) "
                         "recorded AFTER the prefix window on a masked clip. "
                         "By protocol the reviewer keeps marking kings through "
                         "the whole clip after the small-fish cap, so they are "
                         "exact evidence in the censored region. 'drop' "
                         "(default) = they fall outside the window and "
                         "the label alike. 'floor' = per direction, the "
                         "predicted count integrated over the frames AFTER the "
                         "window must reach at least the post-window king "
                         "count: relu(log1p(k) - log1p(c_post))^2, the same "
                         "one-sided form as the --v2-direction floors. "
                         "Requires --count-prefix-mask and --label-source "
                         "adfg_raw.")
    ap.add_argument("--prefix-kings-weight", type=float, default=1.0,
                    help="Weight of the post-window king floor term "
                         "(--prefix-kings floor).")
    ap.add_argument("--truth", choices=("cve", "adfg", "auto", "cve_else_adfg"), default="cve",
                    help="which click source builds the per-frame targets "
                         "(and the frame loss). 'cve' (default): CVe clicks. "
                         "'adfg': ADFG clicks — on cap-hit clips the frame "
                         "loss is prefix-masked to [0, t_last_click + 2s] "
                         "(clicks are exhaustive only up to the F-cap; see "
                         "KymographDensityDataset.frame_valid). 'auto': ADFG "
                         "on non-cap clips, CVe on cap-hit. Count labels "
                         "are governed separately by --label-source.")
    ap.add_argument("--sigma-s-nocap", type=float, default=1.0,
                    help="frame-target Gaussian sigma (s) on non-cap clips. "
                         "Default 1.0 for CVe clicks; use 2.5 when frame "
                         "targets come from ADFG clicks (--truth adfg), whose "
                         "timestamps drift vs true crossing times.")
    ap.add_argument("--fused-aux-weight", type=float, default=0.0,
                    help="weight on a deep-supervision term: a tiny softplus "
                         "density head on view_fused trained with the same "
                         "per-frame directional loss. Forces the fused stage "
                         "to code fish as POSITIVE-going event mass instead "
                         "of the suppression-of-idle-pattern polarity every "
                         "unconstrained run converges to (which floors at "
                         "zero and caps dense-clip amplitude).")
    ap.add_argument("--idle-suppress-weight", type=float, default=0.0,
                    help="weight on mean |view_fused| activity over frames "
                         "with no nearby labeled event: makes dark-idle the "
                         "cheap state so fish must be coded bright. "
                         "Label-free on the idle frames themselves.")
    ap.add_argument("--aux-root", type=Path, default=None,
                    help="root dir of per-clip auxiliary feature sequences "
                         "(<stem>.npy, (T, D) on the model's effective-fps "
                         "time base, e.g. scripts/vlm_probe_extract.py "
                         "output). When set, the model learns a 1x1-conv "
                         "projection of the stream and concatenates it into "
                         "the output head (aux skip path).")
    ap.add_argument("--mv-variant", choices=("teacher", "symmetric"),
                    default="teacher",
                    help="mv-consistency coupling. teacher: xt trace is "
                         "detached — the reliable view teaches yt without "
                         "being dragged toward it. symmetric: gradient "
                         "flows into both views.")
    # ---- windowed counting -------------------------------------------------
    # The clip count is one integral over the whole time axis; these split it
    # into a partition and score each piece. window seconds <= 0 is the
    # identity case (one window == the clip) and reproduces the plain count
    # loss bit-for-bit, so the default is exactly the previous behaviour.
    ap.add_argument("--count-window-seconds", type=float, default=0.0,
                    help="tile the time axis into windows this many seconds "
                         "wide and score the count of each window instead of "
                         "the clip. 0 (default) = one window per clip, "
                         "identical to the existing clip-level count loss.")
    ap.add_argument("--window-mode", choices=("tile", "cluster"), default="tile",
                    help="'tile': fixed --count-window-seconds tiles, the "
                         "deployable form (no ground truth needed to place "
                         "them). 'cluster': ORACLE blocks of fish, merged from "
                         "ground-truth track spans with --window-cluster-gap; "
                         "diagnostic only -- it reads labels to segment.")
    ap.add_argument("--window-cluster-gap", type=float, default=0.5,
                    help="cluster mode: merge track spans separated by less "
                         "than this many seconds into one block")
    ap.add_argument("--window-loss-mode", choices=("replace", "add"),
                    default="replace",
                    help="'replace' (default): the windowed count loss IS the "
                         "count loss, so the clip total is supervised only "
                         "through the windows that sum to it. 'add': keep the "
                         "clip-level count loss and add the windowed term at "
                         "--window-loss-weight -- the conservative arm, which "
                         "cannot be worse than baseline at the clip scale.")
    ap.add_argument("--window-loss-weight", type=float, default=1.0,
                    help="scale on the windowed term, in BOTH loss modes. "
                         "Per-window counts are small, so their squared "
                         "errors sit well below the clip-level term's; in "
                         "'replace' mode this is how you keep the count "
                         "objective at a comparable magnitude.")
    ap.add_argument("--window-fish-weight", type=float, default=1.0,
                    help="up-weight windows that contain at least one fish. "
                         "At 2 s tiles ~75%% of windows are empty and an "
                         "unweighted mean spends most of its gradient asking "
                         "for zero in empty water, which the counter already "
                         "does well; >1 moves that gradient onto the fish.")
    ap.add_argument("--window-phase-jitter", action="store_true",
                    help="tile mode: shift the tile grid by a random phase "
                         "each epoch so one fixed set of boundaries does not "
                         "always cut the same events")
    ap.add_argument("--tv-weight", type=float, default=0.0,
                    help="weight on total-variation regularizer over the "
                         "predicted density (label-free smoothness prior — "
                         "fish crossings ramp over ~1-3 s, not per-frame "
                         "spikes). Try 0.05 as a starting point.")
    ap.add_argument("--flip-augment-prob", type=float, default=0.0,
                    help="probability of applying a spatial-flip augmentation "
                         "(one coin toss per training batch). Flips xt and yt "
                         "along their spatial (H) axis and swaps upstream ↔ downstream "
                         "target channels + true_counts. The xt flip reverses "
                         "the slope of the beam-crossing trace, which is what "
                         "distinguishes upstream from downstream — so a real "
                         "downstream fish becomes indistinguishable from a "
                         "flipped upstream one. Helps when the train set is "
                         "up-heavy (typical for spawning runs) and the model "
                         "underpredicts downstream. y_meter_range metadata is "
                         "NOT swapped (would go out-of-distribution). Val is "
                         "never augmented. Try 0.5.")
    ap.add_argument("--plateau-patience", type=int, default=5,
                    help="epochs of no val improvement before halving LR")
    ap.add_argument("--plateau-factor", type=float, default=0.5)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--early-stop-patience", type=int, default=0,
                    help="epochs of no val improvement to trigger early stop; "
                         "0 disables early stopping and runs the full --epochs")
    ap.add_argument("--early-stop-min-epochs", type=float, default=0.0,
                    help="early stopping may not fire before this many epochs "
                         "have completed (fractional under --eval-every-iters). "
                         "In an earlier round, 3 of 15 non-degenerate 669-clip seeds "
                         "selected a checkpoint at epoch <= 26 with nMAE ~0.9 "
                         "(the all-zero predictor) and patience then froze them "
                         "there. The floor keeps the patience counter running "
                         "but defers the stop, so a run that leaves that basin "
                         "later can still select a later checkpoint; a run that "
                         "never leaves it is unchanged. 0 = no floor (the earlier "
                         "behaviour).")
    ap.add_argument("--eval-every-iters", type=int, default=0,
                    help="evaluate + checkpoint + test the early-stop gate every "
                         "N optimizer steps INSTEAD of once per epoch (0 = per "
                         "epoch, the default). Use when an epoch is too long to "
                         "be a useful decision point: at 6512 clips and batch "
                         "size 1 an epoch is ~2.8 h of training, so a 100-epoch "
                         "run is ~12 days and early stopping never gets a say "
                         "until days in. NOTE each eval is a full pass over val "
                         "(+test), so a small N buys resolution with wall-clock: "
                         "at N=100 with 822 val clips, evaluation is ~75%% of "
                         "total time. --early-stop-patience then counts EVALS, "
                         "not epochs.")
    ap.add_argument("--early-stop-metric",
                    choices=("logmse", "logMAE", "nMAE", "nANE", "netrel"),
                    default=None,
                    help="val metric whose plateau triggers early stop. "
                         f"Default: the LR scheduler gate ('{GATE_SELECTOR}'; "
                         "'netrel' under --loss-form net_rel / net_rel+tot), "
                         "which preserves historical behaviour. Set to the "
                         "same value as --select-metric so the run cannot stop "
                         "before the checkpoint it reports exists — see the "
                         "SELECTORS comment for the measurement. The LR plateau "
                         "scheduler stays on log-MSE regardless (net_rel_mean "
                         "under --loss-form net_rel / net_rel+tot; "
                         "count+net_rel keeps log-MSE), since changing it "
                         "would alter the optimisation trajectory rather than "
                         "just the stopping point. nANE = net count error "
                         "(flow-estimator arms); netrel = the floored per-clip "
                         "relative net error.")
    # Choices spelled out rather than derived from SELECTORS: the dict's order
    # fixes the metrics.json "selection" layout, this one fixes --help's.
    ap.add_argument("--select-metric",
                    choices=("nMAE", "logmse", "logMAE", "nANE", "netrel"),
                    default="nMAE",
                    help="val metric that picks the reported checkpoint. "
                         "Default nMAE — the metric experiments are judged on. "
                         "The LR scheduler gates on log-MSE (net_rel_mean "
                         "under --loss-form net_rel / net_rel+tot; "
                         "count+net_rel keeps log-MSE); early stop follows "
                         "--early-stop-metric, which should equal this flag. "
                         "nANE (sum|net err| / sum|net|, "
                         "the CFC26 net count error) is the flow-estimator "
                         "selector; netrel the trained relative net error. "
                         "Every selector's checkpoint is saved either way "
                         "(data/model_best_<metric>.pt).")
    ap.add_argument("--run-suffix", type=str,
                    default="_two_submodels_mlp_concat_countloss")
    ap.add_argument("--out-root", type=Path,
                    default=_ROOT / "results/training_runs")
    ap.add_argument("--kymo-root", type=Path, default=None,
                    help="root dir of kymographs; falls back to $LAD_KYMO_ROOT "
                         f"then {LADS_DATA}/kymographs")
    ap.add_argument("--aris-jsons-root", type=Path, default=None,
                    help="root dir of ARIS expertgt json sidecars; falls back "
                         "to $LAD_ARIS_JSONS_ROOT then "
                         f"{LADS_DATA}/aris_jsons")
    ap.add_argument("--cm-err-path", type=Path, default=None,
                    help="if set, load camera-month rel_err from this JSON "
                         "instead of recomputing from all ADFG+ARIS data. Use "
                         "scripts/hpc_experiments/precompute_cm_err.py to "
                         "produce the JSON on a box with the full dataset.")
    ap.add_argument("--cfc26-crossings-csv", type=Path, default=None,
                    help="if set, build clip records from CFC26 sources "
                         "(bypasses hungarian_match.iter_paired_clips). "
                         "Requires --cfc26-metadata-root. Events come from "
                         "this CSV (setup/build_cfc26_crossings_csv.py output); "
                         "per-source ARIS metadata (pixel_meter_size, y range, "
                         "framerate) comes from --cfc26-metadata-root.")
    ap.add_argument("--cfc26-metadata-root", type=Path, default=None,
                    help="root of CFC26 per-source ARIS metadata "
                         f"(e.g. {CFC26_DATA}/metadata_jsons). "
                         "Required when --cfc26-crossings-csv is set.")
    ap.add_argument("--test-kymo-root", type=Path, default=None,
                    help="kymograph root for the split's `test` clips. Only "
                         "needed when test lives in a different dataset than "
                         "train/val (e.g. CFC26 train/val, LAD test); "
                         "defaults to --kymo-root.")
    ap.add_argument("--test-source", choices=("auto", "lad", "cfc26"),
                    default="auto",
                    help="which record builder the `test` stems need. 'auto' "
                         "(default) reads `test_source` from the split JSON "
                         "and falls back to whatever train/val use. 'lad' "
                         "builds test records from LAD CVe+ARIS sources "
                         "(build_clip_records); 'cfc26' uses the crossings CSV.")
    ap.add_argument("--trainval-source", choices=("auto", "lad", "cfc26"),
                    default="auto",
                    help="which record builder the `train`/`val` stems need. "
                         "'auto' (default) infers cfc26 iff --cfc26-crossings-csv "
                         "is set, else lad. Set 'lad' explicitly for the reverse "
                         "setup — LAD train/val with a CFC26 `test` bucket — where "
                         "--cfc26-crossings-csv is passed only for the test build.")
    ap.add_argument("--peak-threshold", type=float, default=0.15,
                    help="find_peaks height for the peak/confidence "
                         "diagnostic. In 'relative' mode this is a fraction "
                         "of each clip's own peak density amplitude; in "
                         "'absolute' mode it is a raw density value.")
    ap.add_argument("--peak-threshold-mode", choices=PEAK_THRESHOLD_MODES,
                    default="absolute",
                    help="'absolute' (default) is the historical fixed-0.15 "
                         "height, kept as the default so runs stay mutually "
                         "comparable. 'relative' scales by the clip's peak "
                         "amplitude: it stops the diagnostic reading 0 on "
                         "sparse-trained models, but SATURATES at ratio~1 "
                         "(measured 0.999 mean / 1.000 median on the "
                         "preAug->Aug checkpoint), so it is diagnostic-only, "
                         "not a usable confidence signal. See _peak_height.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deterministic", action="store_true",
                    help="make a run bit-reproducible for a given --seed: "
                         "cudnn.deterministic=True, cudnn.benchmark=False, "
                         "torch.use_deterministic_algorithms(warn_only), and "
                         "CUBLAS_WORKSPACE_CONFIG=:4096:8. Seeding alone does "
                         "NOT suffice — cuDNN algorithm choice and atomic "
                         "reductions make same-seed GPU runs diverge (measured "
                         "on the preAug->Aug split: seed 0 gave nMAE 0.5409 "
                         "and 0.9578 on two runs of identical config). Costs "
                         "some throughput; off by default so existing runs "
                         "stay comparable.")
    ap.add_argument("--device", default=None)
    ap.add_argument("--resume", type=Path, default=None,
                    help="path to existing run dir (or model_last.pt inside it) "
                         "to resume from. Continues the loop from last_epoch+1, "
                         "reuses the same output dir, appends to train_history.csv, "
                         "and restores best_val/best_epoch/no_improve/LR from "
                         "history. Optimizer/scheduler state are restored if the "
                         "checkpoint carries them (new resumes will); older "
                         "checkpoints reconstruct LR from history only.")
    return ap


def main():
    ap = build_parser()
    args = ap.parse_args()

    # --v2-interval-additive: the additive band term only makes sense with a band term to add.
    if args.v2_interval_additive and args.v2_loss not in ("interval", "gaussian"):
        ap.error("--v2-interval-additive requires --v2-loss interval or "
                 "gaussian (there is no band term to add under --v2-loss point)")
    # --prefix-kings floor: post-window king floors need the window (count-prefix-mask) and the
    # raw-mark label whose window they sit behind.
    if args.prefix_kings == "floor" and not (args.count_prefix_mask
                                             and args.label_source in ("adfg_raw", "adfg_raw_all")
                                             and args.prefix_end == "last_small"):
        ap.error("--prefix-kings floor requires --count-prefix-mask, "
                 "--label-source adfg_raw and --prefix-end last_small (the floors "
                 "sit after the last-small-mark window, which only last_small defines)")
    # Mass sampling: the sampler weights are built per RECORD, so the dataset must
    # expose exactly one item per record.
    if args.sample_weight in ("mass", "density_match") and args.aug_multiplier != 1:
        ap.error(f"--sample-weight {args.sample_weight} requires --aug-multiplier 1 "
                 "(the dataset length must equal the record count)")
    if args.sample_weight == "density_match":
        if args.sample_weight_ref is None or not Path(args.sample_weight_ref).is_file():
            ap.error("--sample-weight density_match requires --sample-weight-ref "
                     "<json> (setup/splits/build_cfc26_density_ref.py)")
    # --clip-likelihood negbin: the NB likelihood REPLACES the clip count term, so every knob that
    # shapes the squared-error term must be off or has nothing to act on.
    if args.clip_likelihood == "negbin":
        if args.loss_form != "count":
            ap.error("--clip-likelihood negbin requires --loss-form count")
        if args.count_window_seconds > 0 or args.window_mode == "cluster":
            ap.error("--clip-likelihood negbin does not support windowed "
                     "counting (--count-window-seconds 0, --window-mode tile)")
        if args.loss_sigma_weight:
            ap.error("--clip-likelihood negbin replaces the squared-error "
                     "term; drop --loss-sigma-weight")
        if args.nb_dispersion_init <= 0:
            ap.error("--nb-dispersion-init must be > 0")
        print("--clip-likelihood negbin: --linear-log-mix / --loss-scale are "
              "inert (the clip term is the NB NLL; they still shape the "
              "val_optimizer_count diagnostic column only)")

    # Flow-estimator guards. The sigma band lives inside the count objective
    # the net forms replace; the 2-channel Gaussian frame target can put mass
    # on both channels in one frame, which the flow head's relu split can
    # never fit (use --flow-frame-weight there).
    if args.loss_form in ("net_rel", "net_rel+tot") and args.loss_sigma_weight:
        raise SystemExit(f"--loss-form {args.loss_form} replaces the count "
                         "objective, so --loss-sigma-weight has nothing to act "
                         "on; drop it")
    if args.frame_loss_weight > 0 and args.output_mode == "flow":
        raise SystemExit("--frame-loss-weight > 0 is incompatible with "
                         "--output-mode flow (the 2-channel Gaussian target can "
                         "carry up and dn mass in one frame, which relu(f) / "
                         "relu(-f) cannot fit); use --flow-frame-weight")
    gate_selector = _gate_selector(args.loss_form)
    # Resolved here, not in add_argument: the default is the loss-form-aware
    # LR gate, so the patience counter never tracks val log-MSE (a count
    # proxy the net loss does not optimise) under the net_rel forms.
    if args.early_stop_metric is None:
        args.early_stop_metric = gate_selector

    kymo_root = args.kymo_root or Path(os.environ.get(
        "LAD_KYMO_ROOT", f"{LADS_DATA}/kymographs"))
    aris_jsons_root = args.aris_jsons_root or Path(os.environ.get(
        "LAD_ARIS_JSONS_ROOT", f"{LADS_DATA}/aris_jsons"))

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    # MUST precede torch.cuda.manual_seed_all below: that call initialises the
    # CUDA context, and cuBLAS reads CUBLAS_WORKSPACE_CONFIG only at handle
    # creation — setting it afterwards silently does nothing.
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # warn_only: kept so an unsupported op in some other head_type can't
        # abort a 200-epoch job partway through. The one offender this
        # architecture actually hit — adaptive_avg_pool2d_backward_cuda, which
        # silently defeated this flag — is fixed at source (density_counter.
        # _MeanOverHeight). If you need a hard guarantee, flip this to False:
        # with the mlp head it now passes strict mode.
        torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    print(f"Seed: {args.seed}  device: {device}  "
          f"deterministic={args.deterministic}")

    (train_stems, val_stems, test_stems, split_test_source,
     split_test_labels, cal_stems, tier_map) = _load_split(args.split)
    v2_mode = bool(tier_map)
    print(f"Split: {len(train_stems)} train / {len(val_stems)} val / "
          f"{len(test_stems)} test stems"
          + (f" / {len(cal_stems)} cal (v2 day-blocked)" if v2_mode else ""))
    if v2_mode:
        # v2 semantics: CVe wherever it exists, ADFG otherwise (per tier). The
        # tolband-era label sources would silently mislabel the tiered corpus.
        # Only the DEFAULT ("cve") is overridden: an explicit adfg_extrap is the
        # annotation-source A/B (ADFG-574 — same CVe clips, ADFG labels) and passes
        # through; explicit cve_else_fcap is already right.
        if args.label_source == "cve":
            print("v2 split: forcing --label-source cve_else_fcap (was cve)")
            args.label_source = "cve_else_fcap"
        elif args.label_source == "adfg_extrap":
            print("v2 split: KEEPING explicit --label-source adfg_extrap "
                  "(annotation-source A/B: training and val selection see only "
                  "ADFG labels; score test vs CVe via --test-label-source cve)")
        elif args.label_source == "adfg_raw_all":
            # The count-up-to-t_F raw-mark label on EVERY clip, CVe clips included, so the
            # 574-clip CVe split can be trained on what the ADFG reviewer recorded.
            # (adfg_raw would hand every one of those clips its CVe count.) Val
            # selects on the ADFG extrapolation, as the ADFG-574 arm does: an
            # ADFG-only deployment has no CVe to select on, and the raw label is
            # windowed while a val prediction is the whole clip.
            print("v2 split: KEEPING explicit --label-source adfg_raw_all (RAW "
                  "recorded ADFG marks on every clip, CVe clips included; val "
                  "selection on adfg_extrap)")
            if args.truth != "adfg":
                print("!! adfg_raw_all without --truth adfg: CVe-bearing clips keep an "
                      "all-ones frame_valid, so --count-prefix-mask never masks them "
                      "and the windowed label meets a whole-clip integral")
        elif args.label_source == "adfg_raw":
            print("v2 split: KEEPING explicit --label-source adfg_raw "
                  "(count up to t_F: CVe labels where the clip has CVe, RAW recorded ADFG "
                  "marks per direction elsewhere -- never the extrapolation)")
            if args.prefix_end != "last_small":
                print("!! adfg_raw with --prefix-end last_click: the label counts "
                      "ALL recorded marks and the window runs to the last click of "
                      "ANY size, so a king marked after the small-fish review ended "
                      "extends both past the reviewed stretch. Count up to t_F uses "
                      "--prefix-end last_small.")
        if args.count_window_seconds > 0 or args.window_mode == "cluster":
            raise SystemExit("v2 interval tiers are not supported with the "
                             "windowed count loss (band/lower_bound clips have "
                             "no per-event times to window against)")
        tiers = Counter(tier_map[s]["tier"] for s in train_stems if s in tier_map)
        print(f"v2 train tiers: {dict(tiers)}  v2 loss: {args.v2_loss}  "
              f"band bounds: {args.band_bounds}  "
              f"interval weight: {args.interval_weight}  "
              f"interval additive: {bool(args.v2_interval_additive)}")
        # z for the CI-Gaussian loss: the stored band is the central
        # (coverage) interval of the Gaussian, so sd = half-width / z.
        from statistics import NormalDist
        if not 0.0 < args.v2_gauss_coverage < 1.0:
            raise SystemExit(f"--v2-gauss-coverage must be in (0, 1), got "
                             f"{args.v2_gauss_coverage}")
        if args.v2_gauss_sigma_floor <= 0.0:
            raise SystemExit(f"--v2-gauss-sigma-floor must be > 0 (a zero sd "
                             f"is a NaN loss), got {args.v2_gauss_sigma_floor}")
        args.v2_gauss_z = float(NormalDist().inv_cdf(
            1.0 - (1.0 - args.v2_gauss_coverage) / 2.0))
        if args.v2_loss == "gaussian":
            print(f"v2 gaussian: coverage {args.v2_gauss_coverage} -> z "
                  f"{args.v2_gauss_z:.4f}, sd floor {args.v2_gauss_sigma_floor} "
                  f"({args.v2_gauss_space} space), centre {args.v2_gauss_centre}, "
                  f"direction {args.v2_direction}")
    else:
        args.v2_gauss_z = float("nan")
        if args.v2_gauss_centre != "midpoint":
            raise SystemExit("--v2-gauss-centre median needs a v2 split with "
                             "band tiers (and --v2-loss gaussian)")

    trainval_source = args.trainval_source
    if trainval_source == "auto":
        trainval_source = "cfc26" if args.cfc26_crossings_csv is not None else "lad"
    test_source = args.test_source
    if test_source == "auto":
        test_source = split_test_source or trainval_source
    test_kymo_root = args.test_kymo_root or kymo_root
    # Test may be scored against a different label source than train/val (the
    # 10k runs: adfg_extrap train/val, CVe test). CLI wins, then the split's own
    # declaration, then train/val's source.
    test_label_source = (args.test_label_source or split_test_labels
                         or args.label_source)
    if test_stems:
        print(f"Test: source={test_source}  kymo_root={test_kymo_root}  "
              f"labels={test_label_source}")

    # CVe-supervised: require_adfg=False keeps zero-fish clips as valid labels.
    # ADFG-extrap-supervised: require_cve=False lets clips without CVe clicks in —
    # those have ADFG per-clip extrapolated totals as their scalar label.
    # require_cve stays keyed to train/val, not to test: with
    # label_source=adfg_extrap it is False, which builds the SUPERSET of records
    # (CVe-annotated clips included, carrying their events_cve), so the CVe
    # test stems are already in stem_to_rec.
    require_cve_flag = (args.label_source == "cve")

    def _build_cfc26(wanted_stems, root):
        if args.cfc26_metadata_root is None:
            raise SystemExit("CFC26 records require --cfc26-metadata-root")
        from cfc26_records import build_cfc26_clip_records
        return build_cfc26_clip_records(
            wanted_stems=wanted_stems,
            crossings_csv=args.cfc26_crossings_csv,
            metadata_root=args.cfc26_metadata_root,
            kymo_root=root,
        )

    def _build_lad(root):
        return build_clip_records(kymo_root=root,
                                  aris_jsons_root=aris_jsons_root,
                                  require_adfg=False,
                                  require_cve=require_cve_flag)

    if trainval_source == "cfc26":
        wanted = train_stems | val_stems
        if test_source == "cfc26":
            wanted = wanted | test_stems
        all_records = _build_cfc26(wanted, kymo_root)
    else:
        all_records = _build_lad(kymo_root)
    stem_to_rec = {r["stem"]: r for r in all_records}

    # Test records come from a separate build when the test clips live in a
    # different dataset than train/val (e.g. CFC26 train/val → LAD test).
    test_stem_to_rec = stem_to_rec
    if test_stems and test_source != trainval_source:
        test_all = (_build_lad(test_kymo_root) if test_source == "lad"
                    else _build_cfc26(test_stems, test_kymo_root))
        test_stem_to_rec = {r["stem"]: r for r in test_all}

    missing_train = train_stems - stem_to_rec.keys()
    missing_val = val_stems - stem_to_rec.keys()
    if missing_train or missing_val:
        raise SystemExit(
            f"Missing records — train:{sorted(missing_train)} val:{sorted(missing_val)}"
        )
    missing_test = test_stems - test_stem_to_rec.keys()
    if missing_test:
        raise SystemExit(f"Missing test records: {sorted(missing_test)}")
    # Transfer arms (e.g. cfc26_to_v2) put `cal` in the TEST domain — the
    # deployment recipe of a transferred model calibrated on a small
    # target-domain CVe set. Fall back to the test record builder there.
    cal_lookup = stem_to_rec
    if cal_stems and not (cal_stems <= stem_to_rec.keys()):
        cal_lookup = test_stem_to_rec
    missing_cal = cal_stems - cal_lookup.keys()
    if missing_cal:
        raise SystemExit(f"Missing cal records: {sorted(missing_cal)}")
    train_records = [stem_to_rec[s] for s in sorted(train_stems)]
    val_records = [stem_to_rec[s] for s in sorted(val_stems)]
    test_records = [test_stem_to_rec[s] for s in sorted(test_stems)]
    cal_records = [cal_lookup[s] for s in sorted(cal_stems)]
    print(f"Records loaded: {len(train_records)} train / {len(val_records)} val "
          f"/ {len(test_records)} test"
          + (f" / {len(cal_records)} cal" if cal_records else ""))
    print(f"Selection: select={args.select_metric}  "
          f"early_stop={args.early_stop_metric}  lr_gate={gate_selector}  "
          f"loss_form={args.loss_form}")
    if "nANE" in (args.select_metric, args.early_stop_metric, gate_selector):
        # nANE = sum|D| / sum|net| is inf on a bucket with no net passage;
        # every epoch would then be "no improvement" and no checkpoint would
        # ever be selected. Refuse up front rather than after a day of training.
        val_abs_net = sum(abs(u - d) for u, d in
                          (_true_counts(r, args.label_source) for r in val_records))
        if val_abs_net == 0:
            raise SystemExit("nANE selected as --select-metric / "
                             "--early-stop-metric / gate, but the val bucket's "
                             "sum|true_net| == 0 (every clip has up == dn), so "
                             "nANE is inf at every epoch; choose another split "
                             "or selector")

    # --prefix-kings bookkeeping (post-window kings); only a v2/v3 split can set them.
    n_train_clips_with_post_kings = 0
    n_post_kings = 0
    if v2_mode:
        # Annotate records with their tier + interval bounds so the loss can
        # route per clip. v2_iv marks the interval-supervised tiers whose
        # extrapolated totals are bounds rather than targets.
        lo_key, hi_key = {"conformal": ("wlo", "whi"),
                          "analytic": ("lo", "hi"),
                          "asymmetric": ("lo", "whi"),
                          "mle9999": ("mlo", "mhi"),
                          "cluster": ("clo", "chi"),
                          "thomas": ("tlo", "thi"),
                          "thomas9999": ("t99lo", "t99hi"),
                          "asymmetric_thomas": ("lo", "thi"),
                          "asymmetric_thomas9999": ("lo", "t99hi"),
                          "mle95": ("m95lo", "m95hi"),
                          "asymmetric_mle95": ("lo", "m95hi")}[args.band_bounds]
        THOMAS_BOUNDS = ("thomas", "thomas9999", "asymmetric_thomas", "asymmetric_thomas9999")
        if args.band_bounds in THOMAS_BOUNDS:
            level = "95" if args.band_bounds in ("thomas", "asymmetric_thomas") else "99.99"
            n_band = sum(1 for i in tier_map.values() if i["tier"] == "band")
            # tmed is None exactly when the split carries no clustered-arrivals fields (tlo/thi then
            # default to lo/hi). Do NOT also require (tlo, thi) != (lo, hi): under pi = 0 (the calibration-budget sweep's
            # x = 0 Poisson band) the clustered band coincides with the analytic one on 326 of the
            # 2,484 band clips, and that test wrongly rejected the split three launches running.
            n_th = sum(1 for i in tier_map.values() if i["tier"] == "band"
                       and i["tmed"] is not None)
            if n_band and n_th != n_band:
                raise SystemExit(f"--band-bounds {args.band_bounds} but only {n_th}/"
                                 f"{n_band} band clips carry {lo_key}/{hi_key}/tmed; use "
                                 "the clustered-arrivals split "
                                 "(setup/splits/build_v2_ci_thomas.py)")
            print(f"v2 band bounds {args.band_bounds}: {n_th}/{n_band} band clips carry "
                  f"the clustered-arrivals {level}% band and median")
        if args.band_bounds == "cluster":
            n_band = sum(1 for i in tier_map.values() if i["tier"] == "band")
            n_cl = sum(1 for i in tier_map.values() if i["tier"] == "band"
                       and i["cmu"] is not None and i["csd"] is not None)
            if n_band and n_cl != n_band:
                raise SystemExit(f"--band-bounds cluster but only {n_cl}/"
                                 f"{n_band} band clips carry cmu/csd; use the "
                                 "cluster-calibrated split "
                                 "(setup/splits/build_v2_ci_cluster.py)")
            if args.v2_loss == "gaussian" and args.v2_gauss_space != "linear":
                raise SystemExit("--band-bounds cluster stores a count-space "
                                 "mean/sd; use --v2-gauss-space linear")
            print(f"v2 band bounds cluster: {n_cl}/{n_band} band clips carry "
                  f"the cluster-calibrated mean/sd"
                  + (" (Gaussian uses them directly)"
                     if args.v2_loss == "gaussian" else ""))
        if args.band_bounds == "mle9999":
            n_band = sum(1 for i in tier_map.values() if i["tier"] == "band")
            n_mle = sum(1 for i in tier_map.values() if i["tier"] == "band"
                        and (i["mlo"], i["mhi"]) != (i["lo"], i["hi"]))
            if n_band and n_mle == 0:
                raise SystemExit("--band-bounds mle9999 but no band clip in "
                                 "this split carries mlo/mhi (they fell back "
                                 "to the 95% analytic band, which with "
                                 "--v2-gauss-coverage 0.9999 would halve the "
                                 "sd); use the CI-Gaussian split "
                                 "(setup/splits/build_v2_ci_gauss.py)")
            print(f"v2 band bounds mle9999: {n_mle}/{n_band} band clips carry "
                  f"an MLE band distinct from the analytic one")
        if args.band_bounds in ("mle95", "asymmetric_mle95"):
            # Comparison of interval bands. The split must actually carry the 95 % MLE band; without it the
            # tier_map falls back to the analytic [lo, hi] and the arm would silently
            # be a duplicate of --band-bounds analytic. CARRYING the band is the test,
            # which is m95med being present: on a clip whose count is small the MLE and
            # the flat-prior band round to the same two integers, and 317 of the 2,484
            # v3 band clips do. Those are a coincidence, not a missing band, so they
            # must not fail the run -- only an arm where NO clip differs is the
            # duplicate this guard is here to catch.
            n_band = sum(1 for i in tier_map.values() if i["tier"] == "band")
            n_m95 = sum(1 for i in tier_map.values() if i["tier"] == "band"
                        and i["m95med"] is not None)
            n_diff = sum(1 for i in tier_map.values() if i["tier"] == "band"
                         and i["m95med"] is not None
                         and (i["m95lo"], i["m95hi"]) != (i["lo"], i["hi"]))
            if n_band and n_m95 != n_band:
                raise SystemExit(f"--band-bounds {args.band_bounds} but only {n_m95}/"
                                 f"{n_band} band clips carry m95lo/m95hi/m95med; use the "
                                 "all-bands split (setup/splits/build_ci_mle95.py)")
            if n_band and not n_diff:
                raise SystemExit(f"--band-bounds {args.band_bounds} but every band clip's MLE "
                                 "band equals the analytic one: this arm would duplicate "
                                 "--band-bounds analytic")
            edge = "analytic lower edge + " if args.band_bounds == "asymmetric_mle95" else ""
            print(f"v2 band bounds {args.band_bounds}: {n_m95}/{n_band} band clips carry "
                  f"the {edge}MLE-prior 95% band, {n_diff} of them distinct from [lo, hi]")
        # --v2-gauss-centre median: the Gaussian's centre is the median of the
        # predictive the band was cut from, stored per band clip in the split.
        med_key = None
        if args.v2_gauss_centre != "midpoint" and args.v2_loss != "gaussian":
            raise SystemExit("--v2-gauss-centre median requires --v2-loss "
                             "gaussian")
        if args.v2_loss == "gaussian" and args.v2_gauss_centre == "median":
            if args.band_bounds == "cluster":
                raise SystemExit("--v2-gauss-centre median does not apply to "
                                 "--band-bounds cluster (that split stores its "
                                 "own Gaussian mean/sd)")
            if args.v2_gauss_space != "linear":
                raise SystemExit("--v2-gauss-centre median stores a count-space "
                                 "centre; use --v2-gauss-space linear")
            med_key = {"mle9999": "mmed", "thomas": "tmed",
                       "thomas9999": "tmed"}.get(args.band_bounds, "amed")
            n_band = sum(1 for i in tier_map.values() if i["tier"] == "band")
            n_med = sum(1 for i in tier_map.values() if i["tier"] == "band"
                        and i[med_key] is not None)
            if n_band == 0 or n_med != n_band:
                raise SystemExit(f"--v2-gauss-centre median needs {med_key} on "
                                 f"every band clip, found {n_med}/{n_band}; use "
                                 "data/splits/v2_tier_cve_ciband_median.json "
                                 "(setup/splits/build_v2_ci_gauss.py)")
            print(f"v2 gaussian centre: median ({med_key}) on {n_med}/{n_band} "
                  f"band clips, sd = half-width of [{lo_key}, {hi_key}] / z")
        for stem, info in tier_map.items():
            rec = stem_to_rec.get(stem)
            if rec is None:
                continue
            rec["v2_tier"] = info["tier"]
            rec["v2_iv"] = info["tier"] in ("band", "lower_bound")
            rec["v2_lo"], rec["v2_hi"] = info[lo_key], info[hi_key]
            # --band-bounds cluster: stored Gaussian centre/sd (count space); None = midpoint
            # of [v2_lo, v2_hi] with sd = half-width / z, as for the other bands.
            use_stored = args.band_bounds == "cluster"
            rec["v2_gc"] = info["cmu"] if use_stored else None
            rec["v2_gsd"] = info["csd"] if use_stored else None
            # --v2-gauss-centre median: stored median centre, the SAME sd the
            # midpoint Gaussian uses (half-width / z; floored in the loss).
            if (med_key is not None and info["tier"] == "band"
                    and info[med_key] is not None and rec["v2_hi"] is not None
                    and float(rec["v2_hi"]) >= 0):
                rec["v2_gc"] = float(info[med_key])
                rec["v2_gsd"] = max(0.5 * (float(rec["v2_hi"])
                                           - float(rec["v2_lo"] or 0.0)), 0.0) \
                    / args.v2_gauss_z
            # band/lower_bound clicks are non-exhaustive past the last click
            # (cap or quit) — the dataset prefix-masks their frame loss.
            rec["v2_prefix_mask"] = rec["v2_iv"]
            # Count up to t_F (--prefix-end last_small): the window AND the raw label both stop
            # at the last small mark, ON THE FRAME AXIS (Frame# / native fps), which
            # is the kymograph's axis; the marks' wall-clock t_s drifts from it by
            # the dropped-frame count. Gated exactly like the dataset's frame_valid
            # (masked tiers or the CSV cap flag), so label and window never disagree.
            _masked = rec["v2_iv"] or int(rec.get("fcap_correction_applied") or 0) == 1
            # ADFG Frame# is 1-BASED (min 1 corpus-wide; == Total Frames on the last
            # frame), and kymograph column = Frame# - 1. Keep prefix_end_frame 1-based
            # (marks compare to it directly) and convert once for the time axis.
            _f = rec.get("adfg_frame_last_small")
            if _f is not None and rec.get("adfg_total_frames"):
                _f = min(int(_f), int(rec["adfg_total_frames"]))       # last real frame
            if args.prefix_end == "last_small" and _masked and _f is not None:
                rec["prefix_end_frame"] = int(_f)
                rec["prefix_end_s"] = float(_f - 1) / float(rec["frame_rate"])
            else:
                rec["prefix_end_frame"] = None
                rec["prefix_end_s"] = None
            # observed directional mark counts (recorded clicks incl. kings)
            # — the --v2-direction floors/ratio; never the extrapolation.
            ev = rec.get("events_adfg") or []
            rec["v2_marks_up"] = sum(1 for e in ev if e.direction == "up")
            rec["v2_marks_dn"] = sum(1 for e in ev if e.direction == "dn")
            # Later large fish as a floor (--prefix-kings floor): kings (small is False; None = size
            # unknown, NOT counted) marked AFTER the prefix window, per
            # direction. The reviewer marks kings through the whole clip, so
            # these are exact evidence in the censored region the window
            # drops. Always computed (pure python); only the floor uses them.
            rec["kings_post_up"] = rec["kings_post_dn"] = 0
            # CVe-labelled clips train on the full CVe count over the whole
            # clip (frame_valid all-ones, nothing censored), so they get no
            # floor: --prefix-kings floor then differs from plain count up to t_F only on
            # ADFG-labelled clips and its population is the same (476 kings on 325 of 3,901 masked clips).
            if (rec["prefix_end_frame"] is not None
                    and not _use_cve_label(rec, args.label_source)):
                _pe = rec["prefix_end_frame"]
                rec["kings_post_up"] = sum(
                    1 for e in ev if getattr(e, "frame", None) is not None
                    and e.frame > _pe and getattr(e, "small", None) is False
                    and e.direction == "up")
                rec["kings_post_dn"] = sum(
                    1 for e in ev if getattr(e, "frame", None) is not None
                    and e.frame > _pe and getattr(e, "small", None) is False
                    and e.direction == "dn")
        if args.fcap_point == "thomas_mean":
            if args.v2_loss != "point":
                raise SystemExit("--fcap-point thomas_mean is a count-loss label; "
                                 "use --v2-loss point")
            n_band = n_set = 0
            sum_old = sum_new = 0.0
            for s_ in train_stems:
                info = tier_map.get(s_)
                rec = stem_to_rec.get(s_)
                if (info is None or rec is None or info["tier"] != "band"
                        or _use_cve_label(rec, args.label_source)):
                    continue
                n_band += 1
                if info.get("tmean") is None:
                    continue
                ev = rec.get("events_adfg") or []
                k_up = sum(1 for e in ev if getattr(e, "small", None) is False
                           and e.direction == "up")
                k_dn = sum(1 for e in ev if getattr(e, "small", None) is False
                           and e.direction == "dn")
                s_up = sum(1 for e in ev if getattr(e, "small", None) is not False
                           and e.direction == "up")
                s_dn = sum(1 for e in ev if getattr(e, "small", None) is not False
                           and e.direction == "dn")
                if s_up + s_dn > 0:
                    f_up = s_up / (s_up + s_dn)
                else:        # no small marks: fall back to the extrapolation's split
                    x_up, x_dn = float(rec["extrap_up"] or 0), float(rec["extrap_dn"] or 0)
                    f_up = x_up / (x_up + x_dn) if x_up + x_dn > 0 else 0.5
                rest = max(float(info["tmean"]) - k_up - k_dn, 0.0)
                old_up, old_dn = _true_counts(rec, args.label_source)
                rec["fcap_point_up"] = k_up + rest * f_up
                rec["fcap_point_dn"] = k_dn + rest * (1.0 - f_up)
                sum_old += old_up + old_dn
                sum_new += rec["fcap_point_up"] + rec["fcap_point_dn"]
                n_set += 1
            if n_set != n_band:
                raise SystemExit(f"--fcap-point thomas_mean but only {n_set}/{n_band} "
                                 "non-CVe band train clips carry tmean; use the "
                                 "clustered-arrivals split (setup/splits/build_v2_ci_thomas.py)")
            print(f"TailFill fcap point: thomas_mean on {n_set} band train clips; summed "
                  f"label {sum_old:.0f} (T/t_F) -> {sum_new:.0f} (clustered mean), "
                  f"x{sum_new / max(sum_old, 1.0):.3f}")
        # --prefix-kings startup summary over the TRAIN clips (metrics.json carries it).
        _tk = [stem_to_rec[s] for s in train_stems if s in tier_map]
        n_train_clips_with_post_kings = sum(
            1 for r in _tk if r.get("prefix_end_frame") is not None
            and (r["kings_post_up"] + r["kings_post_dn"]) > 0)
        n_post_kings = sum(r["kings_post_up"] + r["kings_post_dn"] for r in _tk)
        n_masked_train = sum(1 for r in _tk if r.get("prefix_end_frame") is not None)
        print(f"v2 prefix window: {n_masked_train} masked train clips "
              f"(--prefix-end {args.prefix_end}); post-window kings: "
              f"{n_post_kings} on {n_train_clips_with_post_kings} clips  "
              f"--prefix-kings {args.prefix_kings}"
              + (f" (weight {args.prefix_kings_weight})"
                 if args.prefix_kings == "floor" else ""))
        if ((args.frame_loss_weight > 0 or args.flow_frame_weight > 0
                or args.count_prefix_mask or args.spt_sup)
                and args.truth in ("cve", "auto")):
            # With a frame-level loss ON (Gaussian or flow), per-clip truth
            # routing is mandatory: "cve" would supervise weak clips toward an
            # all-zero target (all-ones frame_valid), "adfg" would discard the
            # CVe clicks. Extrapolated counts still never touch the frame
            # losses — only recorded clicks, prefix-masked.
            print(f"v2 split + frame loss: forcing --truth cve_else_adfg "
                  f"(was {args.truth})")
            args.truth = "cve_else_adfg"
        elif args.truth == "adfg":
            # ADFG-574 arms: an EXPLICIT --truth adfg is kept, so the frame,
            # spatial and prefix targets come from the ADFG reviewer's clicks on the
            # CVe-bearing clips too (cve_else_adfg would route them to CVe).
            print("v2 split: KEEPING explicit --truth adfg (ADFG clicks on every clip, "
                  "prefix-masked on cap-hit clips)")

    if args.cm_err_path is not None:
        raw = json.loads(Path(args.cm_err_path).read_text())
        # JSON stores str keys "camera|YYYY-MM" — deserialize to tuple keys.
        cm_err = {tuple(k.split("|", 1)): float(v) for k, v in raw.items()}
        print(f"Loaded cm_err ({len(cm_err)} entries) from {args.cm_err_path}")
    elif trainval_source == "cfc26":
        # CFC26 train/val has no LAD CVe/ADFG pairs; skip camera-month reliability
        # weighting. (When only the *test* bucket is CFC26 — LAD train/val — the
        # weights come from the LAD train records via the else branch below.)
        cm_err = {}
    else:
        cm_err = build_camera_month_rel_err(all_records)

    def _dataset(records, root, aug=False):
        return KymographDensityDataset(
            records,
            kymo_root=root,
            aug_multiplier=args.aug_multiplier if aug else 1,
            aug_mot_root=args.aug_mot_root if aug else None,
            aug_seed=args.seed,
            aug_mode=args.aug_mode,
            aug_donor_tol=args.aug_donor_tolerance_px,
            target_fps=args.target_fps,
            camera_month_rel_err=cm_err,
            truth=args.truth,
            sigma_s_nocap=args.sigma_s_nocap,
            prefix_margin_s=args.count_prefix_margin_s,
            target_mode="directional",
            camera_agnostic=args.camera_agnostic,
            geometry_agnostic=args.geometry_agnostic,
            target_clamp_max=(None
                              if args.target_clamp_max.lower() == "none"
                              else float(args.target_clamp_max)),
            aux_root=args.aux_root,
            # The signed Hann presence target is only built when the flow
            # frame term will consume it (0 = no "flow_target" batch key).
            flow_span_s=(args.flow_span_s if args.flow_frame_weight > 0
                         else 0.0),
            # count+xyt: crossing tables only where the loss consumes them (train)
            spt_sup=bool(args.spt_sup and aug),
        )

    if args.aug_mode != "uniform" and args.aug_multiplier <= 1:
        raise SystemExit(f"--aug-mode {args.aug_mode} has no effect without "
                         "--aug-multiplier > 1")
    if args.aug_multiplier > 1:
        if args.aux_root is not None:
            raise SystemExit("--aug-multiplier is incompatible with "
                             "--aux-root (aux features describe the "
                             "unedited video)")
        if args.truth != "cve":
            raise SystemExit("--aug-multiplier requires --truth cve (the "
                             "augmentation edits CVe click labels)")
        print(f"Augmentation: train set x{args.aug_multiplier} "
              f"({len(train_records) * args.aug_multiplier} items), "
              f"mot_root={args.aug_mot_root}  mode={args.aug_mode}  "
              f"donor_tol={args.aug_donor_tolerance_px}px")
    train_ds = _dataset(train_records, kymo_root, aug=True)
    val_ds = _dataset(val_records, kymo_root)
    # Eval-only: clip weights never enter a metric, so cm_err is irrelevant here.
    test_ds = _dataset(test_records, test_kymo_root) if test_records else None
    # v2 conformal-calibration holdout: forward passes only, after training.
    # Root follows the record builder that supplied cal (test root on
    # transfer arms whose cal sits in the target domain).
    cal_root = kymo_root if cal_lookup is stem_to_rec else test_kymo_root
    cal_ds = _dataset(cal_records, cal_root) if cal_records else None

    aux_dim = 0
    if args.aux_root is not None:
        if args.flip_augment_prob > 0:
            # The flip augment spatially flips the KYMOGRAPHS, but the aux
            # stream was extracted from the unflipped video frames — after a
            # flip the two describe different worlds. Refuse the combination
            # rather than silently training on mismatched inputs.
            raise SystemExit("--aux-root is incompatible with "
                             "--flip-augment-prob > 0 (aux features describe "
                             "the unflipped video)")
        aux_dim = int(np.load(
            args.aux_root / f"{train_records[0]['stem']}.npy").shape[1])
        print(f"Aux features: {args.aux_root}  dim={aux_dim}")

    model = DensityCounter(
        output_mode=args.output_mode,
        pixel_meter_size=train_records[0]["pixel_meter_size"],
        fusion_type=args.fusion_type,
        fusion_layer_norm=not args.fusion_no_layernorm,
        head_skip=args.head_skip,
        fused_aux_head=args.fused_aux_weight > 0,
        aux_dim=aux_dim,
        head_type=args.head_type,
        head_cnn_kernel=args.head_cnn_kernel,
        head_rnn_layers=args.head_rnn_layers,
        head_rnn_bidirectional=not args.head_rnn_unidirectional,
        head_transformer_layers=args.head_transformer_layers,
        head_transformer_heads=args.head_transformer_heads,
        spatial_head=bool(args.spt_sup),
        backbone=args.backbone, patch_h=args.patch_h, patch_t=args.patch_t,
        backbone_amp=args.backbone_amp,
    ).to(device)
    # DINOv2-pretrained variant: pretrained view branches. Resolved here so metrics.json records the
    # path actually used ('none' when the layout trains from scratch).
    if args.backbone_weights is None:
        args.backbone_weights = ("models/weights/dinov2_vits14_pretrain.pth"
                                 if args.backbone == "dinov2_vits14" else "none")
    if args.backbone_weights != "none":
        wpath = Path(args.backbone_weights)
        if not wpath.exists():
            raise SystemExit(f"--backbone-weights {wpath} not found")
        for i, rep_ in enumerate(model.load_backbone_weights(wpath)):
            print(f"Backbone weights [{i}]: {wpath} -> {rep_['loaded']} tensors, patch kernel "
                  f"{rep_['resized_patch_kernel_from']} -> {rep_['to']} (pseudo-inverse resize)")
    if args.output_bias_init == "prior":
        _rate, _bias = _set_prior_output_bias(model, train_records, args)
        print(f"Output bias init (prior): rate up/dn {_rate[0]:.5f}/{_rate[1]:.5f} "
              f"fish/s -> bias {_bias[0]:.3f}/{_bias[1]:.3f}")
    n_params = sum(p.numel() for p in model.parameters())
    n_branch = sum(p.numel() for p in model.xt_model.branch.parameters())
    print(f"Model: {n_params:,} params, backbone={args.backbone} "
          f"({n_branch:,}/view, amp={args.backbone_amp}), "
          f"fusion={args.fusion_type}, head={args.head_type}, device={device}")

    # The learnable NB log-dispersion (None under --clip-likelihood mse).
    # It rides in a second Adam param group at the same lr; the default path
    # keeps the single-group optimizer verbatim.
    log_phi = None
    if args.clip_likelihood == "negbin":
        log_phi = torch.nn.Parameter(torch.tensor(
            math.log(args.nb_dispersion_init), device=device))
        print(f"NB clip likelihood: phi init {args.nb_dispersion_init:g} "
              f"(learned, clamp [0.05, 1e4]), grid max {args.nb_grid_max}")
        opt = torch.optim.Adam([{"params": model.parameters()},
                                {"params": [log_phi]}], lr=args.lr)
    elif args.backbone_lr_mult != 1.0:
        # DINOv2-pretrained variant: the view branches (pretrained) in their own group at lr * mult;
        # group 0 stays the rest of the model so every lr log / resume path
        # that reads param_groups[0] keeps reporting the head's lr.
        bb = [p for n, p in model.named_parameters() if ".branch." in n]
        rest = [p for n, p in model.named_parameters() if ".branch." not in n]
        opt = torch.optim.Adam([{"params": rest},
                                {"params": bb, "lr": args.lr * args.backbone_lr_mult}],
                               lr=args.lr)
        print(f"Optimizer: {len(rest)} head tensors at lr {args.lr:.1e}, "
              f"{len(bb)} branch tensors at lr {args.lr * args.backbone_lr_mult:.1e} "
              f"(--backbone-lr-mult {args.backbone_lr_mult})")
    else:
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    def _log_phi_value():
        """log_phi as a plain float for the checkpoint dicts (None when off)."""
        return float(log_phi.item()) if log_phi is not None else None
    sched = ReduceLROnPlateau(opt, mode="min",
                              patience=args.plateau_patience,
                              factor=args.plateau_factor,
                              min_lr=args.min_lr)

    if args.resume is not None:
        resume_path = Path(args.resume)
        run_dir = resume_path.parent.parent if resume_path.is_file() else resume_path
        data_dir = run_dir / "data"
        if not (data_dir / "model_last.pt").exists():
            raise SystemExit(f"--resume: no model_last.pt in {data_dir}")
        print(f"Resuming from {run_dir}")
    else:
        run_name = (
            f"kymograph_density_scaleup_{len(train_stems)}train_{len(val_stems)}val_"
            f"{args.epochs}epochs_{args.lr:.0e}lr{args.run_suffix}_seed{args.seed}"
        )
        run_dir = args.out_root / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        data_dir = run_dir / "data"
        data_dir.mkdir(exist_ok=True)
        print(f"Output: {run_dir}")

    SELECT_METRIC = args.select_metric
    STOP_SELECTOR = args.early_stop_metric
    best_by = {k: {"val": float("inf"), "epoch": -1} for k in SELECTORS}
    best_val = float("inf")
    best_epoch = -1
    # Two counters, deliberately separate: epochs_no_improve tracks
    # gate_selector (log-MSE; net_rel_mean under the net_rel loss forms) and
    # re-seeds the LR scheduler on legacy resumes; stop_no_improve tracks
    # STOP_SELECTOR and gates ONLY the early stop. They are identical whenever
    # --early-stop-metric == gate_selector (the default).
    epochs_no_improve = 0
    stop_no_improve = 0
    t_start = time.time()

    mix_weights: tuple[float, float] | None = None
    if args.linear_log_mix:
        try:
            a_s, b_s = args.linear_log_mix.split(":")
            mix_weights = (float(a_s), float(b_s))
        except ValueError:
            raise SystemExit(f"--linear-log-mix must be 'α:β', got {args.linear_log_mix!r}")

    use_features = (args.mv_consistency_weight > 0 or args.tv_weight > 0
                    or args.fused_aux_weight > 0
                    or args.idle_suppress_weight > 0
                    or args.spt_sup)
    if args.fusion_type == "early_concat" and args.mv_consistency_weight > 0:
        # One joint submodel has no xt/yt embeddings to make consistent; the
        # early-fusion ablation arms pass --mv-consistency-weight 0 explicitly
        # (argparse keeps the last value, so it overrides COMMON's 0.1).
        raise SystemExit("--fusion-type early_concat has no per-view "
                         "embedding: pass --mv-consistency-weight 0")
    # adfg_raw_all's label is windowed to the reviewed stretch; val is scored
    # on whole-clip predictions, so val selects on the ADFG extrapolation.
    val_label_source = ("adfg_extrap" if args.label_source == "adfg_raw_all"
                        else args.label_source)
    bucket_weight_per_stem = (_bucket_weights(train_records)
                              if args.count_bucket_weight else {})

    # Per-epoch history — one dict per epoch, written incrementally to
    # train_history.csv so curves can be regenerated without re-training. Test
    # columns stay blank when the split carries no `test` key or the epoch
    # skipped the (report-only) test eval.
    history: list[dict] = []
    history_fields = [
        "epoch", "lr",
        "train_loss_total", "train_log_loss",
        "train_mv", "train_tv",
        *(f"val_{k}" for k in (*LINEAR_METRICS, *LOG_METRICS)),
        "val_log_loss_sum", "val_linear_loss_sum",
        "val_optimizer_count",
        "val_nmae_overall",
        *(f"test_{k}" for k in LINEAR_METRICS),
        "test_log_loss_sum", "test_nmae_overall",
        "epoch_time_s",
        # Appended last so existing by-name readers keep their columns.
        "train_frame",
        # Net-passage family (flow estimator), appended after everything
        # above in this fixed order; test_* stay blank on mid-epoch rows.
        "train_net", "train_flow_frame",
        *(f"val_{k}" for k in NET_METRICS), "val_nane_overall",
        *(f"test_{k}" for k in NET_METRICS), "test_nane_overall",
        # v2 interval / CI-Gaussian term: mean over the epoch's optimizer
        # steps that carried a band/lower_bound clip (direction terms
        # included, --interval-weight NOT applied; 0 when the loss is off)
        # -- appended last.
        "train_interval",
        # --prefix-kings floor: unweighted post-window king floor, mean
        # over the epoch's steps that carried one (0 when off).
        "train_kings",
        # --clip-likelihood negbin: the NB dispersion phi at the end of
        # the epoch (the running value on mid-epoch rows); blank when off.
        "train_nb_phi",
        # count+xyt (--spt-sup): unweighted spatial cross-entropy, mean over the
        # epoch's steps whose clip had a located crossing (0 when off).
        "train_spt",
    ]
    history_path = data_dir / "train_history.csv"

    start_epoch = 0
    if args.resume is not None:
        ckpt = torch.load(data_dir / "model_last.pt", map_location=device,
                          weights_only=False)
        model.load_state_dict(adapt_state_dict(ckpt["model"]))
        start_epoch = int(ckpt["epoch"]) + 1
        # Restore the NB dispersion when the checkpoint carries it.
        if log_phi is not None and ckpt.get("log_phi") is not None:
            with torch.no_grad():
                log_phi.fill_(float(ckpt["log_phi"]))
            print(f"  restored NB log_phi={float(ckpt['log_phi']):.4f} "
                  f"(phi={math.exp(float(ckpt['log_phi'])):.3f})")

        # Replayed rows are raw CSV strings; _col() floats them on demand.
        # Under --eval-every-iters the CSV also carries mid-epoch rows
        # (fractional coordinate in (e, e+1], written without
        # val_optimizer_count) and the epoch-end row of epoch e sits at e+1,
        # not e (see hist_row). `history` keeps only the epoch-end rows of
        # completed epochs, exactly what a fresh run holds in memory
        # (epochs_run, LR recovery, curves); the best_by rebuild below reads
        # every completed row, since a mid-epoch eval can hold a selector's
        # best just as it does live.
        with history_path.open() as f:
            all_rows = list(csv.DictReader(f))

        def _is_mid_row(r):
            return r.get("val_optimizer_count", "x") == ""

        # Fractional convention iff any mid-epoch row exists or the first
        # epoch-end row already sits at 1 (a fresh integer history starts at 0).
        frac_coords = any(_is_mid_row(r) for r in all_rows) or (
            bool(all_rows) and float(all_rows[0]["epoch"]) >= 1)

        def _row_epoch(r):
            """0-based index of the epoch a history row belongs to."""
            c = float(r["epoch"])
            if _is_mid_row(r):
                return int(np.ceil(c)) - 1
            return int(c) - 1 if frac_coords else int(c)

        done_rows = [r for r in all_rows if _row_epoch(r) < start_epoch]
        history = [r for r in done_rows if not _is_mid_row(r)]
        # Older runs predate some columns. _col() yields nan for those, so the
        # resume succeeds and only the affected curve has a gap — say so rather
        # than letting a silently blank plot series look like real data.
        stale = sorted(set(history_fields) - set(history[0])) if history else []
        if stale:
            print(f"  note: history CSV predates {stale}; those curves are "
                  f"blank for epochs < {start_epoch}")
            # Rewrite the file under the current header BEFORE appending to
            # it. Appending wider rows under the old header leaves a ragged
            # CSV: pandas refuses it, and on a second resume DictReader parks
            # the extra cells under key None, so _val_metrics_from_history
            # reads nan for the very epochs that carried the new columns.
            # Old cells stay blank (-> nan via _col()); columns the trainer
            # no longer writes are kept at the end rather than dropped.
            with history_path.open() as f:
                reader = csv.DictReader(f)
                old_rows = list(reader)
                old_fields = list(reader.fieldnames or [])
            history_fields += [c for c in old_fields if c not in history_fields]
            with history_path.open("w") as f:
                w = csv.DictWriter(f, fieldnames=history_fields, restval="")
                w.writeheader()
                w.writerows(old_rows)

        # Rebuild each approach's best-so-far from history so model_best_<key>.pt
        # is only overwritten by a genuine post-resume improvement.
        best_row_epoch = {k: -1 for k in SELECTORS}
        for key, fn in SELECTORS.items():
            scores = np.array([fn(_val_metrics_from_history(r)) for r in done_rows],
                              dtype=float)
            finite = np.isfinite(scores)
            if not finite.any():
                # Old history without this selector's column (or all-inf):
                # keep the inf/-1 init, so the first post-resume epoch wins.
                continue
            bi = int(np.nanargmin(np.where(finite, scores, np.nan)))
            row = done_rows[bi]
            best_row_epoch[key] = _row_epoch(row)
            # A mid-epoch best keeps its fractional coordinate, as
            # _mid_epoch_eval records it live.
            best_by[key] = {"val": float(scores[bi]),
                            "epoch": (float(row["epoch"]) if _is_mid_row(row)
                                      else best_row_epoch[key])}
        best_val = best_by[gate_selector]["val"]
        best_epoch = best_by[gate_selector]["epoch"]
        epochs_no_improve = (start_epoch - 1) - best_row_epoch[gate_selector]
        stop_no_improve = (start_epoch - 1) - best_row_epoch[STOP_SELECTOR]

        # Restore optimizer/scheduler if the checkpoint carries them (new
        # resumes), else recover LR from history and re-seed the scheduler's
        # plateau counter so patience continues where it left off.
        if ("optimizer" in ckpt
                and len(ckpt["optimizer"].get("param_groups", []))
                == len(opt.param_groups)):
            opt.load_state_dict(ckpt["optimizer"])
        elif "optimizer" in ckpt:
            print("  note: checkpoint optimizer has a different param-group "
                  "count (--clip-likelihood changed?); LR taken from history")
            for g in opt.param_groups:
                g["lr"] = _col(history, "lr")[-1]
        else:
            for g in opt.param_groups:
                g["lr"] = _col(history, "lr")[-1]
        if "scheduler" in ckpt:
            sched.load_state_dict(ckpt["scheduler"])
        else:
            sched.best = best_val
            sched.num_bad_epochs = epochs_no_improve
            sched.last_epoch = start_epoch - 1

        print(f"Resumed at epoch {start_epoch}/{args.epochs}. "
              f"lr={opt.param_groups[0]['lr']:.2e}  "
              f"best_val={best_val:.4f}@{best_epoch}  "
              f"no_improve={epochs_no_improve}  "
              f"history_rows={len(history)}")

    history_fh = history_path.open("a" if args.resume else "w", buffering=1)
    history_writer = csv.DictWriter(history_fh, fieldnames=history_fields,
                                    restval="")
    if args.resume is None:
        history_writer.writeheader()

    # num_workers>0 parallelizes kymograph PNG decode across subprocesses — the
    # dominant per-batch cost. Records are looked up per-batch via stem, since
    # shuffle=True hides the original indices.
    if args.sample_weight in ("mass", "density_match"):
        # Mass sampling (density-balanced). Weights in train_records order,
        # which IS the dataset's order (KymographDensityDataset keeps
        # clip_records as given; aug_multiplier is 1 here, so item i is
        # record i). The sampler has its own generator seeded by --seed, so
        # the global RNG stream is untouched. --resume does not restore
        # sampler state (a resumed run re-seeds the draw sequence).
        _lab = [_true_counts(r, args.label_source) for r in train_records]
        _mass = np.array([u + d for u, d in _lab], dtype=np.float64)
        if args.sample_weight == "mass":
            _p = float(args.sample_weight_power)
            _w = (1.0 + _mass) ** _p
            _how = f"mass^{_p:g}"
        else:
            # Density-matched sampling. The reference is a histogram of
            # fish per minute over fixed bins (CFC26 Kenai train clips, built
            # by setup/splits/build_cfc26_density_ref.py). Each LADS clip is
            # binned on its training label over its nominal length (every LADS
            # clip is a 10-minute ARIS file; the reference carries the
            # seconds), and the reference share of its bin is split equally
            # over the LADS clips in that bin, so the expected histogram of the
            # sampled stream equals the reference wherever LADS has clips. The
            # loss, labels, val and test are untouched: only the stream the
            # counter trains on changes.
            _ref = json.loads(Path(args.sample_weight_ref).read_text())
            _edges = np.asarray(_ref["edges_fish_per_min"], dtype=np.float64)
            _p_ref = np.asarray(_ref["p_ref"], dtype=np.float64)
            assert len(_p_ref) == len(_edges) - 1 or len(_p_ref) == len(_edges), \
                "p_ref must have one entry per bin (edges with the last bin open)"
            _nb = len(_p_ref)
            _clip_min = float(_ref.get("lads_clip_seconds", 600.0)) / 60.0
            _rate = _mass / _clip_min
            # bins are [e_k, e_{k+1}); the last bin is open to the right
            _b = np.clip(np.digitize(_rate, _edges[:_nb]) - 1, 0, _nb - 1)
            _n_b = np.bincount(_b, minlength=_nb).astype(np.float64)
            _w = np.where(_n_b[_b] > 0, _p_ref[_b] / np.maximum(_n_b[_b], 1.0), 0.0)
            _covered = float(_p_ref[_n_b > 0].sum())
            print(f"Density-matched sampling vs {_ref.get('reference', args.sample_weight_ref)}: "
                  f"{_nb} fish/min bins, LADS clip = {_clip_min * 60:g} s, reference share "
                  f"covered by LADS clips {_covered:.3f} (uncovered bins get no draws)")
            print(f"  {'fish/min bin':>16} {'p_ref':>7} {'n_lads':>7} {'uniform':>8} {'sampler':>8}")
            for k in range(_nb):
                lo_e = _edges[k]
                hi_e = _edges[k + 1] if k + 1 < len(_edges) else float("inf")
                share = _p_ref[k] / _covered if _n_b[k] > 0 else 0.0
                print(f"  {f'[{lo_e:g}, {hi_e:g})':>16} {_p_ref[k]:7.3f} {int(_n_b[k]):7d} "
                      f"{_n_b[k] / len(_w):8.3f} {share:8.3f}")
            _how = f"density_match({Path(args.sample_weight_ref).name})"
        _wn = _w / _w.sum()
        print(f"Sampler weights: {_how}  clips with w>0: {int((_w > 0).sum())}/{len(_w)}  "
              f"effective sample size 1/sum(w^2) = {1.0 / float((_wn ** 2).sum()):.1f}")
        sampler = torch.utils.data.WeightedRandomSampler(
            torch.as_tensor(_w, dtype=torch.double),
            num_samples=len(train_ds), replacement=True,
            generator=torch.Generator().manual_seed(args.seed))
        train_loader = _make_loader(train_ds, batch_size=args.batch_size,
                                    num_workers=args.num_workers,
                                    shuffle=False, sampler=sampler)
        # Expected share of draws and of label fish mass per tier, sampler
        # vs uniform, so the shift the sampler buys is on record.
        _tiers = [r.get("v2_tier") or "n/a" for r in train_records]
        _W, _M, _WM = _w.sum(), _mass.sum(), (_w * _mass).sum()
        print(f"Sample weighting: {_how}  n={len(_w)}  "
              f"E[label fish / draw]: sampler {_WM / _W:.2f} vs uniform "
              f"{_M / len(_w):.2f}")
        for t in sorted(set(_tiers)):
            m = np.array([x == t for x in _tiers])
            print(f"  tier {t:>12}  n={int(m.sum()):>5}  draw share: "
                  f"sampler {_w[m].sum() / _W:.3f} vs uniform "
                  f"{m.mean():.3f}   mass share: sampler "
                  f"{(_w[m] * _mass[m]).sum() / max(_WM, 1e-9):.3f} vs uniform "
                  f"{_mass[m].sum() / max(_M, 1e-9):.3f}")
    else:
        train_loader = _make_loader(train_ds, batch_size=args.batch_size,
                                    num_workers=args.num_workers, shuffle=True)
    train_stem_to_rec = {r["stem"]: r for r in train_records}

    # --eval-every-iters: evaluate/checkpoint/gate INSIDE an epoch.
    #
    # Deliberately narrower than the epoch-end block below: it runs val only
    # (no test pass, no per-epoch prediction CSVs, no plots), because those are
    # what make an eval expensive and the point here is a cheap, frequent
    # decision signal. Checkpoints and the early-stop gate are the same logic,
    # so a run stopped mid-epoch still reports the checkpoint it selected.
    #
    # History rows use a FRACTIONAL epoch (epoch + iters/len(loader)) so the
    # CSV schema is unchanged and the curve stays plottable and monotonic.
    n_train_batches = max(1, len(train_loader))
    iter_state = {"stop": False, "n_evals": 0, "t_last": time.time()}

    def _mid_epoch_eval(step_i, train_stats, *, _epoch_ref):
        nonlocal stop_no_improve
        if args.eval_every_iters <= 0 or step_i % args.eval_every_iters != 0:
            return False
        iter_state["n_evals"] += 1
        _, vm = _eval(model, val_ds, val_records, device, args.target_fps,
                      batch_size=args.batch_size, num_workers=args.num_workers,
                      label_source=val_label_source,
                      peak_threshold=args.peak_threshold,
                      peak_threshold_mode=args.peak_threshold_mode,
                      net_rel_floor=args.net_rel_floor)
        model.train()   # _eval leaves the model in eval mode

        frac = _epoch_ref + step_i / n_train_batches

        # Record the mid-epoch eval in train_history.csv, not just stdout —
        # otherwise the finer-grained curve this mode exists to produce lives
        # only in a log file and cannot be replotted. Same schema as the
        # epoch-level row (DictWriter(restval="") fills the test_* columns,
        # which a mid-epoch eval deliberately does not compute).
        tl, tll, tmv, ttv, tfl, tnet, tff, tiv, tkg, tphi, tspt = train_stats
        history_writer.writerow({
            "train_spt": tspt,
            "train_interval": tiv,
            "train_kings": tkg,
            "train_nb_phi": tphi,        # None -> blank cell when off
            "epoch": round(frac, 6),
            "lr": opt.param_groups[0]["lr"],
            "train_loss_total": tl,
            "train_log_loss": tll,
            "train_mv": tmv,
            "train_tv": ttv,
            "train_frame": tfl,
            "train_net": tnet,
            "train_flow_frame": tff,
            **{f"val_{k}": vm[k] for k in (*LINEAR_METRICS, *LOG_METRICS)},
            "val_log_loss_sum": vm["up_log_mse"] + vm["dn_log_mse"],
            "val_linear_loss_sum": vm["up_mse"] + vm["dn_mse"],
            "val_nmae_overall": vm["nmae_overall"],
            **{f"val_{k}": vm[k] for k in NET_METRICS},
            "val_nane_overall": vm["nane_overall"],
            "epoch_time_s": time.time() - iter_state["t_last"],
        })
        iter_state["t_last"] = time.time()

        improved = False
        for key, fn in SELECTORS.items():
            sc = fn(vm)
            if _improved(sc, best_by[key]["val"]):
                best_by[key] = {"val": sc, "epoch": frac}
                torch.save({"model": model.state_dict(),
                            "epoch": frac,
                            "select_metric": key, "select_score": sc,
                            "val_nmae_overall": vm["nmae_overall"],
                            "val_nane_overall": vm["nane_overall"],
                            "val_total_mae": vm["total_mae"],
                            "log_phi": _log_phi_value(),
                            "args": vars(args)},
                           data_dir / f"model_best_{key}.pt")
                if key == STOP_SELECTOR:
                    improved = True
        stop_no_improve = 0 if improved else stop_no_improve + 1
        print(f"  [iter {step_i:5d}/{n_train_batches} | epoch {frac:.3f}] "
              f"val nMAE={vm['nmae_overall']:.4f} "
              f"nANE={vm['nane_overall']:.4f} "
              f"logmse={vm['up_log_mse'] + vm['dn_log_mse']:.4f} "
              f"MAE(t)={vm['total_mae']:.2f}  "
              f"best {STOP_SELECTOR}@{best_by[STOP_SELECTOR]['epoch']:.3f}  "
              f"stop_no_imp={stop_no_improve}/{args.early_stop_patience}",
              flush=True)

        if args.early_stop_patience > 0 and stop_no_improve >= args.early_stop_patience \
                and frac < args.early_stop_min_epochs:
            print(f"  patience reached at epoch {frac:.3f} but below the "
                  f"--early-stop-min-epochs floor ({args.early_stop_min_epochs:g}); "
                  "continuing", flush=True)
        if args.early_stop_patience > 0 and stop_no_improve >= args.early_stop_patience \
                and frac >= args.early_stop_min_epochs:
            print(f"Early stopping mid-epoch at iter {step_i} (epoch {frac:.3f}): "
                  f"no val {STOP_SELECTOR} improvement for "
                  f"{args.early_stop_patience} evals "
                  f"(best @epoch {best_by[STOP_SELECTOR]['epoch']:.3f}).")
            iter_state["stop"] = True
            return True
        return False

    for epoch in range(start_epoch, args.epochs):
        epoch_t0 = time.time()
        _cb = (functools.partial(_mid_epoch_eval, _epoch_ref=epoch)
               if args.eval_every_iters > 0 else None)
        # Tile phase for this epoch. Fixed boundaries would cut the same
        # events every epoch and teach the model that those particular fish
        # straddle a cut; jittering makes the expected supervision uniform in
        # phase while any single epoch is still a clean partition.
        phase_s = 0.0
        if args.window_phase_jitter and args.count_window_seconds > 0:
            phase_s = float(np.random.RandomState(
                args.seed * 100_003 + epoch).uniform(0, args.count_window_seconds))
        (train_loss, train_log_loss, train_mv, train_tv, train_frame,
         train_net, train_flow_frame, train_interval, train_kings,
         train_nb_phi, train_spt) = _train_one_epoch(
            model, train_loader, opt, device, train_stem_to_rec, args,
            bucket_weight_per_stem=bucket_weight_per_stem,
            mix_weights=mix_weights, use_features=use_features,
            phase_s=phase_s, on_step=_cb, log_phi=log_phi)

        val_rows, val_m = _eval(model, val_ds, val_records, device,
                                args.target_fps,
                                batch_size=args.batch_size,
                                num_workers=args.num_workers,
                                label_source=val_label_source,
                                peak_threshold=args.peak_threshold,
                                peak_threshold_mode=args.peak_threshold_mode,
                                net_rel_floor=args.net_rel_floor)
        _write_csv(data_dir / f"val_predictions_epoch{epoch:03d}.csv", val_rows)

        # Scheduler + early-stop gate on log-space MSE (matches the training
        # objective; robust to a few outlier clips flipping the linear value
        # between epochs). Under the net_rel loss forms the gate is the val
        # net_rel_mean instead (_gate_selector) — the same training-aligned
        # principle.
        val_log_loss = val_m["up_log_mse"] + val_m["dn_log_mse"]
        val_linear_loss = val_m["up_mse"] + val_m["dn_mse"]
        gate_value = (val_log_loss if gate_selector == GATE_SELECTOR
                      else SELECTORS[gate_selector](val_m))
        # Val equivalent of the *count part* of the training optimizer loss.
        # Excludes the mv/tv regularizers (not computed on val). Uses the same
        # mix weights as training, and the per-clip mean-over-directions
        # convention (the 0.5 accounts for `.mean(dim=1)` in
        # directional_count_loss vs. our summed val stats).
        if mix_weights is not None:
            a_w, b_w = mix_weights
        else:
            a_w, b_w = (0.0, 1.0) if args.loss_scale == "log" else (1.0, 0.0)
        val_optimizer_count = 0.5 * (a_w * val_linear_loss + b_w * val_log_loss)
        # ... and its --loss-form counterpart: the net forms swap the count
        # part for (or add) the weighted relative net / total means.
        nw = args.net_loss_weight
        if args.loss_form == "net_rel":
            val_optimizer_count = nw * val_m["net_rel_mean"]
        elif args.loss_form == "net_rel+tot":
            val_optimizer_count = nw * (val_m["net_rel_mean"]
                                        + val_m["tot_rel_mean"])
        elif args.loss_form == "count+net_rel":
            val_optimizer_count = val_optimizer_count + nw * val_m["net_rel_mean"]

        # Scored every --test-every-n-epochs epochs; see that flag's help for
        # why. The final eval after the loop always runs in full.
        test_m = None
        if test_ds is not None and (epoch % args.test_every_n_epochs == 0
                                    or epoch == args.epochs - 1):
            test_rows, test_m = _eval(model, test_ds, test_records, device,
                                      args.target_fps,
                                      batch_size=args.batch_size,
                                      num_workers=args.num_workers,
                                      label_source=test_label_source,
                                      peak_threshold=args.peak_threshold,
                                      peak_threshold_mode=args.peak_threshold_mode,
                                      net_rel_floor=args.net_rel_floor)
            _write_csv(data_dir / f"test_predictions_epoch{epoch:03d}.csv",
                       test_rows)

        # Read BEFORE sched.step: the logged `lr` is the one this epoch trained
        # at, not the reduced value the next epoch will use. Sampling after the
        # step shifts the whole column one epoch on every plateau reduction.
        lr_now = opt.param_groups[0]["lr"]
        sched.step(gate_value)

        hist_row = {
            # With --eval-every-iters the mid-epoch rows use FRACTIONAL epoch
            # coordinates (epoch + step/n, so up to ~epoch+1); the epoch-end
            # row must sit at the boundary epoch+1, or it plots BEHIND its own
            # epoch's rows (an integer 0 after 0.9998 — the unsorted-curve
            # artifact in every earlier-round 12k history). Epoch-cadence runs keep
            # the historical integer convention.
            "epoch": float(epoch + 1) if args.eval_every_iters > 0 else epoch,
            "lr": lr_now,
            "train_loss_total": train_loss,
            "train_log_loss": train_log_loss,
            "train_mv": train_mv,
            "train_tv": train_tv,
            "train_frame": train_frame,
            "train_net": train_net,
            "train_flow_frame": train_flow_frame,
            "train_interval": train_interval,
            "train_kings": train_kings,
            "train_nb_phi": train_nb_phi,        # None -> blank cell when off
            "train_spt": train_spt,
            **{f"val_{k}": val_m[k] for k in (*LINEAR_METRICS, *LOG_METRICS)},
            "val_log_loss_sum": val_log_loss,
            "val_linear_loss_sum": val_linear_loss,
            "val_optimizer_count": val_optimizer_count,
            "val_nmae_overall": val_m["nmae_overall"],
            **{f"val_{k}": val_m[k] for k in NET_METRICS},
            "val_nane_overall": val_m["nane_overall"],
            "epoch_time_s": time.time() - epoch_t0,
        }
        if test_m is not None:
            hist_row.update({f"test_{k}": test_m[k] for k in LINEAR_METRICS})
            hist_row["test_log_loss_sum"] = (test_m["up_log_mse"]
                                             + test_m["dn_log_mse"])
            hist_row["test_nmae_overall"] = test_m["nmae_overall"]
            hist_row.update({f"test_{k}": test_m[k] for k in NET_METRICS})
            hist_row["test_nane_overall"] = test_m["nane_overall"]
        history.append(hist_row)
        history_writer.writerow(hist_row)

        torch.save({
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "epoch": epoch,
            "val_log_loss": val_log_loss,
            "val_linear_loss": val_linear_loss,
            "log_phi": _log_phi_value(),
            "args": vars(args),
        }, data_dir / "model_last.pt")

        # One best checkpoint per selection approach: model_best_<key>.pt holds
        # the epoch minimizing that approach's val metric. See SELECTORS.
        for key, fn in SELECTORS.items():
            score = fn(val_m)
            if _improved(score, best_by[key]["val"]):
                best_by[key] = {"val": score, "epoch": epoch}
                torch.save({
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "select_metric": key,
                    "select_score": score,
                    "val_log_loss": val_log_loss,
                    "val_linear_loss": val_linear_loss,
                    "val_nmae_overall": val_m["nmae_overall"],
                    "val_nane_overall": val_m["nane_overall"],
                    "val_total_mae": val_m["total_mae"],
                    "log_phi": _log_phi_value(),
                    "args": vars(args),
                }, data_dir / f"model_best_{key}.pt")

        # Scheduler / early-stop gate tracks gate_selector, not SELECT_METRIC.
        best_val = best_by[gate_selector]["val"]
        best_epoch = best_by[gate_selector]["epoch"]
        epochs_no_improve = 0 if best_epoch == epoch else epochs_no_improve + 1
        stop_no_improve = (0 if best_by[STOP_SELECTOR]["epoch"] == epoch
                           else stop_no_improve + 1)

        reg_str = (f"  mv={train_mv:.4f}  tv={train_tv:.4f}" if use_features
                   else "")
        if v2_mode and args.v2_loss in ("interval", "gaussian"):
            reg_str += f"  iv={train_interval:.4f}"
        if args.prefix_kings == "floor":
            reg_str += f"  kings={train_kings:.4f}"
        if train_nb_phi is not None:
            reg_str += f"  nb_phi={train_nb_phi:.3f}"
        if args.spt_sup:
            reg_str += f"  spt={train_spt:.4f}"
        test_str = ""
        if test_m is not None:
            test_str = (
                f"  || TEST MAE(u/d/t)={test_m['up_mae']:.2f}/"
                f"{test_m['dn_mae']:.2f}/{test_m['total_mae']:.2f}  "
                f"RMSE(u/d/t)={test_m['up_rmse']:.2f}/{test_m['dn_rmse']:.2f}/"
                f"{test_m['total_rmse']:.2f}  "
                f"WRAE%(u/d/t)={test_m['up_wrae']:.1f}/{test_m['dn_wrae']:.1f}/"
                f"{test_m['total_wrae']:.1f}  "
                f"nMAE={test_m['nmae_overall']:.3f}  "
                f"nANE={test_m['nane_overall']:.3f} ||")
        # val_log_loss is a SUM over directions; train_log_loss is a MEAN.
        # Print val's half for direct comparison (matches the plot).
        print(f"epoch {epoch:3d}  train={train_loss:.5f}  "
              f"tr_log={train_log_loss:.4f}  va_log={(val_log_loss / 2.0):.4f}"
              f"{reg_str}  "
              f"val_up_mse={val_m['up_mse']:.3f}  val_dn_mse={val_m['dn_mse']:.3f}  "
              f"MAE(u/d/t)={val_m['up_mae']:.2f}/{val_m['dn_mae']:.2f}/{val_m['total_mae']:.2f}  "
              f"RMSE(u/d/t)={val_m['up_rmse']:.2f}/{val_m['dn_rmse']:.2f}/{val_m['total_rmse']:.2f}  "
              f"WRAE%(u/d/t)={val_m['up_wrae']:.1f}/{val_m['dn_wrae']:.1f}/{val_m['total_wrae']:.1f}  "
              f"nMAE={val_m['nmae_overall']:.3f}  "
              f"nANE={val_m['nane_overall']:.3f}  "
              f"lr={lr_now:.2e}  best@{best_epoch}={best_val:.4f}  "
              f"no_imp={epochs_no_improve}"
              f"{'' if STOP_SELECTOR == gate_selector else f'  stop_no_imp[{STOP_SELECTOR}]={stop_no_improve}'}"
              f"  t={time.time() - t_start:.0f}s{test_str}",
              flush=True)

        if iter_state["stop"]:
            # --eval-every-iters already decided, printed its reason, and saved
            # the selected checkpoints. Leave without re-testing the epoch gate.
            break
        if args.early_stop_patience > 0 and \
                stop_no_improve >= args.early_stop_patience and \
                (epoch + 1) < args.early_stop_min_epochs:
            print(f"  patience reached at epoch {epoch} but below the "
                  f"--early-stop-min-epochs floor ({args.early_stop_min_epochs:g}); "
                  "continuing", flush=True)
        if args.early_stop_patience > 0 and \
                stop_no_improve >= args.early_stop_patience and \
                (epoch + 1) >= args.early_stop_min_epochs:
            print(f"Early stopping at epoch {epoch}: no val {STOP_SELECTOR} "
                  f"improvement for {args.early_stop_patience} epochs "
                  f"(best {STOP_SELECTOR} @ep{best_by[STOP_SELECTOR]['epoch']}).")
            break

    history_fh.close()
    total_time = time.time() - t_start

    # Reload the SELECT_METRIC best checkpoint (nMAE by default) for the final
    # reported metrics and per-clip plots. The other selectors' checkpoints sit
    # alongside it in data_dir for evaluating those approaches.
    # weights_only=False because the checkpoint also carries argparse args
    # (with PosixPath fields) — we trust our own file.
    print(f"Final metrics from model_best_{SELECT_METRIC}.pt "
          f"(epoch {best_by[SELECT_METRIC]['epoch']}, val "
          f"{SELECT_METRIC}={best_by[SELECT_METRIC]['val']:.4f})")
    ckpt = torch.load(data_dir / f"model_best_{SELECT_METRIC}.pt",
                      map_location=device, weights_only=False)
    model.load_state_dict(adapt_state_dict(ckpt["model"]))
    if log_phi is not None and ckpt.get("log_phi") is not None:
        # so nb_dispersion_final is the phi of the SELECTED checkpoint, not the
        # last epoch's
        with torch.no_grad():
            log_phi.fill_(float(ckpt["log_phi"]))

    # The signed-flow panel is drawn whenever the run predicts flow or trains
    # on a net objective — the 2-channel count runs keep the 2-panel figure.
    flow_panel = (args.output_mode == "flow" or args.loss_form != "count")
    val_plots_dir = run_dir / "val_predictions"
    val_plots_dir.mkdir(exist_ok=True)
    final_rows, final_m = _eval(model, val_ds, val_records, device,
                                args.target_fps,
                                plots_dir=val_plots_dir,
                                batch_size=args.batch_size,
                                num_workers=args.num_workers,
                                label_source=val_label_source,
                                peak_threshold=args.peak_threshold,
                                peak_threshold_mode=args.peak_threshold_mode,
                                flow_panel=flow_panel,
                                net_rel_floor=args.net_rel_floor)
    per_cam = _per_camera(final_rows, net_rel_floor=args.net_rel_floor)
    _write_csv(run_dir / "val_predictions_final.csv", final_rows)

    final_test_m = None
    if test_ds is not None:
        test_plots_dir = run_dir / "test_predictions"
        test_plots_dir.mkdir(exist_ok=True)
        final_test_rows, final_test_m = _eval(
            model, test_ds, test_records, device, args.target_fps,
            plots_dir=test_plots_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            label_source=test_label_source,
            peak_threshold=args.peak_threshold,
            peak_threshold_mode=args.peak_threshold_mode,
            flow_panel=flow_panel,
            net_rel_floor=args.net_rel_floor)
        _write_csv(run_dir / "test_predictions_final.csv", final_test_rows)
        test_per_cam = _per_camera(final_test_rows,
                                   net_rel_floor=args.net_rel_floor)
        plot_per_camera_errors(final_test_rows, test_plots_dir)

    # v2: fit the deployment band on the never-touched cal bucket. The scale
    # shift comes from val (part of the model); q-hat from cal alone; coverage
    # and width are reported on test. Point metrics stay untouched — see
    # math/conformal.pdf and latex/splits/splits.pdf §2.
    conformal = None
    if cal_ds is not None:
        cal_rows, _cal_m = _eval(model, cal_ds, cal_records, device,
                                 args.target_fps,
                                 batch_size=args.batch_size,
                                 num_workers=args.num_workers,
                                 label_source="cve",
                                 peak_threshold=args.peak_threshold,
                                 peak_threshold_mode=args.peak_threshold_mode,
                                 net_rel_floor=args.net_rel_floor)
        _write_csv(run_dir / "cal_predictions_final.csv", cal_rows)
        conformal = _fit_conformal(
            final_rows, cal_rows,
            final_test_rows if test_ds is not None else [],
            alpha=args.conformal_alpha)

    train_loss_curve = _col(history, "train_loss_total")
    train_log_curve = _col(history, "train_log_loss")
    metrics = {
        "split": str(args.split),
        "seed": args.seed,
        "n_train": len(train_stems),
        "n_val": len(val_stems),
        "camera_agnostic": bool(args.camera_agnostic),
        "geometry_agnostic": bool(args.geometry_agnostic),
        "label_source": args.label_source,
        "fcap_point": args.fcap_point,
        "test_label_source": test_label_source,
        # The ratio_* confidence stats below are only comparable across runs
        # that share these two — 'absolute' zeroes them in sparse regimes.
        "peak_threshold": args.peak_threshold,
        "peak_threshold_mode": args.peak_threshold_mode,
        "deterministic": args.deterministic,
        "epochs_run": len(history),
        # best_epoch is the LR-scheduler gate's epoch (log-MSE, or
        # net_rel_mean under the net_rel loss forms). The reported final
        # metrics come from selected_epoch below.
        "best_epoch": best_epoch,
        "gate_selector": gate_selector,
        # Epoch each selection approach picked + its saved checkpoint. The final
        # reported val/test metrics come from primary_selector's checkpoint.
        "primary_selector": SELECT_METRIC,
        "selected_epoch": best_by[SELECT_METRIC]["epoch"],
        "selection": {
            k: {"epoch": best_by[k]["epoch"],
                "val_score": best_by[k]["val"],
                "checkpoint": f"data/model_best_{k}.pt"}
            for k in SELECTORS
        },
        "fusion_type": args.fusion_type,
        "head_type": args.head_type,
        "output_mode": args.output_mode,
        "fusion_layer_norm": not args.fusion_no_layernorm,
        "head_skip": args.head_skip,
        "loss_type": "count",
        "loss_form": args.loss_form,
        "net_loss_weight": args.net_loss_weight,
        "net_rel_floor": args.net_rel_floor,
        "flow_frame_weight": args.flow_frame_weight,
        "flow_span_s": args.flow_span_s,
        "loss_scale": args.loss_scale,
        "linear_log_mix": args.linear_log_mix,
        "output_bias_init": args.output_bias_init,
        # NB clip likelihood (phi_final is None under mse)
        "clip_likelihood": args.clip_likelihood,
        "nb_dispersion_init": float(args.nb_dispersion_init),
        "nb_dispersion_final": (float(log_phi.exp().clamp(0.05, 1e4).item())
                                if log_phi is not None else None),
        "nb_grid_max": int(args.nb_grid_max),
        "mv_consistency_weight": args.mv_consistency_weight,
        "mv_variant": args.mv_variant,
        "aug_multiplier": args.aug_multiplier,
        "aug_mode": args.aug_mode,
        "aug_donor_tolerance_px": args.aug_donor_tolerance_px,
        "aug_mot_root": str(args.aug_mot_root) if args.aug_mot_root else None,
        "truth": args.truth,
        "sigma_s_nocap": args.sigma_s_nocap,
        "aux_root": str(args.aux_root) if args.aux_root else None,
        "aux_dim": aux_dim,
        "fused_aux_weight": args.fused_aux_weight,
        "idle_suppress_weight": args.idle_suppress_weight,
        "tv_weight": args.tv_weight,
        "frame_loss_weight": args.frame_loss_weight,
        "target_clamp_max": args.target_clamp_max,
        "flip_augment_prob": args.flip_augment_prob,
        "count_bucket_weight": bool(args.count_bucket_weight),
        # mass / density-matched sampling
        "sample_weight": args.sample_weight,
        "sample_weight_power": float(args.sample_weight_power),
        "sample_weight_ref": (str(args.sample_weight_ref)
                              if args.sample_weight_ref is not None else None),
        # count+xyt (spatiotemporal) supervision
        "spt_sup": bool(args.spt_sup),
        "spt_weight": float(args.spt_weight),
        "spt_sigma_m": float(args.spt_sigma_m),
        "scheduler_gate": GATE_LABELS[gate_selector],
        "early_stop_gate": STOP_SELECTOR,
        "early_stop_patience": args.early_stop_patience,
        "early_stop_min_epochs": args.early_stop_min_epochs,
        "lr_initial": args.lr,
        "lr_final": _col(history, "lr")[-1],
        "model_params": n_params,
        "backbone": args.backbone,
        "backbone_params_per_view": n_branch,
        "patch_h": args.patch_h, "patch_t": args.patch_t,
        "backbone_amp": args.backbone_amp,
        "backbone_weights": args.backbone_weights,
        "backbone_lr_mult": args.backbone_lr_mult,
        "device": device,
        "count_prefix_mask": bool(args.count_prefix_mask),
        "prefix_end": args.prefix_end,
        "count_prefix_margin_s": args.count_prefix_margin_s,
        # post-window king floors (--prefix-kings)
        "prefix_kings": args.prefix_kings,
        "prefix_kings_weight": args.prefix_kings_weight,
        "n_train_clips_with_post_kings": int(n_train_clips_with_post_kings),
        "n_post_kings": int(n_post_kings),
        "count_window_seconds": args.count_window_seconds,
        "window_mode": args.window_mode,
        "window_loss_mode": args.window_loss_mode,
        "window_loss_weight": args.window_loss_weight,
        "window_fish_weight": args.window_fish_weight,
        "window_phase_jitter": args.window_phase_jitter,
        "target_fps": args.target_fps,
        "train_loss_final": train_loss_curve[-1],
        "train_loss_min": min(train_loss_curve),
        "train_log_loss_final": train_log_curve[-1],
        "train_log_loss_min": min(train_log_curve),
        # Headline metrics
        **{f"val_{k}_final": final_m[k]
           for k in (*LINEAR_METRICS, *LOG_METRICS, "nmae_overall",
                     "nmne_overall", "nmane_overall",
                     "nmne_cfc26", "nmane_cfc26")},
        **{f"val_{k}_final": final_m[k]
           for k in (*NET_METRICS, "nane_overall")},
        "val_up_mse_min_epoch": float(min(_col(history, "val_up_mse"))),
        "val_dn_mse_min_epoch": float(min(_col(history, "val_dn_mse"))),
        "val_ratio_up_mean": float(np.mean([r["ratio_up"] for r in final_rows])),
        "val_ratio_up_median": float(np.median([r["ratio_up"] for r in final_rows])),
        "val_ratio_dn_mean": float(np.mean([r["ratio_dn"] for r in final_rows])),
        "val_ratio_dn_median": float(np.median([r["ratio_dn"] for r in final_rows])),
        "per_camera_final": per_cam,
        "train_time_s": total_time,
    }
    if final_test_m is not None:
        metrics.update({
            "n_test": len(test_stems),
            "test_split_source": test_source,
            "test_kymo_root": str(test_kymo_root),
            **{f"test_{k}_final": final_test_m[k]
               for k in (*LINEAR_METRICS, "nmae_overall",
                         "nmne_overall", "nmane_overall",
                     "nmne_cfc26", "nmane_cfc26")},
            **{f"test_{k}_final": final_test_m[k]
               for k in (*NET_METRICS, "nane_overall")},
            # Best *test* epoch is reported for diagnosis only — the selected
            # checkpoint is still the best-val one.
            "test_total_mae_min_epoch": float(np.nanmin(_col(history, "test_total_mae"))),
            "test_nmae_min_epoch": float(np.nanmin(_col(history, "test_nmae_overall"))),
            "per_camera_test_final": test_per_cam,
        })
    if v2_mode:
        metrics.update({
            "v2_mode": True,
            "v2_loss": args.v2_loss,
            "v2_direction": args.v2_direction,
            **({"direction_rho": DIRECTION_RHO}
               if args.v2_direction == "hybrid_neff" else {}),
            "n_cal": len(cal_records),
            "interval_weight": args.interval_weight,
            "band_bounds": args.band_bounds,
            "v2_gauss_coverage": args.v2_gauss_coverage,
            "v2_gauss_z": args.v2_gauss_z,
            "v2_gauss_sigma_floor": args.v2_gauss_sigma_floor,
            "v2_gauss_space": args.v2_gauss_space,
            "v2_gauss_centre": args.v2_gauss_centre,
            "v2_interval_additive": bool(args.v2_interval_additive),
        })
    if conformal is not None:
        metrics["conformal"] = conformal
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    _plot_training_curves(history, run_dir / "training_curves.png",
                          has_test=test_ds is not None,
                          test_source=test_source, n_test=len(test_records),
                          best_epoch=best_epoch)
    _plot_val_scatter(final_rows, final_m["nmae_overall"],
                      run_dir / "val_scatter.png",
                      nane=final_m["nane_overall"])
    plot_per_camera_errors(final_rows, val_plots_dir)
    corr_lin, corr_log = _plot_confidence(
        final_rows, run_dir / "val_confidence_analysis.png")

    ratios_up = [r["ratio_up"] for r in final_rows]
    print(f"\n=== Final metrics (from best val epoch, gated on {gate_selector}) ===")
    print(f"  best_epoch = {best_epoch}")
    print(f"  val_up_mse = {final_m['up_mse']:.4f}   val_up_mae = {final_m['up_mae']:.4f}")
    print(f"  val_dn_mse = {final_m['dn_mse']:.4f}   val_dn_mae = {final_m['dn_mae']:.4f}")
    print(f"  MAE  up/dn/total = {final_m['up_mae']:.3f} / {final_m['dn_mae']:.3f} / {final_m['total_mae']:.3f}")
    print(f"  RMSE up/dn/total = {final_m['up_rmse']:.3f} / {final_m['dn_rmse']:.3f} / {final_m['total_rmse']:.3f}")
    print(f"  WRAE up/dn/total = {final_m['up_wrae']:.2f}% / {final_m['dn_wrae']:.2f}% / {final_m['total_wrae']:.2f}%")
    print(f"  val_up_log_mse = {final_m['up_log_mse']:.4f}   val_up_log_mae = {final_m['up_log_mae']:.4f}")
    print(f"  val_dn_log_mse = {final_m['dn_log_mse']:.4f}   val_dn_log_mae = {final_m['dn_log_mae']:.4f}")
    print(f"  nMAE_overall = {final_m['nmae_overall']:.4f}   "
          f"nMNE = {final_m['nmne_overall']:+.4f}   "
          f"nMANE = {final_m['nmane_overall']:+.4f}   "
          f"CFC26 nMNE = {final_m['nmne_cfc26']:+.4f}  CFC26 nMANE = {final_m['nmane_cfc26']:+.4f}")
    print(_net_summary_line(final_m))
    print(f"  confidence (ratio_up): mean={float(np.mean(ratios_up)):.3f}  "
          f"median={float(np.median(ratios_up)):.3f}  "
          f"corr(ratio, |err|) linear={corr_lin:+.3f}  log={corr_log:+.3f}")
    if final_test_m is not None:
        print(f"\n=== Test ({test_source}, n={len(test_records)}) "
              f"@ best-val epoch {best_epoch} ===")
        print(f"  MAE  up/dn/total = {final_test_m['up_mae']:.3f} / "
              f"{final_test_m['dn_mae']:.3f} / {final_test_m['total_mae']:.3f}")
        print(f"  RMSE up/dn/total = {final_test_m['up_rmse']:.3f} / "
              f"{final_test_m['dn_rmse']:.3f} / {final_test_m['total_rmse']:.3f}")
        print(f"  WRAE up/dn/total = {final_test_m['up_wrae']:.2f}% / "
              f"{final_test_m['dn_wrae']:.2f}% / {final_test_m['total_wrae']:.2f}%")
        print(f"  nMAE_overall = {final_test_m['nmae_overall']:.4f}   "
              f"nMNE = {final_test_m['nmne_overall']:+.4f}   "
              f"nMANE = {final_test_m['nmane_overall']:+.4f}   "
          f"CFC26 nMNE = {final_test_m['nmne_cfc26']:+.4f}  CFC26 nMANE = {final_test_m['nmane_cfc26']:+.4f}")
        print(_net_summary_line(final_test_m))
    if conformal is not None:
        c = conformal
        cov = c.get("test_coverage")
        wid = c.get("test_median_width")
        print(f"\n=== Conformal band (cal n={c['n_cal']}, "
              f"alpha={c['alpha']:g}) ===")
        print(f"  scale delta (log1p, from val) = {c['scale_delta_log1p']:+.4f}")
        print(f"  q-hat = {c['qhat']:.4f}  (k = {c['k']} of n+1 = {c['n_cal'] + 1})")
        if cov is not None:
            print(f"  test coverage = {cov * 100:.1f}%  (target ≥ "
                  f"{(1 - c['alpha']) * 100:.0f}%)   median width = "
                  f"{wid:.1f} fish")
    print(f"  total train_time = {total_time:.0f}s")
    print(f"  output → {run_dir}")


if __name__ == "__main__":
    main()
