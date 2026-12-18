"""Shared counting-metric utilities.

Provides:
  - nMAE per clip and overall.
  - MAE/RMSE for up/dn/total counts.
  - WRAE (weighted relative absolute error, Eq. 9 of arXiv:2506.13067 /
    OMAN) so counting-eval numbers can be compared to VIC benchmarks.
  - Net-passage metrics (CFC26 Eq. 3/4 family): `net_error_stats` bundles
    net MAE/RMSE/bias, the floored per-clip relative net and total errors,
    and nANE overall / on downstream-bearing clips; `nane_per_clip` is the
    per-clip ratio. Used by the flow_estimator arms and
    scripts/net_count_eval.py.
  - `count_from_tracks`: wrap count.py's line-crossing logic as a callable
    (up, dn) tuple. Use for tracker-based counting pipelines.
  - `count_from_density`: turn a density-counter prediction into (up, dn)
    integer counts via Σ_all/fps (the metric the training loss optimizes).
  - `plot_per_camera_errors`: per-camera time-ordered error plots for a
    val set — writes one PNG per camera into a target directory.

Consumed by scripts/train_density_counter.py, scripts/eval_density_counter.py,
and any tracker-based eval that produces per-clip DataFrames of tracks.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
from typing import Iterable, Sequence

import numpy as np


def nmae_per_clip(pred_up: float, gt_up: float,
                  pred_dn: float, gt_dn: float) -> float:
    """nMAE for a single clip.

    Formula: (|pred_up − gt_up| + |pred_dn − gt_dn|) / (gt_up + gt_dn).

    Returns float('inf') for zero-fish ground truth clips (all-zero
    denominator). Overall nMAE aggregates numerator and denominator
    separately across clips, so those inf per-clip values don't propagate.
    """
    num = abs(pred_up - gt_up) + abs(pred_dn - gt_dn)
    den = gt_up + gt_dn
    return num / den if den > 0 else float("inf")


def mae_rmse(pred_ups: Sequence[float], gt_ups: Sequence[float],
             pred_dns: Sequence[float], gt_dns: Sequence[float]
             ) -> dict[str, float]:
    """Per-clip MAE and RMSE for up, dn, and total counts across a clip set.

    total per clip = up + dn — a clip with 1 upstream and 1 downstream fish
    contributes total=2. This matches the counting-paper convention where the
    "total count" metric ignores direction. The total error can be smaller
    than up_err + dn_err in absolute value (opposite-sign errors cancel).

    Returns keys: up_mae, dn_mae, total_mae, up_rmse, dn_rmse, total_rmse.
    """
    pu = np.asarray(pred_ups, dtype=float)
    gu = np.asarray(gt_ups, dtype=float)
    pd_ = np.asarray(pred_dns, dtype=float)
    gd = np.asarray(gt_dns, dtype=float)
    up_err = pu - gu
    dn_err = pd_ - gd
    total_err = (pu + pd_) - (gu + gd)
    return {
        "up_mae": float(np.mean(np.abs(up_err))),
        "dn_mae": float(np.mean(np.abs(dn_err))),
        "total_mae": float(np.mean(np.abs(total_err))),
        "up_rmse": float(np.sqrt(np.mean(up_err ** 2))),
        "dn_rmse": float(np.sqrt(np.mean(dn_err ** 2))),
        "total_rmse": float(np.sqrt(np.mean(total_err ** 2))),
    }


def wrae_overall(pred_ups: Sequence[float], gt_ups: Sequence[float],
                 pred_dns: Sequence[float], gt_dns: Sequence[float],
                 clip_lengths: Sequence[float] | None = None
                 ) -> dict[str, float]:
    """Weighted Relative Absolute Error across a set of clips.

    Implements Eq. 9 of "Video Individual Counting with Implicit One-to-Many
    Matching" (Zhu et al., arXiv:2506.13067) — the WRAE metric OMAN reports
    on the SenseCrowd/CroHD benchmarks:

        WRAE = Σᵢ  (Tᵢ / Σⱼ Tⱼ) · |Nᵢ − N̂ᵢ| / Nᵢ · 100 %

    Nᵢ = ground-truth count, N̂ᵢ = prediction, Tᵢ = clip length (weight).

    Returned as a percent (0–100+) to match Table 1/2 of the paper.

    We report three variants matching this repo's up/dn/total convention:
      - up_wrae, dn_wrae: direction-specific (Nᵢ = gt_up or gt_dn)
      - total_wrae:       Nᵢ = gt_up + gt_dn (the OMAN paper's variant)

    Zero-GT handling: Nᵢ = 0 makes the per-clip term undefined. Those clips
    are dropped from that variant's sum and from the Tᵢ-weight normalization
    (crowd-counting benchmarks never hit this — fish clips often do). If no
    clips survive for a variant, returns nan.

    clip_lengths: optional Tᵢ per clip (e.g. n_frames). Defaults to equal
    weight (all 1s), so WRAE collapses to the mean per-clip relative error.
    """
    pu = np.asarray(pred_ups, dtype=float)
    gu = np.asarray(gt_ups, dtype=float)
    pd_ = np.asarray(pred_dns, dtype=float)
    gd = np.asarray(gt_dns, dtype=float)
    T = (np.ones_like(pu) if clip_lengths is None
         else np.asarray(clip_lengths, dtype=float))

    def _wrae(pred: np.ndarray, gt: np.ndarray) -> float:
        m = gt > 0
        if not m.any():
            return float("nan")

        w = T[m] / T[m].sum()
        return float(np.sum(w * np.abs(pred[m] - gt[m]) / gt[m]) * 100.0)

    return {
        "up_wrae": _wrae(pu, gu),
        "dn_wrae": _wrae(pd_, gd),
        "total_wrae": _wrae(pu + pd_, gu + gd),
    }


def nmae_overall(pred_ups: Sequence[float], gt_ups: Sequence[float],
                 pred_dns: Sequence[float], gt_dns: Sequence[float]) -> float:
    """nMAE across a set of clips.

    Numerator is total absolute error (up+dn) summed over clips.
    Denominator is total ground-truth crossings (up+dn) summed over clips.
    Zero-fish clips contribute to the numerator (via any FP prediction)
    but not to the denominator — so false positives on zero-fish clips
    inflate the overall metric, which is the intended behavior.
    """
    pred_ups = np.asarray(pred_ups, dtype=float)
    gt_ups = np.asarray(gt_ups, dtype=float)
    pred_dns = np.asarray(pred_dns, dtype=float)
    gt_dns = np.asarray(gt_dns, dtype=float)
    num = float(np.sum(np.abs(pred_ups - gt_ups) + np.abs(pred_dns - gt_dns)))
    den = float(np.sum(gt_ups + gt_dns))
    return num / den if den > 0 else float("inf")


def _net_bias(pred_ups, gt_ups, pred_dns, gt_dns):
    """Per-clip net directional bias D_i of CFC26 Eq. 3, mapped left/right ->
    up/dn: D_i = (pred_up - gt_up) - (pred_dn - gt_dn) = predicted net
    movement minus true net movement."""
    pu, gu = np.asarray(pred_ups, float), np.asarray(gt_ups, float)
    pd_, gd = np.asarray(pred_dns, float), np.asarray(gt_dns, float)
    return (pu - gu) - (pd_ - gd), gu - gd


def nmne_overall(pred_ups: Sequence[float], gt_ups: Sequence[float],
                 pred_dns: Sequence[float], gt_dns: Sequence[float]) -> float:
    """nMNE in UP/DN orientation -- NOT CFC26-literal. CFC26.pdf orients
    counts by IMAGE left/right (right-to-left crossings = left counts), and
    on a mixed-bank test set that changes both sums; use
    `cfc26_net_metrics` for the paper's definition. Signed net error
    summed over clips, normalized by Σ(gt_up - gt_dn).

    Positive = systematic overestimation of net (upstream-dominant) passage,
    negative = underestimation. Opposite-direction errors can cancel, so a
    small |nMNE| does not imply accurate predictions — read next to nMANE
    and nMAE.
    """
    D, net = _net_bias(pred_ups, gt_ups, pred_dns, gt_dns)
    den = float(np.sum(net))
    return float(np.sum(D)) / den if den != 0 else float("inf")


def nmane_overall(pred_ups: Sequence[float], gt_ups: Sequence[float],
                  pred_dns: Sequence[float], gt_dns: Sequence[float]) -> float:
    """nMANE in UP/DN orientation -- NOT CFC26-literal (see nmne_overall;
    it differs through the sign(0)=+1 tie on zero-net clips). D_i signed
    relative to each clip's TRUE net
    direction (sign(x) = +1 for x >= 0, -1 otherwise), normalized by
    Σ|gt_up - gt_dn|.

    Negative = systematic undercounting in the dominant direction of fish
    movement — the most practically consequential failure mode for passage
    estimates.
    """
    D, net = _net_bias(pred_ups, gt_ups, pred_dns, gt_dns)
    sign = np.where(net >= 0, 1.0, -1.0)
    den = float(np.sum(np.abs(net)))
    return float(np.sum(sign * D)) / den if den > 0 else float("inf")


# Upstream IMAGE direction per LAD Kenai camera, from the annotations CSV
# `upstream_direction` column (per-camera majority of non-blank values,
# verified 2026-09-14: 43 blank/minority rows exist, none in any v2
# cal/val/test bucket). CFC26.pdf counts right-to-left crossings as LEFT
# counts whichever way is upstream, so this decides each clip's
# (z_left, z_right) orientation.
KENAI_UPSTREAM_IS_LEFT = {"Channel": False, "LeftFar": False, "LeftNear": False,
                          "RightFar": True, "RightNear": True}


def camera_upstream_is_left(csv_path) -> dict[str, bool]:
    """camera -> True when upstream is image-LEFT, as the per-camera majority
    of non-blank `upstream_direction` in the annotations CSV."""
    import csv as _csv
    from collections import Counter as _Counter, defaultdict as _defaultdict
    _csv.field_size_limit(10**8)
    votes = _defaultdict(_Counter)
    with open(csv_path) as fh:
        for row in _csv.DictReader(fh):
            v = (row.get("upstream_direction") or "").strip().lower()
            if v in ("left", "right"):
                votes[row.get("camera")][v] += 1
    return {c: cnt.most_common(1)[0][0] == "left" for c, cnt in votes.items()}


def cfc26_left_right(ups, dns, upstream_is_left):
    """Per-clip up/dn counts -> CFC26 image-coordinate (left, right) counts."""
    u, d = np.asarray(ups, float), np.asarray(dns, float)
    left = np.asarray(upstream_is_left, bool)
    return np.where(left, u, d), np.where(left, d, u)


def cfc26_nmne_nmane(z_left, z_right, zhat_left, zhat_right) -> tuple[float, float]:
    """nMNE and nMANE exactly as CFC26.pdf Eq. 3-4, in its own terms:

        D_i   = (ẑ_left - z_left) - (ẑ_right - z_right)
        nMNE  = Σ D_i / Σ (z_left - z_right)
        nMANE = Σ sign(z_left - z_right) · D_i / Σ |z_left - z_right|,
                sign(x) = +1 if x >= 0, -1 otherwise.

    Positive nMNE = net movement overestimated; negative nMANE = undercounting
    the dominant direction. inf for a zero denominator.
    """
    zl, zr = np.asarray(z_left, float), np.asarray(z_right, float)
    hl, hr = np.asarray(zhat_left, float), np.asarray(zhat_right, float)
    D = (hl - zl) - (hr - zr)
    net = zl - zr
    den_net, den_abs = float(np.sum(net)), float(np.sum(np.abs(net)))
    nmne = float(np.sum(D)) / den_net if den_net != 0 else float("inf")
    sign = np.where(net >= 0, 1.0, -1.0)
    nmane = float(np.sum(sign * D)) / den_abs if den_abs > 0 else float("inf")
    return nmne, nmane


def cfc26_net_metrics(pred_ups, gt_ups, pred_dns, gt_dns, cameras,
                      upstream_is_left=None) -> dict[str, float]:
    """CFC26-literal nMNE / nMANE for up/dn predictions: orient every clip by
    its camera's upstream image direction, then apply Eq. 3-4. A camera
    missing from the map yields nan for both, never a silently mis-oriented
    number."""
    orient = KENAI_UPSTREAM_IS_LEFT if upstream_is_left is None else upstream_is_left
    cams = list(cameras)
    if any(c not in orient for c in cams):
        return {"nmne_cfc26": float("nan"), "nmane_cfc26": float("nan")}
    left = [orient[c] for c in cams]
    zl, zr = cfc26_left_right(gt_ups, gt_dns, left)
    hl, hr = cfc26_left_right(pred_ups, pred_dns, left)
    nmne, nmane = cfc26_nmne_nmane(zl, zr, hl, hr)
    return {"nmne_cfc26": nmne, "nmane_cfc26": nmane}


def nmne_upstream(pred_ups, gt_ups, pred_dns, gt_dns) -> float:
    """nMNE with every clip oriented by UPSTREAM rather than image left/right:

        nMNE_up = Σ_i [(ŷ_up - ŷ_dn) - (y_up - y_dn)] / Σ_i (y_up - y_dn)

    Same numerator/denominator structure as CFC26 Eq. 3, but the orientation is the
    river's, so the banks' nets ADD instead of cancelling: on the CFC26 Kenai test the
    image-oriented pooled denominator is +28 fish against 924 here, and on the 2021 v3
    test an upstream over-count on both banks shows up instead of cancelling in image
    coordinates (counter: -0.42 image-pooled, +1.46 here). It equals the CFC26 per-camera
    nMNE aggregated with each camera's |net| as weight whenever every camera's dominant
    direction is upstream. Not CFC26-literal: quote it as "nMNE (upstream)". inf for a
    zero denominator; positive = net upstream passage overestimated."""
    pu, gu = np.asarray(pred_ups, float), np.asarray(gt_ups, float)
    pd_, gd = np.asarray(pred_dns, float), np.asarray(gt_dns, float)
    den = float(np.sum(gu - gd))
    return float(np.sum((pu - pd_) - (gu - gd))) / den if den != 0 else float("inf")


def nmane_upstream(pred_ups, gt_ups, pred_dns, gt_dns) -> float:
    """nMANE oriented by the RIVER per camera (net = up - dn), the name the v3 figures use beside
    nmne_upstream; the same quantity as nmane_overall. User's call 2026-10-08: nMANE is never
    image left/right. Pass group SUMS of up/dn to score at a group scale (day, month, ...), where
    image orientation made the two banks' nets cancel in the denominator."""
    return nmane_overall(pred_ups, gt_ups, pred_dns, gt_dns)


def nane_per_clip(pred_up: float, gt_up: float,
                  pred_dn: float, gt_dn: float) -> float:
    """nANE for a single clip: |D| / |net| with D = (pred_up - pred_dn) -
    (gt_up - gt_dn) and net = gt_up - gt_dn.

    Returns float('inf') for zero-net clips (equal up and down, or no fish).
    Overall nANE aggregates numerator and denominator separately across
    clips (`net_error_stats`), so those inf per-clip values don't propagate.
    """
    D = (pred_up - pred_dn) - (gt_up - gt_dn)
    net = gt_up - gt_dn
    return abs(D) / abs(net) if net != 0 else float("inf")


def net_error_stats(pred_ups: Sequence[float], gt_ups: Sequence[float],
                    pred_dns: Sequence[float], gt_dns: Sequence[float],
                    rel_floor: float = 1.0) -> dict[str, float]:
    """Net-passage error bundle across a clip set (CFC26 Eq. 3/4 family).

    D_i = (pred_up - pred_dn) - (gt_up - gt_dn) per clip (`_net_bias`),
    net_i = gt_up - gt_dn, tot_i = gt_up + gt_dn.

    Returns keys:
      net_mae       mean |D_i|
      net_rmse      sqrt(mean D_i^2)
      net_bias      mean D_i (signed; + = net passage overestimated)
      net_rel_mean  mean |D_i| / max(|net_i|, rel_floor) — the flow_estimator
                    training objective (`net_flow_loss`) read as a metric.
                    Per-clip weight is 1/max(|net|, rel_floor), so 1-fish
                    clips dominate it; on zero-net clips it is plain L1.
      tot_rel_mean  mean |(pu+pd) - tot_i| / max(tot_i, rel_floor) — the
                    `total_count_rel_loss` companion (pins up/dn under a
                    net-only objective).
      nane_overall  sum|D_i| / sum|net_i| — the |·| companion of CFC26 Eq. 4
                    nMNE (baselines/box_pipeline/cfc26_eval_count.py nANE; the paper itself does not
                    define it), the reported "net count error". A ratio of
                    sums (no floor): unlike
                    nMNE / nMANE it cannot cancel across clips. inf when
                    sum|net| == 0.
      nane_dnclips  the same ratio restricted to clips with gt_dn > 0 — the
                    direction-sensitive companion. Downstream fish are ~4%
                    of CVe events, so a direction-blind model that reports
                    total as net (D_i = 2 gt_dn_i) already scores
                    nane_overall ~0.06 on the earlier CVe split val (0.08 train /
                    0.09 test); only this key shows whether the sign was
                    learned. nan when
                    no clip has gt_dn > 0, inf when those clips have
                    sum|net| == 0.
    """
    pu = np.asarray(pred_ups, dtype=float)
    gu = np.asarray(gt_ups, dtype=float)
    pd_ = np.asarray(pred_dns, dtype=float)
    gd = np.asarray(gt_dns, dtype=float)
    D, net = _net_bias(pu, gu, pd_, gd)
    abs_D = np.abs(D)
    abs_net = np.abs(net)
    tot = gu + gd
    tot_err = np.abs((pu + pd_) - tot)

    def _nane(m: np.ndarray) -> float:
        if not m.any():
            return float("nan")
        den = float(np.sum(abs_net[m]))
        return float(np.sum(abs_D[m])) / den if den > 0 else float("inf")

    return {
        "net_mae": float(np.mean(abs_D)),
        "net_rmse": float(np.sqrt(np.mean(D ** 2))),
        "net_bias": float(np.mean(D)),
        "net_rel_mean": float(np.mean(abs_D / np.maximum(abs_net, rel_floor))),
        "tot_rel_mean": float(np.mean(tot_err / np.maximum(tot, rel_floor))),
        "nane_overall": _nane(np.ones_like(abs_D, dtype=bool)),
        "nane_dnclips": _nane(gd > 0),
    }


def count_from_tracks(df, line: float = 0.5,
                      upstream: str = "left") -> tuple[int, int]:
    """Line-crossing count from a tracker output DataFrame.

    Mirrors count.py's line-crossing logic. Each track is one crossing
    based on the sign flip of x_center around `line`.

    Returns (upstream_count, downstream_count). `upstream` names which
    direction of crossing ('left' or 'right') corresponds to upstream
    for the camera under evaluation.

    df must have columns: frame, id, x_center. Other count.py columns
    (y_center, width, height) are not required by this helper.
    """
    if df is None or len(df) == 0:
        return 0, 0
    left = right = 0
    for _, tdf in df.sort_values("frame").groupby("id"):
        xs = tdf["x_center"].values
        first_x, last_x = xs[0], xs[-1]
        if last_x <= line < first_x:
            left += 1
        elif last_x >= line > first_x:
            right += 1
    if upstream == "left":
        return left, right
    return right, left


def count_from_density(pred_up_density: np.ndarray,
                       pred_dn_density: np.ndarray,
                       fps: float) -> tuple[float, float]:
    """Turn a density-counter prediction into scalar (up, dn) counts.

    pred_*_density: 1-D array of per-timestep density values (post-sigmoid)
    fps: effective fps of the density curve.

    Returns floats — the model's counts aren't naturally integers because
    density integrates continuously.
    """
    return float(pred_up_density.sum() / fps), float(pred_dn_density.sum() / fps)


_DATE_RE = re.compile(r"_(\d{4}-\d{2}-\d{2})_")
_DATETIME_RE = re.compile(r"_(\d{4}-\d{2}-\d{2})_(\d{2})(\d{2})(\d{2})")


def _clip_datetime(stem: str) -> datetime:
    """Extract a datetime from a clip stem like LN_2021-08-05_160004."""
    m = _DATETIME_RE.search(stem)
    if m:
        d, hh, mm, ss = m.groups()
        return datetime.fromisoformat(f"{d}T{hh}:{mm}:{ss}")
    m = _DATE_RE.search(stem)
    if m:
        return datetime.fromisoformat(m.group(1))
    return datetime(1970, 1, 1)


def plot_per_camera_errors(rows: Iterable[dict], out_dir: Path,
                           title_suffix: str = "") -> dict[str, Path]:
    """One plot per camera. Each clip is one column on the x-axis
    (time-ordered by clip start). Shows signed errors — pred minus truth
    — for upstream (red) and downstream (blue).

    rows must carry keys: stem, camera, true_up, true_dn, pred_up, pred_dn.
    Returns {camera: png_path} for the files written.
    """
    import matplotlib.pyplot as plt
    from collections import defaultdict

    out_dir.mkdir(parents=True, exist_ok=True)
    per_cam: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        per_cam[r["camera"]].append(r)

    written: dict[str, Path] = {}
    for cam, clips in per_cam.items():
        clips = sorted(clips, key=lambda c: _clip_datetime(c["stem"]))
        n = len(clips)
        x = np.arange(n)
        err_up = np.array([c["pred_up"] - c["true_up"] for c in clips])
        err_dn = np.array([c["pred_dn"] - c["true_dn"] for c in clips])
        gt_up = np.array([c["true_up"] for c in clips])
        gt_dn = np.array([c["true_dn"] for c in clips])
        # Per-camera nMAE for the subtitle
        cam_nmae = nmae_overall(err_up + gt_up, gt_up, err_dn + gt_dn, gt_dn)

        fig, ax = plt.subplots(figsize=(max(9, 0.14 * n + 3), 4.5))
        w = 0.4
        ax.bar(x - w/2, err_up, width=w, color="#d62728",
               label="upstream (pred − true)", edgecolor="black", linewidth=0.3)
        ax.bar(x + w/2, err_dn, width=w, color="#1f77b4",
               label="downstream (pred − true)", edgecolor="black", linewidth=0.3)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(x[::max(1, n // 20)])
        ax.set_xticklabels(
            [clips[i]["stem"].split("_", 1)[1][:10] for i in x[::max(1, n // 20)]],
            rotation=45, ha="right", fontsize=7,
        )
        ax.set_xlabel("clip (time-ordered by date)")
        ax.set_ylabel("signed error (pred − true)")
        ax.set_title(f"{cam} — per-clip errors  (n={n}, "
                     f"nMAE={cam_nmae:.3f}){title_suffix}",
                     fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        p = out_dir / f"_camera_errors_{cam}.png"
        plt.savefig(p, dpi=120)
        plt.close(fig)
        written[cam] = p
    return written
