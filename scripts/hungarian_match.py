"""Hungarian one-to-one matching between two crossing-event timelines.

The unit being matched is a single fish-crossing event keyed by
(t_seconds_from_clip_start, direction). Two events match if they share a
direction and their times differ by at most `tolerance_s`. We use the
Hungarian algorithm (scipy.optimize.linear_sum_assignment) to find the
minimum-cost assignment under those constraints.

The Hungarian step is direction-aware: events with different directions get
a +infinity cost so they cannot be matched. The cost is |Δt| in seconds.
After assignment we drop any pair whose |Δt| exceeds the tolerance — those
are not real matches even if the algorithm assigned them faute de mieux.

Outputs from `match_events`:
  TP    list of (idx_a, idx_b, delta_t)         matched pairs within tolerance
  FP    list of idx_a   (events in A not matched to a real B event)
  FN    list of idx_b   (events in B not matched to a real A event)

Convention: A = "predicted / CVe / candidate", B = "reference / expert /
ground truth". Then FP = CVe extras, FN = CVe misses. P / R / F1 follow.

Loaders for project data (Kenai 2021 ADFG text files + CVe fish_points
column) are at the bottom. The core algorithm has no dependencies on
project data shape — pass it any iterable of `Event` namedtuples.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1]))
from paths import LADS_DATA

import csv
import json
import re
import sys
from collections import namedtuple
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dataset"))
from add_fcap_corrected_columns import (  # noqa: E402
    SAMPLES_ROOT,
    build_adfg_index,
    clip_start_s_from_aris_name,
    parse_adfg_marks,
)

# Tolerance windows used elsewhere in the project default to ±1.0s.
DEFAULT_TOLERANCE_S = 1.0

# Anything bigger than this in the cost matrix is treated as "do not match"
# by linear_sum_assignment. Must exceed any plausible |Δt|.
_NO_MATCH = 1e9


# `frame` (optional): the ARIS frame index the mark was made on. CVe clicks
# are frame indices by construction (fish_points[].t); ADFG files carry a
# Frame# column. It is the kymograph's time axis -- t_s for ADFG marks is
# wall-clock from the file's Time column and drifts from it whenever frames
# were dropped (median 1.3 s, tail of minutes on the Kenai 2021 corpus).
# `small` (optional): True for a small (< 75 cm, incl. unmeasured L == 0) ADFG
# mark, False for a king (>= 75 cm), None when unknown (CVe clicks, the
# no-Frame# ADFG loader). Only load_adfg_events_ex fills it; the later-large-fish floor uses it to keep
# kings marked after the small-fish review window as post-window floors.
# `range_m` (optional): the ADFG mark's R (m) column -- slant range to the fish.
# Only load_adfg_events_ex fills it; the count+xyt (spatiotemporal) supervision
# (--spt-sup) maps it onto the yt kymograph row.
Event = namedtuple("Event", ["t_s", "direction", "frame", "small", "range_m"],
                   defaults=[None, None, None])
# direction is canonicalized to one of {"up", "dn"}; unknown/ambiguous events
# (e.g. ADFG "Up?" / "Dn?") are dropped by the loaders by default.


@dataclass
class MatchResult:
    tp: list[tuple[int, int, float]]   # (idx_a, idx_b, delta_t_seconds)
    fp: list[int]                      # indices into events_a
    fn: list[int]                      # indices into events_b
    n_a: int
    n_b: int

    @property
    def precision(self) -> float:
        return len(self.tp) / self.n_a if self.n_a else float("nan")

    @property
    def recall(self) -> float:
        return len(self.tp) / self.n_b if self.n_b else float("nan")

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        if not (p > 0 and r > 0):
            return 0.0 if (self.n_a or self.n_b) else float("nan")
        return 2 * p * r / (p + r)


def _normalize_tolerance(tolerance_s) -> tuple[float, float]:
    """Accept either a scalar (interpreted as ±tolerance, symmetric) or a
    (t_min, t_max) pair (interpreted as a signed window on Δt = t_a − t_b).
    """
    if isinstance(tolerance_s, (tuple, list)):
        t_min, t_max = float(tolerance_s[0]), float(tolerance_s[1])
        if t_min > t_max:
            raise ValueError(f"tolerance window has t_min > t_max: {tolerance_s}")
        return t_min, t_max
    tol = float(tolerance_s)
    return -tol, tol


def match_events(
    events_a: Sequence[Event],
    events_b: Sequence[Event],
    tolerance_s: "float | tuple[float, float]" = DEFAULT_TOLERANCE_S,
) -> MatchResult:
    """Hungarian one-to-one match between two event lists.

    `tolerance_s` may be either a scalar (symmetric ±tol on signed Δt) or a
    `(t_min, t_max)` pair (asymmetric window on signed Δt = t_a − t_b). Use
    the asymmetric form when one source systematically leads or lags the
    other — e.g. CVe clicks tend to land earlier than ADFG HH:MM:SS marks on
    Kenai 2021, where a window like (-3, +1) keeps far more real matches
    than ±1.

    Cost stays as |Δt|, so within the eligible window the closer pair still
    wins. Cross-direction pairs are forbidden (cost = _NO_MATCH).
    """
    n_a, n_b = len(events_a), len(events_b)
    if n_a == 0 or n_b == 0:
        return MatchResult(tp=[], fp=list(range(n_a)), fn=list(range(n_b)),
                           n_a=n_a, n_b=n_b)

    t_min, t_max = _normalize_tolerance(tolerance_s)

    ta = np.fromiter((e.t_s for e in events_a), dtype=float, count=n_a)
    tb = np.fromiter((e.t_s for e in events_b), dtype=float, count=n_b)
    da = np.array([e.direction for e in events_a])
    db = np.array([e.direction for e in events_b])

    signed = ta[:, None] - tb[None, :]
    cost = np.abs(signed)
    cost[da[:, None] != db[None, :]] = _NO_MATCH
    # Eligibility on the signed window. Pruning here makes the Hungarian
    # step prefer leaving them unmatched rather than burning a slot.
    cost[(signed < t_min) | (signed > t_max)] = _NO_MATCH

    row_ind, col_ind = linear_sum_assignment(cost)

    matched_a: set[int] = set()
    matched_b: set[int] = set()
    tp: list[tuple[int, int, float]] = []
    for i, j in zip(row_ind, col_ind):
        if cost[i, j] >= _NO_MATCH:
            continue
        tp.append((int(i), int(j), float(ta[i] - tb[j])))
        matched_a.add(int(i))
        matched_b.add(int(j))

    fp = [i for i in range(n_a) if i not in matched_a]
    fn = [j for j in range(n_b) if j not in matched_b]
    return MatchResult(tp=tp, fp=fp, fn=fn, n_a=n_a, n_b=n_b)


def filter_by_direction(events: Sequence[Event], direction: str) -> list[Event]:
    return [e for e in events if e.direction == direction]


# Stratified aggregation
#
# Caller produces per-clip results plus per-clip metadata (camera, count
# bucket, ...) and bucket_stats sums TP/FP/FN per (stratum_key) and reports
# pooled precision / recall / F1.

COUNT_BUCKETS = [(0, 0), (1, 2), (3, 10), (11, 30), (31, 100), (101, 10**9)]


def count_bucket_label(n: int) -> str:
    for lo, hi in COUNT_BUCKETS:
        if lo <= n <= hi:
            if lo == hi:
                return f"{lo}"
            if hi >= 10**8:
                return f"{lo}+"
            return f"{lo}-{hi}"
    return "?"


def aggregate(results: Iterable[tuple[dict, MatchResult]]) -> dict:
    """Pool TP/FP/FN across many (metadata, MatchResult) pairs into one
    stratified table.

    Each metadata dict contributes its keys as stratum dimensions. The
    returned dict maps (key, value) -> pooled counts + P/R/F1. A special
    "ALL" key reports the global totals.
    """
    buckets: dict[tuple[str, str], dict[str, int]] = {}
    total = {"tp": 0, "fp": 0, "fn": 0, "n_a": 0, "n_b": 0, "n_clips": 0}
    for meta, res in results:
        total["tp"] += len(res.tp)
        total["fp"] += len(res.fp)
        total["fn"] += len(res.fn)
        total["n_a"] += res.n_a
        total["n_b"] += res.n_b
        total["n_clips"] += 1
        for k, v in meta.items():
            key = (k, str(v))
            b = buckets.setdefault(
                key, {"tp": 0, "fp": 0, "fn": 0, "n_a": 0, "n_b": 0, "n_clips": 0}
            )
            b["tp"] += len(res.tp)
            b["fp"] += len(res.fp)
            b["fn"] += len(res.fn)
            b["n_a"] += res.n_a
            b["n_b"] += res.n_b
            b["n_clips"] += 1

    def _prf(b: dict[str, int]) -> dict[str, float]:
        p = b["tp"] / b["n_a"] if b["n_a"] else float("nan")
        r = b["tp"] / b["n_b"] if b["n_b"] else float("nan")
        f1 = (2 * p * r / (p + r)) if (p > 0 and r > 0) else (
            0.0 if (b["n_a"] or b["n_b"]) else float("nan")
        )
        return {"precision": p, "recall": r, "f1": f1, **b}

    return {
        "ALL": _prf(total),
        "by_stratum": {key: _prf(b) for key, b in sorted(buckets.items())},
    }


# Project-specific loaders
#
# Map CVe clicks and ADFG marks into the shared Event format. The wall-clock
# math for CVe uses the per-clip frame_rate from the expertgt JSON sidecar
# (per the fish_points-t memory: t is an ARIS frame index, divide by native
# fps for wall-clock seconds — NOT by 30).

import os as _os
KENAI_CSV = Path(_os.environ.get(
    "LAD_KENAI_CSV",
    f"{LADS_DATA}/annotations/Kenai_2021_Full_Season.csv",
))


def _cve_dir_to_canonical(cve_dir: str, upstream_direction: str) -> str | None:
    """Map CVe click direction ('ltr'/'rtl') to canonical 'up'/'dn' using the
    per-clip upstream_direction field ('right' or 'left')."""
    if upstream_direction == "right":
        if cve_dir == "ltr":
            return "up"
        if cve_dir == "rtl":
            return "dn"
    elif upstream_direction == "left":
        if cve_dir == "rtl":
            return "up"
        if cve_dir == "ltr":
            return "dn"
    return None


def _adfg_dir_to_canonical(adfg_dir: str, drop_ambiguous: bool = True) -> str | None:
    """Map ADFG direction code to canonical 'up'/'dn'. Returns None for
    ambiguous ('Up?', 'Dn?') unless drop_ambiguous=False."""
    if adfg_dir in ("Up", "Up?") and (drop_ambiguous is False or adfg_dir == "Up"):
        return "up"
    if adfg_dir in ("Dn", "Down", "Dn?") and (
        drop_ambiguous is False or adfg_dir in ("Dn", "Down")
    ):
        return "dn"
    return None


def load_cve_events(
    fish_points_json: str, frame_rate: float, upstream_direction: str
) -> list[Event]:
    """Parse the CSV `fish_points` column for one clip into Event list."""
    try:
        points = json.loads(fish_points_json or "[]")
    except json.JSONDecodeError:
        return []
    events: list[Event] = []
    for p in points:
        t_frames = p.get("t")
        if t_frames is None or not frame_rate or frame_rate <= 0:
            continue
        d = _cve_dir_to_canonical(p.get("direction", ""), upstream_direction)
        if d is None:
            continue
        events.append(Event(t_s=float(t_frames) / float(frame_rate), direction=d))
    events.sort(key=lambda e: e.t_s)
    return events


def load_cve_range_frac(
    fish_points_json: str, frame_rate: float, upstream_direction: str,
    ydim: int,
) -> list[float]:
    """Range position of each CVe click as a fraction of the sonar window's
    y axis (y pixel / ydim; 0 = y_meter_start edge), ALIGNED with
    load_cve_events(): the same filter and the same stable sort on t_s, so
    element i describes events_cve[i]. The yt kymograph row of a click is this
    fraction times the kymograph height (checked on 60 single-fish clips,
    median |row/H - y/ydim| = 0.012). Clicks without a y read as nan."""
    try:
        points = json.loads(fish_points_json or "[]")
    except json.JSONDecodeError:
        return []
    kept: list[tuple[float, float]] = []
    for p in points:
        t_frames = p.get("t")
        if t_frames is None or not frame_rate or frame_rate <= 0:
            continue
        if _cve_dir_to_canonical(p.get("direction", ""), upstream_direction) is None:
            continue
        y = p.get("y")
        frac = (float(y) / float(ydim)) if (y is not None and ydim and ydim > 0) \
            else float("nan")
        kept.append((float(t_frames) / float(frame_rate), frac))
    kept.sort(key=lambda tf: tf[0])
    return [f for _, f in kept]


def load_cve_x_frac(
    fish_points_json: str, frame_rate: float, upstream_direction: str,
    xdim: int,
) -> list[float]:
    """Beam (x) position of each CVe click as a fraction of the frame width
    (x pixel / xdim), ALIGNED with load_cve_events() exactly as
    load_cve_range_frac is. The xt kymograph's rows are the frame's x pixels
    (make_kymograph_xt.py), so the xt row of a click is this fraction times the
    kymograph height. Clicks without an x read as nan. Used by the
    count+xyt (spatiotemporal) supervision (--spt-sup)."""
    try:
        points = json.loads(fish_points_json or "[]")
    except json.JSONDecodeError:
        return []
    kept: list[tuple[float, float]] = []
    for p in points:
        t_frames = p.get("t")
        if t_frames is None or not frame_rate or frame_rate <= 0:
            continue
        if _cve_dir_to_canonical(p.get("direction", ""), upstream_direction) is None:
            continue
        x = p.get("x")
        frac = (float(x) / float(xdim)) if (x is not None and xdim and xdim > 0) \
            else float("nan")
        kept.append((float(t_frames) / float(frame_rate), frac))
    kept.sort(key=lambda tf: tf[0])
    return [f for _, f in kept]


def load_adfg_events(
    adfg_text_path: Path,
    aris_filename: str,
    drop_ambiguous: bool = True,
    drop_kings_only: bool = False,
) -> list[Event]:
    """Parse an ADFG text file into Event list. Time is already
    seconds-from-clip-start once anchored to the aris filename. By default we
    drop ambiguous Up?/Dn? marks; pass drop_ambiguous=False to keep them.

    drop_kings_only excludes fish >=75 cm if True (use only smalls). Default
    keeps everything for fair comparison with CVe which has no size info.
    """
    clip_start_s = clip_start_s_from_aris_name(aris_filename)
    _total_s, marks = parse_adfg_marks(adfg_text_path, clip_start_s)
    events: list[Event] = []
    for t_s, dir_str, length_cm in marks:
        if drop_kings_only and length_cm >= 75.0:
            continue
        d = _adfg_dir_to_canonical(dir_str, drop_ambiguous=drop_ambiguous)
        if d is None:
            continue
        events.append(Event(t_s=float(t_s), direction=d))
    events.sort(key=lambda e: e.t_s)
    return events


_ADFG_MARK_FRAME_RE = re.compile(
    r"^\s*\d+\s+\d+\s+(\d+)\s+(Up|Dn|Down|Up\?|Dn\?)\s+"
    r"(\S+)\s+\S+\s+(\S+)\s+\S+\s+\S+\s+\S+\s+(\d\d):(\d\d):(\d\d)"
)
_ADFG_TOTAL_FRAMES_RE = re.compile(r"^\s*Total Frames\s*=\s*(\d+)")


def load_adfg_events_ex(
    adfg_text_path: Path,
    aris_filename: str,
    drop_ambiguous: bool = True,
) -> tuple[list[Event], int | None, int | None]:
    """load_adfg_events with each Event carrying its ARIS Frame#, plus the two
    facts the count-up-to-t_F prefix window needs, from ONE parse of the file:

      frame_last_small  Frame# of the LAST recorded small (< 75 cm incl. unmeasured
                        L == 0, as dataset/add_fcap_corrected_columns.is_small) with
                        a canonical direction; None if no small was marked. This is
                        where the small-fish review verifiably ended: the F-th small
                        when the F-cap fired, the last one marked when the reviewer
                        kept going or quit early. Kings (>= 75 cm) are marked
                        throughout and never extend it. On wall-clock it equals the
                        split builder's t5 (max over smalls).
      total_frames      the file's Total Frames (== the kymograph width).

    Frames, not seconds: the kymograph axis is the frame index, and the file's
    Time column drifts from it by the dropped-frame count (Expected Frames -
    Total Frames). t_s is still filled the same way as load_adfg_events so that
    every existing consumer sees identical events.
    """
    from add_fcap_corrected_columns import is_small
    clip_start_s = clip_start_s_from_aris_name(aris_filename)
    text = adfg_text_path.read_text(encoding="utf-8", errors="replace")
    total_frames: int | None = None
    rows: list[tuple[int, int, str, float]] = []       # (t_abs_s, frame, dir, L)
    for ln in text.splitlines():
        if total_frames is None:
            mf = _ADFG_TOTAL_FRAMES_RE.match(ln)
            if mf:
                total_frames = int(mf.group(1))
                continue
        md = _ADFG_MARK_FRAME_RE.match(ln)
        if md:
            frame, d, rng, length, hh, mm, ss = md.groups()
            try:
                L = float(length)
            except ValueError:
                continue
            try:
                R = float(rng)
            except ValueError:
                R = None
            rows.append((int(hh) * 3600 + int(mm) * 60 + int(ss), int(frame), d, L, R))
    # same anchoring as parse_adfg_marks (clip start from the .aris name, midnight wrap)
    if rows and clip_start_s is None:
        clip_start_s = min(r[0] for r in rows)
    events: list[Event] = []
    small_frames: list[int] = []
    for t_abs, frame, dir_str, L, R in rows:
        d = _adfg_dir_to_canonical(dir_str, drop_ambiguous=drop_ambiguous)
        if d is None:
            continue
        t = t_abs - clip_start_s
        if t < 0:
            t += 24 * 3600
        events.append(Event(t_s=float(t), direction=d, frame=frame,
                            small=bool(is_small(L)), range_m=R))
        if is_small(L):
            small_frames.append(frame)
    events.sort(key=lambda e: e.t_s)
    load_adfg_events_ex.last_small_frames = small_frames      # for diagnostics only
    return events, (max(small_frames) if small_frames else None), total_frames


def load_clip(row: dict, adfg_index: dict[str, Path]) -> dict | None:
    """Load one paired clip from the Kenai CSV. Returns a dict with
    events_cve, events_adfg, frame_rate, clip metadata. Returns None when
    either source is missing.

    `adfg_index` maps bare ADFG filename → full path (built once via
    build_adfg_index()) since the CSV stores only filenames.
    """
    atf = (row.get("associated_text_file") or "").strip()
    egt = (row.get("expertgt_json") or "").strip()
    adfg_path = adfg_index.get(atf) if atf else None
    if not adfg_path or not egt:
        return None
    egt_path = Path(egt)
    if not egt_path.exists():
        # CSV stores absolute local paths that may not resolve on a different
        # host (e.g. HPC). Rebase by basename onto LAD_ARIS_JSONS_ROOT.
        # The released clip table stores a relative path, so default to the dataset's aris_jsons/.
        aris_root = _os.environ.get("LAD_ARIS_JSONS_ROOT") or f"{LADS_DATA}/aris_jsons"
        egt_path = Path(aris_root) / egt_path.name
        if not egt_path.exists():
            return None
    egt = str(egt_path)
    try:
        meta = json.loads(Path(egt).read_text())
    except (OSError, json.JSONDecodeError):
        return None
    frame_rate = float(meta.get("frame_rate") or 0.0)
    if frame_rate <= 0:
        return None
    upstream_direction = (row.get("upstream_direction") or "").strip()
    aris_name = (row.get("video_file") or "").strip()
    cve = load_cve_events(row.get("fish_points") or "[]",
                          frame_rate, upstream_direction)
    cve_range_frac = load_cve_range_frac(row.get("fish_points") or "[]",
                                         frame_rate, upstream_direction,
                                         int(meta.get("ydim") or 0))
    assert len(cve_range_frac) == len(cve), (aris_name, len(cve_range_frac), len(cve))
    cve_x_frac = load_cve_x_frac(row.get("fish_points") or "[]",
                                 frame_rate, upstream_direction,
                                 int(meta.get("xdim") or 0))
    assert len(cve_x_frac) == len(cve), (aris_name, len(cve_x_frac), len(cve))
    adfg, adfg_frame_last_small, adfg_total_frames = load_adfg_events_ex(adfg_path, aris_name)
    _small_frames = set(getattr(load_adfg_events_ex, "last_small_frames", ()))
    def _i(k: str) -> int | None:
        try:
            return int((row.get(k) or "").strip())
        except (TypeError, ValueError):
            return None

    def _f(k: str) -> float | None:
        try:
            return float((row.get(k) or "").strip())
        except (TypeError, ValueError):
            return None

    return {
        "video_file": aris_name,
        "camera": (row.get("camera") or "").strip(),
        "frame_rate": frame_rate,
        "upstream_direction": upstream_direction,
        "adfg_path": adfg_path,
        "events_cve": cve,
        # y/ydim of each CVe click, aligned with events_cve (augmentation
        # range placement, KymographDensityDataset aug_mode="cluster").
        "cve_range_frac": cve_range_frac,
        # x/xdim of each CVe click, aligned with events_cve (count+xyt, --spt-sup)
        "cve_x_frac": cve_x_frac,
        "events_adfg": adfg,
        "expert_count": len(adfg),
        # Count up to t_F: Frame# where the small-fish review verifiably ended, and the
        # file's Total Frames (== kymograph width); frame axis, not wall-clock
        "adfg_frame_last_small": adfg_frame_last_small,
        "adfg_total_frames": adfg_total_frames,
        "_small_frames": _small_frames,          # diagnostics
        "cve_count": len(cve),
        # F-cap-corrected columns produced by add_fcap_corrected_columns.py.
        # fcap_correction_applied: 1 = cap-hit (extrapolation applied),
        # 0 = no cap, -1 = no ADFG text.
        # extrapolated_expert_*_count       — per-hour expansion of the RAW
        #                                     (uncorrected) per-clip count:
        #                                     `raw × (60/m)`. On cap-hit
        #                                     clips this understates the true
        #                                     per-hour rate by the F-cap ratio.
        # extrapolated_expert_*_count_per_clip — PER-CLIP F-cap-corrected count.
        #
        # To get the F-cap-corrected per-hour rate, use
        #     ext_per_clip × (60 / clip_minutes_sampled).
        # For per-clip comparisons against CVe totals, use the _per_clip variant.
        "fcap_correction_applied": _i("fcap_correction_applied"),
        "extrapolated_expert_upstream_count": _i("extrapolated_expert_upstream_count"),
        "extrapolated_expert_downstream_count": _i("extrapolated_expert_downstream_count"),
        "extrapolated_expert_upstream_count_per_clip":
            _i("extrapolated_expert_upstream_count_per_clip"),
        "extrapolated_expert_downstream_count_per_clip":
            _i("extrapolated_expert_downstream_count_per_clip"),
        "total_upstream_count_CVE": _i("total_upstream_count_CVE"),
        "total_downstream_count_CVE": _i("total_downstream_count_CVE"),
        "clip_minutes_sampled": _f("clip_minutes_sampled"),
        # Calibrated per-clip target uncertainty in LOG space, written by
        # dataset/add_fcap_calibrated_columns.py. 0 on non-cap-hit clips
        # (nothing was extrapolated); consumers should floor it with the
        # annotation-noise sigma. See fcap_extrapolation_math_poisson.md §16.
        "fcap_cal_sd_log": _f("fcap_cal_sd_log"),
    }


def _is_cve_annotated(d: dict) -> bool:
    """True when the CSV row has any non-sentinel CVe count. Distinguishes
    'annotated as zero-fish via confirm_zero' (cve_count == 0 but totals
    are 0, not -1) from 'row never touched by an CVe annotator'
    (both totals == -1). Both look identical if you only inspect events_cve,
    which is empty in both cases."""
    up = d.get("total_upstream_count_CVE")
    dn = d.get("total_downstream_count_CVE")
    return (up is not None and up >= 0) or (dn is not None and dn >= 0)


def iter_paired_clips(csv_path: Path = KENAI_CSV,
                      require_cve: bool = True,
                      require_adfg: bool = False):
    """Yield dicts from load_clip() for every CSV row whose ADFG text file
    parses and whose expertgt_json exists.

    require_cve=True (the default) filters to clips that were actually
    annotated by an CVe reviewer — either with clicked events OR with a
    confirm_zero submission. Uses the CSV's non-sentinel CVe-count columns
    to detect annotation, so zero-fish clips are included (they're a real
    part of the CVe ground truth: CVe reviewer saw the clip and reported
    'no fish', not 'never looked').
    require_adfg=True additionally requires `expert_count > 0`; leave False
    to include expert=0 clips (populates the "0" count bucket).

    Historical notes:
    - Earlier versions used `require_cve=True` to mean "at least one of
      CVe or ADFG has events", which conflicted with the name.
    - Before 2026-07-06, `require_cve` filtered by `cve_count > 0`, which
      dropped ~600 CVe confirm-zero clips.
    """
    adfg_index = build_adfg_index()
    with csv_path.open() as fh:
        for row in csv.DictReader(fh):
            d = load_clip(row, adfg_index)
            if d is None:
                continue
            if require_cve and not _is_cve_annotated(d):
                continue
            if require_adfg and d["expert_count"] == 0:
                continue
            yield d


if __name__ == "__main__":
    # Quick smoke test against real data: aggregate over a few clips.
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=50,
                    help="max clips to process for the smoke test")
    ap.add_argument("--tolerance-s", type=float, default=DEFAULT_TOLERANCE_S,
                    help="symmetric tolerance (ignored if --tol-window given)")
    ap.add_argument("--tol-window", type=str, default=None,
                    help="asymmetric window as 'min,max' on signed Δt, "
                         "e.g. '-3,1' for CVe-leads-ADFG data")
    args = ap.parse_args()

    if args.tol_window:
        a, b = args.tol_window.split(",")
        tol: "float | tuple[float, float]" = (float(a), float(b))
    else:
        tol = args.tolerance_s

    results: list[tuple[dict, MatchResult]] = []
    seen = 0
    for clip in iter_paired_clips():
        res = match_events(clip["events_cve"], clip["events_adfg"],
                           tolerance_s=tol)
        bucket = count_bucket_label(clip["expert_count"])
        results.append((
            {"camera": clip["camera"], "count_bucket": bucket},
            res,
        ))
        seen += 1
        if seen >= args.limit:
            break

    agg = aggregate(results)
    tol_label = (f"[{tol[0]:+.1f}, {tol[1]:+.1f}]s" if isinstance(tol, tuple)
                 else f"±{tol}s")
    print(f"Processed {seen} clips, tolerance {tol_label}")
    a = agg["ALL"]
    print(f"  ALL  n_clips={a['n_clips']}  n_cve={a['n_a']}  n_adfg={a['n_b']}")
    print(f"       TP={a['tp']}  FP={a['fp']}  FN={a['fn']}")
    print(f"       P={a['precision']:.3f}  R={a['recall']:.3f}  F1={a['f1']:.3f}")
    print("\n  by stratum:")
    for key, v in agg["by_stratum"].items():
        print(f"    {key[0]:>14}={key[1]:<8}  "
              f"clips={v['n_clips']:>3}  cve={v['n_a']:>4}  adfg={v['n_b']:>4}  "
              f"P={v['precision']:.3f}  R={v['recall']:.3f}  F1={v['f1']:.3f}")
