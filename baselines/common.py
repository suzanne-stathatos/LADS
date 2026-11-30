"""Shared plumbing for the three comparison baselines (CountVid, crowded VIC,
Van Brunt echogram): training-set definitions, per-clip labels, crossing points,
media paths, and test scoring in the same format as scripts/train_density_counter.py.

TRAINING SETS (figures/code/arms.py names). All three share the v3 day split's
cal/val/test buckets byte for byte, and test is always scored against CVe:

    cve574  data/splits/tier_cve.json   CVe clicks (exact counts + click points)
    adfg574  data/splits/tier_cve.json   the SAME 574 clips, ADFG extrapolated counts
    adfg11k  data/splits/tier_full.json  10,568 clips, ADFG extrapolated counts

Labels mirror train_density_counter._true_counts: "cve" counts the CVe click events,
"adfg_extrap" reads extrapolated_expert_*_count_per_clip. val is labelled like train
(as the trainer does); test is CVe on every clip (all 597 have has_cve).

CROSSING POINTS. Point-supervised baselines need a location per fish. CVe clicks are
placed at the midline crossing (x/xdim ~0.50, median deviation 0.016) and carry
(frame, x_frac, y_frac). ADFG marks carry Frame# and range only; the range maps to a
y fraction with the count+xyt fit (density_counter._ADFG_Y_A/_B) and x is the midline. On
cap-hit clips the ADFG marks are TRUNCATED (F-cap), so ADFG point lists undercount
there; the per-clip extrapolated count is the label, the points are only locations.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1]))
from paths import LADS_DATA, LADS_SCRATCH

import csv
import json
import os
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "models"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_count import (  # noqa: E402
    KENAI_UPSTREAM_IS_LEFT, cfc26_net_metrics, mae_rmse, nmae_overall, nmae_per_clip,
    nane_per_clip, net_error_stats, nmne_overall, nmane_overall, nmne_upstream,
    wrae_overall,
)

DATA_ROOT = Path(os.environ.get("LAD_DATA_ROOT", f"{LADS_DATA}"))
KYMO_ROOT = Path(os.environ.get("LAD_KYMO_ROOT", DATA_ROOT / "kymographs"))
KYMO_RAW_ROOT = Path(os.environ.get("LAD_KYMO_RAW_ROOT", DATA_ROOT / "kymographs_raw"))
ARIS_JSONS_ROOT = Path(os.environ.get("LAD_ARIS_JSONS_ROOT", DATA_ROOT / "aris_jsons"))
MP4_ROOT = DATA_ROOT / "mp4"
BAYES_ROOT = DATA_ROOT / "bayes_mp4"
CACHE_DIR = Path(__file__).resolve().parent / "cache"
RESULTS_DIR = ROOT / "results" / "baselines"

TRAINSETS = {
    "cve574": ("data/splits/tier_cve.json", "cve"),
    "adfg574": ("data/splits/tier_cve.json", "adfg_extrap"),
    "adfg11k": ("data/splits/tier_full.json", "adfg_extrap"),
}
TRAINSET_LABELS = {"cve574": "CVe-574", "adfg574": "ADFG-574", "adfg11k": "ADFG-11k"}
BUCKETS = ("train", "cal", "val", "test")

# density_counter.KymographDensityDataset count+xyt constants: ADFG range -> y fraction
_ADFG_Y_A, _ADFG_Y_B, ADFG_X_CROSS = 0.023, 0.959, 0.5


def require_mount() -> None:
    """The data drive is `nofail`: absent, its mountpoint is an empty dir and every
    scan finds "nothing to do". Refuse instead of producing an empty result."""
    if str(DATA_ROOT).startswith(f"{LADS_SCRATCH}") and not os.path.ismount(f"{LADS_SCRATCH}"):
        raise SystemExit(f"{LADS_SCRATCH} is not mounted")


# --------------------------------------------------------------------------
# Records + splits
# --------------------------------------------------------------------------

def load_records(refresh: bool = False) -> dict[str, dict]:
    """stem -> clip record (density_counter.build_clip_records, the trainer's own
    builder, with every CVe/ADFG filter off). Cached: the build parses ~22k ADFG files."""
    cache = CACHE_DIR / "records.pkl"
    if cache.exists() and not refresh:
        with cache.open("rb") as fh:
            return pickle.load(fh)
    require_mount()
    from density_counter import build_clip_records
    recs = build_clip_records(kymo_root=KYMO_ROOT, aris_jsons_root=ARIS_JSONS_ROOT,
                              require_adfg=False, require_cve=False)
    out = {r["stem"]: r for r in recs}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with cache.open("wb") as fh:
        pickle.dump(out, fh)
    return out


@dataclass
class TrainSet:
    name: str
    split_path: Path
    label_source: str
    buckets: dict[str, list[str]]           # bucket -> sorted stems

    def label_source_for(self, bucket: str) -> str:
        return "cve" if bucket == "test" else self.label_source


def load_trainset(name: str) -> TrainSet:
    split, source = TRAINSETS[name]
    d = json.loads((ROOT / split).read_text())
    buckets = {b: sorted(c["video_file"].rsplit(".", 1)[0] for c in d.get(b) or [])
               for b in BUCKETS}
    return TrainSet(name, ROOT / split, source, buckets)


def bucket_records(ts: TrainSet, bucket: str, records: dict[str, dict]) -> list[dict]:
    missing = [s for s in ts.buckets[bucket] if s not in records]
    if missing:
        raise SystemExit(f"{ts.name}/{bucket}: {len(missing)} clips have no record "
                         f"(first: {missing[:3]}); rebuild with --refresh-records?")
    return [records[s] for s in ts.buckets[bucket]]


# --------------------------------------------------------------------------
# Labels
# --------------------------------------------------------------------------

def true_counts(rec: dict, label_source: str) -> tuple[float, float]:
    """train_density_counter._true_counts restricted to the two sources used here."""
    if label_source == "cve":
        ev = rec["events_cve"]
        return (float(sum(e.direction == "up" for e in ev)),
                float(sum(e.direction == "dn" for e in ev)))
    if label_source == "adfg_extrap":
        return float(int(rec["extrap_up"] or 0)), float(int(rec["extrap_dn"] or 0))
    raise ValueError(label_source)


@dataclass
class Crossing:
    frame: float        # ARIS frame index (== mp4 frame index == kymograph column)
    direction: str      # "up" | "dn"
    x_frac: float       # beam axis fraction (nan if unknown)
    y_frac: float       # range axis fraction (nan if unknown)


def crossings(rec: dict, label_source: str) -> list[Crossing]:
    """Located crossings under a label source (see module docstring)."""
    fps = float(rec["frame_rate"])
    out: list[Crossing] = []
    if label_source == "cve":
        n = len(rec["events_cve"])
        xf = rec.get("cve_x_frac") or [float("nan")] * n
        yf = rec.get("cve_range_frac") or [float("nan")] * n
        for e, x, y in zip(rec["events_cve"], xf, yf):
            if e.direction in ("up", "dn"):
                out.append(Crossing(e.t_s * fps, e.direction, x, y))
        return out
    # y_meter_stop < y_meter_start on every 2021 clip: the fit is orientation-agnostic,
    # so guard on y1 != y0 (density_counter.py guards on y1 > y0 and gets NaN everywhere)
    y0, y1 = float(rec["y_meter_start"]), float(rec["y_meter_stop"])
    for e in rec.get("events_adfg") or []:
        if e.direction not in ("up", "dn"):
            continue
        frame = e.frame if getattr(e, "frame", None) is not None else e.t_s * fps
        rng = getattr(e, "range_m", None)
        y = (_ADFG_Y_A + _ADFG_Y_B * (rng - y0) / (y1 - y0)
             if (rng is not None and y1 != y0) else float("nan"))
        out.append(Crossing(float(frame), e.direction, ADFG_X_CROSS, y))
    return out


def labelled_extent(rec: dict, label_source: str, n_frames: int) -> int:
    """Frames [0, extent) whose crossings are COMPLETE under the label source.

    CVe: the whole clip. ADFG: the whole clip unless it is cap-hit, where the
    reviewer stopped marking small fish; then only up to the last SMALL mark
    + 2.5 s (the --prefix-end last_small margin; the last-click / 5th-small
    ends were both traps because kings keep being marked after the review).
    A time-localised loss may only use windows inside the extent; outside it
    only the clip-level (extrapolated) count is known. Matches the ADFG-corpus
    arm design: extrapolated counts never feed a frame/window loss."""
    if label_source == "cve" or int(rec.get("fcap_correction_applied") or 0) != 1:
        return n_frames
    last_small = rec.get("adfg_frame_last_small")
    if last_small is None:
        return 0
    return int(min(n_frames, last_small + 2.5 * float(rec["frame_rate"])))


def window_counts(cross: list[Crossing], edges: np.ndarray) -> np.ndarray:
    """(2, W) up/dn crossing counts per window [edges[k], edges[k+1])."""
    out = np.zeros((2, len(edges) - 1), dtype=np.float32)
    for c in cross:
        k = int(np.searchsorted(edges, c.frame, side="right")) - 1
        if 0 <= k < out.shape[1]:
            out[0 if c.direction == "up" else 1, k] += 1
    return out


def _load_upstream_map() -> dict[str, str]:
    """stem -> the annotation CSV's upstream_direction ("left"/"right"). This is the
    convention the CVe truth uses; the ARIS sidecar disagrees on most Right-bank
    clips (scripts/fix_box_counts_upstream_direction.py)."""
    cache = CACHE_DIR / "upstream_direction.json"
    if cache.exists():
        return json.loads(cache.read_text())
    require_mount()
    from hungarian_match import KENAI_CSV
    csv.field_size_limit(10**9)
    out = {}
    with open(KENAI_CSV) as fh:
        for row in csv.DictReader(fh):
            v = (row.get("upstream_direction") or "").strip().lower()
            if v in ("left", "right"):
                out[(row.get("video_file") or "").rsplit(".", 1)[0]] = v
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


_UPSTREAM: dict[str, str] | None = None


def upstream_is_left(rec: dict) -> bool:
    """Per clip from the annotation CSV; the camera majority where it is blank."""
    global _UPSTREAM
    if _UPSTREAM is None:
        _UPSTREAM = _load_upstream_map()
    v = _UPSTREAM.get(rec["stem"])
    return (v == "left") if v else KENAI_UPSTREAM_IS_LEFT[rec["camera"]]


def lr_to_updn(n_leftward: float, n_rightward: float, rec: dict) -> tuple[float, float]:
    """Image-direction crossing counts -> (up, dn). "leftward" = moving right-to-left."""
    return ((n_leftward, n_rightward) if upstream_is_left(rec)
            else (n_rightward, n_leftward))


def thr_tag(thr: float) -> str:
    """Directory tag for a CountGD threshold: '0.97' for two-decimal values (the existing
    <variant>_t0.97 dirs), '0.995' beyond, so 0.995 / 0.999 do not collide with 0.99 / 1.00."""
    for nd in (2, 3):
        if abs(thr * 10 ** nd - round(thr * 10 ** nd)) < 1e-6:
            return f"{thr:.{nd}f}"
    return f"{thr:.4f}"            # SAM 3 score scale (2026-10-28): 0.0145 / 0.0096 / 0.0071


# --------------------------------------------------------------------------
# Media
# --------------------------------------------------------------------------

def mp4_path(rec: dict, kind: str = "raw") -> Path:
    if kind == "raw":
        return MP4_ROOT / rec["camera"] / f"{rec['stem']}.mp4"
    if kind == "bayes":
        return BAYES_ROOT / rec["camera"] / f"{rec['stem']}_bayes.mp4"
    raise ValueError(kind)


def echogram_path(rec: dict, root: Path = KYMO_RAW_ROOT) -> Path:
    """Van Brunt's echogram == our yt kymograph: per frame, max over beams at each
    range row (dataset/make_kymograph_yt.py). kymographs_raw is the 1-channel
    raw-video version; width == ARIS frame count."""
    return root / rec["camera"] / f"{rec['stem']}_yt.png"


# --------------------------------------------------------------------------
# Scoring: same CSV columns / metric keys as train_density_counter
# --------------------------------------------------------------------------

PRED_COLS = ["stem", "camera", "true_up", "true_dn", "pred_up", "pred_dn", "n_frames",
             "duration_s", "nmae", "pred_net", "true_net", "net_err", "nane"]


def prediction_row(rec: dict, pred_up: float, pred_dn: float, label_source: str,
                   n_frames: int | None = None) -> dict:
    tu, td = true_counts(rec, label_source)
    nf = n_frames if n_frames is not None else rec.get("adfg_total_frames")
    return {"stem": rec["stem"], "camera": rec["camera"], "true_up": tu, "true_dn": td,
            "pred_up": float(pred_up), "pred_dn": float(pred_dn),
            "n_frames": nf or "",
            "duration_s": (nf / float(rec["frame_rate"])) if nf else "",
            "nmae": nmae_per_clip(pred_up, tu, pred_dn, td),
            "pred_net": pred_up - pred_dn, "true_net": tu - td,
            "net_err": (pred_up - pred_dn) - (tu - td),
            "nane": nane_per_clip(pred_up, tu, pred_dn, td)}


def write_predictions(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=PRED_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_predictions(path: Path) -> list[dict]:
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("true_up", "true_dn", "pred_up", "pred_dn"):
            r[k] = float(r[k])
        for k in ("n_frames", "duration_s"):
            r[k] = float(r[k]) if r.get(k) not in (None, "") else None
    return rows


def score(rows: list[dict], prefix: str = "test_") -> dict:
    """The metric bundle train_density_counter writes to metrics.json (the `_final`
    suffix dropped), pooled + per camera. CFC26 nMNE/nMANE lead."""
    def _bundle(rs):
        pu = [r["pred_up"] for r in rs]; gu = [r["true_up"] for r in rs]
        pd_ = [r["pred_dn"] for r in rs]; gd = [r["true_dn"] for r in rs]
        m = {"n": len(rs)}
        m.update(cfc26_net_metrics(pu, gu, pd_, gd, [r["camera"] for r in rs]))
        m["nmne_upstream"] = nmne_upstream(pu, gu, pd_, gd)
        m["nmae_overall"] = nmae_overall(pu, gu, pd_, gd)
        m["nmne_overall"] = nmne_overall(pu, gu, pd_, gd)
        m["nmane_overall"] = nmane_overall(pu, gu, pd_, gd)
        m.update(mae_rmse(pu, gu, pd_, gd))
        # WRAE weights clips by length, as the trainer does (its n_frames are at a
        # fixed target fps, i.e. proportional to duration)
        lens = [float(r.get("duration_s") or r.get("n_frames") or 1) for r in rs]
        m.update(wrae_overall(pu, gu, pd_, gd, clip_lengths=lens))
        m.update(net_error_stats(pu, gu, pd_, gd))
        return {prefix + k: float(v) if isinstance(v, (int, float, np.floating)) else v
                for k, v in m.items()}
    out = _bundle(rows)
    out["per_camera"] = {c: _bundle([r for r in rows if r["camera"] == c])
                         for c in sorted({r["camera"] for r in rows})}
    return out


def run_dir(baseline: str, trainset: str, tag: str = "") -> Path:
    return RESULTS_DIR / baseline / (trainset + (f"_{tag}" if tag else ""))


def write_metrics(out_dir: Path, rows: list[dict], extra: dict) -> dict:
    m = {**extra, **score(rows)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(m, indent=2, default=str))
    print(f"[{out_dir.name}] test nMNE_cfc26 {m['test_nmne_cfc26']:+.3f}  "
          f"nMANE_cfc26 {m['test_nmane_cfc26']:+.3f}  nMAE {m['test_nmae_overall']:.3f}  "
          f"total MAE {m['test_total_mae']:.2f}")
    return m
