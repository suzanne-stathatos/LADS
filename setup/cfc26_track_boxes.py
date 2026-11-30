"""Per-track box selection for the annotation-strength (box-budget) arms.

CFC26 Kenai MOT ground truth carries one box per fish per frame for the whole
time the fish is visible — the STRONGEST label a counting model can get. The box-budget
experiment asks how much of that a box pipeline actually needs by keeping only a few boxes
per track. This module is the single definition of "which boxes survive" so the
investigation notebook, the dataset builder and the experiments document all
count the same thing.

Modes (``select_indices``):

    all               every box of the track (the CFC26 recipe; the all-boxes detector)
    crossing_frame    the ONE box on the frame where the track crosses the
                      image x-midline; tracks that never cross give nothing
    around_crossing   ``k`` consecutive boxes with the crossing box at position
                      ``anchor`` (0-based; k=5, anchor=2 = "3rd of 5"); the
                      window slides to stay inside short tracks and a track
                      with fewer than k boxes gives all of them
    uniform           ``k`` boxes spread uniformly in TIME over the track
                      (first frame, last frame, and k-2 evenly spaced targets,
                      each snapped to the nearest annotated frame); a track
                      with at most k boxes gives all of them

The crossing rule is byte-for-byte the one behind ``crossings.csv``
(setup/build_cfc26_crossings_csv.py::_midline_crossing): walk the track in
frame order and stop at the first consecutive pair whose centres straddle
``mid_x`` — the crossing frame is the LATER of the two, the first sample on the
far side. That is the frame an annotator who only marks "the crossing" would
mark, and it is the frame whose box arm A keeps.

Frame indexing: MOT gt.txt is 1-indexed; CFC26 PNGs are 0-indexed. Everything
here is 0-indexed image frames. A few clips carry a final-frame box whose PNG
was never extracted (the base builder's ``dangling_boxes``); selection is done
on the FULL track and the dangling frames are dropped afterwards, so the arms
lose exactly the same boxes the full-label recipe loses and nothing else.
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MODES = ("all", "crossing_frame", "around_crossing", "uniform")
IMG_EXT = ".png"


@dataclass
class Track:
    tid: int
    frames: np.ndarray            # 0-indexed image frames, sorted ascending
    boxes: np.ndarray             # (n, 4) bb_left, bb_top, bb_w, bb_h (px)
    cross_idx: int | None = None  # index into frames of the crossing sample
    direction: str | None = None  # 'ltr' | 'rtl' | None
    present: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))

    @property
    def n(self) -> int:
        return int(len(self.frames))

    @property
    def cx(self) -> np.ndarray:
        return self.boxes[:, 0] + self.boxes[:, 2] / 2.0

    @property
    def crosses(self) -> bool:
        return self.cross_idx is not None


def read_gt(gt_path: Path) -> list[tuple[int, int, float, float, float, float]]:
    """gt.txt -> [(frame0, tid, bb_left, bb_top, bb_w, bb_h), ...]."""
    rows = []
    with open(gt_path, newline="") as f:
        for r in csv.reader(f):
            if len(r) < 6:
                continue
            try:
                rows.append((int(float(r[0])) - 1, int(float(r[1])),
                             float(r[2]), float(r[3]), float(r[4]), float(r[5])))
            except ValueError:
                continue
    return rows


def present_frames(frames_dir: Path, stem: str) -> set[int]:
    """0-indexed frame numbers whose PNG exists (AppleDouble '._' files skipped)."""
    out = set()
    pre = len(stem) + 1
    for name in os.listdir(frames_dir):
        if name.startswith("._") or not name.endswith(IMG_EXT):
            continue
        try:
            out.add(int(name[pre:-len(IMG_EXT)]))
        except ValueError:
            continue
    return out


def crossing_index(cx: np.ndarray, mid_x: float) -> tuple[int | None, str | None]:
    """First midline crossing along a track: (index of the far-side sample,
    'ltr'|'rtl'), or (None, None). Mirrors build_cfc26_crossings_csv."""
    for i in range(1, len(cx)):
        pcx, c = cx[i - 1], cx[i]
        if (pcx - mid_x) * (c - mid_x) < 0:
            return i, ("ltr" if c > pcx else "rtl")
        if c == mid_x and pcx != mid_x:
            return i, ("ltr" if c > pcx else "rtl")
    return None, None


def load_tracks(gt_path: Path, mid_x: float,
                present: set[int] | None = None) -> list[Track]:
    """All tracks of one clip, sorted by frame, with the crossing annotated.

    ``present`` marks which frames have an image; when None every frame is
    assumed present (the notebook passes the real set, the builder always does).
    """
    by_tid: dict[int, list[tuple[int, float, float, float, float]]] = {}
    for frame, tid, x, y, w, h in read_gt(gt_path):
        by_tid.setdefault(tid, []).append((frame, x, y, w, h))
    tracks = []
    for tid in sorted(by_tid):
        pts = sorted(by_tid[tid], key=lambda r: r[0])
        frames = np.array([p[0] for p in pts], dtype=int)
        boxes = np.array([p[1:] for p in pts], dtype=float).reshape(-1, 4)
        t = Track(tid=tid, frames=frames, boxes=boxes)
        # crossings.csv skips single-sample tracks (len(pts) < 2) — same here
        if t.n >= 2:
            t.cross_idx, t.direction = crossing_index(t.cx, mid_x)
        t.present = (np.ones(t.n, bool) if present is None
                     else np.array([f in present for f in frames], bool))
        tracks.append(t)
    return tracks


def select_indices(track: Track, mode: str, k: int = 0, anchor: int = 2,
                   tracks: str = "all") -> np.ndarray:
    """Indices (into track.frames) of the boxes an arm keeps. Selection ignores
    dangling frames on purpose — drop them afterwards with ``track.present``.

    ``tracks``: 'all' or 'crossing' — whether non-crossing tracks contribute at
    all (crossing_frame/around_crossing are crossing-only by definition).
    """
    n = track.n
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if mode in ("crossing_frame", "around_crossing") or tracks == "crossing":
        if not track.crosses:
            return np.zeros(0, dtype=int)
    if mode == "all":
        return np.arange(n)
    if mode == "crossing_frame":
        return np.array([track.cross_idx], dtype=int)
    if k <= 0:
        raise ValueError(f"mode {mode} needs k > 0")
    if mode == "around_crossing":
        if n <= k:
            return np.arange(n)
        start = int(track.cross_idx) - anchor
        start = min(max(start, 0), n - k)
        return np.arange(start, start + k)
    if mode == "uniform":
        if n <= k:
            return np.arange(n)
        targets = np.linspace(track.frames[0], track.frames[-1], k)
        idx = np.abs(track.frames[None, :] - targets[:, None]).argmin(axis=1)
        return np.unique(idx)
    raise AssertionError(mode)


def selected_boxes(track: Track, mode: str, **kw) -> tuple[np.ndarray, int]:
    """(indices of kept boxes whose frame image exists, number dropped as dangling)."""
    idx = select_indices(track, mode, **kw)
    keep = idx[track.present[idx]] if len(idx) else idx
    return keep, int(len(idx) - len(keep))


# ---------------------------------------------------------------- CFC26 kenai tree helpers
GROUPS = ("kenai-channel", "kenai-leftbank", "kenai-rightbank")
STRATA = (1, 2, 3)
SPLIT_KEYS = ("train", "val", "test")

# Named box-budget arms, in ascending annotation strength. Keys are the run tags.
ARMS = {
    "crossing1": dict(mode="crossing_frame", k=0, anchor=0, tracks="crossing"),
    "around5":   dict(mode="around_crossing", k=5, anchor=2, tracks="crossing"),
    "uniform10": dict(mode="uniform", k=10, anchor=0, tracks="all"),
    # The denser rungs (20 / 50 / 100 boxes per track): the 10x-boxes gap between uniform10 and all is the only
    # stretch of the box-budget curve that still moves the metric
    "uniform20":  dict(mode="uniform", k=20, anchor=0, tracks="all"),
    "uniform50":  dict(mode="uniform", k=50, anchor=0, tracks="all"),
    "uniform100": dict(mode="uniform", k=100, anchor=0, tracks="all"),
    "all":       dict(mode="all", k=0, anchor=0, tracks="all"),
}


def read_split(path: Path) -> list[str]:
    stems = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("._"):
            continue
        stems.append(line[:-5] if line.endswith(".json") else line)
    return stems


def kenai_clips(cfc26_root: Path, split_keys=SPLIT_KEYS):
    """Yield (split_key, group, stratum, stem) over the 9 CFC26 kenai splits."""
    for split_key in split_keys:
        for group in GROUPS:
            for stratum in STRATA:
                p = cfc26_root / "splits" / f"{group}-stratum{stratum}" / f"{split_key}.txt"
                for stem in read_split(p):
                    yield split_key, group, stratum, stem


def clip_paths(cfc26_root: Path, group: str, stratum: int, stem: str) -> tuple[Path, Path]:
    """(frames_dir, gt_path) for one clip."""
    return (cfc26_root / "frames" / "3_channel" / group / stem,
            cfc26_root / "mot" / f"{group}-stratum{stratum}" / stem / "gt.txt")
