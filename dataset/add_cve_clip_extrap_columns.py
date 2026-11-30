"""Add CVe-parallel F-cap extrapolation columns to Kenai_2021_Full_Season.csv.

For every clip where fcap_correction_applied == 1, write TWO sets of CVe
F-cap-adjusted columns side by side — one anchored to the expert's t_5,
one anchored to CVe's own t_5 — so downstream variance analyses can compare
the two windowing choices.

(A) Expert-t_5 window  (apples-to-apples with the expert protocol):
    take t_5^expert = time of the 5th small-fish mark in the ADFG header,
    count CVe clicks that fall inside [0, t_5^expert], scale by
    clip_duration / t_5^expert.

      t_5_sec = min(small_mark_times_sec_from_ADFG[F_CAP - 1], clip_duration_sec)
      factor  = clip_duration_sec / t_5_sec            # >= 1 by construction
      cve_up_in_window = # CVe clicks with t / native_fps <= t_5_sec, dir=up
      cve_dn_in_window = # CVe clicks with t / native_fps <= t_5_sec, dir=dn
      cve_clip_upstream_extrap   = round(cve_up_in_window * factor)
      cve_clip_downstream_extrap = round(cve_dn_in_window * factor)

(B) CVe-t_5 window  (what would CVe report if it cap-quit at its own pace):
    take t_5^cve = time of the 5th CVe click (sorted by frame index),
    count the first 5 CVe clicks split by direction, scale by
    clip_duration / t_5^cve.

      t_5_cve_sec = min(sorted(pts_by_t)[F_CAP-1]["t"] / native_fps, clip_duration_sec)
      factor_cve  = clip_duration_sec / t_5_cve_sec    # >= 1 by construction
      first5 = sorted(pts_by_t)[:F_CAP]
      cve_up_first5 = # first5 with direction=up
      cve_dn_first5 = # first5 with direction=dn
      cve_clip_upstream_extrap_cve_t5   = round(cve_up_first5 * factor_cve)
      cve_clip_downstream_extrap_cve_t5 = round(cve_dn_first5 * factor_cve)

    Note: CVe doesn't classify fish length, so the CVe t_5 is the 5th click
    of any kind, not the 5th in-window fish. This is the "honest CVe-only"
    counterfactual: what would have happened if an CVe annotator obeyed
    the same F-cap protocol as the expert but using their own pace.

`native_fps` is read per-clip from the ARIS sidecar JSON (frame_rate field),
which is ~7–15 fps. NOT the MP4 playback fps (30) — the encode re-times the
clip and t/30 is video-playback-seconds, not the wall-clock seconds the
expert's ADFG HH:MM:SS column uses. See aris_jsons/Kenai_<cam>_<stem>_expertgt.json.

For non-F-cap clips, pass raw CVe totals through unchanged for BOTH variants:
  cve_clip_upstream_extrap        = cve_clip_upstream_extrap_cve_t5   = total_upstream_count_CVE
  cve_clip_downstream_extrap      = cve_clip_downstream_extrap_cve_t5 = total_downstream_count_CVE

See fcap_extrapolation_math.md for the full derivation.

Backs up the CSV before writing.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1]))
from paths import LADS_DATA, LADS_REPO

import csv
import datetime as _dt
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset.add_fcap_corrected_columns import is_small  # noqa: E402

CSV_PATH = Path(f"{LADS_DATA}/annotations/Kenai_2021_Full_Season.csv")
SAMPLES_ROOT = Path(f"{LADS_REPO}/results/kenai_samples")
ARIS_JSON_ROOT = Path(f"{LADS_DATA}/aris_jsons")

UNKNOWN = -1
F_CAP = 5  # number of unique frames to use as the CVe F-window

# fish_points[].t is an ARIS *frame index*. Inspect_ui captures it as
# Math.round(v.currentTime * 30) against an MP4 encoded at 30 fps from
# ARIS frames captured at ~7–15 fps. To get the wall-clock seconds the
# expert uses (ADFG HH:MM:SS), divide by the per-clip native ARIS fps from
# the sidecar JSON — NOT by 30. Using 30 would put CVe time on a sped-up
# playback timeline that is 3–4x off from the ADFG header timeline.

NEW_COLS = [
    "cve_clip_upstream_extrap",
    "cve_clip_downstream_extrap",
    "cve_clip_upstream_extrap_cve_t5",
    "cve_clip_downstream_extrap_cve_t5",
]

_TOTAL_TIME_RE = re.compile(r"^\s*Total Time\s*=\s*(\d+):(\d+):(\d+)")
_MARK_RE = re.compile(
    r"^\s*\d+\s+\d+\s+\d+\s+(Up|Dn|Down|Up\?|Dn\?)\s+"
    r"\S+\s+\S+\s+(\S+)\s+\S+\s+\S+\s+\S+\s+(\d\d):(\d\d):(\d\d)"
)
_ARIS_NAME_RE = re.compile(
    r"^[A-Z]{2}_\d{4}-\d{2}-\d{2}_(\d{2})(\d{2})(\d{2})\.aris$"
)


def clip_start_s_from_aris_name(name: str) -> int | None:
    m = _ARIS_NAME_RE.match(name or "")
    if not m:
        return None
    h, mi, s = m.groups()
    return int(h) * 3600 + int(mi) * 60 + int(s)


def _hms_to_s(h: str, m: str, s: str) -> int:
    return int(h) * 3600 + int(m) * 60 + int(s)


def _i(s):
    try:
        return int((s or "").strip())
    except (TypeError, ValueError):
        return None


def parse_adfg_small_marks(
    path: Path, clip_start_s: int | None = None
) -> tuple[int | None, list[int]]:
    """Return (total_clip_seconds, [t_ms_from_clip_start, ...] for 40-75 cm marks).

    When `clip_start_s` (seconds since midnight, from the .aris filename) is
    given, mark times are anchored to that. Otherwise falls back to
    first-mark-as-origin.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    total_s = None
    abs_all = []
    abs_smalls = []
    for ln in text.splitlines():
        if total_s is None:
            mt = _TOTAL_TIME_RE.match(ln)
            if mt:
                total_s = _hms_to_s(*mt.groups())
                continue
        m = _MARK_RE.match(ln)
        if m:
            d, length, hh, mm, ss = m.groups()
            try:
                L = float(length)
            except ValueError:
                continue
            t_abs = _hms_to_s(hh, mm, ss)
            abs_all.append(t_abs)
            # Canonical size classification lives in
            # dataset/add_fcap_corrected_columns.py -- L == 0 (marked but
            # never measured) counts as SMALL.
            if is_small(L):
                abs_smalls.append(t_abs)
    if not abs_all:
        return total_s, []
    if clip_start_s is None:
        clip_start_s = min(abs_all)
    small_ts_ms = []
    for t_abs in abs_smalls:
        delta = t_abs - clip_start_s
        if delta < 0:
            delta += 24 * 3600
        small_ts_ms.append(delta * 1000)
    return total_s, small_ts_ms


def build_adfg_index() -> dict[str, Path]:
    out: dict[str, Path] = {}
    for p in SAMPLES_ROOT.rglob("FCe_*.txt"):
        out.setdefault(p.name, p)
    return out


def native_fps_for(camera: str, video_file: str) -> float | None:
    """Read ARIS native frame_rate from the per-clip sidecar JSON.
    Returns None when the sidecar is missing or malformed; callers must
    pass-through the CVe raw totals when this is None."""
    p = ARIS_JSON_ROOT / f"Kenai_{camera}_{Path(video_file).stem}_expertgt.json"
    if not p.exists():
        return None
    try:
        meta = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    fr = meta.get("frame_rate")
    try:
        fr = float(fr)
    except (TypeError, ValueError):
        return None
    return fr if fr > 0 else None


def cve_to_up_dn(upstream_direction: str) -> tuple[str, str]:
    """Return (upstream_token, downstream_token) for ltr/rtl mapping."""
    d = (upstream_direction or "").strip().lower()
    if d == "right":
        return "ltr", "rtl"
    if d == "left":
        return "rtl", "ltr"
    return "", ""


def main() -> int:
    print(
        "RETIRED (2026-08-07): this script applied the F-cap extrapolation to\n"
        "CVe click counts. CVe is ground truth and must not be transformed, so\n"
        "the cve_clip_*_extrap columns were removed from the dataset by\n"
        "dataset/drop_cve_derived_columns.py and are not regenerated.\n"
        "The CVe click timestamps were never fit for this anyway -- reviewers\n"
        "click in bursts on a paused frame, so the window is workflow-driven\n"
        "(one clip with CVe truth 837 extrapolated to 60,384).\n"
        "Kept for reference only; delete the guard to run it.",
        file=sys.stderr)
    return 2


def _retired_main() -> int:
    if not CSV_PATH.exists():
        print(f"ERR: {CSV_PATH} not found", file=sys.stderr)
        return 1

    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = CSV_PATH.with_suffix(f".csv.bak.{stamp}")
    shutil.copy2(CSV_PATH, backup)
    print(f"backed up to {backup}")

    print("indexing ADFG files...", flush=True)
    idx = build_adfg_index()
    print(f"  {len(idx)} unique ADFG filenames")

    with CSV_PATH.open() as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        old_fields = list(reader.fieldnames or [])

    new_fields = list(old_fields)
    for c in NEW_COLS:
        if c not in new_fields:
            new_fields.append(c)

    n_extrap = n_pass_through = n_applied_no_adfg = n_applied_no_window = 0
    n_applied_no_sidecar = 0
    n_cve_t5_extrap = n_cve_t5_no_pts = 0
    for row in rows:
        cve_up = _i(row.get("total_upstream_count_CVE"))
        cve_dn = _i(row.get("total_downstream_count_CVE"))
        applied = _i(row.get("fcap_correction_applied"))

        # Default: pass CVe raw through unchanged when extrapolation isn't needed.
        out_up = cve_up if cve_up is not None else UNKNOWN
        out_dn = cve_dn if cve_dn is not None else UNKNOWN
        out_up_cve_t5 = out_up
        out_dn_cve_t5 = out_dn

        # Only extrapolate cap-hit clips that have CVe annotation; otherwise
        # pass the CVe sentinel (-1) through so downstream code can keep
        # distinguishing "no CVe data" from "CVe data extrapolates to 0".
        has_cve = (cve_up is not None and cve_up >= 0) or \
                  (cve_dn is not None and cve_dn >= 0)
        if applied == 1 and has_cve:
            atf = (row.get("associated_text_file") or "").strip()
            path = idx.get(atf) if atf else None
            if path is None:
                n_applied_no_adfg += 1
            else:
                clip_start_s = clip_start_s_from_aris_name(row.get("video_file") or "")
                total_s, small_ts_ms = parse_adfg_small_marks(
                    path, clip_start_s=clip_start_s
                )
                native_fps = native_fps_for(
                    row.get("camera") or "", row.get("video_file") or ""
                )
                if not total_s or len(small_ts_ms) < F_CAP:
                    n_applied_no_window += 1
                elif native_fps is None:
                    n_applied_no_sidecar += 1
                else:
                    # Expert's F-cap window: take t_5 from the 5th small-fish
                    # mark in the ADFG, apply the same factor to CVe clicks
                    # inside that window. parse_adfg returns chronological
                    # order; sort defensively against malformed files.
                    # Window capped at the reviewed duration so factor >= 1:
                    # when the 5th mark is timestamped after Total Time, an
                    # unclamped factor < 1 would scale the in-window clicks
                    # DOWN, reporting fewer fish than were actually clicked.
                    small_ts_sec = sorted(t / 1000.0 for t in small_ts_ms)
                    t_5_sec = min(max(small_ts_sec[F_CAP - 1], 1.0 / native_fps),
                                  float(total_s))
                    factor = total_s / t_5_sec
                    # CVe click times: t is an ARIS frame index, so its
                    # wall-clock "seconds from clip start" = t / native_fps.
                    t_5_frames_threshold = t_5_sec * native_fps

                    try:
                        pts = json.loads(row.get("fish_points") or "[]")
                    except json.JSONDecodeError:
                        pts = []
                    up_tok, dn_tok = cve_to_up_dn(row.get("upstream_direction", ""))

                    # (A) Expert-t_5 window
                    cve_up_win = cve_dn_win = 0
                    for p in pts:
                        try:
                            t = int(p.get("t", 0))
                        except (TypeError, ValueError):
                            continue
                        if t > t_5_frames_threshold:
                            continue
                        d = (p.get("direction") or "").strip().lower()
                        if d == up_tok:
                            cve_up_win += 1
                        elif d == dn_tok:
                            cve_dn_win += 1
                    out_up = round(cve_up_win * factor)
                    out_dn = round(cve_dn_win * factor)
                    n_extrap += 1

                    # (B) CVe-t_5 window: CVe cap-quits at its own 5th click.
                    # Sort all clicks with a valid t; take the 5th click's t
                    # as the window endpoint. The first 5 sorted clicks ARE
                    # the window contents (modulo direction classification).
                    pts_sorted = []
                    for p in pts:
                        try:
                            pts_sorted.append((int(p["t"]), p))
                        except (TypeError, ValueError, KeyError):
                            continue
                    pts_sorted.sort(key=lambda kv: kv[0])
                    if len(pts_sorted) < F_CAP:
                        n_cve_t5_no_pts += 1
                    else:
                        t5_cve_frame = pts_sorted[F_CAP - 1][0]
                        t5_cve_sec = min(max(t5_cve_frame / native_fps,
                                             1.0 / native_fps), float(total_s))
                        factor_cve = total_s / t5_cve_sec  # >= 1
                        first5 = [p for _, p in pts_sorted[:F_CAP]]
                        cve_up_first5 = sum(
                            1 for p in first5
                            if (p.get("direction") or "").strip().lower() == up_tok
                        )
                        cve_dn_first5 = sum(
                            1 for p in first5
                            if (p.get("direction") or "").strip().lower() == dn_tok
                        )
                        out_up_cve_t5 = round(cve_up_first5 * factor_cve)
                        out_dn_cve_t5 = round(cve_dn_first5 * factor_cve)
                        n_cve_t5_extrap += 1
        else:
            n_pass_through += 1

        row["cve_clip_upstream_extrap"] = out_up
        row["cve_clip_downstream_extrap"] = out_dn
        row["cve_clip_upstream_extrap_cve_t5"] = out_up_cve_t5
        row["cve_clip_downstream_extrap_cve_t5"] = out_dn_cve_t5

    tmp = CSV_PATH.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=new_fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(CSV_PATH)

    print(f"wrote {CSV_PATH} ({len(rows)} rows, {len(new_fields)} columns)")
    print(f"  expert-t5 extrap applied:                                 {n_extrap}")
    print(f"  CVe-t5 extrap applied (also requires >= 5 CVe clicks):    {n_cve_t5_extrap}")
    print(f"    of which fewer than 5 CVe clicks (pass-through):        {n_cve_t5_no_pts}")
    print(f"  pass-through (fcap_correction_applied != 1):              {n_pass_through}")
    print(f"  fcap=1 but no local ADFG (passed CVe raw through):         {n_applied_no_adfg}")
    print(f"  fcap=1 but no parseable F-window (passed CVe raw through):{n_applied_no_window}")
    print(f"  fcap=1 but no ARIS sidecar fps (passed CVe raw through):  {n_applied_no_sidecar}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
