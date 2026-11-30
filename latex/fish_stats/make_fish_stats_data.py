"""Build the canonical CVe event / clip tables for latex/fish_stats.

Population: every clip in Kenai_2021_Full_Season.csv with an CVe count
(total_upstream_count_CVE >= 0 and total_downstream_count_CVE >= 0). Clips with
zero CVe fish have an EMPTY fish_points cell -- they are kept (they are 34 % of
the population and any count-distribution fit must see them).

Time: fish_points[].t is an ARIS *frame index* (see memory note
fish_points_t_is_frame_index); wall-clock seconds = t / frame_rate with the
per-clip native frame_rate from the ARIS sidecar JSON. Clip length
T = num_frames / frame_rate (the sidecar num_frames equals the MP4 nb_frames).

Space: fish_points[].x / .y are pixel coordinates in the MP4 the annotator
clicked on, whose size is (xdim+1) x (ydim+1) of the sidecar; x is the
cross-range (beam) axis, y the range axis with y=0 at y_meter_start (the FAR
edge, e.g. 8.0 m) and y=ydim at y_meter_stop (the NEAR edge, e.g. 3.5 m).
range_m = y_meter_start + (y/ydim) * (y_meter_stop - y_meter_start).

Direction: CVe clicks are 'ltr'/'rtl'; the CSV's upstream_direction says which
screen direction is upstream for that camera ('right' -> ltr is upstream).

Outputs (latex/fish_stats/data/):
  cve_clips.csv    one row per CVe clip   (1,752 expected)
  cve_clicks.csv   one row per CVe click  (27,659 expected)
  build_stats.json counts and consistency checks

Run:
  python latex/fish_stats/make_fish_stats_data.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_DATA, LADS_SCRATCH

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA_ROOT = Path(f"{LADS_DATA}")
CSV_PATH = DATA_ROOT / "annotations" / "Kenai_2021_Full_Season.csv"
ARIS_JSON_ROOT = DATA_ROOT / "aris_jsons"
OUT = HERE / "data"
OUT.mkdir(exist_ok=True)

_NAME_RE = re.compile(r"^([A-Z]{2})_(\d{4}-\d{2}-\d{2})_(\d{2})(\d{2})(\d{2})")


def sidecar(camera: str, video_file: str) -> dict | None:
    p = ARIS_JSON_ROOT / f"Kenai_{camera}_{Path(video_file).stem}_expertgt.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def main() -> None:
    import os
    assert os.path.ismount(str(DATA_ROOT.parent)), f"{LADS_SCRATCH} not mounted"
    df = pd.read_csv(CSV_PATH, low_memory=False)
    cve = df[(df["total_upstream_count_CVE"] >= 0) & (df["total_downstream_count_CVE"] >= 0)].copy()
    stats = {"n_csv_rows": int(len(df)), "n_cve_clips": int(len(cve))}

    clips, events = [], []
    n_missing_sidecar = n_dir_mismatch = n_tot_mismatch = n_t_over_T = 0
    for _, r in cve.iterrows():
        vf = str(r["video_file"])
        m = _NAME_RE.match(vf)
        if not m:
            continue
        prefix, date, hh, mm, ss = m.groups()
        stem = Path(vf).stem
        cam = str(r["camera"])
        sc = sidecar(cam, vf)
        if sc is None or not sc.get("frame_rate"):
            n_missing_sidecar += 1
            continue
        fps = float(sc["frame_rate"])
        nfr = int(sc["additional_metadata"]["num_frames"])
        T = nfr / fps
        xdim, ydim = int(sc["xdim"]), int(sc["ydim"])
        y0, y1 = float(sc["y_meter_start"]), float(sc["y_meter_stop"])
        x0, x1 = float(sc["x_meter_start"]), float(sc["x_meter_stop"])
        up_is_ltr = str(r["upstream_direction"]).strip().lower() == "right"
        pts = json.loads(r["fish_points"]) if isinstance(r["fish_points"], str) and len(r["fish_points"]) > 2 else []
        n_up = n_dn = 0
        for p in pts:
            d = str(p.get("direction", "")).lower()
            is_up = (d == "ltr") == up_is_ltr
            n_up += is_up
            n_dn += (not is_up)
            t = int(p["t"]); x = int(p["x"]); y = int(p["y"])
            t_s = t / fps
            if t_s > T + 1.0:
                n_t_over_T += 1
            events.append(dict(
                clip=stem, camera=cam, t_frame=t, t_s=round(t_s, 4), T_s=round(T, 3), fps=round(fps, 5),
                x=x, y=y, x_frac=round(x / max(xdim, 1), 5), y_frac=round(y / max(ydim, 1), 5),
                range_m=round(y0 + (y / max(ydim, 1)) * (y1 - y0), 4),
                cross_m=round(x0 + (x / max(xdim, 1)) * (x1 - x0), 4),
                click_dir=d, dir="up" if is_up else "dn",
            ))
        su, sd = int(r["total_upstream_count_CVE"]), int(r["total_downstream_count_CVE"])
        if (n_up, n_dn) != (su, sd):
            n_dir_mismatch += 1
        if n_up + n_dn != su + sd:
            n_tot_mismatch += 1
        start = pd.Timestamp(f"{date} {hh}:{mm}:{ss}")
        clips.append(dict(
            clip=stem, camera=cam, prefix=prefix, start=start.isoformat(),
            date=date, hour=int(hh), doy=int(start.dayofyear), week=int(start.isocalendar().week),
            month=int(start.month), fps=round(fps, 5), num_frames=nfr, T_s=round(T, 3),
            clip_minutes_sampled=float(r["clip_minutes_sampled"]) if pd.notna(r["clip_minutes_sampled"]) else np.nan,
            xdim=xdim, ydim=ydim, y_meter_start=y0, y_meter_stop=y1, x_meter_start=x0, x_meter_stop=x1,
            window_start=float(sc.get("window_start", np.nan)), window_length=float(sc.get("window_length", np.nan)),
            upstream_is_ltr=int(up_is_ltr),
            cve_up=su, cve_dn=sd, cve_total=su + sd,
            pts_up=n_up, pts_dn=n_dn, n_points=len(pts),
            adfg_up=int(r["total_expert_reviewed_upstream_count"]), adfg_dn=int(r["total_expert_reviewed_downstream_count"]),
            fcap_flag=int(r["fcap_correction_applied"]), F_marks=int(r["F_observed_small_fish_marks"]),
            expert_up_pc=int(r["extrapolated_expert_upstream_count_per_clip"]),
            expert_dn_pc=int(r["extrapolated_expert_downstream_count_per_clip"]),
        ))
    cdf = pd.DataFrame(clips).sort_values(["camera", "start"]).reset_index(drop=True)
    edf = pd.DataFrame(events).sort_values(["clip", "t_frame"]).reset_index(drop=True)
    cdf.to_csv(OUT / "cve_clips.csv", index=False)
    edf.to_csv(OUT / "cve_clicks.csv", index=False)
    stats.update(dict(
        n_clips_written=int(len(cdf)), n_events_written=int(len(edf)),
        n_missing_sidecar=n_missing_sidecar, n_clips_dir_mismatch=n_dir_mismatch,
        n_clips_total_mismatch=n_tot_mismatch, n_events_t_beyond_T=n_t_over_T,
        n_zero_clips=int((cdf.cve_total == 0).sum()),
        per_camera=cdf.camera.value_counts().to_dict(),
        per_month=cdf.month.value_counts().sort_index().to_dict(),
        T_s_median=float(cdf.T_s.median()), T_s_min=float(cdf.T_s.min()), T_s_max=float(cdf.T_s.max()),
        fps_min=float(cdf.fps.min()), fps_max=float(cdf.fps.max()),
        T_vs_clip_minutes_abs_diff_s_median=float((cdf.T_s - cdf.clip_minutes_sampled * 60).abs().median()),
        fcap_flag=cdf.fcap_flag.value_counts().to_dict(),
    ))
    (OUT / "build_stats.json").write_text(json.dumps(stats, indent=2, default=str))
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    main()
