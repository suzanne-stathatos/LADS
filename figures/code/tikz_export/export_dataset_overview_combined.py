"""Data tables for the TikZ version of fig:data_overview (figures/tikz/dataset_overview_combined.tex).

Replaces the drawing of fig2_dataset_overview.py build_combined(); the numbers come from that script's own
loaders and panel logic (load, load_sizes, the cached frame-rate table), nothing is drawn or saved here.

  dataset_overview_combined_cameras.dat        (a), (d): clips and estimated TB per camera
  dataset_overview_combined_counts.dat         (b): all clips / ADFG count (with its F-cap-hit part) / CVe clicks
  dataset_overview_combined_hist_raw.dat       (c): raw ADFG histogram as one outline in log10 coordinates, the
                                               zero-fish bar first; it runs along FLOOR between non-empty bins
  dataset_overview_combined_hist_tailfill.dat  (c): TailFill histogram as one step outline (+ the zero-fish bar)
  dataset_overview_combined_fps.dat            (e): share of each camera's clips per nearest-fps bin, with the
                                               "Greys" cell colour matplotlib drew (vmin 0, vmax 115)

pgfplots has no way to put a "0" on a log axis, so (c) is exported in log10 units (x = log10 fish, y = log10
clips) and the TikZ file places the decade ticks by hand. Empty bins get y = FLOOR, below the axis, and are clipped.

    python figures/code/tikz_export/export_dataset_overview_combined.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[3]))
from paths import LADS_PAPER

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fig2_dataset_overview as F  # noqa: E402  (import only: main() is never called)
from paper_style import CAMERA_ORDER, CAMERA_SHORT  # noqa: E402

import matplotlib  # noqa: E402

OUT = Path(f"{LADS_PAPER}/figures/tikz/data")
STEM = "dataset_overview_combined"
FLOOR = np.log10(F.Y_MIN_C) - 1.0          # where an empty bin sits: below the axis, clipped


def main() -> int:
    df = F.load()
    sizes = json.loads(F.SIZE_CACHE.read_text())
    fr = pd.read_csv(F.FPS_CACHE)            # read-only: never rebuild the cache from here
    assert fr["video_file"].fillna("").tolist() == df["video_file"].fillna("").tolist(), "fps cache != CSV"
    ref = json.loads(F.NUMBERS_OUT.read_text())

    # (a), (d)
    clips = df["camera"].value_counts().reindex(CAMERA_ORDER).fillna(0).astype(int)
    gb = pd.Series(sizes["per_camera_gb_estimated"]).reindex(CAMERA_ORDER).fillna(0)
    assert {c: int(clips[c]) for c in CAMERA_ORDER} == ref["a_clips_per_camera"]["per_camera_clips"]
    with open(OUT / f"{STEM}_cameras.dat", "w") as fh:
        fh.write("i cam clips tb\n")
        for i, c in enumerate(CAMERA_ORDER):
            fh.write(f"{i} {CAMERA_SHORT[c]} {int(clips[c])} {gb[c] / 1000:.4f}\n")

    # (b)
    d = F._counts(df)
    for k in ("n_clips", "n_has_expert", "n_has_cve", "n_fcap_hit"):
        assert d[k] == ref["b_clips_with_counts"][k], k
    n = d["n_clips"]
    with open(OUT / f"{STEM}_counts.dat", "w") as fh:
        fh.write("i bar n nhit pct\n")
        for i, (name, v, hit) in enumerate([("all", n, 0), ("adfg", d["n_has_expert"], d["n_fcap_hit"]),
                                            ("cve", d["n_has_cve"], 0)]):
            pct = "100" if v == n else f"{100 * v / n:.1f}"
            fh.write(f"{i} {name} {v} {hit} {pct}\n")

    # (c)  exactly panel_fish_hist: 45 log-spaced edges from 1 to the largest count, zero-fish clips as one bar
    expert = df[df["has_expert"]]
    raw, cor = expert["expert_total"], expert["expert_total_fcap"]
    n_zero = int((raw == 0).sum())
    assert n_zero == int((cor == 0).sum()) == ref["c_fish_hist"]["n_zero_fish"]
    bins = np.logspace(0, np.log10(max(raw.max(), cor.max())), 45)
    h_raw, _ = np.histogram(raw[raw > 0], bins=bins)
    h_cor, _ = np.histogram(cor[cor > 0], bins=bins)
    assert h_raw.sum() == (raw > 0).sum()
    # TailFill counts are not whole numbers; any in (0, 1) fall left of the first edge, as in ax.hist
    n_lost = int((cor > 0).sum() - h_cor.sum())
    lb = np.log10(bins)
    z0, z1 = np.log10(F.X_ZERO) - F.HALF_W_DEC, np.log10(F.X_ZERO) + F.HALF_W_DEC

    def box(fh, x0, x1, cnt):
        y = np.log10(cnt)
        for x, yy in ((x0, FLOOR), (x0, y), (x1, y), (x1, FLOOR)):
            fh.write(f"{x:.5f} {yy:.5f}\n")

    with open(OUT / f"{STEM}_hist_raw.dat", "w") as fh:
        fh.write("x y\n")
        box(fh, z0, z1, n_zero)
        for k, cnt in enumerate(h_raw):
            if cnt > 0:
                box(fh, lb[k], lb[k + 1], cnt)
    with open(OUT / f"{STEM}_hist_tailfill.dat", "w") as fh:
        fh.write("x y\n")
        box(fh, z0, z1, n_zero)
        fh.write(f"{lb[0]:.5f} {FLOOR:.5f}\n")
        for k, cnt in enumerate(h_cor):
            y = np.log10(cnt) if cnt > 0 else FLOOR
            fh.write(f"{lb[k]:.5f} {y:.5f}\n{lb[k + 1]:.5f} {y:.5f}\n")
        fh.write(f"{lb[-1]:.5f} {FLOOR:.5f}\n")

    # (e)  exactly panel_frame_rate: nearest whole fps (10.64 -> 10), whole percents by largest remainder
    ok = fr.dropna(subset=["frame_rate"]).copy()
    ok["fps_bin"] = ok["frame_rate"].round().astype(int).clip(upper=10)
    rates = sorted(ok["fps_bin"].unique())
    share = np.zeros((len(rates), len(CAMERA_ORDER)))
    for j, cam in enumerate(CAMERA_ORDER):
        v = ok.loc[ok["camera"] == cam, "fps_bin"]
        for i, r in enumerate(rates):
            share[i, j] = 100 * (v == r).mean()
    shown = np.zeros_like(share, dtype=int)
    for j in range(len(CAMERA_ORDER)):
        col = share[:, j]
        base = np.floor(col).astype(int)
        for i in np.argsort(-(col - base))[:int(round(col.sum())) - int(base.sum())]:
            base[i] += 1
        shown[:, j] = base
        assert shown[:, j].sum() == 100
    cmap = matplotlib.colormaps["Greys"]
    with open(OUT / f"{STEM}_fps.dat", "w") as fh:
        fh.write("i j fps cam share shown r g b white\n")
        for i, r in enumerate(rates):
            for j, cam in enumerate(CAMERA_ORDER):
                assert abs(share[i, j] - ref["supp_b_frame_rate"]["fps_bin_share_pct"][cam][str(r)]) < 0.006
                rgb = cmap(share[i, j] / 115)[:3]
                fh.write(f"{i} {j} {r} {CAMERA_SHORT[cam]} {share[i, j]:.2f} {shown[i, j]} "
                         f"{rgb[0]:.4f} {rgb[1]:.4f} {rgb[2]:.4f} {int(share[i, j] > 55)}\n")
    print(f"wrote {OUT}/{STEM}_{{cameras,counts,hist_raw,hist_tailfill,fps}}.dat")
    print(f"  (c): {len(bins) - 1} bins, {int((h_raw > 0).sum())} non-empty raw, zero-fish {n_zero:,}; "
          f"rates {rates}; TailFill clips in (0, 1) outside the bins: {n_lost}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
