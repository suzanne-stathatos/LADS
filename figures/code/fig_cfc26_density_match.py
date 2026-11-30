"""Does training density explain the cross-season gap?  (paper fig:cfc26_density_match)

One ADFG-11k counter (10,568 LADS train clips, point loss, r2c cadence, nMAE selection) trained three ways that
differ only in how training clips are drawn each epoch: uniform sampling (adfg11k_count_tailfill), mass-weighted
sampling (e41, w = (1+n)^0.5) and density-matched sampling (e42, draw weights that reproduce CFC26 Kenai train's fish/min
histogram; data/splits/cfc26kenai_density_ref.json). Each is scored on the 2021 LADS v3 test (597 clips,
in-season) and on the CFC26 Kenai 2018 test (247 clips, cross-season, *_on_CFC26kenai_seed* passes). The
in-season reference on 2018 is the shift-matrix cfc26_id counter (3 seeds), as in fig_cross_season.py.

Layout (the user's redesign of 2026-10-27; the bar version it replaces is in git history):
  one panel per test set; one dot per true fish-per-minute bin of tab:density_bins
    x = the bin's true fish per minute  (total true fish / total minutes of its clips)
    y = the fish per minute the counter predicts for the same clips, mean over seeds, whiskers +-1 s.d.
    dot area ~ number of clips in the bin (so the clips-in-bin tick labels are gone); dashed line y = x
  dots of the different arms are dodged a little in x (multiplicative, log axis) so they do not hide each other;
  bins with fewer than MIN_CLIPS = 5 clips are not drawn (CFC26's 1-clip 0-0.5 bin, which also has no true fish, and
  its 4-clip 0.5-2 bin), the same cut the bar version applied to the CFC26 profile.
LADS clips are 600 s. CFC26 clip durations are kymograph width / frame rate exactly as in
eval_count_range_matched.py (the pass CSVs' n_frames column is NOT the kymograph width), cached in
paper/data/cfc26kenai_test_durations.csv for when $LADS_AUX is unreadable.

Seeds are discovered on disk (metrics.json + test_predictions_final.csv). Every number the caption and the text
quote (per-test metrics, per-bin densities and predicted/true ratios) goes to paper/data/<STEM>.json.

Outputs  figures/drafts/<STEM>.png   (--paper: figures/paper/<STEM>.pdf/.png, copy to the paper repo figures/)
         paper/data/<STEM>.json
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_REPO, LADS_WORK

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import fig_2018_to_2021_season as F  # noqa: E402
from paper_style import DATA_DIR, FULL_WIDTH_IN, MODEL_COLORS, PAD_IN, _text_artists, save  # noqa: E402

STEM = "cfc26_density_match"
RUNS = F.LAD / "results" / "training_runs"
# key, legend label, LADS-test run glob, CFC26-Kenai pass glob, colour
# The three counters trained on TailFill counts for the F-cap clips (uniform, mass and density-matched sampling).
ARMS = [
    ("uniform", "uniform sampling", "*_v3_adfg11k_count_tailfill_seed?", "*_v3_adfg11k_count_tailfill_on_CFC26kenai_seed*", MODEL_COLORS["chosen"]),
    ("mass", "mass-weighted sampling", "*_v3_adfg11k_count_tailfill_mass_seed?", "*_v3_adfg11k_count_tailfill_mass_on_CFC26kenai_seed*", MODEL_COLORS["alternative"]),
    ("density", "density-matched sampling", "*_v3_adfg11k_count_tailfill_densitymatch_seed?", "*_v3_adfg11k_count_tailfill_densitymatch_on_CFC26kenai_seed*", MODEL_COLORS["linear"]),
]
# 2026-11-14 (user): the CFC26 counter is drawn in both panels (was 2018 test only) and near-black instead of grey
REF_KEY, REF_LABEL, REF_COL = "cfc26", "CFC26 counter (trained 2018)", "#222222"
TESTS = [("lads", "(a) 2021 test: LADS, 597 clips"), ("cfc26", "(b) 2018 test: CFC26 Kenai, 247 clips")]
EDGES = [0, 0.5, 2, 5, 10, 20, 60]          # true fish per minute: the bins of tab:density_bins
BIN_LABELS = [f"{a:g}–{b:g}" for a, b in zip(EDGES[:-1], EDGES[1:])]
LADS_CLIP_S = 600.0
DUR_CACHE = Path(DATA_DIR) / "cfc26kenai_test_durations.csv"
AX_LIM = (0.05, 60.0)                        # fish per minute, both axes, both panels
DODGE_STEP = 1.16                            # x factor between neighbouring arms of one bin
SIZE_MIN, SIZE_PER_CLIP = 5.0, 0.32          # scatter area (pt^2) = SIZE_MIN + SIZE_PER_CLIP * clips
MIN_CLIPS = 5                                # a bin with fewer clips is not drawn (CFC26: 1 and 4 clips in its two sparsest bins)
TICKS = [0.1, 1, 10]
SIZE_LEGEND = [5, 50, 400]                   # clips


def _seed(d: Path) -> int:
    return int(re.search(r"_seed(\d+)$", d.name).group(1))


def lads_frames(pattern: str, v3: set[str]) -> dict[int, pd.DataFrame]:
    """Landed seeds of one arm on the 597-clip v3 test; a run dir without metrics.json is still training."""
    out = {}
    for d in sorted(RUNS.glob(pattern)):
        p = d / "test_predictions_final.csv"
        if not (d / "metrics.json").is_file() or not p.is_file():
            continue
        df = pd.read_csv(p)
        df = df[df["stem"].isin(v3)]
        assert set(df["stem"]) == v3, f"{d.name}: not the whole v3 test bucket"
        out[_seed(d)] = df
    return out


def cfc26_frames(pattern: str, id_truth: pd.DataFrame | None) -> tuple[dict[int, pd.DataFrame], pd.DataFrame | None]:
    """The same checkpoints' CFC26-Kenai test passes, checked against the ladder's 2018 bucket.

    `id_truth` is the bucket's truth; when the in-season reference run is unreadable (it lives on an external
    drive) the first pass found defines it and every later pass must match."""
    out = {}
    for d in sorted(RUNS.glob(pattern)):
        p = d / "test_predictions_final.csv"
        if not p.is_file():
            continue
        df = F._read(p, False).sort_values("stem")
        t = df.set_index("stem")[["true_up", "true_dn"]]
        if id_truth is None:
            id_truth = t
        assert set(t.index) == set(id_truth.index) and np.allclose(t.loc[id_truth.index], id_truth), \
            f"{d.name}: not the ladder's 2018 bucket"
        out[_seed(d)] = df
    return out, id_truth


def in_season_reference() -> tuple[list[dict], dict[int, pd.DataFrame], pd.DataFrame | None]:
    """CFC26 counter on its own 2018 test, per seed: scored live from F.id_frame when the shift-matrix run root is
    readable (then its per-clip frames also feed panel (b)), else the rows fig_cross_season.py wrote to
    paper/data/cross_season.csv (same source; metrics only, no dot in panel (b))."""
    rows, frames, truth = [], {}, None
    for seed in F.SEEDS:
        try:
            d = F.id_frame("kymograph", seed)
        except Exception as e:  # noqa: BLE001  -- a stale USB mount raises EIO from is_file()
            print(f"  note: in-season CFC26 counter seed {seed} unreadable ({type(e).__name__}: {e})")
            d = None
        if d is None:
            continue
        d = d.sort_values("stem")
        if truth is None:
            truth = d.set_index("stem")[["true_up", "true_dn"]]
        frames[seed] = d
        rows.append(dict(arm=REF_KEY, test="cfc26", seed=seed, **F.score(d)))
    if not rows:
        cs = pd.read_csv(Path(DATA_DIR) / "cross_season.csv")
        cs = cs[cs["train"].str.contains("2018") & cs["test"].str.startswith("2018 test")]
        print(f"  in-season CFC26 counter taken from paper/data/cross_season.csv ({len(cs)} seeds)")
        for r in cs.itertuples():
            rows.append(dict(arm=REF_KEY, test="cfc26", seed=int(r.seed), nMNE_up=float(r.nMNE_up),
                             nMANE=float(r.nMANE), nMAE=float(r.nMAE)))
    return rows, frames, truth


def cfc26_durations(stems) -> pd.Series:
    """stem -> seconds for the 2018 test clips: kymograph width / frame rate, as eval_count_range_matched.py and
    fig_cfc26_kymograph_gallery.py define it. Read from the cache when the drive is unreadable."""
    stems = sorted(set(stems))
    try:
        from PIL import Image
        import fig_cfc26_kymograph_gallery as G
        _, fps_map = G.load_crossings()
        dur = {}
        for stem in stems:
            m = G._STEM_RE.match(stem)
            cam = m.group("cam")
            fps = fps_map.get(stem) or G.sidecar_fps(stem, G.CAM_TO_GROUP[cam], m)
            dur[stem] = Image.open(G.KYMO_ROOT / cam / f"{stem}_xt.png").size[0] / fps
        s = pd.Series(dur, name="dur_s").rename_axis("stem")
        DUR_CACHE.parent.mkdir(parents=True, exist_ok=True)
        s.to_csv(DUR_CACHE)
        print(f"  CFC26 durations from kymographs ({len(s)} clips, cached to {DUR_CACHE.name})")
    except Exception as e:  # noqa: BLE001
        print(f"  note: CFC26 kymographs unreadable ({type(e).__name__}: {e}); durations from {DUR_CACHE.name}")
        s = pd.read_csv(DUR_CACHE).set_index("stem")["dur_s"]
    missing = set(stems) - set(s.index)
    assert not missing, f"no duration for {len(missing)} CFC26 test clips, e.g. {sorted(missing)[:3]}"
    return s


def density_rows(arm: str, test: str, seed: int, df: pd.DataFrame, dur_s: pd.Series | float) -> list[dict]:
    """Per true-fish/min bin: clips, minutes, true and predicted fish, true and predicted fish per minute."""
    d = df.copy()
    d["minutes"] = (d["stem"].map(dur_s) if isinstance(dur_s, pd.Series) else dur_s) / 60.0
    assert d["minutes"].notna().all()
    d["rate"] = (d.true_up + d.true_dn) / d["minutes"]
    d["bin"] = pd.cut(d["rate"], EDGES, right=False, labels=BIN_LABELS)
    rows = []
    for b, g in d.groupby("bin", observed=False):
        if not len(g):
            continue
        mins, tf, pf = float(g["minutes"].sum()), float((g.true_up + g.true_dn).sum()), float((g.pred_up + g.pred_dn).sum())
        rows.append(dict(arm=arm, test=test, seed=seed, bin=str(b), clips=int(len(g)), minutes=mins, true_fish=tf,
                         pred_fish=pf, true_rate=tf / mins, pred_rate=pf / mins))
    return rows


V3_SPLIT_LOCAL = Path(f"{LADS_WORK}/lad_test_stage/splits/daysplit_seed42.json")   # scp of the HPC copy, 2026-10-27


def v3_test_stems() -> set[str]:
    """The 597-clip v3 test bucket; data/splits lives on big-fish, so fall back to the local copy when it is down."""
    try:
        return F.v3_test_stems()
    except OSError as e:
        print(f"  note: {F.V3_SPLIT} unreadable ({e.strerror}); using {V3_SPLIT_LOCAL}")
        return {r["video_file"].rsplit(".", 1)[0] for r in json.loads(V3_SPLIT_LOCAL.read_text())["test"]}


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    v3 = v3_test_stems()
    ref_rows, ref_frames, id_truth = in_season_reference()
    rows, dens = [], []
    cfc_passes: dict[str, dict[int, pd.DataFrame]] = {}
    for key, _label, lads_pat, cfc_pat, _col in ARMS:
        for seed, df in lads_frames(lads_pat, v3).items():
            rows.append(dict(arm=key, test="lads", seed=seed, **F.score(df)))
            dens += density_rows(key, "lads", seed, df, LADS_CLIP_S)
        cfc_passes[key], id_truth = cfc26_frames(cfc_pat, id_truth)
        for seed, df in cfc_passes[key].items():
            rows.append(dict(arm=key, test="cfc26", seed=seed, **F.score(df)))
    rows += ref_rows
    cfc_passes[REF_KEY] = ref_frames
    for seed in F.SEEDS:        # the CFC26 counter on the 2021 test (the 2018 -> 2021 cell of fig:cross_season)
        df = F.ood_frame("kymograph", seed, v3)
        if df is not None:
            rows.append(dict(arm=REF_KEY, test="lads", seed=seed, **F.score(df)))
            dens += density_rows(REF_KEY, "lads", seed, df, LADS_CLIP_S)
    stems = {s for passes in cfc_passes.values() for df in passes.values() for s in df["stem"]}
    if stems:
        dur = cfc26_durations(stems)
        for key, passes in cfc_passes.items():
            for seed, df in passes.items():
                dens += density_rows(key, "cfc26", seed, df, dur)
    return pd.DataFrame(rows), pd.DataFrame(dens)


def summarise(dens: pd.DataFrame) -> pd.DataFrame:
    """One row per (test, arm, bin): the bin's true rate, the predicted rate's mean/sd over seeds, clips."""
    g = dens.groupby(["test", "arm", "bin"], observed=True)
    out = g.agg(clips=("clips", "first"), minutes=("minutes", "first"), true_fish=("true_fish", "first"),
                true_rate=("true_rate", "first"), pred_rate=("pred_rate", "mean"), n_seeds=("pred_rate", "size"),
                pred_rate_sd=("pred_rate", lambda v: float(v.std(ddof=1)) if len(v) > 1 else np.nan)).reset_index()
    assert (g["true_rate"].nunique() == 1).all(), "true rate differs between seeds of one arm"
    out["ratio"] = out.pred_rate / out.true_rate
    return out


def draw_panel(ax, S: pd.DataFrame, test: str, title: str, arms: list[tuple[str, str]]) -> None:
    n = len(arms)
    for i, (key, col) in enumerate(arms):
        a = S[(S.test == test) & (S.arm == key) & (S.clips >= MIN_CLIPS)].sort_values("true_rate")
        if not len(a):
            continue
        x = a.true_rate * DODGE_STEP ** (i - (n - 1) / 2)
        ax.errorbar(x, a.pred_rate, yerr=a.pred_rate_sd.fillna(0), fmt="none", ecolor=col, elinewidth=0.9,
                    capsize=2.5, capthick=0.9, zorder=3)
        ax.scatter(x, a.pred_rate, s=SIZE_MIN + SIZE_PER_CLIP * a.clips, color=col, edgecolor="black",
                   linewidth=0.5, alpha=0.85, zorder=4)
    for e in EDGES[1:-1]:
        ax.axvline(e, color="0.82", lw=0.6, ls=":", zorder=0)
    ax.plot(AX_LIM, AX_LIM, "--", color="black", lw=0.8, zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(AX_LIM)
    ax.set_ylim(AX_LIM)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_ticks(TICKS)
        axis.set_ticklabels([f"{t:g}" for t in TICKS])
    ax.set_aspect("equal")
    ax.set_xlabel("true fish per minute")
    ax.set_ylabel("predicted fish per minute")
    ax.set_title(title)


def legend_handles(present: set[str]) -> list:
    hs = [Line2D([], [], ls="", marker="o", color=c, markeredgecolor="black", markeredgewidth=0.5, markersize=7, label=lab)
          for k, lab, _lp, _cp, c in ARMS if k in present]
    if REF_KEY in present:
        hs.append(Line2D([], [], ls="", marker="o", color=REF_COL, markeredgecolor="black", markeredgewidth=0.5,
                         markersize=7, label=REF_LABEL))
    hs.append(Line2D([], [], ls="--", color="black", lw=0.8, label="predicted = true"))
    for c in SIZE_LEGEND:
        hs.append(Line2D([], [], ls="", marker="o", color="white", markeredgecolor="black", markeredgewidth=0.5,
                         markersize=np.sqrt(SIZE_MIN + SIZE_PER_CLIP * c), label=f"{c} clips in bin" if c == SIZE_LEGEND[0] else f"{c} clips"))
    return hs


def write_json(tab: pd.DataFrame, S: pd.DataFrame) -> dict:
    out = {"seeds": {}, "by_test": {}, "density_by_bin": {}, "bins_fish_per_min": EDGES, "lads_clip_s": LADS_CLIP_S,
           "cfc26_test_minutes": float(S[S.test == "cfc26"].groupby("bin", observed=True).minutes.first().sum()) if (S.test == "cfc26").any() else None}
    for (arm, test), g in tab.groupby(["arm", "test"]):
        out["seeds"][f"{arm}/{test}"] = sorted(int(s) for s in g.seed)
        out["by_test"][f"{arm}/{test}"] = {m: dict(mean=float(g[m].mean()), sd=float(g[m].std(ddof=1)) if len(g) > 1 else None, n=int(len(g)))
                                          for m in ("nMNE_up", "nMANE", "nMAE")}
    for r in S.itertuples():
        out["density_by_bin"][f"{r.test}/{r.arm}/{r.bin}"] = dict(
            clips=int(r.clips), minutes=float(r.minutes), true_fish=float(r.true_fish), true_rate=float(r.true_rate),
            pred_rate=float(r.pred_rate), pred_rate_sd=None if pd.isna(r.pred_rate_sd) else float(r.pred_rate_sd),
            ratio=float(r.ratio), n_seeds=int(r.n_seeds))
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    (Path(DATA_DIR) / f"{STEM}.json").write_text(json.dumps(out, indent=1))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", action="store_true", help="write figures/paper/ instead of figures/drafts/")
    args = ap.parse_args()
    tab, dens = load()
    S = summarise(dens)
    out = write_json(tab, S)
    print("seeds found:", out["seeds"])
    for k, v in out["by_test"].items():
        print(f"  {k:<16} " + "  ".join(f"{m} {d['mean']:+.3f}" + (f"±{d['sd']:.3f}" if d['sd'] is not None else "") for m, d in v.items()))
    for test, _t in TESTS:
        print(f"  --- {test}: predicted / true fish per minute by bin (mean over seeds ± sd) ---")
        for b in BIN_LABELS:
            parts = []
            for key in [k for k, *_ in ARMS] + [REF_KEY]:
                r = S[(S.test == test) & (S.arm == key) & (S.bin == b)]
                if len(r):
                    r = r.iloc[0]
                    parts.append(f"{key} {r.pred_rate:6.3f}±{0 if pd.isna(r.pred_rate_sd) else r.pred_rate_sd:.3f} (x{r.ratio:.2f})")
            if parts:
                r0 = S[(S.test == test) & (S.bin == b)].iloc[0]
                print(f"  {b:>7} {int(r0.clips):4d} clips, true {r0.true_rate:7.3f}:  " + "  ".join(parts))

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.6), layout="constrained")
    present = set(S.arm)
    arm_cols = [(k, c) for k, _l, _lp, _cp, c in ARMS if k in present]
    for ax, (test, title) in zip(axes, TESTS):
        draw_panel(ax, S, test, title, arm_cols + ([(REF_KEY, REF_COL)] if REF_KEY in set(S[S.test == test].arm) else []))
    fig.legend(handles=legend_handles(present), loc="outside lower center", ncol=4)
    if args.paper:
        save(fig, STEM, FULL_WIDTH_IN)
    else:
        out_png = Path(f"{LADS_REPO}/figures/drafts") / f"{STEM}.png"
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.canvas.draw()
        fig.savefig(out_png, bbox_inches="tight", pad_inches=PAD_IN, dpi=250, bbox_extra_artists=_text_artists(fig))
        bb = fig.get_tightbbox(fig.canvas.get_renderer(), bbox_extra_artists=_text_artists(fig))
        print(f"wrote {out_png}  (prints at {FULL_WIDTH_IN / (bb.width + 2 * PAD_IN):.2f}x of full width)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
