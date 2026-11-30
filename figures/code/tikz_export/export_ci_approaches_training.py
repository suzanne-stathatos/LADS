"""Data tables for the TikZ version of fig:ci_approaches_training (figures/tikz/ci_approaches_training.tex).

Replaces the drawing of fig_ci_approaches.draw_training (figures/ci-approaches-training.pdf). Everything it draws
is in paper/data/fig_ci_approaches.json (training_per_seed: upstream nMNE of every seed on the whole test set, on
the F-capped test clips and on the others). As in draw_training, only kept (non-collapsed) seeds of the five
ADFG-11k arms are used, a bar is the mean over them, and the dots get the same horizontal jitter
(numpy default_rng(0), uniform(-0.13, 0.13), drawn in the order draw_training draws them).

Writes (paper repo, figures/tikz/data/):
  ci_approaches_training_bars.dat    one row per F-cap label (slot 0-4, the order of the figure):
                                     key, slot, all, fcap, other (mean nMNE upstream), n_seeds
  ci_approaches_training_seeds.dat   one row per kept seed: slot, seed, x_all / all, x_fcap / fcap, x_other / other
                                     (x_* = slot + jitter)
  ci_approaches_training_meta.tex    y limits and the clip counts of the two groups

Run:  python figures/code/tikz_export/export_ci_approaches_training.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[3]))
from paths import LADS_PAPER, LADS_REPO

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(f"{LADS_REPO}/paper/data/fig_ci_approaches.json")
OUT = Path(f"{LADS_PAPER}/figures/tikz/data")
STEM = "ci_approaches_training"
# the ADFG-11k arms in the order of fig_ci_approaches.ARMS
ORDER = [("none", "adfg11k_count_ttf"), ("clustered_mean", "adfg11k_count_tailfill"), ("bernoulli", "adfg11k_interval_bernoulli_mle"),
         ("conformal", "adfg11k_interval_conformal"), ("clustered", "adfg11k_interval_clustered")]
COLS = {"all": "nMNE_up", "fcap": "nMNE_up_fcap", "other": "nMNE_up_other"}
# nMAE of the same seeds on the same three clip groups (2026-11-12). The JSON only has the whole-test nMAE, so the
# two groups are computed here from each run's test_predictions_final.csv, as fig_ci_approaches.training_numbers
# does for nMNE; the whole-test value is checked against the JSON.
SPLIT = Path(f"{LADS_REPO}/data/splits/tier_full_bands.json")
MAE = ("all", "fcap", "other")


def nmae_by_group() -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, f"{LADS_REPO}")
    import arms as V
    import eval_count as ec
    test = pd.DataFrame(json.loads(SPLIT.read_text())["test"])
    cap = set(test.video_file[test.fcap == 1].str.replace(".aris", "", regex=False))
    reg = V.v2_runs.discover(V.RUNS, family="v3")
    f = lambda Q: float(ec.nmae_overall(Q.pred_up, Q.true_up, Q.pred_dn, Q.true_dn))  # noqa: E731
    out = {}
    for _, arm in ORDER:
        for r in reg[reg.arm == arm].itertuples():
            P = pd.read_csv(Path(r.dir) / "test_predictions_final.csv")
            m = P.stem.isin(cap).to_numpy()
            out[arm, int(r.seed)] = dict(all=f(P), fcap=f(P[m]), other=f(P[~m]))
    return out


def main() -> int:
    ref = json.loads(SRC.read_text())
    T = pd.DataFrame(ref["training_per_seed"])
    K = T[(T.status == "kept") & (T.trainset == "ADFG-11k")]
    rng = np.random.default_rng(0)
    jit = {}
    # draw_training: panel (a) arm by arm, then panel (b) arm by arm, F-capped before other
    for i, (_, arm) in enumerate(ORDER):
        jit["all", i] = rng.uniform(-0.13, 0.13, int((K.arm == arm).sum()))
    for i, (_, arm) in enumerate(ORDER):
        jit["fcap", i] = rng.uniform(-0.13, 0.13, int((K.arm == arm).sum()))
        jit["other", i] = rng.uniform(-0.13, 0.13, int((K.arm == arm).sum()))

    mae = nmae_by_group()
    bars, seeds = [], []
    for i, (key, arm) in enumerate(ORDER):
        g = K[K.arm == arm]
        assert len(g) == 3 and g.key.iloc[0] == key, (arm, len(g))
        row = dict(key=key, slot=i)
        for c, col in COLS.items():
            row[c] = float(g[col].mean())
            assert abs(row[c] - ref["training"][f"ADFG-11k/{arm}"][col]) < 6e-4
        for c in MAE:
            row[f"mae_{c}"] = float(np.mean([mae[arm, int(sd)][c] for sd in g.seed]))
        assert abs(row["mae_all"] - ref["training"][f"ADFG-11k/{arm}"]["nMAE"]) < 6e-4, (arm, row["mae_all"])
        row["n_seeds"] = len(g)
        bars.append(row)
        for j, r in enumerate(g.itertuples()):
            d = dict(slot=i, seed=r.seed)
            for c, col in COLS.items():
                d[f"x_{c}"] = i + jit[c, i][j]
                d[c] = getattr(r, col)
                d[f"mae_{c}"] = mae[arm, int(r.seed)][c]
            seeds.append(d)
    for name, df in (("bars", pd.DataFrame(bars)), ("seeds", pd.DataFrame(seeds))):
        p = OUT / f"{STEM}_{name}.dat"
        df.to_csv(p, sep=" ", index=False, float_format="%.4f")
        print(f"wrote {p}  ({len(df)} rows)")

    v = K[list(COLS.values())]
    lo = min(v.min().min(), -0.1) - 0.04
    hi = max(v.max().max(), 0.1) + 0.04
    n_fcap = int(K.n_fcap.iloc[0])
    mae_hi = max(v[c] for (arm, sd), v in mae.items() for c in MAE
                 if ((K.arm == arm) & (K.seed == sd)).any()) + 0.08
    meta = OUT / f"{STEM}_meta.tex"
    meta.write_text(
        "%% written by figures/code/tikz_export/export_ci_approaches_training.py\n"
        f"\\def\\citYmin{{{lo:.4f}}}%\n\\def\\citYmax{{{hi:.4f}}}%\n"
        f"\\def\\citMaeYmax{{{mae_hi:.4f}}}%\n"
        f"\\def\\citNfcap{{{n_fcap}}}%\n\\def\\citNother{{{597 - n_fcap}}}%\n")
    print(f"wrote {meta}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
