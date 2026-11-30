"""Export the numbers behind main-text Figures 3, 5 and 6 as plain tables for the TikZ/pgfplots versions.

The TikZ figures live in the paper repo (figures/tikz/*.tex) and read whitespace-separated tables from
figures/tikz/data/. This script writes those tables from the SAME loaders the matplotlib figures use, so a
TikZ figure and its matplotlib predecessor draw identical numbers:

  Figure 3 (fig:fcap-correction-effect)   fig8_fcap_effect.load() / daily() / reindex_days()
      fcap_noncap.dat        non-cap-hit paired clips, one row per distinct (CVe, ADFG raw) pair + its clip count
      fcap_cap.dat           the cap-hit paired clips: CVe, ADFG raw, TailFill mean, 95 % band
      fcap_daily.dat         daily totals over the paired clips (nan rows = days without a paired clip)
      fcap_daily_band.dat    the daily approx. 95 % band as closed polygons, one per run of consecutive days
      fcap_days_{full,part,both,cve}.dat   days by annotation type (ADFG over all clips, CVe over the paired clips)
  Figure 5 (fig:v3_exps)                   fig_arm_subset's arm list on arms.load(prior_init_574=True)
      arms.dat               one row per bar: slot x, block, training set, mean and s.d. of nMNE (upstream) and nMAE
      arms_seeds.dat         one row per (bar, seed)
  Figure 6 (fig:cross_season)              paper/data/cross_season.csv (what draft_cross_season_matrix draws)
      cross_season.dat       one row per (train season, test season): mean and s.d. over seeds

The per-clip panels of Figure 3 are on matplotlib's symlog axis (linthresh 1, base 10, linscale 1). pgfplots
has no symlog axis, so every count is also written already transformed (columns ending in _t) and the figure
places its ticks at symlog(0, 1, 10, 100, 1000).

Run:
  python figures/code/export_tikz_data.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_PAPER

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as ps  # noqa: E402

OUT_DEFAULT = Path(f"{LADS_PAPER}/figures/tikz/data")
SYMLOG_ADJ = 1.0 / (1.0 - 1.0 / 10.0)        # matplotlib SymmetricalLogTransform: linscale / (1 - 1 / base)
DAY0 = pd.Timestamp("2021-05-01")            # x of the daily panel = days since May 1


def symlog(v):
    """matplotlib's symlog (linthresh 1, base 10, linscale 1) for v >= 0."""
    v = np.asarray(v, float)
    return np.where(v <= 1.0, v * SYMLOG_ADJ, SYMLOG_ADJ + np.log10(np.maximum(v, 1.0)))


def write(df: pd.DataFrame, path: Path, fmt="%.6g") -> None:
    df.to_csv(path, sep=" ", index=False, float_format=fmt, na_rep="nan")
    print(f"  {path.name}: {len(df)} rows")


# ------------------------------------------------------------------------------------------- Figure 3
def export_fcap(out: Path, meta: dict) -> None:
    import fig8_fcap_effect as F
    e = F.load()
    p = e[e["has_cve"]].copy()                               # the 1,744 paired clips
    cap, non = p[p["cap_hit"]], p[~p["cap_hit"]]

    g = (non.groupby(["cve", "raw"]).size().rename("n").reset_index())
    g["cve_t"], g["raw_t"] = symlog(g["cve"]), symlog(g["raw"])
    write(g[["cve", "raw", "n", "cve_t", "raw_t"]], out / "fcap_noncap.dat")

    c = cap[["cve", "raw", "corr", "lo95", "hi95"]].copy().sort_values(["cve", "corr"])
    for col in ("cve", "raw", "corr", "lo95", "hi95"):
        c[f"{col}_t"] = symlog(c[col])
    c["em_t"], c["ep_t"] = c["corr_t"] - c["lo95_t"], c["hi95_t"] - c["corr_t"]   # error-bar lengths, symlog units
    write(c, out / "fcap_cap.dat")

    d = F.reindex_days(F.daily(p))
    d["hi_band"] = d["corr"] + d["err"]
    d["day"] = (d.index - DAY0).days
    d["date"] = d.index.strftime("%Y-%m-%d")
    write(d[["day", "date", "raw", "corr", "cve", "lo_band", "hi_band"]], out / "fcap_daily.dat")

    # the band as closed polygons (upper edge forward, lower edge back), blank line between runs of days
    ok = d["corr"].notna().values
    lines, n_poly, i = ["day y"], 0, 0
    while i < len(d):
        if not ok[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(d) and ok[j + 1]:
            j += 1
        seg = d.iloc[i:j + 1]
        pts = list(zip(seg["day"], seg["hi_band"])) + list(zip(seg["day"][::-1], seg["lo_band"][::-1]))
        pts.append(pts[0])
        lines += [f"{x:d} {y:.6g}" for x, y in pts] + [""]
        n_poly += 1
        i = j + 1
    (out / "fcap_daily_band.dat").write_text("\n".join(lines) + "\n")
    print(f"  fcap_daily_band.dat: {n_poly} polygons")

    # annotation types per day (2026-11-13, the two-row strip above the daily totals): ADFG over ALL ADFG-annotated
    # clips (fully labeled = not cap-hit, partially labeled = cap-hit), CVe over the paired clips
    t = e.groupby("date").agg(full=("cap_hit", lambda s: int((~s).sum())), part=("cap_hit", "sum"),
                              cve=("has_cve", "sum")).astype(int)
    t["day"] = (t.index - DAY0).days
    sel = {"full": (t["full"] > 0) & (t["part"] == 0), "part": (t["full"] == 0) & (t["part"] > 0),
           "both": (t["full"] > 0) & (t["part"] > 0), "cve": t["cve"] > 0}
    for k, m in sel.items():
        f = out / f"fcap_days_{k}.dat"
        if m.any():
            write(t.loc[m, ["day", "full", "part", "cve"]], f)
        elif f.exists():
            f.unlink()                                       # pgfplots cannot read an empty table: the .tex skips it
    meta["fig3_days"] = {k: int(m.sum()) for k, m in sel.items()} | {"days": int(len(t))}
    print("  fcap_days_*.dat:", meta["fig3_days"])

    ticks = pd.to_datetime(["2021-05-15", "2021-06-01", "2021-06-15", "2021-07-01", "2021-07-15", "2021-08-01",
                            "2021-08-15"])
    meta["fig3"] = dict(
        paired=int(len(p)), cap_hit=int(len(cap)), non_cap=int(len(non)), non_cap_distinct=int(len(g)),
        symlog_ticks={str(t): float(symlog(t)) for t in (0, 1, 10, 100, 1000)},
        scatter_max=dict(cve=float(p["cve"].max()), raw=float(p["raw"].max()), hi95=float(cap["hi95"].max())),
        daily=dict(first=str(d.index.min().date()), last=str(d.index.max().date()),
                   day_min=int(d["day"].min()), day_max=int(d["day"].max()),
                   ymax_band=float(np.nanmax(d["hi_band"])),
                   ticks={t.strftime("%b %-d"): int((t - DAY0).days) for t in ticks}))


# ------------------------------------------------------------------------------------------- Figure 5
TAILFILL_OF = {"adfg11k_count_ttf": "adfg11k_count_tailfill", "adfg574_count_ttf": "adfg574_count_tailfill"}   # as tab_all_results.py
E40_OF = {"adfg574_count_time_ttf": "adfg574_count_time_tailfill_prior", "adfg574_count_xyt_ttf": "adfg574_count_xyt_tailfill_prior",
          "adfg11k_count_time_ttf": "adfg11k_count_time_tailfill", "adfg11k_count_xyt_ttf": "adfg11k_count_xyt_tailfill"}


def export_arms(out: Path, meta: dict) -> None:
    import arms as V
    import fig_arm_subset as SUB
    L = V.load(prior_init_574=True)
    # 2026-11-13 (user): +time / +xyt ADFG cells are the TailFill runs (TailFill count over the whole clip, time / xyt loss
    # up to t_F; the runs whose count loss also stops at t_F were shown 2026-11-12/13). The two collapsed TailFill ADFG-574 +time seeds (1, 2; test
    # nMAE 0.92 / 0.91) are removed and not replaced, so that cell is seed 0 alone.
    L.reg = L.reg[~((L.reg["arm"] == "adfg574_count_time_tailfill_prior") & (L.reg["seed"].astype(int).isin([1, 2])))]
    arms = [V.BY_KEY[k] for k in SUB.COUNT_ARMS]
    arms += [a for a in V.ARMS if a.supervision in (V.FRAME, V.SPT) and not SUB.is_mass_sampled(a)]
    arms += [V.BY_KEY[k] for k in SUB.INTERVAL_ARMS]
    short = {V.CVE574: "cve574", V.ADFG574: "adfg574", V.ADFG11K: "adfg11k"}

    slug = {V.POINT: "count", V.FRAME: "time", V.SPT: "xyt", V.INTERVAL: "interval"}
    rows, seeds, x = [], [], 0.0
    # 2026-11-13 (user): count+interval is drawn FIRST, then count, count+time, count+xyt (least to most supervision).
    blks = sorted(V.blocks(arms), key=lambda b: b[0] != V.INTERVAL)   # stable: the other blocks keep their order
    for bi, (sup, group) in enumerate(blks):
        x += 0.8 if bi else 0.0                               # a 0.8-slot gap between supervision blocks
        for a in group:
            e40 = E40_OF.get(a.key)
            if (sup == V.POINT and a.key in TAILFILL_OF) or (e40 and len(L.reg[L.reg["arm"] == e40])):
                # 2026-11-11 (user): the count bars of the two ADFG sets are the paper's ADFG counters of tab:baselines,
                # trained on the TailFill mean of the F-cap clips, not the T/t_F-label arms. That run is not in
                # arms.ARMS, so its seeds are scored here exactly as arms.load() scores an arm. The +time, +xyt
                # and +interval bars are unchanged (trained on T/t_F labels, or with a band on the F-cap clips).
                # 2026-11-11: the ADFG +time / +xyt bars with the COUNT masked after t_F too. Substituted as soon as
                # at least one seed is local (single-seed bars first, user 2026-11-11); until then the old bar stays.
                run = TAILFILL_OF[a.key] if sup == V.POINT else e40
                ps_ = pd.DataFrame([dict(seed=int(r.seed), nMNE_up=V.metrics(pd.read_csv(Path(r.dir) / "test_predictions_final.csv"))[2],
                                         nMAE=float(r.test_nMAE)) for r in L.reg[L.reg["arm"] == run].itertuples()])
                rows.append(dict(x=x, block=slug[sup], set=short[a.trainset], arm=a.key, run=run, n=len(ps_),
                                 nmne=ps_["nMNE_up"].mean(), nmne_sd=(ps_["nMNE_up"].std() if len(ps_) > 1 else 0.0),
                                 nmae=ps_["nMAE"].mean(), nmae_sd=(ps_["nMAE"].std() if len(ps_) > 1 else 0.0)))
                seeds += [dict(x=x, set=short[a.trainset], arm=a.key, seed=int(r.seed), nmne=r.nMNE_up, nmae=r.nMAE)
                          for r in ps_.itertuples()]
                x += 1.0
                continue
            st = V.arm_stats(L, a.key)
            rows.append(dict(x=x, block=slug[sup], set=short[a.trainset], arm=a.key, run=L.run_arm[a.key],
                             n=st["n"], nmne=st["nMNE_up"], nmne_sd=st["nMNE_up_sd"],
                             nmae=st["nMAE"], nmae_sd=st["nMAE_sd"]))
            g = L.per_seed[L.per_seed["arm"] == a.key]
            for r in g.itertuples():
                seeds.append(dict(x=x, set=short[a.trainset], arm=a.key, seed=int(r.seed),
                                  nmne=r.nMNE_up, nmae=r.nMAE))
            x += 1.0
    A, S = pd.DataFrame(rows), pd.DataFrame(seeds)
    write(A, out / "arms.dat")
    write(S, out / "arms_seeds.dat")
    for name, sub in A.groupby("set"):                        # one file per training set = one \addplot each
        write(sub, out / f"arms_{name}.dat")
        write(S[S["set"] == name], out / f"arms_seeds_{name}.dat")
    blocks = {b: [float(sub["x"].min()), float(sub["x"].max())] for b, sub in A.groupby("block", sort=False)}
    meta["fig5"] = dict(blocks=blocks, n_arms=int(len(A)), seeds_per_arm=sorted(set(A["n"].tolist())))


# ------------------------------------------------------------------------------------------- Figure 6
def export_cross_season(out: Path, meta: dict) -> None:
    df = pd.read_csv(Path(ps.DATA_DIR) / "cross_season.csv")
    df["train"] = df["train"].str.extract(r"(\d{4})")[0].astype(int)
    df["test"] = df["test"].str.extract(r"(\d{4})")[0].astype(int)
    g = (df.groupby(["train", "test"])
         .agg(n=("seed", "size"), nmne=("nMNE_up", "mean"), nmne_sd=("nMNE_up", "std"),
              nmae=("nMAE", "mean"), nmae_sd=("nMAE", "std")).reset_index())
    # The 2021 row is the paper's ADFG-11k counter of tab:baselines, i.e. the one trained on the TailFill mean of the
    # F-cap clips (adfg11k_count_tailfill seeds 0/1/2). cross_season.csv holds adfg11k_count_ttf (T/t_F labels) for
    # that row, so both of its cells are replaced by that run's scores from paper/data/cfc26_density_match.json
    # (fig_cfc26_density_match.py, arm "uniform": 2021 test = *_adfg11k_count_tailfill_seed?, 2018 test =
    # *_adfg11k_count_tailfill_on_CFC26kenai_seed*). 2026-11-11: same-year cell; 2026-11-14 (user): cross-year cell too
    # (was adfg11k_count_ttf, -0.54 +- 0.06 / 0.59 +- 0.06).
    by_test = json.loads((Path(ps.DATA_DIR) / "cfc26_density_match.json").read_text())["by_test"]
    for test, key in ((2021, "uniform/lads"), (2018, "uniform/cfc26")):
        b = by_test[key]
        assert b["nMNE_up"]["n"] == 3, (key, b["nMNE_up"]["n"])
        m = (g["train"] == 2021) & (g["test"] == test)
        g.loc[m, ["n", "nmne", "nmne_sd", "nmae", "nmae_sd"]] = [
            3, b["nMNE_up"]["mean"], b["nMNE_up"]["sd"], b["nMAE"]["mean"], b["nMAE"]["sd"]]
    write(g, out / "cross_season.dat")
    meta["fig6"] = {f"train{r.train}_test{r.test}": dict(n=int(r.n), nMNE=round(r.nmne, 4), nMNE_sd=round(r.nmne_sd, 4),
                                                         nMAE=round(r.nmae, 4), nMAE_sd=round(r.nmae_sd, 4))
                    for r in g.itertuples()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--only", choices=["fcap", "arms", "cross"], nargs="*", default=["fcap", "arms", "cross"])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    meta_path = a.out / "export_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if "fcap" in a.only:
        export_fcap(a.out, meta)
    if "arms" in a.only:
        export_arms(a.out, meta)
    if "cross" in a.only:
        export_cross_season(a.out, meta)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
