"""sec 3 "Annotator agreement with F-cap clips": corrected ADFG mean vs CVe count on the 259 cap-hit CVe clips.

Expert count = clustered-arrival predictive MEAN (clust_mean) from latex/bands/data/clustered_bands.csv; CVe = the
independent CVe clip total. The band is on the clip TOTAL, so for the upstream nMNE / nMANE (eval_count.nmne_upstream /
nmane_upstream, the paper's convention) each cap-hit clip's clust_mean is split up/down in the proportion of the season
CSV's stored per-direction extrapolation (extrapolated_expert_*_count_per_clip, i.e. the expert marks' own direction
share), never the CVe share. `*_cve_split` repeats it with the CVe direction share as a sensitivity check only.
Total-based nMNE (= nMANE on totals) is kept as `nmne_totals`.

  R^2 is given under both conventions: `r2_cve_as_pred` = 1 - SSE / SS_tot(expert), the convention of the non-cap
  paragraph (0.960 there, fig_annotator_aggregate_gap.py), and `r2_expert_as_pred` with CVe as the truth.
  Pooled rows (all 1,744 paired clips; and 1,741 without the three unflagged F-cap stops the non-cap paragraph
  drops) are included for the "Collectively ..." sentence; expert = raw ADFG on non-cap clips, clust_mean on cap-hit.

Output  paper/data/fcap_annotator_agreement.json
Run     python figures/code/fcap_annotator_agreement.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_REPO

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig8_fcap_effect as f8  # noqa: E402
import paper_style as ps  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import eval_count as ec  # noqa: E402

BANDS = Path(f"{LADS_REPO}/latex/bands/data/clustered_bands.csv")
OUT = Path(ps.DATA_DIR) / "fcap_annotator_agreement.json"


def metrics(x: np.ndarray, y: np.ndarray, xu=None, xd=None, yu=None, yd=None) -> dict:
    """x = expert (corrected where cap-hit), y = CVe reference; clip totals. xu/xd/yu/yd = per-direction counts."""
    e = x - y
    out = dict(n=int(len(x)), sum_expert=float(x.sum()), sum_cve=float(y.sum()),
               r2_cve_as_pred=float(1 - (e ** 2).sum() / ((x - x.mean()) ** 2).sum()),
               r2_expert_as_pred=float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()),
               pearson_r2=float(np.corrcoef(x, y)[0, 1] ** 2),
               nmae=float(np.abs(e).sum() / y.sum()), nmne_totals=float(e.sum() / y.sum()),
               median_diff=float(np.median(e)), iqr_diff=[float(v) for v in np.percentile(e, [25, 75])],
               median_abs_rel=float(np.median(np.abs(e) / np.maximum(y, 1))))
    if xu is not None:
        out.update(nmne_up=float(ec.nmne_upstream(xu, yu, xd, yd)), nmane_up=float(ec.nmane_upstream(xu, yu, xd, yd)),
                   nmae_per_direction=float(ec.nmae_overall(xu, yu, xd, yd)),
                   sum_net_expert=float((xu - xd).sum()), sum_net_cve=float((yu - yd).sum()),
                   expert_up_share=float(xu.sum() / (xu.sum() + xd.sum())), cve_up_share=float(yu.sum() / (yu.sum() + yd.sum())))
    return out


def split(p: pd.DataFrame, by: str) -> tuple:
    """Per-direction expert counts: raw on non-cap clips; on cap-hit clips clust_mean split by `by` ('expert': the stored
    per-direction extrapolation's share; 'cve': the CVe share, sensitivity only)."""
    if by == "expert":
        share = p[f8.F_UP] / (p[f8.F_UP] + p[f8.F_DN])
    else:
        share = p[f8.S_UP] / (p[f8.S_UP] + p[f8.S_DN]).replace(0, np.nan)
    share = share.fillna(1.0)                                   # a clip with no fish in either column: all upstream
    xu = np.where(p["cap_hit"], p["corr"] * share, p[f8.E_UP]).astype(float)
    xd = np.where(p["cap_hit"], p["corr"] * (1 - share), p[f8.E_DN]).astype(float)
    return xu, xd, p[f8.S_UP].to_numpy(float), p[f8.S_DN].to_numpy(float)


def main() -> int:
    e = f8.load()
    p = e[e["has_cve"]].copy()
    assert p["cap_hit"].sum() == 259 and p.loc[p["cap_hit"], "clust_mean"].notna().all()
    b = pd.read_csv(BANDS)
    assert set(b["clip"]) == set(p.loc[p["cap_hit"], "clip"]), "bands clips != paired cap-hit clips"
    S = {}
    for key, msk in [("fcap_259", p["cap_hit"]), ("pooled_1744", p["cap_hit"] | True)]:
        q = p[msk]
        S[key] = metrics(q["corr"].to_numpy(float), q["cve"].to_numpy(float), *split(q, "expert"))
        S[key + "_cve_split"] = {k: v for k, v in metrics(q["corr"].to_numpy(float), q["cve"].to_numpy(float), *split(q, "cve")).items()
                                 if k in ("nmne_up", "nmane_up")}
    S["fcap_259"]["in_band95"] = int(b["in_clust95"].sum())
    unflagged = (~p["cap_hit"]) & (p["raw"] <= 10) & (p["cve"] >= 200)
    q = p[~unflagged]
    S["pooled_without_3_unflagged"] = metrics(q["corr"].to_numpy(float), q["cve"].to_numpy(float), *split(q, "expert"))
    S["pooled_without_3_unflagged"]["dropped"] = int(unflagged.sum())
    OUT.write_text(json.dumps(S, indent=2))
    for k, v in S.items():
        if "n" not in v:
            print(f"{k:28s} sensitivity: nMNE_up {v['nmne_up']:+.3f}  nMANE_up {v['nmane_up']:+.3f}"); continue
        print(f"{k:28s} n {v['n']:5d}  R2(cve as pred) {v['r2_cve_as_pred']:.3f}  nMAE {v['nmae']:.3f}  "
              f"nMNE_up {v['nmne_up']:+.3f}  nMANE_up {v['nmane_up']:+.3f}  nMNE_totals {v['nmne_totals']:+.3f}  "
              f"up-share expert {v['expert_up_share']:.3f} cve {v['cve_up_share']:.3f}  sums {v['sum_expert']:.0f} / {v['sum_cve']:.0f}")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
