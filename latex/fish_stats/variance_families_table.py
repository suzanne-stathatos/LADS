"""variance_families_table.py -- the paper's table tab:variance-fits: how clip counts scatter around the fitted rate.

Reads data/results_conditional.json (analysis_conditional.py) and the pilot-clip check (check_pilot_dispersion.py,
whose result is quoted below because that script only prints it); fits nothing.

Top block: five variance functions fitted with the rate model of Eq. (3) as the mean -- log-likelihood, AIC and
BIC (k = the penalised mean's effective degrees of freedom plus the variance parameters; n = 1,752 clips), the
variance parameter with its 95% CI, and the Pearson dispersion under each family's own variance (1 = the variance
function is right on average). Bottom block: the NB2 dispersion alpha from four estimation designs.

    python variance_families_table.py
"""
from __future__ import annotations

import json

import numpy as np

from fish_stats_common import DATA

# check_pilot_dispersion.py, run 2026-09-16 (camera-day Dirichlet-multinomial, 300 cluster-bootstrap draws)
PILOT = {"alpha": 0.78, "ci": [0.49, 1.26], "clips": 346, "camera_days": 16}   # of the 351 pilot clips


def main() -> int:
    C = json.loads((DATA / "results_conditional.json").read_text())
    c = C["c_smooth"]
    F = c["families"]
    n = 1752
    fam = {
        "poisson": dict(loglik=F["poisson"]["loglik"], k=F["poisson"]["k"], phi=c["poisson"]["phi_pearson"]),
        "nb1": dict(loglik=F["nb1"]["loglik"], k=F["nb1"]["k"], phi=F["nb1"]["phi_pearson_own_variance"],
                    param="delta", est=F["nb1"]["delta"], ci=F["nb1"]["delta_ci95"]),
        "dp": dict(loglik=F["dp"]["loglik"], k=F["dp"]["k"], phi=F["dp"]["phi_pearson_own_variance"],
                   param="theta", est=F["dp"]["theta"], ci=F["dp"]["theta_ci95"],
                   at_bound=F["dp"].get("theta_at_lower_bound", False),
                   loglik_at_theta_001_ge=F["dp"]["coarse_theta_profile"][0]["loglik_ge"]),
        "nb2": dict(loglik=F["nb2"]["loglik"], k=F["nb2"]["k"], phi=F["nb2"]["phi_pearson_own_variance"],
                    param="alpha", est=F["nb2"]["alpha"], ci=F["nb2"]["alpha_ci95"]),
        "nbp": dict(loglik=F["nbp"]["loglik"], k=F["nbp"]["k"], phi=F["nbp"]["phi_pearson_own_variance"],
                    param="P", est=F["nbp"]["P"], ci=F["nbp"]["P_ci95"]),
    }
    for f in fam.values():
        f["aic"] = 2 * f["k"] - 2 * f["loglik"]
        f["bic"] = f["k"] * np.log(n) - 2 * f["loglik"]
    best_aic = min(f["aic"] for f in fam.values())
    best_bic = min(f["bic"] for f in fam.values())
    for f in fam.values():
        f["delta_aic"], f["delta_bic"] = f["aic"] - best_aic, f["bic"] - best_bic

    G, Pr = C["a_groups"]["nb2_fe"], C["b_pairs"]
    designs = {
        "rate model (Eq. 3), all clips": dict(alpha=F["nb2"]["alpha"], ci=F["nb2"]["alpha_ci95"], ci_kind="profile"),
        "camera-day groups, all clips": dict(alpha=G["alpha_conditional_DM"], ci=G["alpha_conditional_DM_ci95_clusterboot"],
                                             ci_kind="cluster bootstrap", per_camera=G["alpha_conditional_DM_per_camera"]),
        "pairs <= 2 h apart": dict(alpha=Pr["alpha_betabinomial_ML"], ci=Pr["alpha_betabinomial_ML_ci95_profile"],
                                   ci_kind="profile", n_pairs=Pr["n_pairs"]),
        "camera-day groups, pilot clips": dict(alpha=PILOT["alpha"], ci=PILOT["ci"], ci_kind="cluster bootstrap"),
    }
    lr = {"nbp_vs_nb2": c["lr_nbp_vs_nb2"], "nbp_vs_nb1": c["lr_nbp_vs_nb1"], "nb2_vs_dp_loglik_diff": F["nb2"]["loglik"] - F["dp"]["loglik"]}
    (DATA / "results_variance_table.json").write_text(json.dumps({"families": fam, "alpha_by_design": designs, "lr": lr}, indent=1))

    print(f"{'family':8s} {'logL':>10s} {'k':>6s} {'AIC':>9s} {'dAIC':>8s} {'BIC':>9s} {'dBIC':>8s} {'phi':>6s}  param")
    for name, f in sorted(fam.items(), key=lambda kv: kv[1]["aic"]):
        par = f"{f['param']}={f['est']:.3g} [{f['ci'][0]:.3g}, {f['ci'][1]:.3g}]" if "param" in f else ""
        print(f"{name:8s} {f['loglik']:10.1f} {f['k']:6.2f} {f['aic']:9.1f} {f['delta_aic']:8.1f} {f['bic']:9.1f} "
              f"{f['delta_bic']:8.1f} {f['phi']:6.2f}  {par}{'  (theta at lower bound)' if f.get('at_bound') else ''}")
    print("\nalpha by design:")
    for k, d in designs.items():
        print(f"  {k:34s} {d['alpha']:.2f} [{d['ci'][0]:.2f}, {d['ci'][1]:.2f}] ({d['ci_kind']})")
    print("\nLR:", {k: round(v, 2) for k, v in lr.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
