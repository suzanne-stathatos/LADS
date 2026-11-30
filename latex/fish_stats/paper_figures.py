"""paper_figures.py -- the two presence-statistics figures for sec/3_dataset.tex of the paper.

Figure 1 (figure*, full width)  presence_season_camera.pdf
  (a) fitted seasonal rate per camera, (b) diurnal factor per camera,
  (c) fish per clip per camera, (d) range from the sonar per camera.
Figure 2 (figure, column width)  presence_dispersion_clustering.pdf
  the pair correlation of arrival times with the Thomas fit, one panel. Its former panel (a), the
  residual variance against the fitted rate (Poisson / linear / NB2), was cut from the paper on
  2026-10-11 together with the rate-model text; the numbers it drew are still printed below.

The smooth rate model is refitted here exactly as in analysis_conditional.py (section c:
camera-specific cubic B-spline in day of year, 8 interior knots, second-difference penalty
lambda = 1, two hour-of-day harmonics, log T offset, penalised Poisson IRLS).  Everything
else is read from data/results_*.json.  Also prints the numbers quoted in the paper text.

    python paper_figures.py [out_dir]
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_PAPER

import json
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator
from scipy.interpolate import BSpline
from scipy.stats import gaussian_kde

from fish_stats_common import DATA, FIGS, load_clips, load_events, CAMERA_ORDER, INK3
# both figures are drawn in the paper's style (paper_style.py)
from paper_style import MODEL_COLORS, PAPER_CAM_COLORS, PAPER_FONT, PAPER_SHORT, PALE_CAMS, paper_frame, panel_title

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(f"{LADS_PAPER}/figures")
YEAR0 = pd.Timestamp("2020-12-31")          # doy 1 -> 2021-01-01

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "pdf.fonttype": 42})


# ------------------------------------------------------------------------------------------------
# smooth rate model (identical to analysis_conditional.py, section c)
# ------------------------------------------------------------------------------------------------
clips = load_clips().sort_values(["camera", "start"]).reset_index(drop=True)
y = clips["cve_total"].to_numpy(float)
T = clips["T_s"].to_numpy(float)
cam = clips["camera"].astype(str).to_numpy()
doy = clips["doy"].to_numpy(float)
hfrac = (clips["start"].dt.hour + clips["start"].dt.minute / 60.0).to_numpy(float)
offset = np.log(T)


def harmonics(h):
    return np.c_[np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24),
                 np.sin(4 * np.pi * h / 24), np.cos(4 * np.pi * h / 24)]


def build_design(K=8):
    Xb, blocks, col = [], [], 0
    for c in CAMERA_ORDER:
        m = cam == c
        lo, hi = doy[m].min(), doy[m].max()
        t = np.r_[[lo] * 4, np.linspace(lo, hi, K + 2)[1:-1], [hi] * 4]
        Bm = BSpline.design_matrix(np.clip(doy, lo, hi), t, 3).toarray()
        Bm[~m] = 0
        Xb += [Bm, harmonics(hfrac) * m[:, None]]
        nb = Bm.shape[1]
        blocks.append((c, col, col + nb, col + nb, col + nb + 4, t))
        col += nb + 4
    return np.hstack(Xb), blocks


def penalty_matrix(p, blocks, lam):
    P = np.eye(p) * 1e-6
    for _, s0, s1, *_ in blocks:
        nb = s1 - s0
        D = np.zeros((nb - 2, nb))
        for i in range(nb - 2):
            D[i, i:i + 3] = [1, -2, 1]
        P[s0:s1, s0:s1] += lam * D.T @ D
    return P


def irls_poisson(X, P, blocks, maxit=200, tol=1e-10):
    beta = np.zeros(X.shape[1])
    for c, s0, s1, *_ in blocks:
        m = cam == c
        beta[s0:s1] = np.log((y[m].sum() + 0.5) / np.exp(offset[m]).sum())
    eta = X @ beta + offset
    mu = np.exp(eta)
    dev_old = np.inf
    for _ in range(maxit):
        z = (eta - offset) + (y - mu) / mu
        XtW = X.T * mu
        beta_new = np.linalg.solve(XtW @ X + P, XtW @ z)
        step = 1.0
        while True:
            b = beta + step * (beta_new - beta)
            eta_n = X @ b + offset
            mu_n = np.exp(eta_n)
            dev = 2 * np.sum(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu_n), 0) - (y - mu_n)) + b @ P @ b
            if dev <= dev_old + 1e-9 or step < 1e-6:
                break
            step /= 2
        beta, eta, mu = b, eta_n, mu_n
        if abs(dev_old - dev) < tol * (1 + abs(dev)):
            break
        dev_old = dev
    XtW = X.T * mu
    edf = float(np.trace(np.linalg.solve(XtW @ X + P, XtW @ X)))
    return beta, mu, edf


X, blocks = build_design(8)
beta, mu_hat, edf = irls_poisson(X, penalty_matrix(X.shape[1], blocks, 1.0), blocks)
phi = ((y - mu_hat) ** 2 / mu_hat).sum() / (len(y) - edf)
print(f"refit: edf={edf:.2f} (report 67.96), Pearson phi={phi:.2f} (report 24.89)")

hh = np.linspace(0, 24, 97)
curves = {}
for c, s0, s1, h0, h1, t in blocks:
    m = cam == c
    dd = np.linspace(doy[m].min(), doy[m].max(), 300)
    season = BSpline.design_matrix(dd, t, 3).toarray() @ beta[s0:s1]
    fac = np.exp(harmonics(hh) @ beta[h0:h1])
    fac_mean = fac[:-1].mean()
    curves[c] = dict(date=YEAR0 + pd.to_timedelta(dd, unit="D"),
                     rate=np.exp(season) * 600 * fac_mean,
                     lo=np.exp(season) * 600 * fac.min(), hi=np.exp(season) * 600 * fac.max(),
                     diurnal=fac / fac_mean)

# ------------------------------------------------------------------------------------------------
# numbers quoted in the paper
# ------------------------------------------------------------------------------------------------
ev = load_events()
print("\ncamera  clips  mean  max  zero%  peak_date  peak_rate/10min  diurnal_peak_h  trough_h  max/min  range_med_m  range_IQR_m")
for c in CAMERA_ORDER:
    m = cam == c
    cv = curves[c]
    i = int(np.argmax(cv["rate"]))
    r = ev.loc[ev["camera"] == c, "range_m"]
    print(f"{PAPER_SHORT[c]:6s} {m.sum():5d} {y[m].mean():6.1f} {int(y[m].max()):4d} {100 * (y[m] == 0).mean():5.1f}  "
          f"{cv['date'][i]:%d %b}  {cv['rate'][i]:8.1f}  {hh[np.argmax(cv['diurnal'])]:5.2f}  {hh[np.argmin(cv['diurnal'])]:5.2f}  "
          f"{cv['diurnal'].max() / cv['diurnal'].min():5.2f}  {r.median():5.1f}  {r.quantile(.25):.1f}-{r.quantile(.75):.1f}")

# ------------------------------------------------------------------------------------------------
# Figure 1: season, day, camera
# ------------------------------------------------------------------------------------------------
fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.95), gridspec_kw=dict(width_ratios=[1.35, 1.0, 1.0, 1.0]))

ax = axs[0]
for c in CAMERA_ORDER:
    cv = curves[c]
    ax.fill_between(cv["date"], cv["lo"], cv["hi"], color=PAPER_CAM_COLORS[c],
                    alpha=0.3 if c in PALE_CAMS else 0.14, lw=0)
    ax.plot(cv["date"], cv["rate"], color=PAPER_CAM_COLORS[c], lw=1.4)
ax.set_yscale("log")
ax.set_ylim(0.1, 1500)
ax.set_xlim(pd.Timestamp("2021-05-14"), pd.Timestamp("2021-08-22"))
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonthday=1))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b 1"))
ax.yaxis.set_minor_locator(FixedLocator([]))
paper_frame(ax, None, "expected fish / 10 min")

ax = axs[1]
ax.axhline(1, color=INK3, lw=0.7, ls=":")
for c in CAMERA_ORDER:
    ax.plot(hh, curves[c]["diurnal"], color=PAPER_CAM_COLORS[c], lw=1.4)
ax.set_xlim(0, 24)
ax.set_ylim(0, 2.1)
ax.set_xticks([0, 6, 12, 18, 24])
paper_frame(ax, "hour of day", "diurnal factor")

ax = axs[2]
rng = np.random.default_rng(0)
pos = {c: i for i, c in enumerate(CAMERA_ORDER)}
for c in CAMERA_ORDER:
    v = y[cam == c]
    xj = pos[c] + rng.uniform(-0.28, 0.28, len(v))
    ax.scatter(xj, v, s=1.6, color=PAPER_CAM_COLORS[c], alpha=0.8 if c in PALE_CAMS else 0.45, lw=0, rasterized=True)
    q25, q50, q75 = np.quantile(v, [.25, .5, .75])
    ax.plot([pos[c], pos[c]], [q25, q75], color="black", lw=1.4, solid_capstyle="butt")
    ax.plot([pos[c] - 0.3, pos[c] + 0.3], [q50, q50], color="black", lw=1.0)
    # the text quotes means, which the heavy tail puts far above the median (LeftNear 61.3 vs 14)
    ax.plot([pos[c] - 0.34, pos[c] + 0.34], [v.mean()] * 2, color="black", lw=1.2, ls=(0, (1, 1)))
ax.set_yscale("symlog", linthresh=1, linscale=0.6)
ax.set_ylim(-0.3, 2400)
ax.legend(handles=[Line2D([], [], color="black", lw=1.0, label="median"),
                   Line2D([], [], color="black", lw=1.2, ls=(0, (1, 1)), label="mean"),
                   Line2D([], [], color="black", marker="|", ms=6, mew=1.4, ls="none", label="IQR")],
          loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=PAPER_FONT["tick"],
          handlelength=1.1, handletextpad=0.3, columnspacing=0.7, borderaxespad=0)   # under the camera labels
ax.yaxis.set_major_locator(FixedLocator([0, 1, 10, 100, 1000]))
ax.set_yticklabels(["0", "1", "10", "100", "1000"])
ax.set_xticks(range(5))
ax.set_xticklabels([PAPER_SHORT[c] for c in CAMERA_ORDER])
ax.set_xlim(-0.6, 4.6)
paper_frame(ax, None, "fish per clip", grid_axis="y")

ax = axs[3]
for c in CAMERA_ORDER:
    r = ev.loc[ev["camera"] == c, "range_m"].to_numpy()
    grid = np.linspace(r.min(), r.max(), 300)
    dens = gaussian_kde(r, bw_method=0.12)(grid)
    w = 0.42 * dens / dens.max()
    ax.fill_betweenx(grid, pos[c] - w, pos[c] + w, color=PAPER_CAM_COLORS[c], alpha=0.95 if c in PALE_CAMS else 0.75, lw=0)
    med = np.median(r)
    ax.plot([pos[c] - 0.3, pos[c] + 0.3], [med, med], color="black", lw=1.0)
ax.set_xticks(range(5))
ax.set_xticklabels([PAPER_SHORT[c] for c in CAMERA_ORDER])
ax.set_xlim(-0.6, 4.6)
ax.set_ylim(0, 34)
paper_frame(ax, None, "range from sonar (m)", grid_axis="y")

handles = [Line2D([], [], color=PAPER_CAM_COLORS[c], lw=2, label=f"{c} ({PAPER_SHORT[c]})") for c in CAMERA_ORDER]
fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.07),
           fontsize=PAPER_FONT["legend"], handlelength=1.6, columnspacing=1.6, labelcolor="black")
for a, label in zip(axs, ["(a) Seasonal rate", "(b) Diurnal cycle", "(c) Fish per clip", "(d) Where fish pass"]):
    panel_title(a, label)
fig.tight_layout(w_pad=1.2)
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "presence_season_camera.pdf", bbox_inches="tight", dpi=300)
fig.savefig(FIGS / "paper_presence_season_camera.png", bbox_inches="tight", dpi=200)
plt.close(fig)

# ------------------------------------------------------------------------------------------------
# Figure 2: dispersion given the rate, and clustering inside a clip
# ------------------------------------------------------------------------------------------------
C = json.load(open(DATA / "results_conditional.json"))["c_smooth"]
Tm = json.load(open(DATA / "results_temporal.json"))
alpha = C["families"]["nb2"]["alpha"]
theta = C["families"]["dp"]["theta"]
P_pow = C["families"]["nbp"]["P"]

# Drawn with matplotlib's defaults (2026-10-12): default text sizes, colours, frame and legend. The hatched
# "click timing" region and its label moved to the caption; the legend names the Thomas fit without its settings.
plt.rcdefaults()
plt.rcParams["pdf.fonttype"] = 42
fig, ax = plt.subplots(figsize=(3.25, 2.6), layout="constrained")   # \columnwidth, prints at drawn size
p = Tm["d_pcf"]
tau = np.array(p["tau_mid_s"])
g = np.array(p["g_pooled_pairweighted"])
band = p["null_ihpp60"]
th = Tm["f_thomas"]["pooled_raw"]
TAU_MIN = th["tau_min_s"]        # the fit uses pairs at least this far apart; closer pairs record click timing
# the 95% band for independent arrivals at each clip's smoothed rate (band["q025"], band["q975"]) is no longer drawn (2026-10-12)
ax.axhline(1, color="k", lw=0.8, ls=":", zorder=1)
ax.plot(tau, g, "ko", label="CVe arrivals")
tt = np.linspace(TAU_MIN, 125, 400)
ax.plot(tt, 1 + th["A"] * np.exp(-tt ** 2 / (4 * th["sigma_s"] ** 2)), zorder=2, label="Thomas fit")
ax.set_xscale("log")
ax.set_xlim(0.45, 125)
ax.set_ylim(0, 2.3)
ax.set_xticks([0.5, 1, 2, 5, 10, 30, 100])
ax.xaxis.set_minor_locator(FixedLocator([]))
ax.set_xticklabels(["0.5", "1", "2", "5", "10", "30", "100"])
ax.set_xlabel(r"time between two fish, $\tau$ (s)")
ax.set_ylabel(r"pair correlation $g(\tau)$")
ax.legend(loc="lower right")

fig.savefig(OUT / "presence_dispersion_clustering.pdf", bbox_inches="tight", dpi=300)
fig.savefig(FIGS / "paper_presence_dispersion_clustering.png", bbox_inches="tight", dpi=200)
plt.close(fig)
print(f"\nalpha={alpha:.2f} theta={theta:.3f} P={P_pow:.2f} sigma={th['sigma_s']:.2f}s m={th['m_mean_cluster_size']:.2f}")
print(f"wrote {OUT/'presence_season_camera.pdf'} and {OUT/'presence_dispersion_clustering.pdf'}")
