"""Figure 7 (fig:fcap-error-bars-calibration): per-clip CVe count vs the clustered-arrival F-cap band.

One column-width panel, one point per F-cap-hit clip that also has an CVe re-annotation (259 clips):
  x   the clustered predictive MEAN of the clip total (clust_mean; Thomas cluster process with geometric
      cluster sizes and pi rising with density -- latex/bands/make_clustered_bands.py),
  y   the CVe count of the same clip (total_upstream_count_CVE + total_downstream_count_CVE, read fresh
      from the season CSV),
  bar the clustered 95 % predictive band [clust_lo95, clust_hi95] of that clip,
  colour / marker: whether the CVe count falls inside the band (MODEL_COLORS['chosen']) or outside it
      (MODEL_COLORS['alternative']; triangle up = CVe above the band, triangle down = below).

Inputs   latex/bands/data/clustered_bands.csv        (band per clip, 259 rows)
         $LADS_DATA/annotations/Kenai_2021_Full_Season.csv (CVe counts, stored point extrapolation)
         latex/bands/data/fcap_bernoulli_ci.csv       (t5 / T, only to recompute the old NB band)
Outputs  figures/paper/fcap-clustered-band-vs-cve.pdf / .png   (COL_WIDTH_IN, \\includegraphics[width=\\linewidth])
         paper/data/fig7_clustered_agreement.json               (every number quoted in the caption)

Print size: paper_style.save() writes with bbox_inches="tight", which adds rcParams["savefig.pad_inches"] of
white margin on every side, and LaTeX scales the *page* (tight box + margins) to \\linewidth. This script
therefore sets the margin to PAD_IN and fits the tight box to COL_WIDTH_IN - 2 * PAD_IN, so the PDF page is
3.25 in wide (234 pt) and the type prints at exactly the drawn size; the page width is checked after saving.

Run:
  python figures/code/fig7_clustered_agreement.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_REPO

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_style import (COL_WIDTH_IN, CSV_PATH, DATA_DIR, FIGURES_DIR, FONT, MODEL_COLORS,  # noqa: E402
                         paper_frame, panel_title, save)

BANDS_CSV = Path(f"{LADS_REPO}/latex/bands/data/clustered_bands.csv")
BERN_CSV = Path(f"{LADS_REPO}/latex/bands/data/fcap_bernoulli_ci.csv")
STEM = "fcap-clustered-band-vs-cve"
F_CAP = 5
PAD_IN = 0.02                                   # white margin savefig adds around the tight box, per side
plt.rcParams["savefig.pad_inches"] = PAD_IN     # paper_style.save() uses the rcParam (default 0.1 in)
IN_C, OUT_C = MODEL_COLORS["chosen"], MODEL_COLORS["alternative"]
LINE_C = "#404040"


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def load() -> pd.DataFrame:
    """The 259 cap-hit clips with an CVe count: band from the bands CSV, CVe and point estimate from the season CSV."""
    K = pd.read_csv(CSV_PATH, low_memory=False)
    K["clip"] = K["video_file"].astype(str).str.replace(".aris", "", regex=False)
    up, dn = _num(K["total_upstream_count_CVE"]).fillna(-1), _num(K["total_downstream_count_CVE"]).fillna(-1)
    has_cve = (up != -1) | (dn != -1)
    K["cve"] = np.where(has_cve, up.clip(lower=0) + dn.clip(lower=0), np.nan)
    K["fcap"] = _num(K["fcap_correction_applied"]).fillna(0).astype(int)
    K["point"] = (_num(K["extrapolated_expert_upstream_count_per_clip"])
                  + _num(K["extrapolated_expert_downstream_count_per_clip"]))
    K["raw"] = _num(K["total_expert_reviewed_upstream_count"]) + _num(K["total_expert_reviewed_downstream_count"])
    cap_cve = K[(K["fcap"] == 1) & K["cve"].notna()]
    print(f"season CSV: {len(K)} clips, {int(has_cve.sum())} with CVe, {int((K['fcap'] == 1).sum())} cap-hit, "
          f"{len(cap_cve)} cap-hit with CVe")

    C = pd.read_csv(BANDS_CSV)
    C = C.rename(columns={"cve": "cve_band_csv"})
    D = C.merge(cap_cve[["camera", "clip", "cve", "point", "raw"]], on=["camera", "clip"], how="left",
                validate="one_to_one")
    assert D["cve"].notna().all(), "a band clip is no longer cap-hit with CVe in the season CSV"
    assert set(D["clip"]) == set(cap_cve["clip"]), "the set of cap-hit clips with CVe has changed since the bands"
    changed = int((D["cve"] != D["cve_band_csv"]).sum())
    print(f"{len(D)} clips with a clustered band; CVe differs from the bands CSV on {changed} of them")
    # the old negative-binomial 95 % band, as scripts/fcap_vs_cve_panel.py defined it (N = F + NB(F, t5/T), no kings)
    B = pd.read_csv(BERN_CSV, low_memory=False)[["camera", "clip", "t5", "T"]].rename(columns={"T": "T_bern"})
    D = D.merge(B, on=["camera", "clip"], how="left", validate="one_to_one")
    p = np.clip(D["t5"] / D["T_bern"], 1e-12, 1.0)
    D["nb_lo95"] = F_CAP + stats.nbinom.ppf(0.025, F_CAP, p)
    D["nb_hi95"] = F_CAP + stats.nbinom.ppf(0.975, F_CAP, p)
    return D


def summarise(D: pd.DataFrame) -> dict:
    y, m, md = D["cve"].to_numpy(float), D["clust_mean"].to_numpy(float), D["clust_median"].to_numpy(float)
    n = len(D)
    out = {"n_clips": n, "n_cve_zero": int((y == 0).sum())}
    for tag in ("95", "9999"):
        lo, hi = D[f"clust_lo{tag}"].to_numpy(float), D[f"clust_hi{tag}"].to_numpy(float)
        inside = (y >= lo) & (y <= hi)
        assert (inside == (D[f"in_clust{tag}"] == 1)).all(), f"in_clust{tag} column disagrees with the edges"
        out[f"cov{tag}"] = dict(n_inside=int(inside.sum()), pct_inside=round(100 * inside.mean(), 1),
                                n_outside=int((~inside).sum()), n_above=int((y > hi).sum()),
                                n_below=int((y < lo).sum()), median_width=float(np.median(hi - lo)))
    nb_in = (y >= D["nb_lo95"]) & (y <= D["nb_hi95"])
    out["old_nb95"] = dict(n_inside=int(nb_in.sum()), pct_inside=round(100 * nb_in.mean(), 1),
                           n_outside=int((~nb_in).sum()), n_above=int((y > D["nb_hi95"]).sum()),
                           n_below=int((y < D["nb_lo95"]).sum()))
    out["sums"] = dict(cve=float(y.sum()), clust_mean=float(m.sum()), clust_median=float(md.sum()),
                       point_extrapolation=float(D["point"].sum()), raw_expert=float(D["raw"].sum()))
    out["ratio_cve_over_clust_mean"] = dict(median=float(np.median(y / m)),
                                            q25=float(np.percentile(y / m, 25)), q75=float(np.percentile(y / m, 75)))
    out["ratio_cve_over_point"] = dict(median=float(np.median(y / D["point"].to_numpy(float))))
    out["mae_vs_cve"] = dict(clust_mean=float(np.mean(np.abs(m - y))), clust_median=float(np.mean(np.abs(md - y))),
                             point_extrapolation=float(np.mean(np.abs(D["point"].to_numpy(float) - y))))
    out["bias_vs_cve_mean_error"] = dict(clust_mean=float(np.mean(m - y)), clust_median=float(np.mean(md - y)),
                                         point_extrapolation=float(np.mean(D["point"].to_numpy(float) - y)))
    out["closer_to_cve_in_aggregate"] = ("mean" if abs(out["sums"]["clust_mean"] - out["sums"]["cve"])
                                         < abs(out["sums"]["clust_median"] - out["sums"]["cve"]) else "median")
    out["closer_to_cve_by_mae"] = ("mean" if out["mae_vs_cve"]["clust_mean"] < out["mae_vs_cve"]["clust_median"]
                                   else "median")
    out["range"] = dict(cve=[float(y.min()), float(y.max())], clust_mean=[float(m.min()), float(m.max())],
                        clust_hi95_max=float(D["clust_hi95"].max()))
    return out


def draw(D: pd.DataFrame, S: dict):
    y = D["cve"].to_numpy(float)
    m = D["clust_mean"].to_numpy(float)
    lo, hi = D["clust_lo95"].to_numpy(float), D["clust_hi95"].to_numpy(float)
    inside = (y >= lo) & (y <= hi)
    above, below = y > hi, y < lo
    nz = y > 0                              # a zero CVe count cannot sit on a log axis
    c95 = S["cov95"]

    fig, ax = plt.subplots(figsize=(COL_WIDTH_IN, 3.3), layout="constrained")
    paper_frame(ax, xlab="Clustered predictive mean per clip (fish)", ylab="CVe count per clip (fish)")
    lim = [2.5, max(hi.max(), y.max()) * 1.35]
    ax.plot(lim, lim, color=LINE_C, lw=0.9, ls="--", zorder=2)

    n_out = c95["n_outside"]
    groups = [(inside & nz, IN_C, "o", 3.4, 3, f"inside band ({c95['n_inside']}/{S['n_clips']})"),
              (above & nz, OUT_C, "^", 4.4, 4, f"above band\n({c95['n_above']} of {n_out} outside)"),
              (below & nz, OUT_C, "v", 4.4, 4, f"below band\n({c95['n_below']} of {n_out} outside)")]
    for mask, col, mk, ms, z, lab in groups:
        if not mask.any():
            continue
        xerr = np.vstack([np.maximum(m[mask] - lo[mask], 0), np.maximum(hi[mask] - m[mask], 0)])
        ax.errorbar(m[mask], y[mask], xerr=xerr, fmt="none", ecolor=col, elinewidth=0.7, capsize=0,
                    alpha=0.45, zorder=z)
        ax.plot(m[mask], y[mask], mk, ms=ms, mfc=col, mec="white", mew=0.5, alpha=0.95, ls="none", zorder=z + 2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    # labelled decades, plus unlabelled minor ticks at 3 x 10^k so the upper ends of the widest bands (up to
    # ~2,500 fish) still sit against a tick without 3,000 crowding the 1,000 label
    major = [t for t in (10, 100, 1000) if lim[0] <= t <= lim[1]]
    minor = [t for t in (3, 30, 300, 3000) if lim[0] <= t <= lim[1]]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(mticker.FixedLocator(major))
        axis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        axis.set_minor_locator(mticker.FixedLocator(minor))
        axis.set_minor_formatter(mticker.NullFormatter())
    ax.tick_params(which="minor", length=2, width=0.6, colors="black")
    ax.set_aspect("equal", adjustable="box")

    # the band handle is neutral grey: bars take the colour of their point (purple inside, orange outside)
    handles = [Line2D([], [], color=LINE_C, lw=0.9, ls="--", label="1:1 line"),
               Line2D([], [], color=LINE_C, lw=1.2, alpha=0.6, label="clip's 95% band")]
    for mask, col, mk, ms, _, lab in groups:
        if mask.any():
            handles.append(Line2D([], [], marker=mk, ls="none", ms=ms + 0.8, mfc=col, mec="white", mew=0.5, label=lab))
    leg = fig.legend(handles=handles, loc="outside lower center", ncol=2, fontsize=FONT["legend"], frameon=False,
                     handlelength=1.4, handletextpad=0.5, labelspacing=0.3, columnspacing=1.0, borderaxespad=0.1)
    fig.canvas.draw()
    print(f"legend width {leg.get_window_extent().width / fig.dpi:.2f} in")
    panel_title(ax, f"Clustered F-cap band vs. CVe, {S['n_clips']} clips")
    return fig


def fit_width(fig, target_in, iters=6):
    """Coarse fit: scale the canvas so the Agg tight bounding box is target_in wide (text stays in points)."""
    for _ in range(iters):
        fig.canvas.draw()
        w = fig.get_tightbbox(fig.canvas.get_renderer()).width
        fw, fh = fig.get_size_inches()
        fig.set_size_inches(fw * target_in / w, fh * target_in / w)


def pdf_page_size_in(pdf_bytes: bytes) -> tuple[float, float]:
    """(width, height) in inches of the page matplotlib wrote, from its /MediaBox."""
    import re
    m = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", pdf_bytes)
    if m is None:
        raise ValueError("no /MediaBox in the PDF")
    return float(m.group(1)) / 72, float(m.group(2)) / 72


def fit_pdf_page_width(fig, page_in, iters=5, tol_in=0.002) -> float:
    """Exact fit: scale the canvas until the saved PDF page (tight box + savefig margins) is page_in wide.

    Agg's tight box depends on the dpi it is measured at (glyph hinting), so the coarse fit above can miss
    the PDF page width by ~0.05 in; measuring the PDF itself removes that. Returns the final page width.
    """
    import io
    w = None
    for _ in range(iters):
        buf = io.BytesIO()
        fig.savefig(buf, format="pdf", bbox_inches="tight")
        w, _ = pdf_page_size_in(buf.getvalue())
        if abs(w - page_in) < tol_in:
            break
        fw, fh = fig.get_size_inches()
        fig.set_size_inches(fw * page_in / w, fh * page_in / w)
    return w


def pdf_page_width_in(path: Path) -> float | None:
    """Width of the first page of a PDF in inches (via pdfinfo), or None if pdfinfo is unavailable."""
    import re
    import shutil
    import subprocess
    if shutil.which("pdfinfo") is None:
        return None
    out = subprocess.run(["pdfinfo", str(path)], capture_output=True, text=True, check=False).stdout
    m = re.search(r"Page size:\s+([\d.]+) x ([\d.]+) pts", out)
    return float(m.group(1)) / 72 if m else None


def main() -> int:
    D = load()
    S = summarise(D)
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    fig = draw(D, S)
    fit_width(fig, COL_WIDTH_IN - 2 * PAD_IN)          # coarse: tight box + 2 margins = COL_WIDTH_IN
    fit_pdf_page_width(fig, COL_WIDTH_IN)               # exact: the PDF page itself is COL_WIDTH_IN wide
    s_tight = save(fig, STEM, target_in=COL_WIDTH_IN)   # paper_style's scale ignores the margins
    S["print_scale_tight_bbox"] = round(s_tight, 3)
    page_w, page_h = pdf_page_size_in((Path(FIGURES_DIR) / f"{STEM}.pdf").read_bytes())
    S["pdf_page_in"] = [round(page_w, 3), round(page_h, 3)]
    S["print_scale"] = round(COL_WIDTH_IN / page_w, 3)   # what LaTeX applies at width=\\linewidth
    print(f"PDF page {page_w * 72:.1f} x {page_h * 72:.1f} pt (column = {COL_WIDTH_IN * 72:.0f} pt); "
          f"LaTeX scale at width=\\linewidth {S['print_scale']:.3f}; smallest text "
          f"{FONT['tick'] * S['print_scale']:.2f} pt")
    pdfinfo_w = pdf_page_width_in(Path(FIGURES_DIR) / f"{STEM}.pdf")
    if pdfinfo_w is not None:
        assert abs(pdfinfo_w - page_w) < 0.01, "pdfinfo and /MediaBox disagree on the page width"
    (Path(DATA_DIR) / "fig7_clustered_agreement.json").write_text(json.dumps(S, indent=2))
    print(json.dumps(S, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
