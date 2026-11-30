"""Export the numbers of fig:sampling (figures/cve-annotation-sampling.pdf) for its TikZ version.

Source of truth: fig6_cve_sampling.py. Its load() and bucket_table() are imported; the four group-bys of its
panel functions (which draw while they compute) are replicated here line for line. The bucket table is checked
against paper/data/tab_count_samples.csv, which the matplotlib script wrote.

Writes to <paper repo>/figures/tikz/data/:
  cve_annotation_sampling_week.dat     (a) 14 week bins: label, corpus clips, CVe clips, CVe share %
  cve_annotation_sampling_bucket.dat   (b) 5 count buckets: corpus / CVe clips on the raw ADFG count, corpus clips on
                                       the TailFill count, CVe share % on the TailFill count (the black line)
  cve_annotation_sampling_camera.dat   (c) 5 cameras: all clips, clips with an ADFG count, with a CVe count, share %
  cve_annotation_sampling_hour.dat     (d) 24 hours: all clips, CVe clips, share %
  cve_annotation_sampling_meta.tex     legend counts and the tick labels of (a)

Run:
  python figures/code/tikz_export/export_cve_annotation_sampling.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[3]))
from paths import LADS_PAPER

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fig6_cve_sampling as S  # noqa: E402
from paper_style import CAMERA_ORDER, CAMERA_SHORT, DATA_DIR  # noqa: E402

OUT_DEFAULT = Path(f"{LADS_PAPER}/figures/tikz/data")
STEM = "cve_annotation_sampling"


def write(df, path):
    df.to_csv(path, sep=" ", index=False, float_format="%.6g")
    print(f"  {path.name}: {len(df)} rows")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    df = S.load()
    n_all, n_cve = len(df), int(df.has_cve.sum())

    # (a) panel_week
    w_all = df.groupby("week").size().reindex(range(S.N_WEEKS), fill_value=0)
    w_cve = df[df.has_cve].groupby("week").size().reindex(range(S.N_WEEKS), fill_value=0)
    labels = [(S.SEASON_START + pd.Timedelta(days=7 * i)).strftime("%-d~%b") for i in range(S.N_WEEKS)]
    wk = pd.DataFrame(dict(x=np.arange(S.N_WEEKS), label=labels, corpus=w_all.values, cve=w_cve.values,
                           share=100 * w_cve.values / w_all.values))
    write(wk, out / f"{STEM}_week.dat")

    # (b) panel_buckets
    E = df[df.has_expert]
    T = {k: S.bucket_table(E, c) for k, c in (("raw", "raw_total"), ("fcap", "fcap_total"))}
    ref = pd.read_csv(Path(DATA_DIR) / "tab_count_samples.csv")
    for key in ("raw", "fcap"):
        r = ref[(ref["bucketing"] == key) & (ref["bucket"] != "all")]
        assert (r["corpus"].to_numpy(int) == T[key]["corpus"].to_numpy(int)).all(), key
        assert (r["cve"].to_numpy(int) == T[key]["cve"].to_numpy(int)).all(), key
    bk = pd.DataFrame(dict(x=np.arange(len(S.BUCKET_NAMES)), bucket=S.BUCKET_NAMES,
                           corpus_raw=T["raw"]["corpus"].values, cve_raw=T["raw"]["cve"].values,
                           corpus_tailfill=T["fcap"]["corpus"].values, cve_tailfill=T["fcap"]["cve"].values,
                           share_tailfill=T["fcap"]["sampled_pct"].values, share_raw=T["raw"]["sampled_pct"].values))
    write(bk, out / f"{STEM}_bucket.dat")
    n_e, n_s = len(E), int(E.has_cve.sum())

    # (c) panel_camera
    g = df.groupby("camera").agg(all=("has_cve", "size"), expert=("has_expert", "sum"),
                                 cve=("has_cve", "sum")).reindex(CAMERA_ORDER)
    cam = pd.DataFrame(dict(x=np.arange(len(CAMERA_ORDER)), camera=[CAMERA_SHORT[c] for c in CAMERA_ORDER],
                            all=g["all"].values, adfg=g["expert"].values, cve=g["cve"].values,
                            share=(100 * g.cve / g["all"]).values))
    write(cam, out / f"{STEM}_camera.dat")

    # (d) panel_hour
    h = df.groupby("hour").agg(all=("has_cve", "size"), cve=("has_cve", "sum")).reindex(range(24), fill_value=0)
    hr = pd.DataFrame(dict(x=np.arange(24), all=h["all"].values, cve=h["cve"].values,
                           share=(100 * h.cve / h["all"]).values))
    write(hr, out / f"{STEM}_hour.dat")

    c = lambda n: f"{n:,}".replace(",", "{,}")  # noqa: E731
    meta = (f"% written by figures/code/tikz_export/export_{STEM}.py\n"
            f"\\def\\ssNAll{{{c(n_all)}}}\\def\\ssNCVe{{{c(n_cve)}}}\\def\\ssPctCVe{{{100 * n_cve / n_all:.1f}}}\n"
            f"\\def\\ssNADFG{{{c(n_e)}}}\\def\\ssNCVeADFG{{{c(n_s)}}}\n"
            f"\\def\\ssWeekLabels{{{','.join(labels)}}}\n"
            f"\\def\\ssWeekYmax{{{w_all.max() * 1.1:.0f}}}\\def\\ssCamYmax{{{g['all'].max() * 1.1:.0f}}}"
            f"\\def\\ssHourYmax{{{h['all'].max() * 1.1:.0f}}}\n")
    (out / f"{STEM}_meta.tex").write_text(meta)
    print(meta)
    print(wk.round(1).to_string(), bk.round(1).to_string(), cam.round(1).to_string(), sep="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
