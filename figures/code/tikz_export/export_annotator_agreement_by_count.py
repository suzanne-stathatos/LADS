"""Export the numbers of fig:annot-agreement-by-count (figures/annotator-agreement-by-count.pdf) for its TikZ version.

Source of truth: fig_annotator_agreement_by_count.py. Its data prep sits inside main() (which also saves the PDF),
so the same lines are replicated here on the same loader, fig8_fcap_effect.load(): paired, non-cap-hit clips minus
the three unflagged F-cap stops, grouped by CVe count with the buckets of tab:count_samples. The exporter checks
its numbers against paper/data/annotator_agreement_by_count.json, which the matplotlib script wrote.

Writes to <paper repo>/figures/tikz/data/:
  annotator_agreement_by_count_abs.dat           (a) k = 0..10 fish, one column of % per group
  annotator_agreement_by_count_rel_<group>.dat   (b) tolerance in % of the CVe count vs % of clips, one file per
                                                 group. The matplotlib figure evaluates 501 tolerances (0..50 %);
                                                 the curves are step functions, so only the vertices of that
                                                 501-point polyline are kept (identical drawing, fewer points).
  annotator_agreement_by_count_meta.tex          group sizes and the three marked all-clip numbers

Run:
  python figures/code/tikz_export/export_annotator_agreement_by_count.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[3]))
from paths import LADS_PAPER

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fig8_fcap_effect as f8  # noqa: E402
import fig_annotator_agreement_by_count as A  # noqa: E402

OUT_DEFAULT = Path(f"{LADS_PAPER}/figures/tikz/data")
STEM = "annotator_agreement_by_count"
SLUGS = ["all", "b0", "b1to2", "b3to10", "b11to30", "b31plus"]
MACRO = ["All", "Zero", "OneTwo", "ThreeTen", "ElevenThirty", "ThirtyOnePlus"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)

    e = f8.load()
    p = e[e["has_cve"] & ~e["cap_hit"]].copy()
    p = p[~((p["raw"] <= 10) & (p["cve"] >= 200))]
    x, y = p["raw"].to_numpy(float), p["cve"].to_numpy(float)
    ad = np.abs(x - y)
    ks = np.arange(0, A.K_MAX + 1)
    rs = np.linspace(0, A.R_MAX, 501)
    groups = [("all clips", np.ones(len(p), bool))] + [(lab, (y >= lo) & (y <= hi)) for lab, lo, hi in A.BUCKETS]
    ref = json.loads(A.STATS_JSON.read_text())

    abs_tab, meta = pd.DataFrame({"k": ks}), [f"% written by figures/code/tikz_export/export_{STEM}.py"]
    for (lab, m), slug, mac in zip(groups, SLUGS, MACRO):
        fa = np.array([(ad[m] <= k).mean() for k in ks]) * 100
        fr = np.array([(ad[m] <= r * y[m] + 1e-9).mean() for r in rs]) * 100
        w10 = float((ad[m] <= 0.10 * y[m]).mean() * 100)
        assert int(m.sum()) == ref[lab]["n"] and abs(fa[0] - ref[lab]["exact"]) < 1e-9 \
            and abs(fa[2] - ref[lab]["within2"]) < 1e-9 and abs(w10 - ref[lab]["within10pct"]) < 1e-9, lab
        abs_tab[slug] = fa
        # vertices of the 501-point polyline: drop interior points of constant runs
        keep = np.ones(len(rs), bool)
        keep[1:-1] = (fr[1:-1] != fr[:-2]) | (fr[1:-1] != fr[2:])
        t = pd.DataFrame({"r": rs[keep] * 100, "pct": fr[keep]})
        t.to_csv(out / f"{STEM}_rel_{slug}.dat", sep=" ", index=False, float_format="%.6g")
        print(f"  {STEM}_rel_{slug}.dat: {len(t)} rows (n = {m.sum()})")
        meta.append(f"\\def\\aaN{mac}{{{int(m.sum()):,}}}".replace(",", "{,}"))
        if lab == "all clips":
            meta.append(f"\\def\\aaExact{{{fa[0]:.4f}}}\\def\\aaExactTxt{{{fa[0]:.0f}}}"
                        f"\\def\\aaWithinTwo{{{fa[2]:.4f}}}\\def\\aaWithinTwoTxt{{{fa[2]:.0f}}}"
                        f"\\def\\aaWithinTen{{{w10:.4f}}}\\def\\aaWithinTenTxt{{{w10:.0f}}}")
    abs_tab.to_csv(out / f"{STEM}_abs.dat", sep=" ", index=False, float_format="%.6g")
    print(f"  {STEM}_abs.dat: {len(abs_tab)} rows")
    (out / f"{STEM}_meta.tex").write_text("\n".join(meta) + "\n")
    print("\n".join(meta))
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex
    print("viridis colours of the five buckets:", [to_hex(plt.cm.viridis(v)) for v in np.linspace(0.0, 0.92, 5)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
