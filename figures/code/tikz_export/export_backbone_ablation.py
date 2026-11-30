"""Numbers behind fig:backbone_ablation for its TikZ version (paper repo: figures/tikz/backbone_ablation.tex).

Reads what fig_backbone_ablation.py last wrote to paper/data/ (backbone_ablation.csv: one row per
(cell, variant) at its seed; backbone_ablation_cnn_seeds.csv: the CNN's min / max over kept seeds per cell), or,
with --from-loader, calls that script's load() on the run directories (same numbers; checked 2026-11-11).
The grid (CELLS) and the variants (VARIANTS) are imported from the matplotlib script, so the row order follows it.

Writes to figures/tikz/data/ of the paper repo:
  backbone_ablation_<variant>.dat    one row per cell: row (0 = top), nmane, nmae, seed      (7 files)
  backbone_ablation_cnn_range.dat    the grey band: per cell two rows (CNN min, CNN max), blank line between cells;
                                        the nmane and nmae columns are each metric's own min / max
  backbone_ablation_meta.tex         \backboneRowLabels (y tick labels) and \backboneBlockRules (rules between
                                        supervision forms)

Run:
  python figures/code/tikz_export/export_backbone_ablation.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[3]))
from paths import LADS_PAPER

import argparse
import sys
from pathlib import Path

import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
import fig_backbone_ablation as B  # noqa: E402  (constants + load(); main() is never called)
from paper_style import DATA_DIR  # noqa: E402

STEM = "backbone_ablation"
OUT_DEFAULT = Path(f"{LADS_PAPER}/figures/tikz/data")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--from-loader", action="store_true", help="score the run directories instead of reading paper/data")
    args = ap.parse_args()
    if args.from_loader:
        rows, ctrl = B.load()
    else:
        rows = pd.read_csv(Path(DATA_DIR) / f"{STEM}.csv")
        ctrl = pd.read_csv(Path(DATA_DIR) / f"{STEM}_cnn_seeds.csv").set_index("cell")
    cells = [c for c, *_ in B.CELLS]
    row_of = {c: i for i, c in enumerate(cells)}
    for vkey, *_ in B.VARIANTS:
        sub = rows[rows["variant"] == vkey].set_index("cell").reindex(cells).reset_index()
        t = pd.DataFrame({"row": sub["cell"].map(row_of), "cell": sub["cell"], "nmane": sub["nMANE"],
                          "nmae": sub["nMAE"], "seed": sub["seed"]}).dropna(subset=["nmane", "nmae"])
        t.to_csv(args.out / f"{STEM}_{vkey}.dat", sep=" ", index=False, float_format="%.6g")
        print(f"  {STEM}_{vkey}.dat: {len(t)} rows")
    lines, n_seg = ["row nmane nmae"], 0
    for c in cells:
        r = ctrl.loc[c]
        if r["n"] > 1:                       # the matplotlib figure draws no band for a single kept seed
            lines += [f"{row_of[c]} {r['nMANE_min']:.6g} {r['nMAE_min']:.6g}",
                      f"{row_of[c]} {r['nMANE_max']:.6g} {r['nMAE_max']:.6g}", ""]
            n_seg += 1
    (args.out / f"{STEM}_cnn_range.dat").write_text("\n".join(lines) + "\n")
    print(f"  {STEM}_cnn_range.dat: {n_seg} segments")
    labels = ",".join("{%s}" % B.ROW_LABEL[c] for c in cells)
    sups = [sup for _, _, sup, _ in B.CELLS]
    rules = "".join(r"\backbonerule{%g}" % (i + 0.5) for i in range(len(sups) - 1) if sups[i] != sups[i + 1])
    (args.out / f"{STEM}_meta.tex").write_text(
        "% written by export_backbone_ablation.py: rows of fig:backbone_ablation, top to bottom\n"
        f"\\def\\backboneRowLabels{{{labels}}}%\n\\def\\backboneRowCount{{{len(cells)}}}%\n"
        f"\\def\\backboneBlockRules{{{rules}}}%\n")
    print(f"  {STEM}_meta.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
