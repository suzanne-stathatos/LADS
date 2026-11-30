"""Export the numbers of Supp. fig:ks-example (KS worked example on two CVe clips) for its TikZ version.

Replaces the drawing half of ../fig_ks_example.py. The jittered crossing times, the KS statistic and the choice
of the two clips come from that script's own functions (jittered_times, ks, check) and the selection lines of its
main(), so the tables hold exactly what figures/ks-example.pdf draws. Its main()/save() are never called. The
result is checked against paper/data/fig_ks_example.json (clip names, n, D, p).

Writes to figures/tikz/data/ of the paper repo:
  ks_example_a.dat / ks_example_b.dat   the staircase: u = fraction of clip elapsed, F = fraction of fish crossed.
                                        First row (0, 0), last row (1, 1), the rows between are the n crossing times.
  ks_example_meta.tex                   \def's for n, D, p text and the largest-gap segment of each panel

Run (seconds):
  python figures/code/tikz_export/export_ks_example.py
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

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE))
import fig_ks_example as K  # noqa: E402  (import only: nothing is drawn or saved)

OUT_DEFAULT = Path(f"{LADS_PAPER}/figures/tikz/data")
STEM = "ks_example"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)

    # ---- fig_ks_example.main(), up to the drawing
    times = K.jittered_times()
    rows = []
    for clip, v in times.items():
        if v["n"] < K.MIN_N:
            continue
        D, seg, p = K.ks(v["u"])
        rows.append(dict(clip=clip, camera=v["camera"], n=v["n"], D=D, seg=seg, p=p))
    df = pd.DataFrame(rows)
    K.check(df)
    cand = df[df.n.between(*K.N_RANGE)]
    a = cand.loc[cand.p.idxmin()]
    b = cand.loc[(cand.p - K.P_KEEP_TARGET).abs().idxmin()]

    ref = json.loads(K.NUMBERS_OUT.read_text())
    meta = [f"%% written by {Path(__file__).name}: the two clips of fig:ks-example"]
    for letter, row, key in (("A", a, "a_rejects"), ("B", b, "b_keeps")):
        r = ref[key]
        assert str(row["clip"]) == r["clip"] and int(row["n"]) == r["n"], (row["clip"], r)
        assert abs(float(row["D"]) - r["D"]) < 1e-4 and abs(float(row["p"]) - r["p"]) < 0.01 * max(r["p"], 1e-12) + 1e-9
        u = np.sort(times[row["clip"]]["u"])
        n = len(u)
        t = pd.DataFrame(dict(u=np.r_[0.0, u, 1.0], F=np.r_[0.0, np.arange(1, n + 1) / n, 1.0]))
        path = out / f"{STEM}_{letter.lower()}.dat"
        t.to_csv(path, sep=" ", index=False, float_format="%.6f")
        print(f"  {path.name}: {len(t)} rows  ({row['clip']}, n = {n}, D = {row['D']:.4f}, p = {row['p']:.3g})")
        xs, y0, y1 = row["seg"]
        above = y1 > xs + 1e-12 and abs(y0 - xs) < 1e-12        # staircase above the diagonal at the gap
        ptxt = "p < 0.001" if row["p"] < 0.001 else f"p = {row['p']:.2f}"
        meta += [f"%% panel ({letter.lower()}): {row['clip']} ({row['camera']})",
                 f"\\def\\ksex{letter}n{{{n}}}",
                 f"\\def\\ksex{letter}D{{{row['D']:.2f}}}",
                 f"\\def\\ksex{letter}p{{{ptxt}}}",
                 f"\\def\\ksex{letter}gapx{{{xs:.6f}}}",
                 f"\\def\\ksex{letter}gaplo{{{y0:.6f}}}",
                 f"\\def\\ksex{letter}gaphi{{{y1:.6f}}}",
                 f"\\def\\ksex{letter}above{{{1 if above else 0}}}"]
    (out / f"{STEM}_meta.tex").write_text("\n".join(meta) + "\n")
    print(f"  {STEM}_meta.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
