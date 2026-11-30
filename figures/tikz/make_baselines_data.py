"""Numbers of Table 2 (tab:baselines, hand-typed in main.tex) as data tables for the TikZ plot candidates.

Table 2 has no generator, so this list is the plot's copy of it: edit BASELINES when a cell of the table changes,
then run   python3 figures/tikz/make_baselines_data.py   from the repo root. `--check main.tex` compares every
number here with the rows of the table in main.tex and fails on any difference.

Writes into figures/tikz/data/:
  baselines.dat            one row per table row (method x training data), with its position `y` in the plot
  baselines_<train>.dat    the same rows split by training data (one \\addplot, one marker each)
  baselines_sd.dat         the rows with three seeds, i.e. the ones that get a +-1 s.d. whisker
  baselines_offscale.dat   the rows whose nMAE is beyond NMAE_CLIP (linear nMAE axes print their value)
  baselines_methods.dat    one row per method: label and the y of the middle of its rows
  baselines_families.dat   one row per family header
  baselines_plane_*.dat    tab2_plane.tex only: the direct labels of its two panels and where they sit
  baselines_sc_*           tab2_scatter.tex (fig:baselines in the paper): points per family and marker, labels;
                           baselines_sc_oursxyt_* = SC_EXTRA, points of the figure that are not rows of the table
  baselines_meta.tex       \\def's with the y-range, for the figure geometry

Training-data keys: none = no training (exemplars, thresholds or a text prompt only), cfc = trained on the 2018
season (CFC22 / CFC26), cve574 / adfg574 / adfg11k = the three LADS training sets of Figure 5.
A s.d. of 0 with seeds = 1 is a single deterministic run (no "+-" in the table).
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

OUT = Path(__file__).resolve().parent / "data"

# (family, [(method label, short label, ours, [(train, nMNE, sd, nMANE, sd, nMAE, sd, seeds), ...]), ...])
BASELINES = [
    ("Video: detect, track, count", "detect + track", [
        ("YOLOv5 + ByteTrack", "YOLOv5+BT", 0, [("cfc", 0.30, 0.37, 0.30, 0.37, 2.17, 0.16, 3)]),
        ("CountGD + ByteTrack", "CountGD+BT", 0, [("none", -0.98, 0, -0.98, 0, 1.05, 0, 1)]),
        ("CountVid", "CountVid", 0, [("none", -1.00, 0, -1.00, 0, 1.00, 0, 1)]),
        ("Fg. posterior + ByteTrack", "Fg. post.+BT", 0, [("none", -0.27, 0, -0.27, 0, 0.33, 0, 1)]),
    ]),
    ("Video: text-prompted", "text-prompted", [
        ("CountGD + ByteTrack", "CountGD+BT", 0, [("none", -0.97, 0, -0.97, 0, 1.04, 0, 1)]),
        ("SAM 3 + ByteTrack", "SAM 3+BT", 0, [("cfc", -1.08, 0, -1.22, 0, 22.95, 0, 1)]),
        ("Qwen3-VL-8B", "Qwen3-VL", 0, [("none", -1.04, 0, -0.99, 0, 9.84, 0, 1)]),
    ]),
    ("Space-time images ($xt$, $yt$)", "space-time images", [
        ("Echogram counter", "Echogram", 0, [("cfc", -0.14, 0.14, -0.14, 0.13, 0.79, 0.12, 3),
                                             ("cve574", -0.04, 0.04, -0.07, 0.03, 0.35, 0.00, 3)]),
        ("TARDIS", "TARDIS", 0, [("cfc", -0.14, 0.03, -0.15, 0.03, 0.39, 0.02, 3)]),
        ("CSRNet", "CSRNet", 0, [("cve574", 0.06, 0.13, 0.04, 0.12, 0.41, 0.06, 3),
                                 ("adfg574", -0.34, 0.01, -0.35, 0.01, 0.60, 0.04, 3),
                                 ("adfg11k", -0.14, 0.09, -0.16, 0.09, 0.50, 0.01, 3)]),
        ("CountGD", "CountGD", 0, [("none", -1.01, 0, -1.01, 0, 1.02, 0, 1)]),
        ("\\Method{} (ours)", "\\Method", 1, [("cve574", 0.01, 0.03, 0.00, 0.04, 0.33, 0.06, 3),
                                              ("adfg574", -0.02, 0.03, -0.03, 0.02, 0.35, 0.03, 3),
                                              ("adfg11k", 0.07, 0.04, 0.05, 0.04, 0.28, 0.02, 3)]),
    ]),
]
TRAINS = ["none", "cfc", "cve574", "adfg574", "adfg11k"]

# tab2_plane.tex only: the window of its enlarged panel, and where each direct label sits relative to its point
# (a TikZ anchor: "west" puts the label to the RIGHT of the point, "south" above it).
ZOOM = dict(xmin=-0.45, xmax=0.25, ymin=0.27, ymax=0.90)
ZOOM_LABELS = {      # (method label, training data) -> (label text, anchor[, label position (nMNE, nMAE)])
    ("Fg. posterior + ByteTrack", "none"): ("Fg. posterior + BT", "north"),
    ("Echogram counter", "cfc"): ("Echogram", "south west"),
    ("Echogram counter", "cve574"): ("Echogram", "north east"),
    ("TARDIS", "cfc"): ("TARDIS", "north east"),
    ("CSRNet", "cve574"): ("CSRNet", "south west"),
    ("CSRNet", "adfg574"): ("CSRNet", "west"),
    ("CSRNet", "adfg11k"): ("CSRNet", "south"),
    ("\\Method{} (ours)", "cve574"): ("\\textbf{\\Method}", "north west"),
    ("\\Method{} (ours)", "adfg574"): ("\\textbf{\\Method}", "south east"),
    # no free spot next to this point: the label sits in the empty area above, joined by a leader line
    ("\\Method{} (ours)", "adfg11k"): ("\\textbf{\\Method}", "north west"),
}
OVERVIEW_LABELS = [  # (nMNE, nMAE, label text, anchor): the points outside the enlarged window
    (0.30, 2.17, "YOLOv5 + ByteTrack", "south"),
    (-1.08, 22.95, "SAM 3 + ByteTrack", "west"),
    (-1.04, 9.84, "Qwen3-VL-8B", "west"),
    (-0.97, 1.03, "CountGD, CountVid", "west"),
]
# ---- tab2_scatter.tex (the figure in the paper, fig:baselines): colour = family, marker = training data.
SC_FAM = ["det", "txt", "st"]                       # family index -> key (light purple, pink, dark blue)
SC_EXEMPLAR = {(0, "CountGD + ByteTrack"), (0, "CountVid"), (2, "CountGD")}    # prompted with exemplars: diamond
SC_PROMPT = {(1, "SAM 3 + ByteTrack")}              # Table 2 lists it by its text prompt: circle, not square
SC_SHAPES = ["cfc", "ex", "none", "cve574", "adfg574", "adfg11k"]
# nMAE axis since 2026-11-15 (user: log scale, to separate the cluster and show the gap to the ideal counter):
# logarithmic from SC_V0 up to 1 (one decade = 1 axis unit), SC_K axis units per decade above 1, and a short linear
# piece of height SC_B from 0 to SC_V0 so that the ideal counter (nMAE 0) still has a place (drawn as an axis break).
# Until then: linear up to 1, 1 + K log10 above.
SC_K = 0.35
SC_V0, SC_B = 0.1, 0.16
SC_LABEL_OTHERS = False     # 2026-11-13 (user): only the star and CrossCount are named in the figure; True names every counter
SC_ZOOM = dict(xmin=-0.45, xmax=0.25, ymin=-0.06, ymax=0.95)
# direct labels. (family, method, training data) -> (text, TikZ anchor of the label, label position or None)
# With a position the label sits there and a leader line joins it to the point.
SC_ZOOM_LABELS = {
    (0, "Fg. posterior + ByteTrack", "none"): ("Fg. posterior + ByteTrack", "north", None),
    (2, "Echogram counter", "cfc"): ("Echogram", "south west", None),
    (2, "Echogram counter", "cve574"): ("Echogram", "east", (-0.10, 0.19)),
    (2, "TARDIS", "cfc"): ("TaRDIS", "south east", None),
    (2, "CSRNet", "cve574"): ("CSRNet", "south west", None),
    (2, "CSRNet", "adfg574"): ("CSRNet", "south west", None),
    (2, "CSRNet", "adfg11k"): ("CSRNet", "south west", None),
}
SC_OURS_LABEL = ("\\textbf{\\Method{} (ours)}", "east", (-0.13, 0.17))     # in the single panel since 2026-11-13     # one label, a leader to each of its points
SC_OVER_LABELS = {
    (0, "YOLOv5 + ByteTrack", "cfc"): ("YOLOv5 + ByteTrack", "north", None),
    (1, "SAM 3 + ByteTrack", "cfc"): ("SAM 3 + ByteTrack", "west", None),
    (1, "Qwen3-VL-8B", "none"): ("Qwen3-VL-8B", "west", None),
}
# the four counters that sit on top of each other at about (-1, 1): one leader, then a list with their markers
SC_STACK_AT = (-0.64, 5.0)                          # (nMNE, nMAE) of the first list row
# Display-only offsets for those four, so that their markers do not hide each other (user, 2026-11-13: "add like
# 0.01 jitter"; 0.01 is 1.3 pt at print size, under a marker's width, so the offsets are 0.03 in nMNE and 0.035 on
# the transformed nMAE axis). The table and the .dat columns nmae / *_sd keep the true values.
SC_JITTER = {
    (0, "CountGD + ByteTrack", "none"): (+0.03, +0.035),
    (0, "CountVid", "none"): (-0.03, -0.035),
    (1, "CountGD + ByteTrack", "none"): (+0.03, -0.035),
    (2, "CountGD", "none"): (-0.03, +0.035),
}
# Points of the scatter that are NOT rows of tab:baselines (so --check ignores them). Same colour as their training
# set, their own marker (diamond). 2026-11-14 (user): CrossCount count+xyt on ADFG-11k, the default row of
# tab:all_results (whole-clip TailFill count, xyt loss up to t_F), 3 seeds.
SC_EXTRA = [    # (file key, training data, nMNE, sd, nMAE, sd)
    ("oursxyt", "adfg11k", 0.03, 0.09, 0.24, 0.02),
]
SC_STACK = [
    ((0, "CountGD + ByteTrack", "none"), "CountGD + ByteTrack"),
    ((0, "CountVid", "none"), "CountVid"),
    ((1, "CountGD + ByteTrack", "none"), "CountGD + ByteTrack"),
    ((2, "CountGD", "none"), "CountGD on $xt$"),
]


def sc_t(v: float) -> float:
    """nMAE -> position on the overview panel's y axis."""
    import math
    if v <= SC_V0:
        return SC_B * v / SC_V0
    return SC_B + (math.log10(v / SC_V0) if v <= 1 else math.log10(1 / SC_V0) + SC_K * math.log10(v))


def scatter(rows) -> None:
    for r in rows:
        key = (r["fam"], r["method"])
        r["shape"] = "ex" if key in SC_EXEMPLAR else "none" if key in SC_PROMPT else r["train"]
        r["nmae_t"] = sc_t(r["nmae"])
        r["t_lo"] = r["nmae_t"] - sc_t(r["nmae"] - r["nmae_sd"])
        r["t_hi"] = sc_t(r["nmae"] + r["nmae_sd"]) - r["nmae_t"]
    rows = [dict(r) for r in rows]                      # the jitter below must not leak into the other figures' files
    for r in rows:
        dx, dy = SC_JITTER.get((r["fam"], r["method"], r["train"]), (0.0, 0.0))
        r["nmne"] += dx
        r["nmae_t"] += dy
    cols = ["nmne", "nmae", "nmae_t", "nmne_sd", "nmae_sd", "t_lo", "t_hi"]
    for fi, f in enumerate(SC_FAM):
        for sh in SC_SHAPES:
            (OUT / f"baselines_sc_{f}_{sh}.dat").write_text(
                table([r for r in rows if r["fam"] == fi and r["shape"] == sh and not r["ours"]], cols))
    for sh in ("cve574", "adfg574", "adfg11k"):         # ours: its own colours (Figure 5's training-set colours)
        (OUT / f"baselines_sc_ours_{sh}.dat").write_text(table([r for r in rows if r["ours"] and r["shape"] == sh], cols))
    for key, train, nmne, s1, nmae, s3 in SC_EXTRA:
        t = sc_t(nmae)
        (OUT / f"baselines_sc_{key}_{train}.dat").write_text(table([dict(
            nmne=nmne, nmae=nmae, nmae_t=t, nmne_sd=s1, nmae_sd=s3, t_lo=t - sc_t(nmae - s3), t_hi=sc_t(nmae + s3) - t)], cols))

    def labels(spec, y, inside):
        out = []
        for r in rows:
            k = (r["fam"], r["method"], r["train"])
            if k not in spec:
                assert not inside(r) or r["ours"], f"no label for {k}"
                continue
            text, anchor, pos = spec[k]
            px, py = r["nmne"], y(r)
            lx, ly = (pos[0], sc_t(pos[1]) if y(r) != r["nmae"] or pos[1] > 1 else pos[1]) if pos else (px, py)
            col = "blSc" + SC_FAM[r["fam"]] + "Text"
            if pos:
                out.append(f"\\draw[blSc leader, {col}] (axis cs:{px:.4g},{py:.4g}) -- (axis cs:{lx:.4g},{ly:.4g});")
            out.append(f"\\node[blSc label, anchor={anchor}, text={col}] at (axis cs:{lx:.4g},{ly:.4g}) {{{text}}};")
        return out

    def in_zoom(r):
        return (SC_ZOOM["xmin"] < r["nmne"] < SC_ZOOM["xmax"]) and (SC_ZOOM["ymin"] < r["nmae"] < SC_ZOOM["ymax"])
    zoom = labels(SC_ZOOM_LABELS, lambda r: r["nmae"], in_zoom)
    if not SC_LABEL_OTHERS:
        zoom = []
    text, anchor, (lx, ly) = SC_OURS_LABEL
    for r in rows:
        if r["ours"]:
            zoom.append(f"\\draw[blSc leader, blScstText] (axis cs:{r['nmne']:.4g},{r['nmae']:.4g}) -- "
                        f"(axis cs:{lx:.4g},{ly:.4g});")
    zoom.append(f"\\node[blSc label, anchor={anchor}, text=blScstText] at (axis cs:{lx:.4g},{ly:.4g}) {{{text}}};")
    stack_keys = {k for k, _ in SC_STACK}
    over = labels(SC_OVER_LABELS, lambda r: r["nmae_t"],
                  lambda r: not in_zoom(r) and (r["fam"], r["method"], r["train"]) not in stack_keys)
    by_key = {(r["fam"], r["method"], r["train"]): r for r in rows}
    sx, sy = SC_STACK_AT
    cx = sum(by_key[k]["nmne"] for k, _ in SC_STACK) / len(SC_STACK)
    cy = sum(by_key[k]["nmae_t"] for k, _ in SC_STACK) / len(SC_STACK)
    over.append(f"\\blScStackLeader{{{cx:.4g}}}{{{cy:.4g}}}{{{sx:.4g}}}{{{sc_t(sy):.4g}}}{{{len(SC_STACK)}}}")
    for i, (k, text) in enumerate(SC_STACK):
        r = by_key[k]
        over.append(f"\\blScStackRow{{{sx:.4g}}}{{{sc_t(sy):.4g}}}{{{i}}}{{{SC_FAM[r['fam']]}}}{{{r['shape']}}}{{{text}}}")
    if not SC_LABEL_OTHERS:
        over = []
    text, anchor, (lx, ly) = SC_OURS_LABEL
    for r in rows:
        if r["ours"]:
            over.append(f"\\draw[blSc leader, black!60] (axis cs:{r['nmne']:.4g},{r['nmae_t']:.4g}) -- "
                        f"(axis cs:{lx:.4g},{sc_t(ly):.4g});")
    over.append(f"\\node[blSc label, anchor={anchor}, inner sep=1.5pt] at (axis cs:{lx:.4g},{sc_t(ly):.4g}) {{{text}}};")
    ticks = [0, 0.1, 0.2, 0.3, 0.5, 1, 3, 10, 30]
    (OUT / "baselines_sc_meta.tex").write_text("\n".join([
        "% written by figures/tikz/make_baselines_data.py",
        r"\def\blScZoomXmin{%(xmin)s}\def\blScZoomXmax{%(xmax)s}\def\blScZoomYmin{%(ymin)s}\def\blScZoomYmax{%(ymax)s}" % SC_ZOOM,
        r"\def\blScYticks{" + ",".join("%.4g" % sc_t(t) for t in ticks) + "}",
        r"\def\blScYticklabels{" + ",".join(str(t) for t in ticks) + "}",
        r"\def\blScYmax{" + "%.4g" % sc_t(36) + "}",
        r"\def\blScYbreak{" + "%.4g" % sc_t(SC_V0 / 2) + "}",
        r"\def\blScZoomLabels{%", *[l + "%" for l in zoom], "}",
        r"\def\blScOverLabels{%", *[l + "%" for l in over], "}",
    ]) + "\n")


FAMILY_H, METHOD_GAP, FAMILY_GAP = 1.25, 0.35, 0.25     # in rows: header height, gap after a method / a family
NMAE_CLIP = 2.5                                         # linear nMAE axes end here; larger values are off scale


def layout():
    rows, methods, families, y, slot = [], [], [], 0.0, 0.0
    for fi, (fam, fam_short, meths) in enumerate(BASELINES):
        y -= FAMILY_H if fi == 0 else FAMILY_H + FAMILY_GAP
        families.append(dict(y=y + 0.15, label=fam, short=fam_short, fam=fi, slot0=slot))
        slot_start = slot
        for mi, (label, short, ours, entries) in enumerate(meths):
            ys, slots = [], []
            for (train, nmne, s1, nmane, s2, nmae, s3, seeds) in entries:
                y -= 1.0
                rows.append(dict(y=y, slot=slot, train=train, nmne=nmne, nmne_sd=s1, nmane=nmane, nmane_sd=s2,
                                 nmae=nmae, nmae_sd=s3, nmae_c=min(nmae, NMAE_CLIP), off=int(nmae > NMAE_CLIP),
                                 seeds=seeds, fam=fi, ours=ours, method=label))
                ys.append(y)
                slots.append(slot)
                slot += 1.0
            methods.append(dict(y=sum(ys) / len(ys), ytop=max(ys), ybot=min(ys), slot=sum(slots) / len(slots),
                                label=label, short=short, ours=ours, fam=fi, n=len(ys)))
            y -= METHOD_GAP
            slot += 0.5
        slot -= 0.5
        families[-1].update(slot0=slot_start, slot1=slot - 1.0)
        slot += 1.2
        y += METHOD_GAP
    return rows, methods, families, y - 0.9, slot - 1.2


def table(rows, cols):
    def cell(v):
        if isinstance(v, float):
            return f"{v:.6g}"
        s = str(v)
        return "{" + s + "}" if (" " in s or "\\" in s or "$" in s or s == "") else s
    return "\n".join([" ".join(cols)] + [" ".join(cell(r[c]) for c in cols) for r in rows]) + "\n"


def check(tex: Path) -> None:
    """Every (nMNE, nMANE, nMAE) triple of tab:baselines in main.tex must equal this file's, in order."""
    src = tex.read_text()
    body = src[src.index("\\label{tab:baselines}"):src.index("\\label{tab:count_results}")]
    num = r"(?<![\d.])([+-]?\d+\.\d+)(?: \$\\pm\$ (\d+\.\d+))?"
    got = []
    for line in body.splitlines():
        if line.lstrip().startswith("%") or "\\quad" not in line:
            continue
        m = re.findall(num, line.split("&", 1)[1])
        assert len(m) == 3, line
        got.append(tuple((float(v), float(sd) if sd else 0.0) for v, sd in m))
    mine = [((r["nmne"], r["nmne_sd"]), (r["nmane"], r["nmane_sd"]), (r["nmae"], r["nmae_sd"])) for r in layout()[0]]
    assert len(got) == len(mine), (len(got), len(mine))
    bad = [(i, g, m) for i, (g, m) in enumerate(zip(got, mine)) if g != m]
    assert not bad, bad
    print(f"check: all {len(mine)} rows match tab:baselines in {tex}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", type=Path, help="main.tex to compare the numbers with")
    a = ap.parse_args()
    rows, methods, families, ymin, slot_max = layout()
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["y", "slot", "train", "nmne", "nmne_sd", "nmane", "nmane_sd", "nmae", "nmae_sd", "nmae_c", "off",
            "seeds", "fam", "ours"]
    (OUT / "baselines.dat").write_text(table(rows, cols))
    for t in TRAINS:
        (OUT / f"baselines_{t}.dat").write_text(table([r for r in rows if r["train"] == t], cols))
    (OUT / "baselines_offscale.dat").write_text(table([r for r in rows if r["off"]], cols))
    (OUT / "baselines_sd.dat").write_text(table([r for r in rows if r["seeds"] > 1], cols))
    (OUT / "baselines_methods.dat").write_text(
        table(methods, ["y", "ytop", "ybot", "slot", "n", "ours", "fam", "label", "short"]))
    (OUT / "baselines_families.dat").write_text(table(families, ["y", "fam", "slot0", "slot1", "label", "short"]))
    zoom = []
    for r in rows:
        if ZOOM["xmin"] < r["nmne"] < ZOOM["xmax"] and ZOOM["ymin"] < r["nmae"] < ZOOM["ymax"]:
            text, anchor, *pos = ZOOM_LABELS[(r["method"], r["train"])]
            lx, ly = pos[0] if pos else (r["nmne"], r["nmae"])
            zoom.append(dict(r, label=text, anchor=anchor, lx=float(lx), ly=float(ly), leader=int(bool(pos))))
    zcols = ["nmne", "nmae", "lx", "ly", "leader", "train", "label", "anchor"]
    (OUT / "baselines_plane_zoom.dat").write_text(table(zoom, zcols))
    (OUT / "baselines_plane_leaders.dat").write_text(table([z for z in zoom if z["leader"]], zcols))
    (OUT / "baselines_plane_overview.dat").write_text(
        table([dict(nmne=x, nmae=y, label=t, anchor=an) for x, y, t, an in OVERVIEW_LABELS],
              ["nmne", "nmae", "label", "anchor"]))
    scatter(rows)
    ours = [m for m in methods if m["ours"]]
    ours_slots = [r["slot"] for r in rows if r["ours"]]
    row_ys = ",".join("%.6g" % r["y"] for r in rows)
    row_slots = ",".join("%.6g" % r["slot"] for r in rows)
    meta = [
        "% written by figures/tikz/make_baselines_data.py",
        r"\def\blYmin{" + "%.3f" % ymin + r"}\def\blYmax{0}\def\blRows{" + "%.3f" % -ymin + "}",
        r"\def\blSlotMax{" + "%.3f" % slot_max + r"}\def\blClip{" + str(NMAE_CLIP) + "}",
        r"\def\blOursTop{" + "%.3f" % (ours[0]["ytop"] + 0.5) + r"}\def\blOursBot{" + "%.3f" % (ours[0]["ybot"] - 0.5) + "}",
        r"\def\blOursSlotA{" + "%.3f" % (min(ours_slots) - 0.6) + r"}\def\blOursSlotB{" + "%.3f" % (max(ours_slots) + 0.6) + "}",
        r"\def\blRowYs{" + row_ys + "}",
        r"\def\blSlots{" + row_slots + "}",
        r"\def\blZoomXmin{%(xmin)s}\def\blZoomXmax{%(xmax)s}\def\blZoomYmin{%(ymin)s}\def\blZoomYmax{%(ymax)s}" % ZOOM,
    ]
    (OUT / "baselines_meta.tex").write_text("\n".join(meta) + "\n")
    print(f"wrote {len(rows)} rows, {len(methods)} methods, {len(families)} families to {OUT} "
          f"(y from {ymin:.2f} to 0, slots 0 to {slot_max:.1f})")
    if a.check:
        check(a.check)


if __name__ == "__main__":
    main()
