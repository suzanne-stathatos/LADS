"""What the two proposed test sets are made of: whose count each clip carries, and how many fish.

The small test set is the clips on the test days that an CVe annotator counted: 597 clips, every
label a human count. The large test set is every clip on those same 31 days: 7,143 clips, most of
whose labels the F-cap extrapolation produced rather than a person.

Two things about the large set have to be seen separately, so the figure uses two colour schemes and
never mixes them:

  (a), (b), (c)   WHOSE count it is, in green and purple. Green is the CVe track, purple the expert
                  ADFG track, dark where the reviewer's marks are the whole count and pale where the
                  protocol inferred it.
                    CVe, exact        the second annotator's clicks (this IS the small test set)
                    ADFG, exact        the cap was never hit, so the marks are the count
                    ADFG, extrapolated the count was inferred: either the cap was hit and the label
                                      carries [lo, hi], or the reviewer stopped early and it carries
                                      only a floor. The second case, 925 clips, has no ceiling and no
                                      symmetric error can be scored against it; kept in the JSON
                                      under floor_only. The wedge is NOT called "with a confidence
                                      interval" for that reason.
  (d), (e)        HOW MANY FISH the clip holds, cool to warm, the same buckets and ramp as
                  trainset-counts so the training and test sets can be read against each other.

(a) is one panel because the small test set is DEFINED as the CVe-counted clips: its clips and its
fish are both 100 % one wedge, and a second panel would repeat it. Every other row is the large set
counted two ways, by CLIPS then by FISH, and in both rows the two disagree. That disagreement is the
point: by clips the large set looks mostly exact and mostly sparse, by fish it is 88 % inferred and
most of it sits in the clips holding 100 or more.

Labels follow the split's own tiers, and the count is the clip's evaluation label: the CVe count
where the clip has one, otherwise the per-clip F-cap extrapolation.

Inputs   the v3 day assignment (setup/splits), the season CSV
Outputs  figures/paper/testset-composition.pdf / .png
         paper/data/fig_testset_composition.json

Run:
  python figures/code/fig_testset_composition.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_REPO

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, f"{LADS_REPO}/setup/splits")

import matplotlib.pyplot as plt  # noqa: E402  (paper_style selects the Agg backend)
from matplotlib.patches import Patch  # noqa: E402

from build_v2_daysplit import load_clips  # noqa: E402
from build_daysplit import assign_days_v3  # noqa: E402
from paper_style import COL_WIDTH_IN, CSV_PATH, DATA_DIR, save  # noqa: E402  (paths + print-scale check only)

plt.rcdefaults()                       # matplotlib defaults for text and style (2026-10-12); both palettes stay
plt.rcParams["pdf.fonttype"] = 42

STEM = "testset-composition"
NUMBERS_OUT = Path(DATA_DIR) / "fig_testset_composition.json"

# WHOSE count: green = the CVe track, purple = the expert ADFG track, pale purple = ADFG inferred.
# Deliberately not the cool-to-warm ramp below, so no one reads a provenance wedge as a density one.
KINDS = [("annotated", "CVe, exact", "#2ca02c"),
         ("expert", "ADFG, exact", "#6a3d9a"),
         ("extrapolated", "ADFG, extrapolated", "#c3aed6")]
KIND_ORDER = [k for k, _, _ in KINDS]
KIND_COLOR = {k: c for k, _, c in KINDS}

# HOW MANY FISH: the trainset-counts buckets and ramp, cool to warm, so the two figures compare.
BUCKETS = [(0, 0, "0"), (1, 5, "1–5"), (6, 25, "6–25"), (26, 100, "26–100"),
           (101, 10 ** 9, "100+")]
BUCKET_ORDER = [lab for _, _, lab in BUCKETS]
BUCKET_COLOR = dict(zip(BUCKET_ORDER,
                        ["#2c7bb6", "#abd9e9", "#ffffbf", "#fdae61", "#d7191c"]))


def _ink(hex_color: str) -> str:
    """Black or white label, whichever has more contrast on this wedge."""
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    return "black" if (0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]) > 0.32 else "white"


def extrapolated() -> dict:
    csv.field_size_limit(10 ** 8)
    out = {}
    with open(CSV_PATH) as fh:
        for r in csv.DictReader(fh):
            vf = (r.get("video_file") or "").strip()
            if not vf:
                continue

            def f(k):
                try:
                    return float((r.get(k) or 0) or 0)
                except ValueError:
                    return 0.0
            out[vf] = (f("extrapolated_expert_upstream_count_per_clip")
                       + f("extrapolated_expert_downstream_count_per_clip"))
    return out


def kind_of(c: dict) -> str:
    if c["has_cve"]:
        return "annotated"
    if c["tier"] in ("band", "lower_bound"):
        return "extrapolated"
    return "expert"


def bucket_of(n: float) -> str:
    for lo, hi, lab in BUCKETS:
        if lo <= n <= hi:
            return lab
    return BUCKET_ORDER[-1]


def label_of(c: dict, ex: dict) -> float:
    return (c["cve_up"] + c["cve_dn"]) if c["has_cve"] else ex.get(c["video_file"], 0.0)


def tally(sub, ex, keyfn, order) -> dict:
    clips = {k: 0 for k in order}
    fish = {k: 0.0 for k in order}
    for c in sub:
        lab = label_of(c, ex)
        k = keyfn(c, lab)
        clips[k] += 1
        fish[k] += lab
    return dict(clips=[clips[k] for k in order], fish=[round(fish[k]) for k in order])


def collect() -> dict:
    ex = extrapolated()
    clips = load_clips()
    assign = assign_days_v3(clips)
    test = [c for c in clips if assign.get(c["date"]) == "test" and c["tier"] != "excluded"]
    small = [c for c in test if c["has_cve"]]
    floor = [c for c in test if not c["has_cve"] and c["tier"] == "lower_bound"]

    def tot(sub):
        return round(sum(label_of(c, ex) for c in sub))

    return {
        "n_test_days": len({c["date"] for c in test}),
        "small": dict(n_clips=len(small), n_fish=tot(small),
                      kind=tally(small, ex, lambda c, _: kind_of(c), KIND_ORDER),
                      bucket=tally(small, ex, lambda _, lab: bucket_of(lab), BUCKET_ORDER)),
        "large": dict(n_clips=len(test), n_fish=tot(test),
                      kind=tally(test, ex, lambda c, _: kind_of(c), KIND_ORDER),
                      bucket=tally(test, ex, lambda _, lab: bucket_of(lab), BUCKET_ORDER),
                      floor_only=dict(note="inside the ADFG, extrapolated wedge: a floor with no "
                                           "ceiling, so no symmetric error can be scored against it",
                                      n_clips=len(floor), n_fish=tot(floor))),
    }


def draw_pie(ax, values, order, colors, title):
    v = np.array(values, dtype=float)
    keep = v > 0
    share = 100 * v / v.sum()
    ks = [k for k, m in zip(order, keep) if m]
    wedges, _ = ax.pie(v[keep], colors=[colors[k] for k in ks], startangle=90, counterclock=False,
                       wedgeprops=dict(linewidth=0.6, edgecolor="white"))
    last_out = None
    for w, k, s in zip(wedges, ks, share[keep]):
        if s < 1.2:
            continue
        deg = (w.theta1 + w.theta2) / 2
        ang = np.deg2rad(deg)
        inside = s >= 8
        if inside:
            r = 0.6
        else:
            # two slivers side by side put their labels on top of each other; step the second out
            r = 1.3 if (last_out is not None and abs(deg - last_out) < 22) else 1.14
            last_out = deg
        ax.text(r * np.cos(ang), r * np.sin(ang), f"{s:.0f}%", ha="center", va="center",
                color=_ink(colors[k]) if inside else "black")
    # Outside labels sit past the wedge edge, so the axes need room or they collide with the title.
    # Every pie gets the same limits, so the pies stay the same size and can be compared.
    ax.set_xlim(-1.42, 1.42)
    ax.set_ylim(-1.42, 1.42)
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> int:
    d = collect()
    sm, L = d["small"], d["large"]
    # Since 2026-10-12 the figure shows the SMALL test set only (the paper does not yet discuss the large one):
    # its 597 clips by count bucket, by clips and by fish, in trainset-counts' buckets and ramp. The large set's
    # provenance and bucket tallies are still computed and written to the JSON.
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(COL_WIDTH_IN, 2.55), layout="constrained")
    draw_pie(ax_a, sm["bucket"]["clips"], BUCKET_ORDER, BUCKET_COLOR, f"(a) {sm['n_clips']:,} clips")
    draw_pie(ax_b, sm["bucket"]["fish"], BUCKET_ORDER, BUCKET_COLOR, f"(b) {sm['n_fish']:,} fish")
    fig.legend(handles=[Patch(facecolor=BUCKET_COLOR[k], edgecolor="white", linewidth=0.6, label=k)
                        for k in BUCKET_ORDER],
               loc="outside lower center", ncol=3, title="fish in the clip")

    scale = save(fig, STEM, COL_WIDTH_IN)
    plt.close(fig)
    d["print_scale"] = round(float(scale), 3)
    NUMBERS_OUT.write_text(json.dumps(d, indent=2))
    print(f"wrote {NUMBERS_OUT}\n{d['n_test_days']} test days")
    for name, s in (("small", sm), ("large", L)):
        print(f"{name} test set: {s['n_clips']:,} clips, {s['n_fish']:,} fish")
        for order, key in ((KIND_ORDER, "kind"), (BUCKET_ORDER, "bucket")):
            if key not in s:
                continue
            for k, c, f in zip(order, s[key]["clips"], s[key]["fish"]):
                if not c:
                    continue
                print(f"   {key:<7} {k:<16} {c:>6,} clips ({100 * c / s['n_clips']:5.1f}%)   "
                      f"{f:>8,} fish ({100 * f / s['n_fish']:5.1f}%)")
    fo = L["floor_only"]
    print(f"   floor-only inside the extrapolated wedge: {fo['n_clips']} clips, {fo['n_fish']:,} fish")
    return 0


if __name__ == "__main__":
    sys.exit(main())
