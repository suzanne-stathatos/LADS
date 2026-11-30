"""Build the fish-per-minute reference the density-matched sampler trains against.

QUESTION (sec/6_results.tex, cross-season paragraph): is the CFC26-vs-LADS gap a matter of the
DENSITY each counter trains on, rather than of the season? CFC26 clips are ~22-30 s snippets cut
around fish (median 8.1 fish/min on its test set), LADS clips are whole 10-minute files (median
0.1 fish/min). Density-matched sampling trains the ADFG-11k counter (adfg11k_count_ttf's recipe) on the SAME 10,568 LADS
clips, but draws them so that the fish-per-minute histogram of the training STREAM equals that of
CFC26 Kenai's training clips. If the LADS counter then behaves like the CFC26 one -- undercounts
its own dense test clips and transfers to 2018 with a smaller gap -- density is the explanation.

WHAT THIS SCRIPT WRITES
  data/splits/cfc26kenai_density_ref.json     the reference the trainer reads
                                              (--sample-weight density_match --sample-weight-ref)
      edges_fish_per_min   fixed bin edges in fish per minute; the last bin is open to the right
      p_ref                share of CFC26 Kenai TRAIN clips (cfc26kenai_id.json) per bin
      lads_clip_seconds    600: every LADS clip is a 10-minute ARIS file, so a LADS clip's rate is
                           its training-label total / 10 (the same convention as the test-time
                           density-matched row of tab:cfc26_matched, eval_count_range_matched.py)
  results/analysis/cfc26_density_match/bins.csv   per-bin shares: CFC26 train / val / test, LADS
                                              train uniform, LADS train under the sampler, n_lads
  results/analysis/cfc26_density_match/summary.json   quantiles, ESS, coverage
  results/analysis/cfc26_density_match/density_hist.png

HOW A CFC26 CLIP'S RATE IS MEASURED. Count = midline crossings in $CFC26_DATA/
crossings_all.csv (kenai rows; the label the CFC26 counter trains on). Duration = kymograph width
(frames) / frame rate -- the rate from the crossings CSV, or the ARIS sidecar for a clip with no
crossing row (zero-fish clips). Same recipe as fig_cfc26_kymograph_gallery / eval_count_range_matched.

HOW A LADS CLIP'S RATE IS MEASURED. Its TRAINING label under the ADFG-11k recipe (--label-source
cve_else_fcap): the CVe count where the clip has one, the F-cap extrapolated per-clip count
otherwise (Kenai_2021_Full_Season.csv extrapolated_expert_{up,down}stream_count_per_clip). That is
exactly what train_density_counter._true_counts returns, so the shares printed here are the ones
the trainer prints at startup.

HOW THE SAMPLER USES IT. Each LADS train clip falls in one bin; its draw probability is
p_ref[bin] / n_lads[bin]. One epoch is still len(train) = 10,568 draws, with replacement, from a
generator seeded by --seed; a bin CFC26 occupies but LADS does not gets no draws and the covered
share is reported. Loss, labels, val and test are the adfg11k_count_ttf ones.

Run:
  python setup/splits/build_cfc26_density_ref.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import CFC26_DATA, LADS_DATA, LADS_REPO

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

LAD = Path(f"{LADS_REPO}")
CFC26 = Path(f"{CFC26_DATA}")
KYMO = CFC26 / "kymographs_lad_layout"
META = CFC26 / "metadata_jsons"
CROSSINGS = CFC26 / "crossings_all.csv"
CFC26_SPLIT = LAD / "data/splits/cfc26kenai_id.json"
V3_SPLIT = LAD / "data/splits/tier_full.json"
KENAI_CSV = Path(f"{LADS_DATA}/annotations/Kenai_2021_Full_Season.csv")
OUT_REF = LAD / "data/splits/cfc26kenai_density_ref.json"
OUT_DIR = LAD / "results/analysis/cfc26_density_match"

LADS_CLIP_S = 600.0
# fish per minute; the last bin is open. In 10-minute LADS clips the edges are 0-4 / 5-9 / 10-19 /
# 20-29 / 30-49 / 50-79 / 80-119 / 120-199 / 200+ fish.
EDGES = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0]
CAM_TO_GROUP = {"Channel": "kenai-channel", "LeftFar": "kenai-leftbank", "LeftNear": "kenai-leftbank",
                "RightFar": "kenai-rightbank", "RightNear": "kenai-rightbank"}
STEM_RE = re.compile(
    r"^(?P<date>\d{4}-\d{2}-\d{2})-JD\d+_(?P<cam>Channel|LeftFar|LeftNear|RightFar|RightNear)"
    r"_Stratum(?P<stratum>\d)_Set\d+_(?P<src>(?:CH|LO|LN|RO|RN)_\d{4}-\d{2}-\d{2}_\d{6})"
    r"_(?P<f0>\d+)_(?P<f1>\d+)$")


def bin_of(rate: np.ndarray) -> np.ndarray:
    return np.clip(np.digitize(rate, EDGES) - 1, 0, len(EDGES) - 1)


def shares(rate: np.ndarray) -> np.ndarray:
    return np.bincount(bin_of(rate), minlength=len(EDGES)) / len(rate)


def cfc26_rates() -> dict[str, pd.DataFrame]:
    cross: dict[str, int] = defaultdict(int)
    fps: dict[str, float] = {}
    for r in csv.DictReader(CROSSINGS.open()):
        if not r["camera_cfc26"].startswith("kenai"):
            continue
        cross[r["stem"]] += 1
        fps[r["stem"]] = float(r["framerate"])
    sp = json.loads(CFC26_SPLIT.read_text())
    out = {}
    for bucket in ("train", "val", "test"):
        rows = []
        for e in sp[bucket]:
            stem = e["video_file"].rsplit(".", 1)[0]
            m = STEM_RE.match(stem)
            assert m, stem
            cam = m.group("cam")
            p = KYMO / cam / f"{stem}_xt.png"
            if not p.is_file():
                rows.append(dict(stem=stem, camera=cam, count=np.nan, dur_s=np.nan, rate=np.nan))
                continue
            f = fps.get(stem)
            if f is None:   # no crossing row: zero fish, frame rate from the ARIS sidecar
                side = META / f"{CAM_TO_GROUP[cam]}-stratum{m.group('stratum')}" / f"{m.group('src')}.json"
                f = float(json.loads(side.read_text())["framerate"])
            dur = Image.open(p).size[0] / f
            n = cross.get(stem, 0)
            rows.append(dict(stem=stem, camera=cam, count=n, dur_s=dur, rate=n / (dur / 60.0)))
        d = pd.DataFrame(rows)
        n_miss = int(d.rate.isna().sum())
        if n_miss:
            print(f"  CFC26 {bucket}: {n_miss} clips without a kymograph on disk are left out")
        out[bucket] = d.dropna(subset=["rate"]).reset_index(drop=True)
    return out


def lads_train_rates() -> pd.DataFrame:
    """The ADFG-11k training label per clip, as the trainer sees it under cve_else_fcap."""
    tr = pd.DataFrame(json.loads(V3_SPLIT.read_text())["train"])
    tr["stem"] = tr.video_file.str.replace(".aris", "", regex=False)
    csvd = pd.read_csv(KENAI_CSV, low_memory=False,
                       usecols=["video_file", "extrapolated_expert_upstream_count_per_clip",
                                "extrapolated_expert_downstream_count_per_clip"])
    csvd["stem"] = csvd.video_file.str.replace(".aris", "", regex=False)
    tr = tr.merge(csvd.drop(columns="video_file"), on="stem", how="left")
    ex_up = tr.extrapolated_expert_upstream_count_per_clip.fillna(0).clip(lower=0)
    ex_dn = tr.extrapolated_expert_downstream_count_per_clip.fillna(0).clip(lower=0)
    cve = tr.cve_up.clip(lower=0) + tr.cve_dn.clip(lower=0)
    tr["label_total"] = np.where(tr.has_cve, cve, (ex_up + ex_dn).astype(int))
    tr["rate"] = tr.label_total / (LADS_CLIP_S / 60.0)
    return tr


def q(x) -> dict:
    x = np.asarray(x, float)
    return {"n": int(len(x)), "min": float(x.min()), "p10": float(np.percentile(x, 10)),
            "p25": float(np.percentile(x, 25)), "median": float(np.median(x)),
            "p75": float(np.percentile(x, 75)), "p90": float(np.percentile(x, 90)),
            "max": float(x.max()), "zero_frac": float((x == 0).mean())}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfc = cfc26_rates()
    lads = lads_train_rates()
    p_ref = shares(cfc["train"].rate.to_numpy())
    b = bin_of(lads.rate.to_numpy())
    n_b = np.bincount(b, minlength=len(EDGES)).astype(float)
    w = np.where(n_b[b] > 0, p_ref[b] / np.maximum(n_b[b], 1), 0.0)
    w /= w.sum()
    covered = float(p_ref[n_b > 0].sum())
    sampler_share = np.where(n_b > 0, p_ref, 0.0) / covered

    labels = [f"[{EDGES[k]:g}, {EDGES[k + 1]:g})" if k + 1 < len(EDGES) else f"[{EDGES[k]:g}, inf)"
              for k in range(len(EDGES))]
    bins = pd.DataFrame({
        "fish_per_min": labels,
        "cfc26_train": p_ref, "cfc26_val": shares(cfc["val"].rate.to_numpy()),
        "cfc26_test": shares(cfc["test"].rate.to_numpy()),
        "lads_train_uniform": n_b / n_b.sum(), "lads_train_sampler": sampler_share,
        "n_lads": n_b.astype(int),
        "draw_weight_per_lads_clip": np.where(n_b > 0, p_ref / np.maximum(n_b, 1) / covered, 0.0),
    })
    # fish mass share per bin: what fraction of the label fish the counter sees comes from each bin
    mass_u = np.bincount(b, weights=lads.label_total, minlength=len(EDGES))
    bins["lads_fish_share_uniform"] = mass_u / mass_u.sum()
    mass_s = np.bincount(b, weights=lads.label_total * w * len(w), minlength=len(EDGES))
    bins["lads_fish_share_sampler"] = mass_s / max(mass_s.sum(), 1e-9)
    bins.to_csv(OUT_DIR / "bins.csv", index=False)

    tiers = lads.tier.to_numpy()
    tier_tab = pd.DataFrame({
        "tier": sorted(set(tiers)),
        "n": [int((tiers == t).sum()) for t in sorted(set(tiers))],
        "draw_share_uniform": [float((tiers == t).mean()) for t in sorted(set(tiers))],
        "draw_share_sampler": [float(w[tiers == t].sum()) for t in sorted(set(tiers))],
    })
    tier_tab.to_csv(OUT_DIR / "tiers.csv", index=False)

    ref = {
        "reference": "CFC26 Kenai train clips (data/splits/cfc26kenai_id.json train bucket)",
        "built_by": "setup/splits/build_cfc26_density_ref.py",
        "edges_fish_per_min": EDGES, "last_bin_open": True,
        "p_ref": [float(x) for x in p_ref], "n_ref": [int(x) for x in np.bincount(bin_of(cfc["train"].rate.to_numpy()), minlength=len(EDGES))],
        "lads_clip_seconds": LADS_CLIP_S,
        "cfc26_rate_source": "midline crossings per clip / (kymograph width / frame rate)",
        "lads_rate_source": "training label (CVe where present, else F-cap extrapolated per-clip count) / 10 min",
        "n_cfc26_train_clips": int(len(cfc["train"])),
    }
    OUT_REF.write_text(json.dumps(ref, indent=2))

    summary = {
        "cfc26_train_rate": q(cfc["train"].rate), "cfc26_val_rate": q(cfc["val"].rate),
        "cfc26_test_rate": q(cfc["test"].rate), "cfc26_train_dur_s": q(cfc["train"].dur_s),
        "cfc26_test_dur_s": q(cfc["test"].dur_s),
        "lads_train_rate_uniform": q(lads.rate),
        "lads_train_rate_sampler_mean": float((w * lads.rate).sum()),
        "lads_train_rate_sampler_median": float(np.interp(0.5, np.cumsum(w[np.argsort(lads.rate)]), np.sort(lads.rate))),
        "ess": float(1.0 / (w ** 2).sum()), "clips_with_positive_weight": int((w > 0).sum()),
        "reference_share_covered": covered,
        "expected_label_fish_per_draw": {"uniform": float(lads.label_total.mean()),
                                         "sampler": float((w * lads.label_total).sum())},
        "epoch_draws": int(len(lads)),
        "expected_distinct_clips_per_epoch": float((1 - (1 - w) ** len(lads)).sum()),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 3.2), layout="constrained")
    x = np.arange(len(EDGES)); wd = 0.2
    for i, (col, lab) in enumerate([("cfc26_train", "CFC26 Kenai train (reference)"), ("cfc26_test", "CFC26 Kenai test"),
                                    ("lads_train_uniform", "LADS train, uniform epoch"), ("lads_train_sampler", "LADS train, density-matched sampler")]):
        ax.bar(x + (i - 1.5) * wd, bins[col], wd, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_xlabel("fish per minute (training label / clip length)"); ax.set_ylabel("share of clips (or of draws)")
    ax.set_title(f"Density-matched sampling: ESS {summary['ess']:.0f} of {len(lads)} LADS clips, "
                 f"{summary['clips_with_positive_weight']} with w>0", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    fig.savefig(OUT_DIR / "density_hist.png", dpi=150)

    pd.set_option("display.width", 200)
    print(bins.round(4).to_string(index=False)); print(); print(tier_tab.round(4).to_string(index=False)); print()
    print(json.dumps(summary, indent=1))
    print(f"wrote {OUT_REF} and {OUT_DIR}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
