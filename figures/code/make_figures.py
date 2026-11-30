"""Build every v3 results figure and publish the PDFs to the paper repository.

The result figures, in the order the results discussion uses them:

  1  arm_overview   every arm on nMNE / nMANE / nMAE, grouped by supervision form and coloured
                       by training set. The headline.
  2  per_camera     the same arms per camera, where nMNE is well posed.
  3  per_density    the same arms per true-fish band, with the conditioning of each band's
                       nMNE denominator drawn underneath.
  4  camera_day     each camera resolved to the recording day, arms pooled by training set.
  5  ladder         clip -> day -> week -> month -> season.
  6  2018_to_2021_season
                       the CFC26 (2018) supervision ladder -- the counter, then 1 / 5 / 10 / all
                       boxes -- scored at home and on the 2021 LADS test bucket.

Each script is runnable on its own; this driver exists so that one command regenerates the set
after new seeds land and so that the paper repository never holds a figure built from a different
snapshot of the runs than its neighbours.

Every script is run in a SUBPROCESS rather than imported and called. They share module state
through arms and matplotlib's global figure registry, and a single interpreter would let one
figure's rcParams or leftover axes reach the next; a crash in one would also take the rest of the
set down. The cost is one process start each, which is nothing against reading the prediction
CSVs.

Publishing is a copy of the PDF only. The PNGs are for looking at during a session, the CSVs under
paper/data/ are the numbers behind each panel, and neither belongs in the paper tree.

Each figure names, under its panels, the arms the cluster still owes, so this driver first
refreshes the queue snapshot the figures read (scripts/hpc_experiments/v3_inflight_snapshot.sh).
A figure that says "3 queued" on a job that finished yesterday is worse than one that says
nothing, and the note prints the time the queue was read. The refresh is best-effort: if the
cluster cannot be reached the set still builds, from the snapshot already on disk.

Run:
  python figures/code/make_figures.py
  ... --no-publish     build into figures/paper/ but do not touch the paper repository
  ... --no-refresh-queue   skip the cluster query and use the snapshot as it stands
  ... ladder        build (and publish) only the named figures
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_CONDA_ENVS, LADS_PAPER, LADS_REPO

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_style import FIGURES_DIR  # noqa: E402

HERE = Path(__file__).resolve().parent
PAPER_FIGURES = Path(f"{LADS_PAPER}/figures")
PYTHON = f"{LADS_CONDA_ENVS}/lads_env/bin/python"   # the env with torch/scipy/cv2
SNAPSHOT = Path(f"{LADS_REPO}/scripts/hpc_experiments/v3_inflight_snapshot.sh")

FIGURES = [
    ("arm_overview", "fig_arm_overview.py", "every arm on the three metrics, grouped"),
    ("arm_subset", "fig_arm_subset.py", "the 574 / mass-sampling / frame / spt subset"),
    ("per_camera", "fig_per_camera.py", "per camera, where nMNE is well posed"),
    ("per_density", "fig_per_density.py", "per true-fish band, with the conditioning"),
    ("camera_day", "fig_camera_day.py", "each camera by recording day"),
    ("ladder", "fig_ladder.py", "clip to season"),
    ("2018_to_2021_season", "fig_2018_to_2021_season.py",
     "the 2018 supervision ladder, scored at home and on 2021"),
    ("cross_season", "fig_cross_season.py --paper",
     "the counter trained on each season, tested on both"),
    ("season_combined", "fig_season_combined.py", "the box ladder over the cross-season counter, 2 x 3"),
    ("label_budget_pair", "fig_label_budget.py --pair --stem label_budget_pair --no-cfc26",
     "supplement: training labels vs nMAE | nMNE | nMANE, three panels, LADS rungs only, log x / linear y"),
    ("label_budget", "fig_label_budget.py",
     "training labels vs upstream nMAE: 574 CVe -> 8,057 -> 10,568 LADS clips, and CFC26-Kenai's 951"),
    ("interval_direction", "fig_interval_direction.py",
     "interval vs count loss on ADFG-574 and ADFG-11k: (predicted - true) fish per density bin by direction (supplement)"),
    ("per_frame_sup", "fig_per_frame_sup.py",
     "per-frame click loss on CVe-574 / ADFG-574: (predicted - true) fish per density bin by direction (supplement)"),
    ("spt_sup", "fig_spt_sup.py",
     "count+xyt (spt-sup) vs count loss on CVe-574 / ADFG-574 / ADFG-11k: (predicted - true) fish per density bin by direction (supplement)"),
    ("nmne_by_supervision", "fig_nmne_by_supervision.py --paper",
     "three single-column plots (_cve574 / _adfg574 / _adfg11k) + one full-width _all: nMNE for count+interval, count, count+click"),
    ("calibration_budget", "fig_calibration_budget.py --paper",
     "supplement: CVe clips the TailFill pi(lambda) was fitted on vs nMNE / nMAE on the 76 cap-hit CVe test clips: mean + interval arms"),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("only", nargs="*", help="figure stems to build (default: all six)")
    ap.add_argument("--no-publish", action="store_true",
                    help="build only; leave the paper repository alone")
    ap.add_argument("--no-refresh-queue", action="store_true",
                    help="do not ask the cluster what is still queued or running")
    args = ap.parse_args()

    if not args.no_refresh_queue:
        print(f"=== refreshing the queue snapshot ({SNAPSHOT.name})")
        r = subprocess.run(["bash", str(SNAPSHOT)])
        if r.returncode:
            print("!! could not reach the cluster; building from the snapshot on disk")

    todo = [f for f in FIGURES if not args.only or f[0] in args.only]
    unknown = set(args.only) - {f[0] for f in FIGURES}
    if unknown:
        ap.error(f"unknown figure(s): {sorted(unknown)}; known: {[f[0] for f in FIGURES]}")

    built, failed = [], []
    for stem, script, what in todo:
        print(f"\n=== {stem} — {what}")
        exe, *extra = script.split()
        r = subprocess.run([PYTHON, str(HERE / exe), *extra], cwd=HERE)
        (built if r.returncode == 0 else failed).append(stem)
        if r.returncode:
            print(f"!! {script} exited {r.returncode}")

    published = []
    if not args.no_publish and built:
        if not PAPER_FIGURES.is_dir():
            print(f"\n!! {PAPER_FIGURES} is not a directory; nothing published")
        else:
            for stem in built:
                # a script that writes several PDFs names them <stem>_<suffix>.pdf (nmne_by_supervision)
                srcs = [Path(FIGURES_DIR) / f"{stem}.pdf"]
                if not srcs[0].is_file():
                    srcs = sorted(Path(FIGURES_DIR).glob(f"{stem}_*.pdf"))
                if not srcs:
                    print(f"!! {FIGURES_DIR}/{stem}.pdf missing after a clean build; not published")
                    continue
                for src in srcs:
                    shutil.copy2(src, PAPER_FIGURES / src.name)
                    published.append(src.stem)

    print(f"\nbuilt {len(built)}/{len(todo)} into {FIGURES_DIR}")
    if failed:
        print(f"FAILED: {failed}")
    if published:
        print(f"published {len(published)} PDF(s) to {PAPER_FIGURES}:")
        for stem in published:
            print(f"  \\includegraphics[width=\\linewidth]{{figures/{stem}.pdf}}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
