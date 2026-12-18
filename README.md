# LADS code release

Code to reproduce the experiments, tables and figures of the LADS paper: counting fish in a full
season of sonar video from clip-level labels.

**Project website: <https://suzanne-stathatos.github.io/LADS/>**

- [Setup](#setup)
- [Where the experiments are](#where-the-experiments-are)
- [Running an experiment](#running-an-experiment)
- [Figures and tables](#figures-and-tables)
- [Rebuilding splits, kymographs and frames](#rebuilding-splits-kymographs-and-frames)
- [What ships with the repository, and what does not](#what-ships-with-the-repository-and-what-does-not)
- [Citation](#citation)
- [License](#license)

## Setup

Run every command from the repository root.

**1. Point the code at your data.** Every machine-specific location is one environment variable.
`paths.py` (Python) and `envs.sh` (shell launchers) read the same names and list every one with its
default. The two you must set (in your shell, or in `envs.local.sh`, see step 5):

```bash
export LADS_DATA=/path/to/LADS       # annotations/, kymographs/, aris_jsons/, mp4/, splits/, adfg_marks/
export CFC26_DATA=/path/to/CFC26     # 2018-season dataset; cross-season and box experiments only
```

The launchers source `envs.sh` themselves. Before running a Python script by hand, run
`source envs.sh` so that it sees the same values.

**2. Create the Python environment and install the dependencies.**

```bash
conda create -n lads_env python=3.11 && conda activate lads_env
pip install -r requirements.txt      # then install PyTorch for your CUDA version
```

The launchers call environments by name under `$LADS_CONDA_ENVS` (default `~/miniconda3/envs`):

| Environment | Used by |
|---|---|
| `lads_env` | training the counter locally, split builders, every figure and table script |
| `fisheye-conda` | the detect-track-count box pipeline (YOLOv5 + tracker), step 4 |
| `sam3` | the SAM 3 baseline in `baselines/sam3_lora/` |
| `vid2count` | on the Slurm cluster, activated by `scripts/hpc_experiments/train_density_counter_long.sbatch` |

**3. Fetch the dataset and link it into the checkout.**

```bash
setup/download_data.sh                  # CVe-574 training set: labels and xt/yt images (about 6 GB)
setup/download_data.sh --set adfg11k    # ADFG-11k training set (about 40 GB)
setup/download_data.sh --set all        # every clip and modality, videos included (about 3.0 TB)
setup/download_data.sh --link-only      # if the dataset is already unpacked at $LADS_DATA
```

The script downloads from the dataset record into `$LADS_DATA`, checks the md5 of every file and
unpacks it. The record names its folders `raw-mp4s/`, `posterior-mp4s/`, `xt-images/`, `yt-images/`
and `sonar_headers/`. The code reads them as `mp4/`, `bayes_mp4/`, `kymographs/` and `aris_jsons/`,
so the script adds those names as links inside `$LADS_DATA`. It then links `data/splits` and
`results/kenai_samples` (the ADFG review mark files) to the dataset. Until the record id is filled
in (`LADS_RECORD` in the script), place the dataset at `$LADS_DATA` and use `--link-only`.

**4. Install `fisheye` (box pipeline only).**

```bash
conda activate fisheye-conda && setup/install_fisheye.sh
```

This installs the copy vendored in `third_party/fisheye` (MIT, see its `NOTICE.md`). Only the box
pipeline in `baselines/box_pipeline/` and some experiment launchers need it; training the counter
and drawing the figures do not.

**5. Cluster settings (HPC launchers only).** The counter launchers submit to a Slurm cluster over
ssh. Put your values in `envs.local.sh` next to `envs.sh` (it is read first and is not tracked by git):

```bash
export LADS_HPC_USER=you
export LADS_HPC_HOST=you@login.cluster.edu
export LADS_HPC_ROOT=/path/to/your/project/dir      # code, data and logs go under $LADS_HPC_ROOT/kenai/
export LADS_HPC_HOME=/home/you
export LADS_HPC_SCRATCH=/path/to/scratch
```

On the cluster the release uses `kenai/lads_release/` (code, splits, runs), `kenai/lads_release_data/`
(annotations, ARIS headers, ADFG marks), `kenai/processed/kymographs/` and `kenai/slurm/logs/`, and a
conda environment named `vid2count`. Every submit copies the code, splits and data it needs, so there
is nothing to install by hand; `SYNC_ONLY=1 scripts/hpc_experiments/submit_train.sh data/splits/tier_full.json -`
copies the code, splits and annotations without submitting a job.

Other external code is not vendored: YOLOv5 and the upstream repositories of the CountVid, CountGD,
SAM 3 and Qwen-VL baselines. Each `baselines/*/` folder has a setup script or launcher naming what it
expects.

## Where the experiments are

Every experiment of the paper is one launcher in `experiments/`, named after what the paper calls it.
The header of each launcher lists its runs and its usage line. Training sets are named as in the
paper: CVe-574 (574 clips, CVe counts), ADFG-574 (the same clips, ADFG labels) and ADFG-11k (10,568
clips, ADFG labels). Figure and table numbers are those of the paper and its supplement.

### CrossCount: supervision and F-cap labels

| In the paper | Launcher |
|---|---|
| Count loss on CVe-574, ADFG-574 and ADFG-11k: the "count" bars of Fig. 5 and the CrossCount points of Fig. 4 | `crosscount_count.sh` |
| Count + time loss: "count+time" in Fig. 5 | `crosscount_count_time.sh` |
| Count + $xyt$ loss: "count+$xyt$" in Fig. 5 | `crosscount_count_xyt.sh` |
| Count + interval loss: "count+interval" in Fig. 5 | `crosscount_count_interval.sh` |
| The other F-cap labels in the table of every counter (Supp. Tab. 6, "All results"): $T/t_F$ count, count up to $t_F$, later large fish as a floor, linear over log error | the first three launchers with `--variants` |
| The four ways of labelling F-cap clips, and every interval band (Supp. Tab. 3, "F-cap estimates: comparing four approaches") | `crosscount_count_interval.sh --variants`; the two no-interval rows are in `crosscount_count.sh --variants` |

### Supplement ablations

| In the paper | Launcher |
|---|---|
| Mass sampling (Supp. Tab. 10, "Sampling during training") | `mass_sampling.sh` |
| Backbone and fusion ablation (Supp. Tab. 9 and Fig. 34, "Does the architecture change the conclusions?") | `backbone_fusion_ablation.sh` |
| Label budget: CVe-574, + non-F-cap ADFG clips, ADFG-11k (Supp. Fig. 38 and Tab. 12, "Training labels vs. upstream error") | `label_budget.sh` |
| Calibration budget (Supp. Fig. 39, "How many CVe clips are needed to calibrate TailFill?") | `calibration_budget_build_splits.sh`, then `calibration_budget.sh` |
| Density-matched sampling (Supp. Fig. 37, "Matching CFC26's density in training") | `density_matched_sampling.sh` |

### Cross-season transfer and box budgets

| In the paper | Launcher |
|---|---|
| 2021 → 2018: LADS-trained counters on the CFC26 Kenai test set (Supp. Fig. 35, "Cross-season transfer in detail") | `cross_season_2021_to_2018.sh` |
| The detector trained on all CFC26 Kenai boxes (the "all" point of Supp. Fig. 36) | `cfc26_all_boxes_detector.sh` |
| YOLOv5 + ByteTrack on the LADS test set (Fig. 4; 2018 → 2021 with all boxes) | `box_pipeline_on_lads.sh` |
| Box budgets of 1, 5, 10, 20, 50 and 100 boxes per track, tested on 2018 (Supp. Fig. 36, S-ID) | `box_budget.sh` |
| The same box budgets tested on the LADS test set (Supp. Fig. 36, S-OOD) | `box_budget_on_lads.sh` |

The counter trained on CFC26 Kenai (the 2018 row of Supp. Fig. 35 and the reference line of Supp.
Fig. 36) has no launcher here. Its predictions on the LADS test set ship as
`results/training_runs/cfc26kenai_count_seed*_on_v3test/`.

### Existing counters (Fig. 4, Supp. Tab. 7)

| In the paper | Code |
|---|---|
| YOLOv5 + ByteTrack | `baselines/box_pipeline/`, called by the box launchers above |
| CountGD + ByteTrack, CountVid | `baselines/countvid/` |
| SAM 3 + ByteTrack | `baselines/sam3_lora/` |
| Foreground posterior + ByteTrack | `baselines/blob_track/` |
| Qwen3-VL-8B | `baselines/vlm/` |
| Echogram counter | `baselines/vanbrunt_echogram/` |
| CSRNet density map on $xt$ images | `baselines/density_xt/` |
| CountGD on $xt$ images | `baselines/countgd_xt/` |

`baselines/vanbrunt_echogram/` trains the two-channel echogram rows of Supp. Tab. 6. TaRDIS and the
echogram rows of Fig. 4 were run with our collaborators' code, which is not part of this repository.

### Shared pieces

`_submit_counter.sh` submits every CrossCount run; its header lists each run id next to the paper's
name for it, and marks the runs that use `--prior-init`. `_box_budget_core.sh` and
`_box_pipeline_on_lads.sh` are the pipelines behind the box launchers. `_watch_runs.sh` follows
submitted jobs, and `calibration_budget_pull.sh` pulls finished calibration-budget runs.

## Running an experiment

```bash
experiments/crosscount_count.sh                         # CVe-574, ADFG-574 and ADFG-11k, three seeds each
experiments/crosscount_count_xyt.sh --variants          # also the other F-cap labels of that loss
experiments/mass_sampling.sh --seeds 0,1 --force        # every counter launcher takes --seeds and --force
experiments/_submit_counter.sh --help                     # list every run id next to the paper's name for it
experiments/_submit_counter.sh cve574_count --prior-init  # one run by its id: CVe-574, count loss
```

The counter launchers package the code, submit one Slurm job per run and seed through
`scripts/hpc_experiments/submit_train.sh`, and record job ids under `results/hpc_logs/`;
`scripts/hpc_experiments/pull_results.sh` brings finished runs back. The box launchers and
`cross_season_2021_to_2018.sh` run on local GPUs. A counter run ends as
`results/training_runs/<run>/` holding `metrics.json` and `test_predictions_final.csv`.

The model is `models/density_counter.py`, the training loop `scripts/train_density_counter.py`
(`--help` lists every flag the launchers set), and the metrics (nMNE, nMANE, nMAE) are in
`eval_count.py`.

## Figures and tables

The run summaries behind the paper's numbers ship under `results/` and `inference_results/`, so the
result figures redraw without retraining.

The paper's figures are TikZ. Their sources are in `figures/tikz/`, one file per figure, and they
read their numbers from `figures/tikz/data/`, which ships filled in. To rebuild every figure:

```bash
cd figures/tikz && pdflatex all_figures.tex                 # every TikZ figure of the paper, one per page
```

To regenerate the numbers first:

```bash
python figures/code/tikz_export/export_<figure>.py          # one figure's data, into figures/tikz/data/
python figures/code/export_tikz_data.py                     # Fig. 2, Fig. 5 and Supp. Fig. 35
python figures/tikz/make_baselines_data.py                  # Fig. 4, from the numbers of Supp. Tab. 7
python figures/code/tab_all_results.py                      # Supp. Tab. 6, into tables/
python figures/code/fig_backbone_ablation.py                # backbone table and figure
python figures/code/make_figures.py                         # matplotlib versions of the result figures
```

`figures/code/tikz_export/` has one exporter per TikZ figure, named after the figure. Set
`LADS_PAPER` to write into a checkout of the paper instead of this repository. The dataset figures
(`fig1_*`, `fig2_*`, `fig_kymograph_gallery.py`, `fig_targets.py`, ...) need `LADS_DATA` and
`results/kenai_samples`. Intermediate tables the scripts read and write are in `paper/data/` and
`latex/*/data/`.

## Rebuilding splits, kymographs and frames

The dataset ships the splits and kymographs; this code regenerates them.

| Step | Code |
|---|---|
| Splits | `setup/splits/build_daysplit.py`, then `build_tier_cve_bands.py`, `build_ci_mle95.py`, `build_nofcap.py` |
| Kymographs (LADS) | `dataset/make_kymograph_xt.py`, `dataset/make_kymograph_yt.py`, `dataset/hpc/kymograph_variants.sbatch`, `setup/make_kymographs.py` |
| Kymographs (2018 season) | `setup/make_kymographs_cfc26_3ch.py`, `setup/make_kymographs_cfc26_raw.py` |
| Frames for the box pipeline | `setup/build_lad_frames_faithful.sh`, `setup/bs_l1_frames_lean.py`, `setup/l1_frames.py`, `setup/make_3_ch_images.py`, `setup/build_cfc26order_frames.py`, `scripts/hpc_experiments/build_lad_frames.sbatch` |
| Arrival statistics and F-cap bands | `latex/fish_stats/`, `latex/bands/` (imported by the split builders) |

## Citation

If you use this code or the LADS dataset, please cite the paper:

```bibtex
@article{lads2026arxiv,
  title   = {{LADS}: A low-{SNR} Sonar Video Counting Dataset with Weak Inverse-Sampled Labels},
  author  = {Stathatos, Suzanne and Hobley, Michael and Gaston, Henry and Young, Erik and Beery, Sara and Perona, Pietro},
  journal = {TODO once arXiv'd},
  year    = {2026}
}
```

<!-- TODO(release): fill in the authors and the arXiv number, and link the paper here: https://arxiv.org/abs/TODO -->

## License

The code in this repository is released under the [MIT License](LICENSE). The vendored copy of
`fisheye` in `third_party/fisheye` carries its own MIT license. The LADS dataset is released
separately under the Creative Commons Attribution 4.0 International
[CC BY 4.0 License](https://creativecommons.org/licenses/by/4.0/deed.en).
