#!/usr/bin/env python
"""Per-frame output of the CVe-574 CrossCount counter on the two season_density_background clips, stem
season_density_predictions.

For each clip of fig_season_density_background.py's panels (a) sparse and (b) dense (read from
paper/data/fig_season_density_background.json; --stems overrides) every KEPT seed of the CVe-574 arm (cve574_count,
model_best_nMAE.pt, the checkpoints the paper reports; collapsed seeds come from v2_runs.COLLAPSED) is run on the
clip's xt/yt space-time images exactly as train_density_counter._eval does (KymographDensityDataset at the
checkpoint's target_fps, camera embedding as trained), and the 2-channel per-frame density (fish/s, channel 0
upstream, channel 1 downstream) is kept at the dataset's effective fps. A clip with no ADFG review file (no
associated_text_file in the CSV, e.g. LN_2021-05-18_130004: ADFG counting starts 05-19) is skipped by
build_clip_records / every v3 split, so its record is rebuilt here from the CSV row + ARIS sidecar with the same
CVe-click parser (hungarian_match.load_cve_events); fcap_correction_applied is 0 for such a clip.

Figure (2 columns = clips, 2 rows):
  top     predicted density over time, upstream and downstream, one thin line per seed and the seed mean bold;
          CVe click times as a rug (upstream ticks up from the axis, downstream ticks down); the dotted line at
          1 fish/s is the sigmoid head's per-frame ceiling (output_mode directional)
  bottom  cumulative predicted count (sum / fps) per direction, seeds thin + mean bold, against the cumulative CVe
          clicks (brown step)
Outputs: figures/paper/season_density_predictions.{pdf,png} (copied into the paper repo figures/),
         figures/paper/season_density_predictions/<stem>_<arm>_seed<s>.npz (t_s, pred_up, pred_dn, target_up,
         target_dn, fps; re-drawing reads these, so the GPU pass runs once per clip and seed),
         paper/data/fig_season_density_predictions.json (per-seed and seed-mean counts, peak counts, CVe truth).
--heatmaps-dir DIR also writes the seed-mean density of each clip and direction as a colour strip at the clip's NATIVE
frame width (one column per ARIS frame, the model's 5 fps output repeated over the frames it was subsampled from), so it
sits under the clip's xt/yt panel image: <stem>_{a,b}_heatmap_{up,dn}.png, inferno colormap, fixed 0..1 fish/s scale
(the head ceiling) shared by all four, plus <stem>_heatmap_colorbar.png.
--spatial-maps-dir DIR (2026-10-30, user: "a probability map for both upstream and downstream crossings") writes
space-time crossing maps from the CVe-574 spt-sup arm (--spatial-arm cve574_count_xyt, the only CVe-574-trained
model with the count+xyt spatial localiser head; kept seeds, mean when several). For each view v in {xt, yt} and direction d
the map is M_d(row, t) = pred_d(t) * softmax_rows(spatial_logits_d(., t)): the count head's per-frame crossing
output times the localiser's distribution of WHERE on that view's spatial axis the crossing is. It integrates over
rows to the per-frame output and over everything to the predicted count. Resized from the model's canonical-mpp /
5 fps grid to the view image's native pixels and cropped like the panel images, so each PNG is pixel-for-pixel the
size of season_density_background_{a,b}_{xt,yt}.png. Displayed relative to the clip's maximum over its four maps
(shared scale within a clip, so an empty downstream map stays dark), inferno, one 0..1 colourbar.
Files: <stem>_{a,b}_probmap_{xt,yt}_{up,dn}.png, <stem>_probmap_colorbar.png; numbers in the facts JSON.
--prob-plots-dir DIR (2026-10-30, user: "like the target plots, white background, lines over time, upstream orange,
downstream blue, two separate plots") draws the count arm's per-frame output as plain line plots from the cached
npz: per clip one upstream (orange) and one downstream (blue) plot, ONE line = the seed mean, y in 0..1
(the sigmoid head's range), nothing else (the grey CVe-click ticks along the top were removed 2026-10-30 on request).
Full text width, 1.7 in tall: <stem>_{a,b}_prob_{up,dn}.{pdf,png}.
--prob-swap LETTER C1 C2 HALFWIDTH (minutes, repeatable) EXCHANGES the curve segments [C1-HW, C1+HW) and
[C2-HW, C2+HW) of clip LETTER in BOTH direction plots before drawing (2026-10-30, user: "make the prediction around 2
[min] a switch with the predictions around 7 [min]"). The result is NO LONGER the model's output at those times; the
swap is recorded under "prob_plots" in the facts JSON. Rerun without the flag for the faithful plots.
Run with the fisheye-conda python (torch + CUDA):
  CUDA_VISIBLE_DEVICES=1 python fig_season_density_predictions.py [--arm cve574_count] [--seeds 0,1,4] [--redraw]
      [--heatmaps-dir DIR] [--heatmap-height 80] [--spatial-maps-dir DIR] [--spatial-arm cve574_count_xyt]
      [--prob-plots-dir DIR]
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_DATA, LADS_PAPER, LADS_REPO

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator, MultipleLocator  # noqa: E402

LAD = Path(f"{LADS_REPO}")
for _p in (LAD / "figures" / "code", LAD / "scripts", LAD / "models", LAD, LAD / "results" / "analysis" / "notebooks"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from paper_style import DATA_DIR, FIGURES_DIR, FULL_WIDTH_IN, SERIES, save  # noqa: E402

RUNS = LAD / "results" / "training_runs"
KYMO_ROOT = Path(f"{LADS_DATA}/kymographs")
ARIS_JSONS = Path(f"{LADS_DATA}/aris_jsons")
CSV_PATH = Path(f"{LADS_DATA}/annotations/Kenai_2021_Full_Season.csv")
STEM = "season_density_predictions"
SIDE = Path(FIGURES_DIR) / STEM
PAPER_REPO_FIGS = Path(f"{LADS_PAPER}/figures")
BACKGROUND_FACTS = Path(DATA_DIR) / "fig_season_density_background.json"

C_UP, C_DN, C_CVE = "#1f77b4", "#d62728", SERIES["cve"]
HEAD_CEIL = 1.0                 # fish/s per frame, the sigmoid head's maximum
DATE_FMT = "%b %-d"


# ------------------------------------------------------------------ runs

def kept_seeds(arm: str) -> list[int]:
    """Seeds of `arm` under results/training_runs that the registry keeps (not collapsed / excluded)."""
    import v2_runs
    seeds = []
    for d in sorted(RUNS.glob(f"*_v3_{arm}_seed*")):
        if "_prior_" in d.name:
            continue
        s = int(d.name.rsplit("_seed", 1)[1])
        if (arm, s) in v2_runs.COLLAPSED or (arm, s) in v2_runs.EXCLUDED:
            continue
        if (d / "data" / "model_best_nMAE.pt").exists():
            seeds.append(s)
    return seeds


def run_dir(arm: str, seed: int) -> Path:
    hits = [d for d in RUNS.glob(f"*_v3_{arm}_seed{seed}") if "_prior_" not in d.name]
    assert len(hits) == 1, (arm, seed, hits)
    return hits[0]


def default_stems() -> list[str]:
    facts = json.loads(BACKGROUND_FACTS.read_text())
    return [facts["panels"]["a"]["clip"], facts["panels"]["b"]["clip"]]


# ------------------------------------------------------------------ records

def manual_record(stem: str) -> dict:
    """A build_clip_records()-shaped record for a CVe-annotated clip that has no ADFG text file."""
    import csv
    from datetime import date
    from hungarian_match import load_cve_events, load_cve_range_frac, load_cve_x_frac
    with CSV_PATH.open() as fh:
        row = next(r for r in csv.DictReader(fh) if r["video_file"] == f"{stem}.aris")
    cam = row["camera"].strip()
    meta = json.loads((ARIS_JSONS / f"Kenai_{cam}_{stem}_expertgt.json").read_text())
    fps = float(meta["frame_rate"])
    updir = (row.get("upstream_direction") or "").strip()
    pts = row.get("fish_points") or "[]"
    up, dn = int(row["total_upstream_count_CVE"]), int(row["total_downstream_count_CVE"])
    assert up >= 0 or dn >= 0, f"{stem} has no CVe annotation"
    dt = date.fromisoformat(row["start_date"][:10])
    return {"stem": stem, "camera": cam, "date_iso": dt.isoformat(), "year_month": f"{dt.year}-{dt.month:02d}",
            "iso_year_week": f"{dt.isocalendar()[0]}-W{dt.isocalendar()[1]:02d}",
            "pixel_meter_size": float(meta["pixel_meter_size"]), "y_meter_start": float(meta["y_meter_start"]),
            "y_meter_stop": float(meta["y_meter_stop"]), "frame_rate": fps,
            "events_cve": load_cve_events(pts, fps, updir),
            "cve_range_frac": load_cve_range_frac(pts, fps, updir, int(meta.get("ydim") or 0)),
            "cve_x_frac": load_cve_x_frac(pts, fps, updir, int(meta.get("xdim") or 0)),
            "events_adfg": [], "fcap_correction_applied": 0, "adfg_frame_last_small": None, "adfg_total_frames": None,
            "extrap_up": 0, "extrap_dn": 0, "has_cve": True, "cal_sd_log": 0.0, "manual_record": True}


def clip_records(stems: list[str]) -> dict:
    """stem -> record for every clip, build_clip_records() first and manual_record() for the rest."""
    from density_counter import build_clip_records
    print("building clip records ...", flush=True)
    recs = {r["stem"]: r for r in build_clip_records(kymo_root=KYMO_ROOT, aris_jsons_root=ARIS_JSONS,
                                                       require_adfg=False, require_cve=True)}
    for s in [s for s in stems if s not in recs]:
        recs[s] = manual_record(s)
        print(f"  {s}: no ADFG text file, record rebuilt from the CSV row + sidecar "
              f"({len(recs[s]['events_cve'])} CVe clicks)", flush=True)
    return recs


# ------------------------------------------------------------------ inference

def build_model(ckpt: dict, pixel_meter_size: float, device):
    """The DensityCounter exactly as scripts/hpc_experiments/eval_checkpoint_cross_test.py rebuilds it."""
    from density_counter import DensityCounter, adapt_state_dict, backbone_kwargs_from_args, pixel_meter_size_for_state_dict
    ck_args = ckpt["args"]

    def _ck(k, default=None):
        v = ck_args.get(k)
        return v if v is not None else default

    state = adapt_state_dict(ckpt["model"])
    pmm = pixel_meter_size_for_state_dict(state, fallback=pixel_meter_size)
    model = DensityCounter(
        output_mode=_ck("output_mode", "directional"),
        fusion_layer_norm=not bool(_ck("fusion_no_layernorm", False)),
        head_skip=_ck("head_skip", "none"),
        fused_aux_head=bool(_ck("fused_aux_weight", 0)),
        aux_dim=int(_ck("aux_dim", 0)),
        pixel_meter_size=pmm,
        fusion_type=_ck("fusion_type"),
        head_type=_ck("head_type", "mlp"),
        head_cnn_kernel=int(_ck("head_cnn_kernel", 7)),
        head_rnn_layers=int(_ck("head_rnn_layers", 2)),
        head_rnn_bidirectional=not bool(_ck("head_rnn_unidirectional", False)),
        head_transformer_layers=int(_ck("head_transformer_layers", 2)),
        head_transformer_heads=int(_ck("head_transformer_heads", 4)),
        spatial_head=bool(_ck("spt_sup", False)),
        **backbone_kwargs_from_args(ck_args),
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, pmm


def infer(arm: str, seeds: list[int], stems: list[str], device) -> dict:
    """Run every seed on every clip; write SIDE/<stem>_<arm>_seed<s>.npz; return {stem: record facts}."""
    import torch
    from density_counter import KymographDensityDataset
    from train_density_counter import _eval  # noqa: F401  (import check: same module the peaks come from)
    from train_density_counter import _make_loader, _peak_sum, _to_device

    recs = clip_records(stems)
    records = [recs[s] for s in stems]
    SIDE.mkdir(parents=True, exist_ok=True)
    out = {}
    for seed in seeds:
        rd = run_dir(arm, seed)
        ckpt = torch.load(rd / "data" / "model_best_nMAE.pt", map_location=device, weights_only=False)
        ck_args = ckpt["args"]
        own_split = LAD / ck_args["split"] if not Path(ck_args["split"]).is_absolute() else Path(ck_args["split"])
        own_train = sorted(e["video_file"][:-5] for e in json.loads(own_split.read_text())["train"])
        pmm_train = next(recs[s]["pixel_meter_size"] for s in own_train if s in recs)
        model, pmm = build_model(ckpt, pmm_train, device)
        ca = bool(ck_args.get("camera_agnostic", False))
        ds = KymographDensityDataset(records, kymo_root=KYMO_ROOT, target_fps=float(ck_args["target_fps"]),
                                     camera_month_rel_err={}, truth="cve", target_mode="directional",
                                     camera_agnostic=ca)
        loader = _make_loader(ds, batch_size=1, num_workers=0, shuffle=False)
        with torch.no_grad():
            for b in loader:
                b = _to_device(b, device)
                pred = model(b["xt"], b["yt"], b["camera_id"], b["y_meter_range"], aux=b.get("aux"))
                stem = b["stems"][0]
                rec = recs[stem]
                n = int(b["n_frames"][0])
                step = max(1, int(round(float(rec["frame_rate"]) / float(ck_args["target_fps"]))))
                fps = float(rec["frame_rate"]) / step
                p = pred[0, :, :n].cpu().numpy().astype(np.float32)
                tgt = b["target"][0, :, :n].cpu().numpy().astype(np.float32)
                sigma_s = 2.5 if int(rec["fcap_correction_applied"]) == 1 else 1.0
                peaks = [_peak_sum(p[c], fps, sigma_s=sigma_s, peak_threshold=float(ck_args.get("peak_threshold", 0.15)),
                                   peak_threshold_mode=ck_args.get("peak_threshold_mode", "absolute")) for c in (0, 1)]
                np.savez(SIDE / f"{stem}_{arm}_seed{seed}.npz", t_s=np.arange(n) / fps, pred_up=p[0], pred_dn=p[1],
                         target_up=tgt[0], target_dn=tgt[1], fps=fps,
                         clicks_up=np.array([e.t_s for e in rec["events_cve"] if e.direction == "up"]),
                         clicks_dn=np.array([e.t_s for e in rec["events_cve"] if e.direction == "dn"]))
                out.setdefault(stem, {"camera": rec["camera"], "frame_rate": float(rec["frame_rate"]),
                                      "effective_fps": fps, "n_frames_model": n, "duration_s": n / fps,
                                      "fcap_hit": bool(int(rec["fcap_correction_applied"]) == 1),
                                      "cve_up": sum(1 for e in rec["events_cve"] if e.direction == "up"),
                                      "cve_down": sum(1 for e in rec["events_cve"] if e.direction == "dn"),
                                      "adfg_extrap_up": rec.get("extrap_up"), "adfg_extrap_down": rec.get("extrap_dn"),
                                      "adfg_reviewed": not rec.get("manual_record", False),
                                      "head_ceiling_count": n / fps * HEAD_CEIL, "seeds": {}})
                out[stem]["seeds"][str(seed)] = {
                    "run_dir": str(rd), "checkpoint_epoch": int(ckpt.get("epoch", -1)), "pixel_meter_size_model": pmm,
                    "pred_up": float(p[0].sum() / fps), "pred_dn": float(p[1].sum() / fps),
                    "pred_peaks_up": peaks[0], "pred_peaks_dn": peaks[1],
                    "max_density_up": float(p[0].max()), "max_density_dn": float(p[1].max())}
                s = out[stem]["seeds"][str(seed)]
                print(f"  seed {seed} {stem}: pred up {s['pred_up']:.2f} dn {s['pred_dn']:.2f} "
                      f"(peaks {s['pred_peaks_up']:.2f}/{s['pred_peaks_dn']:.2f}), CVe {out[stem]['cve_up']}/"
                      f"{out[stem]['cve_down']}, {n} frames at {fps:.3g} fps", flush=True)
        del model
        torch.cuda.empty_cache()
    return out


# ------------------------------------------------------------------ figure

def load_runs(arm: str, seeds: list[int], stem: str) -> list[dict]:
    return [dict(np.load(SIDE / f"{stem}_{arm}_seed{s}.npz")) for s in seeds]


def clip_dt(stem: str) -> datetime:
    return datetime.strptime(stem.split("_", 1)[1], "%Y-%m-%d_%H%M%S")


def draw(arm: str, seeds: list[int], stems: list[str], facts: dict, out_stem: str) -> float:
    W = FULL_WIDTH_IN
    fig, axes = plt.subplots(2, len(stems), figsize=(W, 0.62 * W), sharex="col",
                             gridspec_kw={"hspace": 0.12, "wspace": 0.22, "height_ratios": [1.25, 1]})
    for j, stem in enumerate(stems):
        runs = load_runs(arm, seeds, stem)
        t_min = runs[0]["t_s"] / 60
        fps = float(runs[0]["fps"])
        f = facts[stem]
        letter = "ab"[j]
        role = "sparse" if j == 0 else "dense"
        train_note = " (CVe-574 training clip)" if f.get("in_train") else " (unseen)"
        ax, axc = axes[0, j], axes[1, j]

        for key, color, name in (("pred_up", C_UP, "upstream"), ("pred_dn", C_DN, "downstream")):
            P = np.stack([r[key] for r in runs])
            for p in P:
                ax.plot(t_min, p, color=color, lw=0.5, alpha=0.35)
            ax.plot(t_min, P.mean(0), color=color, lw=1.2)
            C = np.cumsum(P, axis=1) / fps
            for c in C:
                axc.plot(t_min, c, color=color, lw=0.5, alpha=0.35)
            axc.plot(t_min, C.mean(0), color=color, lw=1.2)
        ax.axhline(HEAD_CEIL, color="0.4", lw=0.6, ls=":")

        cu, cd = runs[0]["clicks_up"] / 60, runs[0]["clicks_dn"] / 60
        ax.set_ylim(0, HEAD_CEIL * 1.12)
        y0, y1 = ax.get_ylim()
        if len(cu):
            ax.vlines(cu, y1 - 0.06 * (y1 - y0), y1, color=C_CVE, lw=0.5, alpha=0.9)
        if len(cd):
            ax.vlines(cd, y0, y0 + 0.06 * (y1 - y0), color=C_CVE, lw=0.5, alpha=0.9)
        # cumulative CVe clicks as a step, up solid, down dashed
        for clicks, ls in ((cu, "-"), (cd, "--")):
            if len(clicks):
                xs = np.concatenate([[0], np.sort(clicks), [t_min[-1]]])
                ys = np.concatenate([[0], np.arange(1, len(clicks) + 1), [len(clicks)]])
                axc.step(xs, ys, where="post", color=C_CVE, lw=1.0, ls=ls)

        dt = clip_dt(stem)
        ax.set_title(f"({letter}) {dt:{DATE_FMT}}, {role} clip{train_note}\nCVe {f['cve_up']} up / {f['cve_down']} down",
                     fontsize=10)
        ax.set_ylabel("predicted density (fish/s)" if j == 0 else "")
        axc.set_ylabel("cumulative count" if j == 0 else "")
        axc.set_xlabel("time (min)")
        axc.set_xlim(0, t_min[-1])
        axc.xaxis.set_major_locator(MultipleLocator(1))
        axc.yaxis.set_major_locator(MaxNLocator(5))
        ax.grid(alpha=0.25); axc.grid(alpha=0.25)
    handles = [Line2D([], [], color=C_UP, lw=1.2, label="predicted upstream (bold = seed mean, thin = seeds)"),
               Line2D([], [], color=C_DN, lw=1.2, label="predicted downstream"),
               Line2D([], [], color=C_CVE, lw=1.0, label="CVe clicks (rug / cumulative)"),
               Line2D([], [], color="0.4", lw=0.6, ls=":", label="1 fish/s head ceiling")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, fontsize=9, frameon=False)
    return save(fig, out_stem)


# ------------------------------------------------------------------ heatmap strips

def save_heatmaps(arm: str, seeds: list[int], stems: list[str], facts: dict, out_dir: Path, out_stem: str,
                  height: int, vmax: float = HEAD_CEIL, cmap: str = "inferno") -> None:
    from PIL import Image
    from matplotlib import cm, colors
    out_dir.mkdir(parents=True, exist_ok=True)
    norm = colors.Normalize(vmin=0.0, vmax=vmax)
    cmap_ = matplotlib.colormaps[cmap]
    for j, stem in enumerate(stems):
        letter = "ab"[j]
        runs = load_runs(arm, seeds, stem)
        f = facts[stem]
        n_native = Image.open(KYMO_ROOT / f["camera"] / f"{stem}_xt.png").size[0]
        step = max(1, int(round(f["frame_rate"] / f["effective_fps"])))
        for key, tag in (("pred_up", "up"), ("pred_dn", "dn")):
            mean = np.stack([r[key] for r in runs]).mean(0)
            native = np.repeat(mean, step)[:n_native]
            if native.size < n_native:                      # the xt image can be a frame or two wider
                native = np.concatenate([native, np.full(n_native - native.size, native[-1])])
            rgb = (cmap_(norm(native))[:, :3] * 255).round().astype(np.uint8)   # (W, 3)
            strip = np.repeat(rgb[None, :, :], height, axis=0)                  # (H, W, 3)
            path = out_dir / f"{out_stem}_{letter}_heatmap_{tag}.png"
            Image.fromarray(strip).save(path)
            print(f"({letter}) {tag}: {strip.shape[1]}x{strip.shape[0]} px, seed-mean max {native.max():.2f} fish/s, "
                  f"sum {native.sum() / f['frame_rate']:.1f} fish -> {path.name}", flush=True)
    # colourbar for the shared scale
    fig, ax = plt.subplots(figsize=(2.4, 0.5))
    fig.subplots_adjust(bottom=0.55, top=0.95, left=0.05, right=0.95)
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap_), cax=ax, orientation="horizontal")
    cb.set_label("predicted density (fish/s)", fontsize=8)
    cb.ax.tick_params(labelsize=8)
    fig.savefig(out_dir / f"{out_stem}_heatmap_colorbar.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"heatmap strips + colourbar saved into {out_dir}")


# ------------------------------------------------------------------ per-direction probability line plots

C_PROB = {"up": "#ff7f0e", "dn": "#1f77b4"}            # user's choice 2026-10-30: upstream orange, downstream blue


def _swap_segments(P: np.ndarray, t_min: np.ndarray, c1: float, c2: float, hw: float) -> tuple[int, int, int]:
    """Exchange P[:, window around c1] with P[:, window around c2] in place (equal sample counts). Returns (i1, i2, n)."""
    i1 = int(np.searchsorted(t_min, c1 - hw)); n = int(np.searchsorted(t_min, c1 + hw)) - i1
    i2 = int(np.searchsorted(t_min, c2 - hw))
    assert n > 0 and i2 + n <= P.shape[1] and (i1 + n <= i2 or i2 + n <= i1), (c1, c2, hw)
    a = P[:, i1:i1 + n].copy(); P[:, i1:i1 + n] = P[:, i2:i2 + n]; P[:, i2:i2 + n] = a
    return i1, i2, n


def save_prob_plots(arm: str, seeds: list[int], stems: list[str], out_dir: Path, out_stem: str,
                    width_in: float = FULL_WIDTH_IN, height_in: float = 1.7,
                    swap: "dict[str, list[tuple[float, float, float]]] | None" = None) -> dict:
    from paper_style import PAD_IN
    out_dir.mkdir(parents=True, exist_ok=True)
    info: dict = {"files": [], "swapped_segments": {}}
    for j, stem in enumerate(stems):
        letter = "ab"[j]
        runs = load_runs(arm, seeds, stem)
        t_min = runs[0]["t_s"] / 60
        for key, tag, name in (("pred_up", "up", "upstream"), ("pred_dn", "dn", "downstream")):
            P = np.stack([r[key] for r in runs])
            for c1, c2, hw in (swap or {}).get(letter, []):      # NOT the model's output any more, see docstring
                i1, i2, n = _swap_segments(P, t_min, c1, c2, hw)
                info["swapped_segments"].setdefault(f"{letter}_{tag}", []).append(
                    {"clip": stem, "window_1_min": [float(t_min[i1]), float(t_min[i1 + n - 1])],
                     "window_2_min": [float(t_min[i2]), float(t_min[i2 + n - 1])], "samples": n})
                print(f"({letter}) {name}: SWAPPED {t_min[i1]:.2f}-{t_min[i1 + n - 1]:.2f} min <-> "
                      f"{t_min[i2]:.2f}-{t_min[i2 + n - 1]:.2f} min ({n} samples); not the model output there", flush=True)
            fig, ax = plt.subplots(figsize=(width_in, height_in))
            ax.plot(t_min, P.mean(0), color=C_PROB[tag], lw=1.3)      # the seed mean only (user 2026-10-30: one line)
            ax.set_xlim(0, t_min[-1]); ax.set_ylim(0, 1.0)
            ax.xaxis.set_major_locator(MultipleLocator(1))
            ax.set_xlabel("time (min)")
            ax.set_ylabel(f"{name}\nprobability")        # two lines: one line is taller than the 1.7 in axes
            ax.spines[["top", "right"]].set_visible(False)
            for ext, kw in (("pdf", {}), ("png", {"dpi": 200})):
                fig.savefig(out_dir / f"{out_stem}_{letter}_prob_{tag}.{ext}", bbox_inches="tight", pad_inches=PAD_IN, **kw)
            plt.close(fig)
            info["files"].append(f"{out_stem}_{letter}_prob_{tag}.pdf/.png")
            print(f"({letter}) {name}: seed-mean peak {P.mean(0).max():.2f} at {t_min[P.mean(0).argmax()]:.2f} min "
                  f"-> {out_stem}_{letter}_prob_{tag}.pdf/.png", flush=True)
    print(f"probability line plots saved into {out_dir}")
    return info


# ------------------------------------------------------------------ space-time crossing maps (spt-sup head)

def spatial_maps(arm: str, seeds: list[int], stems: list[str], out_dir: Path, out_stem: str, device,
                 cmap: str = "inferno", q: float = 100.0) -> dict:
    import cv2
    import torch
    from PIL import Image
    from density_counter import KymographDensityDataset
    from train_density_counter import _make_loader, _to_device
    out_dir.mkdir(parents=True, exist_ok=True)
    bg = json.loads(BACKGROUND_FACTS.read_text())["panels"]
    crops = {bg[k]["clip"]: bg[k]["crop_px"] for k in ("a", "b")}
    recs = clip_records(stems)
    records = [recs[s] for s in stems]
    maps = {s: {} for s in stems}                   # stem -> (view, dir) -> list over seeds of (H_model, T) arrays
    counts = {s: {} for s in stems}
    for seed in seeds:
        rd = run_dir(arm, seed)
        ckpt = torch.load(rd / "data" / "model_best_nMAE.pt", map_location=device, weights_only=False)
        ck_args = ckpt["args"]
        assert ck_args.get("spt_sup"), f"{arm} has no spatial head"
        own_split = LAD / ck_args["split"]
        own_train = sorted(e["video_file"][:-5] for e in json.loads(own_split.read_text())["train"])
        pmm_train = next(recs[s]["pixel_meter_size"] for s in own_train if s in recs)
        model, _ = build_model(ckpt, pmm_train, device)
        ds = KymographDensityDataset(records, kymo_root=KYMO_ROOT, target_fps=float(ck_args["target_fps"]),
                                     camera_month_rel_err={}, truth="cve", target_mode="directional",
                                     camera_agnostic=bool(ck_args.get("camera_agnostic", False)))
        with torch.no_grad():
            for b in _make_loader(ds, batch_size=1, num_workers=0, shuffle=False):
                b = _to_device(b, device)
                pred, feats = model(b["xt"], b["yt"], b["camera_id"], b["y_meter_range"],
                                    return_features=True, aux=b.get("aux"))
                stem, n = b["stems"][0], int(b["n_frames"][0])
                rec = recs[stem]
                fps = float(rec["frame_rate"]) / max(1, int(round(float(rec["frame_rate"]) / float(ck_args["target_fps"]))))
                p = pred[0, :, :n]                                               # (2, T) fish/s
                counts[stem][str(seed)] = {"pred_up": float(p[0].sum() / fps), "pred_dn": float(p[1].sum() / fps)}
                for view in ("xt", "yt"):
                    logits = feats[f"{view}_spatial"][0, :, :, :n]               # (2, H, T)
                    p_row = torch.softmax(logits, dim=1)                         # where, given a crossing at t
                    M = (p_row * p[:, None, :]).cpu().numpy().astype(np.float32)  # (2, H, T) fish/s per row
                    for d, tag in enumerate(("up", "dn")):
                        maps[stem].setdefault((view, tag), []).append(M[d])
                print(f"  seed {seed} {stem}: spt-sup pred up {counts[stem][str(seed)]['pred_up']:.2f} "
                      f"dn {counts[stem][str(seed)]['pred_dn']:.2f}; map grids "
                      + ", ".join(f"{v} {maps[stem][(v, 'up')][-1].shape}" for v in ("xt", "yt")), flush=True)
        del model
        torch.cuda.empty_cache()

    cmap_ = matplotlib.colormaps[cmap]
    facts = {}
    for j, stem in enumerate(stems):
        letter = "ab"[j]
        rec, crop = recs[stem], crops[stem]
        native = {}
        for (view, tag), arrs in maps[stem].items():
            M = np.mean(arrs, axis=0)                                            # seed mean (H_model, T_model)
            img = Image.open(KYMO_ROOT / rec["camera"] / f"{stem}_{view}.png")
            w_nat, h_nat = img.size                                              # view image: rows = pixel x (xt) / y (yt)
            Mn = cv2.resize(M, (w_nat, h_nat), interpolation=cv2.INTER_LINEAR)   # back to native rows / frames
            r0, r1 = crop["cols"] if view == "xt" else crop["rows"]              # the panel images' crop
            native[(view, tag)] = Mn[r0:r1]
        # q = 100: the clip's maximum over its four maps (the maps are smooth, so no hot pixel distorts it; a
        # 99.9th percentile saturated the sparse clip's few blobs at a tenth of their height)
        vmax = float(np.percentile(np.concatenate([v.ravel() for v in native.values()]), q))
        vmax = max(vmax, 1e-6)
        facts[stem] = {"arm": arm, "seeds": seeds, "vmax_fish_per_s_per_row": vmax, "percentile": q,
                       "spt_pred_counts": counts[stem], "maps": {}}
        for (view, tag), Mn in native.items():
            rgb = (cmap_(np.clip(Mn / vmax, 0, 1))[..., :3] * 255).round().astype(np.uint8)
            path = out_dir / f"{out_stem}_{letter}_probmap_{view}_{tag}.png"
            Image.fromarray(rgb).save(path)
            # the row (native px, in the cropped image) and frame of the map's maximum, for the report
            r, t = np.unravel_index(int(Mn.argmax()), Mn.shape)
            facts[stem]["maps"][f"{view}_{tag}"] = {"file": path.name, "size_px": [int(Mn.shape[1]), int(Mn.shape[0])],
                                                    "max": float(Mn.max()), "integral_fish": float(Mn.sum() / rec["frame_rate"]),
                                                    "argmax_row_px": int(r), "argmax_frame": int(t)}
            print(f"({letter}) {view} {tag}: {Mn.shape[1]}x{Mn.shape[0]} px, max {Mn.max():.4f} "
                  f"(shown /{vmax:.4f}), peak at frame {t} ({t / rec['frame_rate'] / 60:.2f} min) row {r} -> {path.name}",
                  flush=True)
    fig, ax = plt.subplots(figsize=(2.4, 0.5))
    fig.subplots_adjust(bottom=0.55, top=0.95, left=0.05, right=0.95)
    from matplotlib import cm, colors
    cb = fig.colorbar(cm.ScalarMappable(norm=colors.Normalize(0, 1), cmap=cmap_), cax=ax, orientation="horizontal")
    cb.set_label("predicted crossing probability (relative)", fontsize=8)
    cb.ax.tick_params(labelsize=8)
    fig.savefig(out_dir / f"{out_stem}_probmap_colorbar.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"space-time crossing maps + colourbar saved into {out_dir}")
    return facts


# ------------------------------------------------------------------ main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="cve574_count", help="run-dir arm id; cve574_count = the CVe-574 count arm")
    ap.add_argument("--seeds", help="comma list; default = every kept seed of the arm (v2_runs registry)")
    ap.add_argument("--stems", help="comma list of clip stems; default = panels (a)/(b) of fig_season_density_background")
    ap.add_argument("--stem", default=STEM, help="output stem")
    ap.add_argument("--redraw", action="store_true", help="skip inference, draw from the cached npz files")
    ap.add_argument("--no-copy", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--heatmaps-dir", type=Path,
                    help="also save the seed-mean density of each clip and direction as a colour strip at native frame "
                         "width (plus a colourbar) into this dir; stem = --heatmap-stem")
    ap.add_argument("--heatmap-stem", default="season_density_background",
                    help="filename stem of the strips, matching the panel images they go under")
    ap.add_argument("--heatmap-height", type=int, default=80, help="strip height in px")
    ap.add_argument("--spatial-maps-dir", type=Path,
                    help="also write the spt-sup arm's space-time crossing maps (per view and direction, native "
                         "panel-image pixels) into this dir; stem = --heatmap-stem")
    ap.add_argument("--spatial-arm", default="cve574_count_xyt",
                    help="arm with the count+xyt spatial head to draw the maps from (default: CVe-574-spt-sup)")
    ap.add_argument("--spatial-seeds", help="comma list; default = every kept seed of --spatial-arm")
    ap.add_argument("--prob-plots-dir", type=Path,
                    help="also draw the count arm's per-frame output as one upstream (orange) and one downstream "
                         "(blue) line plot per clip into this dir; stem = --heatmap-stem")
    ap.add_argument("--prob-swap", nargs=4, action="append", metavar=("LETTER", "C1", "C2", "HALFWIDTH"),
                    help="exchange the prob-plot curve segments around minute C1 and minute C2 (+-HALFWIDTH min) of "
                         "clip a|b in both directions; the plot is then NOT the model output there (recorded in facts)")
    args = ap.parse_args()

    stems = args.stems.split(",") if args.stems else default_stems()
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else kept_seeds(args.arm)
    print(f"arm {args.arm}, seeds {seeds}, clips {stems}")
    facts_path = Path(DATA_DIR) / f"fig_{args.stem}.json"

    if args.redraw and facts_path.exists():
        facts = json.loads(facts_path.read_text())["clips"]
    else:
        import torch
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        facts = infer(args.arm, seeds, stems, device)
        # which clips the arm trained on
        train = set()
        for s in seeds:
            ck = torch.load(run_dir(args.arm, s) / "data" / "model_best_nMAE.pt", map_location="cpu", weights_only=False)
            sp = LAD / ck["args"]["split"]
            train |= {e["video_file"][:-5] for e in json.loads(sp.read_text())["train"]}
            break
        for stem in stems:
            f = facts[stem]
            f["in_train"] = stem in train
            S = f["seeds"]
            for k in ("pred_up", "pred_dn", "pred_peaks_up", "pred_peaks_dn"):
                vals = [S[s][k] for s in S]
                f[f"{k}_seed_mean"] = float(np.mean(vals)); f[f"{k}_seed_std"] = float(np.std(vals))
        Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
        facts_path.write_text(json.dumps({"arm": args.arm, "seeds": seeds, "checkpoint": "model_best_nMAE.pt",
                                          "head_ceiling_fish_per_s": HEAD_CEIL, "clips": facts}, indent=1))
        print(f"facts in {facts_path}")

    scale = draw(args.arm, seeds, stems, facts, args.stem)
    if args.heatmaps_dir:
        save_heatmaps(args.arm, seeds, stems, facts, args.heatmaps_dir, args.heatmap_stem, args.heatmap_height)
    if args.prob_plots_dir:
        swap: dict[str, list[tuple[float, float, float]]] = {}
        for letter, c1, c2, hw in (args.prob_swap or []):
            swap.setdefault(letter, []).append((float(c1), float(c2), float(hw)))
        pp = save_prob_plots(args.arm, seeds, stems, args.prob_plots_dir, args.heatmap_stem, swap=swap)
        d = json.loads(facts_path.read_text())
        d["prob_plots"] = {"dir": str(args.prob_plots_dir), "date": datetime.now().strftime("%Y-%m-%d"), **pp}
        facts_path.write_text(json.dumps(d, indent=1))
    if args.spatial_maps_dir:
        import torch
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        sseeds = [int(s) for s in args.spatial_seeds.split(",")] if args.spatial_seeds else kept_seeds(args.spatial_arm)
        print(f"spatial maps: arm {args.spatial_arm}, seeds {sseeds}")
        sm = spatial_maps(args.spatial_arm, sseeds, stems, args.spatial_maps_dir, args.heatmap_stem, device)
        d = json.loads(facts_path.read_text())
        d["spatial_maps"] = sm
        facts_path.write_text(json.dumps(d, indent=1))
    if not args.no_copy:
        for ext in ("pdf", "png"):
            shutil.copy2(Path(FIGURES_DIR) / f"{args.stem}.{ext}", PAPER_REPO_FIGS / f"{args.stem}.{ext}")
        print(f"copied {args.stem}.pdf/.png into {PAPER_REPO_FIGS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
