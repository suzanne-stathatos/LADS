#!/usr/bin/env python
"""A few-fish clip with crossings in BOTH directions: its xt / yt space-time images and the counter's per-frame
output (the quantity that is summed over time into the clip count), raw and as Gaussians. Output folder
<paper repo>/figures/updown_example/.

Default clip CH_2021-06-19_030004 (Channel, v3 TEST split, CVe 6 upstream / 3 downstream, no F-cap) and the CVe-574
count arm with prior init (cve574_count_prior, model_best_nMAE.pt, the arm the paper reports). The clip was chosen
2026-11-05 by scanning every held-out CVe clip with fish in both directions and at most 12 fish (42 test, 70 cal/val
clips) under three CVe-574 arms x 3 seeds and ranking by how many annotated crossings have a predicted bump of the
right direction within 4 s. --plot-seed (default 1) is the seed that is drawn. The other seeds are run too and their
counts go into the facts JSON, because the seeds agree on WHEN fish cross but not always on the direction.

Images (native pixels, one column per ARIS frame, no axes):
  <stem>_{xt,yt}.png           the space-time images as stored
  <stem>_{xt,yt}_clicks.png    plus every CVe click at (frame, pixel x) / (frame, pixel y), upstream orange,
                               downstream blue (the colours of the plots), white rim
  <stem>_{xt,yt}_1min.png      plain image with the red 1-minute scale bar (minute_bar.py)
Plots (full text width x 1.7 in, matplotlib defaults, upstream orange, downstream blue, x = time in minutes over
the whole clip so a plot lines up under the images):
  <stem>_prob_{up,dn,updn}.{pdf,png}          the head's per-frame output as it is (sigmoid, 0..1 per frame;
                                              sum / fps = the predicted count)
  <stem>_prob_gauss_{up,dn,updn}.{pdf,png}    the same output convolved with a unit-area Gaussian of --sigma-s
                                              seconds (reflecting ends), so every predicted crossing is a Gaussian
                                              bump whose AREA is that crossing's predicted count and the curve still
                                              sums to the clip count. Nothing is thresholded, moved or dropped.
Side files: figures/paper/updown_example/<stem>_<arm>_seed<s>.npz, paper/data/fig_updown_example_<stem>.json.

  CUDA_VISIBLE_DEVICES=1 ~/miniconda3/envs/fisheye-conda/bin/python fig_updown_example.py
      [--stem S] [--arm A] [--seeds 0,1,2] [--plot-seed 1] [--sigma-s 4] [--redraw] [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_season_density_predictions as P  # noqa: E402  (clip_records, build_model, paths)
from minute_bar import draw_minute_bar  # noqa: E402
from paper_style import DATA_DIR, FIGURES_DIR, FULL_WIDTH_IN, PAD_IN  # noqa: E402

LAD = P.LAD
OUT_DIR = P.PAPER_REPO_FIGS / "updown_example"
SIDE = Path(FIGURES_DIR) / "updown_example"
V3_SPLIT = LAD / "data" / "splits" / "daysplit_seed42.json"
C = {"up": "#ff7f0e", "dn": "#1f77b4"}
NAME = {"up": "upstream", "dn": "downstream"}
BUMP_FLOOR = 0.02            # per-frame output above this belongs to a bump (facts JSON only, not the plots)
BUMP_GAP_S = 2.0             # bumps closer than this are one bump (facts JSON only)


def run_dir(arm: str, seed: int) -> Path:
    hits = list(P.RUNS.glob(f"*_v3_{arm}_seed{seed}"))
    assert len(hits) == 1, (arm, seed, hits)
    return hits[0]


def csv_row(stem: str) -> dict:
    with P.CSV_PATH.open() as fh:
        return next(r for r in csv.DictReader(fh) if r["video_file"] == f"{stem}.aris")


def which_split(stem: str, own_split: Path) -> dict:
    """Where the clip sits in the frozen v3 day split and in the arm's own split file."""
    out = {}
    for tag, path in (("v3", V3_SPLIT), ("arm", own_split)):
        d = json.loads(path.read_text())
        out[tag] = [k for k, v in d.items() if isinstance(v, list)
                    and any(isinstance(e, dict) and e.get("video_file") == f"{stem}.aris" for e in v)]
    return out


# ------------------------------------------------------------------ inference

def infer(arm: str, seeds: list[int], stem: str, device) -> dict:
    import torch
    from density_counter import KymographDensityDataset
    from train_density_counter import _make_loader, _to_device
    recs = P.clip_records([stem])
    rec = recs[stem]
    SIDE.mkdir(parents=True, exist_ok=True)
    facts = {"camera": rec["camera"], "frame_rate": float(rec["frame_rate"]),
             "fcap_hit": bool(int(rec["fcap_correction_applied"]) == 1),
             "cve_up": sum(1 for e in rec["events_cve"] if e.direction == "up"),
             "cve_down": sum(1 for e in rec["events_cve"] if e.direction == "dn"), "seeds": {}}
    for seed in seeds:
        rd = run_dir(arm, seed)
        ckpt = torch.load(rd / "data" / "model_best_nMAE.pt", map_location=device, weights_only=False)
        a = ckpt["args"]
        own_split = LAD / a["split"] if not Path(a["split"]).is_absolute() else Path(a["split"])
        own_train = sorted(e["video_file"][:-5] for e in json.loads(own_split.read_text())["train"])
        pmm_train = next(recs[s]["pixel_meter_size"] for s in own_train if s in recs)
        model, pmm = P.build_model(ckpt, pmm_train, device)
        ds = KymographDensityDataset([rec], kymo_root=P.KYMO_ROOT, target_fps=float(a["target_fps"]),
                                     camera_month_rel_err={}, truth="cve", target_mode="directional",
                                     camera_agnostic=bool(a.get("camera_agnostic", False)))
        with torch.no_grad():
            b = _to_device(next(iter(_make_loader(ds, batch_size=1, num_workers=0, shuffle=False))), device)
            pred = model(b["xt"], b["yt"], b["camera_id"], b["y_meter_range"], aux=b.get("aux"))
        n = int(b["n_frames"][0])
        step = max(1, int(round(float(rec["frame_rate"]) / float(a["target_fps"]))))
        fps = float(rec["frame_rate"]) / step
        p = pred[0, :, :n].cpu().numpy().astype(np.float32)
        np.savez(SIDE / f"{stem}_{arm}_seed{seed}.npz", t_s=np.arange(n) / fps, pred_up=p[0], pred_dn=p[1], fps=fps,
                 clicks_up=np.array([e.t_s for e in rec["events_cve"] if e.direction == "up"]),
                 clicks_dn=np.array([e.t_s for e in rec["events_cve"] if e.direction == "dn"]))
        facts.setdefault("split", which_split(stem, own_split))
        facts["effective_fps"], facts["n_frames_model"], facts["duration_s"] = fps, n, n / fps
        facts["seeds"][str(seed)] = {"run_dir": str(rd), "checkpoint_epoch": int(ckpt.get("epoch", -1)),
                                     "pixel_meter_size_model": pmm,
                                     "pred_up": float(p[0].sum() / fps), "pred_dn": float(p[1].sum() / fps)}
        s = facts["seeds"][str(seed)]
        print(f"  seed {seed}: predicted {s['pred_up']:.2f} up / {s['pred_dn']:.2f} down "
              f"(CVe {facts['cve_up']} / {facts['cve_down']}), {n} frames at {fps:.3g} fps", flush=True)
        del model
        torch.cuda.empty_cache()
    return facts


def bumps(p: np.ndarray, t: np.ndarray, fps: float) -> list[dict]:
    """Runs of the per-frame output above BUMP_FLOOR (runs closer than BUMP_GAP_S merged): centre and count."""
    idx = np.flatnonzero(p > BUMP_FLOOR)
    if not len(idx):
        return []
    cuts = np.flatnonzero(np.diff(idx) > BUMP_GAP_S * fps)
    out = []
    for g in np.split(idx, cuts + 1):
        seg = slice(g[0], g[-1] + 1)
        m = float(p[seg].sum() / fps)
        out.append({"t_s": float((p[seg] * t[seg]).sum() / p[seg].sum()), "count": m,
                    "width_s": float((g[-1] - g[0] + 1) / fps), "peak": float(p[seg].max())})
    return out


# ------------------------------------------------------------------ images

def save_images(stem: str, camera: str, fps_native: float, out_dir: Path, dot_r: int) -> dict:
    row = csv_row(stem)
    meta = json.loads((P.ARIS_JSONS / f"Kenai_{camera}_{stem}_expertgt.json").read_text())
    updir = (row.get("upstream_direction") or "").strip()
    from hungarian_match import _cve_dir_to_canonical
    pts = [(int(q["t"]), float(q["x"]), float(q["y"]), _cve_dir_to_canonical(q.get("direction", ""), updir))
           for q in json.loads(row["fish_points"] or "[]")]
    info = {}
    for view, k in (("xt", 1), ("yt", 2)):
        img = cv2.imread(str(P.KYMO_ROOT / camera / f"{stem}_{view}.png"), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        dim = int(meta.get("xdim" if view == "xt" else "ydim") or h)        # frame pixels along the image's rows
        cv2.imwrite(str(out_dir / f"{stem}_{view}.png"), img)
        marked = img.copy()
        for q in pts:
            if q[3] is None:
                continue
            c = (int(round(q[0])), int(round(q[k] * h / dim)))
            rgb = tuple(int(C[q[3]][i:i + 2], 16) for i in (1, 3, 5))
            cv2.circle(marked, c, dot_r + 2, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(marked, c, dot_r, rgb[::-1], -1, cv2.LINE_AA)
        cv2.imwrite(str(out_dir / f"{stem}_{view}_clicks.png"), marked)
        bar = img.copy()
        cols = draw_minute_bar(bar, fps_native)
        cv2.imwrite(str(out_dir / f"{stem}_{view}_1min.png"), bar)
        info[view] = {"size_px": [w, h], "frame_dim_px": dim, "minute_bar_columns": cols}
        print(f"{view}: {w}x{h} px -> {stem}_{view}.png, _clicks.png, _1min.png ({cols} columns per minute)", flush=True)
    info["clicks"] = [{"frame": q[0], "t_s": q[0] / fps_native, "x_px": q[1], "y_px": q[2], "direction": q[3]} for q in pts]
    return info


# ------------------------------------------------------------------ plots

def _axes(ax, t_end_min: float, ylabel: str, ymax: float) -> None:
    ax.set_xlim(0, t_end_min)
    ax.set_ylim(0, ymax)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.set_xlabel("time (min)")
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)


def save_plots(stem: str, run: dict, sigma_s: float, out_dir: Path, height_in: float) -> dict:
    t_min, fps = run["t_s"] / 60, float(run["fps"])
    t_end = len(run["t_s"]) / fps / 60
    raw = {k: run[f"pred_{k}"].astype(np.float64) for k in ("up", "dn")}
    # unit-area Gaussian kernel, reflecting ends: every frame's output is spread, none of it leaves the clip
    gau = {k: gaussian_filter1d(v, sigma_s * fps, mode="reflect", truncate=6.0) for k, v in raw.items()}
    for k in raw:
        assert abs(gau[k].sum() - raw[k].sum()) < 1e-6 * max(1.0, raw[k].sum()), "smoothing changed the count"
    info = {"sigma_s": sigma_s, "files": []}
    for tag, curves, ymax in (("prob", raw, 1.0), ("prob_gauss", gau, 1.08 * max(v.max() for v in gau.values()))):
        for k in ("up", "dn"):
            fig, ax = plt.subplots(figsize=(FULL_WIDTH_IN, height_in))
            ax.plot(t_min, curves[k], color=C[k], lw=1.3)
            _axes(ax, t_end, f"{NAME[k]}\nprobability", ymax)
            for ext, kw in (("pdf", {}), ("png", {"dpi": 200})):
                fig.savefig(out_dir / f"{stem}_{tag}_{k}.{ext}", bbox_inches="tight", pad_inches=PAD_IN, **kw)
            plt.close(fig)
            info["files"].append(f"{stem}_{tag}_{k}.pdf/.png")
        fig, ax = plt.subplots(figsize=(FULL_WIDTH_IN, height_in))
        for k in ("up", "dn"):
            ax.plot(t_min, curves[k], color=C[k], lw=1.3, label=NAME[k])
        _axes(ax, t_end, "predicted\nprobability", ymax)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)      # above the axes, clear of the peaks
        for ext, kw in (("pdf", {}), ("png", {"dpi": 200})):
            fig.savefig(out_dir / f"{stem}_{tag}_updn.{ext}", bbox_inches="tight", pad_inches=PAD_IN, **kw)
        plt.close(fig)
        info["files"].append(f"{stem}_{tag}_updn.pdf/.png")
        info[f"{tag}_ymax"] = float(ymax)
    info["count_from_gauss"] = {k: float(gau[k].sum() / fps) for k in gau}
    print(f"plots: raw (y 0..1) and Gaussian sigma {sigma_s:g} s (y 0..{info['prob_gauss_ymax']:.3f}) -> {out_dir}")
    return info


# ------------------------------------------------------------------ main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="CH_2021-06-19_030004")
    ap.add_argument("--arm", default="cve574_count_prior", help="run-dir arm id; default = CVe-574 count arm, prior init")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--plot-seed", type=int, default=1, help="the seed whose output is drawn")
    ap.add_argument("--sigma-s", type=float, default=4.0, help="sd of the Gaussian kernel of the prob_gauss plots (s)")
    ap.add_argument("--height-in", type=float, default=1.7)
    ap.add_argument("--dot-radius", type=int, default=6)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--redraw", action="store_true", help="skip inference, use the cached npz + facts JSON")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    assert args.plot_seed in seeds
    facts_path = Path(DATA_DIR) / f"fig_updown_example_{args.stem}.json"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"clip {args.stem}, arm {args.arm}, seeds {seeds}, drawn seed {args.plot_seed}")

    if args.redraw and facts_path.exists():
        facts = json.loads(facts_path.read_text())
    else:
        import torch
        facts = infer(args.arm, seeds, args.stem, args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    facts.update({"clip": args.stem, "arm": args.arm, "checkpoint": "model_best_nMAE.pt", "plot_seed": args.plot_seed})

    run = dict(np.load(SIDE / f"{args.stem}_{args.arm}_seed{args.plot_seed}.npz"))
    fps = float(run["fps"])
    facts["bumps_plot_seed"] = {k: bumps(run[f"pred_{k}"], run["t_s"], fps) for k in ("up", "dn")}
    facts["cve_click_times_s"] = {k: [float(x) for x in run[f"clicks_{k}"]] for k in ("up", "dn")}
    for k in ("up", "dn"):
        print(f"{NAME[k]}: CVe clicks at {np.round(run[f'clicks_{k}'], 1).tolist()} s; predicted bumps "
              + ", ".join(f"{b['t_s']:.1f} s ({b['count']:.2f} fish)" for b in facts["bumps_plot_seed"][k]))
    facts["images"] = save_images(args.stem, facts["camera"], facts["frame_rate"], args.out_dir, args.dot_radius)
    facts["plots"] = save_plots(args.stem, run, args.sigma_s, args.out_dir, args.height_in)
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    facts_path.write_text(json.dumps(facts, indent=1))
    print(f"facts in {facts_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
