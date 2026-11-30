"""Build 3-channel bayes kymographs for CFC26 clips.

Mirrors LAD's raw-frames -> bayesian -> kymograph path (see
dataset/process_kenai_full_season.py: bayesian_windowed / run_bayesian_clip;
models/classical_detector/bayesian_temporal.py: denoise_bayesian_time), but
sources raw frames from CFC26's on-disk PNG tree (channel 2 = raw grayscale)
instead of an ARIS file, and skips the mp4 encode round-trip: kymos are built
straight from the bayes JPG frame dir.

Per clip:
  1. Stage the R channel of each CFC26 PNG as grayscale JPGs at
     <staging_root>/frames/<stem>/000001.jpg .. NNNNNN.jpg (1-indexed, matches
     LAD's staging convention so downstream code paths behave identically).
  2. Invoke denoise_bayesian_time via CONDA_PY (same subprocess pattern as
     LAD's run_bayesian_clip), writing 3-channel BGR "overlay" JPGs to
     <staging_root>/bayes/<stem>/ with the SAME basenames as the input.
  3. Load the bayes JPG stack, take a channelwise max-projection over the
     spatial axis (y for xt, x for yt), save to
     <out_root>/{kenai-channel|kenai-leftbank|kenai-rightbank}/{stem}_{xt,yt}.png
     as 3-channel RGB.
  4. Delete <staging_root>/frames/<stem>/ and <staging_root>/bayes/<stem>/
     to bound disk usage; leave BAYES_WORK per-clip subdir for parallelism.

Parallelism: --jobs N runs N clips concurrently. Each worker gets its own
BAYES_WORK subdir so the bayesian memmap caches don't collide.

Idempotent: clips whose xt+yt outputs already exist are skipped unless --force.

Usage:
  python setup/build_cfc26_bayes_kymographs.py \
      --frames-root $CFC26_DATA/frames \
      --out-root    $CFC26_DATA/kymographs \
      --staging-root $CFC26_DATA/staging \
      --jobs 4
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1]))
from paths import CFC26_DATA, LADS_CONDA_ENVS, LADS_REPO

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


CFC26_GROUPS = ("kenai-channel", "kenai-leftbank", "kenai-rightbank")
# Match dataset/process_kenai_full_season.py so we run under the same env
# that denoise_bayesian_time was validated against.
CONDA_PY = f"{LADS_CONDA_ENVS}/sam3/bin/python"
# The bayes cache is a (window, H, W) float32 memmap, so this sets the working
# set. 512 clears every clip except the two longest klamath ones (1,074 and
# 1,139 frames at 3.51 MP), which SIGKILLed at 160 GB RSS even alone on a 251 GB
# box. Override for those: ESTIMATE_WINDOW=256 halves the cache.
# NOTE a clip built at a different window is denoised differently from the rest
# of the set -- record it if you use it.
ESTIMATE_WINDOW = int(os.environ.get("ESTIMATE_WINDOW_OVERRIDE", 512))

_FRAME_RE = re.compile(r"(\d+)\.(?:png|jpg|jpeg)$", re.IGNORECASE)


def _sorted_pngs(clip_dir: Path) -> list[str]:
    names = [n for n in os.listdir(clip_dir) if n.lower().endswith((".png", ".jpg", ".jpeg"))]
    def _key(n: str):
        m = _FRAME_RE.search(n)
        return int(m.group(1)) if m else n
    return sorted(names, key=_key)


def _stage_raw_frames(src_clip_dir: Path, dst_stage_dir: Path,
                      channel_idx: int, jpg_quality: int = 95) -> int:
    """Write grayscale JPGs (from channel_idx of each src PNG) to
    dst_stage_dir/000001.jpg..NNNNNN.jpg (1-indexed). Returns count."""
    dst_stage_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for i, name in enumerate(_sorted_pngs(src_clip_dir), start=1):
        img = cv2.imread(str(src_clip_dir / name), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise RuntimeError(f"cv2.imread failed on {src_clip_dir / name}")
        if img.ndim == 2:
            gray = img
        elif img.ndim == 3 and img.shape[2] > channel_idx:
            gray = img[:, :, channel_idx]
        else:
            raise RuntimeError(f"unexpected shape {img.shape} at {name}")
        out = dst_stage_dir / f"{i:06d}.jpg"
        cv2.imwrite(str(out), gray, [cv2.IMWRITE_JPEG_QUALITY, jpg_quality])
        n += 1
    return n


def _run_bayesian(stem: str, frames_root: Path, bayes_root: Path,
                  work_dir: Path, n_frames: int = 0) -> None:
    """Invoke denoise_bayesian_time on <frames_root>/<stem>/*.jpg, writing
    to <bayes_root>/<stem>/*.jpg. Follows LAD's run_bayesian_clip exactly."""
    work_dir.mkdir(parents=True, exist_ok=True)
    # Purge any stale memmap cache.
    for f in work_dir.iterdir() if work_dir.is_dir() else []:
        if f.suffix == ".dat":
            try: f.unlink()
            except OSError: pass
    env = os.environ.copy()
    env["CLIP"] = stem
    env["FRAMES_ROOT"] = str(frames_root)
    env["BAYES_ROOT"] = str(bayes_root)
    # Clamp the background-estimation window to the clip's own length. The
    # bayes cache is a memmap of (window, H, W) float32, so a 50-frame clip was
    # still reserving the full 512-frame cache -- 6.8 GB apiece on rivers whose
    # frames are 1271x2612 (eel), which pinned every worker in D-state on
    # balance_dirty_pages and stopped progress dead. A window longer than the
    # clip cannot estimate anything extra; it only allocates.
    window = min(ESTIMATE_WINDOW, n_frames) if n_frames > 0 else ESTIMATE_WINDOW
    env["ESTIMATE_WINDOW"] = str(max(1, window))
    env["BAYES_WORK"] = str(work_dir)
    script = (
        "import sys, os, argparse\n"
        f"sys.path.insert(0, '{LADS_REPO}')\n"
        f"sys.path.insert(0, '{LADS_REPO}/models/classical_detector')\n"
        "from bayesian_temporal import denoise_bayesian_time\n"
        "os.makedirs(os.environ['BAYES_WORK'], exist_ok=True)\n"
        "os.chdir(os.environ['BAYES_WORK'])\n"
        "args = argparse.Namespace(\n"
        "    skip_frames=1, resample=1.0,\n"
        "    estimate_window=int(os.environ['ESTIMATE_WINDOW']),\n"
        "    n_smoothing_steps=10, write_all=False,\n"
        "    short_term_window=1, mid_term_window=10,\n"
        "    fg_prior=1e-2, lik_of_evidence=0.01,\n"
        "    debug=False, save_probability_frames=False,\n"
        "    output_format='overlay',\n"
        ")\n"
        "denoise_bayesian_time(\n"
        "    os.environ['CLIP'], os.environ['FRAMES_ROOT'], os.environ['BAYES_ROOT'],\n"
        "    '/tmp/lsd_no_anno', args,\n"
        ")\n"
    )
    r = subprocess.run(
        [CONDA_PY, "-c", script],
        env=env, capture_output=True, text=True,
    )
    if r.returncode != 0:
        tail = (r.stderr or "")[-800:]
        raise RuntimeError(f"bayesian rc={r.returncode}: {tail}")


def _load_bayes_stack(bayes_clip_dir: Path) -> np.ndarray:
    """(T, H, W, 3) BGR uint8 from a dir of bayes JPGs."""
    names = _sorted_pngs(bayes_clip_dir)
    if not names:
        raise RuntimeError(f"no bayes frames in {bayes_clip_dir}")
    frames = []
    for n in names:
        img = cv2.imread(str(bayes_clip_dir / n), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"cv2.imread failed on {bayes_clip_dir / n}")
        frames.append(img)
    return np.stack(frames, axis=0)


def _project_rgb(stack_bgr: np.ndarray, view: str) -> np.ndarray:
    """(T, H, W, 3) BGR -> (W, T, 3) for xt (max over y); -> (H, T, 3) for yt
    (max over x). Output is RGB uint8 so PIL saves it directly."""
    axis = 1 if view == "xt" else 2
    km_bgr_thw = stack_bgr.max(axis=axis)          # (T, X, 3) BGR, X = W or H
    km_bgr = np.transpose(km_bgr_thw, (1, 0, 2))   # (X, T, 3) BGR
    return km_bgr[:, :, ::-1].copy()               # BGR -> RGB, contiguous


def _cfc26_group_for(clip_dir: Path) -> str:
    """Parent dir name of clip is the CFC26 group."""
    return clip_dir.parent.name


def _process_clip(clip_dir: Path, out_root: Path,
                  staging_root: Path, bayes_work_root: Path,
                  channel_idx: int, force: bool
                  ) -> tuple[str, str, float]:
    stem = clip_dir.name
    group = _cfc26_group_for(clip_dir)
    rel_id = f"{group}/{stem}"
    t0 = time.time()

    out_dir = out_root / group
    out_xt = out_dir / f"{stem}_xt.png"
    out_yt = out_dir / f"{stem}_yt.png"
    if not force and out_xt.exists() and out_yt.exists():
        return (rel_id, "skip", time.time() - t0)

    stage_frames = staging_root / "frames" / stem
    stage_bayes  = staging_root / "bayes"  / stem
    work_dir     = bayes_work_root / stem
    # Fresh staging per clip.
    for d in (stage_frames, stage_bayes, work_dir):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)

    try:
        n = _stage_raw_frames(clip_dir, stage_frames, channel_idx)
        if n == 0:
            return (rel_id, "fail:no-frames", time.time() - t0)

        _run_bayesian(stem, staging_root / "frames", staging_root / "bayes",
                      work_dir, n_frames=n)

        stack = _load_bayes_stack(stage_bayes)
        out_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(_project_rgb(stack, "xt"), mode="RGB").save(out_xt)
        Image.fromarray(_project_rgb(stack, "yt"), mode="RGB").save(out_yt)
        return (rel_id, "ok", time.time() - t0)
    except Exception as e:
        return (rel_id, f"fail:{type(e).__name__}:{e}", time.time() - t0)
    finally:
        for d in (stage_frames, stage_bayes, work_dir):
            shutil.rmtree(d, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-root", type=Path,
                    default=Path(f"{CFC26_DATA}/frames"))
    ap.add_argument("--out-root", type=Path,
                    default=Path(f"{CFC26_DATA}/kymographs"))
    ap.add_argument("--staging-root", type=Path,
                    default=Path(f"{CFC26_DATA}/staging"))
    ap.add_argument("--cameras", default=",".join(CFC26_GROUPS),
                    help="comma-separated CFC26 group subdirs under --frames-root")
    ap.add_argument("--channel-idx", type=int, default=2,
                    help="0-indexed BGR channel to feed the bayes pipeline; "
                         "2 = R = raw for CFC26")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0,
                    help="if >0, process only this many clips (smoke test)")
    ap.add_argument("--force", action="store_true",
                    help="rebuild even if output PNGs exist")
    args = ap.parse_args()

    if not args.frames_root.is_dir():
        ap.error(f"--frames-root not a dir: {args.frames_root}")
    cameras = [c.strip() for c in args.cameras.split(",") if c.strip()]

    bayes_work_root = args.staging_root / "bayes_work"
    (args.staging_root / "frames").mkdir(parents=True, exist_ok=True)
    (args.staging_root / "bayes").mkdir(parents=True, exist_ok=True)
    bayes_work_root.mkdir(parents=True, exist_ok=True)
    args.out_root.mkdir(parents=True, exist_ok=True)

    tasks: list[Path] = []
    for cam in cameras:
        cam_root = args.frames_root / cam
        if not cam_root.is_dir():
            print(f"[warn] missing camera dir: {cam_root}", flush=True)
            continue
        for entry in sorted(os.listdir(cam_root)):
            clip_dir = cam_root / entry
            if clip_dir.is_dir():
                tasks.append(clip_dir)
    if args.limit:
        tasks = tasks[: args.limit]

    print(f"discovered {len(tasks)} clip(s) across {len(cameras)} camera(s); "
          f"channel_idx={args.channel_idx} jobs={args.jobs}", flush=True)

    n_ok = n_skip = n_fail = 0
    t_start = time.time()
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = {
            ex.submit(_process_clip, cd, args.out_root, args.staging_root,
                      bayes_work_root, args.channel_idx, args.force): cd
            for cd in tasks
        }
        for i, fut in enumerate(as_completed(futs), 1):
            rel_id, status, secs = fut.result()
            if status == "ok":
                n_ok += 1
            elif status == "skip":
                n_skip += 1
            else:
                n_fail += 1
            print(f"[{i}/{len(tasks)}] {status:>6}  {rel_id}  {secs:.1f}s",
                  flush=True)

    print(f"done  ok={n_ok} skip={n_skip} fail={n_fail}  "
          f"elapsed={time.time()-t_start:.1f}s", flush=True)
    return 0 if n_fail == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
