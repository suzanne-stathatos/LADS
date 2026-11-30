"""Build a YOLOv5 detection dataset from the CFC26 kenai splits.

Source layout (all under --cfc26-root, an exFAT volume):
    splits/kenai-{channel,leftbank,rightbank}-stratum{1,2,3}/{train,val,test}.txt
        one line per clip, "<stem>.json"
    frames/3_channel/kenai-{channel,leftbank,rightbank}/<stem>/<stem>_%06d.png
        3-channel [L1, bg-sub, raw] frames, 0-indexed
    mot/kenai-{channel,leftbank,rightbank}-stratum{N}/<stem>/gt.txt
        MOT rows "frame,id,bb_left,bb_top,bb_w,bb_h,conf,-1,-1,-1", 1-INDEXED

Output layout (--out-root, MUST be on a filesystem that supports symlinks --
exFAT does not, so this cannot live under --cfc26-root):
    images/{train,val}/<stem>_%06d.png   -> symlink to the source frame
    labels/{train,val}/<stem>_%06d.txt   -> "0 xc yc w h" normalised
    data.yaml

Frame indexing: MOT frame f maps to image index f-1. 290 of the 1172 kenai
train+val clips carry a final-frame box whose image was never extracted (clip
window says N frames, the extractor wrote N-1); that is 704 boxes / 0.16% of
the corpus. Those rows are dropped and counted in `dangling_boxes` rather than
raising, since the alternative is discarding 290 otherwise-good clips.

Negative (fish-free) frames are EXCLUDED by default, matching the CFC26
"no-neg-samples" detector recipe. Pass --include-negatives to emit an empty
label file for every frame instead.

Usage:
    python setup/build_cfc26_yolo_dataset.py \
        --cfc26-root $CFC26_DATA \
        --out-root   $CFC26_DATA/yolo_kenai_3ch \
        --jobs 8
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1]))
from paths import CFC26_DATA

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2

GROUPS = ("kenai-channel", "kenai-leftbank", "kenai-rightbank")
STRATA = (1, 2, 3)
SPLIT_KEYS = ("train", "val")
IMG_EXT = ".png"


def _read_split(path: Path) -> list[str]:
    """Return clip stems listed in a CFC26 split .txt (lines are '<stem>.json').

    exFAT volumes written from macOS carry AppleDouble sidecars ('._train.txt');
    those are separate files and never appear as *lines*, but a stray '._' line
    or a CRLF ending would silently produce a stem that matches nothing, so
    both are filtered here rather than failing later as "missing frames".
    """
    stems = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("._"):
            continue
        stems.append(line[:-5] if line.endswith(".json") else line)
    return stems


def _clip_image_size(frames_dir: Path) -> tuple[int, int] | None:
    """(width, height) read from the clip's first frame; None if unreadable.

    Read once per clip rather than once per frame — every frame in a CFC26 clip
    is the same size, and the per-frame version costs ~170k extra imread calls.
    """
    for name in sorted(os.listdir(frames_dir)):
        if name.startswith("._") or not name.endswith(IMG_EXT):
            continue
        img = cv2.imread(str(frames_dir / name))
        if img is not None:
            return img.shape[1], img.shape[0]
    return None


def _parse_gt(gt_path: Path) -> dict[int, list[tuple[float, float, float, float]]]:
    """gt.txt -> {frame_0indexed: [(bb_left, bb_top, bb_w, bb_h), ...]}."""
    by_frame: dict[int, list[tuple[float, float, float, float]]] = {}
    with gt_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 6:
                continue
            frame = int(float(parts[0])) - 1  # MOT is 1-indexed
            bb = (float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5]))
            by_frame.setdefault(frame, []).append(bb)
    return by_frame


def _write_data_yaml(data_yaml: Path, out_root: Path) -> None:
    """Write the yolov5 dataset descriptor. `path` is absolute, so this must be
    rewritten whenever the tree moves."""
    data_yaml.write_text(
        f"path: {out_root}\n"
        f"train: images/train\n"
        f"val: images/val\n\n"
        f"nc: 1\n"
        f"names: ['fish']\n"
    )


def _data_yaml_path(data_yaml: Path) -> str | None:
    """The `path:` value currently declared in data.yaml, or None."""
    try:
        for line in data_yaml.read_text().splitlines():
            if line.startswith("path:"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def _symlink(src: Path, dst: Path) -> None:
    try:
        dst.symlink_to(src)
    except FileExistsError:
        dst.unlink()
        dst.symlink_to(src)


def _convert_clip(args_tuple) -> dict:
    (stem, group, stratum, cfc26_root, out_root, split_key,
     include_negatives) = args_tuple
    cfc26_root = Path(cfc26_root)
    out_root = Path(out_root)

    frames_dir = cfc26_root / "frames" / "3_channel" / group / stem
    gt_path = cfc26_root / "mot" / f"{group}-stratum{stratum}" / stem / "gt.txt"
    img_dir = out_root / "images" / split_key
    lbl_dir = out_root / "labels" / split_key

    stat = {"clip": stem, "images": 0, "boxes": 0, "dangling_boxes": 0,
            "negatives": 0, "error": None}

    if not frames_dir.is_dir():
        stat["error"] = f"missing frames dir: {frames_dir}"
        return stat
    if not gt_path.is_file():
        stat["error"] = f"missing gt.txt: {gt_path}"
        return stat

    size = _clip_image_size(frames_dir)
    if size is None:
        stat["error"] = f"no readable frame in {frames_dir}"
        return stat
    img_w, img_h = size

    present = {
        name for name in os.listdir(frames_dir)
        if name.endswith(IMG_EXT) and not name.startswith("._")
    }
    by_frame = _parse_gt(gt_path)

    frames_to_emit = (
        sorted(int(n[len(stem) + 1:-len(IMG_EXT)]) for n in present)
        if include_negatives else sorted(by_frame)
    )

    for frame in frames_to_emit:
        name = f"{stem}_{frame:06d}{IMG_EXT}"
        if name not in present:
            # Final-frame boxes whose image was never extracted (see module
            # docstring). Count, don't fail.
            stat["dangling_boxes"] += len(by_frame.get(frame, []))
            continue

        boxes = by_frame.get(frame, [])
        lines = []
        for bb_left, bb_top, bb_w, bb_h in boxes:
            xc = (bb_left + bb_w / 2.0) / img_w
            yc = (bb_top + bb_h / 2.0) / img_h
            w = bb_w / img_w
            h = bb_h / img_h
            # Clamp rather than drop: CFC26 boxes occasionally run a pixel or
            # two past the frame edge, and yolov5's dataloader rejects the whole
            # label file if any coordinate exceeds 1.
            xc, yc = min(max(xc, 0.0), 1.0), min(max(yc, 0.0), 1.0)
            w, h = min(max(w, 0.0), 1.0), min(max(h, 0.0), 1.0)
            if w <= 0 or h <= 0:
                continue
            lines.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

        if not lines and not include_negatives:
            continue

        _symlink(frames_dir / name, img_dir / name)
        (lbl_dir / f"{stem}_{frame:06d}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        stat["images"] += 1
        stat["boxes"] += len(lines)
        if not lines:
            stat["negatives"] += 1

    return stat


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfc26-root", type=Path, default=Path(f"{CFC26_DATA}"))
    ap.add_argument("--out-root", type=Path, required=True,
                    help="dataset root; must be on a symlink-capable fs (NOT exFAT)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--include-negatives", action="store_true",
                    help="emit fish-free frames with empty label files "
                         "(default: annotated frames only, matching CFC26's "
                         "'no-neg-samples' detector recipe)")
    ap.add_argument("--force", action="store_true",
                    help="rebuild even if data.yaml already exists")
    args = ap.parse_args()

    out_root: Path = args.out_root
    data_yaml = out_root / "data.yaml"
    manifest = out_root / "build_manifest.json"
    if data_yaml.exists() and not args.force:
        # data.yaml existing is NOT proof the dataset is intact. It is written
        # last, but the ~170k files before it can still be truncated or missing
        # if the volume dropped mid-build (an ext4 journal abort on this box's
        # USB disks lost writes exactly this way). Re-count against the manifest
        # so a damaged tree is rebuilt instead of silently trained on.
        if not manifest.exists():
            print(f"[stale] {data_yaml} exists but {manifest.name} is missing — rebuilding")
        else:
            want = json.loads(manifest.read_text()).get("splits", {})
            drift = []
            for k in SPLIT_KEYS:
                exp_n = want.get(k, {}).get("images", -1)
                img_d, lbl_d = out_root / "images" / k, out_root / "labels" / k
                got_i = sum(1 for _ in img_d.iterdir()) if img_d.is_dir() else 0
                got_l = sum(1 for _ in lbl_d.iterdir()) if lbl_d.is_dir() else 0
                if got_i != exp_n or got_l != exp_n:
                    drift.append(f"{k}: manifest={exp_n} images={got_i} labels={got_l}")
            if drift:
                print(f"[stale] {out_root} does not match its manifest — rebuilding")
                for d in drift:
                    print(f"    {d}")
            else:
                # Counts are fine, but the tree may have been MOVED. data.yaml's
                # `path:` is absolute and baked in at build time, and yolov5
                # resolves train:/val: relative to it — a stale one sends the
                # trainer at a directory that no longer exists. The image
                # symlinks are absolute so they survive a move untouched; only
                # these two files need rewriting, not 170k entries.
                recorded = json.loads(manifest.read_text()).get("out_root")
                declared = _data_yaml_path(data_yaml)
                if recorded != str(out_root) or declared != str(out_root):
                    print(f"[repair] dataset was moved:")
                    if declared != str(out_root):
                        print(f"    data.yaml path: {declared} -> {out_root}")
                    if recorded != str(out_root):
                        print(f"    manifest out_root: {recorded} -> {out_root}")
                    _write_data_yaml(data_yaml, out_root)
                    m = json.loads(manifest.read_text())
                    m["out_root"] = str(out_root)
                    manifest.write_text(json.dumps(m, indent=2))
                    print(f"[repair] rewrote data.yaml + manifest; "
                          f"{sum(want.get(k, {}).get('images', 0) for k in SPLIT_KEYS)} "
                          f"images left in place")
                    return 0
                print(f"[skip] {out_root} matches its manifest "
                      f"({want.get('train', {}).get('images')} train / "
                      f"{want.get('val', {}).get('images')} val images) — "
                      f"pass --force to rebuild anyway")
                return 0

    # Fail here rather than 170k symlinks later: exFAT silently has no symlink
    # support, and the whole dataset is symlinks.
    out_root.mkdir(parents=True, exist_ok=True)
    probe = out_root / ".__symlink_probe"
    try:
        probe.symlink_to("/etc/hostname")
        probe.unlink()
    except OSError as e:
        # Report the RESOLVED path: ~/Data/CFC26 is a symlink to the exFAT
        # volume, so a path that reads as local can land on a filesystem with
        # no symlink support at all. Naming only the requested path hides that.
        real = out_root.resolve()
        print(f"ERROR: cannot create a symlink in {out_root} ({e}).",
              file=sys.stderr)
        if real != out_root:
            print(f"       that path RESOLVES to {real} — a parent component "
                  f"is itself a symlink.", file=sys.stderr)
        print(f"       Pick a path on a symlink-capable fs (ext4), not exFAT/FAT.",
              file=sys.stderr)
        return 3

    tasks = []
    for split_key in SPLIT_KEYS:
        (out_root / "images" / split_key).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split_key).mkdir(parents=True, exist_ok=True)
        for group in GROUPS:
            for stratum in STRATA:
                split_txt = args.cfc26_root / "splits" / f"{group}-stratum{stratum}" / f"{split_key}.txt"
                if not split_txt.is_file():
                    print(f"ERROR: missing split file {split_txt}", file=sys.stderr)
                    return 4
                for stem in _read_split(split_txt):
                    tasks.append((stem, group, stratum, str(args.cfc26_root),
                                  str(out_root), split_key, args.include_negatives))

    n_train = sum(1 for t in tasks if t[5] == "train")
    n_val = len(tasks) - n_train
    print(f"clips: train={n_train} val={n_val} (total {len(tasks)}), jobs={args.jobs}")

    totals = {k: {"clips": 0, "images": 0, "boxes": 0, "dangling_boxes": 0,
                  "negatives": 0, "errors": []} for k in SPLIT_KEYS}
    done = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(_convert_clip, t): t for t in tasks}
        for fut in as_completed(futs):
            t = futs[fut]
            split_key = t[5]
            s = fut.result()
            done += 1
            agg = totals[split_key]
            agg["clips"] += 1
            agg["images"] += s["images"]
            agg["boxes"] += s["boxes"]
            agg["dangling_boxes"] += s["dangling_boxes"]
            agg["negatives"] += s["negatives"]
            if s["error"]:
                agg["errors"].append(s["error"])
            if done % 100 == 0 or done == len(tasks):
                print(f"  [{done}/{len(tasks)}] images so far: "
                      f"train={totals['train']['images']} val={totals['val']['images']}")

    _write_data_yaml(data_yaml, out_root)
    manifest.write_text(json.dumps({
        "cfc26_root": str(args.cfc26_root),
        "out_root": str(out_root),
        "include_negatives": args.include_negatives,
        "splits": totals,
    }, indent=2))

    print("\n=== summary ===")
    for k in SPLIT_KEYS:
        a = totals[k]
        print(f"  {k}: clips={a['clips']} images={a['images']} boxes={a['boxes']} "
              f"negatives={a['negatives']} dangling_boxes={a['dangling_boxes']} "
              f"errors={len(a['errors'])}")
        for e in a["errors"][:5]:
            print(f"      ! {e}")
    print(f"\nwrote {data_yaml}")
    print(f"wrote {manifest}")

    if any(totals[k]["errors"] for k in SPLIT_KEYS):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
