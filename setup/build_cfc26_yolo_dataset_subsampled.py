"""Build a YOLOv5 dataset from CFC26 kenai MOT with only SOME boxes per track (the box-budget arms).

Same source tree, same output layout and same conventions as
setup/build_cfc26_yolo_dataset.py (symlinked frames, "0 xc yc w h" labels,
annotated-frames-only unless --include-negatives, dangling final-frame boxes
dropped and counted). The one difference is which boxes survive, decided per
track by setup/cfc26_track_boxes.select_indices:

    --arm crossing1    one box per crossing track, on its crossing frame
    --arm around5      5 consecutive boxes per crossing track, crossing 3rd
    --arm uniform10    10 boxes per track spread uniformly in time (all tracks)
    (or --mode/--k/--anchor/--tracks explicitly)

"No boxes otherwise" is taken literally: a fish that is in a kept frame but is
not one of the kept boxes has NO label there, so the detector sees it as
background. Frames with no kept box are not emitted at all (the CFC26
no-negatives recipe), so the dataset is exactly the frames an annotator who
marks only the kept boxes would have touched.

--val-labels same (default) subsamples the val split the same way, so the
mAP@0.5 checkpoint selection runs on labels of the same strength as training.
--val-labels full keeps every val box (selection then peeks at strong labels).

Usage:
    python setup/build_cfc26_yolo_dataset_subsampled.py --arm around5 \
        --out-root $LADS_WORK/yolo_datasets/cfc26_kenai_3ch_boxbudget_around5 --jobs 8
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1]))
from paths import CFC26_DATA

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from build_cfc26_yolo_dataset import (  # noqa: E402
    _clip_image_size, _write_data_yaml, _symlink, IMG_EXT)
from cfc26_track_boxes import (  # noqa: E402
    ARMS, MODES, clip_paths, kenai_clips, load_tracks, present_frames,
    selected_boxes)

SPLIT_KEYS = ("train", "val")


def _convert_clip(args_tuple) -> dict:
    (stem, group, stratum, cfc26_root, out_root, split_key,
     sel, include_negatives) = args_tuple
    cfc26_root, out_root = Path(cfc26_root), Path(out_root)
    frames_dir, gt_path = clip_paths(cfc26_root, group, stratum, stem)
    img_dir = out_root / "images" / split_key
    lbl_dir = out_root / "labels" / split_key
    stat = {"clip": stem, "images": 0, "boxes": 0, "boxes_full": 0,
            "tracks": 0, "tracks_used": 0, "crossing_tracks": 0,
            "dangling_boxes": 0, "negatives": 0, "error": None}
    if not frames_dir.is_dir():
        stat["error"] = f"missing frames dir: {frames_dir}"; return stat
    if not gt_path.is_file():
        stat["error"] = f"missing gt.txt: {gt_path}"; return stat
    size = _clip_image_size(frames_dir)
    if size is None:
        stat["error"] = f"no readable frame in {frames_dir}"; return stat
    img_w, img_h = size
    present = present_frames(frames_dir, stem)
    tracks = load_tracks(gt_path, img_w / 2.0, present)

    by_frame: dict[int, list] = {}
    for t in tracks:
        stat["tracks"] += 1
        stat["crossing_tracks"] += int(t.crosses)
        stat["boxes_full"] += int(t.present.sum())
        keep, dangling = selected_boxes(t, sel["mode"], k=sel["k"],
                                        anchor=sel["anchor"], tracks=sel["tracks"])
        stat["dangling_boxes"] += dangling
        if len(keep):
            stat["tracks_used"] += 1
        for i in keep:
            by_frame.setdefault(int(t.frames[i]), []).append(t.boxes[i])

    frames_to_emit = sorted(present) if include_negatives else sorted(by_frame)
    for frame in frames_to_emit:
        name = f"{stem}_{frame:06d}{IMG_EXT}"
        lines = []
        for bb_left, bb_top, bb_w, bb_h in by_frame.get(frame, []):
            xc = (bb_left + bb_w / 2.0) / img_w
            yc = (bb_top + bb_h / 2.0) / img_h
            w, h = bb_w / img_w, bb_h / img_h
            xc, yc = min(max(xc, 0.0), 1.0), min(max(yc, 0.0), 1.0)
            w, h = min(max(w, 0.0), 1.0), min(max(h, 0.0), 1.0)
            if w <= 0 or h <= 0:
                continue
            lines.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
        if not lines and not include_negatives:
            continue
        _symlink(frames_dir / name, img_dir / name)
        (lbl_dir / f"{stem}_{frame:06d}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""))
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
    ap.add_argument("--arm", choices=sorted(ARMS), default=None,
                    help="named box-budget arm (sets --mode/--k/--anchor/--tracks)")
    ap.add_argument("--mode", choices=MODES, default=None)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--anchor", type=int, default=None,
                    help="around_crossing: 0-based position of the crossing box in the window")
    ap.add_argument("--tracks", choices=("all", "crossing"), default=None,
                    help="uniform/all: keep boxes from every track or crossing tracks only")
    ap.add_argument("--val-labels", choices=("same", "full"), default="same")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--include-negatives", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    sel = dict(ARMS[args.arm]) if args.arm else dict(mode=None, k=0, anchor=2, tracks="all")
    for key in ("mode", "k", "anchor", "tracks"):
        v = getattr(args, key)
        if v is not None:
            sel[key] = v
    if sel["mode"] is None:
        ap.error("give --arm or --mode")
    val_sel = sel if args.val_labels == "same" else dict(mode="all", k=0, anchor=0, tracks="all")

    out_root: Path = args.out_root
    data_yaml, manifest = out_root / "data.yaml", out_root / "build_manifest.json"
    if data_yaml.exists() and manifest.exists() and not args.force:
        want = json.loads(manifest.read_text())
        same = want.get("selection") == sel and want.get("val_selection") == val_sel
        drift = []
        for k in SPLIT_KEYS:
            exp_n = want.get("splits", {}).get(k, {}).get("images", -1)
            img_d, lbl_d = out_root / "images" / k, out_root / "labels" / k
            got_i = sum(1 for _ in img_d.iterdir()) if img_d.is_dir() else 0
            got_l = sum(1 for _ in lbl_d.iterdir()) if lbl_d.is_dir() else 0
            if got_i != exp_n or got_l != exp_n:
                drift.append(f"{k}: manifest={exp_n} images={got_i} labels={got_l}")
        if same and not drift:
            s = want["splits"]
            print(f"[skip] {out_root} matches its manifest "
                  f"({s['train']['images']} train / {s['val']['images']} val images, "
                  f"{s['train']['boxes']} / {s['val']['boxes']} boxes) — --force to rebuild")
            return 0
        print(f"[stale] {out_root}: " + ("selection changed" if not same else "; ".join(drift))
              + " — rebuilding")

    out_root.mkdir(parents=True, exist_ok=True)
    probe = out_root / ".__symlink_probe"
    try:
        probe.symlink_to("/etc/hostname"); probe.unlink()
    except OSError as e:
        print(f"ERROR: cannot create a symlink in {out_root} ({e}); resolves to "
              f"{out_root.resolve()} — pick an ext4 path, not exFAT", file=sys.stderr)
        return 3
    # a rebuild must not leave stale files from a previous selection behind
    for k in SPLIT_KEYS:
        for sub in ("images", "labels"):
            d = out_root / sub / k
            if d.is_dir():
                for p in d.iterdir():
                    p.unlink()
            d.mkdir(parents=True, exist_ok=True)

    tasks = [(stem, group, stratum, str(args.cfc26_root), str(out_root), split_key,
              (sel if split_key == "train" else val_sel), args.include_negatives)
             for split_key, group, stratum, stem in kenai_clips(args.cfc26_root, SPLIT_KEYS)]
    n_train = sum(1 for t in tasks if t[5] == "train")
    print(f"selection train={sel} val={val_sel}")
    print(f"clips: train={n_train} val={len(tasks) - n_train}, jobs={args.jobs}")

    keys = ("clips", "images", "boxes", "boxes_full", "tracks", "tracks_used",
            "crossing_tracks", "dangling_boxes", "negatives")
    totals = {k: {kk: 0 for kk in keys} | {"errors": []} for k in SPLIT_KEYS}
    done = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(_convert_clip, t): t for t in tasks}
        for fut in as_completed(futs):
            split_key = futs[fut][5]
            s = fut.result()
            done += 1
            agg = totals[split_key]
            agg["clips"] += 1
            for kk in keys[1:]:
                agg[kk] += s[kk]
            if s["error"]:
                agg["errors"].append(s["error"])
            if done % 200 == 0 or done == len(tasks):
                print(f"  [{done}/{len(tasks)}] images so far: "
                      f"train={totals['train']['images']} val={totals['val']['images']}")

    _write_data_yaml(data_yaml, out_root)
    manifest.write_text(json.dumps({
        "cfc26_root": str(args.cfc26_root), "out_root": str(out_root),
        "arm": args.arm, "selection": sel, "val_selection": val_sel,
        "val_labels": args.val_labels, "include_negatives": args.include_negatives,
        "splits": totals,
    }, indent=2))
    print("\n=== summary ===")
    for k in SPLIT_KEYS:
        a = totals[k]
        print(f"  {k}: clips={a['clips']} images={a['images']} boxes={a['boxes']} "
              f"(of {a['boxes_full']} full) tracks_used={a['tracks_used']}/{a['tracks']} "
              f"crossing={a['crossing_tracks']} dangling={a['dangling_boxes']} "
              f"errors={len(a['errors'])}")
        for e in a["errors"][:5]:
            print(f"      ! {e}")
    print(f"\nwrote {data_yaml}\nwrote {manifest}")
    return 1 if any(totals[k]["errors"] for k in SPLIT_KEYS) else 0


if __name__ == "__main__":
    raise SystemExit(main())
