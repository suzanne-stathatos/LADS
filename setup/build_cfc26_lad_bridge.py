"""Bridge CFC26 splits + kymos into a LAD-shape training layout.

Two side effects, one command:

1) LAD-format split JSON at {out_split_json}. Reads the 9 CFC26 stratum splits
   (kenai-{channel,leftbank,rightbank} x stratum{1,2,3}) and unions all
   train/val/test .txt entries into a single JSON matching the shape that
   scripts/train_density_counter.py's _load_split() expects:
       {"train":[{"video_file","camera"}, ...], "val":[...], "test":[...]}
   video_file uses ".aris" as the extension so _load_split's rsplit(".",1)
   yields the CFC26 clip stem. camera is the LAD-canonical name
   (Channel|LeftFar|LeftNear|RightFar|RightNear), extracted from the stem.

2) LAD-layout kymograph symlink tree at {kymo_lad_root}. Walks the CFC26
   kymo files under {cfc26_root}/kymographs_raw/kenai-{channel,leftbank,rightbank}/
   and symlinks each _xt.png / _yt.png into
     {kymo_lad_root}/{Channel|LeftFar|...}/{stem}_{xt|yt}.png
   so train_density_counter.py can consume them via --kymo-root {kymo_lad_root}.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1]))
from paths import CFC26_DATA, LADS_REPO

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path


CFC26_GROUPS = ("kenai-channel", "kenai-leftbank", "kenai-rightbank")
STRATA = (1, 2, 3)
SPLIT_NAMES = ("train", "val", "test")

LAD_CAM_RE = re.compile(r"_(Channel|LeftFar|LeftNear|RightFar|RightNear)_")


def _camera_from_stem(stem: str) -> str | None:
    m = LAD_CAM_RE.search(stem)
    return m.group(1) if m else None


def _read_split_txt(path: Path) -> list[str]:
    """Return clip stems from a CFC26 split .txt (each line is a *.json name)."""
    if not path.exists():
        return []
    out = []
    for ln in path.read_text().splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.endswith(".json"):
            s = s[:-len(".json")]
        out.append(s)
    return out


def build_split_json(splits_root: Path, out_json: Path,
                     test_from_lad_split: Path | None = None,
                     test_from_lad_key: str = "val") -> dict[str, int]:
    """Union CFC26 splits across all cameras x strata into a LAD-shape JSON.

    If test_from_lad_split is given, the `test` bucket is taken from that LAD
    split JSON's `test_from_lad_key` list instead of the CFC26 test .txt files,
    and `test_source` is set to "lad" so the trainer knows to build those
    records from LAD CVe/ARIS sources under a different kymo root.

    Returns per-split counts.
    """
    buckets: dict[str, list[dict]] = {n: [] for n in SPLIT_NAMES}
    seen: dict[str, set[str]] = {n: set() for n in SPLIT_NAMES}
    unparseable: list[str] = []
    for grp in CFC26_GROUPS:
        for st in STRATA:
            sub = splits_root / f"{grp}-stratum{st}"
            for split_name in SPLIT_NAMES:
                for stem in _read_split_txt(sub / f"{split_name}.txt"):
                    if stem in seen[split_name]:
                        continue
                    seen[split_name].add(stem)
                    cam = _camera_from_stem(stem)
                    if cam is None:
                        unparseable.append(stem)
                        continue
                    buckets[split_name].append({
                        "video_file": f"{stem}.aris",
                        "camera": cam,
                    })
    test_source = "cfc26"
    strategy = ("CFC26 kenai-{channel,leftbank,rightbank} × strata "
                "{1,2,3} union → LAD-shape split JSON")
    if test_from_lad_split is not None:
        lad = json.loads(Path(test_from_lad_split).read_text())
        if test_from_lad_key not in lad:
            raise SystemExit(
                f"{test_from_lad_split} has no '{test_from_lad_key}' key "
                f"(has: {sorted(lad)})")
        buckets["test"] = [{"video_file": c["video_file"],
                            "camera": c["camera"]}
                           for c in lad[test_from_lad_key]]
        test_source = "lad"
        strategy += (f"; test = '{test_from_lad_key}' of "
                     f"{Path(test_from_lad_split).name} (LAD clips)")

    doc = {
        "seed": None,
        "strategy": strategy,
        "test_source": test_source,
        "train": buckets["train"],
        "val":   buckets["val"],
        "test":  buckets["test"],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(doc, indent=2))
    if unparseable:
        print(f"[warn] {len(unparseable)} stem(s) had no LAD camera; skipped. "
              f"e.g. {unparseable[:3]}", flush=True)
    return {n: len(buckets[n]) for n in SPLIT_NAMES}


def relayout_kymos(kymo_cfc26_root: Path, kymo_lad_root: Path,
                   force: bool = False) -> dict[str, int]:
    """Create symlinks {kymo_lad_root}/{LADCam}/{stem}_xt.png -> CFC26 file.

    Returns per-LAD-camera counts of xt files linked.
    """
    lad_counts: dict[str, int] = {}
    for grp in CFC26_GROUPS:
        src_dir = kymo_cfc26_root / grp
        if not src_dir.is_dir():
            print(f"[warn] missing kymo group dir: {src_dir}", flush=True)
            continue
        for name in os.listdir(src_dir):
            if not (name.endswith("_xt.png") or name.endswith("_yt.png")):
                continue
            stem = name.rsplit("_", 1)[0][:-3] if False else name[:-len("_xt.png")]
            # Consistent handling for both suffixes:
            if name.endswith("_xt.png"):
                stem = name[: -len("_xt.png")]
                suffix = "_xt.png"
            else:
                stem = name[: -len("_yt.png")]
                suffix = "_yt.png"
            cam = _camera_from_stem(stem)
            if cam is None:
                continue
            dst_dir = kymo_lad_root / cam
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / (stem + suffix)
            src = src_dir / name
            if dst.exists() or dst.is_symlink():
                if not force:
                    if suffix == "_xt.png":
                        lad_counts[cam] = lad_counts.get(cam, 0) + 1
                    continue
                dst.unlink()
            try:
                os.symlink(src, dst)
            except OSError:
                # exFAT (ssd8-Data) cannot hold symlinks; fall back to a copy.
                shutil.copyfile(src, dst)
            if suffix == "_xt.png":
                lad_counts[cam] = lad_counts.get(cam, 0) + 1
    return lad_counts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfc26-root", type=Path,
                    default=Path(f"{CFC26_DATA}"))
    ap.add_argument("--kymo-cfc26-subdir", default="kymographs_raw",
                    help="comma-separated CFC26 kymo dir(s) under --cfc26-root; "
                         "each is relayed out to '<name>_lad_layout' by default")
    ap.add_argument("--kymo-lad-subdir", default=None,
                    help="if set, override the LAD-layout subdir name; only "
                         "valid when --kymo-cfc26-subdir names a single dir")
    ap.add_argument("--out-split-json", type=Path,
                    default=Path(f"{LADS_REPO}/data/splits/cfc26_kenai_all.json"))
    ap.add_argument("--test-from-lad-split", type=Path, default=None,
                    help="if set, take the `test` bucket from this LAD split "
                         "JSON (see --test-from-lad-key) instead of the CFC26 "
                         "test .txt files, and mark test_source='lad'. Those "
                         "clips need LAD kymographs + ARIS sidecars at eval "
                         "time (trainer's --test-kymo-root).")
    ap.add_argument("--test-from-lad-key", default="val",
                    help="which key of --test-from-lad-split becomes `test` "
                         "(default: val)")
    ap.add_argument("--force", action="store_true",
                    help="overwrite existing symlinks and split JSON")
    args = ap.parse_args()

    splits_root = args.cfc26_root / "splits"
    cfc26_subdirs = [s.strip() for s in args.kymo_cfc26_subdir.split(",") if s.strip()]
    if args.kymo_lad_subdir is not None and len(cfc26_subdirs) != 1:
        print("[err] --kymo-lad-subdir only valid when --kymo-cfc26-subdir names one dir",
              flush=True)
        return 2

    if not splits_root.is_dir():
        print(f"[err] splits dir missing: {splits_root}", flush=True)
        return 2

    if args.out_split_json.exists() and not args.force:
        print(f"[skip] split JSON already exists: {args.out_split_json} "
              f"(use --force to overwrite)", flush=True)
    else:
        split_counts = build_split_json(
            splits_root, args.out_split_json,
            test_from_lad_split=args.test_from_lad_split,
            test_from_lad_key=args.test_from_lad_key)
        print(f"wrote split JSON: {args.out_split_json}", flush=True)
        for n, c in split_counts.items():
            print(f"  {n:>5} = {c}")

    for src_sub in cfc26_subdirs:
        kymo_cfc26_root = args.cfc26_root / src_sub
        if not kymo_cfc26_root.is_dir():
            print(f"[warn] kymo dir missing: {kymo_cfc26_root} (skipped)", flush=True)
            continue
        lad_sub = args.kymo_lad_subdir or f"{src_sub}_lad_layout"
        kymo_lad_root = args.cfc26_root / lad_sub
        lad_counts = relayout_kymos(kymo_cfc26_root, kymo_lad_root, force=args.force)
        print(f"kymo LAD-layout at: {kymo_lad_root}", flush=True)
        for cam, c in sorted(lad_counts.items()):
            print(f"  {cam:>10} = {c} clip(s) linked (xt)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
