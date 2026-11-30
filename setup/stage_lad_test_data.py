"""Copy the LAD inputs a cross-dataset test run needs onto local disk.

Motivation: $LADS_SCRATCH is a USB exFAT volume that surprise-disconnected
three times in 40h (2026-08-11 19:32, 2026-08-12 10:21 on its sibling, 11:29),
each time killing a training run mid-epoch. Everything the *test* bucket needs
is small enough to stage locally, after which a run touches that drive zero
times and a fourth drop costs nothing.

Stages, for the clips in a split JSON's chosen key (default `test`):
  kymographs   <src>/kymographs/<Camera>/<stem>_{xt,yt}.png     (~300 MB / 100 clips)
  aris_jsons   <src>/aris_jsons/Kenai_<Camera>_<stem>_expertgt.json
  annotations  <src>/annotations/<csv name>                     (~7 MB)

Frames (raw_bs_l1) are NOT staged: at ~1 GB/clip they are far larger, and the
channel-swap step already reads them once and writes its output locally, so
after that step nothing needs the originals.

Idempotent: a destination file whose size already matches the source is skipped,
so this is safe to re-run after a partial copy (which is the expected case when
the source drive drops mid-stage).

Usage:
    python setup/stage_lad_test_data.py \
        --split data/splits/cve_scale_train100.json --split-key test \
        --src $LADS_DATA \
        --dst $LADS_WORK/lad_test_stage
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1]))
from paths import LADS_DATA

import argparse
import json
import shutil
import sys
from pathlib import Path


LAD_CAMERAS = ("Channel", "LeftFar", "LeftNear", "RightFar", "RightNear")


def _copy(src: Path, dst: Path) -> str:
    """Copy src->dst unless dst already matches by size. Returns a status word."""
    if not src.exists():
        return "missing"
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return "skip"
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Copy to a temp name then rename: a drop mid-copy otherwise leaves a
    # short file at the real path, and the size check above would treat a
    # re-run's partial as "present but wrong" only by luck.
    tmp = dst.with_suffix(dst.suffix + ".partial")
    shutil.copyfile(src, tmp)
    tmp.replace(dst)
    return "copied"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", type=Path, action="append", required=True,
                    help="split JSON; repeat to stage the UNION across several")
    ap.add_argument("--split-key", default="test",
                    help="bucket to stage, or 'all' for train+val+test")
    ap.add_argument("--src", type=Path, default=Path(f"{LADS_DATA}"))
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--annotations-name", default="Kenai_2021_Full_Season.csv")
    ap.add_argument("--no-verify", action="store_true",
                    help="skip the per-file decode pass (size-match only)")
    args = ap.parse_args()

    # Union across splits/buckets, de-duplicated on (camera, stem): the shift
    # matrix rows overlap heavily (the 6512-clip ADFG train is shared by two
    # rows), so staging each split separately would copy the same files twice.
    keys = ("train", "val", "test") if args.split_key == "all" else (args.split_key,)
    seen, entries = set(), []
    skipped_foreign = 0
    for sp in args.split:
        d = json.loads(sp.read_text())
        for k in keys:
            # A bucket sourced from another dataset is not in this source root.
            # The camera name alone CANNOT tell you: the cross-year splits give
            # their CFC26 test clips LAD-style camera names (Channel, LeftFar,
            # ...), so a name-only filter lets 247 CFC26 clips through and they
            # land in the "missing" tally -- 741 false positives that would mask
            # a genuinely absent LAD file. Gate on the split's declared source.
            if k == "test" and d.get("test_source", "lad") != "lad":
                skipped_foreign += len(d.get(k, []))
                continue
            for r in d.get(k, []):
                if r["camera"] not in LAD_CAMERAS:
                    skipped_foreign += 1
                    continue
                sig = (r["camera"], r["video_file"])
                if sig in seen:
                    continue
                seen.add(sig)
                entries.append(r)
    print(f"staging {len(entries)} unique LAD clips "
          f"from {len(args.split)} split(s), buckets={keys}: {args.src} -> {args.dst}")
    if skipped_foreign:
        print(f"  ({skipped_foreign} clip(s) skipped: non-LAD test buckets / "
              f"foreign cameras — they live in another dataset's tree)")

    tally: dict[str, dict[str, int]] = {
        k: {"copied": 0, "skip": 0, "missing": 0} for k in ("kymographs", "aris_jsons")
    }
    missing: list[str] = []

    for r in entries:
        cam, stem = r["camera"], r["video_file"].rsplit(".", 1)[0]

        for view in ("xt", "yt"):
            name = f"{stem}_{view}.png"
            st = _copy(args.src / "kymographs" / cam / name,
                       args.dst / "kymographs" / cam / name)
            tally["kymographs"][st] += 1
            if st == "missing":
                missing.append(f"kymographs/{cam}/{name}")

        # baselines/box_pipeline/infer.py's _find_aris_json expects this exact name, then falls
        # back to a glob on the stem; mirror both so the staged tree behaves
        # identically to the source.
        js = f"Kenai_{cam}_{stem}_expertgt.json"
        st = _copy(args.src / "aris_jsons" / js, args.dst / "aris_jsons" / js)
        if st == "missing":
            hits = sorted((args.src / "aris_jsons").glob(f"*{stem}*.json"))
            if hits:
                st = _copy(hits[0], args.dst / "aris_jsons" / hits[0].name)
            else:
                missing.append(f"aris_jsons/{js}")
        tally["aris_jsons"][st] += 1

    st = _copy(args.src / "annotations" / args.annotations_name,
               args.dst / "annotations" / args.annotations_name)
    print(f"  annotations/{args.annotations_name}: {st}")
    if st == "missing":
        missing.append(f"annotations/{args.annotations_name}")

    for k, v in tally.items():
        print(f"  {k}: copied={v['copied']} skip={v['skip']} missing={v['missing']}")

    # Decode every staged file. A size match only proves the byte count; the
    # source volume mounts with "Volume was not properly unmounted. Some data
    # may be corrupt", and a cross-linked or half-written cluster yields a file
    # of exactly the right length that fails to decode. Better to find that here,
    # on 300 files, than as a crash 40 epochs into a run.
    bad: list[str] = []
    if args.no_verify:
        print("\n--no-verify: skipping the decode pass (size-match only). Use for "
              "bulk stages of tens of thousands of files; keep verification on "
              "for the test bucket, where a silent corruption biases a reported "
              "number rather than just crashing a training run.")
    else:
        print("\nverifying staged files decode...")
        try:
            from PIL import Image
        except ImportError:
            Image = None
            print("  (PIL unavailable — skipping PNG decode check)")

        if Image is not None:
            for png in sorted((args.dst / "kymographs").rglob("*.png")):
                try:
                    with Image.open(png) as im:
                        im.load()
                except Exception as e:
                    bad.append(f"{png.relative_to(args.dst)}: {type(e).__name__} {e}")

        for js in sorted((args.dst / "aris_jsons").glob("*.json")):
            try:
                json.loads(js.read_text())
            except Exception as e:
                bad.append(f"{js.relative_to(args.dst)}: {type(e).__name__} {e}")

    if bad:
        print(f"\nERROR: {len(bad)} staged file(s) are corrupt — delete them from "
              f"{args.dst} and re-run after repairing the source volume "
              f"(sudo fsck.exfat -y):", file=sys.stderr)
        for b in bad[:10]:
            print(f"    {b}", file=sys.stderr)
        return 2
    if not args.no_verify:
        print("  all staged kymographs + aris_jsons decode cleanly")

    if missing:
        print(f"\nERROR: {len(missing)} source file(s) missing — the staged tree is "
              f"INCOMPLETE and a run against it would silently drop clips:",
              file=sys.stderr)
        for m in missing[:10]:
            print(f"    {m}", file=sys.stderr)
        return 1

    print("\nstaging complete — this split's test bucket no longer needs the source volume")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
