"""Build LAD-shape clip records from CFC26 sources.

Consumed by scripts/train_density_counter.py when --cfc26-crossings-csv is
supplied. Bypasses hungarian_match.iter_paired_clips (which reads the LAD
CVe+ADFG+ARIS-expertgt trio) and instead pulls:

  - per-track x-midline crossings from CFC26 MOT (via crossings.csv built by
    setup/build_cfc26_crossings_csv.py). Each row -> one Event, with
    ltr/rtl translated to up/dn using LAD's per-camera upstream_direction.
  - per-source-ARIS metadata (pixel_meter_size, y_meter_start/stop,
    framerate) from CFC26 metadata_jsons/kenai-*-stratum*/<source_stem>.json.

Returned record dicts match what KymographDensityDataset consumes:
  stem, camera, date_iso, year_month, iso_year_week,
  pixel_meter_size, y_meter_start, y_meter_stop, frame_rate,
  events_cve, events_adfg, fcap_correction_applied.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1]))
from paths import CFC26_DATA

import csv
import os
import json
import re
import sys
from datetime import date as _date
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from hungarian_match import Event  # noqa: E402


LAD_CAM_TO_GROUP = {
    "Channel":   "kenai-channel",
    "LeftFar":   "kenai-leftbank",
    "LeftNear":  "kenai-leftbank",
    "RightFar":  "kenai-rightbank",
    "RightNear": "kenai-rightbank",
}

# From $LADS_DATA/annotations/Kenai_2021_Full_Season.csv:
#   Channel, LeftFar, LeftNear -> upstream_direction = "right" (ltr = up)
#   RightFar, RightNear        -> upstream_direction = "left"  (rtl = up)
CAM_UPSTREAM = {
    "Channel":   "right",
    "LeftFar":   "right",
    "LeftNear":  "right",
    "RightFar":  "left",
    "RightNear": "left",
}

STRATUM_RE = re.compile(r"_Stratum(\d)_")
SOURCE_STEM_RE = re.compile(
    r"_(CH|LO|LN|RO|RN)_(\d{4}-\d{2}-\d{2})_(\d{6})_(\d+)_(\d+)$"
)
# (?:^|_) because non-Kenai stems can BEGIN with the date
# (klamath: 2024-10-17_010000_9794_10194) whereas Kenai stems always
# have it mid-stem. Requiring the leading underscore silently dropped
# every klamath/elwha clip.
# Separator is usually "_", but a few CFC26 non-Kenai clips (dungeness)
# spell the boundary with "-": HARD-2022-04-14-Dungeness_2022-04-14-180000.
# Accepting either side as [_-] is provably inert on the rest of the corpus:
# over all 4,293 CFC26 stems it changes 0 dates and loses 0 matches, and
# gains exactly the 3 clips that used to be dropped for lack of a date.
DATE_RE = re.compile(r"(?:^|[_-])(\d{4})-(\d{2})-(\d{2})[_-]")

# Non-Kenai rivers have no LAD camera and so no CAM_UPSTREAM entry. Upstream is
# inferred per river as the majority crossing direction by
# setup/build_cfc26_nonkenai_crossings.py, which validated 5/5 on the Kenai
# cameras whose true direction is known. Loaded lazily so this module still
# imports when the sidecar is absent.
#
# $CFC26_NONKENAI_UPSTREAM_JSON overrides the workstation path, the same way
# $LAD_KYMO_ROOT does for the LAD roots. Without it, HPC (where $LADS_AUX
# does not exist) silently got an EMPTY map: every non-Kenai crossing then
# failed to resolve a direction, every clip came back with zero events, and
# training ran to convergence against all-zero labels reporting train=0.00000
# and nMAE=inf. Two H100 jobs burned ~2h each that way before it was caught.
_NONKENAI_UPSTREAM_PATH = Path(os.environ.get(
    "CFC26_NONKENAI_UPSTREAM_JSON", f"{CFC26_DATA}/nonkenai_upstream.json"))
_NONKENAI_UPSTREAM: dict[str, str] | None = None


def _nonkenai_upstream() -> dict[str, str]:
    """River -> upstream direction. Raises if the sidecar is unreadable.

    Only reached for non-Kenai rivers (Kenai cameras short-circuit on
    CAM_UPSTREAM), so raising cannot affect a Kenai-only run. It must raise
    rather than return {}: an empty map is indistinguishable from "no fish
    anywhere" downstream, which is what made the HPC failure silent.
    """
    global _NONKENAI_UPSTREAM
    if _NONKENAI_UPSTREAM is None:
        try:
            raw = json.loads(_NONKENAI_UPSTREAM_PATH.read_text())
        except (OSError, ValueError) as e:
            raise RuntimeError(
                f"non-Kenai upstream sidecar unreadable at "
                f"{_NONKENAI_UPSTREAM_PATH} ({e}). Non-Kenai crossings cannot be "
                f"assigned a direction without it, and proceeding would build "
                f"records with zero events. Set $CFC26_NONKENAI_UPSTREAM_JSON to "
                f"its location on this machine.") from e
        _NONKENAI_UPSTREAM = {k: v["upstream_direction"] for k, v in raw.items()}
    return _NONKENAI_UPSTREAM


def _direction_to_updn(direction_x: str, camera_lad: str) -> str | None:
    ud = CAM_UPSTREAM.get(camera_lad) or _nonkenai_upstream().get(camera_lad)
    if ud == "right":
        if direction_x == "ltr": return "up"
        if direction_x == "rtl": return "dn"
    elif ud == "left":
        if direction_x == "rtl": return "up"
        if direction_x == "ltr": return "dn"
    return None


# --- non-Kenai ARIS-sidecar resolution ---------------------------------------
# Clip stems carry trailing _<startframe>_<endframe> pairs, and each river names
# its ARIS-sidecar metadata differently:
#   dungeness  EASY_..._210000_8775_8940_0_165     -> EASY_..._210000_8775_8940
#   nanaimo    EASY_..._190000_1529_1985           -> EASY_..._190000
#   klamath    2024-10-17_010000_9794_10194        -> 2024-10-17_010000
#   elwha      Elwha_..._2018-07-09_190000_490_941 -> 2018-07-09_190000
# So rather than one rule, try candidates against an index of what exists.
#
# This lives here, not in setup/build_cfc26_nonkenai_crossings.py where it
# started, for two reasons: only scripts/ is staged to HPC, so the cross-package
# import was a ModuleNotFoundError there; and the builder hardcoded the
# workstation CFC26 root, so anywhere else the index came back EMPTY and every
# non-Kenai clip was silently dropped instead of erroring. The metadata root is
# now always supplied by the caller.
_META_DATETIME_RE = re.compile(r"(\d{4}-\d{2}-\d{2}_\d{6})")
_META_INDEX: dict[tuple[str, str], dict[str, Path]] = {}


def meta_index(river: str, metadata_root: Path) -> dict[str, Path]:
    """{metadata stem -> path} across every metadata dir for this river
    (klamath has klamath, klamath-nov, klamath-oct)."""
    key = (river, str(metadata_root))
    if key not in _META_INDEX:
        idx: dict[str, Path] = {}
        for d in sorted(Path(metadata_root).glob(f"{river}*")):
            if d.is_dir():
                for f in d.glob("*.json"):
                    idx.setdefault(f.stem, f)
        _META_INDEX[key] = idx
    return _META_INDEX[key]


def meta_path(river: str, clip_stem: str, metadata_root: Path) -> Path | None:
    idx = meta_index(river, metadata_root)
    if clip_stem in idx:
        return idx[clip_stem]
    # Progressively drop trailing _<int> tokens.
    parts = clip_stem.split("_")
    for k in range(1, 5):
        if len(parts) <= k:
            break
        if not all(q.isdigit() for q in parts[-k:]):
            continue
        cand = "_".join(parts[:-k])
        if cand in idx:
            return idx[cand]
    # Fall back to the trailing YYYY-MM-DD_HHMMSS token. elwha names its
    # metadata by capture time alone (2018-07-09_190000); nushagak keeps a short
    # site prefix (RB_2018-07-02_211000) that the clip stem spells differently
    # ("Nusagak" vs "nushagak"), so match on the datetime and accept a prefixed
    # key when it is unambiguous.
    m = _META_DATETIME_RE.findall(clip_stem)
    if not m:
        return None
    dt = m[-1]
    if dt in idx:
        return idx[dt]
    hits = [k for k in idx if k.endswith(dt)]
    if len(hits) == 1:
        return idx[hits[0]]
    for k in hits:  # ambiguous: prefer a prefix that also appears in the clip
        if k[: -len(dt)].strip("_") and k[: -len(dt)].strip("_") in clip_stem:
            return idx[k]
    return None


def _load_source_meta(metadata_root: Path, stem: str,
                      river: str | None = None) -> dict | None:
    # Non-Kenai clips: no Stratum token, no LAD camera in the stem, and each
    # river names its sidecar differently. Delegate to the same index-based
    # resolver the crossings builder uses rather than a fixed path template --
    # the old template silently returned None, so those clips were DROPPED
    # from the record set instead of erroring.
    if river is not None:
        p = meta_path(river, stem, metadata_root)
        if p is None:
            return None
        try:
            d = json.loads(p.read_text())
            return {
                "camera_lad": river,
                "pixel_meter_size": float(d.get("pixel_meter_size") or 0),
                "y_meter_start": float(d.get("y_meter_start") or 0),
                "y_meter_stop": float(d.get("y_meter_stop") or 0),
                "frame_rate": float(d.get("framerate") or 0),
            }
        except (OSError, ValueError, TypeError):
            return None

    st_m = STRATUM_RE.search(stem)
    src_m = SOURCE_STEM_RE.search(stem)
    if not (st_m and src_m):
        return None
    stratum = int(st_m.group(1))
    prefix, sdate, shms = src_m.groups()[:3]
    source_stem = f"{prefix}_{sdate}_{shms}"
    # camera_lad from stem regex
    cam = None
    for k in LAD_CAM_TO_GROUP:
        if f"_{k}_" in stem:
            cam = k
            break
    if cam is None:
        return None
    group = LAD_CAM_TO_GROUP[cam]
    p = metadata_root / f"{group}-stratum{stratum}" / f"{source_stem}.json"
    try:
        d = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    try:
        return {
            "camera_lad": cam,
            "pixel_meter_size": float(d.get("pixel_meter_size") or 0),
            "y_meter_start": float(d.get("y_meter_start") or 0),
            "y_meter_stop":  float(d.get("y_meter_stop")  or 0),
            "frame_rate":    float(d.get("framerate")     or 0),
        }
    except (TypeError, ValueError):
        return None


def _load_events_by_stem(crossings_csv: Path) -> dict[str, list[Event]]:
    by_stem: dict[str, list[Event]] = {}
    with open(crossings_csv, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            stem = row["stem"]
            cam = row["camera_lad"]
            d = _direction_to_updn(row["direction_x"], cam)
            if d is None:
                continue
            try:
                t_s = float(row["t_cross_s"])
            except (KeyError, ValueError):
                continue
            by_stem.setdefault(stem, []).append(Event(t_s=t_s, direction=d))
    for stem in by_stem:
        by_stem[stem].sort(key=lambda e: e.t_s)
    return by_stem


def _load_track_spans(crossings_csv: Path) -> dict[str, list[tuple[float, float]]]:
    """{stem -> [(t_first, t_last), ...]} in seconds, one span per track.

    Only the crossing time enters the count labels; the span is how long the
    fish was VISIBLE, which is what groups fish into blocks for the
    cluster-window mode (models.density_counter.cluster_edges_s).

    frame_first/frame_last are 1-indexed native frames -- frame_last -
    frame_first + 1 == n_frames on every row of the CFC26 CSV -- and
    t_cross_s == (frame_cross - 1) / framerate, so the same -1 puts spans on
    the same clock as the crossing times.
    """
    out: dict[str, list[tuple[float, float]]] = {}
    with open(crossings_csv, newline="") as f:
        for row in csv.DictReader(f):
            try:
                fr = float(row["framerate"])
                if fr <= 0:
                    continue
                a = (int(row["frame_first"]) - 1) / fr
                b = (int(row["frame_last"]) - 1) / fr
            except (KeyError, ValueError):
                continue
            out.setdefault(row["stem"], []).append((a, b))
    return out


_NON_KENAI_RIVERS = ("chemainus", "dungeness", "eel", "elwha",
                     "klamath", "mad", "nanaimo", "nushagak")
_RIVER_INDEX: dict[str, dict[str, str]] = {}


def _river_index(kymo_root: Path) -> dict[str, str]:
    """{clip stem -> river} for the non-Kenai rivers, from the kymograph tree.

    Cached per kymo_root: the caller builds records once per run, but the 8
    river dirs together hold thousands of files.
    """
    key = str(kymo_root)
    if key not in _RIVER_INDEX:
        idx: dict[str, str] = {}
        for river in _NON_KENAI_RIVERS:
            d = kymo_root / river
            if d.is_dir():
                for f in d.glob("*_xt.png"):
                    idx[f.name[:-7]] = river
        _RIVER_INDEX[key] = idx
    return _RIVER_INDEX[key]


def build_cfc26_clip_records(
    wanted_stems: set[str],
    crossings_csv: Path,
    metadata_root: Path,
    kymo_root: Path,
    require_kymographs: bool = True,
) -> list[dict]:
    """Return LAD-shape clip_records for the union of wanted_stems that
    resolve. Stems that lack ARIS metadata or (optionally) kymographs are
    silently dropped — the caller can compare returned stems to wanted_stems
    and report gaps.

    events_cve = events derived from the crossings CSV; events_adfg mirrors
    events_cve (the dataset can use either depending on `truth`).
    fcap_correction_applied = 0 for all CFC26 records (no F-cap flag in
    CFC26 metadata; sigma_s_nocap is used for the density target).
    """
    events_by_stem = _load_events_by_stem(crossings_csv)
    spans_by_stem = _load_track_spans(crossings_csv)
    # Which river (if any) each non-Kenai stem belongs to. Kenai stems carry
    # their camera in the stem itself, so they resolve without this; non-Kenai
    # stems do not, and the metadata layout is per-river.
    river_of = _river_index(kymo_root)
    records: list[dict] = []
    for stem in sorted(wanted_stems):
        meta = _load_source_meta(metadata_root, stem,
                                 river=river_of.get(stem))
        if meta is None or meta["pixel_meter_size"] <= 0:
            continue
        camera = meta["camera_lad"]
        if require_kymographs:
            xt = kymo_root / camera / f"{stem}_xt.png"
            yt = kymo_root / camera / f"{stem}_yt.png"
            if not (xt.exists() and yt.exists()):
                continue
        dm = DATE_RE.search(stem)
        if not dm:
            continue
        try:
            dt = _date(int(dm.group(1)), int(dm.group(2)), int(dm.group(3)))
        except ValueError:
            continue
        events = events_by_stem.get(stem, [])
        records.append({
            "stem": stem,
            "camera": camera,
            "date_iso": dt.isoformat(),
            "year_month": f"{dt.year}-{dt.month:02d}",
            "iso_year_week": f"{dt.isocalendar()[0]}-W{dt.isocalendar()[1]:02d}",
            "pixel_meter_size": meta["pixel_meter_size"],
            "y_meter_start": meta["y_meter_start"],
            "y_meter_stop":  meta["y_meter_stop"],
            "frame_rate": meta["frame_rate"],
            "events_cve": events,
            "events_adfg": events,
            # Per-track visibility spans in seconds, for cluster windowing.
            # Absent on LAD records (build_clip_records), whose CVe clicks are
            # points with no track extent -- cluster mode is CFC26-only.
            "track_spans": spans_by_stem.get(stem, []),
            "fcap_correction_applied": 0,
        })
    # A total miss means the roots are wrong (wrong metadata_root, wrong
    # kymo_root, un-staged data), not that the data is genuinely empty. Dropping
    # stems one at a time is normal; dropping ALL of them used to sail on and
    # train against nothing, so make that case loud.
    if wanted_stems and not records:
        raise RuntimeError(
            f"build_cfc26_clip_records resolved 0 of {len(wanted_stems)} stems. "
            f"metadata_root={metadata_root} kymo_root={kymo_root} "
            f"crossings_csv={crossings_csv} require_kymographs={require_kymographs}. "
            "Check that those roots exist on THIS machine and hold the rivers/"
            "cameras the split refers to.")
    return records
