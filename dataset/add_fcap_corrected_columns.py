"""Add F-cap-bias-corrected upstream/downstream counts to Kenai_2021_Full_Season.csv.

ROP.SF.2A.2017.11 §Manual ARIS Fish Length Measurements: during dense clips
the reviewer stops recording 40-75 cm ("small") fish after the first F cross
the centerline (F = 5 in 2021). Kings (≥75 cm) are still recorded for the
rest of the clip. The raw ADFG header counts are therefore biased low by an
unknown factor whenever F was hit.

This script attempts a per-clip bias correction by extrapolating the small-fish
rate observed within the F-window across the whole clip duration. Trigger
condition (a clip is treated as F-cap-hit iff):

  F_observed_small_fish_marks == F_CAP

Kings (>=75 cm) are recorded throughout the clip per the protocol, so they
add to the raw_total without indicating cap was/wasn't hit — only the
small-fish count is the cap signature. 4,767 clips are treated as cap-hit.
Size classes are is_small / is_king below; they partition every mark, so
nothing is ever dropped.

When triggered, the extrapolation is:

  F_window = time of the F-th small mark, in seconds FROM CLIP START,
             clamped to [1, total_clip_seconds]
  factor   = total_clip_seconds / F_window       (>= 1 by construction)
  s_up, s_dn = small (is_small) upstream / downstream marks
  k_up, k_dn = king (is_king, >=75cm) upstream / downstream marks
  extrapolated_expert_upstream_count_per_clip   = round(s_up * factor) + k_up
  extrapolated_expert_downstream_count_per_clip = round(s_dn * factor) + k_dn

Anchoring the window at clip start rather than at the first mark is
deliberate: t_F - t_1 biases the factor up when the smalls cluster mid-clip,
and measures 2.4x high in aggregate (WRAE 446%) against CVe truth. The upper
clamp guarantees the corrected count is never below the observed mark count.
See fcap_extrapolation_math.md and fcap_extrapolation_math_poisson.md.

Clips that don't trigger are left unchanged
(corrected count = raw header count).

Adds three columns:
  extrapolated_expert_upstream_count_per_clip    int
  extrapolated_expert_downstream_count_per_clip  int
  fcap_correction_applied                 int  (1 = extrapolation applied,
                                                0 = raw count kept, -1 = no ADFG)

Caveats:
- The method assumes uniform small-fish passage rate across the clip. It
  under-counts when the run intensifies after the F-window (e.g.
  CH_2021-08-02_052000: corrected 361 vs CVe truth 837) and over-counts when
  small fish briefly clustered at the clip start in an otherwise sparse
  10-minute period. Treat as a noisy estimate, not a ground truth. The point
  estimate is the posterior mean of a Poisson model whose per-clip standard
  deviation is written by add_fcap_poisson_columns.py; measured against CVe
  the +/-1 sd band covers 41.6% of clips (model predicts ~70%), so that sd is
  a floor on the uncertainty, not a bound.
- For clips without a parseable ADFG (no Total Time or no marks), correction is
  skipped and the raw counts are used.

Backs up the CSV before writing.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1]))
from paths import LADS_DATA, LADS_REPO

import csv
import datetime as _dt
import re
import shutil
import sys
from pathlib import Path

import os as _os
CSV_PATH = Path(_os.environ.get(
    "LAD_KENAI_CSV",
    f"{LADS_DATA}/annotations/Kenai_2021_Full_Season.csv",
))
SAMPLES_ROOT = Path(_os.environ.get(
    "LAD_SAMPLES_ROOT", f"{LADS_REPO}/results/kenai_samples",
))

F_CAP = 5  # ADFG ROP "F" parameter; 5 was the default for the 2021 season


# --- canonical mark size classification (keep every call site on these) ---
# An ADFG mark with L(cm) == 0 is one the reviewer placed but never measured.
# Those count as SMALL, not as a separate discarded class.
#
# Why: 4,196 unmeasured marks sit on 456 cap-hit clips, and 98% of them fall
# AFTER t_F. Treating them as smalls therefore mostly acts as a better cap-hit
# DETECTOR -- a clip with 5 measured + N unmeasured smalls had more than F
# smalls marked, so the reviewer was not actually capped and the clip should
# not be extrapolated at all. Measured against CVe on the 375 dual-annotated
# cap-hit clips (fixed clip set, so the comparison is like-for-like):
#
#   L=0 dropped (old):  MAE 35.10  RMSE 89.13  WRAE 84.92%  nMAE 0.6358
#   L=0 as SMALL:       MAE 28.16  RMSE 78.49  WRAE 37.57%  nMAE 0.5105
#   L=0 as KING:        MAE 36.84  RMSE 90.24  WRAE 92.27%  nMAE 0.6668
#
# Counting them as kings -- which the protocol reading suggests, since only
# kings are supposed to be marked after the cap -- is empirically the worst
# of the three. See fcap_extrapolation_math_poisson.md.
SMALL_LO, SMALL_HI = 40.0, 75.0


def is_small(L: float) -> bool:
    """True for every mark that is not a king -- the F-cap governs all of them.

    Deliberately the complement of is_king rather than a band test, so the two
    classes are exhaustive and no mark can ever be silently dropped. In the
    2021 season this is equivalent to `L == 0 or 40 <= L < 75`: all 55,003 ADFG
    marks are 40-75 cm (46,973), unmeasured L=0 (4,721) or kings (3,309), and
    the 0 < L < 40 band is empty -- reviewers never record a sub-40 cm length,
    since the protocol targets fish >=40 cm and anything they cannot measure
    gets L=0. The complement form future-proofs against a sub-40 mark
    appearing in a later season.
    """
    return L < SMALL_HI


def is_king(L: float) -> bool:
    """True for the >=75 cm class, which is never subject to the F-cap."""
    return L >= SMALL_HI

NEW_COLS = [
    "extrapolated_expert_upstream_count_per_clip",
    "extrapolated_expert_downstream_count_per_clip",
    "fcap_correction_applied",
]

# ADFG parsing
_TOTAL_TIME_RE = re.compile(r"^\s*Total Time\s*=\s*(\d+):(\d+):(\d+)")
# Mark row: <file> <total> <frame#> <Dir> <R> <Theta> <L(cm)> <dR> <L/dR> <Aspect> <Time>
_MARK_RE = re.compile(
    r"^\s*\d+\s+\d+\s+\d+\s+(Up|Dn|Down|Up\?|Dn\?)\s+"
    r"\S+\s+\S+\s+(\S+)\s+\S+\s+\S+\s+\S+\s+(\d\d):(\d\d):(\d\d)"
)
# clip-start from aris filename: e.g., CH_2021-08-02_052000.aris -> 05:20:00
_ARIS_NAME_RE = re.compile(
    r"^[A-Z]{2}_\d{4}-\d{2}-\d{2}_(\d{2})(\d{2})(\d{2})\.aris$"
)


def clip_start_s_from_aris_name(name: str) -> int | None:
    """Return clip start as seconds-since-midnight from the .aris filename."""
    m = _ARIS_NAME_RE.match(name or "")
    if not m:
        return None
    h, mi, s = m.groups()
    return int(h) * 3600 + int(mi) * 60 + int(s)


def _hms_to_s(h: str, m: str, s: str) -> int:
    return int(h) * 3600 + int(m) * 60 + int(s)


def parse_adfg_marks(
    path: Path, clip_start_s: int | None = None
) -> tuple[int | None, list[tuple[int, str, float]]]:
    """Return (total_clip_seconds, [(t_seconds_from_clip_start, dir, length_cm), ...]).

    When `clip_start_s` (seconds since midnight, from the .aris filename) is
    given, mark times are anchored to that. Otherwise they fall back to
    first-mark-as-origin (less accurate; biases F_window short when the burst
    is mid-clip). The fallback exists only because some legacy CSV rows have
    no parseable filename.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    total_s: int | None = None
    abs_marks: list[tuple[int, str, float]] = []
    for ln in text.splitlines():
        if total_s is None:
            mt = _TOTAL_TIME_RE.match(ln)
            if mt:
                total_s = _hms_to_s(*mt.groups())
                continue
        md = _MARK_RE.match(ln)
        if md:
            d, length, hh, mm, ss = md.groups()
            try:
                L = float(length)
            except ValueError:
                continue
            abs_marks.append((_hms_to_s(hh, mm, ss), d, L))
    if not abs_marks:
        return total_s, []
    if clip_start_s is None:
        clip_start_s = min(t for t, _, _ in abs_marks)
    marks: list[tuple[int, str, float]] = []
    for t_abs, d, L in abs_marks:
        t = t_abs - clip_start_s
        if t < 0:
            t += 24 * 3600  # midnight wrap
        marks.append((t, d, L))
    return total_s, marks


def fcap_corrected(total_s: int | None,
                   marks: list[tuple[int, str, float]],
                   raw_up: int, raw_dn: int) -> tuple[int, int, int]:
    """Return (corrected_upstream, corrected_downstream, applied_flag).

    applied_flag = 1 when extrapolation was applied, 0 when raw counts were kept.

    Trigger: F_observed_small_fish_marks == F_CAP. Kings (>=75 cm) are recorded
    throughout the clip per the protocol and aren't subject to the cap, so
    a clip with 5 smalls + N kings (raw_total = 5 + N) is still a cap-hit
    clip — the extra kings just add to the final count without affecting the
    extrapolation of the smalls.
    """
    smalls = sorted((t, d) for (t, d, L) in marks if is_small(L))
    kings = [(t, d) for (t, d, L) in marks if is_king(L)]
    s_up = sum(1 for _, d in smalls if d.startswith("Up"))
    s_dn = sum(1 for _, d in smalls if d.startswith(("Dn", "Down")))
    k_up = sum(1 for _, d in kings if d.startswith("Up"))
    k_dn = sum(1 for _, d in kings if d.startswith(("Dn", "Down")))
    n_small = s_up + s_dn
    fcap_hit = (
        n_small == F_CAP
        and total_s
        and total_s > 0
        and smalls
    )
    if fcap_hit:
        # F_window = seconds from clip start to the F-th (last) small mark.
        # Mark times in `marks` are already anchored to clip start when the
        # .aris filename is available (see parse_adfg_marks). This is the
        # protocol-faithful "viewing duration to record F smalls" — not the
        # tighter t_last-t_first, which biases the factor up when smalls
        # cluster mid-clip.
        #
        # The window is additionally capped at the reviewed duration. On 66
        # clips the F-th mark is timestamped after `Total Time` (clock skew
        # between the .aris filename and the ADFG header), which gives
        # factor < 1 and an "extrapolation" reporting FEWER fish than were
        # actually marked -- worst seen 5 smalls -> 2. Clamping keeps
        # factor >= 1, so the corrected count is never below the observed
        # mark count.
        ts = sorted(t for t, _ in smalls)
        f_window = min(max(ts[-1], 1), total_s)
        factor = total_s / f_window  # >= 1 by construction
        return round(s_up * factor) + k_up, round(s_dn * factor) + k_dn, 1
    # F-cap not triggered: keep the raw counts unchanged. The mark-derived
    # s_up + k_up undercounts when fish were marked but had L=0 (unmeasured)
    # or L < 40 cm (excluded from size-class filter), as happens routinely
    # outside the peak-run window.
    return raw_up, raw_dn, 0


def build_adfg_index() -> dict[str, Path]:
    out: dict[str, Path] = {}
    for p in SAMPLES_ROOT.rglob("FCe_*.txt"):
        out.setdefault(p.name, p)
    return out


def _i(s: str | None) -> int | None:
    try:
        return int((s or "").strip())
    except ValueError:
        return None


def main() -> int:
    if not CSV_PATH.exists():
        print(f"ERR: {CSV_PATH} not found", file=sys.stderr)
        return 1

    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = CSV_PATH.with_suffix(f".csv.bak.{stamp}")
    shutil.copy2(CSV_PATH, backup)
    print(f"backed up to {backup}")

    print("indexing ADFG files...", flush=True)
    idx = build_adfg_index()
    print(f"  {len(idx)} unique ADFG filenames")

    with CSV_PATH.open() as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        old_fields = list(reader.fieldnames or [])

    new_fields = list(old_fields)
    for c in NEW_COLS:
        if c not in new_fields:
            new_fields.append(c)

    n_applied = n_unchanged = n_no_adfg = 0
    for row in rows:
        atf = (row.get("associated_text_file") or "").strip()
        path = idx.get(atf) if atf else None
        if path is None:
            n_no_adfg += 1
            row["extrapolated_expert_upstream_count_per_clip"] = row.get(
                "total_expert_reviewed_upstream_count", "-1"
            )
            row["extrapolated_expert_downstream_count_per_clip"] = row.get(
                "total_expert_reviewed_downstream_count", "-1"
            )
            row["fcap_correction_applied"] = -1
            continue

        clip_start_s = clip_start_s_from_aris_name(row.get("video_file") or "")
        total_s, marks = parse_adfg_marks(path, clip_start_s=clip_start_s)
        # Sanity: if ADFG parse failed entirely, fall back to raw counts.
        if total_s is None and not marks:
            row["extrapolated_expert_upstream_count_per_clip"] = row.get(
                "total_expert_reviewed_upstream_count", "-1"
            )
            row["extrapolated_expert_downstream_count_per_clip"] = row.get(
                "total_expert_reviewed_downstream_count", "-1"
            )
            row["fcap_correction_applied"] = 0
            n_unchanged += 1
            continue

        # Pass through sentinels: a -1 raw count means "not reviewed" and we
        # shouldn't synthesize a value.
        raw_up = _i(row.get("total_expert_reviewed_upstream_count"))
        raw_dn = _i(row.get("total_expert_reviewed_downstream_count"))
        c_up, c_dn, applied = fcap_corrected(
            total_s, marks,
            raw_up if (raw_up is not None and raw_up >= 0) else 0,
            raw_dn if (raw_dn is not None and raw_dn >= 0) else 0,
        )
        if raw_up is None or raw_up < 0:
            row["extrapolated_expert_upstream_count_per_clip"] = raw_up if raw_up is not None else -1
        else:
            row["extrapolated_expert_upstream_count_per_clip"] = c_up
        if raw_dn is None or raw_dn < 0:
            row["extrapolated_expert_downstream_count_per_clip"] = raw_dn if raw_dn is not None else -1
        else:
            row["extrapolated_expert_downstream_count_per_clip"] = c_dn
        row["fcap_correction_applied"] = applied
        if applied:
            n_applied += 1
        else:
            n_unchanged += 1

    tmp = CSV_PATH.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=new_fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(CSV_PATH)

    print(f"wrote {CSV_PATH} ({len(rows)} rows, {len(new_fields)} columns)")
    print(f"  extrapolation applied (F-cap hit, n_small >= {F_CAP}): {n_applied}")
    print(f"  raw counts kept (no F-cap signal):                     {n_unchanged}")
    print(f"  no local ADFG (corrected = raw, applied flag = -1):     {n_no_adfg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
