"""Post-hoc net-passage scoring of existing density-counter run dirs.

Re-scores runs that were trained and selected on nMAE (or any other
selector) on the flow_estimator metric family — CFC26 nANE and its
companions — from the per-clip prediction CSVs the trainer already wrote.
No inference, no retraining: baseline arms compare on the net metric
without touching their checkpoints.

Usage:
  python scripts/net_count_eval.py <run_dir_or_glob>... [--bucket test|val]
                                   [--select-epoch-by nANE] [--write]

Default: score <run>/test_predictions_final.csv (falls back to
val_predictions_final.csv when the test CSV is absent; --bucket forces one
and skips the run when it is missing).

--select-epoch-by nANE: re-select the epoch by argmin of val nANE over
data/val_predictions_epoch*.csv, then report metrics from the matching
data/<bucket>_predictions_epoch*.csv (bucket defaults to test). The search
is restricted to the epochs the original run's patience allowed — the
chosen epoch and the range searched are printed. Runs missing either CSV
are skipped with a message.

Prints one aligned row per run — run name, bucket, n, epoch, nANE,
nANE_dn (clips with true_dn > 0), net MAE / RMSE / bias, nMNE, nMANE, nMAE
— and a mean +/- std footer when more than one run was scored. --write
drops <run>/net_metrics.json next to the run's metrics.json (which is
never modified).

Needs only stem / true_up / true_dn / pred_up / pred_dn columns, so any
*_predictions_*.csv from scripts/train_density_counter.py works, old or
new. stdlib + numpy + eval_count only — runs under the system python3.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import re
import sys
from pathlib import Path
from statistics import mean, stdev

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
from eval_count import (net_error_stats, nmae_overall, nmane_overall,  # noqa: E402
                        nmne_overall)

BUCKETS = ("test", "val")
_EPOCH_RE = re.compile(r"_predictions_epoch(\d+)\.csv$")

# (column header, result key, format) for the per-run table, in print order.
TABLE_COLS = (
    ("nANE", "nane_overall", "{:.4f}"),
    ("nANE_dn", "nane_dnclips", "{:.4f}"),
    ("net MAE", "net_mae", "{:.3f}"),
    ("net RMSE", "net_rmse", "{:.3f}"),
    ("net bias", "net_bias", "{:+.3f}"),
    ("nMNE", "nmne_overall", "{:+.4f}"),
    ("nMANE", "nmane_overall", "{:+.4f}"),
    ("nMAE", "nmae_overall", "{:.4f}"),
)


def _read_rows(csv_path: Path) -> list[dict]:
    with csv_path.open() as f:
        return list(csv.DictReader(f))


def _floats(rows: list[dict], key: str) -> list[float]:
    return [float(r[key]) for r in rows]


def score_rows(rows: list[dict]) -> dict[str, float]:
    """Net-metric bundle for one prediction CSV's rows (net_error_stats +
    nMNE / nMANE / nMAE for the like-for-like columns)."""
    pu, gu = _floats(rows, "pred_up"), _floats(rows, "true_up")
    pd_, gd = _floats(rows, "pred_dn"), _floats(rows, "true_dn")
    out = net_error_stats(pu, gu, pd_, gd)
    out["nmne_overall"] = nmne_overall(pu, gu, pd_, gd)
    out["nmane_overall"] = nmane_overall(pu, gu, pd_, gd)
    out["nmae_overall"] = nmae_overall(pu, gu, pd_, gd)
    return out


def _epoch_csvs(run_dir: Path, bucket: str) -> dict[int, Path]:
    """{epoch: path} of data/<bucket>_predictions_epochNNN.csv files."""
    out: dict[int, Path] = {}
    for p in (run_dir / "data").glob(f"{bucket}_predictions_epoch*.csv"):
        m = _EPOCH_RE.search(p.name)
        if m:
            out[int(m.group(1))] = p
    return out


def _final_csv(run_dir: Path, bucket: str | None) -> tuple[Path, str] | None:
    """Locate the final prediction CSV: forced bucket, else test then val."""
    order = (bucket,) if bucket else BUCKETS
    for b in order:
        p = run_dir / f"{b}_predictions_final.csv"
        if p.exists():
            return p, b
    return None


def _selected_epoch(run_dir: Path) -> str:
    """Epoch label for a final CSV: metrics.json selected_epoch when known."""
    mj = run_dir / "metrics.json"
    if mj.exists():
        try:
            ep = json.loads(mj.read_text()).get("selected_epoch")
            if ep is not None:
                return str(int(ep))
        except (ValueError, TypeError, json.JSONDecodeError):
            pass
    return "final"


def select_epoch_by_nane(run_dir: Path) -> tuple[int, tuple[int, int]] | None:
    """argmin of val nANE over data/val_predictions_epoch*.csv.

    Returns (chosen_epoch, (first, last) searched) or None when there are no
    per-epoch val CSVs or every epoch's nANE is non-finite.
    """
    val_csvs = _epoch_csvs(run_dir, "val")
    if not val_csvs:
        return None
    best_ep, best = None, math.inf
    for ep in sorted(val_csvs):
        v = net_error_stats(*[_floats(_read_rows(val_csvs[ep]), k)
                              for k in ("pred_up", "true_up", "pred_dn", "true_dn")]
                            )["nane_overall"]
        # Non-finite scores are "no improvement" — do not rely on inf < inf.
        if math.isfinite(v) and v < best:
            best_ep, best = ep, v
    if best_ep is None:
        return None
    return best_ep, (min(val_csvs), max(val_csvs))


def score_run(run_dir: Path, bucket: str | None = None,
              select_epoch_by: str | None = None) -> dict | None:
    """Score one run dir; None (with a printed reason) when it cannot be."""
    if select_epoch_by is None:
        hit = _final_csv(run_dir, bucket)
        if hit is None:
            want = f"{bucket}_predictions_final.csv" if bucket else \
                "test_predictions_final.csv (or val_predictions_final.csv)"
            print(f"skip {run_dir.name}: no {want}")
            return None
        csv_path, b = hit
        epoch = _selected_epoch(run_dir)
    else:
        b = bucket or "test"
        sel = select_epoch_by_nane(run_dir)
        if sel is None:
            print(f"skip {run_dir.name}: no data/val_predictions_epoch*.csv "
                  f"with a finite val nANE (cannot select by {select_epoch_by})")
            return None
        ep, (lo, hi) = sel
        csv_path = run_dir / "data" / f"{b}_predictions_epoch{ep:03d}.csv"
        if not csv_path.exists():
            print(f"skip {run_dir.name}: val {select_epoch_by} picks epoch {ep} "
                  f"(searched {lo}-{hi}) but {csv_path.relative_to(run_dir)} "
                  f"is absent")
            return None
        print(f"{run_dir.name}: val {select_epoch_by} argmin = epoch {ep} "
              f"(searched epochs {lo}-{hi}, the range the original "
              f"patience allowed)")
        epoch = str(ep)

    rows = _read_rows(csv_path)
    if not rows:
        print(f"skip {run_dir.name}: {csv_path.name} has no rows")
        return None
    return {"run": run_dir.name, "run_dir": str(run_dir), "bucket": b,
            "n": len(rows), "epoch": epoch,
            "source_csv": str(csv_path.relative_to(run_dir)),
            "select_epoch_by": select_epoch_by, **score_rows(rows)}


def expand_run_dirs(patterns: list[str]) -> list[Path]:
    """Literal dirs and globs (shell-unexpanded, e.g. quoted) -> sorted dirs."""
    out: list[Path] = []
    for pat in patterns:
        hits = sorted(glob.glob(pat)) if glob.has_magic(pat) else [pat]
        dirs = [Path(h) for h in hits if Path(h).is_dir()]
        if not dirs:
            print(f"warn: no run dir matches {pat!r}", file=sys.stderr)
        out.extend(dirs)
    return out


def _fmt(v: float, fmt: str) -> str:
    return fmt.format(v) if math.isfinite(v) else ("nan" if v != v else "inf")


def _mean_std(vals: list[float]) -> tuple[float, float]:
    fs = [v for v in vals if math.isfinite(v)]
    if not fs:
        return float("nan"), float("nan")
    if len(fs) == 1:
        return fs[0], 0.0
    return mean(fs), stdev(fs)


def print_table(results: list[dict]) -> None:
    name_w = max(len("run"), *(len(r["run"]) for r in results))
    heads = ["run", "bucket", "n", "epoch"] + [h for h, _, _ in TABLE_COLS]
    widths = [name_w, 6, 5, 5] + [max(len(h), 9) for h, _, _ in TABLE_COLS]
    line = "  ".join(h.ljust(w) if i == 0 else h.rjust(w)
                     for i, (h, w) in enumerate(zip(heads, widths)))
    print(line)
    print("-" * len(line))
    for r in results:
        cells = [r["run"].ljust(name_w), r["bucket"].rjust(6),
                 str(r["n"]).rjust(5), str(r["epoch"]).rjust(5)]
        cells += [_fmt(r[k], f).rjust(w)
                  for (_, k, f), w in zip(TABLE_COLS, widths[4:])]
        print("  ".join(cells))
    if len(results) > 1:
        print("-" * len(line))
        cells = [f"mean +/- std (n={len(results)})".ljust(name_w),
                 "".rjust(6), "".rjust(5), "".rjust(5)]
        for (_, k, f), w in zip(TABLE_COLS, widths[4:]):
            m, s = _mean_std([r[k] for r in results])
            cells.append(f"{_fmt(m, f)}+/-{_fmt(s, f.replace('+', ''))}".rjust(w))
        print("  ".join(cells))


def write_net_metrics(result: dict) -> Path:
    """<run>/net_metrics.json — a sibling of metrics.json, never a merge."""
    out = Path(result["run_dir"]) / "net_metrics.json"
    payload = {k: v for k, v in result.items() if k != "run_dir"}
    out.write_text(json.dumps(payload, indent=2, allow_nan=True) + "\n")
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("run_dirs", nargs="+",
                    help="run dir(s) or quoted glob(s) of run dirs")
    ap.add_argument("--bucket", choices=BUCKETS, default=None,
                    help="force this bucket's CSV (default: test, else val)")
    ap.add_argument("--select-epoch-by", choices=("nANE",), default=None,
                    help="re-select the epoch by argmin val nANE over "
                         "data/val_predictions_epoch*.csv and report the "
                         "matching per-epoch bucket CSV")
    ap.add_argument("--write", action="store_true",
                    help="write <run>/net_metrics.json per scored run")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> list[dict]:
    args = parse_args(argv)
    run_dirs = expand_run_dirs(args.run_dirs)
    if not run_dirs:
        raise SystemExit("no run dirs to score")
    results = []
    for d in run_dirs:
        r = score_run(d, bucket=args.bucket, select_epoch_by=args.select_epoch_by)
        if r is None:
            continue
        results.append(r)
        if args.write:
            print(f"wrote {write_net_metrics(r)}")
    if not results:
        raise SystemExit("no run scored")
    print()
    print_table(results)
    return results


if __name__ == "__main__":
    main()
