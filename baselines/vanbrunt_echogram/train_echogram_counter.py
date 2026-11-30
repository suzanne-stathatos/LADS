"""Van Brunt et al. 2025 echogram counter ("Counting Fish with Temporal Representations of
Sonar Video", arXiv 2502.05129) as a LADS baseline, trained per training set like the
KymoCount arms (cve574 / adfg574 / adfg11k) and scored on the v3 test-597 (CVe truth) in the
same CSV / metrics.json format (common.prediction_row / write_metrics).

The paper (Sec. 3.2, Sec. 5.3, App. 8), followed where it says and chosen where it is silent:
  model      ResNet-18, ImageNet-pretrained, final FC -> 2 outputs (up, dn) through a ReLU;
             conv1 is re-made for the 2 echogram channels (pretrained RGB weights summed and
             split evenly over the 2 channels, so an equal-input response is unchanged).
  input      a 200-frame echogram window; channels [intensity, lateral position] in [0, 1]
             (make_echograms.py), shifted by -0.5 and divided by 0.25, resized to 800 x 200
             (range x frames; the paper says "200 by 800", orientation unspecified, and
             "a 200px wide echogram image", so the frame axis keeps its 200 px).
  windows    non-overlapping, stride 200, the last window zero-padded to 200 frames so every
             crossing is covered; a clip's prediction is the sum over its windows
             (the paper does not state its aggregation; this is the natural one).
  labels     per window, the number of crossings per direction whose crossing frame falls in
             it (common.crossings / window_counts). CVe: click frames. ADFG: the reviewer's
             mark frames -- on cap-hit clips only windows that END inside the reviewed prefix
             (common.labelled_extent, last small mark + 2.5 s) are used (--adfg-cap-windows
             mask, default); 'keep' uses every window with the truncated marks as labels.
             The extrapolated clip count never feeds a window loss (same rule as the ADFG arms).
  loss       MSE on the (up, dn) window counts.
  optim      Adam, lr 1e-5, batch 256, up to --epochs epochs, early stopping on the val
             bucket's clip-level nMAE (patience --patience; paper: "early stopping on KL-val").
  augs       the two that helped in the paper's Table 3: vertical flip (range axis) and the
             "realistic" horizontal flip (time reversal + inverted lateral channel where
             intensity > 0, which preserves motion direction, so labels are unchanged).
             Superposition had mixed effects and is off (--superpose p turns it on).
Val / test labels follow the training set (val labelled like train, test always CVe), as in
train_density_counter and the other two baselines.

Run (GPU 0, after make_echograms.py has built the training set's clips):
  python baselines/vanbrunt_echogram/train_echogram_counter.py \
      --trainset cve574 --seed 0 --device cuda:0
Output: results/baselines/vanbrunt_echogram/<trainset>_seed<seed>/
        {train_history.csv, model_best.pt, val_predictions_final.csv, test_predictions_final.csv, metrics.json}
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C  # noqa: E402

DEFAULT_ROOT = C.DATA_ROOT / "echograms_vanbrunt"
WIN = 200


def echogram_npy(rec: dict, root: Path) -> Path:
    return root / rec["camera"] / f"{rec['stem']}.npy"


def n_frames_of(path: Path) -> int:
    return int(np.load(path, mmap_mode="r").shape[0])


# ----------------------------------------------------------------------------- windows
def build_items(recs: list[dict], label_source: str, root: Path, cap_mode: str,
                allow_missing: bool, tag: str) -> tuple[list[tuple], list[dict], dict]:
    """One item per (clip, window): (npy path, start, end, clip index, label(2,)).
    Returns the items, the clips that contributed, and bookkeeping counts."""
    items: list[tuple] = []
    kept_recs: list[dict] = []
    missing: list[str] = []
    n_masked_windows = 0
    n_dropped_clips = 0
    for rec in recs:
        p = echogram_npy(rec, root)
        if not p.exists():
            missing.append(rec["stem"])
            continue
        T = n_frames_of(p)
        n_win = max(1, math.ceil(T / WIN))
        edges = np.arange(0, n_win * WIN + 1, WIN)
        cross = C.crossings(rec, label_source)
        labels = C.window_counts(cross, edges)                       # (2, n_win)
        extent = T if cap_mode == "keep" else C.labelled_extent(rec, label_source, T)
        ci = len(kept_recs)
        n_added = 0
        for k in range(n_win):
            s, e = int(edges[k]), int(min(edges[k + 1], T))
            if e > extent:                                           # window ends past the reviewed prefix
                n_masked_windows += 1
                continue
            items.append((str(p), s, e, ci, labels[:, k].astype(np.float32)))
            n_added += 1
        if n_added == 0:
            n_dropped_clips += 1
            continue
        kept_recs.append(rec)
    if missing and not allow_missing:
        raise SystemExit(f"{tag}: {len(missing)} clips have no echogram under {root} "
                         f"(first: {missing[:3]}); run make_echograms.py or pass --allow-missing")
    info = {"n_clips": len(kept_recs), "n_windows": len(items), "n_missing_echogram": len(missing),
            "n_masked_windows": n_masked_windows, "n_clips_without_windows": n_dropped_clips}
    print(f"{tag}: {info}", flush=True)
    return items, kept_recs, info


def eval_items(recs: list[dict], root: Path, allow_missing: bool, tag: str) -> tuple[list[tuple], list[dict], list[int]]:
    """Every window of every clip (no masking): what inference sums per clip."""
    items: list[tuple] = []
    kept: list[dict] = []
    n_frames: list[int] = []
    missing = []
    for rec in recs:
        p = echogram_npy(rec, root)
        if not p.exists():
            missing.append(rec["stem"])
            continue
        T = n_frames_of(p)
        ci = len(kept)
        for k in range(max(1, math.ceil(T / WIN))):
            s = k * WIN
            items.append((str(p), s, min(s + WIN, T), ci, np.zeros(2, np.float32)))
        kept.append(rec)
        n_frames.append(T)
    if missing and not allow_missing:
        raise SystemExit(f"{tag}: {len(missing)} clips have no echogram (first: {missing[:3]})")
    print(f"{tag}: {len(kept)} clips, {len(items)} windows"
          + (f", {len(missing)} missing (skipped)" if missing else ""), flush=True)
    return items, kept, n_frames


class WindowSet(Dataset):
    def __init__(self, items: list[tuple], size: tuple[int, int], augment: bool,
                 hflip: bool, superpose: float):
        self.items, self.size, self.augment, self.hflip, self.superpose = items, size, augment, hflip, superpose

    def __len__(self) -> int:
        return len(self.items)

    def _load(self, i: int) -> tuple[torch.Tensor, np.ndarray]:
        path, s, e, _, label = self.items[i]
        a = np.load(path, mmap_mode="r")
        x = torch.from_numpy(np.asarray(a[s:e], dtype=np.float32) / 255.0)   # (w, H, 2)
        x = x.permute(2, 1, 0)                                                # (2, H, w)
        if x.shape[2] < WIN:
            x = F.pad(x, (0, WIN - x.shape[2]))
        return x, label

    def __getitem__(self, i: int):
        x, label = self._load(i)
        label = label.copy()
        if self.augment:
            if self.superpose > 0 and random.random() < self.superpose:
                x2, l2 = self._load(random.randrange(len(self.items)))
                take = x2[0] > x[0]                                            # brightest pixel wins
                x = torch.where(take.unsqueeze(0), x2, x)
                label = label + l2
            if random.random() < 0.5:                                          # vertical flip: range axis
                x = x.flip(1)
            if self.hflip and random.random() < 0.5:                           # realistic horizontal flip
                x = x.flip(2)
                lit = x[0] > 0
                x[1] = torch.where(lit, 1.0 - x[1], torch.zeros_like(x[1]))
        x = (x - 0.5) / 0.25
        x = F.interpolate(x.unsqueeze(0), size=self.size, mode="bilinear", align_corners=False)[0]
        return x, torch.from_numpy(label), self.items[i][3]


# ----------------------------------------------------------------------------- model
def build_model() -> nn.Module:
    from torchvision.models import ResNet18_Weights, resnet18
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    w = m.conv1.weight.data                                                    # (64, 3, 7, 7)
    conv1 = nn.Conv2d(2, 64, kernel_size=7, stride=2, padding=3, bias=False)
    conv1.weight.data = w.sum(dim=1, keepdim=True).repeat(1, 2, 1, 1) / 2.0
    m.conv1 = conv1
    m.fc = nn.Sequential(nn.Linear(m.fc.in_features, 2), nn.ReLU())
    return m


@torch.no_grad()
def predict_clips(model: nn.Module, loader: DataLoader, n_clips: int, device: str) -> np.ndarray:
    model.eval()
    out = np.zeros((n_clips, 2), dtype=np.float64)
    for x, _, ci in loader:
        p = model(x.to(device, non_blocking=True)).float().cpu().numpy()
        np.add.at(out, ci.numpy(), p)
    return out


def clip_metrics(pred: np.ndarray, recs: list[dict], label_source: str) -> dict:
    tu = [C.true_counts(r, label_source)[0] for r in recs]
    td = [C.true_counts(r, label_source)[1] for r in recs]
    pu, pd_ = pred[:, 0].tolist(), pred[:, 1].tolist()
    return {"nmae": C.nmae_overall(pu, tu, pd_, td), "nmne_up": C.nmne_upstream(pu, tu, pd_, td),
            "nmane": C.nmane_overall(pu, tu, pd_, td),
            "pred_total": float(pred.sum()), "true_total": float(sum(tu) + sum(td))}


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trainset", required=True, choices=list(C.TRAINSETS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10, help="epochs without val nMAE improvement")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--size", default="800x200", help="HxW after resize (range x frames)")
    ap.add_argument("--augs", choices=("none", "vflip", "vflip+hflip"), default="vflip+hflip")
    ap.add_argument("--superpose", type=float, default=0.0, help="probability of the superposition aug")
    ap.add_argument("--adfg-cap-windows", choices=("mask", "keep"), default="mask")
    ap.add_argument("--echogram-root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--out-root", type=Path, default=C.RESULTS_DIR / "vanbrunt_echogram")
    ap.add_argument("--tag", default="", help="suffix on the run dir (default seed<seed>)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit-train", type=int, default=0, help="first N train clips (smoke test)")
    ap.add_argument("--allow-missing", action="store_true", help="skip clips without an echogram")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    H, W = (int(v) for v in args.size.lower().split("x"))
    device = args.device
    out = C.run_dir("vanbrunt_echogram", args.trainset, args.tag or f"seed{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    print(f"run dir {out}", flush=True)

    C.require_mount()
    records = C.load_records()
    ts = C.load_trainset(args.trainset)
    train_recs = C.bucket_records(ts, "train", records)
    if args.limit_train:
        train_recs = train_recs[:args.limit_train]
    val_recs = C.bucket_records(ts, "val", records)
    test_recs = C.bucket_records(ts, "test", records)

    tr_items, _, tr_info = build_items(train_recs, ts.label_source, args.echogram_root,
                                       args.adfg_cap_windows, args.allow_missing, "train")
    va_items, va_recs, _ = eval_items(val_recs, args.echogram_root, args.allow_missing, "val")
    te_items, te_recs, te_frames = eval_items(test_recs, args.echogram_root, args.allow_missing, "test")
    if not tr_items or not va_items:
        raise SystemExit("empty train or val window set")

    size = (H, W)
    g = torch.Generator(); g.manual_seed(args.seed)
    tr_loader = DataLoader(WindowSet(tr_items, size, True, args.augs == "vflip+hflip", args.superpose)
                           if args.augs != "none" else WindowSet(tr_items, size, False, False, 0.0),
                           batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                           pin_memory=True, drop_last=False, generator=g, persistent_workers=args.workers > 0)
    ev = dict(batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
    va_loader = DataLoader(WindowSet(va_items, size, False, False, 0.0), **ev)
    te_loader = DataLoader(WindowSet(te_items, size, False, False, 0.0), **ev)

    model = build_model().to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"model: {sum(p.numel() for p in model.parameters()):,} params; "
          f"{len(tr_items)} train windows / epoch, batch {args.batch_size}", flush=True)

    hist_p = out / "train_history.csv"
    with hist_p.open("w", newline="") as fh:
        csv.writer(fh).writerow(["epoch", "train_mse", "val_nmae", "val_nmne_up", "val_nmane",
                                 "val_pred_total", "val_true_total", "epoch_time_s"])
    best = {"val_nmae": float("inf"), "epoch": 0}
    bad = 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tot, n = 0.0, 0
        for x, y, _ in tr_loader:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            loss = F.mse_loss(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * x.shape[0]; n += x.shape[0]
        va_pred = predict_clips(model, va_loader, len(va_recs), device)
        vm = clip_metrics(va_pred, va_recs, ts.label_source_for("val"))
        dt = time.time() - t0
        with hist_p.open("a", newline="") as fh:
            csv.writer(fh).writerow([epoch, f"{tot / max(n, 1):.5f}", f"{vm['nmae']:.4f}", f"{vm['nmne_up']:+.4f}",
                                     f"{vm['nmane']:+.4f}", f"{vm['pred_total']:.1f}", f"{vm['true_total']:.1f}", f"{dt:.0f}"])
        flag = ""
        if vm["nmae"] < best["val_nmae"]:
            best = {"val_nmae": vm["nmae"], "epoch": epoch}
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": vm, "args": vars(args)}, out / "model_best.pt")
            bad, flag = 0, " *"
        else:
            bad += 1
        print(f"epoch {epoch:3d}  train mse {tot / max(n, 1):.4f}  val nMAE {vm['nmae']:.3f} "
              f"nMNE_up {vm['nmne_up']:+.3f} nMANE {vm['nmane']:+.3f}  ({dt:.0f}s){flag}", flush=True)
        if bad >= args.patience:
            print(f"early stop: no val improvement for {args.patience} epochs", flush=True)
            break

    ck = torch.load(out / "model_best.pt", map_location=device)
    model.load_state_dict(ck["model"])
    print(f"best epoch {ck['epoch']} val nMAE {ck['val']['nmae']:.3f}", flush=True)

    va_pred = predict_clips(model, va_loader, len(va_recs), device)
    C.write_predictions(out / "val_predictions_final.csv",
                        [C.prediction_row(r, p[0], p[1], ts.label_source_for("val")) for r, p in zip(va_recs, va_pred)])
    te_pred = predict_clips(model, te_loader, len(te_recs), device)
    rows = [C.prediction_row(r, p[0], p[1], ts.label_source_for("test"), n_frames=nf)
            for r, p, nf in zip(te_recs, te_pred, te_frames)]
    C.write_predictions(out / "test_predictions_final.csv", rows)
    C.write_metrics(out, rows, {"baseline": "VanBrunt-echogram", "trainset": args.trainset,
                                "label_source": ts.label_source, "seed": args.seed,
                                "best_epoch": ck["epoch"], "best_val_nmae": ck["val"]["nmae"],
                                "n_test_scored": len(rows), "n_test_expected": len(test_recs),
                                "train_windows": tr_info, "args": vars(args)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
