"""CSRNet (Li, Zhang & Chen, CVPR 2018) on the xt space-time image: a standard crowd-counting
density map, trained from click LOCATIONS alone, as a dot-supervised LADS baseline. Trained per
training set like the other baselines (cve574 / adfg574 / adfg11k) and scored on the v3 test-597
(CVe truth) in the same CSV / metrics.json format (common.prediction_row / write_metrics).

The method, followed where the paper says and chosen where it is silent:
  input    the bayes xt kymograph PNG (kymographs/<camera>/<stem>_xt.png): rows = beam pixel x
           (= the mp4 frame width, 214-1164 px depending on the camera window), columns = ARIS
           frames at the native rate; RGB in [0, 1], ImageNet-normalised.
  model    CSRNet-B as published: VGG16 (ImageNet weights) conv1_1..conv4_3 (three max-pools,
           output stride 8), six dilated 3x3 convs (dilation 2; 512-512-512-256-128-64), then a
           1x1 conv. Ours has TWO output channels, an upstream and a downstream density map,
           so the count per direction is the integral of its map (clamped at 0 at inference:
           the published output layer has no activation).
  targets  one Gaussian (sigma --sigma px at full resolution, normalised to unit mass, cut at
           3 sigma) per crossing at (row = x_frac * H, column = frame) in the channel of its
           direction, then area-pooled by 8 so the 1/8-resolution map keeps the count.
           CVe: click frame + click x. ADFG: the reviewer's mark frame, x = the midline (the
           mark is made at the crossing); on cap-hit clips the marks stop at the reviewed
           prefix, so the loss is zeroed on columns beyond common.labelled_extent (last small
           mark + 2.5 s; --adfg-cap-mode mask, default) and crops start inside it. The
           extrapolated clip count never feeds the loss (same rule as the ADFG arms).
  loss     MSE between predicted and target density maps (CSRNet's loss), masked as above.
  crops    random windows of --crop-cols columns x the full height, --crops-per-clip per clip
           per epoch; a batch is padded to its tallest crop. Inference runs the whole image
           (padded to a multiple of 8) in one pass.
  augs     horizontal flip (time reversal) and vertical flip (beam mirror); EACH reverses the
           direction of travel, so a single flip swaps the up/dn target channels (both: no swap).
  optim    Adam, lr 1e-5 on the whole net (the paper: SGD 1e-6), batch 4, bf16 autocast, up to
           --epochs epochs, early stopping on the val bucket's clip-level nMAE (--patience).
Val / test labels follow the training set (val labelled like train, test always CVe), as in
train_density_counter and the other baselines.

Run (GPU 0):
  PYTHONNOUSERSITE=1 python baselines/density_xt/train_csrnet_xt.py \
      --trainset cve574 --seed 0 --device cuda:0
Output: results/baselines/density_xt/<trainset>_seed<seed>/
        {train_history.csv, train_log.jsonl, model_best.pt, val_predictions_final.csv,
         test_predictions_final.csv, metrics.json}; a run whose metrics.json exists is skipped.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
STRIDE = 8
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
PAD_VALUE = ((0.0 - MEAN) / STD).astype(np.float32)   # a black pixel after normalisation: padding looks like background


def xt_png(rec: dict) -> Path:
    return C.KYMO_ROOT / rec["camera"] / f"{rec['stem']}_xt.png"


def png_size(p: Path) -> tuple[int, int]:
    """(width = frames, height = beam rows) without decoding the pixels."""
    with Image.open(p) as im:
        return im.size


def pad8(n: int) -> int:
    return int(math.ceil(n / STRIDE) * STRIDE)


# ----------------------------------------------------------------------------- clips
@dataclass
class Clip:
    rec: dict
    path: Path
    W: int                  # frames (columns)
    H: int                  # beam rows
    pts: np.ndarray         # (n, 3) float32: column, row, channel (0 up / 1 dn)
    extent: int             # columns [0, extent) carry complete labels


def build_clips(recs: list[dict], label_source: str, cap_mode: str, tag: str,
                for_training: bool) -> tuple[list[Clip], dict]:
    clips: list[Clip] = []
    n_pts = n_out = n_no_extent = 0
    for rec in recs:
        p = xt_png(rec)
        if not p.exists():
            raise SystemExit(f"{tag}: no xt kymograph for {rec['stem']} ({p})")
        W, H = png_size(p)
        pts = []
        for c in C.crossings(rec, label_source):
            if not (0 <= c.frame < W) or not np.isfinite(c.x_frac):
                n_out += 1
                continue
            pts.append((c.frame, c.x_frac * H, 0.0 if c.direction == "up" else 1.0))
        extent = W
        if for_training and cap_mode == "mask":
            extent = C.labelled_extent(rec, label_source, W)
        if for_training and extent <= 0:
            n_no_extent += 1
            continue
        n_pts += len(pts)
        clips.append(Clip(rec, p, W, H, np.asarray(pts, np.float32).reshape(-1, 3), int(extent)))
    info = {"n_clips": len(clips), "n_points": n_pts, "n_points_outside_image": n_out,
            "n_clips_without_labelled_extent": n_no_extent}
    print(f"{tag}: {info}", flush=True)
    return clips, info


def load_rgb(p: Path) -> np.ndarray:
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"))                                 # (H, W, 3) uint8


def normalise(a: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 -> (3, H, W) float32, ImageNet-normalised."""
    x = (a.astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


# ----------------------------------------------------------------------------- targets
def gauss_kernel(sigma: float) -> tuple[np.ndarray, int]:
    r = int(math.ceil(3 * sigma))
    ax = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-(ax[:, None] ** 2 + ax[None, :] ** 2) / (2 * sigma ** 2))
    return (k / k.sum()).astype(np.float32), r


def density_map(pts: np.ndarray, H: int, W: int, kernel: np.ndarray, r: int) -> np.ndarray:
    """(2, H/8, W/8) target: unit-mass Gaussian per point at full resolution (H, W multiples
    of 8; points outside the image are dropped, mass cut by the border is lost), then
    area-pooled by 8 so the map's sum is still the count."""
    d = np.zeros((2, H, W), np.float32)
    for col, row, ch in pts:
        ci, ri = int(round(float(col))), int(round(float(row)))
        if not (0 <= ci < W and 0 <= ri < H):
            continue
        r0, r1 = max(ri - r, 0), min(ri + r + 1, H)
        c0, c1 = max(ci - r, 0), min(ci + r + 1, W)
        d[int(ch), r0:r1, c0:c1] += kernel[r0 - ri + r:r1 - ri + r, c0 - ci + r:c1 - ci + r]
    return d.reshape(2, H // STRIDE, STRIDE, W // STRIDE, STRIDE).sum(axis=(2, 4))


# ----------------------------------------------------------------------------- datasets
class CropSet(Dataset):
    """Random full-height crops of --crop-cols columns; one clip per item, round robin."""

    def __init__(self, clips: list[Clip], crop: int, sigma: float, n_per_epoch: int, augment: bool,
                 p_fish: float = 0.0):
        self.clips, self.crop, self.n, self.augment = clips, crop, n_per_epoch, augment
        self.p_fish = p_fish
        self.with_pts = [i for i, c in enumerate(clips) if len(c.pts)]
        self.kernel, self.r = gauss_kernel(sigma)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int):
        # point-first sampling: with probability p_fish the crop is cut around a random click of
        # a random labelled clip, otherwise it is a uniform crop of the round-robin clip. With
        # uniform crops (or a per-clip bias) most batches of this sparse set held no fish and the
        # net collapsed to all-zeros for 13 epochs; at ~50% fish crops it learns (2026-10-28).
        fish = self.p_fish > 0 and bool(self.with_pts) and random.random() < self.p_fish
        clip = self.clips[random.choice(self.with_pts)] if fish else self.clips[i % len(self.clips)]
        crop = self.crop
        hi = min(clip.W - crop, clip.extent - 1)                         # crop starts inside the extent
        if fish:
            col = float(clip.pts[random.randrange(len(clip.pts)), 0])
            start = min(max(int(round(col)) - random.randint(0, crop - 1), 0), max(hi, 0))
        else:
            start = random.randint(0, max(hi, 0))
        img = load_rgb(clip.path)[:, start:start + crop]                   # (H, w, 3)
        H, w = img.shape[:2]
        pts = clip.pts[(clip.pts[:, 0] >= start) & (clip.pts[:, 0] < start + crop)].copy()
        pts[:, 0] -= start
        mask = ((start + np.arange(0, crop, STRIDE)) < clip.extent).astype(np.float32)   # (crop/8,)
        if self.augment:
            hflip, vflip = random.random() < 0.5, random.random() < 0.5
            if hflip:                                                      # time reversal
                img = img[:, ::-1]
                pts[:, 0] = (w - 1) - pts[:, 0]
                mask = mask[::-1].copy()
            if vflip:                                                      # beam mirror
                img = img[::-1]
                pts[:, 1] = (H - 1) - pts[:, 1]
            if hflip != vflip:                                             # one flip reverses the direction of travel
                pts[:, 2] = 1.0 - pts[:, 2]
        Hp, wp = pad8(H), pad8(w)
        x = np.empty((3, Hp, wp), np.float32)
        x[:] = PAD_VALUE[:, None, None]
        x[:, :H, :w] = normalise(np.ascontiguousarray(img))
        y = density_map(pts, Hp, wp, self.kernel, self.r)
        m = np.zeros((Hp // STRIDE, wp // STRIDE), np.float32)            # (rows, cols) with real image and complete labels
        m[:(H + STRIDE - 1) // STRIDE, :len(mask)] = mask[None, :]
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)


def collate_pad(batch):
    """Pad every crop of the batch to the tallest one with black rows that the mask keeps out of
    the loss (padding with ImageNet-mean grey inside the loss stopped all learning, 2026-10-28)."""
    Hp = max(x.shape[1] for x, _, _ in batch)
    xs, ys, ms = [], [], []
    pad = torch.from_numpy(PAD_VALUE)[:, None, None]
    for x, y, m in batch:
        xp = pad.expand(3, Hp, x.shape[2]).clone()
        xp[:, :x.shape[1]] = x
        xs.append(xp)
        ys.append(F.pad(y, (0, 0, 0, Hp // STRIDE - y.shape[1])))
        ms.append(F.pad(m, (0, 0, 0, Hp // STRIDE - m.shape[0])))
    return torch.stack(xs), torch.stack(ys), torch.stack(ms)


class WholeSet(Dataset):
    """Each clip's whole xt image, padded to multiples of 8, for inference."""

    def __init__(self, clips: list[Clip]):
        self.clips = clips

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, i: int):
        clip = self.clips[i]
        img = load_rgb(clip.path)
        H, W = img.shape[:2]
        x = np.empty((3, pad8(H), pad8(W)), np.float32)
        x[:] = PAD_VALUE[:, None, None]
        x[:, :H, :W] = normalise(img)
        return torch.from_numpy(x), i


# ----------------------------------------------------------------------------- model
class CSRNet(nn.Module):
    def __init__(self, n_out: int = 2, pretrained: bool = True):
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1 if pretrained else None)
        self.frontend = vgg.features[:23]           # conv1_1 .. conv4_3 + ReLU; 3 max-pools -> stride 8
        layers: list[nn.Module] = []
        cin = 512
        for c in (512, 512, 512, 256, 128, 64):
            layers += [nn.Conv2d(cin, c, 3, padding=2, dilation=2), nn.ReLU(inplace=True)]
            cin = c
        self.backend = nn.Sequential(*layers)
        self.output = nn.Conv2d(64, n_out, 1)
        for m in list(self.backend.modules()) + [self.output]:
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.backend(self.frontend(x)))


def autocast(enabled: bool):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=enabled)


@torch.no_grad()
def predict_clips(model: nn.Module, loader: DataLoader, n_clips: int, device: str, amp: bool,
                  scale: float = 1.0) -> np.ndarray:
    model.eval()
    out = np.zeros((n_clips, 2), dtype=np.float64)
    for x, idx in loader:
        with autocast(amp):
            p = model(x.to(device, non_blocking=True))
        out[idx.numpy()] = (p.float().sum(dim=(2, 3)) / scale).clamp_min(0).cpu().numpy()
    return out


def clip_metrics(pred: np.ndarray, clips: list[Clip], label_source: str) -> dict:
    tu = [C.true_counts(c.rec, label_source)[0] for c in clips]
    td = [C.true_counts(c.rec, label_source)[1] for c in clips]
    pu, pd_ = pred[:, 0].tolist(), pred[:, 1].tolist()
    return {"nmae": C.nmae_overall(pu, tu, pd_, td), "nmne_up": C.nmne_upstream(pu, tu, pd_, td),
            "nmane": C.nmane_overall(pu, tu, pd_, td),
            "pred_total": float(pred.sum()), "true_total": float(sum(tu) + sum(td))}


def seed_worker(_: int) -> None:
    s = torch.initial_seed() % 2 ** 32
    random.seed(s)
    np.random.seed(s)


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trainset", required=True, choices=list(C.TRAINSETS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10, help="epochs without val nMAE improvement")
    ap.add_argument("--lr", type=float, default=1e-4, help="Adam; 1e-5 (CSRNet's crowd setting) did not learn here")
    ap.add_argument("--grad-clip", type=float, default=1.0, help="max gradient norm (0 = off)")
    ap.add_argument("--target-scale", type=float, default=100.0,
                    help="density targets are multiplied by this in the loss and predictions divided back "
                         "(the C3-framework LOG_PARA trick); at 1.0 with lr 1e-5 the net stayed at ~0 for 13 epochs")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--crop-cols", type=int, default=640, help="columns (frames) per training crop")
    ap.add_argument("--crops-per-clip", type=int, default=4, help="crops per train clip per epoch")
    ap.add_argument("--crops-per-epoch", type=int, default=0,
                    help="fixed crops per epoch (adfg11k: e.g. 2400); 0 = crops-per-clip x train clips")
    ap.add_argument("--sigma", type=float, default=8.0, help="Gaussian sigma, px at full resolution")
    ap.add_argument("--p-fish", type=float, default=0.5,
                    help="fraction of training crops cut around a random click of a random labelled clip (0 = uniform)")
    ap.add_argument("--augs", choices=("none", "flips"), default="flips")
    ap.add_argument("--adfg-cap-mode", choices=("mask", "keep"), default="mask")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--amp", choices=("bf16", "none"), default="bf16")
    ap.add_argument("--out-root", type=Path, default=C.RESULTS_DIR / "density_xt")
    ap.add_argument("--tag", default="", help="suffix on the run dir (default seed<seed>)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="first N clips of train, val AND test (smoke test)")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False                                   # variable image sizes
    device = args.device
    out = args.out_root / (args.trainset + "_" + (args.tag or f"seed{args.seed}"))
    if (out / "metrics.json").exists():
        print(f"{out} already has metrics.json; skipping", flush=True)
        return 0
    out.mkdir(parents=True, exist_ok=True)
    print(f"run dir {out}", flush=True)

    C.require_mount()
    records = C.load_records()
    ts = C.load_trainset(args.trainset)
    train_recs = C.bucket_records(ts, "train", records)
    val_recs = C.bucket_records(ts, "val", records)
    test_recs = C.bucket_records(ts, "test", records)
    if args.limit:
        train_recs, val_recs, test_recs = train_recs[:args.limit], val_recs[:args.limit], test_recs[:args.limit]

    tr_clips, tr_info = build_clips(train_recs, ts.label_source, args.adfg_cap_mode, "train", True)
    va_clips, _ = build_clips(val_recs, ts.label_source_for("val"), "keep", "val", False)
    te_clips, _ = build_clips(test_recs, ts.label_source_for("test"), "keep", "test", False)
    if not tr_clips or not va_clips:
        raise SystemExit("empty train or val set")

    n_per_epoch = args.crops_per_epoch or args.crops_per_clip * len(tr_clips)
    g = torch.Generator(); g.manual_seed(args.seed)
    tr_loader = DataLoader(CropSet(tr_clips, args.crop_cols, args.sigma, n_per_epoch, args.augs == "flips",
                                   args.p_fish),
                           batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                           collate_fn=collate_pad, pin_memory=True, drop_last=False, generator=g,
                           worker_init_fn=seed_worker, persistent_workers=args.workers > 0)
    ev = dict(batch_size=1, shuffle=False, num_workers=min(args.workers, 4), pin_memory=True)
    va_loader = DataLoader(WholeSet(va_clips), **ev)
    te_loader = DataLoader(WholeSet(te_clips), **ev)

    model = CSRNet(pretrained=not args.no_pretrained).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    amp = args.amp == "bf16"
    args_json = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    print(f"model: {sum(p.numel() for p in model.parameters()):,} params; "
          f"{n_per_epoch} crops / epoch, batch {args.batch_size}", flush=True)

    hist_p, log_p = out / "train_history.csv", out / "train_log.jsonl"
    with hist_p.open("w", newline="") as fh:
        csv.writer(fh).writerow(["epoch", "train_mse", "val_nmae", "val_nmne_up", "val_nmane",
                                 "val_pred_total", "val_true_total", "epoch_time_s"])
    log_p.write_text("")
    best = {"val_nmae": float("inf"), "epoch": 0}
    bad = 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tot, tot0, n = 0.0, 0.0, 0
        for x, y, m in tr_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            m = m.to(device, non_blocking=True)[:, None].expand_as(y)
            with autocast(amp):
                p = model(x)
            loss = (((p.float() - y * args.target_scale) ** 2) * m).sum() / m.sum().clamp_min(1.0)
            zero = (((y * args.target_scale) ** 2) * m).sum() / m.sum().clamp_min(1.0)   # loss of predicting 0
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:      # crops of 100+ fish give 28x the median loss; unclipped, the
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)   # spikes stalled Adam
            opt.step()
            tot += loss.item() * x.shape[0]; tot0 += zero.item() * x.shape[0]; n += x.shape[0]
        va_pred = predict_clips(model, va_loader, len(va_clips), device, amp, args.target_scale)
        vm = clip_metrics(va_pred, va_clips, ts.label_source_for("val"))
        dt = time.time() - t0
        train_mse = tot / max(n, 1)
        zero_mse = tot0 / max(n, 1)
        with hist_p.open("a", newline="") as fh:
            csv.writer(fh).writerow([epoch, f"{train_mse:.6f}", f"{vm['nmae']:.4f}", f"{vm['nmne_up']:+.4f}",
                                     f"{vm['nmane']:+.4f}", f"{vm['pred_total']:.1f}", f"{vm['true_total']:.1f}", f"{dt:.0f}"])
        with log_p.open("a") as fh:
            fh.write(json.dumps({"epoch": epoch, "train_mse": train_mse, "zero_mse": zero_mse, **{f"val_{k}": v for k, v in vm.items()},
                                 "epoch_time_s": dt}) + "\n")
        flag = ""
        if vm["nmae"] < best["val_nmae"]:
            best = {"val_nmae": vm["nmae"], "epoch": epoch}
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": vm, "args": args_json}, out / "model_best.pt")
            bad, flag = 0, " *"
        else:
            bad += 1
        print(f"epoch {epoch:3d}  train mse {train_mse:.6f} (all-zeros {zero_mse:.6f})  val nMAE {vm['nmae']:.3f} "
              f"nMNE_up {vm['nmne_up']:+.3f} nMANE {vm['nmane']:+.3f}  pred/true {vm['pred_total']:.0f}/{vm['true_total']:.0f}"
              f"  ({dt:.0f}s){flag}", flush=True)
        if bad >= args.patience:
            print(f"early stop: no val improvement for {args.patience} epochs", flush=True)
            break

    ck = torch.load(out / "model_best.pt", map_location=device, weights_only=False)   # our own file
    model.load_state_dict(ck["model"])
    print(f"best epoch {ck['epoch']} val nMAE {ck['val']['nmae']:.3f}", flush=True)

    va_pred = predict_clips(model, va_loader, len(va_clips), device, amp, args.target_scale)
    C.write_predictions(out / "val_predictions_final.csv",
                        [C.prediction_row(c.rec, p[0], p[1], ts.label_source_for("val"), n_frames=c.W)
                         for c, p in zip(va_clips, va_pred)])
    te_pred = predict_clips(model, te_loader, len(te_clips), device, amp, args.target_scale)
    rows = [C.prediction_row(c.rec, p[0], p[1], ts.label_source_for("test"), n_frames=c.W)
            for c, p in zip(te_clips, te_pred)]
    C.write_predictions(out / "test_predictions_final.csv", rows)
    C.write_metrics(out, rows, {"baseline": "CSRNet density on xt", "trainset": args.trainset,
                                "label_source": ts.label_source, "seed": args.seed,
                                "best_epoch": ck["epoch"], "best_val_nmae": ck["val"]["nmae"],
                                "n_test_scored": len(rows), "n_test_expected": len(test_recs),
                                "train_clips": tr_info, "args": args_json})
    return 0


if __name__ == "__main__":
    sys.exit(main())
