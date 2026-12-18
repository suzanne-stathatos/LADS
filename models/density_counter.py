"""Two-branch density-map fish counter (xt + yt kymograms).

Architecture (full option map in DensityCounter.__init__):

  xt kymogram  (C, H_xt, T)           Each branch is a KymographSubmodel:
        │   2D CNN + spatial pool    2D CNN + spatial pool to raw
        ▼                            features, metadata conditioning
     raw_features (feat, T)           (camera embedding + depth window),
        │   temporal conv head       then a temporal conv head. Both
        ▼                            branches end at length T (shared
     xt_embedding (embed_dim, T)      time axis); different spatial dims
                                      (H_xt≠H_yt) are handled inside
  yt kymogram  (C, H_yt, T)           each branch.
        │   (same)
        ▼
     yt_embedding (embed_dim, T)
        │
        │  view fusion — 'cross_attention' (default): the two per-timestep
        │  view tokens attend to each other; residual, then LayerNorm
        │  unless fusion_layer_norm=False (disabling it lets the fused
        │  vector's SCALE carry simultaneous-fish load). 'mlp_concat':
        │  plain channel concat.        →  view_fused (·, T)
        │
        │  optional amplitude skip (head_skip='norms'|'full'): raw-feature
        │  maps or their per-timestep L2 norms appended to the head input
        │  — raw_features is the only stage whose response scales
        │  ~linearly with the number of simultaneous fish
        │
        │  output head (head_type: mlp | cnn | rnn | transformer)
        ▼
     (n_out, T) through output_mode's final activation — 'directional'
     (2ch up/dn sigmoid, caps each frame at 1.0) or 'directional_softplus'
     (2ch, unbounded positive); 'flow' (1ch signed identity, split into
     relu(f)/relu(-f) so the public output is still (2, T)); 1ch
     'peaks'/'density' variants exist for the overfit rig.
     integrate per direction (Σ/fps) → up & dn counts; peak finding is
     a diagnostic, never the headline count.

Losses (combined in scripts/train_density_counter.py):
directional_count_loss — MSE between integrated and true per-direction
counts, linear/log mix, optionally the tolerance-band variant — plus, when
--frame-loss-weight > 0, weighted_directional_loss: per-frame MSE against
the click-time sum-of-Gaussians target (density_target_clamped; run
unclamped with softplus heads) that supervises WHERE the mass sits — plus
a total-variation regularizer.
flow_estimator arms (experiments/flow_estimator.sh) swap the count term for
net_flow_loss — the per-clip relative NET error |Δnet| / max(|net|, 1) —
optionally plus total_count_rel_loss (identification) and flow_frame_loss
against the signed Hann presence target from flow_target.
Per-clip weight combines F-cap status, camera-month agreement, and a
completeness flag (see hungarian_matching_demo.ipynb section 4/5 findings).

Evaluation is intentionally multi-scale (per-clip, per-week × camera,
per-month × camera, per-season × camera). Path A of the calibration
notebook showed that per-clip calibration can hurt seasonal MAE — the same
lesson applies to training loss vs the seasonal escapement metric that
stakeholders care about.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1]))
from paths import LADS_DATA

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


# Physical priors — Kenai kings + observed ARIS geometry
#
# Kenai 2021 target species = king salmon; protocol treats 40-75 cm as
# "small" and ≥75 cm as kings recorded throughout (see adfg_rm14_protocol
# memory). Bounding box for salmon body length:
SALMON_LENGTH_M_RANGE = (0.40, 1.40)

# Cross-config sweep of expertgt JSONs showed pixel_meter_size sits in a
# tight 0.0072–0.0075 m/px window across all 5 cameras and all range
# configurations. Treat it as an effectively-constant physical scale, but
# still expose it as metadata so the dataset resamples defensively.
CANONICAL_MPP = 0.0073  # meters per pixel target for training

# All five Kenai 2021 cameras — used for a learned camera embedding.
CAMERA_IDS = ("Channel", "LeftFar", "LeftNear", "RightFar", "RightNear")

# A 6th, catch-all camera identity. Every non-Kenai camera -- the 8 CFC26
# rivers of shift-matrix rows 7a/7b/8 -- maps here rather than to a river of
# its own. One shared "I have never seen this site" embedding is the honest
# input for a cross-site experiment: at a new deployment you would not have a
# per-river embedding to look up either. It also keeps 7b from learning eight
# site-specific representations, which would make its transfer to LAD look
# better than a genuinely new river would.
#
# CAMERA_IDS itself stays 5 long so existing Kenai checkpoints still describe
# their own table; models are built with N_CAMERAS = 6 and a checkpoint saved
# before this change is widened on load by expand_camera_embedding().
UNKNOWN_CAMERA = "unknown"
UNKNOWN_CAMERA_ID = len(CAMERA_IDS)
N_CAMERAS = len(CAMERA_IDS) + 1


def camera_index(camera: str, strict: bool = False) -> int:
    """Embedding index for a camera name.

    Anything outside CAMERA_IDS maps to UNKNOWN_CAMERA_ID. Pass strict=True
    where an unrecognised name means a bug rather than a new site (e.g. a
    typo'd LAD camera) and you want it to raise instead.
    """
    try:
        return CAMERA_IDS.index(camera)
    except ValueError:
        if strict:
            raise ValueError(
                f"camera {camera!r} is not one of CAMERA_IDS {CAMERA_IDS}"
            ) from None
        return UNKNOWN_CAMERA_ID


def expand_camera_embedding(embed: "torch.nn.Embedding",
                            policy: str = "mean") -> "torch.nn.Embedding":
    """Widen a 5-row (pre-unknown-camera) embedding to N_CAMERAS rows.

    Trained rows are copied verbatim, so behaviour on the Kenai cameras is
    bit-identical. The new row is the mean of the trained rows ("mean", the
    default -- keeps the metadata vector inside the distribution the head was
    trained on) or all zeros ("zero" -- no camera information at all).
    """
    import torch as _torch
    if policy not in ("mean", "zero"):
        raise ValueError(f"policy must be 'mean' or 'zero', got {policy!r}")
    n, dim = embed.weight.shape
    if n >= N_CAMERAS:
        return embed
    out = _torch.nn.Embedding(N_CAMERAS, dim)
    with _torch.no_grad():
        out.weight[:n] = embed.weight
        for i in range(n, N_CAMERAS):
            out.weight[i] = embed.weight.mean(0) if policy == "mean" else 0.0
    return out.to(embed.weight.device)


def adapt_state_dict(sd: dict, policy: str = "mean") -> dict:
    """Make a pre-unknown-camera checkpoint loadable into an N_CAMERAS model.

    Checkpoints saved before UNKNOWN_CAMERA existed carry 5-row camera
    embeddings; the model now has 6. Pad every camera_embed weight to
    N_CAMERAS rows, copying the trained rows verbatim so Kenai behaviour is
    unchanged. A no-op on checkpoints that are already the right width, so it
    is safe to call unconditionally before load_state_dict.
    """
    import torch as _torch
    out = dict(sd)
    for k, v in sd.items():
        if not k.endswith("camera_embed.weight"):
            continue
        if not hasattr(v, "shape") or v.dim() != 2 or v.shape[0] >= N_CAMERAS:
            continue
        n, dim = v.shape
        pad = v.mean(0, keepdim=True) if policy == "mean" else _torch.zeros(1, dim)
        out[k] = _torch.cat([v, pad.expand(N_CAMERAS - n, dim).to(v.dtype)], 0)
    return out


def pixel_meter_size_for_state_dict(sd: dict,
                                    fallback: float = CANONICAL_MPP) -> float:
    """Recover the `pixel_meter_size` that reproduces a checkpoint's kernels.

    train_density_counter.py builds the model with
    `pixel_meter_size=train_records[0]["pixel_meter_size"]` — the FIRST train
    clip's physical scale — and _make_branch sizes the branch conv kernel
    heights from it. So the architecture depends on which clip happens to sort
    first in the split, and rebuilding the model from anything but that exact
    record list raises a size mismatch on load. Every existing CFC26 checkpoint
    carries k1=55, k2=125 while the canonical 0.0073 m/px gives k2=123, so
    "just use the default" fails on all of them.

    Rather than make every caller reconstruct the original train split, read
    the kernel heights back out of the state dict and solve for a compatible
    scale. Kernels are the only thing pixel_meter_size affects, so any pmm in
    the solution set builds a bit-identical model.

    Returns `fallback` if the state dict has no recognisable branch weights.
    """
    try:
        k1 = int(sd["xt_model.branch.0.weight"].shape[2])
        k2 = int(sd["xt_model.branch.2.weight"].shape[2])
    except (KeyError, AttributeError, IndexError):
        return fallback
    if (k1, k2) == _kernels_for(fallback):
        return fallback
    lo_m, hi_m = SALMON_LENGTH_M_RANGE
    # px_min = round(lo/pmm) is monotone in pmm, so a coarse sweep over the
    # physically plausible range (0.004–0.02 m/px brackets every ARIS config
    # in the corpus by a wide margin) is enough to hit the solution set.
    for i in range(4000, 20001):
        pmm = i / 1e6
        if _kernels_for(pmm) == (k1, k2):
            return pmm
    raise ValueError(
        f"no pixel_meter_size reproduces the checkpoint's branch kernels "
        f"(k1={k1}, k2={k2}); the kernel construction in _make_branch must "
        f"have changed since it was trained")


def _kernels_for(pmm: float) -> tuple[int, int]:
    """(k1, k2) that _make_branch would build at this pixel_meter_size."""
    px_min, px_max = salmon_pixel_span(pmm)
    return (px_min | 1, ((px_min + px_max) // 2) | 1)


def salmon_pixel_span(pixel_meter_size: float) -> tuple[int, int]:
    """Return (min, max) pixel extent a salmon body occupies at this
    physical resolution. Used for kernel sizing so the network's receptive
    field brackets the expected fish scale.

    At the canonical 0.0073 m/px: 40 cm → 55 px, 140 cm → 192 px.
    """
    lo, hi = SALMON_LENGTH_M_RANGE
    return (int(round(lo / pixel_meter_size)),
            int(round(hi / pixel_meter_size)))


# Model
#
# Kept minimal on purpose. Depth, channels, and normalization are choices
# we make once we have a first baseline. What matters here is the shape.

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F  # noqa: F401
    _TORCH_OK = True
    _Module = nn.Module
except ImportError:  # allow importing this module without torch
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    _TORCH_OK = False
    _Module = object  # type: ignore


class _MeanOverHeight(_Module):
    """Collapse the height axis to 1, preserving time — a deterministic
    drop-in for nn.AdaptiveAvgPool2d((1, None)).

    Numerically identical (verified: max abs diff 2.2e-16 in float64,
    1.2e-7 in float32 — machine epsilon in both). The swap exists because
    adaptive_avg_pool2d_backward_cuda has NO deterministic CUDA kernel, so
    it silently defeated --deterministic: with warn_only=True the backward
    pass stayed nondeterministic and same-seed runs still diverged.

    Parameter-free, like the pool it replaces, so its position in the
    branch's nn.Sequential carries no state_dict keys — checkpoints trained
    before this change still load.
    """

    def forward(self, x):  # (B, C, H, T) -> (B, C, 1, T)
        return x.mean(dim=-2, keepdim=True)


def _make_branch(in_channels: int, out_channels: int,
                 pixel_meter_size: float = CANONICAL_MPP):
    """2D CNN that reduces (C, H, T) → (out_channels, T).

    Kernel sizes on the spatial (height) axis are sized to the expected
    salmon pixel span at `pixel_meter_size`. Layer 1 covers the small end
    (~40 cm smalls), later layers stack receptive field to cover kings.
    Time-axis kernel stays small so temporal resolution is preserved and
    the density head can localize peaks.

    Spatial pool at the end kills the height axis, leaving one feature
    vector per time step. Height differs between xt and yt (290 vs ~628 on
    the sample kymos), so we pool adaptively.
    """
    if not _TORCH_OK:
        raise RuntimeError("torch is required to instantiate the model; "
                           "the target/weight helpers work without it.")
    px_min, px_max = salmon_pixel_span(pixel_meter_size)
    # kernel sizes must be odd
    k1 = px_min | 1                     # small end (~55 px at canonical mpp)
    k2 = ((px_min + px_max) // 2) | 1   # mid (~124 px)
    k3 = 3                              # refine
    return nn.Sequential(
        nn.Conv2d(in_channels, 32, kernel_size=(k1, 3),
                  padding=(k1 // 2, 1)),
        nn.ReLU(inplace=True),
        nn.Conv2d(32, 64, kernel_size=(k2, 3),
                  padding=(k2 // 2, 1)),
        nn.ReLU(inplace=True),
        nn.Conv2d(64, out_channels, kernel_size=(k3, 3),
                  padding=(k3 // 2, 1)),
        nn.ReLU(inplace=True),
        # Height → 1, time preserved. Deterministic equivalent of
        # nn.AdaptiveAvgPool2d((1, None)) — see _MeanOverHeight.
        _MeanOverHeight(),
    )


# --------------------------------------------------------------------------
# Alternative per-view backbones (the backbone and fusion ablation).
#
# The salmon-scale CNN above is the paper's backbone. The ablation asks whether the
# paper's conclusions (annotation source x supervision form) survive swapping
# it for architectures with no physical prior:
#
#   vit_d128x4        ViT, dim 128, 4 blocks, 4 heads   ~0.85 M / view  (the CNN branch is 0.82 M)
#   vit_d384x12       ViT-S/16-shaped: dim 384, 12 blocks, 6 heads   ~21.4 M / view
#   convnext_d384x18  ISOTROPIC ConvNeXt (Liu et al. 2022 sec. 3.3), dim 384, 18 blocks ~21.6 M / view
#
# All three share one patchify stem on a (patch_h x patch_t) grid, fixed 2-D
# sine-cosine position codes (the ViT), a mean over the height tokens and a
# learned depthwise transposed conv that returns the time axis to the input
# frame rate, so they plug into KymographSubmodel exactly where _make_branch
# does: (B, C, H, T) -> (B, F, 1, T), ReLU'd like the CNN's last layer.
#
# The isotropic ConvNeXt is the designed control for the ViT: same stem, same
# token grid, same block count / width class, LN + GELU + 4x MLP, and ONLY the
# token-mixing operator differs (depthwise 7x7 conv vs global attention).
# vit_d384x12 vs convnext_d384x18 therefore isolates attention; vit_d128x4
# vs the CNN isolates the physical kernel prior at matched size.
#
# Patch grid. Heights are 670-1180 px (xt) and 1060-1930 px (yt) at the
# canonical 0.0073 m/px and clips run 2,600-4,200 frames at 5 fps, so a
# (64, 8) patch gives 16k tokens on the largest yt and global attention at
# dim 384 stays at ~7 TFLOP per clip, about the CNN's cost. 64 px is ~0.47 m
# (a small salmon spans ~55 px); 8 frames is 1.6 s. Sub-patch structure is
# linearly encoded by the patch embedding and decoded by the transposed conv,
# so the branch can still place a crossing within a patch.
# --------------------------------------------------------------------------

BACKBONES = ("cnn", "vit_d128x4", "vit_d384x12", "convnext_d384x18",
             "dinov2_vits14")
_BACKBONE_CFG = {
    "vit_d128x4":       dict(kind="vit",      dim=128, depth=4,  heads=4),
    "vit_d384x12":      dict(kind="vit",      dim=384, depth=12, heads=6),
    "convnext_d384x18": dict(kind="convnext", dim=384, depth=18),
    # DINOv2-pretrained variant: the ViT-S shape as DINOv2 ships it (layer scale, cls token, learned
    # 37x37 position grid, ImageNet input normalisation), so the released
    # dinov2_vits14 weights load into it (TokenBranch.load_pretrained_dinov2).
    # Same width / depth / heads / token grid as vit_d384x12: the two differ
    # only in initialisation (pretrained vs scratch) and those four details.
    "dinov2_vits14":    dict(kind="vit",      dim=384, depth=12, heads=6,
                             layer_scale=1e-5, learned_pos=37, cls_token=True,
                             input_norm="imagenet"),
}
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def pi_resize_patch_embed(w: "torch.Tensor", new_hw: tuple[int, int]) -> "torch.Tensor":
    """Resize a patch-embedding kernel (D, C, ph, pw) to a new patch shape so
    that the embedding is preserved EXACTLY under resampling: with R the
    bilinear (antialiased) resize from the new patch shape to the old one,
    the returned kernel w' = R^T w satisfies <w', y> = <w, R y> for every
    new-shape patch y, i.e. a 64x8 kymograph patch is embedded exactly as
    the pretrained model embeds its 14x14 thumbnail. (FlexiViT's pseudo-
    inverse rule, <w', B x> = <w, x> for the old->new resize B, is exact only
    when every axis is upsampled; our time axis is downsampled, 14 -> 8, so
    the adjoint form is the one that holds here.)"""
    D, C, oh, ow = w.shape
    nh, nw = new_hw
    eye = torch.eye(nh * nw, dtype=torch.float64).reshape(nh * nw, 1, 1, nh, nw)
    # column j of R = resize_to_old(e_j): R is the (old_n x new_n) matrix of the new->old resize
    R = torch.cat([F.interpolate(eye[j], size=(oh, ow), mode="bilinear",
                                 align_corners=False, antialias=True).reshape(-1, 1)
                   for j in range(nh * nw)], dim=1)                    # (old_n, new_n)
    w_flat = w.reshape(D * C, oh * ow).to(torch.float64)                # rows = kernels
    return (w_flat @ R).reshape(D, C, nh, nw).to(w.dtype)               # (w^T R)^T = R^T w


def backbone_kwargs_from_args(a: dict) -> dict:
    """DensityCounter kwargs that pick the per-view backbone, read from a
    checkpoint's saved argparse dict. Checkpoints older than the backbone ablation carry none of
    these keys and get the CNN, so every rebuild site stays backward
    compatible by spreading this in."""
    return {"backbone": a.get("backbone") or "cnn",
            "patch_h": int(a.get("patch_h") or 64),
            "patch_t": int(a.get("patch_t") or 8),
            "backbone_amp": a.get("backbone_amp") or "none"}


def _sincos_2d(h: int, w: int, dim: int, device, dtype) -> "torch.Tensor":
    """Fixed 2-D sine-cosine position code, (h*w, dim): half the channels
    encode the height index, half the time index (MAE's get_2d_sincos).
    Recomputed per forward, so any grid size (clip length, view height)
    works and no parameter depends on the training clips' sizes."""
    if dim % 4 != 0:
        raise ValueError(f"sincos dim must be a multiple of 4, got {dim}")
    d = dim // 2
    omega = torch.arange(d // 2, device=device, dtype=torch.float32) / (d // 2)
    omega = 1.0 / (10000.0 ** omega)                       # (d/2,)

    def enc(n):
        pos = torch.arange(n, device=device, dtype=torch.float32)
        out = pos[:, None] * omega[None, :]                 # (n, d/2)
        return torch.cat([out.sin(), out.cos()], dim=1)     # (n, d)

    eh = enc(h)[:, None, :].expand(h, w, d)
    ew = enc(w)[None, :, :].expand(h, w, d)
    return torch.cat([eh, ew], dim=-1).reshape(h * w, dim).to(dtype)


class _PatchStem(_Module):
    """(B, C, H, T) -> (B, D, H', T') by a strided conv over (patch_h, patch_t)
    patches; H and T are zero-padded up to a multiple of the patch first."""
    def __init__(self, in_channels: int, dim: int, patch_h: int, patch_t: int):
        super().__init__()
        self.ph, self.pt = int(patch_h), int(patch_t)
        self.proj = nn.Conv2d(in_channels, dim, kernel_size=(self.ph, self.pt),
                              stride=(self.ph, self.pt))

    def forward(self, x):
        H, T = x.shape[-2], x.shape[-1]
        pad_h, pad_t = (-H) % self.ph, (-T) % self.pt
        if pad_h or pad_t:
            x = F.pad(x, (0, pad_t, 0, pad_h))
        return self.proj(x)


class _TimeUnpatch(_Module):
    """(B, F, T') -> (B, F, T): a depthwise transposed conv learns one
    patch_t-tap upsampling kernel per channel, then crops the padding."""
    def __init__(self, channels: int, patch_t: int):
        super().__init__()
        self.up = nn.ConvTranspose1d(channels, channels, kernel_size=patch_t,
                                     stride=patch_t, groups=channels)

    def forward(self, f, T: int):
        return self.up(f)[..., :T]


class _LayerScale(_Module):
    """Per-channel residual gain (Touvron et al. 2021), as DINOv2's ls1 / ls2."""
    def __init__(self, dim: int, init: float):
        super().__init__()
        self.gamma = nn.Parameter(init * torch.ones(dim))

    def forward(self, x):
        return x * self.gamma


class _ViTBlock(_Module):
    """Pre-norm transformer block; attention through F.scaled_dot_product_attention
    so the fused kernels (no N x N matrix in memory) are used on 16k tokens.
    layer_scale=None (the from-scratch ViTs of the ablation) adds no parameters, so those
    checkpoints keep loading; a float builds DINOv2-style ls1 / ls2 gains."""
    def __init__(self, dim: int, heads: int, mlp_ratio: int = 4,
                 layer_scale: "float | None" = None, norm_eps: float = 1e-5):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        self.heads = heads
        self.n1 = nn.LayerNorm(dim, eps=norm_eps)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.n2 = nn.LayerNorm(dim, eps=norm_eps)
        self.fc1 = nn.Linear(dim, mlp_ratio * dim)
        self.fc2 = nn.Linear(mlp_ratio * dim, dim)
        self.ls1 = _LayerScale(dim, layer_scale) if layer_scale else None
        self.ls2 = _LayerScale(dim, layer_scale) if layer_scale else None

    def forward(self, x):                                  # (B, N, D)
        B, N, D = x.shape
        qkv = self.qkv(self.n1(x)).reshape(B, N, 3, self.heads, D // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)               # each (B, h, N, dh)
        a = F.scaled_dot_product_attention(q, k, v)        # (B, h, N, dh)
        a = self.proj(a.transpose(1, 2).reshape(B, N, D))
        x = x + (self.ls1(a) if self.ls1 is not None else a)
        m = self.fc2(F.gelu(self.fc1(self.n2(x))))
        return x + (self.ls2(m) if self.ls2 is not None else m)


class _ConvNeXtBlock(_Module):
    """Isotropic ConvNeXt block: depthwise 7x7 -> LN -> 4x MLP (GELU) -> layer
    scale -> residual. Token mixing is the depthwise conv; everything else
    matches _ViTBlock."""
    def __init__(self, dim: int, mlp_ratio: int = 4, layer_scale: float = 1e-6):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, mlp_ratio * dim)
        self.fc2 = nn.Linear(mlp_ratio * dim, dim)
        self.gamma = nn.Parameter(layer_scale * torch.ones(dim))

    def forward(self, x):                                  # (B, D, H', T')
        y = self.dw(x).permute(0, 2, 3, 1)                  # (B, H', T', D)
        y = self.fc2(F.gelu(self.fc1(self.norm(y))))
        return x + (self.gamma * y).permute(0, 3, 1, 2)


class TokenBranch(_Module):
    """ViT or isotropic-ConvNeXt replacement for _make_branch.

    (B, C, H, T) -> (B, out_channels, 1, T). Tokens on the (H', T') patch
    grid are mixed by `depth` blocks, LayerNormed, averaged over the height
    tokens (the token analogue of _MeanOverHeight), projected to
    out_channels, returned to T by _TimeUnpatch and ReLU'd, so downstream
    sees the same non-negative (F, T) feature map the CNN produces.
    """
    def __init__(self, in_channels: int, out_channels: int, kind: str,
                 dim: int, depth: int, heads: int = 0,
                 patch_h: int = 64, patch_t: int = 8, amp: str = "none",
                 layer_scale: "float | None" = None, learned_pos: int = 0,
                 cls_token: bool = False, input_norm: str = "none"):
        if not _TORCH_OK:
            raise RuntimeError("torch is required to instantiate TokenBranch.")
        super().__init__()
        if amp not in ("none", "bf16"):
            raise ValueError(f"amp must be 'none' or 'bf16', got {amp!r}")
        self.kind, self.dim, self.amp = kind, dim, amp
        self.stem = _PatchStem(in_channels, dim, patch_h, patch_t)
        # DINOv2 details, all off for the from-scratch backbones so their
        # parameter sets and state-dict keys are unchanged:
        #   learned_pos  side of a learned (g x g) position grid, bicubically
        #                interpolated to the clip's (H', T') token grid each
        #                forward (DINOv2's interpolate_pos_encoding); 0 = the
        #                fixed sincos code
        #   cls_token    prepend the pretrained [CLS] token (the blocks were
        #                trained with it present); dropped before pooling
        #   input_norm   'imagenet': (x - mean) / std on the three channels
        #                before the stem, the range the pretrained kernel saw
        self.pos_grid, self.has_cls, self.input_norm = int(learned_pos), bool(cls_token), input_norm
        if input_norm not in ("none", "imagenet"):
            raise ValueError(f"input_norm must be 'none' or 'imagenet', got {input_norm!r}")
        if kind == "vit":
            eps = 1e-6 if layer_scale else 1e-5
            self.blocks = nn.ModuleList(
                [_ViTBlock(dim, heads, layer_scale=layer_scale, norm_eps=eps)
                 for _ in range(depth)])
            if self.has_cls:
                self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
            if self.pos_grid:
                n_pos = self.pos_grid ** 2 + (1 if self.has_cls else 0)
                self.pos_embed = nn.Parameter(torch.zeros(1, n_pos, dim))
                nn.init.trunc_normal_(self.pos_embed, std=0.02)
        elif kind == "convnext":
            if layer_scale or learned_pos or cls_token:
                raise ValueError("layer_scale / learned_pos / cls_token are ViT-only")
            self.blocks = nn.ModuleList(
                [_ConvNeXtBlock(dim) for _ in range(depth)])
        else:
            raise ValueError(f"unknown token backbone kind: {kind!r}")
        self.norm = nn.LayerNorm(dim, eps=1e-6 if layer_scale else 1e-5)
        self.out = nn.Linear(dim, out_channels)
        self.unpatch = _TimeUnpatch(out_channels, patch_t)
        if input_norm == "imagenet":
            # persistent=False: not state-dict keys, so loading is unaffected
            self.register_buffer("in_mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1),
                                 persistent=False)
            self.register_buffer("in_std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1),
                                 persistent=False)

    def _learned_pos(self, Hp: int, Tp: int):
        """(1, Hp*Tp, D): the learned (g x g) grid resampled to the clip's token
        grid, height tokens along the grid's rows and time tokens along its
        columns; bicubic, as DINOv2 does for any image size."""
        g, D = self.pos_grid, self.dim
        pe = self.pos_embed[:, 1 if self.has_cls else 0:]                 # (1, g*g, D)
        pe = pe.reshape(1, g, g, D).permute(0, 3, 1, 2)                  # (1, D, g, g)
        pe = F.interpolate(pe, size=(Hp, Tp), mode="bicubic", align_corners=False)
        return pe.flatten(2).transpose(1, 2)                             # (1, Hp*Tp, D)

    @torch.no_grad()
    def load_pretrained_dinov2(self, path) -> dict:
        """Load a released DINOv2 ViT checkpoint (facebookresearch/dinov2
        state dict) into this branch: block / norm / cls / pos-embed weights
        verbatim, the 14x14 patch kernel resized to this branch's
        (patch_h, patch_t) by the embedding-preserving adjoint rule
        (pi_resize_patch_embed), mask_token dropped.
        The output projection and the time unpatch stay at their init: they
        have no pretrained counterpart. Returns the load report."""
        if self.kind != "vit" or not self.pos_grid or not self.has_cls:
            raise ValueError("load_pretrained_dinov2 needs the dinov2_vits14 branch layout")
        sd = torch.load(path, map_location="cpu", weights_only=True)
        new = {}
        for k, v in sd.items():
            if k == "mask_token":
                continue
            if k == "patch_embed.proj.weight":
                v = pi_resize_patch_embed(v, (self.stem.ph, self.stem.pt))
                new["stem.proj.weight"] = v
            elif k == "patch_embed.proj.bias":
                new["stem.proj.bias"] = v
            elif k.startswith("blocks."):
                k2 = (k.replace(".norm1.", ".n1.").replace(".norm2.", ".n2.")
                       .replace(".attn.qkv.", ".qkv.").replace(".attn.proj.", ".proj.")
                       .replace(".mlp.fc1.", ".fc1.").replace(".mlp.fc2.", ".fc2."))
                new[k2] = v
            else:                       # cls_token, pos_embed, norm.weight, norm.bias
                new[k] = v
        report = self.load_state_dict(new, strict=False)
        own = {"out.weight", "out.bias", "unpatch.up.weight", "unpatch.up.bias"}
        if set(report.missing_keys) != own or report.unexpected_keys:
            raise RuntimeError(f"DINOv2 weights did not map cleanly: missing "
                               f"{sorted(set(report.missing_keys) - own)}, unexpected "
                               f"{report.unexpected_keys}")
        return {"loaded": len(new), "resized_patch_kernel_from": tuple(sd["patch_embed.proj.weight"].shape[-2:]),
                "to": (self.stem.ph, self.stem.pt)}

    def forward(self, x):
        # amp='bf16': the token stack runs under bf16 autocast (on CUDA), which
        # is what lets F.scaled_dot_product_attention pick the flash kernel on
        # 16k tokens -- fp32 attention there is 4-5x slower and the gap grows
        # quadratically with clip length. The stem input and the returned
        # feature map are fp32 either way, so everything downstream (metadata
        # head, fusion, output head, losses) is untouched.
        if self.amp == "bf16" and x.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = self._tokens_to_features(x)
            return F.relu(f.float()).unsqueeze(2)          # (B, F, 1, T)
        return F.relu(self._tokens_to_features(x)).unsqueeze(2)

    def _tokens_to_features(self, x):
        """(B, C, H, T) -> (B, F, T), pre-activation."""
        T = x.shape[-1]
        if self.input_norm == "imagenet":
            x = (x - self.in_mean) / self.in_std
        z = self.stem(x)                                   # (B, D, H', T')
        B, D, Hp, Tp = z.shape
        if self.kind == "vit":
            tok = z.flatten(2).transpose(1, 2)             # (B, H'T', D)
            if self.pos_grid:
                tok = tok + self._learned_pos(Hp, Tp).to(tok.dtype)
            else:
                tok = tok + _sincos_2d(Hp, Tp, D, tok.device, tok.dtype)
            if self.has_cls:
                cls = self.cls_token + (self.pos_embed[:, :1] if self.pos_grid else 0)
                tok = torch.cat([cls.to(tok.dtype).expand(B, -1, -1), tok], dim=1)
            for blk in self.blocks:
                tok = blk(tok)
            tok = self.norm(tok)
            if self.has_cls:
                tok = tok[:, 1:]
            tok = tok.reshape(B, Hp, Tp, D)
        else:
            for blk in self.blocks:
                z = blk(z)
            tok = self.norm(z.permute(0, 2, 3, 1))         # (B, H', T', D)
        f = self.out(tok.mean(dim=1))                      # (B, T', F)
        return self.unpatch(f.transpose(1, 2), T)          # (B, F, T)


def make_backbone(backbone: str, in_channels: int, out_channels: int,
                  pixel_meter_size: float = CANONICAL_MPP,
                  patch_h: int = 64, patch_t: int = 8,
                  amp: str = "none") -> "nn.Module":
    """The per-view feature extractor for KymographSubmodel: the salmon-scale
    CNN (default, unchanged) or one of the ablation's token backbones."""
    if backbone == "cnn":
        return _make_branch(in_channels, out_channels, pixel_meter_size)
    try:
        cfg = dict(_BACKBONE_CFG[backbone])
    except KeyError:
        raise ValueError(f"unknown backbone {backbone!r}; one of {BACKBONES}")
    return TokenBranch(in_channels, out_channels, patch_h=patch_h,
                       patch_t=patch_t, amp=amp, **cfg)


class KymographSubmodel(_Module):
    """Full model for one kymogram view (xt or yt).

    Input: kymogram tensor (B, C, H, T) + metadata (camera_id, y_meter_range).
    Output: per-timestep embedding (B, embed_dim, T).

    Internally: CNN branch → metadata conditioning → temporal MLP head.
    The submodel is fully self-contained — it can be trained standalone if
    you ever want to. In the two-branch DensityCounter, two of these run in
    parallel (one for xt, one for yt) and their embeddings are fused
    downstream by a small MLP.
    """
    def __init__(self, in_channels: int = 3, feat: int = 64,
                 pixel_meter_size: float = CANONICAL_MPP,
                 n_cameras: int = N_CAMERAS,
                 camera_embed_dim: int = 8,
                 embed_dim: int = 64,
                 head_hidden: int = 64,
                 head_kernel: int = 7,
                 spatial_head: bool = False,
                 backbone: str = "cnn",
                 patch_h: int = 64, patch_t: int = 8,
                 backbone_amp: str = "none"):
        if not _TORCH_OK:
            raise RuntimeError("torch is required to instantiate KymographSubmodel.")
        super().__init__()
        if spatial_head and backbone != "cnn":
            raise ValueError("--spt-sup needs the full-height CNN feature map; "
                             f"backbone {backbone!r} has none")
        # Backbone ablation: the per-view feature extractor. 'cnn' builds exactly what every
        # earlier checkpoint trained (same module, same key names); the token
        # backbones replace it in place. See make_backbone.
        self.backbone = backbone
        self.branch = make_backbone(backbone, in_channels, feat,
                                    pixel_meter_size, patch_h, patch_t,
                                    amp=backbone_amp)

        # This submodel has its own metadata head. Two submodels (xt, yt)
        # each learn their own way to condition on camera + depth.
        self.camera_embed = nn.Embedding(n_cameras, camera_embed_dim)
        meta_dim = camera_embed_dim + 2  # y_meter_start, y_meter_stop

        # Temporal head (CNN): (F + meta_dim, T) → (embed_dim, T).
        # Kernel > 1 gives the embedding a temporal receptive field so
        # each timestep's embedding reflects a local ± half-kernel window.
        pad = head_kernel // 2
        self.head = nn.Sequential(
            nn.Conv1d(feat + meta_dim, head_hidden,
                      kernel_size=head_kernel, padding=pad),
            nn.ReLU(inplace=True),
            nn.Conv1d(head_hidden, head_hidden,
                      kernel_size=head_kernel, padding=pad),
            nn.ReLU(inplace=True),
            nn.Conv1d(head_hidden, embed_dim, kernel_size=1),
        )
        # count+xyt (--spt-sup): a per-direction spatial localiser on the FULL-HEIGHT
        # feature map, i.e. the branch output one layer before the height mean.
        # Its logits (B, 2, H, T) are softmaxed over H in the loss, so it says
        # WHERE along this view's spatial axis a crossing sits, given one is at
        # t. Built only when asked, after every other layer, so the default
        # model's parameters, init RNG draws and state_dict keys are unchanged.
        self.spatial_head = None
        if spatial_head:
            self.spatial_head = nn.Sequential(
                nn.Conv2d(feat, 32, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 2, kernel_size=1),
            )

    def forward(self, x: "torch.Tensor",
                camera_id: "torch.Tensor",
                y_meter_range: "torch.Tensor",
                return_features: bool = False):
        """x: (B, C, H, T)  camera_id: (B,) long  y_meter_range: (B, 2)."""
        spatial = None
        if self.spatial_head is not None and return_features:
            # branch[:-1] stops before _MeanOverHeight; .mean(-2) then IS that
            # layer, so f is identical to the default path's self.branch(x).
            pre = self.branch[:-1](x)                    # (B, F, H, T)
            f = pre.mean(dim=-2)                         # (B, F, T)
            spatial = self.spatial_head(pre)             # (B, 2, H, T)
        else:
            f = self.branch(x).squeeze(2)                # (B, F, T)
        T = f.shape[-1]
        cam = self.camera_embed(camera_id)               # (B, camera_embed_dim)
        meta = torch.cat([cam, y_meter_range], dim=1)    # (B, meta_dim)
        meta_bt = meta.unsqueeze(-1).expand(-1, -1, T)   # (B, meta_dim, T)
        head_input = torch.cat([f, meta_bt], dim=1)      # (B, F+meta_dim, T)
        embedding = self.head(head_input)                # (B, embed_dim, T)
        if return_features:
            out = {"raw_features": f, "head_input": head_input}
            if spatial is not None:
                out["spatial_logits"] = spatial
            return embedding, out
        return embedding


def _make_output_head(head_type: str, head_in: int, hidden: int, n_out: int,
                      final: "nn.Module",
                      cnn_kernel: int = 7,
                      rnn_layers: int = 2,
                      rnn_bidirectional: bool = True,
                      transformer_layers: int = 2,
                      transformer_heads: int = 4) -> "nn.Module":
    """Build the fusion→output head. Input (B, head_in, T), output (B, n_out, T).

    'mlp'         — stacked 1×1 Conv1d. Each timestep predicted independently
                    from its own fused feature vector. No temporal context in
                    the head itself (context lives in the submodels' Conv1d
                    heads and — if enabled — cross-attention fusion).
    'cnn'         — 1D convs with kernel_size > 1 so the head has its own
                    temporal receptive field. Cheap, translation-equivariant.
    'rnn'         — bidirectional GRU. Sequential recurrence — every timestep
                    sees a summary of the entire past (and future, if
                    bidirectional). Strong for long-range temporal structure.
    'transformer' — self-attention over the T axis. Global receptive field
                    per timestep; the model learns which other timesteps to
                    attend to instead of using a fixed kernel or recurrent
                    summary.
    """
    if head_type == "mlp":
        return nn.Sequential(
            nn.Conv1d(head_in, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, n_out, kernel_size=1),
            final,
        )
    if head_type == "cnn":
        pad = cnn_kernel // 2
        return nn.Sequential(
            nn.Conv1d(head_in, hidden, kernel_size=cnn_kernel, padding=pad),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=cnn_kernel, padding=pad),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, n_out, kernel_size=1),
            final,
        )
    if head_type == "rnn":
        return _RNNHead(head_in, hidden, n_out, final,
                        num_layers=rnn_layers,
                        bidirectional=rnn_bidirectional)
    if head_type == "transformer":
        return _TransformerHead(head_in, hidden, n_out, final,
                                num_layers=transformer_layers,
                                num_heads=transformer_heads)
    raise ValueError(f"unknown head_type: {head_type!r}")


class _RNNHead(_Module):
    """Bidirectional GRU over time, projected to n_out channels."""
    def __init__(self, head_in: int, hidden: int, n_out: int,
                 final: "nn.Module",
                 num_layers: int = 2, bidirectional: bool = True):
        super().__init__()
        self.rnn = nn.GRU(input_size=head_in, hidden_size=hidden,
                          num_layers=num_layers,
                          bidirectional=bidirectional,
                          batch_first=True)
        rnn_out = hidden * (2 if bidirectional else 1)
        self.proj = nn.Conv1d(rnn_out, n_out, kernel_size=1)
        self.final = final

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        y, _ = self.rnn(x.transpose(1, 2))   # (B, T, rnn_out)
        y = y.transpose(1, 2)                 # (B, rnn_out, T)
        return self.final(self.proj(y))


class _TransformerHead(_Module):
    """Self-attention encoder over time, projected to n_out channels."""
    def __init__(self, head_in: int, hidden: int, n_out: int,
                 final: "nn.Module",
                 num_layers: int = 2, num_heads: int = 4):
        super().__init__()
        if hidden % num_heads != 0:
            raise ValueError(
                f"transformer hidden={hidden} must be divisible by num_heads={num_heads}")
        self.in_proj = nn.Conv1d(head_in, hidden, kernel_size=1)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=num_heads,
            dim_feedforward=hidden * 4,
            batch_first=True, activation="relu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.out_proj = nn.Conv1d(hidden, n_out, kernel_size=1)
        self.final = final

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        z = self.in_proj(x).transpose(1, 2)   # (B, T, hidden)
        z = self.encoder(z)                    # (B, T, hidden)
        z = z.transpose(1, 2)                  # (B, hidden, T)
        return self.final(self.out_proj(z))


class ViewCrossAttention(_Module):
    """Per-timestep cross-attention between xt and yt view feature vectors.

    At each timestep the two views are treated as 2 tokens (each of dim F).
    Self-attention across those 2 tokens lets each token dynamically look
    at the other — the model learns which xt channel should pair with which
    yt channel to form a fused feature, without being forced into the
    fixed channel-to-channel correspondence of a Conv2d kernel.

    Shape: fx, fy each (B, F, T) → output (B, fusion_hidden, T).
    """
    def __init__(self, embed_dim: int, out_dim: int, num_heads: int = 4,
                 layer_norm: bool = True):
        if not _TORCH_OK:
            raise RuntimeError("torch is required to instantiate ViewCrossAttention.")
        super().__init__()
        assert embed_dim % num_heads == 0, \
            f"embed_dim={embed_dim} must be divisible by num_heads={num_heads}"
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, batch_first=True,
        )
        # layer_norm=False: the per-timestep LayerNorm standardizes each fused
        # vector's SCALE, so "3 fish of signal" and "1 fish of signal" leave
        # at the same magnitude — multiplicity survives only as a direction
        # change. Measured (stage_load_response.py): raw features scale 3.26x
        # at 3+ simultaneous fish, post-LN fused only 1.32x. Disabling lets
        # amplitude carry load. (LayerNorm init draws no RNG, so this flag
        # does not shift seeded init for other modules either way.)
        self.ln = nn.LayerNorm(embed_dim) if layer_norm else None
        self.out_proj = nn.Linear(embed_dim, out_dim)

    def forward(self, fx: "torch.Tensor", fy: "torch.Tensor") -> "torch.Tensor":
        # fx, fy: (B, F, T)
        B, F, T = fx.shape
        # Stack as (B, T, 2, F) — two tokens per timestep.
        tokens = torch.stack([fx, fy], dim=2).permute(0, 3, 2, 1)
        # Flatten to (B*T, 2, F) so attention runs per-timestep in parallel.
        x = tokens.reshape(B * T, 2, F)
        # Bidirectional cross-attention: each of the 2 tokens can attend
        # to both self and the other view.
        y, _ = self.attn(x, x, x)  # (B*T, 2, F)
        # Residual (+ LayerNorm unless disabled — see __init__).
        y = y + x
        if self.ln is not None:
            y = self.ln(y)
        # Aggregate 2 tokens via sum (permutation-invariant across views).
        y = y.sum(dim=1)                       # (B*T, F)
        # Project to fusion_hidden and reshape back to (B, out_dim, T).
        y = self.out_proj(y)                   # (B*T, out_dim)
        y = y.reshape(B, T, -1).permute(0, 2, 1)
        return y


class DensityCounter(_Module):
    """Two-branch density-map fish counter with camera + geometry conditioning.

    Physical priors baked in via `_make_branch(pixel_meter_size=...)` sizing
    conv kernels to the salmon body scale.

    Metadata conditioning:
      - `camera_id` (5 cameras) → learned embedding, added to fused features
        at every timestep. Lets the model absorb per-camera systematic biases
        surfaced by matching notebook §5 (Channel vs RightNear, etc.).
      - `y_meter_start`, `y_meter_stop` normalized scalars → concat with
        embedding. Different rigs image different depth windows; without
        this signal the model has to guess what part of the river it's
        seeing from image content alone.

    `fusion` selects the xt+yt combine strategy — concat / mul / avg.
    Default `concat`; try `mul` (multiplicative AND gate) as an ablation.
    """

    def __init__(self, in_channels: int = 3, feat: int = 64,
                 output_mode: str = "directional",
                 pixel_meter_size: float = CANONICAL_MPP,
                 n_cameras: int = N_CAMERAS,
                 camera_embed_dim: int = 8,
                 embed_dim: int = 64,
                 submodel_head_hidden: int = 64,
                 submodel_head_kernel: int = 7,
                 fusion_hidden: int = 64,
                 fusion_type: str = "cross_attention",
                 fusion_layer_norm: bool = True,
                 head_skip: str = "none",
                 fused_aux_head: bool = False,
                 aux_dim: int = 0,
                 aux_proj_dim: int = 32,
                 attn_heads: int = 4,
                 head_type: str = "mlp",
                 head_cnn_kernel: int = 7,
                 head_rnn_layers: int = 2,
                 head_rnn_bidirectional: bool = True,
                 head_transformer_layers: int = 2,
                 head_transformer_heads: int = 4,
                 spatial_head: bool = False,
                 backbone: str = "cnn",
                 patch_h: int = 64, patch_t: int = 8,
                 backbone_amp: str = "none"):
        """Two-submodel density counter with cross-view fusion and an
        optional raw-feature amplitude skip into the output head.

        Backbone / fusion ablation: `backbone` swaps each view's CNN
        for a ViT or isotropic ConvNeXt (make_backbone); fusion_type
        'early_concat' stacks the two views along the height axis and runs
        ONE submodel on the joint kymograph, so there is no late fusion at
        all (and no per-view embedding: mv-consistency cannot be computed).

        Architecture:

          KymographSubmodel(xt, camera_id, y_meter_range)
              →  raw_features (feat, T)  →  xt_embedding (embed_dim, T)
          KymographSubmodel(yt, camera_id, y_meter_range)
              →  raw_features (feat, T)  →  yt_embedding (embed_dim, T)

          view fusion, per fusion_type:
            'cross_attention' (default) — the two embeddings are 2 tokens
                per timestep attending to each other; residual, then
                LayerNorm unless fusion_layer_norm=False (the LN
                standardizes each timestep's scale, erasing the amplitude
                that encodes simultaneous-fish load — see ViewCrossAttention)
                →  view_fused (fusion_hidden, T)
            'mlp_concat' — plain concat  →  (2·embed_dim, T)
            'early_concat' — NO late fusion: xt and yt stacked along H,
                one submodel on the joint kymograph  →  (embed_dim, T)

          head input = view_fused, plus per head_skip:
            'none'  (default) — nothing appended
            'norms' — each view's per-timestep raw-feature L2 norm (+2, T)
            'full'  — both raw feature maps (+2·feat, T)
          The skip exists because raw_features is the only stage whose
          response scales ~linearly with simultaneous fish; the embedding
          heads and (normalized) fusion compress that amplitude away.

          output head (head_type: 'mlp' 1×1 convs — per-timestep, no
          temporal context of its own — or 'cnn'/'rnn'/'transformer',
          which add one; see _make_output_head)
              →  (n_out, T), through output_mode's final activation
              →  density prediction

        Each submodel is a full model that ingests one view of the
        kymogram AND the metadata; the two run in parallel. The gradient
        flows through both submodels (and through the skip, when enabled)
        because the head's input concatenates their outputs — standard
        PyTorch autograd.

        output_mode: 'directional' (default, 2ch sigmoid),
        'directional_softplus' (2ch softplus, unbounded positive),
        'flow' (1ch signed identity — a per-frame flow density f in
        fish/s, f>0 upstream, f<0 downstream; forward() splits it into
        (relu(f), relu(-f)) so the public output keeps the (B, 2, T)
        up/dn layout every consumer expects — see forward),
        'peaks' (1ch sigmoid), 'density' (1ch softplus).

        Loading a 'flow' checkpoint: n_out == 1, so only scripts that
        rebuild the model from the checkpoint's saved args
        (finalize_run.py, eval_checkpoint_cross_test.py,
        eval_checkpoint_on_cfc26.py, latents_browser.py) can load one;
        scripts that hardcode output_mode='directional' fail loudly on
        the head-shape mismatch (pre-existing for peaks/density too).
        """
        if not _TORCH_OK:
            raise RuntimeError("torch is required to instantiate the model.")
        super().__init__()
        self.output_mode = output_mode
        self.backbone = backbone

        # Two independent submodels — each a full CNN + metadata + head.
        # (early_concat: one joint submodel, named xt_model so the state-dict
        # key prefix and pixel_meter_size_for_state_dict stay valid; the yt
        # slot is None and forward() never touches it.)
        _sub = dict(in_channels=in_channels, feat=feat,
                    pixel_meter_size=pixel_meter_size,
                    n_cameras=n_cameras, camera_embed_dim=camera_embed_dim,
                    embed_dim=embed_dim,
                    head_hidden=submodel_head_hidden,
                    head_kernel=submodel_head_kernel,
                    spatial_head=spatial_head,
                    backbone=backbone, patch_h=patch_h, patch_t=patch_t,
                    backbone_amp=backbone_amp)
        self.xt_model = KymographSubmodel(**_sub)
        if fusion_type == "early_concat":
            if spatial_head or head_skip != "none":
                raise ValueError("early_concat has no per-view features: "
                                 "incompatible with --spt-sup / --head-skip")
            self.yt_model = None
        else:
            self.yt_model = KymographSubmodel(**_sub)

        if output_mode == "directional":
            n_out = 2
            final = nn.Sigmoid()
        elif output_mode == "directional_softplus":
            # Same 2-channel up/dn head with an unbounded positive activation.
            # Sigmoid caps each frame at 1.0, so a clip's integral is bounded
            # by its duration in seconds per direction, and bursts above
            # 1 fish/s are unrepresentable (three overlapping events already
            # need a local density of ~1.2 — see density_target_clamped).
            # Softplus removes both the ceiling and sigmoid's vanishing
            # gradient exactly where dense clips need mass pushed up.
            # Activations carry no parameters, so seeded init is bit-identical
            # to 'directional'.
            n_out = 2
            final = nn.Softplus()
        elif output_mode == "flow":
            # Signed, unbounded per-frame flow density f(t) in fish/s: the
            # model predicts FLOW, not crossings. While a fish is in view
            # |f| > 0, and its area over the fish's presence is +1 (moved
            # upstream) or -1 (downstream); a fish that goes up then back
            # down leaves a +1 lobe and a -1 lobe, net 0. One channel with
            # no activation: the sign IS the direction, so up and dn are
            # never two competing positive channels. forward() re-expresses
            # f as (relu(f), relu(-f)) so the (B, 2, T) contract holds.
            # CAVEAT: under a net-only loss only relu(f)-relu(-f) is pinned;
            # sum|f| is free, and the relu split cannot carry up AND dn mass
            # in the same frame, so the per-direction counts read off this
            # head are lower bounds under opposite-direction overlap. The
            # total_count_rel_loss companion restores identification.
            n_out = 1
            final = nn.Identity()
        elif output_mode == "peaks":
            n_out = 1
            final = nn.Sigmoid()
        elif output_mode == "density":
            n_out = 1
            final = nn.Softplus()
        else:
            raise ValueError(f"unknown output_mode: {output_mode}")
        self.n_out = n_out

        # Two ways to fuse the (xt_emb, yt_emb) pair:
        #   'cross_attention' (default) — each token dynamically looks at
        #        the other, learning cross-view correspondence.
        #   'mlp_concat' — concat then per-timestep MLP. This collapsed to
        #        output=0 on the LN_2021-06-04_030004 overfit — kept as a
        #        reference/negative-control config.
        self.fusion_type = fusion_type
        if fusion_type == "cross_attention":
            self.view_fusion = ViewCrossAttention(
                embed_dim=embed_dim, out_dim=fusion_hidden,
                num_heads=attn_heads, layer_norm=fusion_layer_norm,
            )
            head_in = fusion_hidden
        elif fusion_type == "mlp_concat":
            self.view_fusion = None
            head_in = 2 * embed_dim
        elif fusion_type == "early_concat":
            # Fusion ablation: input-level fusion. xt and yt are stacked
            # along H into one (C, H_xt + H_yt, T) kymograph and the single
            # submodel's embedding IS the fused representation.
            self.view_fusion = None
            head_in = embed_dim
        else:
            raise ValueError(f"unknown fusion_type: {fusion_type}")

        # Deep supervision on the fused stage. Every trained model so far
        # codes fish as SUPPRESSION of a bright per-camera idle pattern in
        # view_fused (bright empty water, dark under fish). That inverted
        # code works for a readout but floors at zero — once fish #1 wipes
        # the idle activity, #2 and #3 cannot push it further down, which is
        # mechanically the dense-clip amplitude ceiling. A softplus aux
        # density head trained on the frame targets can only build event
        # mass from POSITIVE-going evidence, so its gradient flips the fused
        # code to bright-at-fish with unbounded upward range.
        self.fused_aux = None
        if fused_aux_head:
            fused_ch = {"cross_attention": fusion_hidden,
                        "mlp_concat": 2 * embed_dim,
                        "early_concat": embed_dim}[fusion_type]
            self.fused_aux = nn.Sequential(
                nn.Conv1d(fused_ch, 2, kernel_size=1), nn.Softplus())

        # head_skip: bypass fusion with an amplitude path straight from the
        # per-view conv stacks, which are the ONLY stage whose response scales
        # linearly with simultaneous-fish load (3.26x at 3+; fused is 1.32x).
        #   'norms' — 2 extra channels: per-timestep L2 norm of each view's
        #             raw features (the scalar amplitude summary).
        #   'full'  — concat both views' raw feature maps (2*feat channels).
        if head_skip not in ("none", "norms", "full"):
            raise ValueError(f"unknown head_skip: {head_skip!r}")
        self.head_skip = head_skip
        if head_skip == "norms":
            head_in += 2
        elif head_skip == "full":
            head_in += 2 * feat

        # Optional per-timestep auxiliary feature stream (e.g. a frozen
        # video-encoder sequence such as DINOv2, precomputed on the model's
        # effective-fps time base and fed via the dataset's aux_root). The
        # raw aux_dim-wide vector is projected down by a learned 1x1 conv and
        # concatenated into the head input — a second skip path, parallel to
        # head_skip, for information the kymograph input may not carry at
        # all. The full-width input (not a PCA cut) is passed deliberately:
        # the stage-0 probes showed task information living in LOW-variance
        # components that variance-ranked reductions drop first; a projection
        # trained under the counting loss can keep what matters instead.
        self.aux_dim = int(aux_dim)
        if self.aux_dim > 0:
            self.aux_proj = nn.Conv1d(self.aux_dim, aux_proj_dim,
                                      kernel_size=1)
            head_in += aux_proj_dim

        # Output head refines the fused representation into the final
        # directional density prediction. `head_type` selects the family:
        # mlp | cnn | rnn | transformer. See _make_output_head docstring.
        self.head_type = head_type
        self.fusion = _make_output_head(
            head_type=head_type,
            head_in=head_in,
            hidden=fusion_hidden,
            n_out=n_out,
            final=final,
            cnn_kernel=head_cnn_kernel,
            rnn_layers=head_rnn_layers,
            rnn_bidirectional=head_rnn_bidirectional,
            transformer_layers=head_transformer_layers,
            transformer_heads=head_transformer_heads,
        )

    def load_backbone_weights(self, path) -> list[dict]:
        """Load released DINOv2 weights into every view branch (one branch
        under early_concat). Only the trainer calls this; a trained checkpoint
        carries the fine-tuned weights and rebuilds without the file."""
        reports = []
        for sub in (self.xt_model, self.yt_model):
            if sub is None:
                continue
            if not hasattr(sub.branch, "load_pretrained_dinov2"):
                raise ValueError(f"backbone {self.backbone!r} has no pretrained weights to load")
            reports.append(sub.branch.load_pretrained_dinov2(path))
        return reports

    def forward(self,
                xt: "torch.Tensor",
                yt: "torch.Tensor",
                camera_id: "torch.Tensor",
                y_meter_range: "torch.Tensor",
                return_features: bool = False,
                aux: "torch.Tensor | None" = None):
        """xt: (B, C, H_xt, T)   yt: (B, C, H_yt, T)
        camera_id: (B,) long   y_meter_range: (B, 2) normalized.
        aux: (B, aux_dim, T) auxiliary feature stream; required iff the
        model was built with aux_dim > 0, ignored otherwise.

        return_features=True returns (pred, features_dict) with:
          xt_raw_features: (B, F, T)  pre-head F-channel activations
          yt_raw_features: (B, F, T)
          xt_scalar:       (B, 1, T)  post-head 1D interpretable signal
          yt_scalar:       (B, 1, T)
          fusion_input:    (B, 2+meta_dim, T)  what the fusion head sees
          flow:            (B, T)  the signed flow density (output_mode
                           'flow' only; == pred[:, 0] - pred[:, 1])
        """
        need_feats = return_features or self.head_skip != "none"
        if self.fusion_type == "early_concat":
            # One joint kymograph: the views share T (collate pads both to
            # the batch max), so stacking along H is exact.
            joint = torch.cat([xt, yt], dim=2)               # (B, C, Hx+Hy, T)
            xt_emb = yt_emb = None
            if need_feats:
                view_fused, j_feats = self.xt_model(
                    joint, camera_id, y_meter_range, return_features=True)
            else:
                view_fused = self.xt_model(joint, camera_id, y_meter_range)
        else:
            if need_feats:
                xt_emb, xt_feats = self.xt_model(
                    xt, camera_id, y_meter_range, return_features=True)
                yt_emb, yt_feats = self.yt_model(
                    yt, camera_id, y_meter_range, return_features=True)
            else:
                xt_emb = self.xt_model(xt, camera_id, y_meter_range)
                yt_emb = self.yt_model(yt, camera_id, y_meter_range)
            # xt_emb, yt_emb: (B, embed_dim, T)

            if self.fusion_type == "cross_attention":
                view_fused = self.view_fusion(xt_emb, yt_emb)  # (B, fusion_hidden, T)
            else:  # mlp_concat
                view_fused = torch.cat([xt_emb, yt_emb], dim=1)  # (B, 2·embed_dim, T)

        # Amplitude skip: hand the head the raw-feature stage directly, so
        # load information the normalized fusion path cannot carry still
        # reaches the density prediction. See head_skip in __init__.
        if self.head_skip == "norms":
            head_input = torch.cat(
                [view_fused,
                 xt_feats["raw_features"].norm(dim=1, keepdim=True),
                 yt_feats["raw_features"].norm(dim=1, keepdim=True)], dim=1)
        elif self.head_skip == "full":
            head_input = torch.cat(
                [view_fused, xt_feats["raw_features"],
                 yt_feats["raw_features"]], dim=1)
        else:
            head_input = view_fused

        if self.aux_dim > 0:
            if aux is None:
                raise ValueError(
                    "model was built with aux_dim > 0 but forward() got "
                    "aux=None — pass the auxiliary feature stream")
            head_input = torch.cat(
                [head_input, self.aux_proj(aux[:, :, :head_input.shape[-1]])],
                dim=1)

        raw_pred = self.fusion(head_input)             # (B, n_out, T)
        if self.output_mode == "flow":
            # Signed flow f -> (up, dn) = (relu(f), relu(-f)): exactly one
            # channel is non-zero per frame and ch0 - ch1 == f exactly, so
            # flow_from_pred() recovers f and every 2-channel consumer
            # (count integration, metrics, plots) works unchanged. Written
            # as (|f| + f)/2, (|f| - f)/2 — bit-identical values — rather
            # than relu so that d(ch0 - ch1)/df == 1 at f == 0 as well
            # (relu'(0) = 0 on both branches would zero the gradient of
            # every net/flow loss at that point).
            flow = raw_pred[:, 0]                                  # (B, T)
            flow_abs = flow.abs()
            pred = torch.stack([0.5 * (flow_abs + flow),
                                0.5 * (flow_abs - flow)], dim=1)
        else:
            pred = raw_pred.squeeze(1) if self.n_out == 1 else raw_pred

        if return_features:
            if self.fusion_type == "early_concat":
                # No per-view keys on purpose: a consumer that needs
                # xt_embedding / yt_embedding (mv-consistency) must fail
                # loudly rather than silently compare a view with itself.
                out = {"joint_raw_features": j_feats["raw_features"],  # (B, F, T)
                       "view_fused": view_fused}                       # (B, embed_dim, T)
                if self.fused_aux is not None:
                    out["fused_aux_pred"] = self.fused_aux(view_fused)
                return pred, out
            out = {
                "xt_raw_features": xt_feats["raw_features"],    # (B, F, T)
                "yt_raw_features": yt_feats["raw_features"],    # (B, F, T)
                "xt_embedding": xt_emb,                          # (B, embed_dim, T)
                "yt_embedding": yt_emb,                          # (B, embed_dim, T)
                "view_fused": view_fused,                        # (B, fusion_hidden or 2*embed_dim, T)
            }
            if self.fused_aux is not None:
                out["fused_aux_pred"] = self.fused_aux(view_fused)  # (B, 2, T)
            # count+xyt (--spt-sup): per-view spatial localiser logits (B, 2, H_view, T)
            if "spatial_logits" in xt_feats:
                out["xt_spatial"] = xt_feats["spatial_logits"]
                out["yt_spatial"] = yt_feats["spatial_logits"]
            if self.output_mode == "flow":
                out["flow"] = flow                               # (B, T) signed
            return pred, out
        return pred


# --------------------------------------------------------------------------
# Error-sign head
#
# The counter's clip error is not symmetric noise: on CFC26-951 test clips it
# runs +0.2 fish on 1-fish clips and -2.8 on 8-15-fish clips, i.e. the model
# compresses toward the middle. If that sign is PREDICTABLE from what the
# network already computed, a correction is cheap. If it is not, then the
# residual is genuine variance and no post-hoc adjustment will help -- which
# is itself the answer, and worth knowing before building one.
#
# So: freeze a trained counter, throw away its count head as a *decision*
# maker, and hang an MLP off the same features that outputs over / ok / under.
# The features are pooled over time because the label is per clip.
# --------------------------------------------------------------------------


def pool_time(x: "torch.Tensor", mask: "torch.Tensor | None" = None
              ) -> "torch.Tensor":
    """(B, C, T) -> (B, 3C): masked mean, max and std over the time axis.

    Three statistics rather than a mean because the quantities that ought to
    predict an undercount are not means: MAX carries how hard the head pushed
    at its busiest instant (the saturation signature), and STD separates a
    clip with one dense burst from one with fish spread evenly. Padded frames
    are excluded -- collate_pad right-pads short clips with zeros, and a mean
    over them would read as "quiet clip" purely as a function of batch
    composition.
    """
    if mask is None:
        mean = x.mean(dim=2)
        mx = x.max(dim=2).values
        std = x.std(dim=2)
        return torch.cat([mean, mx, std], dim=1)
    m = mask.unsqueeze(1).float()                       # (B, 1, T)
    n = m.sum(dim=2).clamp(min=1.0)                     # (B, 1)
    mean = (x * m).sum(dim=2) / n
    mx = (x.masked_fill(m == 0, float("-inf"))).max(dim=2).values
    mx = torch.nan_to_num(mx, neginf=0.0)
    var = ((x - mean.unsqueeze(2)) ** 2 * m).sum(dim=2) / n
    return torch.cat([mean, mx, var.clamp(min=0).sqrt()], dim=1)


class ErrorSignHead(_Module):
    """MLP over a frozen counter's pooled features -> over / ok / under.

    in_dim is whatever the caller pools together; see
    scripts/train_error_sign.py for the two documented compositions:

      'readout'  -- only scalars derivable from the counter's OUTPUT (its own
                    predicted counts, peak rate, duration, camera). This is
                    the interpretable control. If it matches 'features', the
                    error sign is a function of the predicted count alone and
                    the correct fix is a monotone recalibration, not a head.
      'features' -- the readout scalars PLUS pooled view_fused and both raw
                    feature maps. Tests whether the backbone internally knows
                    something about its own failure that its count does not
                    expose.

    also_regress adds a second output predicting the SIGNED error in fish.
    Classification says which way to move; the regression says how far, which
    is what an actual correction needs. Trained jointly, reported separately.
    """

    def __init__(self, in_dim: int, n_classes: int = 3,
                 hidden: "Sequence[int]" = (256, 128),
                 dropout: float = 0.2, also_regress: bool = False):
        if not _TORCH_OK:
            raise RuntimeError("torch is required to instantiate the head.")
        super().__init__()
        layers: list = [nn.LayerNorm(in_dim)]
        d = in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(inplace=True),
                       nn.Dropout(dropout)]
            d = h
        self.trunk = nn.Sequential(*layers)
        self.classifier = nn.Linear(d, n_classes)
        self.regressor = nn.Linear(d, 1) if also_regress else None
        self.n_classes = n_classes

    def forward(self, feats: "torch.Tensor"):
        """feats: (B, in_dim) -> (logits (B, n_classes), signed_err (B,) | None)"""
        h = self.trunk(feats)
        logits = self.classifier(h)
        reg = self.regressor(h).squeeze(1) if self.regressor is not None else None
        return logits, reg


def error_sign_label(pred_total: float, true_total: float,
                     dead_abs: float = 0.5, dead_rel: float = 0.0,
                     n_classes: int = 3) -> int:
    """Class index for one clip: 0 = over, 1 = ok, 2 = under.

    The dead band exists because sign() is degenerate near zero -- a clip that
    is 0.02 fish short is not an undercount in any sense a human cares about,
    and labelling it 'under' feeds the head pure noise. The band is
    max(dead_abs, dead_rel * true), so it can widen with clip size: being 1
    fish short of 2 is a real miss, 1 short of 40 is not.

    n_classes=2 drops the middle and returns 0 = not-under, 1 = under, which
    is the form to use when the question is only "will it come up short".
    """
    err = float(pred_total) - float(true_total)
    band = max(float(dead_abs), float(dead_rel) * float(true_total))
    if n_classes == 2:
        return 1 if err < -band else 0
    if err > band:
        return 0
    if err < -band:
        return 2
    return 1


ERROR_SIGN_CLASSES = ("over", "ok", "under")
ERROR_SIGN_CLASSES_2 = ("not_under", "under")


def peak_target_sum_normalization(sigma_s: float, fps: float) -> float:
    """Divisor to convert `sum(peak_target)` back to event count.

    peak_target places a peak=1 Gaussian at each event. In frame units its
    integral is `σ√(2π) × fps` per (well-separated) event, so
    `sum(pred) / (σ√(2π) × fps) ≈ n_events`. Applies to directional mode's
    sigmoid outputs which use peak_target as the training target.
    """
    return float(sigma_s) * math.sqrt(2.0 * math.pi) * float(fps)


# Target density and per-clip weight

def density_target(event_times_s: Sequence[float],
                   n_frames: int, fps: float,
                   sigma_s: float | Sequence[float] = 1.0) -> np.ndarray:
    """Sum of unit-integral Gaussians centered at each event time.

    Target is a *rate* in units of 1/second. Integrating over time gives
    the event count (∑ target × dt ≈ N_events). Use with the 'density'
    output mode (softplus final activation, integrate for count).
    """
    t_frames = np.arange(n_frames)
    t_seconds = t_frames / float(fps)
    sigmas = np.broadcast_to(np.asarray(sigma_s, dtype=float),
                             (len(event_times_s),))
    density = np.zeros(n_frames, dtype=np.float32)
    for t_ev, s in zip(event_times_s, sigmas):
        density += np.exp(-0.5 * ((t_seconds - t_ev) / s) ** 2) / (
            s * np.sqrt(2 * np.pi))
    return density


def density_target_clamped(event_times_s: Sequence[float],
                           n_frames: int, fps: float,
                           sigma_s: float | Sequence[float] = 1.0,
                           clamp_max: float = 1.0) -> np.ndarray:
    """Sum-of-Gaussians density (like density_target) clipped at clamp_max.

    Motivation: density_target integrates to N (exact count via sum/fps)
    but its peak scales with local event density — 3+ tightly-clustered
    events can push it above 1.0, breaking sigmoid compatibility.

    Clamping caps the target inside sigmoid's [0, 1] range while preserving
    integrate-to-N behavior everywhere except at very tight overlaps. At
    the canonical σ=1s, the density peak for 2 events at the same instant
    is ~0.8, for 3 events it's ~1.2 (would clamp to 1.0, losing ~0.2 mass).
    """
    d = density_target(event_times_s, n_frames, fps, sigma_s)
    if clamp_max is not None:
        np.clip(d, 0.0, clamp_max, out=d)
    return d


def density_target_sum_normalization(fps: float) -> float:
    """Divisor to convert `sum(density_target)` back to event count.

    density_target integrates to 1 per event over time in seconds, so
    `sum(pred_frames)/fps ≈ n_events`. Applies to directional mode when
    density_target_clamped is the training target.
    """
    return float(fps)


def peak_target(event_times_s: Sequence[float],
                n_frames: int, fps: float,
                sigma_s: float | Sequence[float] = 1.0) -> np.ndarray:
    """Max of peak-normalized Gaussians centered at each event.

    Target ∈ [0, 1] at every timestep: exactly 1 at each event, decays
    smoothly to 0 far from events. Use with the 'peaks' output mode
    (sigmoid final activation). NMS peaks above threshold give the count.

    This is the interpretable variant: pred[t] ≈ "confidence that a
    crossing is happening at frame t". Sparser predictions are easier to
    audit than diffuse density curves that happen to integrate to the
    right total.
    """
    t_frames = np.arange(n_frames)
    t_seconds = t_frames / float(fps)
    sigmas = np.broadcast_to(np.asarray(sigma_s, dtype=float),
                             (len(event_times_s),))
    target = np.zeros(n_frames, dtype=np.float32)
    for t_ev, s in zip(event_times_s, sigmas):
        gaussian = np.exp(-0.5 * ((t_seconds - t_ev) / s) ** 2)  # peak = 1
        target = np.maximum(target, gaussian)
    return target


@dataclass
class ClipWeightInputs:
    fcap_correction_applied: int          # 0 = ADFG trustworthy, 1 = cap-hit
    camera_month_rel_err: float           # from matching notebook §5 table
    completeness_ok: bool = True          # from completeness scorer (v1: True)


def clip_weight(w: ClipWeightInputs,
                fcap_penalty: float = 0.35) -> float:
    """Per-clip loss weight ∈ [0, 1].

    - Non-cap-hit (fcap == 0): ADFG is trustworthy → base weight 1.
    - Cap-hit (fcap == 1): CVe is truth; CVe misses on dense clips are
      real → multiply by (1 - fcap_penalty).
    - Camera-month agreement: 1 / (1 + |rel_err|). Well-aligned cells → 1.0;
      cells with ±50% bias → ~0.67.
    - Completeness: hard zero if the clip is known bad (e.g. Upstream=5
      sentinel not yet re-annotated).
    """
    if not w.completeness_ok:
        return 0.0
    alpha_fcap = 1.0 if w.fcap_correction_applied == 0 else (1.0 - fcap_penalty)
    alpha_agree = 1.0 / (1.0 + abs(w.camera_month_rel_err))
    return float(alpha_fcap * alpha_agree)


def weighted_directional_loss(pred: "torch.Tensor",
                              target: "torch.Tensor",
                              clip_w: "torch.Tensor",
                              mask: "torch.Tensor | None" = None,
                              peak_threshold: float = 0.05,
                              peak_boost: float = 15.0) -> "torch.Tensor":
    """Weighted MSE across the (upstream, downstream) channels.

    pred / target: (B, 2, T) — channel 0 = upstream, channel 1 = downstream.
    clip_w: (B,). Optional mask: (B, T) for padded frames.

    Same peak-region upweighting as weighted_density_loss, applied per
    channel independently. Loss = mean over both channels.
    """
    assert pred.dim() == 3 and pred.shape[1] == 2, \
        f"directional loss expects (B, 2, T), got {tuple(pred.shape)}"
    assert target.shape == pred.shape
    err = (pred - target) ** 2                                    # (B, 2, T)
    frame_w = torch.ones_like(target)                             # (B, 2, T)
    if peak_boost != 1.0:
        frame_w = frame_w + (peak_boost - 1.0) * (target >= peak_threshold).float()
    if mask is not None:
        # mask is (B, T); broadcast across the 2 channels.
        frame_w = frame_w * mask.unsqueeze(1)
    weighted_err = err * frame_w                                  # (B, 2, T)
    # Per-clip-per-channel MSE, then mean over channels.
    denom = frame_w.sum(dim=2).clamp(min=1e-6)                    # (B, 2)
    per_clip_per_ch = weighted_err.sum(dim=2) / denom             # (B, 2)
    per_clip = per_clip_per_ch.mean(dim=1)                        # (B,)
    return (clip_w * per_clip).sum() / clip_w.sum().clamp(min=1e-6)


def directional_count_loss(pred: "torch.Tensor",
                           target: "torch.Tensor",
                           clip_w: "torch.Tensor",
                           mask: "torch.Tensor | None" = None,
                           fps: "float | torch.Tensor" = 5.0,
                           scale: str = "linear",
                           true_counts: "torch.Tensor | None" = None,
                           sigma: "torch.Tensor | None" = None,
                           tol: float = 1.0,
                           inside_weight: float = 0.25) -> "torch.Tensor":
    """MSE between predicted and actual (upstream, downstream) scalar counts.

    Integrates pred over the time axis to get per-direction counts, then
    MSEs against per-direction target counts. No per-frame alignment
    signal — the model is free to place mass anywhere along T.

    pred / target: (B, 2, T) — channel 0 = upstream, channel 1 = downstream.

    fps: scalar (applies to all samples in the batch) OR (B,) tensor for
        heterogeneous batches — different clips have different effective
        frame rates. In batched training, always pass a (B,) tensor.

    true_counts (recommended): (B, 2) tensor of *integer* CVe event
        counts. When provided, the loss compares against these exact
        ground-truth counts rather than sum(target)/fps. Prefer this —
        density_target_clamped clips overlapping Gaussians and
        systematically under-represents dense clips (a 260-click clip's
        clipped target sums to ~254). Passing true_counts removes that
        bias. `target` is still used for shape assertion and mask
        alignment.

    scale='linear' (default) — MSE(pred_count, true_count).
    sigma (B,), optional: per-clip target sd in LOG space. When given, the
        plain squared error is replaced by a tolerance-band loss —
        inside_weight * z^2 + max(0, |z| - tol)^2  with  z = err / sigma.
        Requires scale='log'. tol=1.0 puts the free zone at +-1 sigma
        (~3.2x wide); inside_weight keeps a weak gradient inside it so the
        model still centres rather than drifting anywhere in the band.

    scale='log' — MSE(log1p(pred_count), log1p(true_count)). Compresses the
        heavy right tail so a 900-fish cap-hit clip doesn't dominate the
        gradient by 100× over a 5-fish clip. Bounds pred at 0 via sigmoid,
        so log1p is safe. Report raw-count metrics separately.
    """
    assert pred.dim() == 3 and pred.shape[1] == 2, \
        f"count loss expects (B, 2, T), got {tuple(pred.shape)}"
    assert target.shape == pred.shape
    if mask is not None:
        m = mask.unsqueeze(1).float()                             # (B, 1, T)
        pred = pred * m
    if isinstance(fps, torch.Tensor):
        fps_div = fps.to(pred.device).float().view(-1, 1)         # (B, 1)
    else:
        fps_div = float(fps)
    pred_counts = pred.sum(dim=2) / fps_div                       # (B, 2)
    if true_counts is not None:
        target_counts = true_counts.to(pred.device).float()       # (B, 2)
    else:
        if mask is not None:
            target = target * m
        target_counts = target.sum(dim=2) / fps_div               # (B, 2)
    if scale == "log":
        pred_counts = torch.log1p(pred_counts.clamp(min=0))
        target_counts = torch.log1p(target_counts.clamp(min=0))
    elif scale != "linear":
        raise ValueError(f"unknown scale: {scale!r} (want 'linear' or 'log')")
    if sigma is None:
        per_clip = ((pred_counts - target_counts) ** 2).mean(dim=1)   # (B,)
    else:
        # Tolerance-band loss. sigma is the per-clip target sd in LOG space,
        # so this only makes sense with scale='log'.
        #
        #   z      = (log1p(pred) - log1p(target)) / sigma
        #   loss   = inside_weight * z^2 + max(0, |z| - tol)^2
        #
        # Inside +-tol sigma the penalty is a weak quadratic (enough to keep
        # the prediction centred, not enough to chase label noise); outside it
        # a second quadratic switches on, so error grows steeply once the
        # prediction leaves the band the target is actually consistent with.
        if scale != "log":
            raise ValueError("sigma is a log-space sd; use scale='log'")
        s_ = sigma.to(pred.device).float().view(-1, 1).clamp(min=1e-3)
        z = (pred_counts - target_counts) / s_                    # (B, 2)
        excess = (z.abs() - float(tol)).clamp(min=0.0)
        per_clip = (float(inside_weight) * z.pow(2)
                    + excess.pow(2)).mean(dim=1)                  # (B,)
    return (clip_w * per_clip).sum() / clip_w.sum().clamp(min=1e-6)


# --------------------------------------------------------------------------
# Flow estimation
#
# The flow head (DensityCounter(output_mode='flow')) predicts a SIGNED
# per-frame flow density f(t) in fish/s -- f>0 upstream, f<0 downstream --
# whose integral over one fish's presence is +1 or -1. The public output is
# still (B, 2, T) = (relu(f), relu(-f)), so the helpers below work on that
# layout and, through flow_from_pred, on the ordinary 2-channel heads too
# (there ch0 - ch1 is the net density).
#
# The headline objective is the user's formula, verbatim:
#     |(pred_up - pred_dn) - (true_up - true_dn)| / |true_up - true_dn|
# floored at rel_floor fish in the denominator because a third of CVe
# training clips have true net == 0 (263/669 on the earlier CVe split).
# --------------------------------------------------------------------------


def flow_from_pred(pred: "torch.Tensor") -> "torch.Tensor":
    """Signed flow density (B, T) from a (B, 2, T) up/dn prediction.

    pred[:, 0] - pred[:, 1]. For the flow head this is exactly the head's
    raw output f (relu(f) - relu(-f) == f); for the 2-channel heads it is
    the net density. Either way sum(.)/fps is the predicted net count.
    """
    assert pred.dim() == 3 and pred.shape[1] == 2, \
        f"flow_from_pred expects (B, 2, T), got {tuple(pred.shape)}"
    return pred[:, 0] - pred[:, 1]


def _masked_count_sum(x: "torch.Tensor", mask: "torch.Tensor | None",
                      fps: "float | torch.Tensor") -> "torch.Tensor":
    """sum_t x[b, t] / fps over unmasked frames -> (B,). fps may be a float
    or a (B,) tensor (heterogeneous effective frame rates in one batch)."""
    if mask is not None:
        x = x * mask.to(x.device).float()
    if isinstance(fps, torch.Tensor):
        fps_div = fps.to(x.device).float().view(-1)                # (B,)
    else:
        fps_div = float(fps)
    return x.sum(dim=1) / fps_div


def net_flow_loss(pred: "torch.Tensor",
                  clip_w: "torch.Tensor",
                  mask: "torch.Tensor | None" = None,
                  fps: "float | torch.Tensor" = 5.0,
                  true_counts: "torch.Tensor | None" = None,
                  rel_floor: float = 1.0) -> "torch.Tensor":
    """Per-clip relative NET count error, clip-weighted over the batch.

        pred_net = sum_t (pred[:,0] - pred[:,1]) / fps          (B,)
        true_net = true_counts[:,0] - true_counts[:,1]           (B,)
        per_clip = |pred_net - true_net| / max(|true_net|, rel_floor)
        loss     = sum(clip_w * per_clip) / sum(clip_w)

    This IS the flow-estimator objective as asked for: the error of the
    net passage relative to the true net passage. pred / mask / fps
    follow directional_count_loss' conventions (pred (B, 2, T); mask
    (B, T) bool for padded frames; fps float or (B,) tensor).
    true_counts (B, 2) integer up/dn counts is REQUIRED -- there is no
    target-density fallback because the net label is a count, not a map.

    rel_floor (default 1.0 fish): the bare formula divides by zero on
    every clip with true_net == 0, which is 263/669 CVe train clips and
    104/305 val clips. Flooring the denominator at one fish makes those
    terms plain L1 on the false net flow (|pred_net| per fish of
    hallucinated net passage) and leaves clips with |net| >= 1 exactly as
    written.

    Population weighting, stated so nobody reads it as a bug: the gradient
    each clip contributes scales with 1/max(|net|, rel_floor), so a
    1-fish clip weighs as much as a 100-fish clip's error is worth per
    100 fish. On the earlier CVe split's train clips, 87.6% of sum_i 1/max(|net_i|, 1) comes
    from the 395 clips with |net| <= 1, while the 44 clips with
    |net| >= 30 hold 72.2% of sum|net|. The trained objective is thus
    dominated by sparse clips, whereas the reported nANE (ratio of sums,
    eval_count.net_error_stats) is dominated by the dense few. That is a
    property of the requested loss, kept deliberately.

    Identification caveat: only the DIFFERENCE of the two channels enters,
    so sum|f| (the total) is unconstrained and the flow head's per-direction
    counts are lower bounds under opposite-direction overlap. Pair with
    total_count_rel_loss to pin up = (tot + net)/2 and dn = (tot - net)/2.
    """
    assert pred.dim() == 3 and pred.shape[1] == 2, \
        f"net_flow_loss expects (B, 2, T), got {tuple(pred.shape)}"
    if true_counts is None:
        raise ValueError("net_flow_loss needs true_counts (B, 2)")
    pred_net = _masked_count_sum(flow_from_pred(pred), mask, fps)   # (B,)
    tc = true_counts.to(pred.device).float()
    true_net = tc[:, 0] - tc[:, 1]                                   # (B,)
    denom = true_net.abs().clamp(min=float(rel_floor))
    per_clip = (pred_net - true_net).abs() / denom                   # (B,)
    clip_w = clip_w.to(pred.device).float()
    return (clip_w * per_clip).sum() / clip_w.sum().clamp(min=1e-6)


def total_count_rel_loss(pred: "torch.Tensor",
                         clip_w: "torch.Tensor",
                         mask: "torch.Tensor | None" = None,
                         fps: "float | torch.Tensor" = 5.0,
                         true_counts: "torch.Tensor | None" = None,
                         rel_floor: float = 1.0) -> "torch.Tensor":
    """Per-clip relative TOTAL count error -- net_flow_loss' companion.

        pred_tot = sum_t (pred[:,0] + pred[:,1]) / fps   (= sum|f|/fps for
                                                          the flow head)
        true_tot = true_up + true_dn
        per_clip = |pred_tot - true_tot| / max(true_tot, rel_floor)

    Same arguments, weighting and floor as net_flow_loss. Its purpose is
    identification: the net term alone leaves sum|f| free (a flow that
    swings +5/-5 over empty water costs nothing); adding the total pins
    both directions, up = (tot + net)/2 and dn = (tot - net)/2, which is
    what makes the flow head's up/dn counts comparable with the 2-channel
    heads' on nMAE.
    """
    assert pred.dim() == 3 and pred.shape[1] == 2, \
        f"total_count_rel_loss expects (B, 2, T), got {tuple(pred.shape)}"
    if true_counts is None:
        raise ValueError("total_count_rel_loss needs true_counts (B, 2)")
    pred_tot = _masked_count_sum(pred[:, 0] + pred[:, 1], mask, fps)  # (B,)
    tc = true_counts.to(pred.device).float()
    true_tot = tc[:, 0] + tc[:, 1]                                   # (B,)
    denom = true_tot.clamp(min=float(rel_floor))
    per_clip = (pred_tot - true_tot).abs() / denom                   # (B,)
    clip_w = clip_w.to(pred.device).float()
    return (clip_w * per_clip).sum() / clip_w.sum().clamp(min=1e-6)


# Presence-span prior for flow_target: 2 * KymographDensityDataset._TILE_HALF_S,
# the width of the repo's single-fish augmentation tile. A prior on how long
# one fish stays in view, NOT a measurement of it.
FLOW_SPAN_S_DEFAULT = 6.0


def flow_target(up_events_s: Sequence[float],
                dn_events_s: Sequence[float],
                n_frames: int, fps: float,
                span_s: float = FLOW_SPAN_S_DEFAULT,
                track_spans: "Sequence[tuple[float, float]] | None" = None
                ) -> np.ndarray:
    """Signed presence target (T,) float32 for the flow head.

    One Hann (raised-cosine) lobe per fish over its PRESENCE interval,
    signed +1 for an upstream passage and -1 for downstream:

        g(t) = sign * (2 / L) * sin^2(pi (t - a) / L)   for a < t < b,
               0 elsewhere,  L = b - a

    so an interval fully inside the clip integrates to exactly +-1 (the
    Hann has mean 1/2 over its support; the 2/L amplitude makes the area
    one fish) and peaks at 2/L. Strictly > 0 (< 0 for dn) inside the OPEN
    interval, 0 at and beyond its ends; overlapping fish add, so a fish
    that goes up and then back down is a +1 lobe followed by a -1 lobe
    with net area 0. No events -> zeros.

    Interval per event: [t - span_s/2, t + span_s/2] around the click, or,
    when `track_spans` (per-track (t_first, t_last) in seconds; CFC26
    records carry rec["track_spans"]) is given, the NARROWEST listed span
    containing t -- the fish's actual visible interval -- falling back to
    the click window when none contains it.

    Intervals cut by a clip edge are CLIPPED, not renormalised: the lobe
    keeps the same 2/L amplitude and simply loses the part outside
    [0, duration], so its area is < 1. Uniform amplitude is what an L1
    frame regression (flow_frame_loss) wants; the clip-level net/total
    terms already carry the full +1 for that fish.

    span_s: default 6 s = 2 * KymographDensityDataset._TILE_HALF_S, the
    repo's existing single-fish tile width -- a prior, not a measurement.
    """
    n_frames = int(n_frames)
    if n_frames <= 0:
        return np.zeros(0, dtype=np.float32)
    span_s = float(span_s)
    if span_s <= 0.0:
        raise ValueError(f"flow_target: span_s must be > 0, got {span_s}")
    t = np.arange(n_frames, dtype=np.float64) / float(fps)
    spans = [(float(a), float(b)) for a, b in (track_spans or [])
             if float(b) > float(a)]
    # Up and dn lobes accumulate in SEPARATE float64 buffers and combine as
    # pos - neg at the end, so flow_target(up, dn) == -flow_target(dn, up)
    # bit-for-bit (x - y is exactly -(y - x) in IEEE) and the direction
    # flip augmentation in the trainer (ft = -ft) is an exact inverse.
    lobes = {1.0: np.zeros(n_frames, dtype=np.float64),
             -1.0: np.zeros(n_frames, dtype=np.float64)}

    def _interval(t_ev: float) -> tuple[float, float]:
        best = None
        for a, b in spans:
            if a <= t_ev <= b and (best is None or (b - a) < (best[1] - best[0])):
                best = (a, b)
        if best is None:
            best = (t_ev - span_s / 2.0, t_ev + span_s / 2.0)
        return best

    for sign, events in ((1.0, up_events_s), (-1.0, dn_events_s)):
        for t_ev in events:
            a, b = _interval(float(t_ev))
            L = b - a
            inside = (t > a) & (t < b)                      # open interval
            if not inside.any():
                continue
            lobes[sign][inside] += (2.0 / L) * np.sin(
                np.pi * (t[inside] - a) / L) ** 2
    return (lobes[1.0] - lobes[-1.0]).astype(np.float32)


def flow_frame_loss(pred: "torch.Tensor",
                    flow_tgt: "torch.Tensor",
                    clip_w: "torch.Tensor",
                    mask: "torch.Tensor | None" = None) -> "torch.Tensor":
    """L1 between the signed flow flow_from_pred(pred) and flow_tgt (B, T)
    over masked frames: per-clip mean over valid frames, then the
    clip-weighted batch mean (weighted_directional_loss convention).

    L1 rather than MSE on purpose: the presence target is low-amplitude
    (peak 2/span ~ 1/3 fish/s at the 6 s prior) and MSE would square that
    into a gradient too small to move the head; L1 keeps it at unit scale
    and is the natural match for a target whose shape (the Hann prior)
    is only approximately right.
    """
    assert flow_tgt.dim() == 2, \
        f"flow_frame_loss expects flow_tgt (B, T), got {tuple(flow_tgt.shape)}"
    f = flow_from_pred(pred)                                         # (B, T)
    err = (f - flow_tgt.to(f.device).float()).abs()                  # (B, T)
    if mask is None:
        frame_w = torch.ones_like(err)
    else:
        frame_w = mask.to(f.device).float()
    per_clip = (err * frame_w).sum(dim=1) / frame_w.sum(dim=1).clamp(min=1e-6)
    clip_w = clip_w.to(f.device).float()
    return (clip_w * per_clip).sum() / clip_w.sum().clamp(min=1e-6)


# --------------------------------------------------------------------------
# Windowed counting
#
# The clip count is one integral over the whole time axis, so a clip that comes
# back 3 fish short says nothing about WHERE the mass went missing, and the
# count loss gives the model no reason to put it in the right place -- mass may
# sit anywhere along T and still score perfectly. Windowing splits that single
# integral into a partition of the time axis and scores each piece.
#
# Because the windows PARTITION [0, duration], the windowed counts always sum
# back to the clip count exactly; a single window spanning the clip reproduces
# directional_count_loss verbatim. So window width is a supervision-resolution
# knob, not a different objective, and window_seconds<=0 is the identity case.
#
# Events are assigned to windows by CROSSING TIME, a point, so no event is ever
# split across a boundary or counted twice however the edges fall. The
# ambiguity a boundary does create is in the PREDICTION: a model that spreads
# one fish's mass over several seconds loses part of it across the cut. That is
# the effect the narrow-window arms are built to measure.
# --------------------------------------------------------------------------


def tile_edges_s(n_frames: int, fps: float, window_s: float,
                 phase_s: float = 0.0) -> np.ndarray:
    """Fixed-tile window edges in SECONDS, partitioning [0, n_frames/fps].

    window_s <= 0 returns a single window covering the clip -- the identity
    case whose windowed loss equals the plain clip-level count loss.

    phase_s slides the grid right (mod window_s) and keeps a short leading
    window, so a run can jitter the tile phase per epoch and stop one fixed
    set of boundaries from always cutting the same events.
    """
    dur = float(n_frames) / float(fps)
    if window_s is None or window_s <= 0:
        return np.array([0.0, dur], dtype=np.float64)
    w = float(window_s)
    phase = float(phase_s) % w
    edges = [0.0] if phase > 0 else []
    e = phase
    while e < dur:
        edges.append(e)
        e += w
    edges.append(dur)
    return np.array(edges, dtype=np.float64)


def cluster_edges_s(spans_s: "Sequence[tuple[float, float]]", n_frames: int,
                    fps: float, gap_s: float = 0.5) -> np.ndarray:
    """Window edges from merged track-occupancy blocks -- "clusters of fish".

    spans_s: per-track (t_first, t_last) in seconds. Spans that overlap, or
    that sit within gap_s of each other, merge into one block; each block
    becomes one window and the empty water between blocks becomes its own
    window, so the result still partitions [0, duration].

    ORACLE segmentation: it reads ground-truth tracks, so it is a diagnostic
    (how well could we count if the grouping were handed to us?) and not
    something available at inference. Fixed tiles are the deployable form.
    """
    dur = float(n_frames) / float(fps)
    spans = [(max(0.0, a), min(dur, b)) for a, b in (spans_s or [])
             if b >= 0.0 and a <= dur]
    if not spans:
        return np.array([0.0, dur], dtype=np.float64)
    spans.sort()
    merged = [list(spans[0])]
    for a, b in spans[1:]:
        if a - merged[-1][1] <= gap_s:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    edges = [0.0]
    for a, b in merged:
        # Cut halfway into the preceding gap, so a crossing time that falls
        # just outside its own track's span still lands in that track's window.
        lo = (edges[-1] + a) / 2.0
        if lo > edges[-1]:
            edges.append(lo)
        if b > edges[-1]:
            edges.append(min(b, dur))
    if edges[-1] < dur:
        edges.append(dur)
    return np.array(edges, dtype=np.float64)


def window_true_counts(events: Sequence, edges_s: np.ndarray) -> np.ndarray:
    """(2, W) ground-truth counts per window; channel 0 = up, 1 = dn.

    Each event lands in the window containing its crossing time, so the
    per-window counts are integers that sum to the clip count regardless of
    where the edges fall.
    """
    W = len(edges_s) - 1
    out = np.zeros((2, W), dtype=np.float64)
    for e in events:
        ch = 0 if e.direction == "up" else 1 if e.direction == "dn" else None
        if ch is None:
            continue
        j = int(np.searchsorted(edges_s, e.t_s, side="right") - 1)
        out[ch, min(max(j, 0), W - 1)] += 1.0
    return out


def edges_to_frame_index(edges_s: np.ndarray, fps: float,
                         n_frames: int) -> np.ndarray:
    """Window edges in seconds -> (W+1,) frame indices into the time axis."""
    return np.clip(np.round(np.asarray(edges_s) * float(fps)).astype(np.int64),
                   0, int(n_frames))


def windowed_pred_counts(pred: "torch.Tensor", fps: "float | torch.Tensor",
                         edge_idx: "torch.Tensor") -> "torch.Tensor":
    """Integrate a density prediction over windows. Differentiable.

    pred:     (B, 2, T) density in fish/second
    edge_idx: (B, W+1) long frame indices, non-decreasing along W. Pad a short
              clip by repeating its last edge -- a zero-width window then
              contributes exactly 0, which `window_mask` should exclude anyway.
    returns:  (B, 2, W) predicted counts.
    """
    B, C, T = pred.shape
    csum = torch.cumsum(pred, dim=2)
    csum = torch.cat([torch.zeros(B, C, 1, dtype=pred.dtype,
                                  device=pred.device), csum], dim=2)
    idx = edge_idx.clamp(0, T).unsqueeze(1).expand(B, C, edge_idx.shape[1])
    gathered = torch.gather(csum, 2, idx)                      # (B, C, W+1)
    counts = gathered[:, :, 1:] - gathered[:, :, :-1]          # (B, C, W)
    if isinstance(fps, torch.Tensor):
        counts = counts / fps.to(pred.device).float().view(-1, 1, 1)
    else:
        counts = counts / float(fps)
    return counts


def windowed_count_loss(pred: "torch.Tensor",
                        win_true: "torch.Tensor",
                        edge_idx: "torch.Tensor",
                        win_mask: "torch.Tensor",
                        clip_w: "torch.Tensor",
                        fps: "float | torch.Tensor" = 5.0,
                        scale: str = "linear",
                        fish_weight: float = 1.0) -> "torch.Tensor":
    """MSE between predicted and true counts, per WINDOW instead of per clip.

    pred:     (B, 2, T)          win_true: (B, 2, W) integer counts
    edge_idx: (B, W+1) long      win_mask: (B, W) bool -- real windows
    clip_w:   (B,) per-clip weight, as directional_count_loss uses.

    scale='linear' -> MSE(count).  scale='log' -> MSE(log1p(count)), matching
    directional_count_loss so the same --linear-log-mix weights carry over.

    fish_weight > 1 up-weights windows that actually contain fish. With 2 s
    tiles ~75% of windows are empty, and an unweighted mean would spend most
    of its gradient asking for zero in empty water -- which is the one thing
    the counter already does well, and pushing it harder makes the
    undercount worse. Each window's weight is 1 + (fish_weight - 1) * [has fish],
    normalized per clip so the loss stays on the same scale as the clip-level
    term regardless of window width.

    Averaged over valid windows WITHIN a clip first, then over clips, so a
    finely-tiled clip does not outweigh a coarsely-tiled one.
    """
    assert pred.dim() == 3 and pred.shape[1] == 2, \
        f"windowed count loss expects (B, 2, T), got {tuple(pred.shape)}"
    win_pred = windowed_pred_counts(pred, fps, edge_idx)        # (B, 2, W)
    win_true = win_true.to(pred.device).float()
    if scale == "log":
        win_pred = torch.log1p(win_pred.clamp(min=0))
        win_true = torch.log1p(win_true.clamp(min=0))
    elif scale != "linear":
        raise ValueError(f"unknown scale: {scale!r} (want 'linear' or 'log')")
    m = win_mask.to(pred.device).float()                        # (B, W)
    if fish_weight != 1.0:
        has_fish = (win_true.sum(dim=1) > 0).float()            # (B, W)
        m = m * (1.0 + (float(fish_weight) - 1.0) * has_fish)
    sq = ((win_pred - win_true) ** 2).mean(dim=1)               # (B, W)
    per_clip = (sq * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-6)
    return (clip_w * per_clip).sum() / clip_w.sum().clamp(min=1e-6)


def weighted_density_loss(pred: "torch.Tensor",
                          target: "torch.Tensor",
                          clip_w: "torch.Tensor",
                          mask: "torch.Tensor | None" = None,
                          peak_threshold: float = 0.05,
                          peak_boost: float = 15.0) -> "torch.Tensor":
    """Per-frame-weighted, per-clip-weighted MSE on the density curve.

    For 'density' output mode. pred / target: (B, T). clip_w: (B,).

    peak_boost > 1 upweights frames where target >= peak_threshold. On a
    sparse target (most frames are background) plain MSE incentivizes
    outputting near-zero everywhere, giving the model a stable minimum at
    the wrong answer. Boosting peak frames breaks that equilibrium.

    Loss is normalized by the total per-frame weight so absolute values
    don't blow up as peak_boost changes.
    """
    err = (pred - target) ** 2                                    # (B, T)
    frame_w = torch.ones_like(target)                             # (B, T)
    if peak_boost != 1.0:
        frame_w = frame_w + (peak_boost - 1.0) * (target >= peak_threshold).float()
    if mask is not None:
        frame_w = frame_w * mask
    weighted_err = err * frame_w                                  # (B, T)
    denom = frame_w.sum(dim=1).clamp(min=1e-6)                    # (B,)
    per_clip = weighted_err.sum(dim=1) / denom                    # (B,)
    return (clip_w * per_clip).sum() / clip_w.sum().clamp(min=1e-6)


def weighted_peak_loss(pred: "torch.Tensor",
                       target: "torch.Tensor",
                       clip_w: "torch.Tensor",
                       mask: "torch.Tensor | None" = None,
                       focal_gamma: float = 2.0,
                       sparsity_weight: float = 0.02,
                       sparsity_bg_threshold: float = 0.05) -> "torch.Tensor":
    """Per-clip weighted focal-BCE + L1 sparsity on background timesteps.
    For 'peaks' output mode.

    pred: (B, T) in [0, 1]. target: (B, T) in [0, 1].
    focal_gamma: down-weight easy examples so the model works on the peaks
        that matter. Set to 0 for plain BCE.
    sparsity_weight: L1 penalty on predictions at background timesteps
        (where target < sparsity_bg_threshold). Directly pushes the model
        toward spiky outputs by penalizing "everything is a maybe" plateaus.
        Set to 0 to disable.
    """
    eps = 1e-7
    p = pred.clamp(eps, 1.0 - eps)
    # Standard BCE: -[y log p + (1 - y) log(1 - p)].
    bce = -(target * p.log() + (1.0 - target) * (1.0 - p).log())   # (B, T)
    if focal_gamma > 0:
        # Focal factor: (1 - p_t)^gamma where p_t is the probability of
        # the true class. Down-weights confidently-correct predictions.
        p_t = target * p + (1.0 - target) * (1.0 - p)
        bce = ((1.0 - p_t) ** focal_gamma) * bce

    if mask is not None:
        bce = bce * mask
        denom = mask.sum(dim=1).clamp(min=1)
        per_clip_bce = bce.sum(dim=1) / denom
    else:
        per_clip_bce = bce.mean(dim=1)
    main_loss = (clip_w * per_clip_bce).sum() / clip_w.sum().clamp(min=1e-6)

    if sparsity_weight <= 0:
        return main_loss

    # L1 on predictions where the target is background. Encourages
    # non-event timesteps to sit at ~0, so peaks stand out.
    bg = (target < sparsity_bg_threshold).float()
    if mask is not None:
        bg = bg * mask
    bg_denom = bg.sum(dim=1).clamp(min=1)
    per_clip_l1 = (pred * bg).sum(dim=1) / bg_denom
    l1_loss = (clip_w * per_clip_l1).sum() / clip_w.sum().clamp(min=1e-6)

    return main_loss + sparsity_weight * l1_loss


def count_peaks(pred: "np.ndarray | torch.Tensor",
                threshold: float = 0.4,
                min_distance_s: float = 1.0,
                fps: float = 5.0) -> tuple[int, np.ndarray, np.ndarray]:
    """NMS-based peak counting on a 1D per-timestep prediction curve.

    Returns (n_peaks, peak_times_s, peak_confidences).
    - threshold: minimum confidence for a local max to count. Callable at
        different values to sweep a precision/recall curve on a val set.
    - min_distance_s: enforced spacing between peaks (seconds). Two peaks
        closer than this get the higher-confidence one; the other is
        suppressed. Set from typical inter-crossing time.
    """
    try:
        from scipy.signal import find_peaks
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("scipy required for count_peaks") from exc
    if _TORCH_OK and isinstance(pred, torch.Tensor):
        pred = pred.detach().cpu().numpy()
    min_dist = max(1, int(round(min_distance_s * fps)))
    peaks, props = find_peaks(pred, height=threshold, distance=min_dist)
    peak_times = peaks / float(fps)
    confs = props.get("peak_heights", np.zeros(len(peaks)))
    return int(len(peaks)), peak_times, confs


# Physical metadata per clip

@dataclass
class KymographMetadata:
    camera: str                           # one of CAMERA_IDS
    pixel_meter_size: float               # spatial resolution, m/px
    y_meter_start: float                  # near-edge of imaged depth window
    y_meter_stop: float                   # far-edge of imaged depth window
    frame_rate: float                     # native fps for wall-clock alignment

    @property
    def camera_index(self) -> int:
        return CAMERA_IDS.index(self.camera)

    def y_range_normalized(self) -> tuple[float, float]:
        """Normalize (start, stop) so the model gets O(1) scalars. Range
        spans ~2m to ~33m in the observed configs; divide by 40 to land in
        [0, 1]."""
        return (self.y_meter_start / 40.0, self.y_meter_stop / 40.0)


def resample_kymograph_height(kymo: np.ndarray,
                              current_mpp: float,
                              target_mpp: float = CANONICAL_MPP) -> np.ndarray:
    """Resample the height (spatial) axis of a kymograph so pixel_meter_size
    matches `target_mpp`. Time axis is untouched.

    Kenai 2021 mpp varies only 0.0072–0.0075 across all cameras, so this
    is nearly a no-op today — but it's the right insertion point when
    future cameras or reprocessing shifts the resolution.
    """
    import cv2
    h, t = kymo.shape[:2]
    new_h = max(1, int(round(h * current_mpp / target_mpp)))
    if new_h == h:
        return kymo
    return cv2.resize(kymo, (t, new_h), interpolation=cv2.INTER_AREA)


# Dataset — sketch only, plumbing is project-specific

# Thomas cluster-process fit to CVe arrival times, per camera
# (latex/fish_stats/data/results_temporal.json, f_thomas.per_camera.<cam>.raw;
# fish_stats.pdf Table 1): SIGMA = Gaussian spread of a cluster's fish around
# its centre, wall-clock seconds; M = mean fish per cluster. RightFar has too
# few multi-fish clips for a fit and takes the pooled values. Used by the
# cluster-aware tile paste (aug_mode="cluster").
THOMAS_SIGMA_S = {"LeftNear": 2.019, "LeftFar": 6.942, "Channel": 4.338,
                  "RightNear": 2.750}
THOMAS_M = {"LeftNear": 1.73, "LeftFar": 1.18, "Channel": 2.15,
            "RightNear": 2.46}
THOMAS_SIGMA_S_POOLED = 3.249
THOMAS_M_POOLED = 1.904


class KymographDensityDataset:
    """One clip → (xt_tensor, yt_tensor, meta, target_density, clip_weight).

    Deliberately sketch-only because plumbing decisions depend on batch
    shape strategy (variable T padding vs. fixed-T subsample). Steps:

      1. Read clip metadata from Kenai_2021_Full_Season.csv AND the ARIS
         sidecar JSON for pixel_meter_size + y_meter_start/stop.
      2. Load xt PNG and yt PNG under
         $LADS_DATA/kymographs/{camera}/{stem}_{xt,yt}.png.
      3. `kymo = resample_kymograph_height(kymo, mpp, CANONICAL_MPP)` for
         each kymograph. Preserves physical scale across rigs.
      4. Load event times: for non-cap-hit use ADFG (per-event truth); for
         cap-hit use CVe (CVe-as-truth on truncated ADFG clips).
      5. `target = density_target(events, n_frames, fps, sigma_s=...)`.
         Inflate σ per event on cap-hit clips (higher label noise).
      6. `w = clip_weight(ClipWeightInputs(...))` — bakes in F-cap penalty,
         camera-month agreement from matching notebook §5, and completeness.
      7. Yield: xt tensor (C,H,T), yt tensor (C,H,T), KymographMetadata,
         target (T,), weight (scalar).

    The model's forward() takes camera_id (long tensor) and y_meter_range
    (float tensor (B, 2)) so the collate_fn should extract those from meta.
    """
    def __init__(self,
                 clip_records: list[dict],
                 kymo_root: Path,
                 target_fps: float = 5.0,
                 target_mpp: float = CANONICAL_MPP,
                 camera_month_rel_err: dict | None = None,
                 truth: str = "cve",
                 target_mode: str = "directional",
                 sigma_s_nocap: float = 1.0,
                 sigma_s_cap: float = 2.5,
                 prefix_margin_s: "float | None" = None,
                 target_clamp_max: "float | None" = 1.0,
                 camera_agnostic: bool = False,
                 geometry_agnostic: bool = False,
                 aux_root: "Path | None" = None,
                 aug_multiplier: int = 1,
                 aug_mot_root: "Path | None" = None,
                 aug_seed: int = 0,
                 flow_span_s: float = 0.0,
                 aug_mode: str = "uniform",
                 aug_donor_tol: int = -1,
                 spt_sup: bool = False):
        """clip_records: dicts from `build_clip_records()` below.
        target_fps: subsample time axis to this fps (5 Hz gives 0.2s
        localization, enough for crossings which last ~1-3s).
        target_mode:
        'directional' (default) — peak_target computed separately for up
            and dn events. Returns target as (2, T) with channel 0 = up,
            channel 1 = dn. Pair with DensityCounter(output_mode='directional')
            and weighted_directional_loss.
        'peaks' — max-of-Gaussians target in [0, 1]. Pair with
            DensityCounter(output_mode='peaks') + weighted_peak_loss.
        'density' — sum-of-Gaussians rate. Pair with output_mode='density'
            + weighted_density_loss.
        truth: 'cve' | 'adfg' | 'auto' — DEFAULT 'cve': always use CVe
        clicks as ground truth. 'adfg' always uses ADFG. 'auto' picks ADFG on
        non-cap-hit and CVe on cap-hit (the section-4 partition rule).
        camera_agnostic: map EVERY clip to one embedding slot
        (UNKNOWN_CAMERA_ID) instead of its own camera, so the camera embedding
        becomes a constant bias carrying no site information. This is what a
        model deployed at a NEW site actually has -- no per-camera row to look
        up -- and it is the only way a transfer row is measurable: with
        per-camera slots, a model trained on Kenai and tested on non-Kenai
        reads an embedding row that never received a gradient, so the number
        reflects the random init rather than transfer. Set it identically for
        train, val and test, or the same mismatch reappears.
        sigma_s_{nocap,cap}: Gaussian σ per event. Decoupled from truth
        source — chosen from `fcap_correction_applied` because that's the
        reliability indicator (CVe on cap-hit clips is likely
        under-clicked; CVe on non-cap-hit clips is well-verified).
        flow_span_s: > 0 adds "flow_target" (T,) -- the signed Hann
        presence target of flow_target() built from the same up/dn events
        as `target` (post-augmentation) and rec["track_spans"] when the
        record has them -- for flow_frame_loss on the flow head. 0
        (default) adds nothing.
        aug_mode: how tile paste places its fish. 'uniform' (default) is the
        original op. 'cluster' keeps its 1-4 count law but groups the fish
        into Thomas clusters with per-camera spread / size (THOMAS_*), draws
        each cluster's range from the camera's CVe click ranges in these
        records with offspring at the camera's near-in-time range spread, and
        makes a whole cluster downstream (xt tile flipped) with the camera's
        downstream fraction -- see _paste_cluster."""
        if not _TORCH_OK:
            raise RuntimeError("torch is required to instantiate the dataset.")
        if target_mode not in ("peaks", "density", "directional"):
            raise ValueError(f"unknown target_mode: {target_mode}")
        # Density mode = sum-of-unit-integral-Gaussians. Sum(pred)/fps ≈ count.
        # Directional mode = per-direction peak_target, shape (2, T).
        self.clips = clip_records
        self.kymo_root = Path(kymo_root)
        # count+xyt (--spt-sup): emit each crossing's (frame, direction, xt row, yt row)
        self.spt_sup = bool(spt_sup)
        self.target_fps = target_fps
        self.target_mpp = target_mpp
        self.camera_month_rel_err = camera_month_rel_err or {}
        self.truth = truth
        self.target_mode = target_mode
        self.camera_agnostic = bool(camera_agnostic)
        # geometry_agnostic zeroes y_meter_range: with camera_agnostic it
        # removes ALL camera/geometry conditioning (the universal-
        # representation variant) — the meta MLP sees only constants.
        self.geometry_agnostic = bool(geometry_agnostic)
        self.sigma_s_nocap = sigma_s_nocap
        self.sigma_s_cap = sigma_s_cap
        # frame_valid margin past the prefix end; None = 2*sigma_s_cap (the
        # frame-loss design). Count up to t_F sets it explicitly for the count integral.
        self.prefix_margin_s = prefix_margin_s
        # None = unclamped sum-of-Gaussians (peaks >1 at overlapping events).
        # Pair with an unbounded head (directional_softplus): the clamp exists
        # only to keep targets inside sigmoid's range, and it is exactly the
        # overlap mass a per-frame loss needs to teach >1 fish/s.
        self.target_clamp_max = target_clamp_max
        # Optional auxiliary per-timestep feature stream: <aux_root>/<stem>.npy
        # holding (T_aux, D) on the SAME effective-fps time base as the
        # kymograph subsample (e.g. scripts/vlm_probe_extract.py output).
        # Padded/truncated to n_frames and returned as batch key "aux".
        self.aux_root = Path(aux_root) if aux_root is not None else None
        # Kymograph-space augmentation (virtual dataset expansion). With
        # aug_multiplier=k the dataset exposes k*N items: indices < N are the
        # untouched originals; index i >= N is a DETERMINISTIC augmented
        # variant of clip i % N (RNG seeded by (aug_seed, i)), so "4x" is a
        # fixed 4N-item dataset without materializing files. Ops: max-paste
        # 1-4 real single-fish tiles from same-dims donor clips (exact +1
        # label each, click at the paste center), or surgically remove one
        # MOT track (non-crossing tracks anywhere; a crossing track only in
        # clips with <=3 up fish where the track matches exactly one click,
        # exact -1 label). Requires target_mode='directional' and truth
        # clicks that match the labels being edited (use with truth='cve').
        self.aug_multiplier = max(1, int(aug_multiplier))
        self.aug_mot_root = (Path(aug_mot_root)
                             if aug_mot_root is not None else None)
        self.aug_seed = int(aug_seed)
        if aug_mode not in ("uniform", "cluster"):
            raise ValueError(f"unknown aug_mode: {aug_mode}")
        self.aug_mode = aug_mode
        self._cluster_stats = None   # per-camera placement stats (lazy)
        # < 0: original exact-dims donor rule; >= 0: indexed donors within
        # this many px (see _donor_candidates)
        self.aug_donor_tol = int(aug_donor_tol)
        self._donor_hw = None        # donor idx -> resampled (H_xt, H_yt)
        if self.aug_multiplier > 1 and target_mode != "directional":
            raise ValueError("aug_multiplier > 1 requires directional mode")
        self._donors = None          # donor clip indices (lazy)
        self._donor_dims = {}        # donor idx -> (Hx, Hy) after resample
        self._tile_cache = {}        # donor idx -> (xt_tile, yt_tile) | None
        self._mot_idx = None         # stem -> gt.txt path (lazy)
        # Flow-head presence target span (seconds); 0 = do not emit it.
        self.flow_span_s = float(flow_span_s)

    def __len__(self) -> int:
        return len(self.clips) * self.aug_multiplier

    def _load_views(self, r: dict):
        """PNG -> resampled, fps-subsampled uint8 arrays. Returns
        (xt, yt, n_frames, effective_fps, xt_png_h, yt_png_h); the png
        heights are the PRE-resample dims (frame W and H) needed to map MOT
        boxes into row space."""
        from PIL import Image
        camera, stem = r["camera"], r["stem"]
        xt = np.array(Image.open(self.kymo_root / camera / f"{stem}_xt.png"))
        yt = np.array(Image.open(self.kymo_root / camera / f"{stem}_yt.png"))
        xt_png_h, yt_png_h = xt.shape[0], yt.shape[0]
        xt = resample_kymograph_height(xt, r["pixel_meter_size"], self.target_mpp)
        yt = resample_kymograph_height(yt, r["pixel_meter_size"], self.target_mpp)
        native_fps = float(r["frame_rate"])
        step = max(1, int(round(native_fps / self.target_fps)))
        xt = xt[:, ::step]
        yt = yt[:, ::step]
        effective_fps = native_fps / step
        n_frames = min(xt.shape[1], yt.shape[1])
        return (xt[:, :n_frames], yt[:, :n_frames], n_frames, effective_fps,
                xt_png_h, yt_png_h)

    def __getitem__(self, idx: int) -> dict:
        r = self.clips[idx % len(self.clips)]
        camera = r["camera"]
        stem = r["stem"]
        fcap_hit = int(r["fcap_correction_applied"]) == 1

        xt, yt, n_frames, effective_fps, xt_png_h, yt_png_h = \
            self._load_views(r)

        # Truth events + σ per event (heavier σ on cap-hit / CVe-as-truth).
        # Truth source: decoupled from σ. "cve_else_adfg" routes PER CLIP:
        # CVe clicks wherever the clip has them, recorded ADFG clicks
        # otherwise — the frame-target mirror of label_source
        # "cve_else_fcap" for the v2 tiered corpus.
        use_cve = (self.truth == "cve") or (self.truth == "auto" and fcap_hit) \
            or (self.truth == "cve_else_adfg" and bool(r.get("has_cve")))
        events = r["events_cve"] if use_cve else r["events_adfg"]
        # σ tied to cap-hit status regardless of truth source: cap-hit clips
        # have noisier CVe labels because of dense-clip fatigue.
        sigma_s = self.sigma_s_cap if fcap_hit else self.sigma_s_nocap
        up_events = [e.t_s for e in events if e.direction == "up"]
        dn_events = [e.t_s for e in events if e.direction == "dn"]
        aug_dup = aug_ddn = 0.0
        if idx >= len(self.clips):
            import random as _random
            rng = _random.Random(self.aug_seed * 1_000_003 + idx)
            xt, yt, up_events, dn_events, aug_dup, aug_ddn = self._augment(
                rng, r, xt, yt, list(up_events), list(dn_events),
                effective_fps, n_frames, xt_png_h, yt_png_h)
        if self.target_mode == "directional":
            # density_target_clamped: sum-of-Gaussians clipped to sigmoid's
            # [0, 1] range. sum(target) / fps ≈ n_events per direction.
            up_target = density_target_clamped(up_events, n_frames=n_frames,
                                               fps=effective_fps,
                                               sigma_s=sigma_s,
                                               clamp_max=self.target_clamp_max)
            dn_target = density_target_clamped(dn_events, n_frames=n_frames,
                                               fps=effective_fps,
                                               sigma_s=sigma_s,
                                               clamp_max=self.target_clamp_max)
            # (2, T) — dim 0: upstream, dim 1: downstream.
            target = np.stack([up_target, dn_target], axis=0)
        else:
            target_fn = peak_target if self.target_mode == "peaks" else density_target
            target = target_fn([e.t_s for e in events],
                               n_frames=n_frames,
                               fps=effective_fps,
                               sigma_s=sigma_s)

        # Weight
        rel_err = float(self.camera_month_rel_err.get(
            (camera, r["year_month"]), 0.0))
        w = clip_weight(ClipWeightInputs(
            fcap_correction_applied=int(r["fcap_correction_applied"]),
            camera_month_rel_err=rel_err,
        ))

        # → tensors. PNG is HWC uint8; permute to CHW float in [0, 1].
        xt_t = torch.from_numpy(xt).permute(2, 0, 1).float() / 255.0
        yt_t = torch.from_numpy(yt).permute(2, 0, 1).float() / 255.0
        target_t = torch.from_numpy(target)

        y_start_norm = float(r["y_meter_start"]) / 40.0
        y_stop_norm = float(r["y_meter_stop"]) / 40.0

        # Frame-loss validity. On a cap-hit clip annotated with ADFG clicks,
        # the reviewer clicked the first ~F fish then stopped (the F-cap), so
        # clicks are exhaustive ONLY up to the last click time t_F: after it,
        # absence of a click is not evidence of absence of fish, and BOTH
        # sides of a frame loss (mass at clicks / no mass elsewhere) are
        # invalid. frame_valid masks the loss to [0, t_F + 2*sigma]; the
        # extrapolated count still supervises the clip-level count loss.
        # CVe-truth clips and non-cap ADFG clips keep an all-ones mask.
        # v2_prefix_mask (set by the trainer on band / lower_bound tier
        # records) extends the cap-hit rule to RECOVERED cap-hit and
        # stopped-early clips: the CSV never flagged them, but their clicks
        # are equally non-exhaustive past the last click.
        frame_valid = np.ones(n_frames, dtype=bool)
        if not use_cve and (fcap_hit or r.get("v2_prefix_mask")):
            click_ts = [e.t_s for e in events if e.direction in ("up", "dn")]
            if click_ts:
                t_end = max(click_ts)
                # Count up to t_F (--prefix-end last_small): the small-fish review is exhaustive
                # only up to the last small mark; a king marked later must not
                # extend the window. prefix_end_s is Frame#/frame_rate, i.e. ON the
                # kymograph axis, unlike click_ts (wall-clock), so it is used as is.
                end_s = r.get("prefix_end_s")
                if end_s is not None:
                    t_end = float(end_s)
                margin = (2.0 * self.sigma_s_cap if self.prefix_margin_s is None
                          else float(self.prefix_margin_s))
                t_last = int(round((t_end + margin) * effective_fps))
                frame_valid[min(t_last + 1, n_frames):] = False
            else:
                frame_valid[:] = False   # no clicks at all: no frame signal

        out_aux = None
        if self.aux_root is not None:
            aux = np.load(self.aux_root / f"{stem}.npy").astype(np.float32)
            a = np.zeros((n_frames, aux.shape[1]), dtype=np.float32)
            L = min(n_frames, aux.shape[0])
            a[:L] = aux[:L]
            out_aux = torch.from_numpy(a.T)              # (D, T)

        # Signed presence target for the flow head, from the SAME (possibly
        # augmented) up/dn event lists that built `target`, so a pasted tile
        # or a removed track edits both targets identically.
        out_flow = None
        if self.flow_span_s > 0.0:
            out_flow = torch.from_numpy(flow_target(
                up_events, dn_events, n_frames=n_frames, fps=effective_fps,
                span_s=self.flow_span_s,
                track_spans=r.get("track_spans")))       # (T,)

        out_spt = None
        if self.spt_sup:
            out_spt = self._spt_events(r, use_cve, events, effective_fps,
                                       sigma_s, xt.shape[0], yt.shape[0],
                                       augmented=idx >= len(self.clips))

        return {
            **({"aux": out_aux} if out_aux is not None else {}),
            **({"flow_target": out_flow} if out_flow is not None else {}),
            **({"spt_events": out_spt} if out_spt is not None else {}),
            "frame_valid": torch.from_numpy(frame_valid),
            "aug_dup": torch.tensor(aug_dup, dtype=torch.float32),
            "aug_ddn": torch.tensor(aug_ddn, dtype=torch.float32),
            "xt": xt_t,                                     # (C, H_xt, T)
            "yt": yt_t,                                     # (C, H_yt, T)
            "target": target_t,                             # (T,)
            "weight": torch.tensor(w, dtype=torch.float32), # ()
            "camera_id": torch.tensor(
                UNKNOWN_CAMERA_ID if self.camera_agnostic
                else camera_index(camera),
                dtype=torch.long),
            "y_meter_range": torch.tensor(
                [0.0, 0.0] if self.geometry_agnostic
                else [y_start_norm, y_stop_norm],
                dtype=torch.float32),
            "n_frames": n_frames,
            "stem": stem,
            "camera": camera,
            "date_iso": r["date_iso"],
            "used_cve_truth": use_cve,
        }


    # ADFG marks carry slant range R (m), not pixels. Fitted on 1,772 time-matched
    # CVe/ADFG pairs over 250 non-cap-hit clips (2026-09-27): CVe y/ydim =
    # 0.023 + 0.959 * (R - y_meter_start) / (y_meter_stop - y_meter_start), r = 0.90,
    # median residual 0.023 of the height. ADFG's bearing column does not predict
    # the CVe x (r = 0.12) and does not need to: at the crossing the CVe x/xdim sits
    # at 0.50 with median deviation 0.016, so an ADFG crossing's xt row is the centre.
    _ADFG_Y_A, _ADFG_Y_B, _ADFG_X_CROSS = 0.023, 0.959, 0.5

    def _spt_events(self, r, use_cve, events, fps, sigma_s, h_xt, h_yt,
                    augmented=False):
        """(N, 5) float tensor, one row per crossing used as frame truth:
        [frame index, direction (0 up / 1 dn), xt row, yt row, temporal sigma in
        frames]. Rows are on the RESAMPLED kymograph (the fraction of the
        frame's width / height times the resampled view height, which is what
        make_kymograph_{xt,yt}.py and resample_kymograph_height preserve). A
        coordinate that is unknown is NaN and that view skips the crossing.
        Augmented items carry pasted fish of unknown position: empty."""
        if augmented:
            return torch.zeros(0, 5)
        rows = []
        if use_cve:
            xf = r.get("cve_x_frac") or [float("nan")] * len(events)
            yf = r.get("cve_range_frac") or [float("nan")] * len(events)
            for e, xfi, yfi in zip(events, xf, yf):
                if e.direction not in ("up", "dn"):
                    continue
                rows.append((e.t_s, e.direction, xfi, yfi))
        else:
            y0, y1 = float(r["y_meter_start"]), float(r["y_meter_stop"])
            for e in events:
                if e.direction not in ("up", "dn"):
                    continue
                rng = getattr(e, "range_m", None)
                # y_meter_stop < y_meter_start on every 2021 clip; the fit is
                # orientation-agnostic, so guard only against a degenerate window
                # (a `y1 > y0` guard made every ADFG yt row NaN before 2026-09-28)
                yfi = (self._ADFG_Y_A + self._ADFG_Y_B * (rng - y0) / (y1 - y0)
                       if (rng is not None and y1 != y0) else float("nan"))
                rows.append((e.t_s, e.direction, self._ADFG_X_CROSS, yfi))
        out = np.full((len(rows), 5), np.nan, dtype=np.float32)
        for i, (t_s, d, xfi, yfi) in enumerate(rows):
            out[i, 0] = t_s * fps
            out[i, 1] = 0.0 if d == "up" else 1.0
            if xfi == xfi:          # not NaN
                out[i, 2] = min(max(xfi, 0.0), 1.0) * (h_xt - 1)
            if yfi == yfi:
                out[i, 3] = min(max(yfi, 0.0), 1.0) * (h_yt - 1)
            out[i, 4] = sigma_s * fps
        return torch.from_numpy(out)

    # ---- kymograph-space augmentation internals ------------------------------
    _TILE_HALF_S = 3.0

    def _donor_indices(self) -> list:
        if self._donors is None:
            self._donors = [
                i for i, r in enumerate(self.clips)
                if int(r["fcap_correction_applied"]) == 0
                and sum(1 for e in r["events_cve"]
                        if e.direction == "up") == 1
                and not any(e.direction == "dn" for e in r["events_cve"])
            ]
        return self._donors

    def _donor_tile(self, di: int):
        """uint8 (xt_tile, yt_tile) around donor di's click, or None."""
        if di in self._tile_cache:
            return self._tile_cache[di]
        r = self.clips[di]
        xt, yt, n, fps, _, _ = self._load_views(r)
        t_click = next(e.t_s for e in r["events_cve"] if e.direction == "up")
        c = int(round(t_click * fps))
        hw = int(round(self._TILE_HALF_S * fps))
        tile = None
        if hw <= c < n - hw:
            tile = (xt[:, c - hw:c + hw].copy(), yt[:, c - hw:c + hw].copy())
        self._tile_cache[di] = tile
        self._donor_dims[di] = (xt.shape[0], yt.shape[0])
        return tile

    def _mot_path(self, stem: str):
        if self._mot_idx is None:
            self._mot_idx = {}
            if self.aug_mot_root is not None:
                for grp in self.aug_mot_root.glob("kenai-*"):
                    for d in grp.iterdir():
                        if d.is_dir() and (d / "gt.txt").exists():
                            self._mot_idx[d.name] = d / "gt.txt"
        return self._mot_idx.get(stem)

    def _augment(self, rng, r, xt, yt, up_ts, dn_ts, fps, n, W, H):
        """One augmentation op on uint8 (H,T,3) views. Returns
        (xt, yt, up_ts, dn_ts, delta_up, delta_dn). Track removal and the
        uniform paste edit upstream events only; the cluster paste can add
        downstream fish."""
        if self.aug_mot_root is not None and rng.random() < 0.3:
            out = self._remove_track(rng, r, xt, yt, up_ts, fps, n, W, H)
            if out is not None:
                return out[0], out[1], out[2], dn_ts, out[3], 0.0
        if self.aug_mode == "cluster":
            return self._paste_cluster(rng, r, xt, yt, up_ts, dn_ts, fps, n)
        # add 1-4 dims-matched single-fish tiles (max-composite)
        dims = (xt.shape[0], yt.shape[0])
        donors = self._donor_candidates(rng, dims)
        k_target = rng.randint(1, 4)
        added = 0
        tried = 0
        for di in donors:
            if added >= k_target or tried >= self._max_donor_tries(donors):
                break
            tried += 1
            tile = self._fitted_tile(di, dims)
            if tile is None:
                continue
            hw = tile[0].shape[1] // 2
            if n <= 2 * hw + 2:
                break
            c = rng.randint(hw, n - hw - 1)
            xt_t, yt_t = tile
            if rng.random() < 0.5:      # depth diversity: roll yt only
                yt_t = np.roll(yt_t, rng.randint(
                    int(0.15 * dims[1]), int(0.45 * dims[1])), axis=0)
            sl = slice(c - hw, c + hw)
            xt[:, sl] = np.maximum(xt[:, sl], xt_t)
            yt[:, sl] = np.maximum(yt[:, sl], yt_t)
            up_ts.append(c / fps)
            added += 1
        return xt, yt, up_ts, dn_ts, float(added), 0.0

    # Donor lookup. aug_donor_tol < 0 (default) is the original rule: shuffle
    # every donor, try at most 25, keep only EXACT (H_xt, H_yt) matches --
    # measured on the earlier CVe split's train clips (669 clips, 90 donors, 167 distinct
    # dims) that pastes into ~30 % of augmented items (300 measured), because heights split
    # on 1-px resampling differences and 25 random tries rarely hit a match.
    # aug_donor_tol >= 0 pre-indexes donor heights from the PNG headers and
    # tries only donors within that many px on both views, cropping or
    # zero-padding the tile rows at the far end to the clip's heights (row 0
    # stays the window start). At 2 px 96.7 % of those clips have a donor
    # (LeftNear 78 %), median 12, and ~96 % of augmented items get a paste.
    def _donor_heights(self) -> dict:
        if self._donor_hw is None:
            from PIL import Image
            out = {}
            for di in self._donor_indices():
                rec = self.clips[di]
                hs = []
                for v in ("xt", "yt"):
                    with Image.open(self.kymo_root / rec["camera"]
                                    / f"{rec['stem']}_{v}.png") as im:
                        h = im.size[1]
                    hs.append(max(1, int(round(h * rec["pixel_meter_size"]
                                               / self.target_mpp))))
                out[di] = tuple(hs)
            self._donor_hw = out
        return self._donor_hw

    def _donor_candidates(self, rng, dims) -> list:
        if self.aug_donor_tol < 0:
            donors = list(self._donor_indices())
        else:
            tol = self.aug_donor_tol
            donors = [di for di, (hx, hy) in self._donor_heights().items()
                      if abs(hx - dims[0]) <= tol and abs(hy - dims[1]) <= tol]
        rng.shuffle(donors)
        return donors

    def _max_donor_tries(self, donors) -> int:
        return 25 if self.aug_donor_tol < 0 else len(donors)

    def _fitted_tile(self, di, dims):
        """Donor di's (xt, yt) tile with row counts equal to dims, or None."""
        if self.aug_donor_tol < 0:
            known = self._donor_dims.get(di)
            if known is not None and known != dims:
                return None
            tile = self._donor_tile(di)
            if tile is None or self._donor_dims[di] != dims:
                return None
            return tile
        tile = self._donor_tile(di)
        if tile is None:
            return None
        out = []
        for arr, h in zip(tile, dims):
            if abs(arr.shape[0] - h) > self.aug_donor_tol:
                return None
            if arr.shape[0] > h:
                arr = arr[:h]
            elif arr.shape[0] < h:
                pad = np.zeros((h - arr.shape[0], *arr.shape[1:]), arr.dtype)
                arr = np.concatenate([arr, pad], axis=0)
            out.append(arr)
        return tuple(out)

    def _cluster_params(self) -> dict:
        """Per-camera placement statistics for aug_mode='cluster', computed
        from THIS dataset's records (the train split, so nothing is read from
        val/test): the CVe click range fractions, the downstream fraction, and
        the range spread of consecutive clicks < 1 s apart (median |delta|
        / 0.954 = the sd of one fish around its cluster's range). Cameras
        with < 20 values fall back to the pooled statistic."""
        if self._cluster_stats is not None:
            return self._cluster_stats
        fr, dd, n_up, n_dn = {}, {}, {}, {}
        for rec in self.clips:
            cam = rec["camera"]
            ev = rec.get("events_cve") or []
            n_up[cam] = n_up.get(cam, 0) + sum(e.direction == "up" for e in ev)
            n_dn[cam] = n_dn.get(cam, 0) + sum(e.direction == "dn" for e in ev)
            rf = rec.get("cve_range_frac")
            if rf is None or len(rf) != len(ev):
                continue
            fr.setdefault(cam, []).extend(f for f in rf if f == f)
            for (e0, f0), (e1, f1) in zip(zip(ev, rf), zip(ev[1:], rf[1:])):
                if e1.t_s - e0.t_s < 1.0 and f0 == f0 and f1 == f1:
                    dd.setdefault(cam, []).append(abs(f1 - f0))
        pooled_fr = [f for v in fr.values() for f in v]
        if not pooled_fr:
            raise ValueError("aug_mode='cluster' needs records carrying "
                             "cve_range_frac (hungarian_match.load_clip)")
        pooled_dd = [d for v in dd.values() for d in v]
        spread_pooled = (float(np.median(pooled_dd)) / 0.9539
                         if len(pooled_dd) >= 20 else 0.05)
        tu, td = sum(n_up.values()), sum(n_dn.values())
        pdn_pooled = td / max(tu + td, 1)
        stats = {"_pooled": dict(range_frac=np.asarray(pooled_fr, float),
                                 p_dn=pdn_pooled, range_sd=spread_pooled,
                                 sigma_s=THOMAS_SIGMA_S_POOLED,
                                 m=THOMAS_M_POOLED)}
        for cam in set(n_up) | set(fr):
            f = fr.get(cam) or []
            d = dd.get(cam) or []
            nu, nd = n_up.get(cam, 0), n_dn.get(cam, 0)
            stats[cam] = dict(
                range_frac=(np.asarray(f, float) if len(f) >= 20
                            else stats["_pooled"]["range_frac"]),
                p_dn=(nd / (nu + nd) if nu + nd >= 20 else pdn_pooled),
                range_sd=(float(np.median(d)) / 0.9539 if len(d) >= 20
                          else spread_pooled),
                sigma_s=THOMAS_SIGMA_S.get(cam, THOMAS_SIGMA_S_POOLED),
                m=max(THOMAS_M.get(cam, THOMAS_M_POOLED), 1.0))
        self._cluster_stats = stats
        return stats

    def _donor_range_frac(self, di: int):
        """Range fraction of donor di's single upstream click, or None."""
        rec = self.clips[di]
        rf = rec.get("cve_range_frac")
        ev = rec.get("events_cve") or []
        if rf is None or len(rf) != len(ev):
            return None
        for e, f in zip(ev, rf):
            if e.direction == "up":
                return f if f == f else None
        return None

    def _paste_cluster(self, rng, r, xt, yt, up_ts, dn_ts, fps, n):
        """Cluster-aware tile paste (aug_mode='cluster'). Same donors,
        dims matching, max-composite and 1-4 count law as the uniform paste;
        what changes is WHERE the fish go:
          time      fish i > 0 opens a new cluster w.p. 1/m_camera, else joins
                    the current one; a cluster's centre is uniform in the clip
                    and each fish sits at centre + N(0, sigma_camera) s
                    (the Thomas fit), so fish overlap and bunch as real ones do;
          range     a cluster's range is drawn from the camera's CVe click
                    ranges, each fish at that + N(0, range_sd_camera); the yt
                    tile is rolled so the donor's fish lands on it;
          direction a whole cluster is downstream w.p. the camera's train
                    downstream fraction (directions come in runs); its xt
                    tiles are flipped on the cross-range axis, which reverses
                    the crossing slope, and its clicks go to dn_ts."""
        st = self._cluster_params()
        cs = st.get(r["camera"], st["_pooled"])
        dims = (xt.shape[0], yt.shape[0])
        donors = self._donor_candidates(rng, dims)
        k_target = rng.randint(1, 4)
        plan = []
        centre = frac = 0.0
        is_dn = False
        hw0 = int(round(self._TILE_HALF_S * fps))     # a same-fps tile's half width
        span = max(n - 2 * hw0, 1)
        for i in range(k_target):
            if i == 0 or rng.random() < 1.0 / cs["m"]:
                centre = hw0 + rng.random() * span
                frac = float(cs["range_frac"][rng.randrange(len(cs["range_frac"]))])
                is_dn = rng.random() < cs["p_dn"]
            plan.append((centre + rng.gauss(0.0, cs["sigma_s"]) * fps,
                         min(max(frac + rng.gauss(0.0, cs["range_sd"]), 0.0), 1.0),
                         is_dn))
        d_up = d_dn = 0.0
        added = tried = 0
        for di in donors:
            if added >= k_target or tried >= self._max_donor_tries(donors):
                break
            tried += 1
            tile = self._fitted_tile(di, dims)
            if tile is None:
                continue
            hw = tile[0].shape[1] // 2
            if n <= 2 * hw + 2:
                break
            c_f, f, dn = plan[added]
            c = min(max(int(round(c_f)), hw), n - hw - 1)
            xt_t, yt_t = tile
            donor_f = self._donor_range_frac(di)
            if donor_f is not None:
                yt_t = np.roll(yt_t, int(round((f - donor_f) * dims[1])), axis=0)
            if dn:
                xt_t = xt_t[::-1]
            sl = slice(c - hw, c + hw)
            xt[:, sl] = np.maximum(xt[:, sl], xt_t)
            yt[:, sl] = np.maximum(yt[:, sl], yt_t)
            if dn:
                dn_ts.append(c / fps)
                d_dn += 1.0
            else:
                up_ts.append(c / fps)
                d_up += 1.0
            added += 1
        return xt, yt, up_ts, dn_ts, d_up, d_dn

    def _remove_track(self, rng, r, xt, yt, up_ts, fps, n, W, H):
        """Surgically erase one MOT track (pixels of other tracks protected).
        Non-crossing tracks: no label change. Crossing tracks: only in
        clips with <=3 up fish where the track spans exactly one click."""
        gt = self._mot_path(r["stem"])
        if gt is None:
            return None
        native = float(r["frame_rate"])
        step = max(1, int(round(native / self.target_fps)))
        tracks = {}
        for line in gt.read_text().splitlines():
            parts = line.strip().split(",")
            if len(parts) >= 6:
                tracks.setdefault(int(float(parts[1])), []).append(
                    tuple(float(v) for v in parts[:6]))
        tracks = {k: sorted(v) for k, v in tracks.items() if len(v) >= 5}
        if not tracks:
            return None
        eligible = []
        for tid, boxes in tracks.items():
            t0 = (boxes[0][0] - 1) / native
            t1 = (boxes[-1][0] - 1) / native
            inside = [u for u in up_ts if t0 - 0.5 <= u <= t1 + 0.5]
            if not inside:
                eligible.append((tid, None))
            elif len(inside) == 1 and len(up_ts) <= 3:
                eligible.append((tid, inside[0]))
        if not eligible:
            return None
        tid, click = eligible[rng.randrange(len(eligible))]
        Hx, Hy = xt.shape[0], yt.shape[0]
        kill_x = np.zeros((Hx, n), dtype=bool)
        kill_y = np.zeros((Hy, n), dtype=bool)
        keep_x = np.zeros((Hx, n), dtype=bool)
        keep_y = np.zeros((Hy, n), dtype=bool)
        for t2, boxes in tracks.items():
            tx, ty = (kill_x, kill_y) if t2 == tid else (keep_x, keep_y)
            for f, _tid, x, y, w, h in boxes:
                tc = int(round((f - 1) / step))
                c0, c1 = max(0, tc - 1), min(n, tc + 2)
                if c0 >= n:
                    continue
                r0 = max(0, int(np.floor(x / W * Hx)) - 2)
                r1 = min(Hx, int(np.ceil((x + w) / W * Hx)) + 2)
                tx[r0:r1, c0:c1] = True
                q0 = max(0, int(np.floor(y / H * Hy)) - 2)
                q1 = min(Hy, int(np.ceil((y + h) / H * Hy)) + 2)
                ty[q0:q1, c0:c1] = True
        xt[kill_x & ~keep_x] = 0
        yt[kill_y & ~keep_y] = 0
        if click is not None:
            up_ts = [u for u in up_ts if u != click]
            return xt, yt, up_ts, -1.0
        return xt, yt, up_ts, 0.0


def collate_pad(batch: list[dict]) -> dict:
    """Pad variable-T along the time axis to the batch max. Returns a
    (B, T) mask so the loss can ignore padded frames.

    Height axes are kept independent per branch (xt_H fixed per camera-mpp,
    yt_H fixed per depth-window config; both are constant within one camera
    but differ across cameras). If mixing cameras in one batch we also
    pad the height axes to batch max.
    """
    if not _TORCH_OK:
        raise RuntimeError("torch is required for collate_pad.")

    T = max(b["n_frames"] for b in batch)
    Hx = max(b["xt"].shape[1] for b in batch)
    Hy = max(b["yt"].shape[1] for b in batch)
    B = len(batch)
    C = batch[0]["xt"].shape[0]

    xt_out = torch.zeros(B, C, Hx, T)
    yt_out = torch.zeros(B, C, Hy, T)
    # Target can be (T,) for single-output modes or (2, T) for directional.
    tgt_shape = batch[0]["target"].shape
    if len(tgt_shape) == 1:
        tgt_out = torch.zeros(B, T)
    else:  # (n_ch, T)
        tgt_out = torch.zeros(B, tgt_shape[0], T)
    mask = torch.zeros(B, T, dtype=torch.bool)
    frame_valid = torch.zeros(B, T, dtype=torch.bool)
    has_aux = "aux" in batch[0]
    aux_out = (torch.zeros(B, batch[0]["aux"].shape[0], T)
               if has_aux else None)
    has_flow = "flow_target" in batch[0]
    flow_out = torch.zeros(B, T) if has_flow else None
    has_spt = "spt_events" in batch[0]
    for i, b in enumerate(batch):
        _, hx, t = b["xt"].shape
        _, hy, _ = b["yt"].shape
        xt_out[i, :, :hx, :t] = b["xt"]
        yt_out[i, :, :hy, :t] = b["yt"]
        if tgt_out.dim() == 2:
            tgt_out[i, :t] = b["target"]
        else:
            tgt_out[i, :, :t] = b["target"]
        if has_aux:
            aux_out[i, :, :t] = b["aux"][:, :t]
        if has_flow:
            flow_out[i, :t] = b["flow_target"][:t]
        mask[i, :t] = 1
        frame_valid[i, :t] = b["frame_valid"][:t]

    return {
        **({"aux": aux_out} if has_aux else {}),
        **({"flow_target": flow_out} if has_flow else {}),
        # count+xyt: ragged per-item crossing tables, kept as a list (N differs per clip)
        **({"spt_events": [b["spt_events"] for b in batch]} if has_spt else {}),
        "frame_valid": frame_valid,
        "xt": xt_out,
        "yt": yt_out,
        "target": tgt_out,
        "mask": mask,
        "aug_dup": torch.stack([b["aug_dup"] for b in batch]),
        "aug_ddn": torch.stack([b["aug_ddn"] for b in batch]),
        "weight": torch.stack([b["weight"] for b in batch]),
        "camera_id": torch.stack([b["camera_id"] for b in batch]),
        "y_meter_range": torch.stack([b["y_meter_range"] for b in batch]),
        "n_frames": torch.tensor([b["n_frames"] for b in batch]),
        "stems": [b["stem"] for b in batch],
        "dates": [b["date_iso"] for b in batch],
        "cameras": [b["camera"] for b in batch],
    }


# Clip record construction, split, camera-month rel_err lookup

def build_clip_records(kymo_root: Path | None = None,
                       aris_jsons_root: Path | None = None,
                       require_kymographs: bool = True,
                       require_adfg: bool = True,
                       require_cve: bool = True) -> list[dict]:
    """Reuse hungarian_match.iter_paired_clips + expertgt JSON metadata.

    Skips clips that don't have both kymographs on disk (dataset can only
    train on what's been processed). Returns a list of dicts with all
    fields the Dataset needs.

    require_adfg=True (default, kept for backward compat) filters to
    clips with expert_count > 0. Set False for CVe-supervised training
    where zero-fish CVe clips are valid training/val signal.

    require_cve=True (default, kept for backward compat) filters to
    clips with an CVe click annotation. Set False for ADFG-extrap-only
    training on the 10k stratified sample, whose clips have ADFG
    extrapolated per-clip totals but no per-click CVe labels.
    """
    import json as _json
    import os as _os
    import re as _re
    import sys as _sys
    from datetime import date as _date

    if kymo_root is None:
        kymo_root = Path(_os.environ.get(
            "LAD_KYMO_ROOT", f"{LADS_DATA}/kymographs",
        ))
    if aris_jsons_root is None:
        aris_jsons_root = Path(_os.environ.get(
            "LAD_ARIS_JSONS_ROOT", f"{LADS_DATA}/aris_jsons",
        ))

    _scripts = Path(__file__).resolve().parent.parent / "scripts"
    if str(_scripts) not in _sys.path:
        _sys.path.insert(0, str(_scripts))
    from hungarian_match import iter_paired_clips  # noqa: E402

    _re_date = _re.compile(r"_(\d{4})-(\d{2})-(\d{2})_")
    records: list[dict] = []
    for clip in iter_paired_clips(require_cve=require_cve,
                                  require_adfg=require_adfg):
        vf = clip["video_file"]
        stem = vf.rsplit(".", 1)[0]
        camera = clip["camera"]
        if require_kymographs:
            if not (kymo_root / camera / f"{stem}_xt.png").exists():
                continue
            if not (kymo_root / camera / f"{stem}_yt.png").exists():
                continue
        m = _re_date.search(vf)
        if not m:
            continue
        y, mo, d = m.groups()
        try:
            dt = _date(int(y), int(mo), int(d))
        except ValueError:
            continue
        # pixel_meter_size + y_meter range from the JSON sidecar.
        egt = (clip.get("adfg_path") or None)  # (adfg_path is populated by load_clip)
        # But we also need pixel_meter_size — from the expertgt json.
        # load_clip already returned meta via json load internally; simpler
        # to reload here for clarity.
        aris_json = aris_jsons_root / f"Kenai_{camera}_{stem}_expertgt.json"
        if not aris_json.exists():
            continue
        try:
            meta = _json.loads(aris_json.read_text())
        except (OSError, ValueError):
            continue
        pmm = float(meta.get("pixel_meter_size") or 0)
        y0 = float(meta.get("y_meter_start") or 0)
        y1 = float(meta.get("y_meter_stop") or 0)
        if pmm <= 0:
            continue
        records.append({
            "stem": stem,
            "camera": camera,
            "date_iso": dt.isoformat(),
            "year_month": f"{dt.year}-{dt.month:02d}",
            "iso_year_week": f"{dt.isocalendar()[0]}-W{dt.isocalendar()[1]:02d}",
            "pixel_meter_size": pmm,
            "y_meter_start": y0,
            "y_meter_stop": y1,
            "frame_rate": clip["frame_rate"],
            "events_cve": clip["events_cve"],
            # aligned with events_cve; None for loaders that predate it
            "cve_range_frac": clip.get("cve_range_frac"),
            "cve_x_frac": clip.get("cve_x_frac"),                # count+xyt, --spt-sup
            "events_adfg": clip["events_adfg"],
            "fcap_correction_applied": clip["fcap_correction_applied"],
            # ADFG per-clip extrapolated counts — for --label-source=adfg_extrap.
            # Already integer-cast in load_clip; falls back to 0 if not set.
            # Count up to t_F: Frame# of the last small-fish mark and the file's Total Frames;
            # the trainer derives rec["prefix_end_frame"] / ["prefix_end_s"] from
            # them under --prefix-end last_small (frame axis == kymograph axis).
            "adfg_frame_last_small": clip.get("adfg_frame_last_small"),
            "adfg_total_frames": clip.get("adfg_total_frames"),
            "extrap_up": clip.get("extrapolated_expert_upstream_count_per_clip") or 0,
            "extrap_dn": clip.get("extrapolated_expert_downstream_count_per_clip") or 0,
            # Was this clip re-annotated in CVe? (0-fish confirmations count.)
            "has_cve": ((clip.get("total_upstream_count_CVE") or -1) >= 0
                        or (clip.get("total_downstream_count_CVE") or -1) >= 0),
            # Calibrated log-space target sd; 0 on non-cap-hit clips.
            "cal_sd_log": float(clip.get("fcap_cal_sd_log") or 0.0),
        })
    return records


def build_camera_month_rel_err(records: list[dict]) -> dict:
    """Aggregate CVe-vs-ADFG-corrected count rel_err per (camera, year_month),
    mirroring section 5 of the matching notebook. Populated into the
    Dataset via `KymographDensityDataset(camera_month_rel_err=...)`."""
    import sys as _sys
    _scripts = Path(__file__).resolve().parent.parent / "scripts"
    if str(_scripts) not in _sys.path:
        _sys.path.insert(0, str(_scripts))
    from hungarian_match import iter_paired_clips  # noqa: E402

    # We need CVe totals + ext_per_clip totals per (camera, year_month).
    # iter_paired_clips already carries these on load_clip's dict.
    bucket: dict = {}
    for clip in iter_paired_clips(require_cve=True, require_adfg=True):
        stem = clip["video_file"].rsplit(".", 1)[0]
        # date from stem
        import re as _re
        m = _re.search(r"_(\d{4})-(\d{2})-(\d{2})_", stem)
        if not m: continue
        y, mo, _d = m.groups()
        key = (clip["camera"], f"{y}-{mo}")
        b = bucket.setdefault(key, {"cve": 0, "ext": 0})
        cve = (clip.get("total_upstream_count_CVE") or 0) + \
              (clip.get("total_downstream_count_CVE") or 0)
        ext = (clip.get("extrapolated_expert_upstream_count_per_clip") or 0) + \
              (clip.get("extrapolated_expert_downstream_count_per_clip") or 0)
        if cve >= 0 and ext >= 0:
            b["cve"] += cve
            b["ext"] += ext
    return {
        key: (b["cve"] - b["ext"]) / b["ext"]
        for key, b in bucket.items()
        if b["ext"] > 0
    }


def make_splits(records: list[dict],
                ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
                seed: int = 42) -> tuple[list[dict], list[dict], list[dict]]:
    """Clip-level train/val/test split, stratified by (camera, cap_hit).

    Rationale for clip-level (not day-level): within-day cross-clip leakage
    is minimal — clips are non-overlapping 10-min windows on a moving fish
    stream. Same-day reviewer style leaking across clips is a small
    concern but not obviously worse than losing 30% of the dataset to
    day-level grouping. Revisit if we see val-train gap collapse.

    Stratification key is (camera, cap_hit) so composition matches across
    splits — Path A of calibration_analysis_demo showed cap-hit dominance
    can distort metrics if unbalanced.
    """
    if not (0.99 < sum(ratios) < 1.01):
        raise ValueError(f"ratios must sum to ~1.0, got {sum(ratios)}")
    rng = np.random.default_rng(seed)
    strata: dict = {}
    for i, r in enumerate(records):
        key = (r["camera"], int(r["fcap_correction_applied"]) == 1)
        strata.setdefault(key, []).append(i)
    train, val, test = [], [], []
    for key, idxs in strata.items():
        idxs = list(idxs)
        rng.shuffle(idxs)
        n = len(idxs)
        n_train = int(round(n * ratios[0]))
        n_val = int(round(n * ratios[1]))
        train.extend(records[i] for i in idxs[:n_train])
        val.extend(records[i] for i in idxs[n_train:n_train + n_val])
        test.extend(records[i] for i in idxs[n_train + n_val:])
    return train, val, test


# Multi-scale evaluation

@dataclass
class Prediction:
    stem: str
    camera: str
    date_iso: str                         # 'YYYY-MM-DD'
    cve_truth_count: float
    predicted_count: float                # ∫ predicted density
    predicted_peaks: int                  # # peaks after NMS


def evaluate_multi_scale(preds: Sequence[Prediction]) -> dict:
    """Aggregate predictions per {clip, week, month, season} × camera and
    report MAE / meanRE at each scale. Mirrors §5 of hungarian_matching_demo.

    The eval set MUST be held out of the training set at the clip level.
    Path A of calibration_analysis_demo showed that per-clip and per-season
    metrics can move in opposite directions; report both.
    """
    import pandas as pd
    from datetime import date

    df = pd.DataFrame([p.__dict__ for p in preds])
    df["date"] = pd.to_datetime(df["date_iso"]).dt.date
    df["iso_year_week"] = df["date"].apply(
        lambda d: f"{d.isocalendar()[0]}-W{d.isocalendar()[1]:02d}")
    df["year_month"] = df["date"].apply(lambda d: f"{d.year}-{d.month:02d}")
    df["season"] = df["date"].apply(lambda d: str(d.year))

    def _scale(group_cols: list[str], label: str) -> dict:
        g = df.groupby(group_cols).agg(
            cve=("cve_truth_count", "sum"),
            pred=("predicted_count", "sum"),
            n_clips=("stem", "size"),
        ).reset_index()
        err = g["pred"] - g["cve"]
        rel = err / g["cve"].clip(lower=1)
        return {
            "scale": label,
            "n_groups": len(g),
            "MAE": float(err.abs().mean()),
            "meanRE": float(rel.mean()),
            "medRE": float(rel.median()),
        }

    return {
        "per_clip":   _scale(["date", "camera"],          "per-clip"),
        "per_week":   _scale(["iso_year_week", "camera"], "per-week × camera"),
        "per_month":  _scale(["year_month", "camera"],    "per-month × camera"),
        "per_season": _scale(["season", "camera"],        "per-season × camera"),
    }


# Thoughts
#
# 1. Time-axis subsampling. Native fps varies 7–15 Hz; kymograph T is the
#    number of frames at that native rate. Consider downsampling to a
#    common ~5 Hz for training so batches are uniform.
# 2. Variable T: pad to max T in the batch and mask out padded frames in
#    the loss.
# 3. Train/val/test split at the CLIP level (or better, clip-day level to
#    avoid within-day leakage). Stratify by camera and by cap-hit status
#    to keep the composition matched across splits.
# 4. Multi-scale eval on val set every epoch. Watch per-season MAE, not
#    just per-clip.
