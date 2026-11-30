"""Score a SAVED density-counter checkpoint against a test split it was never
trained or selected on, and write a new artifact-browser-shaped run directory.

The twin of finalize_run.py, but where that script re-runs a completed run's
OWN val split (for postprocessing that didn't finish), this runs an ARBITRARY
test corpus through an ARBITRARY checkpoint — e.g. "how does the CFC26-Kenai
counter (row 6d) do on CFC26's non-Kenai rivers", which the run never
evaluated because non-Kenai clips aren't in cfc26kenai_id.json.

The model's spatial kernels are sized from pixel_meter_size at construction
time (see DensityCounter), so the checkpoint's OWN train records are rebuilt
first purely to reproduce that value byte-for-byte — using anything else
(e.g. the new test corpus's pixel_meter_size) would size-mismatch the
state_dict. Only after that does a second, independent record-build fetch the
new test corpus's records for scoring.

Usage:
    python scripts/hpc_experiments/eval_checkpoint_cross_test.py \\
        --ckpt-dir $LADS_AUX/hpc_results/shift_matrix/runs/<run> \\
        --checkpoint model_best_nMAE.pt \\
        --test-split data/splits/cfc26nonkenai_id.json --test-split-key test \\
        --test-source cfc26 \\
        --test-kymo-root $CFC26_DATA/kymographs \\
        --test-crossings-csv $CFC26_DATA/crossings_nonkenai.csv \\
        --test-metadata-root $CFC26_DATA/metadata_jsons \\
        --out-dir $LADS_AUX/hpc_results/shift_matrix/runs/<new_name>
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import CFC26_DATA

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np  # noqa: E402
import torch  # noqa: E402

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / "scripts"))
sys.path.insert(0, str(_ROOT / "models"))
sys.path.insert(0, str(_ROOT))

# Reuse the exact helpers so a cross-test run is scored identically to an
# in-run test eval — same peak-finding, same nMAE/MAE/RMSE/WRAE definitions.
from train_density_counter import _eval, _per_camera, _write_csv  # noqa: E402
from density_counter import (  # noqa: E402
    backbone_kwargs_from_args,
    adapt_state_dict, KymographDensityDataset, DensityCounter, build_clip_records,
)
from cfc26_records import build_cfc26_clip_records  # noqa: E402
from eval_count import plot_per_camera_errors  # noqa: E402


def _load_split_stems(path: Path, key: str) -> set[str]:
    d = json.loads(path.read_text())
    out = set()
    for e in d.get(key) or []:
        vf = e["video_file"] if isinstance(e, dict) else e
        out.add(vf[:-5] if vf.endswith(".aris") else vf)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=Path, required=True,
                    help="run dir holding data/<checkpoint> and the ORIGINAL "
                         "train split this model was fit on")
    ap.add_argument("--checkpoint", default="model_best_nMAE.pt")
    ap.add_argument("--train-kymo-root", type=Path,
                    default=Path(f"{CFC26_DATA}/kymographs_lad_layout"),
                    help="kymo root for the CHECKPOINT's own train split -- "
                         "only used to reproduce pixel_meter_size for model sizing")
    ap.add_argument("--train-crossings-csv", type=Path,
                    default=Path(f"{CFC26_DATA}/crossings.csv"))
    ap.add_argument("--train-metadata-root", type=Path,
                    default=Path(f"{CFC26_DATA}/metadata_jsons"))

    ap.add_argument("--test-split", type=Path, required=True)
    ap.add_argument("--test-split-key", default="test")
    ap.add_argument("--test-label-source",
                    choices=("cve", "adfg_extrap", "cve_else_fcap", "adfg_raw"), default="cve",
                    help="Which count to score AGAINST. 'cve' (default) is the annotator's clicks and is "
                         "the only honest choice on an CVe-only test bucket. Use 'cve_else_fcap' on a "
                         "widened test bucket, where most clips have no "
                         "CVe count and the label is the F-cap extrapolation.")
    ap.add_argument("--test-source", choices=("lad", "cfc26"), required=True)
    ap.add_argument("--test-kymo-root", type=Path, required=True)
    ap.add_argument("--test-crossings-csv", type=Path, default=None,
                    help="required if --test-source cfc26")
    ap.add_argument("--test-metadata-root", type=Path, default=None,
                    help="required if --test-source cfc26")
    ap.add_argument("--test-aris-jsons-root", type=Path, default=None,
                    help="required if --test-source lad")

    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--no-plots", action="store_true",
                    help="skip the per-clip prediction PNGs. They are drawn synchronously, one per clip, "
                         "and on the 7,143-clip large test set they are much of the wall time; the "
                         "predictions CSV and metrics.json do not depend on them.")
    ap.add_argument("--device", default=None)
    ap.add_argument("--camera-embed-policy", choices=("asis", "mean", "flatten"),
                    default="asis",
                    help="asis: use the checkpoint's camera embedding unchanged. "
                         "mean: overwrite any row that received NO gradient during "
                         "training with the mean of the trained rows. Relevant when "
                         "train and test use disjoint camera slots -- e.g. a Kenai-"
                         "trained model scored on non-Kenai clips, which all map to "
                         "the single 'unknown' row 5 that Kenai training never "
                         "touches, leaving it at its random init. "
                         "flatten: set EVERY row to the mean of the trained rows, "
                         "making the model camera-agnostic at inference -- the "
                         "ablation that measures what the embedding is actually "
                         "worth, since the model then cannot tell cameras apart.")
    ap.add_argument("--trained-rows", default=None,
                    help="comma list of embedding rows the checkpoint actually "
                         "trained (e.g. '0,1,2,3,4'). Required with "
                         "--camera-embed-policy mean.")
    a = ap.parse_args()

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = a.ckpt_dir / "data" / a.checkpoint
    if not ckpt_path.exists():
        raise SystemExit(f"missing checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    ck_args = ckpt["args"]
    ckpt_epoch = int(ckpt.get("epoch", -1))

    own_split_path = Path(ck_args["split"])
    if not own_split_path.exists():
        local = _ROOT / "data" / "splits" / own_split_path.name
        if not local.exists():
            # A checkpoint trained before the split files were renamed for the release records the old
            # file name (v3_ prefix, scs / fce for cve / adfg). Same split, new name.
            legacy = own_split_path.name.removeprefix("v3_").replace("scs", "cve").replace("fce", "adfg")
            local = _ROOT / "data" / "splits" / legacy
        if not local.exists():
            raise SystemExit(f"checkpoint's own split not found: {own_split_path}")
        own_split_path = local
    own_train_stems = _load_split_stems(own_split_path, "train")
    print(f"checkpoint's own train split: {len(own_train_stems)} stems "
          f"(only used for pixel_meter_size / model sizing)")

    own_trainval_source = ck_args.get("trainval_source", "cfc26")
    if own_trainval_source == "cfc26":
        train_records = build_cfc26_clip_records(
            wanted_stems=own_train_stems, crossings_csv=a.train_crossings_csv,
            metadata_root=a.train_metadata_root, kymo_root=a.train_kymo_root)
    else:
        # require_cve=False as well as require_adfg=False: these records exist
        # ONLY to read pixel_meter_size for model sizing, and an ADFG-trained
        # checkpoint's train stems are ADFG clips that mostly carry no CVe
        # clicks. Leaving require_cve at its True default filtered every one of
        # row 1's 6,512 stems out and aborted with "resolved 0 of the
        # checkpoint's own train records".
        all_recs = build_clip_records(kymo_root=a.train_kymo_root,
                                      aris_jsons_root=a.test_aris_jsons_root,
                                      require_adfg=False, require_cve=False)
        stem_to_rec = {r["stem"]: r for r in all_recs}
        train_records = [stem_to_rec[s] for s in sorted(own_train_stems)
                         if s in stem_to_rec]
    if not train_records:
        raise SystemExit("resolved 0 of the checkpoint's own train records -- "
                          "cannot determine pixel_meter_size for model sizing")
    pixel_meter_size = train_records[0]["pixel_meter_size"]
    print(f"pixel_meter_size (from own train[0]) = {pixel_meter_size}")

    def _ck(k, default=None):
        v = ck_args.get(k)
        return v if v is not None else default

    model = DensityCounter(
        # From the checkpoint, NOT hardcoded: a softplus checkpoint loads
        # cleanly into a sigmoid head (activations have no params) and then
        # silently caps every frame at 1.0.
        output_mode=_ck("output_mode", "directional"),
        fusion_layer_norm=not bool(_ck("fusion_no_layernorm", False)),
        head_skip=_ck("head_skip", "none"),
        fused_aux_head=bool(_ck("fused_aux_weight", 0)),
        aux_dim=int(_ck("aux_dim", 0)),
        pixel_meter_size=pixel_meter_size,
        fusion_type=_ck("fusion_type"),
        head_type=_ck("head_type", "mlp"),
        head_cnn_kernel=int(_ck("head_cnn_kernel", 7)),
        head_rnn_layers=int(_ck("head_rnn_layers", 2)),
        head_rnn_bidirectional=not bool(_ck("head_rnn_unidirectional", False)),
        head_transformer_layers=int(_ck("head_transformer_layers", 2)),
        head_transformer_heads=int(_ck("head_transformer_heads", 4)),
        # count+xyt (--spt-sup) checkpoints carry a spatial localiser head; it is training-only (counts never
        # read it) but must exist for the state dict to load
        spatial_head=bool(_ck("spt_sup", False)),
        # backbone / early-fusion ablation checkpoints; args saved before that ablation give the CNN
        **backbone_kwargs_from_args(ck_args),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    state = adapt_state_dict(ckpt["model"])
    if a.camera_embed_policy in ("mean", "flatten"):
        if not a.trained_rows:
            raise SystemExit("--camera-embed-policy mean requires --trained-rows")
        rows = [int(x) for x in a.trained_rows.split(",")]
        for k, v in list(state.items()):
            if k.endswith("camera_embed.weight") and hasattr(v, "shape") and v.dim() == 2:
                m = v[rows].mean(0)
                for i in range(v.shape[0]):
                    if a.camera_embed_policy == "flatten" or i not in rows:
                        v[i] = m
                state[k] = v
        what = ("ALL rows (camera-agnostic)" if a.camera_embed_policy == "flatten"
                else "untrained rows")
        print(f"camera_embed: {what} overwritten with mean of rows {rows}")
    model.load_state_dict(state)
    model.eval()
    print(f"model: {n_params:,} params, fusion={_ck('fusion_type')}, "
          f"head={_ck('head_type', 'mlp')}, device={device}, "
          f"checkpoint_epoch={ckpt_epoch}")

    test_stems = _load_split_stems(a.test_split, a.test_split_key)
    if a.test_source == "cfc26":
        if a.test_crossings_csv is None or a.test_metadata_root is None:
            raise SystemExit("--test-crossings-csv and --test-metadata-root "
                             "are required with --test-source cfc26")
        test_records = build_cfc26_clip_records(
            wanted_stems=test_stems, crossings_csv=a.test_crossings_csv,
            metadata_root=a.test_metadata_root, kymo_root=a.test_kymo_root)
    else:
        if a.test_aris_jsons_root is None:
            raise SystemExit("--test-aris-jsons-root is required with --test-source lad")
        # require_cve=False as well: on a widened test bucket most clips carry no CVe
        # clicks, and leaving the default True silently resolved 597 of 7,143 records and then reported
        # a clean-looking number computed over the annotated subset only.
        all_recs = build_clip_records(kymo_root=a.test_kymo_root,
                                      aris_jsons_root=a.test_aris_jsons_root,
                                      require_adfg=False,
                                      require_cve=(a.test_label_source == "cve"))
        stem_to_rec = {r["stem"]: r for r in all_recs}
        test_records = [stem_to_rec[s] for s in sorted(test_stems) if s in stem_to_rec]
    missing = test_stems - {r["stem"] for r in test_records}
    print(f"test records: {len(test_records)}/{len(test_stems)} resolved"
         + (f"  ({len(missing)} missing, e.g. {sorted(missing)[:3]})" if missing else ""))
    if not test_records:
        raise SystemExit("resolved 0 test records")

    # Inherit camera_agnostic FROM THE CHECKPOINT. A model trained with every clip
    # mapped to the single 'unknown' slot must be scored the same way; feeding it
    # per-camera slots at test time reintroduces exactly the train/test embedding
    # mismatch the flag exists to remove, and silently -- the run would complete
    # and report a plausible number computed through rows the model never trained.
    ca = bool(ck_args.get("camera_agnostic", False))
    print(f"camera_agnostic (from checkpoint args): {ca}")
    test_ds = KymographDensityDataset(
        test_records, kymo_root=a.test_kymo_root,
        target_fps=float(ck_args["target_fps"]),
        camera_month_rel_err={},   # eval-only: clip weights never enter a metric
        truth=("cve" if a.test_label_source == "cve" else "cve_else_adfg"),
        target_mode="directional",
        camera_agnostic=ca,
    )

    out_dir = a.out_dir
    test_plots_dir = out_dir / "test_predictions"
    test_plots_dir.mkdir(parents=True, exist_ok=True)
    print("running eval...")
    rows, m = _eval(
        model, test_ds, test_records, device, float(ck_args["target_fps"]),
        plots_dir=None if a.no_plots else test_plots_dir,
        label_source=a.test_label_source,
        peak_threshold=float(_ck("peak_threshold", 0.15)),
        peak_threshold_mode=_ck("peak_threshold_mode", "absolute"))
    _write_csv(out_dir / "test_predictions_final.csv", rows)
    per_cam = _per_camera(rows)
    plot_per_camera_errors(rows, test_plots_dir)

    metrics = {
        "eval_kind": "cross_test_from_checkpoint",
        "source_run_dir": str(a.ckpt_dir),
        "source_checkpoint": a.checkpoint,
        "source_checkpoint_epoch": ckpt_epoch,
        "split": str(a.test_split),
        "test_split_key": a.test_split_key,
        "seed": int(ck_args.get("seed", 0)),
        "n_train": len(own_train_stems),
        "n_test": len(test_stems),
        "label_source": _ck("label_source", "cve"),
        "test_label_source": a.test_label_source,
        "test_split_source": a.test_source,
        "camera_agnostic": ca,
        "fusion_type": _ck("fusion_type"),
        "head_type": _ck("head_type", "mlp"),
        "target_fps": float(_ck("target_fps")),
        "model_params": n_params,
        "device": device,
        "test_up_mse_final": m["up_mse"],
        "test_dn_mse_final": m["dn_mse"],
        "test_up_mae_final": m["up_mae"],
        "test_dn_mae_final": m["dn_mae"],
        "test_total_mae_final": m["total_mae"],
        "test_up_rmse_final": m["up_rmse"],
        "test_dn_rmse_final": m["dn_rmse"],
        "test_total_rmse_final": m["total_rmse"],
        "test_up_wrae_final": m["up_wrae"],
        "test_dn_wrae_final": m["dn_wrae"],
        "test_total_wrae_final": m["total_wrae"],
        "test_nmae_overall_final": m["nmae_overall"],
        "primary_selector": "nMAE",
        "per_camera_final": per_cam,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print()
    print("=== cross-test eval ===")
    print(f"  out_dir = {out_dir}")
    print(f"  n_test = {len(test_records)}")
    print(f"  MAE  up/dn/total = {m['up_mae']:.3f} / {m['dn_mae']:.3f} / {m['total_mae']:.3f}")
    print(f"  RMSE up/dn/total = {m['up_rmse']:.3f} / {m['dn_rmse']:.3f} / {m['total_rmse']:.3f}")
    print(f"  WRAE up/dn/total = {m['up_wrae']:.2f}% / {m['dn_wrae']:.2f}% / {m['total_wrae']:.2f}%")
    print(f"  nMAE_overall = {m['nmae_overall']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
