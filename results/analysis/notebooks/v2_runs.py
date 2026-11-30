"""Run registry: which runs exist under results/training_runs, how each is labelled, and how a
checkpoint is loaded.

  collapsed  seeds that froze in the all-zero basin (selected within the first few epochs of a long
             budget, test nMAE ~0.9). Shown in per-run tables, kept out of arm means; each was
             replaced by a converged relaunch under a fresh seed number.
  kept       everything else.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[3]))
from paths import LADS_REPO

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(f'{LADS_REPO}')
RUNS_DIR = ROOT / 'results/analysis/hpc_runs'
for _p in (ROOT, ROOT / 'models', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import eval_count as ec  # noqa: E402

ARMS = [
        ('adfg11k_interval_conformal',       'interval, conformal ceiling', '#7b3fb3'),
        ('adfg11k_count_time_ttf',    'point + frame loss',    '#cc3311'),
        ('adfg11k_count_ttf',          'point, honest budget',  '#d9a300'),
        ('cve574_count',            'CVe-only on v3',        '#117733'),
        ('adfg574_count_ttf',        'CVe clips, ADFG labels on v3', '#66c2a5'),
        ('adfg11k_interval_conformal_neff',  'interval + direction n_eff', '#0b7285'),
        ('adfg11k_interval_flat_clustered95', 'interval, Thomas-95 ceiling', '#a0207a'),
        ('adfg11k_interval_flat_clustered9999', 'interval, Thomas-99.99 ceiling', '#7a1a5e'),
        ('adfg11k_count_to_tf', 'point on raw ADFG marks, prefix-masked', '#b5651d'),
        ('adfg11k_interval_flat_mle95', 'interval, analytic lo + MLE-95 hi', '#1f6f6f'),
        ('adfg11k_interval_bernoulli_flat', 'interval, analytic band', '#4c9f70'),
        ('adfg11k_interval_bernoulli_mle', 'interval, MLE-95 band', '#8f5d2c'),
        ('adfg11k_interval_clustered', 'interval, Thomas-95 band', '#c2557a'),
        ('adfg11k_count_ttf_linear', 'point, linear-weighted count loss', '#c71585'),
        ('adfg11k_interval_conformal_additive', 'point + additive band', '#b8860b'),
        ('adfg11k_count_to_tf_largefloor', 'point on raw marks, prefix + king floors', '#e9967a'),
        ('adfg11k_interval_conformal_negbin', 'negative-binomial likelihood', '#ff4500'),
        ('adfg574_count_to_tf', 'ADFG-574 point on raw marks, prefix-masked', '#3b6ea8'),
        ('adfg574_count_ttf_linear', 'ADFG-574 point, linear-weighted loss', '#4f86c6'),
        ('adfg574_count_to_tf_largefloor', 'ADFG-574 raw prefix + king floors', '#6a9fd4'),
        ('cve574_count_xyt', 'CVe-574 spatiotemporal supervision', '#1b7837'),
        ('adfg574_count_xyt_ttf', 'ADFG-574 spatiotemporal supervision', '#1f5fa8'),
        ('adfg11k_count_xyt_ttf', 'ADFG-11k + spatiotemporal, last-small window', '#a0522d'),
        ('cve574_count_time', 'CVe-574 count + frame', '#4daf4a'),
        ('adfg574_count_time_ttf', 'ADFG-574 count + frame', '#377eb8'),
        ('cve574_count_mass', 'CVe-574 count, mass-weighted sampling', '#1a9850'),
        ('backbone_vit1m_cve574_count', 'CVe-574 count, ViT 128x4 (~1M/view)', '#6a51a3'),
        ('backbone_vit1m_adfg574_count', 'ADFG-574 count, ViT 128x4 (~1M/view)', '#6a51a3'),
        ('backbone_vit1m_adfg11k_count', 'ADFG-11k count, ViT 128x4 (~1M/view)', '#6a51a3'),
        ('backbone_vit1m_cve574_count_time', 'CVe-574 count+frame, ViT 128x4 (~1M/view)', '#6a51a3'),
        ('backbone_vit1m_adfg574_count_time', 'ADFG-574 count+frame, ViT 128x4 (~1M/view)', '#6a51a3'),
        ('backbone_vit1m_adfg11k_count_time', 'ADFG-11k count+frame, ViT 128x4 (~1M/view)', '#6a51a3'),
        ('backbone_vit1m_adfg574_interval', 'ADFG-574 count+interval, ViT 128x4 (~1M/view)', '#6a51a3'),
        ('backbone_vit1m_adfg11k_interval', 'ADFG-11k count+interval, ViT 128x4 (~1M/view)', '#6a51a3'),
        ('backbone_vit21m_cve574_count', 'CVe-574 count, ViT-S 384x12 (~22M/view)', '#3f007d'),
        ('backbone_vit21m_adfg574_count', 'ADFG-574 count, ViT-S 384x12 (~22M/view)', '#3f007d'),
        ('backbone_vit21m_adfg11k_count', 'ADFG-11k count, ViT-S 384x12 (~22M/view)', '#3f007d'),
        ('backbone_vit21m_cve574_count_time', 'CVe-574 count+frame, ViT-S 384x12 (~22M/view)', '#3f007d'),
        ('backbone_vit21m_adfg574_count_time', 'ADFG-574 count+frame, ViT-S 384x12 (~22M/view)', '#3f007d'),
        ('backbone_vit21m_adfg11k_count_time', 'ADFG-11k count+frame, ViT-S 384x12 (~22M/view)', '#3f007d'),
        ('backbone_vit21m_adfg574_interval', 'ADFG-574 count+interval, ViT-S 384x12 (~22M/view)', '#3f007d'),
        ('backbone_vit21m_adfg11k_interval', 'ADFG-11k count+interval, ViT-S 384x12 (~22M/view)', '#3f007d'),
        ('backbone_cnx21m_cve574_count', 'CVe-574 count, iso-ConvNeXt 384x18 (~22M/view)', '#807dba'),
        ('backbone_cnx21m_adfg574_count', 'ADFG-574 count, iso-ConvNeXt 384x18 (~22M/view)', '#807dba'),
        ('backbone_cnx21m_adfg11k_count', 'ADFG-11k count, iso-ConvNeXt 384x18 (~22M/view)', '#807dba'),
        ('backbone_cnx21m_cve574_count_time', 'CVe-574 count+frame, iso-ConvNeXt 384x18 (~22M/view)', '#807dba'),
        ('backbone_cnx21m_adfg574_count_time', 'ADFG-574 count+frame, iso-ConvNeXt 384x18 (~22M/view)', '#807dba'),
        ('backbone_cnx21m_adfg11k_count_time', 'ADFG-11k count+frame, iso-ConvNeXt 384x18 (~22M/view)', '#807dba'),
        ('backbone_cnx21m_adfg574_interval', 'ADFG-574 count+interval, iso-ConvNeXt 384x18 (~22M/view)', '#807dba'),
        ('backbone_cnx21m_adfg11k_interval', 'ADFG-11k count+interval, iso-ConvNeXt 384x18 (~22M/view)', '#807dba'),
        ('backbone_concat_cve574_count', 'CVe-574 count, CNN, concat fusion', '#41ab5d'),
        ('backbone_concat_adfg574_count', 'ADFG-574 count, CNN, concat fusion', '#41ab5d'),
        ('backbone_concat_adfg11k_count', 'ADFG-11k count, CNN, concat fusion', '#41ab5d'),
        ('backbone_concat_cve574_count_time', 'CVe-574 count+frame, CNN, concat fusion', '#41ab5d'),
        ('backbone_concat_adfg574_count_time', 'ADFG-574 count+frame, CNN, concat fusion', '#41ab5d'),
        ('backbone_concat_adfg11k_count_time', 'ADFG-11k count+frame, CNN, concat fusion', '#41ab5d'),
        ('backbone_concat_adfg574_interval', 'ADFG-574 count+interval, CNN, concat fusion', '#41ab5d'),
        ('backbone_concat_adfg11k_interval', 'ADFG-11k count+interval, CNN, concat fusion', '#41ab5d'),
        ('backbone_early_cve574_count', 'CVe-574 count, CNN, early (input) fusion', '#006d2c'),
        ('backbone_early_adfg574_count', 'ADFG-574 count, CNN, early (input) fusion', '#006d2c'),
        ('backbone_early_adfg11k_count', 'ADFG-11k count, CNN, early (input) fusion', '#006d2c'),
        ('backbone_early_cve574_count_time', 'CVe-574 count+frame, CNN, early (input) fusion', '#006d2c'),
        ('backbone_early_adfg574_count_time', 'ADFG-574 count+frame, CNN, early (input) fusion', '#006d2c'),
        ('backbone_early_adfg11k_count_time', 'ADFG-11k count+frame, CNN, early (input) fusion', '#006d2c'),
        ('backbone_early_adfg574_interval', 'ADFG-574 count+interval, CNN, early (input) fusion', '#006d2c'),
        ('backbone_early_adfg11k_interval', 'ADFG-11k count+interval, CNN, early (input) fusion', '#006d2c'),
        ('backbone_dino_cve574_count', 'CVe-574 count, DINOv2 ViT-S/14 pretrained', '#e7298a'),
        ('backbone_dino_adfg574_count', 'ADFG-574 count, DINOv2 ViT-S/14 pretrained', '#e7298a'),
        ('backbone_dino_adfg11k_count', 'ADFG-11k count, DINOv2 ViT-S/14 pretrained', '#e7298a'),
        ('backbone_dino_cve574_count_time', 'CVe-574 count+frame, DINOv2 ViT-S/14 pretrained', '#e7298a'),
        ('backbone_dino_adfg574_count_time', 'ADFG-574 count+frame, DINOv2 ViT-S/14 pretrained', '#e7298a'),
        ('backbone_dino_adfg11k_count_time', 'ADFG-11k count+frame, DINOv2 ViT-S/14 pretrained', '#e7298a'),
        ('backbone_dino_adfg574_interval', 'ADFG-574 count+interval, DINOv2 ViT-S/14 pretrained', '#e7298a'),
        ('backbone_dino_adfg11k_interval', 'ADFG-11k count+interval, DINOv2 ViT-S/14 pretrained', '#e7298a')]
ARM_LABEL = {k: lab for k, lab, _ in ARMS}
ARM_COLOR = {k: col for k, _, col in ARMS}

EXCLUDED: dict = {}
# value = the converged fresh-seed relaunch that replaced the collapsed seed
COLLAPSED = {
             # 2026-10-18: backbone-ablation screen, best checkpoint at the first eval (selected_epoch 0.0)
             ('backbone_vit1m_adfg11k_count_time', 1): 'seed 2 (relaunched 2026-10-22)',
             # frozen-basin seeds, each replaced by a fresh seed
             ('adfg11k_interval_conformal', 0): 'seed 3', ('cve574_count', 2): 'seed 4', ('cve574_count', 3): 'seed 4',
             # 2026-09-24: count-up-to-t_F seed 0 (HPC job 3288765) sat in the frozen basin (val nMAE 0.79-1.0 from the
             # first eval, selected checkpoint epoch 0.19, early-stopped at epoch 2, test nMAE 0.68);
             # replaced by seed 3 (results/hpc_logs/v3_jobs/adfg11k_count_to_tf.jobids)
             ('adfg11k_count_to_tf', 0): 'seed 3',
             # 2026-09-25: frozen-basin seeds among the interval-band runs (test nMAE > 0.8, selected checkpoint
             # early or degenerate); each replaced by a fresh seed (results/hpc_logs/collapse_resubmit_2026-09-25.log)
             ('adfg11k_interval_clustered', 1): 'seed 2',
             # 2026-09-25: ADFG-574 count+interval seed 4 frozen (test nMAE 0.97, selected 29 of 55); replacement not submitted here
             ('adfg574_interval_conformal', 4): 'not yet replaced',
             # 2026-09-28/29: frozen seeds among the 574-clip screens; the watcher relaunched each
             ('adfg574_count_ttf_linear', 0): 'seed 1', ('adfg574_count_time_ttf', 0): 'seed 1',
             # 2026-10-27: frozen-basin seeds of the interval-band arms on ADFG-574 (selected epoch 21-24, early-stopped
             # 47-50, val median up-ratio 0.0, test nMAE 0.89-0.94, 278/597 test clips predicted 0 -- the same
             # signature as adfg574_interval_conformal seed 4). User asked for replacements 2026-10-27: HPC jobs
             # 5568651 / 5568713 (mle95 seeds 2, 3) and 5568783 (thomas95 seed 2).
             ('adfg574_interval_bernoulli_mle', 0): 'seed 2', ('adfg574_interval_bernoulli_mle', 1): 'seed 3',
             ('adfg574_interval_clustered', 4): 'seed 2'}
DEGENERATE_ARMS: dict = {}


def discover(runs_dir: Path = RUNS_DIR, family: str = 'v2') -> pd.DataFrame:
    """Every run dir of one split family (run suffix _<family>_<arm>_seed<N>) with a
    metrics.json, one row per run, in arm order. family='v3' reads the paper's
    arms, which report on the v3 split and are never mixed with v2 rows.

    Nothing is read from an excluded run beyond its directory name."""
    rows = []
    for d in sorted(Path(runs_dir).iterdir()):
        m = re.search(rf'_{family}_(\w+?)_seed(\d+)$', d.name)
        if not m or not (d / 'metrics.json').exists():
            continue
        arm, seed = m.group(1), int(m.group(2))
        key = (arm, seed)
        status = 'excluded' if key in EXCLUDED else 'collapsed' if key in COLLAPSED else 'kept'
        row = dict(run_key=f'{arm}_seed{seed}', arm=arm, seed=seed, dir=d, status=status,
                   degenerate_arm=arm in DEGENERATE_ARMS, reason='',
                   arm_label=ARM_LABEL.get(arm, arm), color=ARM_COLOR.get(arm, '#444444'))
        if status == 'excluded':
            row['reason'] = EXCLUDED[key]
        else:
            met = json.loads((d / 'metrics.json').read_text())
            if 'selected_epoch' not in met:
                # cross-evaluation artefacts (a checkpoint re-scored on another test set, e.g.
                # *_v3_adfg11k_count_ttf_on_CFC26kenai_seed0) reuse the run-dir naming but carry only a
                # minimal metrics.json; they are read by their own notebooks, never by this registry
                continue
            P = pd.read_csv(d / 'test_predictions_final.csv')
            cf = ec.cfc26_net_metrics(P.pred_up, P.true_up, P.pred_dn, P.true_dn, P.camera)
            row.update(n_train=int(met['n_train']),
                       camera_agnostic=bool(met.get('camera_agnostic')),
                       geometry_agnostic=bool(met.get('geometry_agnostic')),
                       selected_epoch=float(met['selected_epoch']), epochs_run=met['epochs_run'],
                       target_fps=float(met['target_fps']),
                       test_nMNE=cf['nmne_cfc26'],
                       # upstream-oriented nMANE (user, 2026-10-08), not CFC26 image L/R
                       test_nMANE=ec.nmane_upstream(P.pred_up, P.true_up, P.pred_dn, P.true_dn),
                       test_nMAE=met['test_nmae_overall_final'])
            if status == 'collapsed':
                row['reason'] = (f"zero-collapse: selected epoch {row['selected_epoch']:g} "
                                 f"(stopped at {row['epochs_run']}), test nMAE "
                                 f"{row['test_nMAE']:.2f}; replaced by {COLLAPSED[key]}")
            elif arm in DEGENERATE_ARMS:
                row['reason'] = DEGENERATE_ARMS[arm]
        rows.append(row)
    if not rows:            # e.g. family='v3' before any v3 run has landed
        return pd.DataFrame(columns=['run_key', 'arm', 'seed', 'dir', 'status', 'degenerate_arm',
                                     'reason', 'arm_label', 'color', 'label'])
    df = pd.DataFrame(rows)
    order = {k: i for i, (k, _, _) in enumerate(ARMS)}
    df['_o'] = df.arm.map(lambda a: order.get(a, len(order)))
    df = df.sort_values(['_o', 'seed']).drop(columns='_o').reset_index(drop=True)
    df['label'] = [f"{r.arm_label} s{r.seed}" + ('' if r.status == 'kept' else f' [{r.status}]')
                   for r in df.itertuples()]
    return df


def analysed(df: pd.DataFrame) -> pd.DataFrame:
    """Runs any notebook may load: everything except EXCLUDED."""
    return df[df.status != 'excluded'].reset_index(drop=True)


def for_means(df: pd.DataFrame) -> pd.DataFrame:
    """Runs that enter arm means and arm-level plots."""
    return df[df.status == 'kept'].reset_index(drop=True)


def load_model(run_dir, device):
    """-> (model in eval mode, ckpt args, epoch, pixel_meter_size) for any v2 run.

    Branch conv kernel heights are sized from the first train clip's
    pixel_meter_size, so they differ between splits; the scale is solved from
    the weights. Every head option the checkpoint trained with is passed."""
    import torch
    from density_counter import (DensityCounter, adapt_state_dict,
                                 pixel_meter_size_for_state_dict,
                                 backbone_kwargs_from_args)
    ck = torch.load(Path(run_dir) / 'data/model_best_nMAE.pt', map_location='cpu',
                    weights_only=False)
    a = ck['args']
    sd = adapt_state_dict(ck['model'])
    pms = pixel_meter_size_for_state_dict(sd)
    model = DensityCounter(
        output_mode=a.get('output_mode') or 'directional',
        fusion_layer_norm=not bool(a.get('fusion_no_layernorm', False)),
        head_skip=a.get('head_skip') or 'none',
        pixel_meter_size=pms,
        fusion_type=a.get('fusion_type'), head_type=a.get('head_type') or 'mlp',
        head_cnn_kernel=int(a.get('head_cnn_kernel') or 7),
        head_rnn_layers=int(a.get('head_rnn_layers') or 2),
        head_rnn_bidirectional=not bool(a.get('head_rnn_unidirectional', False)),
        head_transformer_layers=int(a.get('head_transformer_layers') or 2),
        head_transformer_heads=int(a.get('head_transformer_heads') or 4),
        spatial_head=bool(a.get('spt_sup', False)),
        # backbone / early-fusion ablation checkpoints; args saved before that ablation give the CNN
        **backbone_kwargs_from_args(a),
    ).to(device)
    model.load_state_dict(sd)
    model.eval()
    return model, a, float(ck.get('epoch', -1)), pms


def agnostic_flags(args) -> dict:
    """Dataset kwargs a checkpoint trained with. The camera- and geometry-agnostic variant is the
    only arm with both set: every clip gets the UNKNOWN camera slot and a zero
    depth window, so extraction must build its dataset the same way."""
    return dict(camera_agnostic=bool(args.get('camera_agnostic')),
                geometry_agnostic=bool(args.get('geometry_agnostic')))


def blind_metadata(args, ymed, device):
    """(camera_id, y_meter_range) tensors for the metadata-blinded pass.

    Camera-conditioned runs get trained slot 0 (the UNKNOWN row never received a
    gradient there) and the median depth window. A camera/geometry-agnostic run
    only ever saw the UNKNOWN slot and zeros, so its blind pass equals its real
    pass by construction."""
    import torch
    from density_counter import UNKNOWN_CAMERA_ID
    f = agnostic_flags(args)
    cam = UNKNOWN_CAMERA_ID if f['camera_agnostic'] else 0
    yr = (0.0, 0.0) if f['geometry_agnostic'] else tuple(float(v) for v in ymed)
    return (torch.tensor([cam], dtype=torch.long, device=device),
            torch.tensor([yr], dtype=torch.float32, device=device))
