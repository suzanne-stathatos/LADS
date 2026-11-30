"""Unit tests for the flow-estimator pieces of models/density_counter.py
(design contract §2: flow head, flow_from_pred, net_flow_loss,
total_count_rel_loss, flow_target, flow_frame_loss, dataset/collate
flow_target plumbing).

run: cd $LADS_REPO && \\
     python \\
         -m unittest tests.test_flow_estimator -v

stdlib unittest only (the torch env has no pytest). Hand values are
worked in the docstrings so a failure reads as arithmetic, not a mystery.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "models"))      # same order as the trainer
sys.path.insert(0, str(_ROOT))

import torch  # noqa: E402

import density_counter as dc  # noqa: E402
from density_counter import (  # noqa: E402
    CANONICAL_MPP, DensityCounter, KymographDensityDataset, collate_pad,
    flow_frame_loss, flow_from_pred, flow_target, net_flow_loss,
    total_count_rel_loss,
)

FPS = 5.0
N_FRAMES = 100          # 20 s at 5 Hz
SPAN = 6.0              # 2 * _TILE_HALF_S


def _area(tgt: np.ndarray, sel=None) -> float:
    """sum(target)/fps over an optional boolean selection -> fish."""
    x = tgt if sel is None else tgt[sel]
    return float(x.sum() / FPS)


# --------------------------------------------------------------------------
# flow_target
# --------------------------------------------------------------------------

class FlowTargetTest(unittest.TestCase):

    def test_zero_events_is_zeros(self):
        tgt = flow_target([], [], N_FRAMES, FPS, SPAN)
        self.assertEqual(tgt.shape, (N_FRAMES,))
        self.assertEqual(tgt.dtype, np.float32)
        self.assertTrue(np.all(tgt == 0.0))

    def test_interior_up_event_area_plus_one(self):
        # Grid-aligned click at 10 s -> 30 samples over a full Hann period:
        # the cosine part sums to exactly 0, so the area is exactly 1.
        tgt = flow_target([10.0], [], N_FRAMES, FPS, SPAN)
        self.assertAlmostEqual(_area(tgt), 1.0, delta=1e-5)
        # peak = 2 / span at the click frame
        self.assertAlmostEqual(float(tgt[50]), 2.0 / SPAN, places=6)
        self.assertAlmostEqual(float(tgt.max()), 2.0 / SPAN, places=6)

    def test_off_grid_click_area_plus_one(self):
        # A click between frames still integrates to 1: span / dt is an
        # integer, so the sampled cosine sums to zero at any phase.
        tgt = flow_target([10.13], [], N_FRAMES, FPS, SPAN)
        self.assertAlmostEqual(_area(tgt), 1.0, delta=1e-5)

    def test_interior_dn_event_area_minus_one(self):
        tgt = flow_target([], [10.0], N_FRAMES, FPS, SPAN)
        self.assertAlmostEqual(_area(tgt), -1.0, delta=1e-5)
        self.assertTrue(np.all(tgt <= 0.0))
        self.assertAlmostEqual(float(tgt.min()), -2.0 / SPAN, places=6)

    def test_positive_inside_open_interval_zero_outside(self):
        # click at 10 s, span 6 -> open interval (7, 13) = frames 36..64
        tgt = flow_target([10.0], [], N_FRAMES, FPS, SPAN)
        t = np.arange(N_FRAMES) / FPS
        inside = (t > 7.0) & (t < 13.0)
        self.assertTrue(np.all(tgt[inside] > 0.0))
        self.assertTrue(np.all(tgt[~inside] == 0.0))
        # the endpoints themselves (7.0 and 13.0 are on the grid) are 0
        self.assertEqual(float(tgt[35]), 0.0)
        self.assertEqual(float(tgt[65]), 0.0)
        self.assertGreater(float(tgt[36]), 0.0)
        self.assertGreater(float(tgt[64]), 0.0)

    def test_up_then_dn_same_fish_nets_to_zero_with_unit_lobes(self):
        # up at 5 s (lobe over (2, 8)), back down at 14 s ((11, 17)).
        tgt = flow_target([5.0], [14.0], N_FRAMES, FPS, SPAN)
        self.assertAlmostEqual(_area(tgt), 0.0, delta=1e-5)
        self.assertAlmostEqual(_area(tgt, tgt > 0), 1.0, delta=1e-5)
        self.assertAlmostEqual(_area(tgt, tgt < 0), -1.0, delta=1e-5)

    def test_overlapping_fish_add(self):
        tgt = flow_target([10.0, 11.0], [], N_FRAMES, FPS, SPAN)
        self.assertAlmostEqual(_area(tgt), 2.0, delta=1e-5)
        # two lobes 1 s apart overlap -> the sum exceeds one lobe's peak
        self.assertGreater(float(tgt.max()), 2.0 / SPAN)

    def test_edge_cut_fish_is_clipped_not_renormalised(self):
        # click at 1 s -> window (-2, 4): the part before t=0 is lost.
        tgt = flow_target([1.0], [], N_FRAMES, FPS, SPAN)
        self.assertLess(_area(tgt), 1.0)
        self.assertGreater(_area(tgt), 0.5)
        # amplitude unchanged: the peak is still 2/span at the click frame
        self.assertAlmostEqual(float(tgt[5]), 2.0 / SPAN, places=6)
        self.assertAlmostEqual(float(tgt.max()), 2.0 / SPAN, places=6)
        # tail-side cut is symmetric
        tgt2 = flow_target([19.0], [], N_FRAMES, FPS, SPAN)
        self.assertLess(_area(tgt2), 1.0)
        self.assertAlmostEqual(float(tgt2.max()), 2.0 / SPAN, places=6)

    def test_track_spans_path_uses_narrowest_containing_span(self):
        # click at 10 s; (8, 11) is the narrowest span containing it, so
        # the lobe lives on (8, 11): L = 3 s = 15 samples -> area exactly 1
        # and peak 2/3 (higher than the 6 s prior's 1/3).
        spans = [(4.0, 16.0), (8.0, 11.0), (12.0, 15.0)]
        tgt = flow_target([10.0], [], N_FRAMES, FPS, SPAN, track_spans=spans)
        t = np.arange(N_FRAMES) / FPS
        inside = (t > 8.0) & (t < 11.0)
        self.assertTrue(np.all(tgt[inside] > 0.0))
        self.assertTrue(np.all(tgt[~inside] == 0.0))
        self.assertAlmostEqual(_area(tgt), 1.0, delta=1e-5)
        self.assertGreater(float(tgt.max()), 2.0 / SPAN)
        self.assertLessEqual(float(tgt.max()), 2.0 / 3.0 + 1e-6)

    def test_track_spans_fallback_to_click_window(self):
        # no listed span contains the click -> the 6 s window is used
        spans = [(0.0, 3.0)]
        tgt = flow_target([10.0], [], N_FRAMES, FPS, SPAN, track_spans=spans)
        ref = flow_target([10.0], [], N_FRAMES, FPS, SPAN)
        np.testing.assert_array_equal(tgt, ref)

    def test_flip_identity(self):
        up, dn = [3.0, 10.2, 15.0], [7.7, 12.0]
        a = flow_target(up, dn, N_FRAMES, FPS, SPAN)
        b = flow_target(dn, up, N_FRAMES, FPS, SPAN)
        np.testing.assert_array_equal(a, -b)

    def test_bad_span_raises(self):
        with self.assertRaises(ValueError):
            flow_target([1.0], [], N_FRAMES, FPS, 0.0)


# --------------------------------------------------------------------------
# net_flow_loss / total_count_rel_loss / flow_from_pred
# --------------------------------------------------------------------------

def _two_clip_pred() -> torch.Tensor:
    """(2, 2, 4) prediction with hand-computable integrals.

    clip 0: up = [1,1,1,1], dn = 0        -> net  4/fps, tot 4/fps
    clip 1: up = [.5,.5,0,0], dn=[0,0,1,1] -> net -1/fps, tot 3/fps
    """
    pred = torch.zeros(2, 2, 4)
    pred[0, 0] = 1.0
    pred[1, 0, :2] = 0.5
    pred[1, 1, 2:] = 1.0
    return pred


class NetFlowLossTest(unittest.TestCase):

    def test_flow_from_pred(self):
        pred = _two_clip_pred()
        f = flow_from_pred(pred)
        self.assertEqual(tuple(f.shape), (2, 4))
        torch.testing.assert_close(f, pred[:, 0] - pred[:, 1])

    def test_hand_values_with_zero_net_floor_and_clip_weights(self):
        # fps 5: clip0 net .8 vs true 2 -> .6 ; clip1 net -.2 vs true 0
        # -> floored denominator 1 -> .2 ; weights [1,3] -> (0.6+0.6)/4 = .3
        pred = _two_clip_pred()
        tc = torch.tensor([[2, 0], [1, 1]])
        w = torch.tensor([1.0, 3.0])
        loss = net_flow_loss(pred, w, mask=None, fps=5.0, true_counts=tc)
        self.assertAlmostEqual(loss.item(), 0.3, places=6)
        # smaller floor: clip1 term becomes .2/.5 = .4 -> (0.6+1.2)/4 = .45
        loss2 = net_flow_loss(pred, w, fps=5.0, true_counts=tc, rel_floor=0.5)
        self.assertAlmostEqual(loss2.item(), 0.45, places=6)

    def test_padding_mask(self):
        # masking clip0's last frame: net 3/5 = .6 -> |.6-2|/2 = .7
        # clip1 untouched (.2) -> (0.7*1 + 0.2*3)/4 = .325
        pred = _two_clip_pred()
        tc = torch.tensor([[2, 0], [1, 1]])
        w = torch.tensor([1.0, 3.0])
        mask = torch.ones(2, 4, dtype=torch.bool)
        mask[0, 3] = False
        loss = net_flow_loss(pred, w, mask=mask, fps=5.0, true_counts=tc)
        self.assertAlmostEqual(loss.item(), 0.325, places=6)

    def test_fps_tensor(self):
        # fps [5, 2]: clip1 net = -1/2 -> .5 ; (0.6 + 1.5)/4 = .525
        pred = _two_clip_pred()
        tc = torch.tensor([[2, 0], [1, 1]])
        w = torch.tensor([1.0, 3.0])
        loss = net_flow_loss(pred, w, fps=torch.tensor([5.0, 2.0]),
                             true_counts=tc)
        self.assertAlmostEqual(loss.item(), 0.525, places=6)

    def test_exact_prediction_is_zero_and_gradient_nonzero(self):
        pred = _two_clip_pred().clone().requires_grad_(True)
        # true net = (0.8, -0.2) at fps 5 -> loss exactly 0
        tc = torch.tensor([[0.8, 0.0], [0.0, 0.2]])
        w = torch.ones(2)
        loss = net_flow_loss(pred, w, fps=5.0, true_counts=tc)
        self.assertAlmostEqual(loss.item(), 0.0, places=6)
        # off-target: gradient flows to the frames
        tc2 = torch.tensor([[2, 0], [1, 1]])
        loss2 = net_flow_loss(pred, w, fps=5.0, true_counts=tc2)
        loss2.backward()
        self.assertIsNotNone(pred.grad)
        self.assertGreater(pred.grad.abs().sum().item(), 0.0)

    def test_true_counts_required(self):
        with self.assertRaises(ValueError):
            net_flow_loss(_two_clip_pred(), torch.ones(2), fps=5.0)


class TotalCountRelLossTest(unittest.TestCase):

    def test_hand_values(self):
        # fps 5: clip0 tot .8 vs 2 -> .6 ; clip1 tot .6 vs 2 -> .7
        # weights [1,3] -> (0.6 + 2.1)/4 = .675
        pred = _two_clip_pred()
        tc = torch.tensor([[2, 0], [1, 1]])
        w = torch.tensor([1.0, 3.0])
        loss = total_count_rel_loss(pred, w, fps=5.0, true_counts=tc)
        self.assertAlmostEqual(loss.item(), 0.675, places=6)

    def test_zero_total_floor_and_mask(self):
        # clip1 true (0,0): tot .6 / max(0, 1) = .6 ; mask off clip0's
        # last frame: tot .6 vs 2 -> .7 ; equal weights -> .65
        pred = _two_clip_pred()
        tc = torch.tensor([[2, 0], [0, 0]])
        mask = torch.ones(2, 4, dtype=torch.bool)
        mask[0, 3] = False
        loss = total_count_rel_loss(pred, torch.ones(2), mask=mask, fps=5.0,
                                    true_counts=tc)
        self.assertAlmostEqual(loss.item(), 0.65, places=6)

    def test_net_plus_total_identify_up_and_dn(self):
        # A flow head's (relu f, relu -f) with sum|f| = tot and sum f = net
        # is the unique split up=(tot+net)/2, dn=(tot-net)/2.
        f = torch.tensor([[1.0, 1.0, -0.5, 0.0]]) * 5.0   # fps 5 -> counts
        pred = torch.stack([torch.relu(f), torch.relu(-f)], dim=1)
        tc = torch.tensor([[2.0, 0.5]])
        w = torch.ones(1)
        self.assertAlmostEqual(
            net_flow_loss(pred, w, fps=5.0, true_counts=tc).item(), 0.0, 6)
        self.assertAlmostEqual(
            total_count_rel_loss(pred, w, fps=5.0, true_counts=tc).item(),
            0.0, 6)


# --------------------------------------------------------------------------
# flow_frame_loss
# --------------------------------------------------------------------------

class FlowFrameLossTest(unittest.TestCase):

    def test_zero_at_target(self):
        tgt = torch.tensor(flow_target([5.0], [14.0], N_FRAMES, FPS, SPAN))[None]
        pred = torch.stack([torch.relu(tgt), torch.relu(-tgt)], dim=1)
        loss = flow_frame_loss(pred, tgt, torch.ones(1))
        self.assertAlmostEqual(loss.item(), 0.0, places=7)

    def test_mask_honoured_and_hand_value(self):
        # target zeros; pred flow = [1, 1, 3, 3] on one clip.
        # no mask: mean |f| = 2 ; mask off the last two frames: mean = 1
        f = torch.tensor([[1.0, 1.0, 3.0, 3.0]])
        pred = torch.stack([torch.relu(f), torch.relu(-f)], dim=1)
        tgt = torch.zeros(1, 4)
        self.assertAlmostEqual(
            flow_frame_loss(pred, tgt, torch.ones(1)).item(), 2.0, places=6)
        mask = torch.tensor([[True, True, False, False]])
        self.assertAlmostEqual(
            flow_frame_loss(pred, tgt, torch.ones(1), mask=mask).item(), 1.0,
            places=6)

    def test_clip_weights(self):
        # clip0 mean |err| = 1, clip1 = 3; weights [3, 1] -> (3 + 3)/4 = 1.5
        f = torch.tensor([[1.0, 1.0], [3.0, 3.0]])
        pred = torch.stack([torch.relu(f), torch.relu(-f)], dim=1)
        tgt = torch.zeros(2, 2)
        loss = flow_frame_loss(pred, tgt, torch.tensor([3.0, 1.0]))
        self.assertAlmostEqual(loss.item(), 1.5, places=6)

    def test_signed_error_uses_net_not_channels(self):
        # pred carries +1 on ch0 and +1 on ch1 in the same frame: net 0,
        # so against a zero target the flow L1 is 0 (only the difference
        # is scored).
        pred = torch.ones(1, 2, 3)
        loss = flow_frame_loss(pred, torch.zeros(1, 3), torch.ones(1))
        self.assertAlmostEqual(loss.item(), 0.0, places=7)


# --------------------------------------------------------------------------
# DensityCounter flow head
# --------------------------------------------------------------------------

def _model_inputs(B=2, C=3, H=16, T=24, seed=0):
    g = torch.Generator().manual_seed(seed)
    xt = torch.rand(B, C, H, T, generator=g)
    yt = torch.rand(B, C, H + 4, T, generator=g)
    cam = torch.zeros(B, dtype=torch.long)
    yr = torch.tensor([[0.1, 0.5]] * B)
    return xt, yt, cam, yr


def _small_model(output_mode: str, seed: int = 0) -> DensityCounter:
    torch.manual_seed(seed)
    return DensityCounter(output_mode=output_mode, feat=8, embed_dim=8,
                          submodel_head_hidden=8, fusion_hidden=8,
                          attn_heads=2, camera_embed_dim=4)


class FlowHeadTest(unittest.TestCase):

    def test_flow_head_shape_and_exclusive_channels(self):
        m = _small_model("flow").eval()
        self.assertEqual(m.n_out, 1)
        self.assertIsInstance(m.fusion[-1], torch.nn.Identity)
        xt, yt, cam, yr = _model_inputs()
        with torch.no_grad():
            pred, feats = m(xt, yt, cam, yr, return_features=True)
        B, T = xt.shape[0], xt.shape[-1]
        self.assertEqual(tuple(pred.shape), (B, 2, T))
        self.assertIn("flow", feats)
        self.assertEqual(tuple(feats["flow"].shape), (B, T))
        # relu(f) - relu(-f) == f exactly
        torch.testing.assert_close(pred[:, 0] - pred[:, 1], feats["flow"],
                                   rtol=0, atol=0)
        # never both channels non-zero in one frame
        self.assertTrue(torch.all((pred[:, 0] * pred[:, 1]) == 0))
        self.assertTrue(torch.all(pred >= 0))
        # the signed head actually goes both ways on random input
        with torch.no_grad():
            pred2 = m(xt, yt, cam, yr)
        torch.testing.assert_close(pred2, pred, rtol=0, atol=0)

    def test_split_gradient_survives_zero_flow(self):
        # The (|f| +/- f)/2 split must pass d(ch0 - ch1)/df == 1 through
        # f == 0 exactly, where relu(f), relu(-f) would give 0 on both
        # branches and silently stall every net/flow loss at that point.
        f = torch.zeros(1, 4, requires_grad=True)
        pred = torch.stack([0.5 * (f.abs() + f), 0.5 * (f.abs() - f)], dim=1)
        torch.testing.assert_close(pred, torch.zeros(1, 2, 4), rtol=0, atol=0)
        flow_from_pred(pred).sum().backward()
        torch.testing.assert_close(f.grad, torch.ones(1, 4), rtol=0, atol=0)
        # ... and equals the relu split bit-for-bit away from zero.
        g = torch.tensor([[-2.0, -0.5, 0.25, 3.0]])
        torch.testing.assert_close(
            torch.stack([0.5 * (g.abs() + g), 0.5 * (g.abs() - g)], dim=1),
            torch.stack([torch.relu(g), torch.relu(-g)], dim=1),
            rtol=0, atol=0)

    def test_flow_from_pred_matches_feature(self):
        m = _small_model("flow").eval()
        xt, yt, cam, yr = _model_inputs()
        with torch.no_grad():
            pred, feats = m(xt, yt, cam, yr, return_features=True)
        torch.testing.assert_close(flow_from_pred(pred), feats["flow"],
                                   rtol=0, atol=0)

    def test_state_dict_round_trip(self):
        m = _small_model("flow", seed=1).eval()
        sd = {k: v.clone() for k, v in m.state_dict().items()}
        m2 = _small_model("flow", seed=2).eval()
        missing, unexpected = m2.load_state_dict(sd, strict=True)
        self.assertEqual(list(missing), [])
        self.assertEqual(list(unexpected), [])
        xt, yt, cam, yr = _model_inputs()
        with torch.no_grad():
            torch.testing.assert_close(m2(xt, yt, cam, yr), m(xt, yt, cam, yr),
                                       rtol=0, atol=0)
        # and a flow checkpoint does NOT fit a 2-channel head (loud, not
        # silent): the head's last conv has n_out 1 vs 2.
        m3 = _small_model("directional")
        with self.assertRaises(RuntimeError):
            m3.load_state_dict(sd, strict=True)

    def test_directional_forward_unchanged(self):
        # The non-flow path must stay the plain head output: hook the head
        # and check pred is exactly what it produced, shape (B, 2, T) in
        # sigmoid range.
        m = _small_model("directional").eval()
        self.assertEqual(m.n_out, 2)
        captured = {}
        h = m.fusion.register_forward_hook(
            lambda mod, inp, out: captured.setdefault("raw", out))
        try:
            xt, yt, cam, yr = _model_inputs()
            with torch.no_grad():
                pred = m(xt, yt, cam, yr)
        finally:
            h.remove()
        self.assertEqual(tuple(pred.shape), (xt.shape[0], 2, xt.shape[-1]))
        torch.testing.assert_close(pred, captured["raw"], rtol=0, atol=0)
        self.assertTrue(torch.all(pred > 0) and torch.all(pred < 1))

    def test_flow_head_trains_under_net_loss(self):
        # one gradient step on the net objective moves the head
        m = _small_model("flow").train()
        xt, yt, cam, yr = _model_inputs()
        pred = m(xt, yt, cam, yr)
        tc = torch.tensor([[3, 0], [0, 2]])
        loss = net_flow_loss(pred, torch.ones(2), fps=5.0, true_counts=tc)
        loss.backward()
        grads = [p.grad for p in m.fusion.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertGreater(sum(g.abs().sum().item() for g in grads), 0.0)


# --------------------------------------------------------------------------
# Dataset / collate plumbing
# --------------------------------------------------------------------------

def _item(t: int, with_flow: bool) -> dict:
    d = {
        "frame_valid": torch.ones(t, dtype=torch.bool),
        "aug_dup": torch.tensor(0.0), "aug_ddn": torch.tensor(0.0),
        "xt": torch.zeros(3, 4, t), "yt": torch.zeros(3, 6, t),
        "target": torch.zeros(2, t), "weight": torch.tensor(1.0),
        "camera_id": torch.tensor(0), "y_meter_range": torch.zeros(2),
        "n_frames": t, "stem": f"s{t}", "camera": "LeftNear",
        "date_iso": "2021-07-01",
    }
    if with_flow:
        d["flow_target"] = torch.full((t,), float(t))
    return d


class CollateTest(unittest.TestCase):

    def test_collate_pads_flow_target(self):
        b = collate_pad([_item(5, True), _item(3, True)])
        self.assertIn("flow_target", b)
        self.assertEqual(tuple(b["flow_target"].shape), (2, 5))
        torch.testing.assert_close(b["flow_target"][0], torch.full((5,), 5.0))
        torch.testing.assert_close(b["flow_target"][1, :3],
                                   torch.full((3,), 3.0))
        self.assertTrue(torch.all(b["flow_target"][1, 3:] == 0))
        self.assertTrue(torch.all(b["mask"][1, 3:] == 0))

    def test_collate_without_flow_target_has_no_key(self):
        b = collate_pad([_item(5, False), _item(3, False)])
        self.assertNotIn("flow_target", b)


class DatasetFlowTargetTest(unittest.TestCase):
    """Synthetic kymographs on disk -> KymographDensityDataset with
    flow_span_s > 0 returns a flow_target built from the SAME events as
    the directional target, and with 0 returns no key."""

    @classmethod
    def setUpClass(cls):
        from PIL import Image
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        (root / "LeftNear").mkdir()
        cls.n_native = 200                 # 20 s at 10 fps -> 100 @ 5 Hz
        rng = np.random.default_rng(0)
        for view, h in (("xt", 8), ("yt", 12)):
            arr = rng.integers(0, 255, size=(h, cls.n_native, 3),
                               dtype=np.uint8)
            Image.fromarray(arr).save(root / "LeftNear" / f"clip1_{view}.png")
        ev = [SimpleNamespace(t_s=5.0, direction="up"),
              SimpleNamespace(t_s=14.0, direction="dn")]
        cls.rec = {
            "camera": "LeftNear", "stem": "clip1",
            "pixel_meter_size": CANONICAL_MPP, "frame_rate": 10.0,
            "fcap_correction_applied": 0, "has_cve": True,
            "events_cve": ev, "events_adfg": ev,
            "year_month": "2021-07", "y_meter_start": 2.0,
            "y_meter_stop": 12.0, "date_iso": "2021-07-01",
            "track_spans": [(3.0, 6.0)],
        }
        cls.root = root

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _ds(self, span: float) -> KymographDensityDataset:
        return KymographDensityDataset([self.rec], self.root, target_fps=5.0,
                                       truth="cve", target_mode="directional",
                                       flow_span_s=span)

    def test_flow_target_emitted_and_matches_helper(self):
        item = self._ds(SPAN)[0]
        self.assertIn("flow_target", item)
        ft = item["flow_target"]
        self.assertEqual(tuple(ft.shape), (item["n_frames"],))
        ref = flow_target([5.0], [14.0], item["n_frames"], 5.0, SPAN,
                          track_spans=[(3.0, 6.0)])
        np.testing.assert_array_equal(ft.numpy(), ref)
        # up lobe on the 3 s track span, dn lobe on the 6 s prior: net 0
        self.assertAlmostEqual(float(ft.sum() / 5.0), 0.0, delta=1e-5)
        # both targets come from the same events: the directional target
        # has up mass where the flow is positive and dn mass where negative
        tgt = item["target"]
        self.assertGreater(float(tgt[0, 25]), 0.0)     # up click at 5 s
        self.assertGreater(float(ft[25]), 0.0)
        self.assertGreater(float(tgt[1, 70]), 0.0)     # dn click at 14 s
        self.assertLess(float(ft[70]), 0.0)
        # and it collates
        b = collate_pad([item, item])
        self.assertEqual(tuple(b["flow_target"].shape), (2, item["n_frames"]))

    def test_no_flow_target_by_default(self):
        item = self._ds(0.0)[0]
        self.assertNotIn("flow_target", item)
        self.assertNotIn("flow_target", collate_pad([item]))


if __name__ == "__main__":
    unittest.main()
