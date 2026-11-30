"""Wrapper around yolov5 pypi train.main() that patches three API breakages
before invoking training:

1. torch>=2.6 defaults torch.load(weights_only=True), refuses to unpickle
   the yolov5 Model class. Our checkpoints are self-trained (trusted),
   so restore the pre-2.6 default.
2. numpy 2.0 removed np.trapz (replaced by np.trapezoid). yolov5==7.0.14's
   metrics.compute_ap still calls np.trapz, which crashes epoch-0
   validation. Alias it back.
3. Pillow 10 removed FreeTypeFont.getsize, which utils.plots.Annotator.box_label
   still calls. That one only runs in the daemon plot_images thread, so it
   prints a traceback and loses the train_batch*.jpg mosaics without touching
   training -- but a traceback in the log is indistinguishable from a real
   failure when you are watching a long run, so restore the method.

Adds one non-standard flag:

  --fitness mAP50 | default
      Which validation metric selects best.pt. yolov5 scores every epoch with
      fitness() = [P, R, mAP@0.5, mAP@0.5:0.95] . [0, 0, 0.1, 0.9], so the
      default best.pt is effectively mAP50-95-selected. 'mAP50' reweights to
      [0, 0, 1, 0] so best.pt is the best mAP@0.5 epoch instead. train.py does
      `from yolov5.utils.metrics import fitness`, binding the function into its
      own module namespace at import time, so the patch has to land on
      yolov5.train.fitness (patching utils.metrics alone is too late).

Usage: otherwise identical CLI to `python -m yolov5.train`.
"""
import sys

import torch as _torch
_orig_torch_load = _torch.load
def _torch_load_full(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)
_torch.load = _torch_load_full

import numpy as _np
if not hasattr(_np, "trapz") and hasattr(_np, "trapezoid"):
    _np.trapz = _np.trapezoid  # numpy>=2 alias

from PIL import ImageFont as _ImageFont
if not hasattr(_ImageFont.FreeTypeFont, "getsize"):
    def _getsize(self, text, *a, **kw):
        l, t, r, b = self.getbbox(text, *a, **kw)
        return r - l, b - t
    _ImageFont.FreeTypeFont.getsize = _getsize  # Pillow>=10 removal

import yolov5.train as _y5train
from yolov5.train import main, parse_opt


def _fitness_map50(x):
    """Select on mAP@0.5 alone: weights [P, R, mAP@.5, mAP@.5-.95] = [0,0,1,0]."""
    return (_np.array(x)[:, :4] * [0.0, 0.0, 1.0, 0.0]).sum(1)


if __name__ == "__main__":
    # Pull our flag out of argv before yolov5's parser sees it (it would
    # reject the unknown argument).
    fitness_mode = "default"
    argv = []
    _it = iter(sys.argv[1:])
    for a in _it:
        if a == "--fitness":
            fitness_mode = next(_it)
        elif a.startswith("--fitness="):
            fitness_mode = a.split("=", 1)[1]
        else:
            argv.append(a)
    sys.argv = [sys.argv[0]] + argv

    if fitness_mode == "mAP50":
        _y5train.fitness = _fitness_map50
        print("[yolov5pypi_train] best.pt selection: mAP@0.5 (weights 0,0,1,0)")
    elif fitness_mode != "default":
        sys.exit(f"--fitness must be 'mAP50' or 'default', got {fitness_mode!r}")

    main(parse_opt())
