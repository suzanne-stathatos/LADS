"""Stage-1 diagnostic: CountGD-Box (CountVid's detector) on a handful of frames per clip,
with the exemplars of each variant. Logs per-frame box counts above CONF_THRESH and the
sorted top scores, and saves overlays (boxes > thresh in green, labelled crossings in
red when frames are given). No SAM 2, no tracking.

    python diag_stage1.py --countvid-root .../CountVid --mp4-root .../mp4 \
        --exemplar-root .../exemplars --clips clips.tsv --out diag/   (clips.tsv: stem camera frame[,frame..])
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_countvid import load_countvid_core  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--countvid-root", required=True)
    ap.add_argument("--mp4-root", required=True)
    ap.add_argument("--exemplar-root", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default="cve,adfg,text")
    ap.add_argument("--text", default="white blob", help="prompt for the text variant")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.reader(open(args.clips), delimiter="\t"))
    repo = Path(args.countvid_root).resolve()
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    core = load_countvid_core(repo)
    import torch
    from PIL import Image
    base = ["--sam_checkpoint", "x", "--sam_model_cfg", "x",
            "--pretrain_model_path", "checkpoints/countgd_box.pth", "--input_text", "",
            "--video_dir", "x", "--temp_dir", "x", "--use_exemplars"]
    cv_args = core.get_args_parser().parse_args(base)
    model, transform = core.build_model_and_transforms(cv_args)
    core.model, core.transform, core.args = model.to("cuda"), transform, cv_args
    report = []
    for variant in args.variants.split(","):
        for stem, cam, frames in rows:
            fr_idx = [int(f) for f in frames.split(",")]
            cap = cv2.VideoCapture(f"{args.mp4_root}/{cam}/{stem}.mp4")
            for f in fr_idx:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                ok, img = cap.read()
                if not ok:
                    continue
                pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                x, _ = transform(pil, {"exemplars": torch.tensor([])})
                if variant == "text":
                    ex_img, ex, text = x, torch.tensor([]), args.text
                else:
                    ed = Path(args.exemplar_root) / variant / cam
                    boxes = core.get_box_inputs(json.load(open(ed / "exemplars.json"))["exemplars"])
                    ex_img, exd = transform(Image.open(ed / "exemplar_image.png"),
                                            {"exemplars": torch.tensor(boxes)})
                    ex, text = exd["exemplars"], ""
                with torch.no_grad():
                    o = core.count(x[None], ex_img[None], ex[None] if ex.numel() else torch.zeros(1, 0, 4),
                                   torch.tensor([[0]]), text, device="cuda")
                sc = o["pred_logits"].sigmoid().max(-1).values[0].cpu().numpy()
                bx = o["pred_boxes"][0].cpu().numpy()
                n_thr = int((sc > core.CONF_THRESH).sum())
                top = np.sort(sc)[::-1][:10].round(3).tolist()
                H, W = img.shape[:2]
                vis = img.copy()
                for s, b in zip(sc, bx):
                    if s > core.CONF_THRESH:
                        cx, cy, bw, bh = b * [W, H, W, H]
                        cv2.rectangle(vis, (int(cx - bw / 2), int(cy - bh / 2)),
                                      (int(cx + bw / 2), int(cy + bh / 2)), (0, 255, 0), 1)
                cv2.imwrite(str(out / f"{variant}_{stem}_{f}.jpg"), vis)
                med_area = float(np.median([b[2] * b[3] * W * H for s, b in zip(sc, bx)
                                            if s > core.CONF_THRESH])) if n_thr else 0.0
                report.append({"variant": variant if variant != "text" else f"text:{args.text}", "stem": stem, "frame": f, "n_above": n_thr,
                               "top10": top, "median_box_area_px": med_area})
                print(json.dumps(report[-1]), flush=True)
            cap.release()
    (out / f"report_{args.variants.replace(',', '_')}_{args.text.replace(' ', '_')}.json").write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
