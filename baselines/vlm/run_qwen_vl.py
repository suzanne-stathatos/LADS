"""Zero-shot video-language model counts of centre-line crossings (no training, no
fine-tuning, no exemplars) on the Bayesian probability videos.

Per clip, the per-pixel fish-probability video (bayes_mp4/<cam>/<stem>_bayes.mp4, one
frame per ARIS frame) is decoded at --fps frames per second of TRUE clip time (the mp4
container says 30 fps; the ARIS rate is the worklist's frame_rate column, 7-10 fps), cut
into --chunk-s second chunks with no overlap, and each chunk is shown to the model with
one prompt asking for the number of fish that cross the vertical centre line leftward and
rightward, as JSON. Chunk answers are parsed with a regex (unparseable -> 0, counted in
n_unparsed) and summed over the clip; leftward / rightward become up / dn with the
worklist's upstream_is_left, exactly as countvid/track_dets.py does.

Token budget: Qwen3-VL's video processor spends `size.longest_edge` pixels over ALL frames
of a video (smart_resize in video_processing_qwen3_vl.py), so --max-pixels (per frame) is
multiplied by the chunk's frame count before each call. The processor only shrinks frames;
the small early-season frames (218x490) stay at native size.

Output, resumable, one JSON per clip:
  results/baselines/vlm/<out_name>/clips/<stem>.json
    stem, camera, model, prompt, fps (sampled), chunk_s, max_pixels, n_native, frame_rate,
    n_sampled, n_chunks, n_unparsed, pred_left, pred_right, pred_up, pred_dn, seconds,
    chunks: [{t0_s, t1_s, n_frames, raw, left, right, parsed, seconds}]
Then baselines/vlm/score_vlm.py --out-name <out_name> scores the test clips.

  CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 ~/miniconda3/envs/sam3/bin/python \\
      baselines/vlm/run_qwen_vl.py --roles test --out-name qwen3vl8b
  ... --stems LN_2021-08-02_150004,CH_2021-06-26_230009 --pilot      # prints raw answers + truth
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402

WORKLIST = HERE.parent / "countvid" / "worklists" / "cve.tsv"

PROMPTS = {
    # v1: the spec's prompt. The video is a probability map, so "bright blob on black" is
    # the whole appearance; the direction words are spelled out both ways.
    "v1": (
        "This video comes from an imaging sonar (ARIS) looking across a river. It is shown as "
        "a per-pixel fish-probability map: the background is black and each fish is a bright "
        "elongated blob that moves across the image over several frames. "
        "Count the fish that cross the vertical centre line of the frame during this video. "
        "Count separately the fish moving LEFTWARD (from the right half to the left half) and "
        "the fish moving RIGHTWARD (from the left half to the right half). "
        "Flicker, stationary blobs, and blobs that never cross the centre line do not count. "
        "If no fish crosses the centre line, answer 0 for both. "
        'Answer only with JSON of the form {"leftward": <integer>, "rightward": <integer>}.'
    ),
    # v2: same task, with the typical appearance and pace spelled out (a crossing takes a
    # few seconds; several fish can cross at once) to discourage an answer of 0 or 1.
    "v2": (
        "You are counting fish in an imaging-sonar (ARIS) video of a river. The video is a "
        "per-pixel fish-probability map: black background, and each fish is a bright elongated "
        "blob a few pixels wide that drifts across the frame over 1-5 seconds. There may be no "
        "fish, one fish, or many fish at the same time. "
        "Task: count every fish whose blob crosses the vertical centre line of the frame in this "
        "video, and report the two directions separately: LEFTWARD means the blob went from the "
        "right half to the left half; RIGHTWARD means it went from the left half to the right half. "
        "Do not count flicker, specks, or blobs that stay on one side. "
        'Reply with JSON only, exactly {"leftward": <integer>, "rightward": <integer>}.'
    ),
    # v3: describe first, answer last (needs --max-new-tokens ~256); the parser takes the
    # LAST json-like pair, so numbers in the description do not count.
    "v3": (
        "You are watching a 30-second imaging-sonar (ARIS) video of a river, rendered as a "
        "per-pixel fish-probability map: the background is black and each fish is a bright "
        "coloured elongated blob, roughly 20-80 pixels long, that drifts across the frame over "
        "a few seconds. Many fish can be in view at once. Near the bottom of the frame there is "
        "also fine speckle that flickers in place and is not a fish. "
        "Count the fish whose blob crosses the vertical centre line of the frame (half the frame "
        "width) during the video, separately for the two directions: LEFTWARD = the blob moves "
        "from the right half into the left half; RIGHTWARD = the blob moves from the left half "
        "into the right half. First describe, in at most three sentences, the moving blobs you "
        "see and where they cross. Then give the final answer on the last line as JSON: "
        '{"leftward": <integer>, "rightward": <integer>}.'
    ),
}

_JSON_L = re.compile(r'"?leftward"?\s*[:=]\s*"?(\d+)', re.I)
_JSON_R = re.compile(r'"?rightward"?\s*[:=]\s*"?(\d+)', re.I)


def parse_counts(raw: str) -> tuple[int, int, bool]:
    """(leftward, rightward, parsed). The LAST json-like pair first (v3 describes before it
    answers), then the last 'left ... N' / 'right ... N'."""
    ml, mr = _JSON_L.findall(raw), _JSON_R.findall(raw)
    if ml and mr:
        return int(ml[-1]), int(mr[-1]), True
    ml = re.findall(r"left\w*\D{0,20}(\d+)", raw, re.I)
    mr = re.findall(r"right\w*\D{0,20}(\d+)", raw, re.I)
    if ml and mr:
        return int(ml[-1]), int(mr[-1]), True
    return 0, 0, False


def load_worklist(roles: set[str], stems: set[str]) -> list[dict]:
    with WORKLIST.open() as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    out = []
    for r in rows:
        if stems and r["stem"] not in stems:
            continue
        if roles and not (roles & set(r["roles"].split(","))):
            continue
        out.append(r)
    return out


def decode_sampled(mp4: Path, step: int) -> tuple[np.ndarray, int]:
    """Every step-th frame as RGB uint8 (N, H, W, 3), plus the native frame count."""
    cap = cv2.VideoCapture(str(mp4))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {mp4}")
    frames, n = [], 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if n % step == 0:
            frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        n += 1
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames in {mp4}")
    return np.stack(frames), n


class Counter:
    def __init__(self, model_id: str, prompt: str, max_new_tokens: int):
        import torch
        from transformers import AutoProcessor
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_id)
        if "Qwen3-VL" in model_id:
            from transformers import Qwen3VLForConditionalGeneration as Cls
        else:
            from transformers import Qwen2_5_VLForConditionalGeneration as Cls
        self.model = Cls.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda:0",
                                         attn_implementation="sdpa").eval()
        self.max_new_tokens = max_new_tokens
        messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]}]
        self.text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        self.min_total = 128 * 32 * 32

    def ask(self, frames: np.ndarray, fps: float, max_pixels: int) -> tuple[str, int]:
        """One chunk (N, H, W, 3) -> (raw answer, visual tokens)."""
        n = len(frames)
        meta = {"fps": float(fps), "total_num_frames": n, "frames_indices": list(range(n)),
                "duration": n / float(fps)}
        inputs = self.processor(
            text=[self.text], videos=[frames], video_metadata=[meta], do_sample_frames=False,
            size={"shortest_edge": self.min_total, "longest_edge": int(max_pixels) * n},
            return_tensors="pt").to("cuda:0")
        n_vis = int((inputs["input_ids"] == self.processor.video_token_id).sum())
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        new = out[0, inputs["input_ids"].shape[1]:]
        return self.processor.decode(new, skip_special_tokens=True).strip(), n_vis


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--roles", default="test", help="comma list of worklist roles (test | calib)")
    ap.add_argument("--stems", default="", help="comma list; overrides --roles")
    ap.add_argument("--fps", type=float, default=2.0, help="target sampled frames per second of clip time")
    ap.add_argument("--chunk-s", type=float, default=30.0)
    ap.add_argument("--max-pixels", type=int, default=448 * 704, help="per frame, after resize")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--prompt", default="v1", choices=sorted(PROMPTS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-name", default="qwen3vl8b")
    ap.add_argument("--pilot", action="store_true", help="print every raw answer and a truth table at the end")
    ap.add_argument("--max-chunks", type=int, default=0,
                    help="pilot only: first N chunks of each clip; the truth table then counts CVe "
                         "crossings inside the covered frames only")
    args = ap.parse_args()
    if args.max_chunks and not args.pilot:
        ap.error("--max-chunks is for --pilot runs only (partial clips must not be scored)")

    C.require_mount()
    stems = {s for s in args.stems.split(",") if s}
    roles = set() if stems else {r for r in args.roles.split(",") if r}
    rows = load_worklist(roles, stems)
    out_dir = C.RESULTS_DIR / "vlm" / args.out_name / "clips"
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [r for r in rows if not (out_dir / f"{r['stem']}.json").exists()]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(rows)} clips, {len(todo)} to run -> {out_dir}", flush=True)
    prompt = PROMPTS[args.prompt]
    counter = Counter(args.model, prompt, args.max_new_tokens) if todo else None
    if counter is not None:
        print("model loaded", flush=True)

    for k, row in enumerate(todo, 1):
        t0 = time.time()
        rec = {"stem": row["stem"], "camera": row["camera"]}
        frame_rate = float(row["frame_rate"])
        step = max(1, int(round(frame_rate / args.fps)))
        fps = frame_rate / step
        try:
            frames, n_native = decode_sampled(C.mp4_path(rec, "bayes"), step)
        except RuntimeError as e:   # 2026-11-02: one truncated bayes encode (LN_2021-05-19_010004) killed the run
            print(f"[{k}/{len(todo)}] {row['stem']} SKIPPED: {e}", flush=True)
            continue
        per_chunk = max(1, int(round(args.chunk_s * fps)))
        chunks, n_unparsed, left, right = [], 0, 0, 0
        n_use = min(len(frames), args.max_chunks * per_chunk) if args.max_chunks else len(frames)
        for c0 in range(0, n_use, per_chunk):
            fr = frames[c0:c0 + per_chunk]
            t1 = time.time()
            raw, n_vis = counter.ask(fr, fps, args.max_pixels)
            l, r, ok = parse_counts(raw)
            n_unparsed += 0 if ok else 1
            left += l
            right += r
            chunks.append({"t0_s": c0 / fps, "t1_s": (c0 + len(fr)) / fps, "n_frames": int(len(fr)),
                           "visual_tokens": n_vis, "raw": raw, "left": l, "right": r, "parsed": ok,
                           "seconds": time.time() - t1})
            if args.pilot:
                print(f"    {row['stem']} [{c0 / fps:5.0f}-{(c0 + len(fr)) / fps:5.0f}s] "
                      f"{len(fr)} fr {n_vis} tok {time.time() - t1:4.1f}s -> {raw!r}", flush=True)
        up_left = str(row["upstream_is_left"]) in ("1", "True", "true")
        up, dn = (left, right) if up_left else (right, left)
        res = {"stem": row["stem"], "camera": row["camera"], "model": args.model, "prompt": prompt,
               "prompt_id": args.prompt, "fps": fps, "target_fps": args.fps, "step": step,
               "chunk_s": args.chunk_s, "max_pixels": args.max_pixels, "n_native": n_native,
               "frame_rate": frame_rate, "n_sampled": int(len(frames)), "n_chunks": len(chunks),
               "n_covered_native": int(min(n_native, n_use * step)), "partial": bool(n_use < len(frames)),
               "n_unparsed": n_unparsed, "upstream_is_left": up_left,
               "pred_left": left, "pred_right": right, "pred_up": up, "pred_dn": dn,
               "chunks": chunks, "seconds": time.time() - t0}
        out = out_dir / f"{row['stem']}.json"
        tmp = out.with_name(f".{out.name}.tmp")
        tmp.write_text(json.dumps(res, indent=1))
        tmp.rename(out)
        print(f"[{k}/{len(todo)}] {row['stem']} {len(chunks)} chunks, {n_unparsed} unparsed, "
              f"L {left} R {right} -> up {up} dn {dn}  {time.time() - t0:.0f}s", flush=True)

    if args.pilot:
        recs = C.load_records()
        print(f"\n{'stem':<22}{'cam':<10}{'true up':>8}{'true dn':>8}{'pred up':>8}{'pred dn':>8}{'unparsed':>9}{'s/chunk':>8}")
        for row in rows:
            p = out_dir / f"{row['stem']}.json"
            if not p.exists():
                continue
            j = json.loads(p.read_text())
            if j.get("partial"):      # truth inside the covered frames only
                cr = [c for c in C.crossings(recs[row["stem"]], "cve") if c.frame < j["n_covered_native"]]
                tu, td = sum(c.direction == "up" for c in cr), sum(c.direction == "dn" for c in cr)
            else:
                tu, td = C.true_counts(recs[row["stem"]], "cve")
            spc = np.mean([c["seconds"] for c in j["chunks"]]) if j["chunks"] else 0.0
            print(f"{row['stem']:<22}{row['camera']:<10}{tu:>8.0f}{td:>8.0f}{j['pred_up']:>8}{j['pred_dn']:>8}"
                  f"{j['n_unparsed']:>9}{spc:>8.1f}{'  (first %d chunks)' % j['n_chunks'] if j.get('partial') else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
