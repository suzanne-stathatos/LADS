import numpy as np
import cv2
import os
from PIL import Image, ImageFile
from argparse import ArgumentParser
# import sys
# sys.path.insert(0, '$LADS_HOME/denoiseNtrack')
from setup.background_subtract_frames import get_background_sub_frames

ImageFile.LOAD_TRUNCATED_IMAGES = True

def get_frame_l1_diff_frames(frames):
    '''
    Computes the L1 difference between each frame and the next frame.
    Returns float32 values in [0, 1].
    '''
    # Cast to float in [0,1] first so subtraction doesn't wrap on uint8.
    frames_f = frames.astype(np.float32) / 255.0
    l1_diff_frames = np.abs(frames_f[1:] - frames_f[:-1])

    # Duplicate last difference for final frame
    last_diff = np.abs(frames_f[-1] - frames_f[-2])
    l1_diff_frames = np.concatenate([l1_diff_frames, last_diff[np.newaxis, ...]], axis=0)

    return l1_diff_frames


def parse_args():
    parser = ArgumentParser()
    parser.add_argument('--video-list-file', type=str, required=True,
                        help='Path to a text file with one clip-relative path per line (e.g., "LeftFar/LO_2021-06-11_040004"). Inputs are typically background-subtracted frames.')
    parser.add_argument('--frames-root', type=str, required=True,
                        help='Base directory containing input frame folders (joined with each list entry)')
    parser.add_argument('--output-dir', type=str, required=True,
                        help='Base directory for L1-diff output (mirrors input layout)')
    return parser.parse_args()


def _load_list(path):
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.startswith('#')]


def _sorted_frames(dir_path):
    names = [f for f in os.listdir(dir_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    return sorted(names, key=lambda x: int(os.path.splitext(x)[0]))


if __name__ == "__main__":
    args = parse_args()
    video_list = _load_list(args.video_list_file)
    for rel in video_list:
        print(f'Processing video {rel}')
        raw_video_path = os.path.join(args.frames_root, rel)
        new_video_path = os.path.join(args.output_dir, rel)
        if not os.path.isdir(raw_video_path):
            print(f'Skipping {rel} because input dir does not exist: {raw_video_path}')
            continue
        if os.path.exists(new_video_path) and len(os.listdir(new_video_path)) == len(os.listdir(raw_video_path)):
            print(f'Skipping {rel} because it already exists')
            continue

        else:
            # Get all of the frames in the video
            frame_names = _sorted_frames(raw_video_path)
            frames_paths = [os.path.join(raw_video_path, f) for f in frame_names]
            # Open the frames as images
            frame_imgs = np.stack([cv2.imread(f, cv2.IMREAD_GRAYSCALE) for f in frames_paths])
            
            # Get the l1 frames
            l1_frames = get_frame_l1_diff_frames(frame_imgs)
            # Save the combined image to the folder location 
            os.makedirs(new_video_path, exist_ok=True)

            for i, frame_offset in enumerate(range(len(frame_names))):
                combined_frame_img = np.dstack([
                                                l1_frames[i], 
                                                l1_frames[i], 
                                                l1_frames[i]
                                                ]).astype(np.float32)
                # convert to uint8
                combined_frame_img = (combined_frame_img * 255).astype(np.uint8)
                Image.fromarray(combined_frame_img).save(os.path.join(new_video_path, frame_names[i]), quality=95)