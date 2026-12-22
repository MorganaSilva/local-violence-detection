import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from detection import load_settings, prepare
from evaluate import list_clips
from model import ClipEncoder


def read_frames(path: Path, fps: float) -> tuple:
    cap = cv2.VideoCapture(str(path))
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or source_fps <= 0:
        raise RuntimeError(f"Unable to read {path}")
    frames, index, next_time = [], 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index / source_fps + 1e-6 >= next_time:
            next_time += 1 / fps
            frames.append(prepare(frame))
        index += 1
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames in {path}")
    return frames, index


def main():
    ap = argparse.ArgumentParser(description="Save the CLIP features of each clip (no images are saved)")
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path, help=".npz file")
    ap.add_argument("--fps", type=float, default=12)
    ap.add_argument("--part", default="1/1", help="2/4 = second of four parts, to run in parallel")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    part, parts = map(int, args.part.split("/"))

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    options = load_settings()["model-settings"]
    encoder = ClipEncoder(options["model-name"], options["device"])
    features, names, lengths, sizes = [], [], [], []
    for path in list_clips(args.folder)[part - 1::parts]:
        frames, total = read_frames(path, args.fps)
        features.append(encoder.images(frames))
        names.append(path.relative_to(args.folder).as_posix())
        lengths.append(len(frames))
        sizes.append((total, *frames[0].shape[:2]))
    np.savez(args.output, features=np.concatenate(features), names=names,
             lengths=lengths, sizes=sizes, fps=args.fps)
    print(f"{len(names)} clips, {sum(lengths)} frames -> {args.output}")


if __name__ == "__main__":
    main()
