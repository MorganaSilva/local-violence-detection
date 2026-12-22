import re
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

NAME_FORMAT = "rec_%Y%m%d_%H%M%S.mp4"
NAME_PATTERN = re.compile(r"rec_\d{8}_\d{6}\.mp4")
PIXEL_COLUMNS = 40  #lower = more pixelated


def anonymize(frame: np.ndarray) -> np.ndarray:
    #pixelate everything, the opencv face detector misses too many faces
    h, w = frame.shape[:2]
    rows = max(1, round(PIXEL_COLUMNS * h / w))
    small = cv2.resize(frame, (PIXEL_COLUMNS, rows), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def purge_expired(directory: Path, retention_days: float, now: datetime = None) -> list:
    #only deletes rec_*.mp4 files created here, nothing else in the folder
    if retention_days <= 0:
        raise ValueError("retention-days must be greater than 0")
    limit = (now or datetime.now()) - timedelta(days=retention_days)
    deleted = []
    if not directory.is_dir():
        return deleted
    for path in sorted(directory.iterdir()):
        if not NAME_PATTERN.fullmatch(path.name) or path.is_symlink() or not path.is_file():
            continue
        try:
            created = datetime.strptime(path.name, NAME_FORMAT)
        except ValueError:
            continue
        if created < limit:
            path.unlink()
            deleted.append(path)
    return deleted


class Recorder:
    #new file every hour, so old parts can be deleted while still recording
    def __init__(self, directory: Path, fps: float, segment_seconds: float = 3600):
        self.directory = directory
        self.fps = fps
        self.segment_seconds = segment_seconds
        self.writer = None
        self.size = None
        directory.mkdir(parents=True, exist_ok=True)

    def _open(self, size: tuple, now: float):
        self.close()
        path = self.directory / datetime.fromtimestamp(now).strftime(NAME_FORMAT)
        #use the real frame size, with a wrong size opencv saves nothing and gives no error
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                      self.fps, size)
        if not self.writer.isOpened():
            raise RuntimeError(f"Unable to write recording {path}")
        self.size, self.started, self.written = size, now, 0

    def write(self, frame: np.ndarray, now: float, draw_overlay=None):
        size = (frame.shape[1], frame.shape[0])
        if (self.writer is None or size != self.size
                or now - self.started >= self.segment_seconds):
            self._open(size, now)
        safe = anonymize(frame)
        #text goes after the pixelation, otherwise you can't read it
        if draw_overlay:
            draw_overlay(safe)
        #model is slower than the fps, repeat frames so the video doesn't speed up
        due = int((now - self.started) * self.fps) + 1
        while self.written < due:
            self.writer.write(safe)
            self.written += 1

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
