from collections import deque
from pathlib import Path

import cv2
import numpy as np
import yaml

DEFAULT_ALERT_LABELS = ("violence",)


def load_settings(path: str = "./settings.yaml") -> dict:
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def label_name(label: str) -> str:
    #"Violence: punches, kicks" -> "violence"
    return label.split(":", 1)[0].strip().lower()


def load_alert_names(label_settings: dict) -> set:
    #a typo in settings.yaml would mean no alerts at all, so stop here
    alerts = label_settings.get("alert-labels", DEFAULT_ALERT_LABELS)
    names = {label_name(a) for a in alerts}
    known = {label_name(l) for l in label_settings["labels"]}
    if not names or names - known:
        raise ValueError(
            f"alert-labels {sorted(names)} must be non-empty and match "
            f"the label names {sorted(known)}")
    return names


def is_alert_label(label: str, alert_names: set) -> bool:
    #don't use "in" here: "non-violence" also contains "violence"
    return label_name(label) in alert_names


def is_obstructed(frame: np.ndarray, min_contrast: float) -> bool:
    #covered camera = almost no contrast. Resize first to get rid of the noise
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA)
    return float(small.std()) < min_contrast


def prepare(frame: np.ndarray) -> np.ndarray:
    ##IMPROVEMENT: Lighting normalization
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return cv2.normalize(rgb, None, 0, 255, cv2.NORM_MINMAX)


def movement(clip: np.ndarray) -> np.ndarray:
    #how much the scene changes, without what it looks like (room, clothes...)
    #compares with 2 and 4 frames before: some cameras repeat images, and then the neighbor is equal
    changes = [np.abs(clip[gap:] - clip[:-gap]).mean(0) for gap in (2, 4)]
    return np.concatenate([clip.std(0), *changes])


class LabelDetector:
    #first version: compares each frame with the texts in settings.yaml
    fps = 15

    def __init__(self, encoder, settings: dict):
        self.encoder = encoder
        options = settings["label-settings"]
        self.alert_names = load_alert_names(options)
        self.labels, self.default = options["labels"], options["default-label"]
        self.threshold = settings["model-settings"]["prediction-threshold"]
        #clip was trained with photo captions, so a caption works better than loose words
        self.captions = encoder.texts([f"a photo of {label}" for label in self.labels])

    def reset(self):
        pass

    def check(self, frame: np.ndarray, now: float) -> dict:
        similarity = self.captions @ self.encoder.images([prepare(frame)])[0]
        best = int(similarity.argmax())
        label = self.labels[best] if similarity[best] >= self.threshold else self.default
        return {"state": "ok", "text": f"Pred: {label_name(label)}",
                "violence": is_alert_label(label, self.alert_names)}


class MovementDetector:
    #trained with train.py: looks at the last frames together
    def __init__(self, encoder, settings: dict):
        self.encoder = encoder
        options = settings["detector-settings"]
        path = Path(options["movement-model"])
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} not found. Train it (see README) or use detector: 'labels' in settings.yaml")
        with np.load(path) as saved:
            self.mean, self.scale = saved["mean"], saved["scale"]
            self.weights, self.bias = saved["weights"], float(saved["bias"])
            self.fps, frames = float(saved["fps"]), int(saved["frames"])
        self.threshold = options["movement-threshold"]
        self.features = deque(maxlen=frames)
        self.times = deque(maxlen=frames)

    def reset(self):
        self.features.clear()
        self.times.clear()

    def score(self, clip: np.ndarray) -> float:
        value = (movement(clip) - self.mean) / self.scale @ self.weights + self.bias
        return float(1 / (1 + np.exp(-value)))

    def check(self, frame: np.ndarray, now: float) -> dict:
        self.features.append(self.encoder.images([prepare(frame)])[0])
        self.times.append(now)
        if len(self.features) < self.features.maxlen:
            return {"state": "starting", "text": "Starting...", "violence": False}

        #with fewer frames per second everything looks like fast movement
        expected = (len(self.times) - 1) / self.fps
        if self.times[-1] - self.times[0] > 1.3 * expected:
            return {"state": "slow", "text": "Computer too slow", "violence": False}
        score = self.score(np.array(self.features))
        return {"state": "ok", "text": f"Movement score: {score:.2f} (limit {self.threshold})",
                "violence": score >= self.threshold}


DETECTORS = {"labels": LabelDetector, "movement": MovementDetector}


class Monitor:
    #same rules for the webcam and for evaluate.py
    def __init__(self, encoder, settings: dict):
        name = settings["detector-settings"]["detector"]
        if name not in DETECTORS:
            raise ValueError(f"detector must be one of {sorted(DETECTORS)}, not {name!r}")
        self.detector = DETECTORS[name](encoder, settings)
        self.fps = self.detector.fps
        self.min_contrast = settings["camera-settings"]["min-contrast"]
        #smoothing window(janela de suavização)
        self.hist = deque(maxlen=12)

    def reset(self):
        self.hist.clear()
        self.detector.reset()

    def process(self, frame: np.ndarray, now: float) -> dict:
        if is_obstructed(frame, self.min_contrast):
            self.reset()  #start the votes again
            out = {"state": "obstructed", "text": "Camera covered or without image", "violence": False}
        else:
            out = self.detector.check(frame, now)
            if out["state"] == "ok":
                self.hist.append(1 if out["violence"] else 0)
            else:
                self.hist.clear()
        out["votes"] = sum(self.hist)
        #minimum of 8 votes of violence in 12 frames (minimo de 8 votos de violência em 12 frames)
        out["triggered"] = out["votes"] >= 8
        return out
