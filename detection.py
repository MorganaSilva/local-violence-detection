import cv2
import numpy as np

DEFAULT_ALERT_LABELS = ("violence",)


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
