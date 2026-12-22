import argparse
import time
from collections import deque
from pathlib import Path

import cv2

from detection import is_alert_label, is_obstructed, label_name, load_alert_names
from model import Model
from recording import Recorder, purge_expired

#settings optimized for WEBCAM C922
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
FRAME_FPS = 15

PURGE_INTERVAL_SECONDS = 3600

RED = (0, 0, 255)
GREEN = (0, 200, 0)
YELLOW = (0, 220, 255)


def draw_overlay(image, title: str, status: str, color: tuple, border: bool):
    h, w = image.shape[:2]
    cv2.rectangle(image, (10, 10), (w - 10, 100), (0, 0, 0), -1)
    cv2.putText(image, title, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(image, status, (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                color, 2, cv2.LINE_AA)
    if border:
        cv2.rectangle(image, (0, 0), (w - 1, h - 1), color, 8)


def purge(directory: Path, retention_days: float):
    for path in purge_expired(directory, retention_days):
        print(f"Expired recording deleted: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0, help="Camera index (C922 is usually 0 if single)")
    ap.add_argument("--binary-settings", action="store_true",
                    help="Deprecated, has no effect: alerts now follow alert-labels in settings.yaml")
    ap.add_argument("--record", action="store_true",
                    help="Save anonymised video to the directory set in settings.yaml")
    args = ap.parse_args()

    model = Model()
    alert_names = load_alert_names(model.settings["label-settings"])
    min_contrast = model.settings["camera-settings"]["min-contrast"]
    rec_settings = model.settings["recording-settings"]
    rec_dir = Path(rec_settings["directory"])
    retention_days = rec_settings["retention-days"]

    #clean old recordings even without --record
    purge(rec_dir, retention_days)
    last_purge = time.time()

    print(f"Starting camera {args.camera} in {FRAME_WIDTH}x{FRAME_HEIGHT} @ {FRAME_FPS}fps")
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open camera {args.camera}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FRAME_FPS)

    recorder = Recorder(rec_dir, FRAME_FPS) if args.record else None

    #smoothing window(janela de suavização)
    hist = deque(maxlen=12)
    last_time = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            now = time.time()
            if (now - last_time) < (1.0 / FRAME_FPS):
                continue
            last_time = now

            if now - last_purge >= PURGE_INTERVAL_SECONDS:
                purge(rec_dir, retention_days)
                last_purge = now

            if is_obstructed(frame, min_contrast):
                hist.clear()  #start the votes again
                overlay = ("Camera covered or without image", "NOT MONITORING", YELLOW, True)
            else:
                ##IMPROVEMENT: Lighting normalization
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb_normalized = cv2.normalize(rgb, None, 0, 255, cv2.NORM_MINMAX)
                label = model.predict(image=rgb_normalized)["label"]

                violence = is_alert_label(label, alert_names)
                hist.append(1 if violence else 0)
                votes = sum(hist)
                triggered = votes >= 8  #minimum of 8 votes of violence in 12 frames (minimo de 8 votos de violência em 12 frames)

                status = "POSSIBLE VIOLENCE - CHECK" if triggered else "No alert"
                overlay = (f"Pred: {label_name(label)}",
                           f"{status}  (votes {votes}/{len(hist)})",
                           RED if triggered or violence else GREEN, triggered)

            if recorder is not None:
                recorder.write(frame, now, lambda image: draw_overlay(image, *overlay))

            draw_overlay(frame, *overlay)
            cv2.imshow("Violence Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        if recorder is not None:
            recorder.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
