import argparse
import time
from pathlib import Path

import cv2

from detection import Monitor, load_settings
from model import ClipEncoder
from recording import Recorder, anonymize, purge_expired

#settings optimized for WEBCAM C922
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
FRAME_FPS = 15

PURGE_INTERVAL_SECONDS = 3600
WINDOW = "Violence Detection"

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


def window_closed() -> bool:
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:  #on mac it raises an error when the window is gone
        return True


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
    ap.add_argument("--show-original", action="store_true",
                    help="Show the real image in the window (default: pixelated)")
    args = ap.parse_args()

    settings = load_settings()
    clip_settings = settings["model-settings"]
    encoder = ClipEncoder(clip_settings["model-name"], clip_settings["device"])
    monitor = Monitor(encoder, settings)
    max_minutes = settings["camera-settings"]["max-minutes"]
    if max_minutes < 0:
        raise ValueError("max-minutes must be 0 (no limit) or more")
    rec_settings = settings["recording-settings"]
    rec_dir = Path(rec_settings["directory"])
    retention_days = rec_settings["retention-days"]

    #clean old recordings even without --record
    purge(rec_dir, retention_days)
    last_purge = time.time()

    print(f"Starting camera {args.camera} in {FRAME_WIDTH}x{FRAME_HEIGHT} @ {FRAME_FPS}fps")
    recorder = Recorder(rec_dir, monitor.fps) if args.record else None
    cap = cv2.VideoCapture(args.camera)

    next_time = 0.0

    #everything after opening the camera stays in the try, so it is always turned off
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open camera {args.camera}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, FRAME_FPS)
        started = time.time()
        print("CAMERA ON - press q or close the window to turn it off")

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            now = time.time()
            if max_minutes and now - started >= max_minutes * 60:
                print(f"Time limit reached ({max_minutes} min)")
                break
            if now < next_time:
                continue
            #keeps the average fps right even if the camera has another fps
            next_time = max(next_time + 1.0 / monitor.fps, now - 1.0 / monitor.fps)

            if now - last_purge >= PURGE_INTERVAL_SECONDS:
                purge(rec_dir, retention_days)
                last_purge = now

            out = monitor.process(frame, now)
            if out["state"] in ("obstructed", "slow"):
                overlay = (out["text"], "NOT MONITORING", YELLOW, True)
            else:
                status = "POSSIBLE VIOLENCE - CHECK" if out["triggered"] else "No alert"
                overlay = (out["text"], f"{status}  (votes {out['votes']}/{len(monitor.hist)})",
                           RED if out["triggered"] or out["violence"] else GREEN,
                           out["triggered"])

            if recorder is not None:
                recorder.write(frame, now, lambda image: draw_overlay(image, *overlay))

            shown = frame if args.show_original else anonymize(frame)
            draw_overlay(shown, *overlay)
            cv2.imshow(WINDOW, shown)
            if cv2.waitKey(1) & 0xFF == ord('q') or window_closed():
                break

    except KeyboardInterrupt:
        pass  #ctrl+c

    finally:
        cap.release()
        print("CAMERA OFF")
        if recorder is not None:
            recorder.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
