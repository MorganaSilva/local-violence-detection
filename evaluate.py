import argparse
import csv
import hashlib
import multiprocessing as mp
import re
import statistics
import time
from pathlib import Path

import cv2

from detection import Monitor, load_settings

VIDEO_TYPES = {".mp4", ".avi", ".mov", ".mkv"}
FIELDS = ["clip", "violent", "seconds", "frames", "obstructed", "alerts", "first_alert", "ms_per_frame"]

worker_encoder = None


def list_clips(folder: Path) -> list:
    return sorted(p for p in folder.rglob("*")
                  if p.suffix.lower() in VIDEO_TYPES and not p.name.startswith("._"))


def scene_of(path: Path) -> str:
    #cam1/7.mp4 and cam2/7.mp4 are the same scene
    return "/".join(p for p in path.with_suffix("").parts if not re.fullmatch(r"cam\d+", p))


def split_of(scene: str) -> str:
    #dev = to adjust things, test = only for the final result
    return "dev" if hashlib.md5(scene.encode()).digest()[0] % 2 else "test"


def interval(hits: int, total: int) -> tuple:
    #95% Wilson interval
    if total == 0:
        return 0.0, 1.0
    z, p = 1.96, hits / total
    center = p + z * z / (2 * total)
    margin = z * ((p * (1 - p) + z * z / (4 * total)) / total) ** 0.5
    return (center - margin) / (1 + z * z / total), (center + margin) / (1 + z * z / total)


def run_clip(monitor: Monitor, path: Path, violent: bool) -> dict:
    cap = cv2.VideoCapture(str(path))
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or source_fps <= 0:
        raise RuntimeError(f"Unable to read {path}")

    monitor.reset()
    index = frames = obstructed = alerts = 0
    first_alert, was_on, next_time, spent = None, False, 0.0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = index / source_fps
        index += 1
        if now + 1e-6 < next_time:
            continue
        next_time += 1 / monitor.fps

        start = time.perf_counter()
        out = monitor.process(frame, now)
        spent += time.perf_counter() - start
        frames += 1
        obstructed += out["state"] == "obstructed"
        if out["triggered"] and not was_on:
            alerts += 1
            if first_alert is None:
                first_alert = round(now, 2)
        was_on = out["triggered"]
    cap.release()
    if frames == 0:
        raise RuntimeError(f"No frames in {path}")
    return {"clip": str(path), "violent": violent, "seconds": round(index / source_fps, 2),
            "frames": frames, "obstructed": obstructed, "alerts": alerts,
            "first_alert": first_alert, "ms_per_frame": round(1000 * spent / frames, 1)}


def start_worker(threads: int):
    global worker_encoder
    import torch
    from model import ClipEncoder
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    options = load_settings()["model-settings"]
    worker_encoder = ClipEncoder(options["model-name"], options["device"])


def run_job(job: tuple) -> dict:
    return run_clip(Monitor(worker_encoder, load_settings()), *job)


def summarize(results: list) -> dict:
    violent = [r for r in results if r["violent"]]
    normal = [r for r in results if not r["violent"]]
    firsts = [r["first_alert"] for r in violent if r["alerts"]]
    hours = sum(r["seconds"] for r in normal) / 3600
    return {
        "violent": len(violent),
        "detected": len(firsts),
        "normal": len(normal),
        "false_clips": sum(r["alerts"] > 0 for r in normal),
        "false_per_hour": sum(r["alerts"] for r in normal) / hours if hours else None,
        "median_first_alert": statistics.median(firsts) if firsts else None,
    }


def rate(hits: int, total: int) -> str:
    if total == 0:
        return "no clips"
    low, high = interval(hits, total)
    return f"{hits}/{total} = {hits / total:.0%} (95%: {low:.0%} to {high:.0%})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--violent", type=Path, required=True, help="Folder with violent clips")
    ap.add_argument("--normal", type=Path, required=True, help="Folder with normal clips")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--csv", type=Path, help="Save the result of each clip")
    args = ap.parse_args()

    jobs = []
    for folder, violent in ((args.violent, True), (args.normal, False)):
        if not folder.is_dir():
            ap.error(f"folder not found: {folder}")
        for path in list_clips(folder):
            scene = f"{violent}/{scene_of(path.relative_to(folder))}"
            if args.split in ("all", split_of(scene)):
                jobs.append((path, violent))
    if not jobs:
        ap.error("no videos found")

    results = []
    with mp.get_context("spawn").Pool(args.workers, start_worker, (2,)) as pool:
        for result in pool.imap_unordered(run_job, jobs):
            results.append(result)
            print(f"\r{len(results)}/{len(jobs)} clips", end="", flush=True)
    print()
    results.sort(key=lambda r: r["clip"])

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, FIELDS)
            writer.writeheader()
            writer.writerows(results)

    s = summarize(results)
    print(f"split: {args.split}")
    print("violence detected:   ", rate(s["detected"], s["violent"]))
    print("normal with alert:   ", rate(s["false_clips"], s["normal"]))
    if s["false_per_hour"] is not None:
        print(f"false alerts per hour of normal clips: {s['false_per_hour']:.0f}")
    if s["median_first_alert"] is not None:
        print(f"median time to alert, from the start of the clip: {s['median_first_alert']:.1f}s")


if __name__ == "__main__":
    main()
