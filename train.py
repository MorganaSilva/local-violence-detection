import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from detection import movement


def new_classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1e-3, max_iter=2000))


def load(data) -> tuple:
    clips = np.split(data["features"], np.cumsum(data["lengths"])[:-1])
    violent = np.array([Path(str(n)).parts[0] == "Violence" for n in data["names"]])
    cameras = np.array([f"{w}x{h}" for _, h, w in data["sizes"]])  #each camera has its own size
    return np.array([movement(c) for c in clips]), violent, cameras


def score_unseen_cameras(x: np.ndarray, violent: np.ndarray, cameras: np.ndarray) -> np.ndarray:
    #each camera is scored by a model that never saw it
    scores = np.zeros(len(x))
    for camera in np.unique(cameras):
        test = cameras == camera
        model = new_classifier().fit(x[~test], violent[~test])
        scores[test] = model.predict_proba(x[test])[:, 1]
    return scores


def detected_at(scores: np.ndarray, violent: np.ndarray, false_rate: float) -> float:
    #violent clips above the score that only false_rate of the normal ones reach
    return float((scores[violent] > np.quantile(scores[~violent], 1 - false_rate)).mean())


def main():
    ap = argparse.ArgumentParser(description="Train the movement classifier on Bus Violence")
    ap.add_argument("features", type=Path, help=".npz from extract_features.py")
    ap.add_argument("--save", type=Path, help="Save the final classifier (.npz)")
    args = ap.parse_args()

    data = np.load(args.features)
    x, violent, cameras = load(data)
    scores = score_unseen_cameras(x, violent, cameras)
    print("Each camera tested by a model that never saw it:")
    for camera in np.unique(cameras):
        k = cameras == camera
        s, v = scores[k], violent[k]
        print(f"{camera:>9}: right {((s >= 0.5) == v).mean():.0%} | AUC {roc_auc_score(v, s):.2f} | "
              f"detected with 5% false: {detected_at(s, v, 0.05):.0%} | with 1%: {detected_at(s, v, 0.01):.0%}")

    if args.save:
        scaler, model = new_classifier().fit(x, violent).named_steps.values()
        np.savez(args.save, mean=scaler.mean_, scale=scaler.scale_,
                 weights=model.coef_[0], bias=model.intercept_[0],
                 fps=data["fps"], frames=int(np.median(data["lengths"])))


if __name__ == "__main__":
    main()
