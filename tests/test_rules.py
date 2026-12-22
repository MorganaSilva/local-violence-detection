#python -m unittest discover tests
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from detection import is_alert_label, is_obstructed, load_alert_names
from recording import PIXEL_COLUMNS, Recorder, anonymize, purge_expired

SETTINGS = yaml.safe_load((ROOT / "settings.yaml").read_text(encoding="utf-8"))
MIN_CONTRAST = SETTINGS["camera-settings"]["min-contrast"]


def noise(mean, spread, shape=(720, 1280, 3)):
    values = np.random.default_rng(0).normal(mean, spread, shape)
    return np.clip(values, 0, 255).astype(np.uint8)


class Labels(unittest.TestCase):
    def test_project_settings(self):
        labels = SETTINGS["label-settings"]
        names = load_alert_names(labels)
        self.assertEqual([is_alert_label(l, names) for l in labels["labels"]], [True, False])
        self.assertFalse(is_alert_label(labels["default-label"], names))

    def test_unknown_alert_label_is_rejected(self):
        for alerts in (["Violense"], []):
            with self.assertRaises(ValueError):
                load_alert_names({"labels": ["Violence: x"], "alert-labels": alerts})


class Obstruction(unittest.TestCase):
    def test_covered_camera(self):
        self.assertTrue(is_obstructed(np.zeros((720, 1280, 3), np.uint8), MIN_CONTRAST))
        self.assertTrue(is_obstructed(np.full((720, 1280, 3), 255, np.uint8), MIN_CONTRAST))
        self.assertTrue(is_obstructed(noise(12, 25), MIN_CONTRAST))

    def test_dim_scene_is_still_monitored(self):
        scene = np.full((720, 1280, 3), 15, np.uint8)
        scene[200:, 400:800] = 60
        self.assertFalse(is_obstructed(scene, MIN_CONTRAST))


class Recording(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_anonymize_removes_detail(self):
        out = anonymize(noise(128, 60))
        self.assertEqual(out.shape, (720, 1280, 3))
        blocks = PIXEL_COLUMNS * round(PIXEL_COLUMNS * 720 / 1280)
        self.assertLessEqual(len(np.unique(out.reshape(-1, 3), axis=0)), blocks)

    def test_recorder_keeps_duration_and_actual_size(self):
        rec = Recorder(self.dir, fps=15)
        for i in range(11):  #2s at 5fps
            rec.write(noise(128, 60, (480, 640, 3)), 1_700_000_000 + i / 5)
        rec.close()
        cap = cv2.VideoCapture(str(next(self.dir.glob("rec_*.mp4"))))
        self.addCleanup(cap.release)
        self.assertEqual((cap.get(3), cap.get(4)), (640, 480))
        self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT), 31, delta=1)

    def test_recorder_splits_segments(self):
        rec = Recorder(self.dir, fps=1, segment_seconds=10)
        for i in range(0, 25, 5):
            rec.write(noise(128, 60, (48, 64, 3)), 1_700_000_000 + i)
        rec.close()
        self.assertEqual(len(list(self.dir.glob("rec_*.mp4"))), 3)

    def test_purge_only_deletes_own_expired_files(self):
        old, new = "rec_20260101_120000.mp4", "rec_20260109_120000.mp4"
        others = ["ferias.mp4", "rec_20260101_120000.mp4.bak", "rec_99999999_999999.mp4"]
        for name in [old, new, *others]:
            (self.dir / name).touch()
        deleted = purge_expired(self.dir, 7, datetime(2026, 1, 10, 12))
        self.assertEqual([p.name for p in deleted], [old])
        self.assertEqual({p.name for p in self.dir.iterdir()}, {new, *others})

    def test_purge_rejects_invalid_retention(self):
        with self.assertRaises(ValueError):
            purge_expired(self.dir, 0)


if __name__ == "__main__":
    unittest.main()
