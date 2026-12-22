#python -m unittest discover tests
import contextlib
import io
import sys
import tempfile
import types
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from detection import Monitor, MovementDetector, is_alert_label, is_obstructed, load_alert_names, movement
from evaluate import interval, list_clips, scene_of, split_of, summarize
from train import detected_at, new_classifier, score_unseen_cameras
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


class FakeEncoder:
    #labels: the image matches the first or the second text / movement: only the brightness
    def __init__(self, violent=None):
        self.violent = violent

    def texts(self, sentences):
        return np.eye(len(sentences))

    def images(self, frames):
        if self.violent is None:
            return np.array([[frame.mean() / 255] for frame in frames])
        return np.tile([1.0, 0.0] if self.violent else [0.0, 1.0], (len(frames), 1))


def options(detector="labels", path=""):
    return {**SETTINGS, "detector-settings": {
        "detector": detector, "movement-model": path, "movement-threshold": 0.7}}


class Monitoring(unittest.TestCase):
    def setUp(self):
        self.scene = np.zeros((90, 160, 3), np.uint8)
        self.scene[:, 80:] = 200
        self.black = np.zeros((90, 160, 3), np.uint8)
        #a second scene with another brightness, going from one to the other is "movement"
        self.other = self.scene.copy()
        self.other[:, 20:] = 200
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "movement.npz"
        np.savez(self.path, mean=[0] * 3, scale=[1] * 3, weights=[100, 0, 0], bias=-5, fps=10, frames=5)

    def movement(self):
        return Monitor(FakeEncoder(), options("movement", self.path))

    def test_alerts_on_the_eighth_vote(self):
        monitor = Monitor(FakeEncoder(True), options())
        fired = [monitor.process(self.scene, i)["triggered"] for i in range(8)]
        self.assertEqual(fired, [False] * 7 + [True])

    def test_normal_scene_never_alerts(self):
        for monitor in (Monitor(FakeEncoder(False), options()), self.movement()):
            self.assertFalse(any(monitor.process(self.scene, i / 10)["triggered"] for i in range(30)))

    def test_covered_camera_clears_votes(self):
        monitor = Monitor(FakeEncoder(True), options())
        for i in range(7):
            monitor.process(self.scene, i)
        self.assertEqual(monitor.process(self.black, 8)["state"], "obstructed")
        self.assertEqual(monitor.process(self.scene, 9)["votes"], 1)

    def test_low_similarity_uses_the_default_label(self):
        encoder = FakeEncoder(True)
        encoder.images = lambda frames: np.array([[0.2, 0.1]])  #below the limit of 0.225
        out = Monitor(encoder, options()).process(self.scene, 0)
        self.assertEqual((out["text"], out["violence"]), ("Pred: non-violence", False))

    def test_movement_alerts_when_the_scene_changes(self):
        monitor = self.movement()
        out = [monitor.process([self.scene, self.other][i % 2], i / 10) for i in range(20)]
        self.assertEqual([o["state"] for o in out[:5]], ["starting"] * 4 + ["ok"])
        self.assertEqual([o["triggered"] for o in out].index(True), 11)

    def test_movement_does_not_alert_when_too_slow(self):
        monitor = self.movement()
        out = [monitor.process([self.scene, self.other][i % 2], i / 5) for i in range(20)]
        self.assertEqual(out[-1]["state"], "slow")
        self.assertFalse(any(o["triggered"] for o in out))

    def test_covered_camera_restarts_the_movement_window(self):
        monitor = self.movement()
        for i in range(8):
            monitor.process(self.scene, i / 10)
        monitor.process(self.black, 0.8)
        self.assertEqual(monitor.process(self.scene, 0.9)["state"], "starting")

    def test_model_in_the_repository_opens(self):
        path = ROOT / SETTINGS["detector-settings"]["movement-model"]
        detector = MovementDetector(FakeEncoder(), options("movement", path))
        clip = np.random.default_rng(0).normal(size=(detector.features.maxlen, 512))
        self.assertTrue(0 <= detector.score(clip) <= 1)

    def test_bad_settings_stop_at_startup(self):
        with self.assertRaises(FileNotFoundError):
            Monitor(FakeEncoder(), options("movement", "nothing.npz"))
        with self.assertRaises(ValueError):
            Monitor(FakeEncoder(), options("moviment"))


class FakeCamera:
    def __init__(self, opened=True):
        self.opened, self.released, self.reads = opened, False, 0
        self.image = noise(128, 60, (240, 320, 3))
        self.image[:, :160] //= 4  #needs contrast, or it counts as covered

    def isOpened(self):
        return self.opened

    def set(self, *args):
        pass

    def read(self):
        self.reads += 1
        if self.reads > 50:
            raise AssertionError("the camera did not stop")
        return True, self.image.copy()

    def release(self):
        self.released = True


class CameraPrivacy(unittest.TestCase):
    def run_webcam(self, *args, camera=None, key=-1, visible=1.0, minutes=0):
        camera = camera or FakeCamera()
        settings = {**options(), "camera-settings": {"min-contrast": 5, "max-minutes": minutes}}
        clock = iter(range(10**6))
        fake = types.ModuleType("model")
        fake.ClipEncoder = lambda name, device: FakeEncoder(False)
        shown = []
        with mock.patch.dict(sys.modules, {"model": fake}):
            sys.modules.pop("webcam", None)
            import webcam
        with mock.patch.object(sys, "argv", ["webcam.py", *args]), \
                mock.patch.object(webcam, "purge"), \
                mock.patch.object(webcam, "load_settings", lambda: settings), \
                mock.patch.object(webcam.time, "time", lambda: next(clock)), \
                mock.patch.object(cv2, "VideoCapture", lambda index: camera), \
                mock.patch.object(cv2, "imshow", lambda name, image: shown.append(image)), \
                mock.patch.object(cv2, "waitKey", mock.Mock(side_effect=key) if isinstance(key, type) else lambda ms: key), \
                mock.patch.object(cv2, "getWindowProperty", mock.Mock(side_effect=[visible] * 100)), \
                mock.patch.object(cv2, "destroyAllWindows"), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                webcam.main()
            finally:
                self.assertTrue(camera.released)
        return camera, shown

    def test_turns_off_with_q_closed_window_and_ctrl_c(self):
        for case in ({"key": ord("q")}, {"visible": 0.0}, {"visible": cv2.error("gone")},
                     {"key": KeyboardInterrupt}):
            with self.subTest(case=case):
                camera, _ = self.run_webcam(**case)
                self.assertEqual(camera.reads, 1)

    def test_turns_off_by_itself(self):
        camera, _ = self.run_webcam(minutes=0.2)
        self.assertLess(camera.reads, 15)

    def test_released_when_camera_fails(self):
        with self.assertRaises(RuntimeError):
            self.run_webcam(camera=FakeCamera(opened=False))

    def test_window_is_pixelated_unless_asked(self):
        #below line 110 there is no text over the image
        camera, shown = self.run_webcam(key=ord("q"))
        np.testing.assert_array_equal(shown[0][110:], anonymize(camera.image)[110:])
        camera, shown = self.run_webcam("--show-original", key=ord("q"))
        np.testing.assert_array_equal(shown[0][110:], camera.image[110:])


class Evaluation(unittest.TestCase):
    def test_both_cameras_of_a_scene_stay_in_the_same_split(self):
        for i in range(50):
            a, b = Path(f"violent/cam1/{i}.mp4"), Path(f"violent/cam2/{i}.mp4")
            self.assertEqual(scene_of(a), scene_of(b))
            self.assertEqual(split_of(scene_of(a)), split_of(scene_of(b)))
        self.assertNotEqual(scene_of(Path("violent/cam1/1.mp4")),
                            scene_of(Path("non-violent/cam1/1.mp4")))

    def test_list_clips_ignores_mac_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("a.mp4", "._a.mp4", "notes.txt"):
                (Path(tmp) / name).touch()
            self.assertEqual([p.name for p in list_clips(Path(tmp))], ["a.mp4"])

    def test_summary(self):
        def clip(violent, alerts, first):
            return {"violent": violent, "alerts": alerts, "first_alert": first, "seconds": 1800}
        out = summarize([clip(True, 2, 3.0), clip(True, 0, None),
                         clip(False, 3, 1.0), clip(False, 0, None)])
        self.assertEqual((out["detected"], out["violent"]), (1, 2))
        self.assertEqual((out["false_clips"], out["normal"]), (1, 2))
        self.assertEqual(out["false_per_hour"], 3)
        self.assertEqual(out["median_first_alert"], 3.0)

    def test_interval(self):
        low, high = interval(50, 100)
        self.assertAlmostEqual(low, 0.404, places=3)
        self.assertAlmostEqual(high, 0.596, places=3)


class Training(unittest.TestCase):
    def test_movement_ignores_a_still_scene(self):
        still = np.tile(np.random.default_rng(0).normal(size=512), (10, 1))
        np.testing.assert_allclose(movement(still), 0, atol=1e-12)
        self.assertGreater(movement(still + np.eye(10, 512)).sum(), 0)

    def test_repeated_images_do_not_hide_the_movement(self):
        #same walk, once with a new image per frame and once with each image twice
        walk = np.random.default_rng(0).normal(size=(40, 64)).cumsum(0)
        normal, repeated = walk[:20], np.repeat(walk[:20:2], 2, axis=0)
        ratio = movement(repeated)[64:].sum() / movement(normal)[64:].sum()
        self.assertAlmostEqual(ratio, 1, delta=0.2)

    def test_camera_is_never_used_to_score_itself(self):
        #camera "b" has the labels swapped: training on it would hide the mistake
        rng = np.random.default_rng(0)
        violent = np.tile([True, False], 100)
        cameras = np.repeat(["a", "b"], 100)
        x = rng.normal(size=(200, 4))
        x[:, 0] += np.where(violent == (cameras == "a"), 5, -5)
        scores = score_unseen_cameras(x, violent, cameras)
        self.assertLess(((scores >= 0.5) == violent).mean(), 0.1)

    def test_saved_classifier_gives_the_same_score(self):
        rng = np.random.default_rng(0)
        clips = rng.normal(size=(40, 6, 3)) * np.linspace(0.1, 2, 40)[:, None, None]
        x = np.array([movement(c) for c in clips])
        trained = new_classifier().fit(x, np.arange(40) >= 20)
        scaler, model = trained.named_steps.values()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.npz"
            np.savez(path, mean=scaler.mean_, scale=scaler.scale_, weights=model.coef_[0],
                     bias=model.intercept_[0], fps=12, frames=6)
            detector = MovementDetector(FakeEncoder(), options("movement", path))
        self.assertAlmostEqual(detector.score(clips[5]), trained.predict_proba(x[5:6])[0, 1])

    def test_detected_at(self):
        violent = np.array([True] * 2 + [False] * 100)
        scores = np.r_[0.5, 2.0, np.linspace(0, 1, 100)]
        self.assertEqual(detected_at(scores, violent, 0.05), 0.5)


if __name__ == "__main__":
    unittest.main()
