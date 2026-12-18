"""Tests for the deep-learning gesture path.

The numpy inference path is covered unconditionally; the torch tests are
skipped when torch is not installed, because the trained model is shipped as
an npz and users are not expected to have torch.

    PYTHONPATH=src python -m unittest qa.test_vpet_dl
    VPET_DL_SLOW=1 ... to include the one-epoch training smoke test
"""
import json
import os
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ring.apps.vpet import dl, dl_data, gestures
from ring.apps.vpet.gestures import LABELS, WINDOW

try:
    import torch
except ImportError:                                       # pragma: no cover
    torch = None

FOLDER = Path(__file__).resolve().parents[1] / "data" / "vpet_full"
LENGTH = 40
FEATURE_DIM = 80


def frozen_net(arch=None, feature_dim=FEATURE_DIM, seed=7):
    """A torch model with fixed weights, for comparing the two implementations."""
    torch.manual_seed(seed)
    net = dl.torch_module()(arch or dl.Arch(), len(LABELS), feature_dim=feature_dim).eval()
    with torch.no_grad():
        for parameter in net.parameters():
            parameter.copy_(torch.randn_like(parameter) * .1)
        for buffer in net.buffers():
            buffer.copy_(torch.ones_like(buffer) * .5)
    return net


def numpy_model(net, arch, *, feature_dim=FEATURE_DIM, threshold=.5, margin=0.0,
                raw_mean=None, raw_scale=None, align=False):
    meta = dict(version=1, kind="cnn", labels=list(LABELS), arch=asdict(arch), rate=50,
                length=LENGTH, detrend=True, align=align, feature_dim=feature_dim,
                raw_mean=(np.zeros(6) if raw_mean is None else raw_mean).tolist(),
                raw_scale=(np.ones(6) if raw_scale is None else raw_scale).tolist(),
                vec_mean=np.zeros(FEATURE_DIM).tolist(), vec_scale=np.ones(FEATURE_DIM).tolist(),
                threshold=threshold, margin=margin, cooldown=.8, approved=True)
    weights = {k: v.detach().numpy().astype(np.float32) for k, v in net.state_dict().items()}
    return dl.NumpyModel(weights, meta)


def write_trial(path, *, label, session, samples=60, step=.02):
    """A synthetic recording that ``dl_data.read_trial`` accepts."""
    rows = [dict(type="trial", label=label, session=session, ring="RingoF9AF",
                 wearing="right_index_up")]
    rows += [dict(type="imu", timestamp=i * step, acc=[0.0, 0.0, 9.8], gyr=[1.0, 0.0, 0.0])
             for i in range(samples)]
    rows.append(dict(complete=True))
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


class TorchFreeTests(unittest.TestCase):
    def test_labels_contract(self):
        self.assertEqual(tuple(dl.LABELS), tuple(LABELS))
        self.assertIn(dl.NEGATIVE, LABELS)
        self.assertEqual(dl.THRESHOLDS[0], 0.0)
        self.assertEqual(dl.THRESHOLDS[-1], .9)
        self.assertEqual(list(dl.THRESHOLDS), sorted(dl.THRESHOLDS))
        self.assertIn(0.0, dl.MARGINS)
        self.assertEqual(dl.GATE_NEGATIVE_MINUTES, 10)

    def test_trial_windows_shape_and_reference_windows(self):
        if not FOLDER.exists():                            # pragma: no cover
            self.skipTest("data/vpet_full is not present")
        skipped = []
        trials = dl_data.load_trials(FOLDER, skipped=skipped)
        self.assertEqual(len(trials), 628)
        self.assertEqual(len(skipped), 2)                  # the two sub-window takes
        for trial in trials:
            for split in ("eval", "train"):
                raw = trial[split]["raw"]
                self.assertEqual(raw.shape[1:], (6, LENGTH))
                self.assertEqual(trial[split]["vec"].shape[1], FEATURE_DIM)
                self.assertTrue(np.isfinite(raw).all())
        wave = [t for t in trials if t["session"] == "s01" and t["label"] == "wave"][0]
        for end, window in zip(wave["eval"]["ends"], wave["eval"]["raw"]):
            again = dl_data.resample(wave["times"], wave["values"], end, LENGTH, detrend=True)
            self.assertTrue(np.allclose(again, window, atol=1e-5))

    def test_prepare_reproduces_the_reference_window(self):
        if not FOLDER.exists():                            # pragma: no cover
            self.skipTest("data/vpet_full is not present")
        trial = [t for t in dl_data.load_trials(FOLDER) if t["session"] == "s02"
                 and t["label"] == "tap"][0]
        end = trial["cue_time"] + WINDOW
        samples = [(float(t), list(v)) for t, v in
                   zip(trial["times"], trial["values"]) if t <= end]
        self.assertGreaterEqual(len(samples), 12)
        net = frozen_net(seed=3)
        model = numpy_model(net, dl.Arch())
        prepared = model.prepare(samples)
        self.assertIsNotNone(prepared)
        self.assertEqual(prepared["raw"].shape, (6, LENGTH))
        reference = dl_data.resample(trial["times"], trial["values"], samples[-1][0], LENGTH,
                                     detrend=True).astype(np.float32)
        self.assertTrue(np.allclose(prepared["raw"], reference, atol=1e-5))
        self.assertEqual(prepared["feat"].shape, (FEATURE_DIM,))

    def test_prepare_declines_short_and_stale_windows(self):
        net = frozen_net(seed=4)
        model = numpy_model(net, dl.Arch())
        values = np.zeros((6,))
        self.assertIsNone(model.prepare([]))
        self.assertIsNone(model.prepare([(0.02 * i, values) for i in range(5)]))
        short = [(0.02 * i, values) for i in range(20)]     # 0.38 s, below one window
        self.assertIsNone(model.prepare(short))

    def test_align_rotation_maps_the_resting_direction_to_z(self):
        for offset in (np.array([1., 2., 3.]), np.array([-.3, .5, -9.8]),
                       np.array([0., 0., -1.])):
            rotation = dl_data.align_rotation(offset)
            self.assertTrue(np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-5))
            self.assertAlmostEqual(float(np.linalg.det(rotation)), 1.0, places=5)
            unit = offset / np.linalg.norm(offset)
            self.assertTrue(np.allclose(rotation @ unit, [0., 0., 1.], atol=1e-5))
        identity = dl_data.align_rotation(np.zeros(3))
        self.assertTrue(np.allclose(identity, np.eye(3)))

    def test_gravity_alignment_rotates_the_resting_direction_onto_z(self):
        rng = np.random.default_rng(3)
        times = np.arange(160) * .02
        values = rng.normal(0, .5, size=(len(times), 6))
        values[:, :3] += np.array([2.0, -1.0, 9.0])        # the resting direction
        bare = dl_data.resample(times, values, times[-1], LENGTH, detrend=False)
        aligned = dl_data.resample(times, values, times[-1], LENGTH,
                                   detrend=False, align=True)
        quarter = max(10, LENGTH // 4)
        rest = np.median(bare[:3, :quarter], axis=1)
        self.assertGreater(float(np.linalg.norm(rest[:2])), 1.0)
        rotation = dl_data.align_rotation(rest)
        self.assertTrue(np.allclose(rotation @ rest,
                                    [0., 0., np.linalg.norm(rest)], atol=1e-5))
        # the window is rotated by exactly that rotation, acc and gyro together
        self.assertTrue(np.allclose(aligned[:3], rotation @ bare[:3], atol=1e-5))
        self.assertTrue(np.allclose(aligned[3:], rotation @ bare[3:], atol=1e-5))
        # the first-quarter median is a noisy estimate of the resting direction,
        # so the measured tilt shrinks to that estimation noise level instead of
        # landing on zero (a rotation does not commute with a per-axis median)
        turned = np.median(aligned[:3, :quarter], axis=1)
        self.assertLess(float(np.linalg.norm(turned[:2])), 1.0)
        self.assertAlmostEqual(float(np.linalg.norm(turned)),
                               float(np.linalg.norm(rest)), places=1)
        # rigid rotation: per-sample magnitudes survive exactly
        self.assertTrue(np.allclose(np.linalg.norm(bare[:3], axis=0),
                                    np.linalg.norm(aligned[:3], axis=0), atol=1e-4))
        self.assertTrue(np.allclose(np.linalg.norm(bare[3:], axis=0),
                                    np.linalg.norm(aligned[3:], axis=0), atol=1e-4))

    def test_prepare_applies_the_alignment_flag(self):
        if not FOLDER.exists():                            # pragma: no cover
            self.skipTest("data/vpet_full is not present")
        trial = [t for t in dl_data.load_trials(FOLDER) if t["session"] == "s02"
                 and t["label"] == "tap"][0]
        end = trial["cue_time"] + WINDOW
        samples = [(float(t), list(v)) for t, v in
                   zip(trial["times"], trial["values"]) if t <= end]
        model = numpy_model(frozen_net(seed=5), dl.Arch(), align=True)
        self.assertTrue(model.align)
        prepared = model.prepare(samples)
        reference = dl_data.resample(trial["times"], trial["values"], samples[-1][0], LENGTH,
                                     detrend=True, align=True).astype(np.float32)
        self.assertTrue(np.allclose(prepared["raw"], reference, atol=1e-5))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.npz"
            model.save(path)
            self.assertTrue(dl.NumpyModel.load(path).align)

    def test_npz_roundtrip_and_model_load(self):
        arch = dl.Arch()
        net = frozen_net(arch, seed=5)
        model = numpy_model(net, arch)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.npz"
            model.save(path)
            loaded = gestures.Model.load(path)
            self.assertIsInstance(loaded, dl.NumpyModel)
            self.assertEqual(loaded.labels, list(LABELS))
            self.assertEqual(loaded.length, LENGTH)
            prepared = dict(raw=np.zeros((6, LENGTH), dtype=np.float32),
                            feat=np.zeros(FEATURE_DIM, dtype=np.float32))
            label, confidence = loaded.predict(prepared)
            expected = model.predict(prepared)
            self.assertEqual((label, confidence), expected)
            self.assertIn(label, LABELS)
            self.assertEqual(label == dl.NEGATIVE, confidence == 0.0)

    def test_gate_and_score(self):
        perfect = dict(precision=1.0, recall=1.0, false_positives_on_negative=0)
        self.assertEqual(dl.score(perfect), 1.0)
        weak = dict(precision=.5, recall=.4, false_positives_on_negative=3)
        self.assertEqual(dl.score(weak), .25)
        self.assertTrue(dl.gate(list(LABELS), perfect, 10.0))
        self.assertFalse(dl.gate(list(LABELS), perfect, 9.99))
        self.assertFalse(dl.gate(list(LABELS), weak, 10.0))
        self.assertFalse(dl.gate(list(LABELS) + ["ghost"], perfect, 10.0))

    def test_selection_objective_prefers_the_precision_band(self):
        weak = dict(precision=.5, recall=.4)
        self.assertEqual(dl.selection_value(weak), dl.score(weak))   # protocol unchanged
        band = dict(precision=.91, recall=.30)
        loud = dict(precision=.88, recall=.99)
        # precision first: a loud out-of-band candidate loses to a quiet one
        self.assertLess(dl.selection_key(loud, "safe-recall"),
                        dl.selection_key(band, "safe-recall"))
        # inside the band recall decides, so a sharper candidate is beaten
        self.assertGreater(dl.selection_key(dict(precision=.92, recall=.40), "safe-recall"),
                           dl.selection_key(band, "safe-recall"))
        self.assertEqual(dl.selection_value(band, "safe-recall"), .30)
        # with nobody in the band it falls back to F1
        self.assertLess(dl.selection_key(dict(precision=.4, recall=.4), "safe-recall"),
                        dl.selection_key(dict(precision=.8, recall=.8), "safe-recall"))

    def test_retired_trials_become_hard_negatives(self):
        with tempfile.TemporaryDirectory() as folder:
            write_trial(Path(folder) / "s01_pet_1.jsonl", label="pet", session="s01")
            write_trial(Path(folder) / "s01_wave_1.jsonl", label="wave", session="s01")
            self.assertEqual([t["label"] for t in dl_data.load_trials(folder)], ["wave"])
            extra = dl_data.load_trials(folder, retired_as_negative=True)
            self.assertEqual(sorted(t["label"] for t in extra), ["negative", "wave"])
            retired = [t for t in extra if t["retired"]][0]
            self.assertEqual(retired["label"], dl.NEGATIVE)
            # a retired trial is scored like any negative: non-overlapping windows
            self.assertEqual(len(retired["eval"]["raw"]), len(retired["train"]["raw"]))

    def test_hard_negative_order_picks_gesture_like_windows(self):
        probabilities = [np.array([[.05] * 6 + [.95], [.9, .02, .02, .02, .02, .02, .02]])]
        self.assertEqual(list(dl.hard_negative_order(probabilities, 1)), [1])
        self.assertEqual(list(dl.hard_negative_order(probabilities, 2)), [1, 0])
        # a trial without windows contributes nothing
        empty = [np.zeros((0, len(dl.LABELS)))]
        self.assertEqual(list(dl.hard_negative_order(empty, 1)), [])

    def test_trial_metrics_follow_the_reference_definitions(self):
        expected = ["wave", dl.NEGATIVE, "snap"]
        window_labels = [np.array(["wave", "wave", dl.NEGATIVE], dtype=object),
                         np.array(["tap", "tap", dl.NEGATIVE], dtype=object),
                         np.array([dl.NEGATIVE, dl.NEGATIVE], dtype=object)]
        metrics = dl.trial_metrics(expected, window_labels)
        self.assertEqual(metrics["precision"], .5)      # tp=1 (wave), fp=1 (tap)
        self.assertEqual(metrics["recall"], .5)         # tp=1, fn=1 (snap)
        self.assertEqual(metrics["false_positives_on_negative"], 2)
        self.assertEqual(metrics["per_label"]["wave"]["correct"], 1)
        self.assertEqual(metrics["per_label"]["tap"]["false_positive"], 1)
        self.assertEqual(metrics["per_label"]["snap"]["missed"], 1)
        self.assertEqual(metrics["confusion"][1],
                         dict(expected=dl.NEGATIVE, prediction="tap"))


@unittest.skipUnless(torch is not None, "torch is not installed")
class TorchAlignmentTests(unittest.TestCase):
    def test_numpy_forward_matches_torch(self):
        rng = np.random.default_rng(11)
        for feature_dim in (FEATURE_DIM, 0):
            arch = dl.Arch(stem=8, widths=(6, 8), dilations=(1, 2), dropout=0.0)
            net = frozen_net(arch, feature_dim=feature_dim, seed=12)
            model = numpy_model(net, arch, feature_dim=feature_dim)
            raw = rng.normal(size=(3, 6, LENGTH)).astype(np.float32)
            feats = rng.normal(size=(3, FEATURE_DIM)).astype(np.float32) if feature_dim else None
            with torch.no_grad():
                expected = torch.softmax(net(torch.from_numpy(raw),
                                             None if feats is None else torch.from_numpy(feats)),
                                         dim=1).numpy()
            for i in range(len(raw)):
                prepared = dict(raw=raw[i])
                if feature_dim:
                    prepared["feat"] = feats[i]
                got = model.forward(prepared)[0]
                self.assertTrue(np.allclose(got, expected[i], atol=2e-5),
                                msg=f"max delta {np.abs(got - expected[i]).max()}")

    def test_numpy_matches_torch_on_real_windows(self):
        if not FOLDER.exists():                            # pragma: no cover
            self.skipTest("data/vpet_full is not present")
        arch = dl.Arch()
        net = frozen_net(arch, seed=13)
        model = numpy_model(net, arch)
        trials = [t for t in dl_data.load_trials(FOLDER)
                  if t["session"] == "s01" and t["label"] in ("wave", "tap")]
        raw = np.concatenate([t["eval"]["raw"] for t in trials])
        feats = np.concatenate([t["eval"]["vec"] for t in trials])
        with torch.no_grad():
            expected = torch.softmax(net(torch.from_numpy(raw), torch.from_numpy(feats)), dim=1).numpy()
        for i in range(0, len(raw), 7):
            got = model.forward(dict(raw=raw[i], feat=feats[i]))[0]
            self.assertTrue(np.allclose(got, expected[i], atol=3e-5))

    def test_recognizer_uses_the_prepare_hook(self):
        arch = dl.Arch()
        net = frozen_net(arch, seed=14)
        with torch.no_grad():
            net.classifier.bias.copy_(torch.tensor([0, 0, 0, 0, 0, 0, 0.], dtype=torch.float32))
            net.classifier.bias[list(LABELS).index("wave")] = 6.0
        model = numpy_model(net, arch, threshold=.5, margin=.2)
        recognizer = gestures.StreamRecognizer(model)
        self.assertIsNone(recognizer.push(dict(type="imu", timestamp=0.0, acc=[0, 0, 9.8],
                                              gyr=[0, 0, 0], discontinuity=True)))
        base = 10.0
        events = []
        for i in range(150):
            event = recognizer.push(dict(type="imu", timestamp=base + i / 50,
                                         acc=[.1 * np.sin(i), 0.0, 9.8], gyr=[0, 0, .2]))
            if event:
                events.append(event)
        self.assertTrue(events, "the prepare hook never produced a gesture event")
        self.assertEqual({event["label"] for event in events}, {"wave"})
        self.assertGreater(max(event["confidence"] for event in events), .5)
        self.assertEqual(events[0]["phase"], "start")


@unittest.skipUnless(torch is not None, "torch is not installed")
@unittest.skipUnless(os.environ.get("VPET_DL_SLOW"), "set VPET_DL_SLOW=1 to run training")
class TrainingSmokeTest(unittest.TestCase):
    def test_one_epoch_fold(self):
        if not FOLDER.exists():                            # pragma: no cover
            self.skipTest("data/vpet_full is not present")
        with tempfile.TemporaryDirectory() as tmp:
            model_path, report_path = Path(tmp) / "model.npz", Path(tmp) / "report.json"
            report = dl.train_dl(FOLDER, model_path, report_path, test_session="s01",
                                 epochs=1, patience=1, batch=128, seed=0, device="cpu",
                                 arch=dl.Arch(stem=16, widths=(24, 32), dilations=(1, 2)))
            self.assertTrue(model_path.exists() and report_path.exists())
            self.assertEqual(report["test_session"], "s01")
            self.assertEqual(report["validation_session"], "s03")
            # the sub-window take and the one with a recording gap: same two the kNN path drops
            self.assertEqual(len(report["skipped_trials"]), 2)
            self.assertIn(str(FOLDER / "s01_release_11.jsonl"), report["skipped_trials"])
            self.assertIn(str(FOLDER / "s01_tap_16.jsonl"), report["skipped_trials"])
            self.assertEqual(len(report["history"]), 1)
            self.assertIn("precision", report["validation"])
            model = gestures.Model.load(model_path)
            self.assertEqual(model.labels, list(LABELS))
            self.assertEqual(len(model.arch.widths), 2)
            self.assertGreater(dl.numpy_latency(model_path), 0)
            self.assertGreater(len(json.dumps(report)), 100)

    def test_deployment_fold(self):
        if not FOLDER.exists():                            # pragma: no cover
            self.skipTest("data/vpet_full is not present")
        with tempfile.TemporaryDirectory() as tmp:
            model_path, report_path = Path(tmp) / "deploy.npz", Path(tmp) / "deploy.json"
            report = dl.train_dl(FOLDER, model_path, report_path, deploy=True, threshold=0.0,
                                 margin=0.0, epochs=1, batch=128, seed=0, device="cpu",
                                 arch=dl.Arch(stem=16, widths=(24, 32), dilations=(1, 2)))
            self.assertTrue(report["deploy"])
            self.assertIsNone(report["test_session"])
            self.assertFalse(report["approved"])
            self.assertIsNone(report["history"][0]["selection"])
            self.assertEqual(report["threshold"], 0.0)
            self.assertEqual(report["margin"], 0.0)
            model = gestures.Model.load(model_path)
            self.assertTrue(model.deploy)
            self.assertFalse(model.approved)


@unittest.skipUnless(torch is not None, "torch is not installed")
class DeployContractTests(unittest.TestCase):
    def test_deployment_training_requires_an_explicit_gate(self):
        if not FOLDER.exists():                            # pragma: no cover
            self.skipTest("data/vpet_full is not present")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as caught:
                dl.train_dl(FOLDER, Path(tmp) / "model.npz", Path(tmp) / "report.json",
                            deploy=True, epochs=1)
            self.assertIn("explicit threshold and margin", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
