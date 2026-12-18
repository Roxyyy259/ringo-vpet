"""Tests for the live demo helpers; none of them need a display or torch."""
from __future__ import annotations

import unittest
from pathlib import Path

from ring.apps.vpet import demo
from ring.apps.vpet.gestures import Model

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "data" / "vpet_full"
DEPLOY = ROOT / "data" / "vpet-dl.npz"
TAP = FOLDER / "s02_tap_11.jsonl"


class DemoHelperTests(unittest.TestCase):
    def test_available_models_lists_models_and_skips_reports(self):
        entries = demo.available_models(ROOT / "data")
        names = [entry["name"] for entry in entries]
        self.assertTrue(names, "expected the trained models in data/ to be listed")
        self.assertNotIn("vpet-dl-report.json", names)
        for entry in entries:
            self.assertFalse(entry["name"].endswith("-report.json"))
            self.assertFalse(entry["name"].endswith(".npz") and "-report" in entry["name"])
            self.assertTrue(entry["status"])

    def test_label_text_carries_the_vpet_command(self):
        self.assertIn("STUDY", demo.label_text("tap"))
        self.assertIn("轻拍", demo.label_text("tap"))
        self.assertIn("无动作", demo.label_text("negative"))
        self.assertNotIn("→", demo.label_text("wave"))

    @unittest.skipUnless(DEPLOY.exists(), "data/vpet-dl.npz is not present")
    def test_describe_model_reports_the_deployment_state(self):
        text = demo.describe_model(Model.load(DEPLOY))
        self.assertIn("部署模型", text)
        self.assertIn("窗口", text)
        self.assertIn("阈值", text)

    @unittest.skipUnless(TAP.exists(), "data/vpet_full is not present")
    def test_recording_items_yields_imu_rows(self):
        rows = list(demo.recording_items(TAP))
        self.assertGreater(len(rows), 100)
        self.assertTrue(all(row["type"] == "imu" for row in rows))
        self.assertEqual(rows[0]["timestamp"], 401.524)

    @unittest.skipUnless(TAP.exists() and DEPLOY.exists(), "demo data is not present")
    def test_session_flags_the_gesture_of_a_real_recording(self):
        session = demo.Session(Model.load(DEPLOY), speed=100.0)
        labels, events = [], []
        for item in demo.recording_items(TAP):
            decision = session.feed(item)
            if decision is None:
                continue
            labels.append(decision["label"])
            if decision["event"]:
                events.append(decision["event"]["label"])
        self.assertTrue(labels, "the session should score at least one window")
        self.assertGreater(session.decisions, 3)
        self.assertIn("tap", events, "the replayed tap recording must fire a tap event")
        self.assertTrue(all(label in demo.LABELS for label in labels))

    @unittest.skipUnless(TAP.exists() and DEPLOY.exists(), "demo data is not present")
    def test_session_reports_probabilities_for_the_cnn(self):
        session = demo.Session(Model.load(DEPLOY), speed=100.0)
        decision = None
        for item in demo.recording_items(TAP):
            decision = session.feed(item) or decision
        self.assertIsNotNone(decision)
        probabilities = decision["probabilities"]
        self.assertIsNotNone(probabilities, "the cnn model must expose class probabilities")
        self.assertEqual(len(probabilities), len(demo.LABELS))
        self.assertAlmostEqual(float(sum(probabilities)), 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
