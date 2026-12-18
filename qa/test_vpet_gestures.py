import tempfile
import unittest
from pathlib import Path

import numpy as np

from ring.apps.vpet.control import Controller
from ring.apps.vpet.gestures import LABELS, Model, StreamRecognizer, feature


class FakeSession:
    def __init__(self):
        self.commands = []
        self.visible = False

    def send(self, command, **kwargs):
        self.commands.append((command, kwargs))
        if command == "STATUS":
            return dict(ok=True, visible=self.visible)
        if command == "SUMMON":
            self.visible = True
        if command == "FAREWELL":
            self.visible = False
        return dict(ok=True)


class GestureTests(unittest.TestCase):
    def test_feature_and_model_roundtrip(self):
        samples = [(i / 50, np.asarray([i / 10, 0, 9.8, 0, 0, .1])) for i in range(45)]
        v = feature(samples)
        self.assertIsNotNone(v)
        model = Model(np.zeros((1, len(v))), ["wave"], np.zeros(len(v)),
                      np.ones(len(v)), 2, 0, .8, True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            model.save(path)
            self.assertTrue(Model.load(path).approved)
        recognizer = StreamRecognizer(model)
        self.assertIsNone(recognizer.push(dict(type="imu", timestamp=1,
                                               acc=[0, 0, 9.8], gyr=[0, 0, 0],
                                               discontinuity=True)))

    def test_retired_gestures_have_no_vpet_action(self):
        session = FakeSession()
        control = Controller(session)
        for label in ("pet", "slide_next", "slide_prev", "double_tap"):
            self.assertNotIn(label, LABELS)
            self.assertIsNone(control.event(dict(label=label)))
        self.assertEqual(session.commands, [])

    def test_status_toggle_and_release(self):
        session = FakeSession()
        control = Controller(session)
        control.event(dict(label="wave"))
        control.event(dict(label="wave"))
        control.event(dict(label="lift"))
        control.event(dict(label="release"))
        self.assertEqual([c for c, _ in session.commands],
                         ["STATUS", "SUMMON", "STATUS", "FAREWELL", "MOVE_START", "MOVE_END"])
        self.assertFalse(control.moving)

    def test_all_supported_gestures_dispatch(self):
        session = FakeSession()
        control = Controller(session)
        for label in ("wave", "tap", "dead", "snap", "lift", "release"):
            control.event(dict(label=label))
        self.assertEqual([command for command, _ in session.commands],
                         ["STATUS", "SUMMON", "STUDY", "PLAY_DEAD", "FEED",
                          "MOVE_START", "MOVE_END"])

    def test_release_bypasses_lift_cooldown(self):
        class SequenceModel:
            cooldown = .8

            def predict(self, vector):
                return ("lift" if vector[0] < .5 else "release"), 1.0

        recognizer = StreamRecognizer(SequenceModel(), inference_interval=.01,
                                      debounce=0)
        # A small synthetic window keeps this test focused on event timing.
        from unittest.mock import patch
        with patch("ring.apps.vpet.gestures.feature", side_effect=lambda samples: [samples[-1][0]]):
            events = []
            for t in (.1, .2, .3, .4, .5, .6):
                event = recognizer.push(dict(type="imu", timestamp=t,
                                             acc=[0, 0, 9.8], gyr=[0, 0, 0]))
                if event:
                    events.append(event["label"])
        self.assertEqual(events, ["lift", "release"])


if __name__ == "__main__":
    unittest.main()
