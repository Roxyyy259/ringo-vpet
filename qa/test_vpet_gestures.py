import tempfile
import unittest
from pathlib import Path

import numpy as np

from ring.apps.vpet.control import Controller
from ring.apps.vpet.gestures import Model, StreamRecognizer, feature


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


if __name__ == "__main__":
    unittest.main()
