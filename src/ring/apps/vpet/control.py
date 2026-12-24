"""Translate debounced gesture events to VPet commands."""
import time
import json
from collections import deque

import numpy as np

from .bridge import VPetSession

COMMAND = {"tap": "STUDY", "dead": "PLAY_DEAD", "snap": "FEED"}

class CalibratedMovement:
    def __init__(self, path):
        directions = {"左": (-1, 0), "右": (1, 0), "上": (0, -1), "下": (0, 1)}
        vectors, targets = [], []
        seen = set()
        with open(path, encoding="utf-8") as source:
            for line in source:
                trial = json.loads(line)
                if trial["prediction"] is not None:
                    continue
                baseline = np.median([r["acc"] for r in trial["baseline"]], axis=0)
                linear = np.array([r["acc"] for r in trial["motion"]]) - baseline
                smooth = np.stack([np.convolve(a, np.ones(15) / 15, "same") for a in linear.T], axis=1)
                onset = np.flatnonzero(np.linalg.norm(smooth, axis=1) > .8)
                if onset.size:
                    v = smooth[onset[0]:onset[0] + 18].mean(axis=0)
                    vectors.append(v / max(np.linalg.norm(v), 1e-9))
                    targets.append(directions[trial["target"]])
                    seen.add(trial["target"])
        if seen != directions.keys():
            raise ValueError("移动校准需要上、下、左、右四组有效样本")
        x = np.asarray(vectors)
        self.projection = np.linalg.solve(x.T @ x + .15 * np.eye(3), x.T @ targets)
        self.reset()

    def reset(self):
        self.baseline = deque(maxlen=60)
        self.window = deque(maxlen=12)
        self.onset = []
        self.resume_at = 0.

    def update(self, acc, stamp):
        if stamp < self.resume_at:
            return None
        if len(self.baseline) < self.baseline.maxlen:
            self.baseline.append(acc)
            return None
        self.window.append(acc)
        if len(self.window) < self.window.maxlen:
            return None
        v = np.mean(self.window, axis=0) - np.median(self.baseline, axis=0)
        strength = np.linalg.norm(v)
        if not self.onset and strength < .8:
            return None
        self.onset.append(v)
        if len(self.onset) < 18:
            return None
        # 一次起势只产生一段位移，避免把同一次减速当成反向操作。
        v = np.mean(self.onset, axis=0)
        self.reset()
        self.resume_at = stamp + .55
        screen = v @ self.projection / max(np.linalg.norm(v), 1e-9)
        length = np.linalg.norm(screen)
        return screen / max(1., length) if length >= .25 else None


class VPetCommandError(RuntimeError):
    """桌宠已收到命令，但当前状态不允许执行。"""

    def __init__(self, command, reason):
        super().__init__(f"VPet {command}: {reason}")
        self.reason = reason


class Controller:
    def __init__(self, session: VPetSession, *, speed=90, dead_zone=.12, movement=None, step=160):
        self.session = session
        self.speed = speed
        self.dead_zone = dead_zone
        self.movement = movement
        self.step = step
        self.moving = False
        self.last_sample = None
        self.last_tick = None
        self.neutral = None

    def send(self, command, **kwargs):
        result = self.session.send(command, **kwargs)
        if not result.get("ok"):
            raise VPetCommandError(command, result.get("error"))
        return result

    def event(self, event):
        label = event["label"]
        if label == "wave":
            if self.moving:
                self.end_move()
            status = self.send("STATUS")
            if not isinstance(status.get("visible"), bool):
                raise RuntimeError("VPet plugin lacks STATUS visibility; reinstall plugin")
            return self.send("FAREWELL" if status["visible"] else "SUMMON")
        if label == "lift":
            if not self.moving:
                self.send("MOVE_START")
                self.moving = True
                self.last_tick = None
                self.neutral = None
            return None
        if label == "release":
            return self.end_move()
        if self.moving:
            return None
        command = COMMAND.get(label)
        return self.send(command) if command else None

    def tick(self, item):
        if not self.moving:
            return
        now = time.monotonic()
        if self.last_sample is not None and now - self.last_sample > .6:
            self.end_move()
            return
        self.last_sample = now
        acc = np.asarray(item["acc"], dtype=float)
        if acc.shape != (3,) or not np.isfinite(acc).all():
            self.end_move()
            return
        if self.movement is not None:
            offset = self.movement.update(acc, now)
            if offset is not None:
                dx, dy = offset * self.step
                count = max(1, int(np.ceil(max(abs(dx), abs(dy)) / 80)))
                for _ in range(count):
                    self.send_delta(dx / count, dy / count)
            return
        norm = np.linalg.norm(acc)
        if norm < 2:
            return
        tilt = acc[:2] / norm
        if self.neutral is None:
            self.neutral = tilt.copy()
            self.last_tick = now
            return
        dt = min(now - self.last_tick, .1)
        self.last_tick = now
        delta = tilt - self.neutral
        delta[np.abs(delta) < self.dead_zone] = 0
        dx, dy = np.clip(delta * self.speed * dt, -80, 80)
        if dx or dy:
            self.send_delta(dx, dy)

    def send_delta(self, dx, dy):
        try:
            self.send("MOVE_DELTA", dx=float(dx), dy=float(dy))
        except VPetCommandError as error:
            if error.reason == "move_not_started":
                # 桌宠已经结束拖动，同步本地状态。
                self.reset_move()
            raise

    def reset_move(self):
        self.moving = False
        self.neutral = None
        self.last_tick = None
        self.last_sample = None
        if self.movement is not None:
            self.movement.reset()

    def end_move(self):
        if self.moving:
            try:
                return self.send("MOVE_END")
            finally:
                self.reset_move()
        return None
