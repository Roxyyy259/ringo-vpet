"""Translate debounced gesture events to VPet commands."""
import time

import numpy as np

from .bridge import VPetSession

COMMAND = {"tap": "STUDY", "dead": "PLAY_DEAD", "snap": "FEED"}


class VPetCommandError(RuntimeError):
    """桌宠已收到命令，但当前状态不允许执行。"""

    def __init__(self, command, reason):
        super().__init__(f"VPet {command}: {reason}")
        self.reason = reason


class Controller:
    def __init__(self, session: VPetSession, *, speed=90, dead_zone=.12):
        self.session = session
        self.speed = speed
        self.dead_zone = dead_zone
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

    def end_move(self):
        if self.moving:
            try:
                return self.send("MOVE_END")
            finally:
                self.reset_move()
        return None
