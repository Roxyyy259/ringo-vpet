"""Small, user-specific IMU classifier. Models are inert until trained and approved."""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LABELS = ("wave", "tap", "lift", "dead", "snap", "release", "negative")
RETIRED_LABELS = frozenset(("pet", "slide_next", "slide_prev", "double_tap"))
RATE = 50
WINDOW = 0.8


def valid_sample(item):
    if item.get("type") != "imu":
        return None
    try:
        t = float(item.get("host_timestamp") or item["timestamp"])
        values = np.asarray(item["acc"] + item["gyr"], dtype=float)
        if values.shape != (6,) or not np.isfinite(values).all() or not np.isfinite(t):
            return None
        return t, values
    except (KeyError, TypeError, ValueError):
        return None


def feature(samples, window=WINDOW):
    """Resample one ``window``-long window; return orientation-resistant and signed features."""
    times = np.asarray([x[0] for x in samples], dtype=float)
    values = np.asarray([x[1] for x in samples], dtype=float)
    if len(times) < 12 or np.any(np.diff(times) <= 0) or times[-1] - times[0] < window * .7:
        return None
    grid = np.linspace(times[-1] - window, times[-1], int(round(RATE * window)))
    if grid[0] < times[0]:
        return None
    x = np.column_stack([np.interp(grid, times, values[:, i]) for i in range(6)])
    x[:, :3] -= np.median(x[:10, :3], axis=0)
    x = np.column_stack((x, np.linalg.norm(x[:, :3], axis=1), np.linalg.norm(x[:, 3:], axis=1)))
    # Low-pass and include coarse time shape, dynamics and amplitude.
    x = np.stack([x[max(0, i-1):min(len(x), i+2)].mean(axis=0) for i in range(len(x))])
    chunks = np.concatenate([p.mean(axis=0) for p in np.array_split(x, 8)])
    return np.concatenate((chunks, x.std(axis=0), np.max(np.abs(x), axis=0)))


@dataclass
class Model:
    vectors: np.ndarray
    labels: list[str]
    mean: np.ndarray
    scale: np.ndarray
    threshold: float
    margin: float
    cooldown: float
    approved: bool = False

    def predict(self, vector):
        if vector is None:
            return "negative", 0.0
        z = (vector - self.mean) / self.scale
        distances = np.linalg.norm(self.vectors - z, axis=1) / np.sqrt(len(z))
        order = np.argsort(distances)
        best = int(order[0])
        other = next((float(distances[i]) for i in order[1:] if self.labels[i] != self.labels[best]), float('inf'))
        confidence = float(np.clip(1 - distances[best] / max(self.threshold, 1e-9), 0, 1))
        if distances[best] > self.threshold or other - distances[best] < self.margin:
            return "negative", 0.0
        return self.labels[best], confidence

    def save(self, path):
        payload = dict(version=1, vectors=self.vectors.tolist(), labels=self.labels,
                       mean=self.mean.tolist(), scale=self.scale.tolist(),
                       threshold=self.threshold, margin=self.margin,
                       cooldown=self.cooldown, approved=self.approved)
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path):
        suffix = Path(path).suffix
        if suffix == ".joblib":
            from .tree import TreeModel
            return TreeModel.load(path)
        if suffix == ".npz":
            from .dl import NumpyModel
            return NumpyModel.load(path)
        p = json.loads(Path(path).read_text(encoding="utf-8"))
        if p.get("version") != 1:
            raise ValueError("unsupported model version")
        return cls(np.asarray(p["vectors"]), p["labels"], np.asarray(p["mean"]),
                   np.asarray(p["scale"]), p["threshold"], p["margin"], p["cooldown"],
                   p["approved"])


class StreamRecognizer:
    """Poll the model, debounce the label, then emit at most one event per action.

    ``inference_interval`` is how often the live window is scored; it also bounds
    the CPU cost, because a forward pass is the only expensive step.  ``debounce``
    is how long the same non-negative label has to survive before it becomes an
    event.  Those two set the floor of the prompt-to-event latency -- the window
    always ends at the newest sample, so a shorter ``window`` buys compute and
    gesture visibility, not latency.
    """

    def __init__(self, model, *, inference_interval=.05, debounce=.05):
        self.model = model
        self.window = float(getattr(model, "window", WINDOW))
        self.inference_interval = float(inference_interval)
        self.debounce = float(debounce)
        self.samples = deque()
        self.last_label = "negative"
        self.last_event = -float('inf')
        self.pending_label = "negative"
        self.pending_since = 0.0
        self.last_inference = -float('inf')

    def push(self, item):
        sample = valid_sample(item)
        if sample is None or item.get("discontinuity"):
            self.samples.clear()
            self.last_label = "negative"
            self.pending_label = "negative"
            self.last_inference = -float('inf')
            return None
        t, _ = sample
        if self.samples and (t <= self.samples[-1][0] or t - self.samples[-1][0] > .2):
            self.samples.clear()
            self.last_label = "negative"
            self.pending_label = "negative"
            self.last_inference = -float('inf')
        self.samples.append(sample)
        while self.samples and self.samples[0][0] < t - self.window - .1:
            self.samples.popleft()
        if t - self.last_inference < self.inference_interval:
            return None
        self.last_inference = t
        prepare = getattr(self.model, "prepare", None)
        label, confidence = self.model.predict(
            prepare(self.samples) if prepare else feature(self.samples))
        if label not in LABELS or label == "negative":
            self.last_label = label
            self.pending_label = label
            return None
        if label != self.pending_label:
            self.pending_label, self.pending_since = label, t
            return None
        if t - self.pending_since < self.debounce:
            return None
        # A release must never be blocked by the lift event's global cooldown.
        if label == self.last_label or (label != "release" and t - self.last_event < self.model.cooldown):
            return None
        self.last_label, self.last_event = label, t
        return dict(label=label, timestamp=t, confidence=confidence, phase="start")
