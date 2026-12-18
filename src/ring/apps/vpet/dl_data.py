"""Raw IMU windows, augmentation and normalisation for the deep gesture model.

Window selection mirrors ``dataset.load_trials`` exactly (same 0.8 s window,
same 0.05 s positive stride, same activity ranking, same non-overlapping
negative stride) so the convolutional model and the kNN / ExtraTrees
baselines are scored on identical evaluation windows.

Each window is exposed twice: as the raw ``(6, length)`` inertial window and
as the 80 dimensional hand-crafted vector ``gestures.feature`` returns. The
raw form feeds the convolutional branch, the vector form feeds the optional
feature branch and keeps the baselines' prior available to the network.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .gestures import LABELS, RETIRED_LABELS, RATE, WINDOW, feature, valid_sample

CANDIDATE_STRIDE = .05
CANDIDATE_SEPARATION = .15
CANDIDATE_LIMIT = 3
NEGATIVE = "negative"


def read_trial(path, *, retired_as_negative=False):
    """Parse one recording into metadata plus raw samples.

    ``retired_as_negative`` keeps recordings whose label left ``LABELS``
    (``pet`` and friends) as extra negative trials instead of dropping them:
    they are real hand movement that must not trigger a gesture, which is the
    kind of hard negative the safety count is short of.
    """
    rows = [json.loads(line) for line in
            Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or rows[0].get("type") != "trial" or rows[-1].get("complete") is not True:
        raise ValueError(f"incomplete trial: {path}")
    meta = rows[0]
    label = meta.get("label")
    retired = label in RETIRED_LABELS
    if retired and not retired_as_negative:
        return None
    if not retired and (label not in LABELS or not meta.get("session")):
        raise ValueError(f"invalid trial metadata: {path}")
    samples = [s for row in rows[1:-1] if (s := valid_sample(row)) is not None]
    if len(samples) < 12:
        raise ValueError(f"too few samples: {path}")
    times = np.asarray([s[0] for s in samples], dtype=float)
    if np.any(np.diff(times) <= 0) or np.max(np.diff(times)) > .2:
        raise ValueError(f"time gap or duplicate samples: {path}")
    values = np.asarray([s[1] for s in samples], dtype=float)
    cue = next((float(row["timestamp"]) for row in rows[1:-1]
                if row.get("type") == "cue" and "timestamp" in row), None)
    return dict(path=str(path), label=NEGATIVE if retired else label, retired=retired,
                session=meta["session"],
                ring=meta.get("ring"), wearing=meta.get("wearing"),
                times=times, values=values, samples=samples, cue_time=cue,
                duration=float(times[-1] - times[0]),
                median_dt=float(np.median(np.diff(times))))


def align_rotation(offset):
    """Rotation taking the resting direction ``offset`` onto the canonical +Z.

    The accelerometer reads about 9.84 units at rest, so this is the gravity
    direction the ring was pointing along; the three sessions differ by
    18-43 degrees, which is the dominant session-to-session domain shift.
    """
    offset = np.asarray(offset, dtype=np.float64)
    norm = float(np.linalg.norm(offset))
    if norm < 1e-6:
        return np.eye(3, dtype=np.float32)
    source = offset / norm
    target = np.array([0.0, 0.0, 1.0])
    axis = np.cross(source, target)
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm < 1e-9:                      # parallel or antiparallel
        return np.eye(3, dtype=np.float32) if source[2] >= 0 else \
            np.diag(np.array([1.0, -1.0, -1.0], dtype=np.float32))
    axis = axis / axis_norm
    angle = float(np.arccos(np.clip(float(source @ target), -1.0, 1.0)))
    cross = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]],
                      [-axis[1], axis[0], 0.0]])
    matrix = np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)
    return matrix.astype(np.float32)


def resample(times, values, end, length, detrend=True, align=False, window=WINDOW):
    """Interpolate ``[end - window, end]`` onto a fixed grid, shaped ``(6, length)``.

    ``detrend`` applies the orientation correction ``gestures.feature`` uses:
    drop the ring's resting direction and keep the movement on top of it.
    ``align`` additionally *rotates* the window (acceleration and gyroscope
    together) so that resting direction lands on +Z, which removes the
    session-to-session orientation difference instead of only its offset.
    """
    grid = np.linspace(end - window, end, length)
    if grid[0] < times[0] - 1e-9:
        return None
    x = np.column_stack([np.interp(grid, times, values[:, i]) for i in range(6)])
    rest = np.median(x[:max(10, length // 4), :3], axis=0)
    if align and np.linalg.norm(rest) > 1e-6:
        rotation = align_rotation(rest)
        x[:, :3] = x[:, :3] @ rotation.T
        x[:, 3:] = x[:, 3:] @ rotation.T
        rest = rest @ rotation.T
    if detrend:
        x[:, :3] -= rest
    return x.astype(np.float32).T


def _activity(values):
    return float(np.mean(np.linalg.norm(values[:, 3:], axis=1)) + .1 * np.std(values[:, :3]))


def trial_windows(trial, *, rate=RATE, window=WINDOW, detrend=True, active_fraction=.4,
                  train_limit=6, negative_stride=None, align=False):
    """Build evaluation and training windows for one trial.

    Evaluation windows are exactly the ones ``dataset.load_trials`` scores:
    up to three activity-ranked positive windows per trial, and every
    non-overlapping window for a negative trial.
    """
    length = int(round(rate * window))
    times, values, samples = trial["times"], trial["values"], trial["samples"]
    negative = trial["label"] == "negative"
    if negative:
        ends = np.arange(times[0] + window, times[-1] + 1e-6,
                         negative_stride or window)
    else:
        ends = np.arange(times[0] + window, times[-1] + 1e-6, CANDIDATE_STRIDE)
    pool = []
    for end in ends:
        end = float(end)
        picked = [s for s in samples if end - window - .02 <= s[0] <= end + .02]
        vector = feature(picked, window=window)
        if vector is None:
            continue
        raw = resample(times, values, end, length, detrend, align, window)
        if raw is None:
            continue
        activity = _activity(np.asarray([s[1] for s in picked], dtype=float))
        pool.append((activity, end, raw, vector))
    if not pool:
        # Whole-trial fallback, mirroring ``load_trials``.
        vector = feature(samples, window=window)
        raw = resample(times, values, float(times[-1]), length, detrend, align, window)
        if vector is None or raw is None:
            return None
        pool = [(0.0, float(times[-1]), raw, vector)]
    if negative:
        selected = pool
        trained = pool
    else:
        selected, chosen = [], []
        for activity, end, raw, vector in sorted(pool, reverse=True, key=lambda p: p[0]):
            if all(abs(end - other) >= CANDIDATE_SEPARATION for other in chosen):
                selected.append((activity, end, raw, vector))
                chosen.append(end)
            if len(selected) == CANDIDATE_LIMIT:
                break
        peak = max(p[0] for p in pool)
        trained = [p for p in sorted(pool, reverse=True, key=lambda p: p[0])
                   if p[0] >= active_fraction * peak][:train_limit]
    return dict(path=trial["path"], session=trial["session"], label=trial["label"],
                retired=bool(trial.get("retired", False)),
                duration=trial["duration"], median_dt=trial["median_dt"],
                cue_time=trial["cue_time"], times=trial["times"], values=trial["values"],
                eval=dict(raw=np.stack([p[2] for p in selected]),
                          vec=np.stack([p[3] for p in selected]).astype(np.float32),
                          ends=[p[1] for p in selected]),
                train=dict(raw=np.stack([p[2] for p in trained]),
                           vec=np.stack([p[3] for p in trained]).astype(np.float32)))


def load_trials(folder, *, rate=RATE, window=WINDOW, detrend=True, active_fraction=.4,
                train_limit=6, negative_stride=None, skipped=None, align=False,
                retired_as_negative=False):
    """Load every usable trial from a recording folder."""
    trials = []
    for path in sorted(Path(folder).glob("*.jsonl")):
        try:
            trial = read_trial(path, retired_as_negative=retired_as_negative)
        except ValueError:
            if skipped is not None:
                skipped.append(str(path))
            continue
        if trial is None:                       # retired label: ignored, not a defect
            continue
        windows = trial_windows(trial, rate=rate, window=window, detrend=detrend,
                                active_fraction=active_fraction,
                                train_limit=train_limit,
                                negative_stride=negative_stride, align=align)
        if windows is None:
            if skipped is not None:
                skipped.append(str(path))
            continue
        trials.append(windows)
    if not trials:
        raise ValueError("no .jsonl trials found")
    return trials


def normalizer(raw):
    """Per-channel mean and scale over a stack of windows ``(n, 6, length)``."""
    mean = raw.mean(axis=(0, 2))
    scale = np.maximum(raw.std(axis=(0, 2)), 1e-3)
    return mean.astype(np.float32), scale.astype(np.float32)


def rotation_matrix(rng, degrees):
    axis = rng.normal(size=3)
    axis /= max(np.linalg.norm(axis), 1e-9)
    angle = np.deg2rad(rng.normal(0.0, degrees))
    cross = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]],
                      [-axis[1], axis[0], 0]])
    return (np.eye(3) + np.sin(angle) * cross
            + (1 - np.cos(angle)) * (cross @ cross)).astype(np.float32)


def augment(window, rng, *, sigma=None, rotate_deg=12.0, mirror_p=0.0, jitter=.03,
            warp=.1, scale=.1, cutout=.1, channel_drop=0.0):
    """Randomly perturb one ``(6, length)`` window. Mirrors optional on/off switches."""
    x = np.array(window, dtype=np.float32, copy=True)
    length = x.shape[1]
    if rotate_deg > 0:
        rotation = rotation_matrix(rng, rotate_deg)
        x[:3] = rotation @ x[:3]
        x[3:] = rotation @ x[3:]
    if mirror_p and rng.random() < mirror_p:
        x[1] *= -1
        x[4] *= -1
    if warp > 0:
        factor = 1.0 + rng.uniform(-warp, warp)
        source = np.clip(np.arange(length) * factor, 0, length - 1)
        base = np.arange(length)
        x = np.stack([np.interp(source, base, x[c]) for c in range(6)]).astype(np.float32)
    if scale > 0:
        x *= 1.0 + rng.uniform(-scale, scale)
    if jitter > 0:
        spread = np.asarray(sigma, dtype=np.float32) if sigma is not None else \
            np.maximum(x.std(axis=1), 1e-3).astype(np.float32)
        x += rng.normal(0.0, jitter, size=(6, 1)).astype(np.float32) * spread[:, None]
    if cutout > 0 and rng.random() < .5:
        span = max(1, int(length * rng.uniform(.05, .15)))
        start = rng.integers(0, max(1, length - span))
        x[:, start:start + span] = 0.0
    if channel_drop and rng.random() < channel_drop:
        x[rng.integers(0, 6)] = 0.0
    return x
