"""Trial recording and session-held-out evaluation."""
import json
import time
from pathlib import Path

import numpy as np

from .bridge import ringo_messages
from .gestures import LABELS, Model, WINDOW, feature, valid_sample


def collect(path, *, label, session, ring, duration, wearing):
    if label not in LABELS or not session or duration <= WINDOW:
        raise ValueError("invalid label, session or duration")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    start = None
    count = 0
    with path.open("x", encoding="utf-8") as out:
        out.write(json.dumps(dict(type="trial", version=1, label=label, session=session,
                                  ring=ring, wearing=wearing, duration=duration)) + "\n")
        for item in ringo_messages(ring_address=ring):
            if valid_sample(item) is None:
                continue
            if start is None:
                start = time.monotonic()
            if time.monotonic() - start >= duration:
                break
            out.write(json.dumps(item, ensure_ascii=False) + "\n")
            count += 1
        out.write(json.dumps(dict(type="end", samples=count, complete=True)) + "\n")
    return count


def load_trials(folder):
    trials = []
    for path in sorted(Path(folder).glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        if not rows or rows[0].get("type") != "trial" or rows[-1].get("complete") is not True:
            raise ValueError(f"incomplete trial: {path}")
        meta = rows[0]
        if meta.get("label") not in LABELS or not meta.get("session"):
            raise ValueError(f"invalid trial metadata: {path}")
        samples = [s for row in rows[1:-1] if (s := valid_sample(row)) is not None]
        if len(samples) < 12:
            raise ValueError(f"too few samples: {path}")
        times = np.asarray([s[0] for s in samples])
        if np.any(np.diff(times) <= 0) or np.max(np.diff(times)) > .2:
            raise ValueError(f"time gap or duplicate samples: {path}")
        vectors = []
        # One or more non-overlapping windows per trial, avoiding duplicate training examples.
        for end in np.arange(times[0] + WINDOW, times[-1] + 1e-6, WINDOW):
            v = feature([s for s in samples if end - WINDOW - .02 <= s[0] <= end + .02])
            if v is not None:
                vectors.append(v)
        if not vectors:
            raise ValueError(f"trial shorter than usable window: {path}")
        trials.append(dict(path=str(path), session=meta["session"], label=meta["label"],
                           vectors=vectors, duration=times[-1] - times[0],
                           median_dt=float(np.median(np.diff(times)))))
    if not trials:
        raise ValueError("no .jsonl trials found")
    return trials


def fit(trials, *, threshold=1.5, margin=.05, cooldown=.8):
    x = np.asarray([v for trial in trials for v in trial["vectors"]])
    labels = [trial["label"] for trial in trials for _ in trial["vectors"]]
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .01)
    return Model((x - mean) / scale, labels, mean, scale, threshold, margin, cooldown)


def train(folder, model_path, report_path, *, test_session=None):
    trials = load_trials(folder)
    sessions = sorted({t["session"] for t in trials})
    if len(sessions) < 3:
        raise ValueError("need at least three complete recording sessions")
    held = test_session or sessions[-1]
    if held not in sessions:
        raise ValueError("unknown test session")
    development = [t for t in trials if t["session"] != held]
    test = [t for t in trials if t["session"] == held]
    classes = {t["label"] for t in development}
    if classes != set(LABELS) or {t["label"] for t in test} != set(LABELS):
        raise ValueError("every label needs trials in training and test sessions")
    validation_session = sorted({t["session"] for t in development})[-1]
    fitting = [t for t in development if t["session"] != validation_session]
    validation = [t for t in development if t["session"] == validation_session]
    if {t["label"] for t in fitting} != set(LABELS) or {t["label"] for t in validation} != set(LABELS):
        raise ValueError("every label needs trials in at least three sessions")
    best = None
    for threshold in (.6, .9, 1.2, 1.5, 2.0, 2.5, 3.0):
        model = fit(fitting, threshold=threshold)
        pairs = [(t["label"], model.predict(v)[0]) for t in validation for v in t["vectors"]]
        tp = sum(a == b and a != "negative" for a, b in pairs)
        fp = sum(a != b and b != "negative" for a, b in pairs)
        fn = sum(a != b and a != "negative" for a, b in pairs)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        score = (precision + recall) / 2 if precision >= .9 else precision / 2
        if best is None or score > best[0]:
            best = (score, threshold)
    model = fit(development, threshold=best[1])
    results = []
    for trial in test:
        predictions = [model.predict(v)[0] for v in trial["vectors"]]
        results.append(dict(path=trial["path"], expected=trial["label"],
                            predictions=predictions, median_dt=trial["median_dt"]))
    pairs = [(r["expected"], p) for r in results for p in r["predictions"]]
    tp = sum(a == b and a != "negative" for a, b in pairs)
    fp = sum(a != b and b != "negative" for a, b in pairs)
    fn = sum(a != b and a != "negative" for a, b in pairs)
    report = dict(test_session=held, validation_session=validation_session,
                  threshold=model.threshold, precision=tp / max(tp + fp, 1),
                  recall=tp / max(tp + fn, 1), confusion=results,
                  negative_minutes=sum(t["duration"] for t in test if t["label"] == "negative") / 60,
                  false_positives_on_negative=sum(b != "negative" for a, b in pairs if a == "negative"),
                  note="Window metrics; run live evaluation for event latency and ten-minute false triggers")
    report["per_label"] = {
        label: dict(correct=sum(a == b == label for a, b in pairs),
                    missed=sum(a == label and b != label for a, b in pairs),
                    false_positive=sum(a != label and b == label for a, b in pairs))
        for label in LABELS
    }
    # Explicit gate: offline metrics and enough negative time are both required.
    model.approved = report["precision"] >= .9 and report["recall"] >= .85 and report["negative_minutes"] >= 10 and report["false_positives_on_negative"] == 0
    report["approved"] = model.approved
    model.save(model_path)
    Path(report_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
