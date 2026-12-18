"""Trial recording and session-held-out evaluation."""
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .bridge import ringo_messages
from .gestures import LABELS, RETIRED_LABELS, Model, WINDOW, feature, valid_sample


def collect(path, *, label, session, ring, duration, wearing, prepare=3):
    if label not in LABELS or not session or duration <= WINDOW or prepare < 0:
        raise ValueError("invalid label, session or duration")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    start = None
    ready_at = time.monotonic() + prepare
    count = 0
    with path.open("x", encoding="utf-8") as out:
        out.write(json.dumps(dict(type="trial", version=1, label=label, session=session,
                                  ring=ring, wearing=wearing, duration=duration,
                                  prepare=prepare)) + "\n")
        print(f"准备：{prepare:g} 秒后开始 {label}", flush=True)
        for item in ringo_messages(ring_address=ring):
            if valid_sample(item) is None:
                continue
            now = time.monotonic()
            if now < ready_at:
                continue
            if start is None:
                start = now
                out.write(json.dumps(dict(type="cue", timestamp=item["timestamp"])) + "\n")
                print("开始！", flush=True)
            if now - start >= duration:
                break
            out.write(json.dumps(item, ensure_ascii=False) + "\n")
            count += 1
        out.write(json.dumps(dict(type="end", samples=count,
                                  complete=count >= 12)) + "\n")
    return count


def load_trials(folder, *, skipped=None):
    trials = []
    for path in sorted(Path(folder).glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        if not rows or rows[0].get("type") != "trial" or rows[-1].get("complete") is not True:
            raise ValueError(f"incomplete trial: {path}")
        meta = rows[0]
        if meta.get("label") in RETIRED_LABELS:
            continue
        if meta.get("label") not in LABELS or not meta.get("session"):
            raise ValueError(f"invalid trial metadata: {path}")
        samples = [s for row in rows[1:-1] if (s := valid_sample(row)) is not None]
        if len(samples) < 12:
            raise ValueError(f"too few samples: {path}")
        times = np.asarray([s[0] for s in samples])
        if np.any(np.diff(times) <= 0) or np.max(np.diff(times)) > .2:
            raise ValueError(f"time gap or duplicate samples: {path}")
        vectors = []
        if meta["label"] == "negative":
            ends = np.arange(times[0] + WINDOW, times[-1] + 1e-6, WINDOW)
        else:
            # The gesture can occur anywhere in the trial. Keep its most active
            # valid window instead of always labelling the quiet tail as gesture.
            ends = np.arange(times[0] + WINDOW, times[-1] + 1e-6, .05)
        candidates = []
        for end in ends:
            window = [s for s in samples if end - WINDOW - .02 <= s[0] <= end + .02]
            v = feature(window)
            if v is None:
                continue
            if meta["label"] == "negative":
                vectors.append(v)
            else:
                values = np.asarray([s[1] for s in window])
                activity = float(np.mean(np.linalg.norm(values[:, 3:], axis=1))
                                 + .1 * np.std(values[:, :3]))
                candidates.append((activity, float(end), v))
        if candidates:
            # Retain several distinct phases of the same labelled movement.
            selected = []
            for activity, end, vector in sorted(candidates, reverse=True):
                if all(abs(end - chosen_end) >= .15 for chosen_end in selected):
                    vectors.append(vector)
                    selected.append(end)
                if len(selected) == 3:
                    break
        if not vectors:
            fallback = feature(samples)
            if fallback is not None:
                vectors.append(fallback)
        if not vectors:
            # A device hiccup can truncate a recording below one usable window.
            # Keep the rest of the session instead of failing the whole run.
            if skipped is not None:
                skipped.append(str(path))
            continue
        trials.append(dict(path=str(path), session=meta["session"], label=meta["label"],
                           vectors=vectors, candidates=[v for _, _, v in candidates] if candidates else vectors,
                           duration=times[-1] - times[0],
                           median_dt=float(np.median(np.diff(times)))))
    if not trials:
        raise ValueError("no .jsonl trials found")
    return trials


def fit(trials, *, threshold=1.5, margin=.05, cooldown=.8):
    x = np.asarray([v for trial in trials for v in trial["vectors"]])
    labels = [trial["label"] for trial in trials for _ in trial["vectors"]]
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .01)
    return Model((x - mean) / scale, labels, mean, scale, threshold, margin, cooldown)


def predict_trial(model, trial):
    predictions = [model.predict(v)[0] for v in trial["candidates"]]
    votes = Counter(a for a, b in zip(predictions, predictions[1:])
                    if a == b and a != "negative")
    label = votes.most_common(1)[0][0] if votes else "negative"
    return label, predictions


def train(folder, model_path, report_path, *, test_session=None, train_on_validation=False):
    skipped = []
    trials = load_trials(folder, skipped=skipped)
    sessions = sorted({t["session"] for t in trials})
    if len(sessions) < 3:
        raise ValueError("need at least three complete recording sessions")
    held = test_session or sessions[-1]
    if held not in sessions:
        raise ValueError("unknown test session")
    development = [t for t in trials if t["session"] != held]
    test = [t for t in trials if t["session"] == held]
    classes = {t["label"] for t in development}
    if classes != set(LABELS) or not test:
        raise ValueError("training needs every label and test needs at least one trial")
    validation_session = sorted({t["session"] for t in development})[-1]
    validation = [t for t in development if t["session"] == validation_session]
    # ``train_on_validation`` mirrors the deep-learning flag of the same name:
    # the threshold grid then sees a model that already knows the validation
    # session, so only the held-out numbers stay honest.
    fitting = (development if train_on_validation
               else [t for t in development if t["session"] != validation_session])
    if {t["label"] for t in fitting} != set(LABELS) or {t["label"] for t in validation} != set(LABELS):
        raise ValueError("every label needs trials in at least three sessions")
    best = None
    for threshold in (.6, .9, 1.2, 1.5, 2.0, 2.5, 3.0):
        model = fit(fitting, threshold=threshold)
        pairs = [(t["label"], predict_trial(model, t)[0]) for t in validation]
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
        prediction, predictions = predict_trial(model, trial)
        results.append(dict(path=trial["path"], expected=trial["label"],
                            prediction=prediction, predictions=predictions,
                            median_dt=trial["median_dt"]))
    pairs = [(r["expected"], r["prediction"]) for r in results]
    tp = sum(a == b and a != "negative" for a, b in pairs)
    fp = sum(a != b and b != "negative" for a, b in pairs)
    fn = sum(a != b and a != "negative" for a, b in pairs)
    report = dict(test_session=held, validation_session=validation_session,
                  test_labels=sorted({t["label"] for t in test}),
                  skipped_trials=skipped,
                  train_on_validation=train_on_validation,
                  threshold=model.threshold, precision=tp / max(tp + fp, 1),
                  recall=tp / max(tp + fn, 1), confusion=results,
                  negative_minutes=sum(t["duration"] for t in test if t["label"] == "negative") / 60,
                  false_positives_on_negative=sum(p != "negative" for r in results
                      if r["expected"] == "negative" for p in r["predictions"]),
                  note="Positive metrics are per trial; negative safety count is per nonoverlapping window. Live event latency and false triggers still require measurement."
                       + (" Threshold grid tuned with a model that had seen the validation session."
                          if train_on_validation else ""))
    report["per_label"] = {
        label: dict(correct=sum(a == b == label for a, b in pairs),
                    missed=sum(a == label and b != label for a, b in pairs),
                    false_positive=sum(a != label and b == label for a, b in pairs))
        for label in LABELS
    }
    # Explicit gate: offline metrics and enough negative time are both required.
    model.approved = (set(report["test_labels"]) == set(LABELS)
                      and report["precision"] >= .9 and report["recall"] >= .85
                      and report["negative_minutes"] >= 10
                      and report["false_positives_on_negative"] == 0)
    report["approved"] = model.approved
    model.save(model_path)
    Path(report_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
