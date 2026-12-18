"""Optional ExtraTrees recognizer trained from the existing labelled IMU trials."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from .dataset import load_trials
from .gestures import LABELS


class TreeModel:
    def __init__(self, estimator, threshold, approved=False):
        self.estimator = estimator
        self.threshold = float(threshold)
        self.approved = bool(approved)
        self.cooldown = .8

    def predict(self, vector):
        if vector is None:
            return "negative", 0.0
        probabilities = self.estimator.predict_proba(np.asarray(vector)[None, :])[0]
        index = int(np.argmax(probabilities))
        label = str(self.estimator.classes_[index])
        confidence = float(probabilities[index])
        return (label if confidence >= self.threshold else "negative", confidence)

    def save(self, path):
        import joblib
        joblib.dump(dict(version=1, estimator=self.estimator, threshold=self.threshold,
                         approved=self.approved), path)

    @classmethod
    def load(cls, path):
        # Only load model files created locally by this project; joblib uses pickle.
        import joblib
        payload = joblib.load(path)
        if payload.get("version") != 1:
            raise ValueError("unsupported tree model version")
        # A single prediction is faster without per-call parallel worker setup.
        payload["estimator"].n_jobs = 1
        return cls(payload["estimator"], payload["threshold"], payload["approved"])


def fit_tree(trials):
    from sklearn.ensemble import ExtraTreesClassifier
    vectors = np.asarray([v for trial in trials for v in trial["vectors"]])
    labels = [trial["label"] for trial in trials for _ in trial["vectors"]]
    return ExtraTreesClassifier(n_estimators=300, min_samples_leaf=1,
                                max_features=.8, class_weight="balanced",
                                n_jobs=-1, random_state=0).fit(vectors, labels)


def evaluate(estimator, trials, threshold):
    lengths = [len(trial["candidates"]) for trial in trials]
    all_vectors = np.asarray([v for trial in trials for v in trial["candidates"]])
    probabilities = estimator.predict_proba(all_vectors)
    best = np.argmax(probabilities, axis=1)
    raw_labels = estimator.classes_[best]
    confidence = probabilities[np.arange(len(best)), best]
    all_predictions = np.where(confidence >= threshold, raw_labels, "negative")
    rows = []
    offset = 0
    for trial, length in zip(trials, lengths):
        predictions = all_predictions[offset:offset + length].tolist()
        offset += length
        votes = Counter(a for a, b in zip(predictions, predictions[1:])
                        if a == b and a != "negative")
        predicted = votes.most_common(1)[0][0] if votes else "negative"
        rows.append(dict(path=trial["path"], expected=trial["label"],
                         prediction=predicted, predictions=predictions))
    pairs = [(r["expected"], r["prediction"]) for r in rows]
    tp = sum(a == b and a != "negative" for a, b in pairs)
    fp = sum(a != b and b != "negative" for a, b in pairs)
    fn = sum(a != b and a != "negative" for a, b in pairs)
    return dict(precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                negative_window_false_positives=sum(p != "negative" for r in rows
                    if r["expected"] == "negative" for p in r["predictions"]),
                negative_minutes=sum(t["duration"] for t in trials
                    if t["label"] == "negative") / 60,
                per_label={label: dict(correct=sum(a == b == label for a, b in pairs),
                                      missed=sum(a == label and b != label for a, b in pairs))
                           for label in LABELS}, rows=rows)


def train_tree(folder, model_path, report_path, *, test_session=None, train_on_validation=False):
    trials = load_trials(folder)
    sessions = sorted({t["session"] for t in trials})
    if len(sessions) < 3:
        raise ValueError("need at least three recording sessions")
    held = test_session or sessions[-1]
    if held not in sessions:
        raise ValueError("unknown test session")
    development = [t for t in trials if t["session"] != held]
    test = [t for t in trials if t["session"] == held]
    validation_session = sorted({t["session"] for t in development})[-1]
    validation = [t for t in development if t["session"] == validation_session]
    fitting = (development if train_on_validation
               else [t for t in development if t["session"] != validation_session])
    if any({t["label"] for t in group} != set(LABELS)
           for group in (fitting, validation)) or not test:
        raise ValueError("training and validation sessions need every label")
    validation_model = fit_tree(fitting)
    candidates = [(threshold, evaluate(validation_model, validation, threshold))
                  for threshold in (.25, .3, .35, .4, .45, .5, .55, .6)]
    # Select on validation only. Penalize false triggers in long negative trials.
    threshold, validation_metrics = max(candidates, key=lambda pair:
        pair[1]["precision"] * pair[1]["recall"]
        - .005 * pair[1]["negative_window_false_positives"])
    model = TreeModel(fit_tree(development), threshold)
    test_metrics = evaluate(model.estimator, test, threshold)
    model.approved = (set(t["label"] for t in test) == set(LABELS)
                      and validation_metrics["precision"] >= .9
                      and validation_metrics["recall"] >= .85
                      and validation_metrics["negative_window_false_positives"] == 0
                      and test_metrics["precision"] >= .9
                      and test_metrics["recall"] >= .85
                      and test_metrics["negative_window_false_positives"] == 0
                      and test_metrics["negative_minutes"] >= 10)
    report = dict(algorithm="extra_trees", threshold=threshold,
                  validation_session=validation_session, test_session=held,
                  train_on_validation=train_on_validation,
                  validation=validation_metrics, test=test_metrics,
                  approved=model.approved,
                  note="Trial-level precision/recall; negative false positives count nonoverlapping windows. Live event testing remains required."
                       + (" Threshold grid tuned with an estimator that had seen the validation session."
                          if train_on_validation else ""))
    model.save(model_path)
    Path(report_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
