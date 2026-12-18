"""Convolutional gesture classifier with a numpy-only inference path.

Training needs torch (``uv sync --locked --extra dl``); inference does not.  A
trained model is exported as a single ``.npz`` holding every weight, the
normalisation statistics and the decision parameters, and ``NumpyModel``
replays it with numpy alone, so ``recognize`` keeps working for users who
never install torch.

The evaluation protocol mirrors ``dataset.train``: the same session split,
the same activity-ranked positive windows, the same non-overlapping negative
windows, the same acceptance gate.  Only the classifier changes.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from .dl_data import load_trials, normalizer, augment, resample
from .gestures import LABELS, RATE, WINDOW, feature

NEGATIVE = "negative"
GATE_PRECISION = .9
GATE_RECALL = .85
GATE_NEGATIVE_MINUTES = 10
# The kNN gate is a distance (0.6-3.0); a softmax confidence for a seven-way
# problem is usually well below .5, so the grid starts at zero (pure argmax)
# and leans on the runner-up margin as the working criterion.
THRESHOLDS = (0.0, .1, .15, .2, .25, .3, .4, .5, .6, .7, .8, .9)
MARGINS = (0.0, .02, .05, .1, .2, .3)
LABEL_ARRAY = np.array(LABELS)


@dataclass
class Arch:
    """Model shape. Weights stay small: ~115k parameters at the defaults."""
    stem: int = 32
    stem_kernel: int = 7
    stem_stride: int = 2
    widths: tuple = (48, 64, 96)
    dilations: tuple = (1, 2, 4)
    dropout: float = .3
    feature_hidden: int = 32

    def blocks(self):
        out, previous = [], self.stem
        for width, dilation in zip(self.widths, self.dilations):
            out.append((previous, width, dilation))
            previous = width
        return out


AUGMENT = dict(rotate_deg=12.0, mirror_p=0.0, jitter=.03, warp=.1, scale=.1,
               cutout=.1, channel_drop=0.0)


# --------------------------------------------------------------------------
# torch model
# --------------------------------------------------------------------------
def torch_module():
    import torch
    from torch import nn

    class Residual(nn.Module):
        def __init__(self, cin, cout, dilation):
            super().__init__()
            self.conv1 = nn.Conv1d(cin, cout, 5, padding=2 * dilation,
                                   dilation=dilation, bias=False)
            self.bn1 = nn.BatchNorm1d(cout)
            self.conv2 = nn.Conv1d(cout, cout, 3, padding=dilation,
                                   dilation=dilation, bias=False)
            self.bn2 = nn.BatchNorm1d(cout)
            self.skip = nn.Conv1d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()
            self.act = nn.ReLU()

        def forward(self, x):
            h = self.act(self.bn1(self.conv1(x)))
            return self.act(self.bn2(self.conv2(h)) + self.skip(x))

    class GestureNet(nn.Module):
        """Convolutional trunk over the raw window plus an optional feature branch."""

        def __init__(self, arch, classes, feature_dim=0):
            super().__init__()
            self.arch = arch
            self.stem = nn.Conv1d(6, arch.stem, arch.stem_kernel,
                                  stride=arch.stem_stride,
                                  padding=arch.stem_kernel // 2, bias=False)
            self.stem_bn = nn.BatchNorm1d(arch.stem)
            self.blocks = nn.ModuleList([Residual(*spec) for spec in arch.blocks()])
            pooled = 2 * arch.widths[-1]
            self.feature = None
            if feature_dim:
                self.feature = nn.Sequential(nn.Linear(feature_dim, arch.feature_hidden),
                                             nn.ReLU())
                pooled += arch.feature_hidden
            self.dropout = nn.Dropout(arch.dropout)
            self.classifier = nn.Linear(pooled, classes)

        def forward(self, raw, feats=None):
            x = torch.relu(self.stem_bn(self.stem(raw)))
            for block in self.blocks:
                x = block(x)
            pooled = torch.cat([x.mean(dim=2), x.amax(dim=2)], dim=1)
            if self.feature is not None:
                if feats is None:
                    raise ValueError("this model needs the hand-crafted feature vector")
                pooled = torch.cat([pooled, self.feature(feats)], dim=1)
            return self.classifier(self.dropout(pooled))

    return GestureNet


# --------------------------------------------------------------------------
# numpy inference
# --------------------------------------------------------------------------
def conv1d(x, weight, stride=1, padding=0, dilation=1):
    """Same arithmetic as ``torch.nn.Conv1d`` for one unbatched signal ``(C, L)``."""
    if dilation > 1:
        grown = np.zeros((weight.shape[0], weight.shape[1],
                          (weight.shape[2] - 1) * dilation + 1), dtype=weight.dtype)
        grown[..., ::dilation] = weight
        weight = grown
    if padding:
        x = np.pad(x, ((0, 0), (padding, padding)))
    kernel = weight.shape[2]
    view = np.lib.stride_tricks.sliding_window_view(x, kernel, axis=1)
    out = np.einsum('ilk,oik->ol', view, weight)
    return out[:, ::stride]


def batch_norm(x, weight, bias, mean, var, eps=1e-5):
    return (x - mean[:, None]) / np.sqrt(var[:, None] + eps) * weight[:, None] + bias[:, None]


def window_fields(probs):
    """Top class, its confidence and the runner-up confidence, per window."""
    top = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    runner_up = np.partition(probs, -2, axis=1)[:, -2] if probs.shape[1] > 1 \
        else np.zeros(len(probs))
    return top, confidence, runner_up


def decide_fields(fields, threshold, margin):
    """Apply the confidence/margin gate, returning one label per window."""
    top, confidence, runner_up = fields
    accepted = (confidence >= threshold) & (confidence - runner_up >= margin)
    return np.where(accepted, LABEL_ARRAY[top], NEGATIVE)


def decide(probs, threshold, margin):
    return decide_fields(window_fields(probs), threshold, margin)


class NumpyModel:
    """Replays an exported ``.npz`` with numpy only.

    Exposes the same ``predict(vector)`` contract the kNN model uses, plus a
    ``prepare(samples)`` hook that ``StreamRecognizer`` calls when present.
    """

    def __init__(self, weights, meta):
        self.weights = weights
        self.meta = meta
        self.labels = list(meta["labels"])
        self.threshold = float(meta["threshold"])
        self.margin = float(meta["margin"])
        self.cooldown = float(meta.get("cooldown", .8))
        self.approved = bool(meta.get("approved", False))
        self.deploy = bool(meta.get("deploy", False))
        self.rate = int(meta.get("rate", RATE))
        self.length = int(meta.get("length", int(RATE * WINDOW)))
        self.window = float(meta.get("window", WINDOW))
        self.detrend = bool(meta.get("detrend", True))
        self.align = bool(meta.get("align", False))
        self.feature_dim = int(meta.get("feature_dim", 0))
        values = {k: (tuple(v) if isinstance(v, list) else v)
                  for k, v in meta["arch"].items()}
        self.arch = Arch(**values)
        self.raw_mean = np.asarray(meta["raw_mean"], dtype=np.float32)
        self.raw_scale = np.asarray(meta["raw_scale"], dtype=np.float32)
        self.vec_mean = np.asarray(meta.get("vec_mean", []), dtype=np.float32)
        self.vec_scale = np.asarray(meta.get("vec_scale", []), dtype=np.float32)

    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["meta"]))
        return cls({k: data[k] for k in data.files if k != "meta"}, meta)

    def save(self, path):
        np.savez_compressed(path, meta=json.dumps(self.meta, ensure_ascii=False), **self.weights)
        return path

    def prepare(self, samples):
        """Build the network inputs from a live sample window."""
        if not samples or len(samples) < 12:
            return None
        times = np.asarray([s[0] for s in samples], dtype=float)
        values = np.asarray([s[1] for s in samples], dtype=float)
        if np.any(np.diff(times) <= 0) or times[-1] - times[0] < self.window * .7:
            return None
        vector = feature(samples, window=self.window)
        if vector is None:
            return None
        # Same helper the training windows go through, so the runtime transform
        # (detrend and the optional gravity alignment) cannot drift from it.
        raw = resample(times, values, float(times[-1]), self.length,
                       self.detrend, self.align, self.window)
        if raw is None:
            return None
        prepared = dict(raw=((raw - self.raw_mean[:, None]) / self.raw_scale[:, None]).astype(np.float32))
        if self.feature_dim:
            prepared["feat"] = ((vector - self.vec_mean) / self.vec_scale).astype(np.float32)
        return prepared

    def forward(self, prepared):
        weights, arch = self.weights, self.arch
        x = conv1d(prepared["raw"], weights["stem.weight"], stride=arch.stem_stride,
                   padding=arch.stem_kernel // 2)
        x = np.maximum(batch_norm(x, weights["stem_bn.weight"], weights["stem_bn.bias"],
                                  weights["stem_bn.running_mean"], weights["stem_bn.running_var"]), 0)
        for index, (cin, cout, dilation) in enumerate(arch.blocks()):
            prefix = f"blocks.{index}."
            h = conv1d(x, weights[prefix + "conv1.weight"], padding=2 * dilation, dilation=dilation)
            h = np.maximum(batch_norm(h, weights[prefix + "bn1.weight"], weights[prefix + "bn1.bias"],
                                      weights[prefix + "bn1.running_mean"],
                                      weights[prefix + "bn1.running_var"]), 0)
            h = conv1d(h, weights[prefix + "conv2.weight"], padding=dilation, dilation=dilation)
            h = batch_norm(h, weights[prefix + "bn2.weight"], weights[prefix + "bn2.bias"],
                           weights[prefix + "bn2.running_mean"], weights[prefix + "bn2.running_var"])
            residual = x if f"{prefix}skip.weight" not in weights else \
                conv1d(x, weights[prefix + "skip.weight"])
            x = np.maximum(h + residual, 0)
        pooled = np.concatenate([x.mean(axis=1), x.max(axis=1)])[None, :]
        if self.feature_dim:
            h = prepared["feat"][None, :] @ weights["feature.0.weight"].T + weights["feature.0.bias"]
            pooled = np.concatenate([pooled, np.maximum(h, 0)], axis=1)
        logits = pooled @ weights["classifier.weight"].T + weights["classifier.bias"]
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)

    def probabilities(self, prepared):
        if prepared is None:
            return np.zeros((1, len(self.labels)), dtype=np.float32)
        return self.forward(prepared)

    def predict(self, prepared):
        if prepared is None:
            return NEGATIVE, 0.0
        probs = self.forward(prepared)[0]
        best = int(np.argmax(probs))
        confidence = float(probs[best])
        runner_up = float(np.partition(probs, -2)[-2]) if len(probs) > 1 else 0.0
        if confidence < self.threshold or confidence - runner_up < self.margin:
            return NEGATIVE, 0.0
        return self.labels[best], confidence


def export(model, path, *, cooldown=.8, approved=False, extra=None):
    """Serialise a torch model plus its decision parameters into one npz."""
    meta = dict(version=1, kind="cnn", labels=list(LABELS), arch=asdict(model.arch),
                rate=model.rate, length=model.length, window=model.window,
                detrend=model.detrend,
                align=bool(getattr(model, "align", False)),
                feature_dim=model.feature_dim, raw_mean=model.raw_mean.tolist(),
                raw_scale=model.raw_scale.tolist(), vec_mean=model.vec_mean.tolist(),
                vec_scale=model.vec_scale.tolist(), threshold=model.threshold,
                margin=model.margin, cooldown=cooldown, approved=approved,
                deploy=bool(getattr(model, "deploy", False)))
    if extra:
        meta.update(extra)
    weights = {k: v.detach().cpu().numpy().astype(np.float32)
               for k, v in model.net.state_dict().items()}
    np.savez_compressed(path, meta=json.dumps(meta, ensure_ascii=False), **weights)
    return meta


# --------------------------------------------------------------------------
# evaluation helpers, shared by model selection and the final report
# --------------------------------------------------------------------------
def trial_metrics(expected, window_labels):
    """Trial-level precision/recall plus the negative-window safety count."""
    pairs, negative_windows = [], 0
    for label, predictions in zip(expected, window_labels):
        votes = {}
        for left, right in zip(predictions, predictions[1:]):
            if left == right and left != NEGATIVE:
                votes[left] = votes.get(left, 0) + 1
        prediction, best = NEGATIVE, 0
        for name, count in votes.items():          # first-inserted wins on ties
            if count > best:
                prediction, best = name, count
        pairs.append((label, prediction))
        if label == NEGATIVE:
            negative_windows += int(sum(p != NEGATIVE for p in predictions))
    tp = sum(a == b and a != NEGATIVE for a, b in pairs)
    fp = sum(a != b and b != NEGATIVE for a, b in pairs)
    fn = sum(a != b and a != NEGATIVE for a, b in pairs)
    per_label = {label: dict(correct=sum(a == b == label for a, b in pairs),
                             missed=sum(a == label and b != label for a, b in pairs),
                             false_positive=sum(a != label and b == label for a, b in pairs))
                 for label in LABELS}
    return dict(precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                false_positives_on_negative=negative_windows, per_label=per_label,
                confusion=[dict(expected=a, prediction=b) for a, b in pairs])


def score(metrics):
    """Acceptance-flavoured selection score, same shape as ``dataset.train``."""
    if metrics["precision"] >= GATE_PRECISION:
        return (metrics["precision"] + metrics["recall"]) / 2
    return metrics["precision"] / 2


def selection_key(metrics, objective="protocol"):
    """Ranking key for the threshold/margin grid.

    ``protocol`` is the repository's own objective (``dataset.train``): below
    the precision gate the score is half the precision, which hides how much
    recall that costs.  ``safe-recall`` puts the precision band first and
    maximises recall inside it, falling back to F1 when no candidate reaches
    the band -- same insistence on precision, readable recall.
    """
    precision, recall = metrics["precision"], metrics["recall"]
    if objective == "safe-recall":
        in_band = precision >= GATE_PRECISION
        total = precision + recall
        f1 = 2 * precision * recall / total if total else 0.0
        return (1.0 if in_band else 0.0, recall if in_band else f1, precision)
    return (score(metrics), precision, recall)


def selection_value(metrics, objective="protocol"):
    """The scalar logged per epoch: recall under ``safe-recall``."""
    key = selection_key(metrics, objective)
    return key[1] if objective == "safe-recall" else key[0]


def gate(test_labels, metrics, negative_minutes):
    return (set(test_labels) == set(LABELS) and metrics["precision"] >= GATE_PRECISION
            and metrics["recall"] >= GATE_RECALL and negative_minutes >= GATE_NEGATIVE_MINUTES
            and metrics["false_positives_on_negative"] == 0)


def windows_of(trials, split="train"):
    """Flatten a trial list into raw windows, feature vectors and class indices."""
    raw = np.concatenate([t[split]["raw"] for t in trials])
    feats = np.concatenate([t[split]["vec"] for t in trials])
    index = {label: i for i, label in enumerate(LABELS)}
    labels = np.concatenate([np.full(len(t[split]["raw"]), index[t["label"]], dtype=np.int64)
                             for t in trials])
    return raw, feats, labels


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------
def _forward_probabilities(net, trials, stats, *, use_features, device, batch):
    import torch

    def run():
        outputs = []
        with torch.no_grad():
            net.eval()
            for trial in trials:
                raw = ((trial["eval"]["raw"] - stats["raw_mean"][None, :, None])
                       / stats["raw_scale"][None, :, None]).astype(np.float32)
                feats = ((trial["eval"]["vec"] - stats["vec_mean"]) / stats["vec_scale"]
                         ).astype(np.float32) if use_features else None
                chunks = []
                for start in range(0, len(raw), batch):
                    raw_batch = torch.from_numpy(raw[start:start + batch]).to(device)
                    feat_batch = torch.from_numpy(feats[start:start + batch]).to(device) \
                        if feats is not None else None
                    chunks.append(torch.softmax(net(raw_batch, feat_batch), dim=1).cpu().numpy())
                outputs.append(np.concatenate(chunks) if chunks else np.zeros((0, len(LABELS))))
        return outputs

    return run


def _best_grid(fields, expected, *, objective="protocol"):
    """Threshold/margin grid on the validation session, mirroring the kNN grid."""
    selected = None
    for threshold in THRESHOLDS:
        for margin in MARGINS:
            metrics = trial_metrics(expected, [decide_fields(f, threshold, margin) for f in fields])
            key = selection_key(metrics, objective)
            if selected is None or key > selected[0]:
                selected = (key, threshold, margin)
    return selected


class _Exportable:
    """Carries what ``export`` needs, keeping torch out of the runtime module."""

    def __init__(self, net, arch, rate, detrend, feature_dim, raw_mean, raw_scale,
                 vec_mean, vec_scale, threshold, margin, align=False, window=WINDOW,
                 deploy=False):
        self.net = net
        self.arch = arch
        self.rate = rate
        self.window = float(window)
        self.length = int(round(rate * window))
        self.detrend = detrend
        self.align = bool(align)
        self.feature_dim = int(feature_dim)
        self.raw_mean = np.asarray(raw_mean, dtype=np.float32)
        self.raw_scale = np.asarray(raw_scale, dtype=np.float32)
        self.vec_mean = np.asarray(vec_mean, dtype=np.float32)
        self.vec_scale = np.asarray(vec_scale, dtype=np.float32)
        self.threshold = float(threshold)
        self.margin = float(margin)
        self.deploy = bool(deploy)


def hard_negative_order(probabilities, count):
    """Index the ``count`` negative windows the net finds most gesture-like.

    ``probabilities`` is the per-trial softmax output of
    ``_forward_probabilities`` for a negative-only trial list, in the same
    order as ``windows_of(trials, split="eval")``.  The score is the best
    gesture confidence, i.e. exactly the windows the gate has to suppress.
    """
    hardness = np.concatenate([p[:, :len(LABELS) - 1].max(axis=1) for p in probabilities])
    return np.argsort(-hardness)[:count]


def train_dl(folder, model_path, report_path, *, test_session=None, epochs=60, patience=15,
             deploy=False, threshold=None, margin=None,
             batch=64, learning_rate=3e-3, weight_decay=1e-2, seed=0, rate=RATE, window=WINDOW,
             detrend=True,
             use_features=True, augment_training=True, align_gravity=False,
             train_on_validation=False, rotation_augmentation=None, active_fraction=.4,
             train_limit=6, device=None, arch=None, verbose=False, gate_objective="protocol",
             retired_as_negative=False, retired_repeat=1, mine_negatives=0.0, mine_repeat=4,
             mine_from="fitting", mine_at=None):
    """Train one session-held-out fold, select the gate and write the report.

    ``retired_as_negative`` hands the fitting split the recordings whose label
    left ``LABELS`` as extra negatives (hand movement that must not trigger).
    The validation and test splits stay exactly as ``dataset.train`` defines
    them, so the report keeps comparing like for like with the baselines.

    ``mine_negatives`` (a fraction, 0 disables) runs one round of hard-negative
    mining at epoch ``mine_at`` (default a sixth of ``epochs``): the negative
    windows of ``mine_from`` are scored by the partly trained net, the most
    gesture-like ``fraction`` of them is repeated ``mine_repeat`` times in the
    fitting pool for the remaining epochs.  The pool grows at that epoch, so the
    one-cycle schedule is planned for the final size; class weights and
    normalisation statistics keep their pre-mining values, otherwise the repeat
    would be cancelled out by the class weights.

    ``deploy`` trains the model that ships: every session goes into the weights,
    nothing is held out, and therefore neither the gate nor the metrics can be
    honest, so ``threshold`` and ``margin`` are required.  The report then
    carries training-set numbers only and ``approved`` stays false; the real
    risk measure for such a model is the runtime false-trigger rate.

    ``window`` is the window length in seconds (default 0.8).  The window always
    ends at the newest sample, so a shorter window sees the recent gesture
    instead of a long stretch of rest before it: that is the deployment latency
    lever, and it also cuts the compute proportionally.  The hand-crafted
    ``feature`` branch is resampled over the same span, so its shape is kept.
    """
    import torch

    if window <= 0:
        raise ValueError("window must be positive")
    rng = np.random.default_rng(seed)
    arch = arch or Arch()
    skipped = []
    trials = load_trials(folder, rate=rate, window=window, detrend=detrend,
                         active_fraction=active_fraction,
                         train_limit=train_limit, skipped=skipped, align=align_gravity,
                         retired_as_negative=retired_as_negative)
    sessions = sorted({t["session"] for t in trials})
    if deploy:
        if not sessions:
            raise ValueError("deployment training needs at least one recording session")
    elif len(sessions) < 3:
        raise ValueError("need at least three complete recording sessions")
    held = None if deploy else (test_session or sessions[-1])
    if not deploy and held not in sessions:
        raise ValueError("unknown test session")
    # ``deploy`` is the model that actually ships, so every session goes into the
    # weights and nothing is held out.
    development = trials if deploy else [t for t in trials if t["session"] != held]
    test = [] if deploy else [t for t in trials
                              if t["session"] == held and not t.get("retired")]
    if {t["label"] for t in development} != set(LABELS) or (not deploy and not test):
        raise ValueError("training needs every label and test needs at least one trial")
    validation_session = sorted({t["session"] for t in development})[-1]
    # The protocol trains on one session only (fitting = development minus the
    # validation session), which is thin for a convolutional model.  With
    # ``train_on_validation`` (or ``deploy``) the weights see the validation
    # session too; the held test session is untouched either way, and the gate is
    # still chosen on the validation session.
    fitting = development if (deploy or train_on_validation) else \
        [t for t in development if t["session"] != validation_session]
    validation = [t for t in development if t["session"] == validation_session
                  and not t.get("retired")]
    if deploy:
        if threshold is None or margin is None:
            raise ValueError("deployment training needs an explicit threshold and margin: "
                             "nothing is held out to select them")
        gate_at = (float(threshold), float(margin))
    else:
        gate_at = None
    for part in ([fitting, validation] if deploy else [fitting, validation, test]):
        missing = set(LABELS) - {t["label"] for t in part}
        if missing:
            raise ValueError(f"session {part[0]['session']} misses labels: {sorted(missing)}")

    raw, feats, labels = windows_of(fitting)
    raw_mean, raw_scale = normalizer(raw)
    vec_mean = feats.mean(axis=0)
    vec_scale = np.maximum(feats.std(axis=0), .01)
    stats = dict(raw_mean=raw_mean, raw_scale=raw_scale, vec_mean=vec_mean, vec_scale=vec_scale)
    counts = np.bincount(labels, minlength=len(LABELS)).astype(np.float64)
    windows_fitting = int(len(labels))
    if retired_repeat > 1:
        # Only ~30 retired windows exist, so repeat them instead of pretending
        # their raw count (under 1% of the split) can outweigh the easy
        # negatives.  Statistics and class weights are taken before the repeat,
        # so this changes the sampling only.
        flags = np.concatenate([np.full(len(t["train"]["raw"]), bool(t.get("retired")))
                                for t in fitting])
        extra = np.flatnonzero(flags).repeat(retired_repeat - 1)
        if extra.size:
            raw, feats, labels = (np.concatenate([part, part[extra]])
                                  for part in (raw, feats, labels))
    scaled_raw = ((raw - raw_mean[None, :, None]) / raw_scale[None, :, None]).astype(np.float32)
    scaled_feats = ((feats - vec_mean) / vec_scale).astype(np.float32)
    # Hard-negative mining: how many windows get repeated decides the batch
    # count per epoch, hence the one-cycle schedule, so the pool is sized up
    # front even though the mining itself happens mid-training.
    mine_trials, planned_extra, mined_count, mine_at_epoch = [], 0, 0, None
    if mine_negatives > 0:
        source = validation if mine_from == "validation" else fitting
        mine_trials = [t for t in source if t["label"] == NEGATIVE and not t.get("retired")]
        pool_windows = sum(len(t["eval"]["raw"]) for t in mine_trials)
        if pool_windows:
            planned_extra = max(1, int(round(mine_negatives * pool_windows))) * mine_repeat
            mine_at_epoch = epochs // 6 if mine_at is None else int(mine_at)
    class_weights = torch.tensor(counts.sum() / np.maximum(counts, 1) / len(LABELS),
                                 dtype=torch.float32)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    net = torch_module()(arch, len(LABELS), feature_dim=feats.shape[1] if use_features else 0).to(device)
    optimiser = torch.optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=weight_decay)
    steps_per_epoch = max(1, int(np.ceil((2 if augment_training else 1)
                                         * (len(labels) + planned_extra) / batch)))
    settings = dict(AUGMENT)
    if rotation_augmentation is not None:
        settings["rotate_deg"] = float(rotation_augmentation)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=learning_rate,
                                                   total_steps=max(epochs, 1) * steps_per_epoch,
                                                   pct_start=.1)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=.05)
    probabilities_of = _forward_probabilities(net, validation, stats, use_features=use_features,
                                              device=device, batch=batch)
    expected = [t["label"] for t in validation]

    best, stale, history = None, 0, []
    for epoch in range(epochs):
        if mine_trials and epoch == mine_at_epoch:
            mine_raw, mine_feats, _ = windows_of(mine_trials, split="eval")
            if len(mine_raw):
                probabilities = _forward_probabilities(net, mine_trials, stats,
                                                       use_features=use_features, device=device,
                                                       batch=batch)()
                mined_count = max(1, int(round(mine_negatives * len(mine_raw))))
                order = hard_negative_order(probabilities, mined_count)
                hardness = np.concatenate([p[:, :len(LABELS) - 1].max(axis=1)
                                           for p in probabilities])
                hard_raw, hard_feats = mine_raw[order], mine_feats[order]
                hard_labels = np.full(len(order), LABELS.index(NEGATIVE), dtype=labels.dtype)
                hard_scaled_raw = ((hard_raw - raw_mean[None, :, None])
                                   / raw_scale[None, :, None]).astype(np.float32)
                hard_scaled_feats = ((hard_feats - vec_mean) / vec_scale).astype(np.float32)
                if verbose:
                    print(f"mining {mined_count} hard negatives from {mine_from} "
                          f"(median score {np.median(hardness[order]):.3f})", flush=True)
                for _ in range(mine_repeat):
                    raw = np.concatenate([raw, hard_raw])
                    feats = np.concatenate([feats, hard_feats])
                    labels = np.concatenate([labels, hard_labels])
                    scaled_raw = np.concatenate([scaled_raw, hard_scaled_raw])
                    scaled_feats = np.concatenate([scaled_feats, hard_scaled_feats])
            mine_trials = []
        net.train()
        if augment_training and epoch > 0:
            order = rng.permutation(len(labels))
            extra = np.stack([augment(raw[i], rng, sigma=raw_scale, **settings) for i in order])
            epoch_raw = np.concatenate([scaled_raw,
                                        ((extra - raw_mean[None, :, None])
                                         / raw_scale[None, :, None]).astype(np.float32)])
            epoch_feats = np.concatenate([scaled_feats, scaled_feats[order]])
            epoch_labels = np.concatenate([labels, labels[order]])
        else:
            epoch_raw, epoch_feats, epoch_labels = scaled_raw, scaled_feats, labels
        shuffle = rng.permutation(len(epoch_labels))
        total_loss = 0.0
        for start in range(0, len(shuffle), batch):
            index = shuffle[start:start + batch]
            raw_batch = torch.from_numpy(epoch_raw[index]).to(device)
            feat_batch = torch.from_numpy(epoch_feats[index]).to(device) if use_features else None
            target = torch.from_numpy(epoch_labels[index]).to(device)
            optimiser.zero_grad()
            loss = loss_fn(net(raw_batch, feat_batch), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimiser.step()
            schedule.step()
            total_loss += loss.item() * len(index)
        if deploy:
            # Nothing is held out, so there is no honest signal to rank epochs on:
            # run the fixed budget and keep the last weights.
            history.append(dict(epoch=epoch, loss=total_loss / max(len(epoch_labels), 1),
                                selection=None, threshold=gate_at[0], margin=gate_at[1],
                                precision=None, recall=None,
                                false_positives_on_negative=None))
            if verbose:
                print(f"epoch {epoch:3d} loss {history[-1]['loss']:.4f}", flush=True)
            continue
        fields = [window_fields(p) for p in probabilities_of()]
        key, threshold, margin = _best_grid(fields, expected, objective=gate_objective)
        metrics = trial_metrics(expected, [decide_fields(f, threshold, margin) for f in fields])
        value = selection_value(metrics, gate_objective)
        record = dict(epoch=epoch, loss=total_loss / max(len(epoch_labels), 1), selection=value,
                      threshold=threshold, margin=margin, precision=metrics["precision"],
                      recall=metrics["recall"],
                      false_positives_on_negative=metrics["false_positives_on_negative"])
        history.append(record)
        if best is None or key > best[0]:
            best = (key, epoch, threshold, margin, metrics,
                    {k: v.clone() for k, v in net.state_dict().items()})
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                if verbose:
                    print(f"stopping at epoch {epoch}: no validation gain for {patience} epochs",
                          flush=True)
                break
        if verbose:
            print(f"epoch {epoch:3d} loss {record['loss']:.4f} val P {metrics['precision']:.3f} "
                  f"R {metrics['recall']:.3f} negFP {metrics['false_positives_on_negative']} "
                  f"thr {threshold} margin {margin}", flush=True)

    if deploy:
        # The gate is fixed, so the loop never filled ``best``: the shipped
        # weights are the last epoch and the validation numbers are memorised.
        best = (None, len(history), gate_at[0], gate_at[1],
                trial_metrics(expected, [decide(p, gate_at[0], gate_at[1])
                                         for p in probabilities_of()]),
                {k: v.clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[5])
    net.eval()
    if deploy:
        expected_train = [t["label"] for t in development]
        metrics = trial_metrics(expected_train,
                                [decide(p, best[2], best[3]) for p in
                                 _forward_probabilities(net, development, stats,
                                                        use_features=use_features,
                                                        device=device, batch=batch)()])
        negative_minutes = sum(t["duration"] for t in development
                               if t["label"] == NEGATIVE) / 60
        approved = False
    else:
        expected_test = [t["label"] for t in test]
        metrics = trial_metrics(expected_test,
                                [decide(p, best[2], best[3]) for p in
                                 _forward_probabilities(net, test, stats, use_features=use_features,
                                                        device=device, batch=batch)()])
        negative_minutes = sum(t["duration"] for t in test if t["label"] == NEGATIVE) / 60
        approved = gate(sorted({t["label"] for t in test}), metrics, negative_minutes)
    latency_ms = _torch_latency(net, use_features, device, int(round(rate * window)))

    report = dict(test_session=held, validation_session=validation_session, deploy=deploy,
                  test_labels=sorted({t["label"] for t in test}), skipped_trials=skipped,
                  threshold=best[2], margin=best[3], precision=metrics["precision"],
                  recall=metrics["recall"], confusion=metrics["confusion"],
                  negative_minutes=negative_minutes,
                  false_positives_on_negative=metrics["false_positives_on_negative"],
                  per_label=metrics["per_label"], approved=approved,
                  validation=dict(best[4]), best_epoch=best[1], epochs_run=len(history),
                  epochs=epochs, history=history,
                  parameters=sum(p.numel() for p in net.parameters()),
                  device=device, rate=rate, window=window, length=int(round(rate * window)),
                  detrend=detrend,
                  use_features=use_features, feature_dim=feats.shape[1] if use_features else 0,
                  augment_training=augment_training, align_gravity=align_gravity,
                  train_on_validation=train_on_validation,
                  gate_objective=gate_objective, retired_as_negative=retired_as_negative,
                  retired_trials=sum(1 for t in fitting if t.get("retired")),
                  rotation_augmentation=settings["rotate_deg"], arch=asdict(arch), seed=seed,
                  windows_fitting=windows_fitting, retired_repeat=retired_repeat,
                  mine_negatives=mine_negatives, mine_repeat=mine_repeat, mine_from=mine_from,
                  mined_windows=mined_count,
                  windows_validation=int(sum(len(t["eval"]["raw"]) for t in validation)),
                  torch_inference_ms=latency_ms,
                  note=(("Deployment model: every session is in the weights and nothing is held "
                         "out, so precision/recall here are training-set numbers and the "
                         "acceptance gate cannot be applied. " if deploy else "")
                        + "Positive metrics are per trial; negative safety count is per "
                          "nonoverlapping window. Threshold is the softmax confidence, not the "
                          "kNN distance."))
    model = _Exportable(net, arch, rate, detrend, feats.shape[1] if use_features else 0,
                        raw_mean, raw_scale, vec_mean, vec_scale, best[2], best[3],
                        align=align_gravity, window=window, deploy=deploy)
    export(model, model_path, cooldown=.8, approved=approved,
           extra=dict(seed=seed, test_session=held, validation_session=validation_session,
                      best_epoch=best[1], epochs=epochs, windows_fitting=windows_fitting,
                      gate_objective=gate_objective,
                      mined_windows=mined_count,
                      trained_at=time.strftime("%Y-%m-%d %H:%M:%S")))
    Path(report_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _torch_latency(net, use_features, device, length):
    import torch

    raw = torch.zeros(1, 6, length, device=device)
    feats = torch.zeros(1, 80, device=device) if use_features else None
    with torch.no_grad():
        net.eval()
        for _ in range(3):
            net(raw, feats)
        start = time.perf_counter()
        for _ in range(20):
            net(raw, feats)
        return (time.perf_counter() - start) / 20 * 1000


def numpy_latency(path, repeats=20):
    """Measure the numpy inference path so reports quote real numbers."""
    model = NumpyModel.load(path)
    prepared = dict(raw=np.zeros((6, model.length), dtype=np.float32))
    if model.feature_dim:
        prepared["feat"] = np.zeros(model.feature_dim, dtype=np.float32)
    for _ in range(3):
        model.forward(prepared)
    start = time.perf_counter()
    for _ in range(repeats):
        model.forward(prepared)
    return (time.perf_counter() - start) / repeats * 1000
