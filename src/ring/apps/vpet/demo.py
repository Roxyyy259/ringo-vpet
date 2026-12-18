"""Live gesture demo: pick a trained model, wear the ring, watch the label.

Run it from the repository ``.venv`` (PyQt6 + numpy; no torch needed, because the
``.npz`` model replays with numpy alone)::

    .venv\\Scripts\\python.exe -m ring.apps.vpet demo

The window subscribes to the running Ring Studio stream (127.0.0.1:17888) or
replays a recording, scores the live window with the chosen model and shows the
current label, the class probabilities and the event history.  ``--headless``
prints the same decisions as JSON lines, which is also how the self-test runs
without a display.
"""
from __future__ import annotations

import argparse
import json
import queue
import socket
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .bridge import RINGO_ADDRESS
from .control import COMMAND
from .gestures import LABELS, RATE, WINDOW, Model, StreamRecognizer, feature

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_FOLDER = ROOT / "data"
MODEL_SUFFIXES = (".npz", ".joblib", ".json")
GLOSS = {"wave": "挥手", "tap": "轻拍", "lift": "抬起", "dead": "倒下",
         "snap": "打响指", "release": "松手", "negative": "无动作"}


def label_text(label):
    """``tap（轻拍）→ STUDY``: the label, a gloss, and the VPet command if any."""
    text = f"{label}（{GLOSS.get(label, '未知')}）"
    command = COMMAND.get(label)
    return f"{text} → {command}" if command else text


def describe_model(model):
    """One line explaining what the chosen model expects."""
    if getattr(model, "deploy", False):
        state = "部署模型（全体轮次训练，未过离线门槛）"
    elif getattr(model, "approved", False):
        state = "已过离线门槛"
    else:
        state = "未过离线门槛"
    parts = [state, f"窗口 {float(getattr(model, 'window', WINDOW)):.2f}s",
             f"{int(getattr(model, 'rate', RATE))} Hz"]
    if getattr(model, "align", False):
        parts.append("重力对齐")
    margin = getattr(model, "margin", None)
    parts.append(f"阈值 {float(model.threshold):.2f}"
                 + ("" if margin is None else f" / 间隔 {float(margin):.2f}"))
    return " · ".join(parts)


def available_models(folder=DEFAULT_FOLDER):
    """Every loadable model in ``folder``, with a one-line description."""
    found = []
    for path in sorted(Path(folder).glob("*")):
        if path.is_dir() or path.name.endswith("-report.json"):
            continue
        if path.suffix not in MODEL_SUFFIXES:
            continue
        try:
            model = Model.load(path)
            status = describe_model(model)
        except Exception:                      # not a model file: skip it silently
            continue
        found.append(dict(path=path.resolve(), name=path.name, status=status))
    return found


def open_stream(address=RINGO_ADDRESS, ring_address=None):
    """Subscribe to Ring Studio's JSONL stream and return the open socket.

    The demo opens its own socket instead of using ``bridge.ringo_messages``
    because stopping has to close the connection: the subscribe read blocks and
    ``ringo_messages`` does not hand out the socket.  The request mirrors it.
    """
    connection = socket.create_connection(address, timeout=3)
    connection.settimeout(None)                # the subscribe read blocks until data arrives
    request = {"cmd": "subscribe", "rings": [ring_address] if ring_address else [],
               "streams": ["imu"]}
    connection.sendall((json.dumps(request) + "\n").encode())
    return connection


def stream_items(connection):
    """Yield the IMU messages of an open subscription until the socket closes."""
    with connection.makefile("r", encoding="utf-8") as lines:
        for raw in lines:
            raw = raw.strip()
            if not raw:
                continue
            try:
                message = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(message, dict) and message.get("type") == "imu":
                yield message


def recording_items(path):
    """Yield the IMU rows of a recording, exactly as the recognizer wants them."""
    with Path(path).open(encoding="utf-8") as lines:
        for raw in lines:
            raw = raw.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and row.get("type") == "imu":
                yield row


def probe(model, samples):
    """The current window decision plus class probabilities when available."""
    prepare = getattr(model, "prepare", None)
    prepared = prepare(samples) if prepare else feature(samples)
    label, confidence = model.predict(prepared)
    probabilities = None
    if prepared is not None and hasattr(model, "probabilities"):
        probabilities = np.asarray(model.probabilities(prepared), dtype=float)[0]
    return label, float(confidence), probabilities


class Session:
    """Feed items into a recognizer and report live decisions and events.

    The recognizer produces the events exactly like ``recognize`` does, so what
    the demo highlights is what VPet would act on; the live label is a second
    probe of the same window, used only for the display.
    """

    def __init__(self, model, *, inference_interval=.05, debounce=.05, speed=1.0):
        self.model = model
        self.recognizer = StreamRecognizer(model, inference_interval=inference_interval,
                                           debounce=debounce)
        self.inference_interval = float(inference_interval)
        self.speed = max(float(speed), .05)
        self.last_probe = -float("inf")
        self.decisions = 0
        self.inference_ms = 0.0
        self.events = Counter()
        self.last_event_at = None

    def feed(self, item):
        """Consume one item; returns a decision dict or None when idle."""
        event = self.recognizer.push(item)
        stamp = item.get("timestamp")
        if not isinstance(stamp, (int, float)) or stamp - self.last_probe < self.inference_interval:
            return None
        self.last_probe = stamp
        started = time.perf_counter()
        label, confidence, probabilities = probe(self.model, self.recognizer.samples)
        self.inference_ms = (.8 * self.inference_ms
                             + .2 * (time.perf_counter() - started) * 1000)
        self.decisions += 1
        if event:
            self.events[event["label"]] += 1
            self.last_event_at = time.time()
        return dict(label=label, confidence=confidence, probabilities=probabilities,
                    event=event, inference_ms=self.inference_ms)


class Reader(threading.Thread):
    """Consume one source, score it, and hand every result to ``report``."""

    def __init__(self, session, items, *, report, pacing=False, stop_event=None, seconds=0.0):
        super().__init__(daemon=True)
        self.session = session
        self.items = items
        self.report = report
        self.pacing = pacing
        self.stop_event = stop_event or threading.Event()
        self.seconds = seconds

    def run(self):
        started, previous = time.perf_counter(), None
        try:
            for item in self.items():
                if self.stop_event.is_set():
                    break
                if self.seconds and time.perf_counter() - started > self.seconds:
                    self.report("status", f"已到 {self.seconds:g} 秒上限")
                    break
                stamp = item.get("timestamp")
                if self.pacing and isinstance(stamp, (int, float)) and previous is not None:
                    delay = min(max(stamp - previous, 0.0) / self.session.speed, .5)
                    if delay:
                        time.sleep(delay)
                if isinstance(stamp, (int, float)):
                    previous = stamp
                decision = self.session.feed(item)
                if decision:
                    self.report("decision", decision)
        except OSError as error:
            if not self.stop_event.is_set():
                self.report("status", f"数据源断开：{error}")
        except Exception as error:                     # a demo must not die on data
            self.report("status", f"出错：{type(error).__name__}: {error}")
        finally:
            self.report("status", "已停止")


def run_headless(args, models):
    """Print the decisions as JSON lines; also the self-test without a display."""
    model_path = args.model or (models[0]["path"] if models else None)
    if model_path is None:
        print(json.dumps({"error": f"{args.folder} 里没有可加载的模型"},
                         ensure_ascii=False))
        return 2
    model = Model.load(model_path)
    print(json.dumps({"model": Path(model_path).name, "detail": describe_model(model)},
                     ensure_ascii=False), flush=True)
    session = Session(model, inference_interval=args.inference_interval,
                      debounce=args.debounce, speed=args.speed)
    connection, previous, heartbeat = None, None, 0.0
    if args.replay:
        source, pacing = (lambda: recording_items(args.replay)), True
    else:
        connection = open_stream(ring_address=args.ring)
        source, pacing = (lambda: stream_items(connection)), False

    def report(kind, payload):
        nonlocal previous, heartbeat
        if kind == "status":
            print(json.dumps({"status": payload}, ensure_ascii=False), flush=True)
            return
        label, event = payload["label"], payload["event"]
        now = time.perf_counter()
        changed = label != previous
        due = now - heartbeat >= 1.0
        if not (changed or event or due):
            return
        previous, heartbeat = label, now
        probabilities = payload["probabilities"]
        line = dict(label=label, confidence=round(payload["confidence"], 3),
                    inference_ms=round(payload["inference_ms"], 2),
                    decisions=session.decisions)
        if event:
            line["event"] = event["label"]
        if probabilities is not None:
            line["top"] = [[LABELS[i], round(float(probabilities[i]), 3)]
                           for i in np.argsort(-probabilities)[:3]]
        print(json.dumps(line, ensure_ascii=False), flush=True)

    stop = threading.Event()
    reader = Reader(session, source, report=report, pacing=pacing, stop_event=stop,
                    seconds=args.seconds)
    reader.start()
    try:
        reader.join()
    except KeyboardInterrupt:
        stop.set()
        if connection is not None:
            connection.close()
        reader.join(timeout=2)
    if connection is not None:
        connection.close()
    print(json.dumps({"events": dict(session.events), "decisions": session.decisions},
                     ensure_ascii=False), flush=True)
    return 0


def run_window(args, models):
    """The PyQt6 window: model picker first, then the live label."""
    from PyQt6.QtCore import Qt, QTimer
    from PyQt6.QtWidgets import (QApplication, QComboBox, QFileDialog, QGridLayout, QGroupBox,
                                 QHBoxLayout, QLabel, QLineEdit, QListWidget, QProgressBar,
                                 QPushButton, QVBoxLayout, QWidget)

    class Window(QWidget):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("Ringo 手势演示")
            self.setMinimumSize(780, 660)
            self.models = list(models)
            self.session = None
            self.reader = None
            self.connection = None
            self.stop_event = threading.Event()
            self.recording = Path(args.replay).resolve() if args.replay else None
            self.queue = queue.Queue()
            self.bars = {}
            self.counts = Counter()
            self.last_event_wall = None

            self.model_combo = QComboBox()
            self.ring_edit = QLineEdit(placeholderText="戒指地址（留空 = 全部）")
            if args.ring:
                self.ring_edit.setText(args.ring)
            self.source_combo = QComboBox()
            self.source_combo.addItem("实时戒指数据流（Ring Studio 127.0.0.1:17888）")
            self.source_combo.addItem("回放录像")
            self.recording_label = QLabel("未选择录像文件")
            refresh, browse = QPushButton("刷新列表"), QPushButton("浏览模型…")
            choose_replay = QPushButton("选择录像…")
            self.start_button, self.stop_button = QPushButton("开始识别"), QPushButton("停止")
            self.stop_button.setEnabled(False)
            refresh.clicked.connect(self.reload_models)
            browse.clicked.connect(self.browse_model)
            choose_replay.clicked.connect(self.browse_recording)
            self.start_button.clicked.connect(self.start)
            self.stop_button.clicked.connect(self.stop)
            self.source_combo.currentIndexChanged.connect(self.source_changed)

            self.model_info = QLabel("先选一个模型")
            self.model_info.setWordWrap(True)
            self.current = QLabel("无动作")
            self.current.setStyleSheet("font-size: 34px; font-weight: 600; color: #888;")
            self.confidence = QLabel("等待开始")
            self.hint = QLabel("")
            self.hint.setStyleSheet("color: #777;")

            bars_box = QGroupBox("当前窗口的类别概率")
            bars_grid = QGridLayout(bars_box)
            for row, label in enumerate(LABELS):
                name = QLabel(label_text(label))
                value = QProgressBar()
                value.setRange(0, 1000)
                value.setTextVisible(False)
                value.setFixedHeight(14)
                bars_grid.addWidget(name, row, 0)
                bars_grid.addWidget(value, row, 1)
                self.bars[label] = value

            self.history = QListWidget()
            self.stats = QLabel("事件：—")
            self.status = QLabel("就绪")
            self.status.setStyleSheet("color: #555;")

            pickers = QGridLayout()
            pickers.addWidget(QLabel("模型"), 0, 0)
            pickers.addWidget(self.model_combo, 0, 1)
            pickers.addWidget(refresh, 0, 2)
            pickers.addWidget(browse, 0, 3)
            pickers.addWidget(QLabel("数据源"), 1, 0)
            pickers.addWidget(self.source_combo, 1, 1)
            pickers.addWidget(choose_replay, 1, 2)
            pickers.addWidget(self.ring_edit, 1, 3)
            buttons = QHBoxLayout()
            buttons.addWidget(self.start_button)
            buttons.addWidget(self.stop_button)
            buttons.addStretch(1)

            layout = QVBoxLayout(self)
            layout.addLayout(pickers)
            layout.addWidget(self.model_info)
            layout.addWidget(self.current)
            layout.addWidget(self.confidence)
            layout.addWidget(self.hint)
            layout.addWidget(bars_box)
            layout.addLayout(buttons)
            layout.addWidget(self.stats)
            layout.addWidget(QLabel("事件历史（新事件在最上面）"))
            layout.addWidget(self.history, 1)
            layout.addWidget(self.status)

            self.reload_models()
            if self.recording:
                self.recording_label.setText(f"录像：{Path(self.recording).name}")
                self.source_combo.setCurrentIndex(1)
            self.timer = QTimer(self)
            self.timer.timeout.connect(self.drain)
            self.timer.start(50)

        # -- pickers ---------------------------------------------------------
        def reload_models(self):
            self.model_combo.clear()
            self.model_combo.addItem("（选择模型）", None)
            if not self.models:
                self.model_combo.addItem(f"{args.folder} 里没有可加载的模型", None)
            for entry in self.models:
                self.model_combo.addItem(f"{entry['name']} — {entry['status']}", entry["path"])
            if args.model:
                wanted = Path(args.model).resolve()
                for index in range(self.model_combo.count()):
                    data = self.model_combo.itemData(index)
                    if data is not None and Path(data).resolve() == wanted:
                        self.model_combo.setCurrentIndex(index)

        def browse_model(self):
            path, _ = QFileDialog.getOpenFileName(self, "选择模型", str(args.folder),
                                                  "模型 (*.npz *.joblib *.json)")
            if not path:
                return
            try:
                Model.load(path)
            except Exception as error:
                self.status.setText(f"这个文件不是可用模型：{error}")
                return
            self.models.append(dict(path=Path(path).resolve(), name=Path(path).name,
                                    status=describe_model(Model.load(path))))
            self.reload_models()
            wanted = Path(path).resolve()
            for index in range(self.model_combo.count()):
                data = self.model_combo.itemData(index)
                if data is not None and Path(data).resolve() == wanted:
                    self.model_combo.setCurrentIndex(index)

        def browse_recording(self):
            path, _ = QFileDialog.getOpenFileName(self, "选择录像", str(ROOT / "data"),
                                                  "录像 (*.jsonl)")
            if path:
                self.recording = Path(path).resolve()
                self.recording_label.setText(f"录像：{Path(path).name}")
                self.source_combo.setCurrentIndex(1)

        def source_changed(self, index):
            replay = index == 1
            self.ring_edit.setEnabled(not replay)
            self.recording_label.setVisible(replay)
            for widget in (self.history,):
                widget.setEnabled(True)

        # -- run control -----------------------------------------------------
        def start(self):
            path = self.model_combo.currentData()
            if path is None:
                self.status.setText("先在“模型”里选一个训好的模型")
                return
            try:
                model = Model.load(path)
            except Exception as error:
                self.status.setText(f"模型加载失败：{error}")
                return
            self.model_info.setText(f"{Path(path).name} — {describe_model(model)}")
            self.session = Session(model, inference_interval=args.inference_interval,
                                   debounce=args.debounce, speed=args.speed)
            session = self.session
            self.stop_event = threading.Event()
            pacing = False
            if self.source_combo.currentIndex() == 1:
                if not self.recording:
                    self.status.setText("先选一个录像文件")
                    return
                source, pacing = (lambda: recording_items(self.recording)), True
            else:
                try:
                    self.connection = open_stream(ring_address=self.ring_edit.text().strip()
                                                  or args.ring)
                except OSError as error:
                    self.status.setText(f"连不上 Ring Studio {RINGO_ADDRESS}：{error}")
                    return
                source = lambda: stream_items(self.connection)
            self.reader = Reader(session, source, report=self.on_report, pacing=pacing,
                                 stop_event=self.stop_event, seconds=args.seconds)
            self.reader.start()
            self.start_button.setEnabled(False)
            self.stop_button.setEnabled(True)
            self.counts.clear()
            self.history.clear()
            self.last_event_wall = None
            self.stats.setText("事件：—")
            self.status.setText("回放中…" if pacing else "识别中…（戴好戒指做动作）")

        def stop(self):
            self.stop_event.set()
            if self.connection is not None:
                try:
                    self.connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                self.connection.close()
                self.connection = None
            self.reader = None
            self.start_button.setEnabled(True)
            self.stop_button.setEnabled(False)
            self.status.setText("已停止；可以换模型或数据源后重新开始")
            for bar in self.bars.values():
                bar.setValue(0)
            self.confidence.setText("等待开始")

        def on_report(self, kind, payload):
            self.queue.put((kind, payload))

        def drain(self):
            while True:
                try:
                    kind, payload = self.queue.get_nowait()
                except queue.Empty:
                    break
                if kind == "status":
                    self.status.setText(payload)
                    if payload == "已停止":
                        self.start_button.setEnabled(True)
                        self.stop_button.setEnabled(False)
                else:
                    self.display(payload)
            if self.session and self.last_event_wall:
                self.stats.setText(self.stats_text())

        def stats_text(self):
            if not self.session:
                return "事件：—"
            counts = " ".join(f"{label_text(label)}({count})"
                              for label, count in sorted(self.counts.items()))
            age = "" if self.last_event_wall is None else \
                f" · 最近事件 {time.time() - self.last_event_wall:.1f}s 前"
            return (f"事件：{sum(self.counts.values())} 次  {counts}{age}"
                    f" · 决策 {self.session.decisions} 次 · 单窗推理 "
                    f"{self.session.inference_ms:.1f} ms")

        def display(self, payload):
            label, confidence = payload["label"], payload["confidence"]
            gesture = label != "negative"
            self.current.setText(label_text(label))
            self.current.setStyleSheet("font-size: 34px; font-weight: 600; color: %s;"
                                       % ("#0a7" if gesture else "#888"))
            self.confidence.setText(f"置信度 {confidence:.2f} · 单窗推理 "
                                    f"{payload['inference_ms']:.1f} ms")
            probabilities = payload["probabilities"]
            if probabilities is None:
                self.hint.setText("该模型只给出标签与置信度，没有类别概率（kNN/候选树）")
                for name, bar in self.bars.items():
                    bar.setValue(int(confidence * 1000) if name == label else 0)
            else:
                self.hint.setText("")
                for index, name in enumerate(LABELS):
                    self.bars[name].setValue(int(max(0.0, float(probabilities[index])) * 1000))
            event = payload["event"]
            if event:
                self.counts[event["label"]] += 1
                self.last_event_wall = time.time()
                stamp = time.strftime("%H:%M:%S")
                self.history.insertItem(0, f"{stamp}  {label_text(event['label'])}  "
                                            f"置信度 {event['confidence']:.2f}")
                while self.history.count() > 200:
                    self.history.takeItem(self.history.count() - 1)
            self.stats.setText(self.stats_text())

        def keyPressEvent(self, event):
            if event.key() == Qt.Key.Key_Escape:
                self.close()

        def closeEvent(self, event):
            self.stop()
            event.accept()

    app = QApplication(sys.argv[:1])
    window = Window()
    window.show()
    if args.self_test:
        window.start()
        QTimer.singleShot(int(args.self_test * 1000), app.quit)
    code = app.exec()
    if args.self_test:
        session = window.session
        print(json.dumps(dict(self_test=True, model=window.model_info.text(),
                              decisions=getattr(session, "decisions", 0),
                              events=dict(getattr(session, "events", {})),
                              status=window.status.text()), ensure_ascii=False), flush=True)
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ringo-vpet demo",
                                     description="live gesture demo: pick a model, watch the label")
    parser.add_argument("--model", type=Path, help="model file (otherwise pick it in the window)")
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER,
                        help="folder scanned for models (default: data/)")
    parser.add_argument("--ring", help="ring address filter for the live stream")
    parser.add_argument("--replay", type=Path, help="replay this recording instead of the live stream")
    parser.add_argument("--speed", type=float, default=1.0, help="replay speed-up factor")
    parser.add_argument("--headless", action="store_true",
                        help="print decisions as JSON lines instead of opening a window")
    parser.add_argument("--self-test", type=float, nargs="?", const=4.0, default=None,
                        metavar="SECONDS",
                        help="build the window, start it, quit after SECONDS (default 4) and "
                             "print a summary: how the window path is verified without a user")
    parser.add_argument("--seconds", type=float, default=0.0, help="stop after this many seconds")
    parser.add_argument("--inference-interval", type=float, default=.05,
                        help="seconds between two live window scores (default .05)")
    parser.add_argument("--debounce", type=float, default=.05,
                        help="how long the same label must survive before it fires (default .05)")
    args = parser.parse_args(argv)
    found = available_models(args.folder)
    if args.headless:
        return run_headless(args, found)
    if not found and not args.model:
        print(f"note: {args.folder} 里没有可加载的模型，窗口里只能用“浏览模型…”手工选择")
    return run_window(args, found)


if __name__ == "__main__":
    sys.exit(main())
