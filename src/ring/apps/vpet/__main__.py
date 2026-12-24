"""Manual VPet command and Ringo connection diagnostics."""
import argparse
import json
import sys
import time

from .bridge import COMMANDS, VPetSession, live_ringo_messages, ringo_messages, send_command
from .dataset import collect, train
from .gestures import LABELS, RATE, Model, StreamRecognizer
from .control import CalibratedMovement, Controller, VPetCommandError


def main() -> int:
    # ``demo`` forwards its own flags (and its own --help) to ring.apps.vpet.demo,
    # so it is dispatched before argparse sees them.
    if sys.argv[1:2] == ["demo"]:
        from .demo import main as demo_main
        return demo_main(sys.argv[2:])
    parser = argparse.ArgumentParser(description="Ringo to VPet bridge")
    sub = parser.add_subparsers(dest="mode", required=True)
    send = sub.add_parser("send", help="send one manual VPet command")
    send.add_argument("command", choices=sorted(COMMANDS))
    send.add_argument("--dx", type=float, default=0)
    send.add_argument("--dy", type=float, default=0)
    move = sub.add_parser("move", help="test one complete lifted-move sequence")
    move.add_argument("dx", type=float)
    move.add_argument("dy", type=float)
    watch = sub.add_parser("ringo", help="show Ringo status and a few IMU frames")
    watch.add_argument("--ring", help="BLE address of one Ringo")
    watch.add_argument("--count", type=int, default=5)
    watch.add_argument("--status-only", action="store_true")
    recording = sub.add_parser("collect", help="record one labelled gesture trial")
    recording.add_argument("path")
    recording.add_argument("--label", required=True, choices=LABELS)
    recording.add_argument("--session", required=True)
    recording.add_argument("--ring", required=True)
    recording.add_argument("--wearing", required=True)
    recording.add_argument("--duration", type=float, default=1.6)
    recording.add_argument("--prepare", type=float, default=3,
                           help="seconds before the start cue")
    training = sub.add_parser("train", help="train and evaluate held-out sessions")
    training.add_argument("folder")
    training.add_argument("model")
    training.add_argument("report")
    training.add_argument("--test-session")
    training.add_argument("--train-on-validation", action="store_true",
                          help="tune the threshold with a model that has already seen the validation session")
    tree_training = sub.add_parser("train-tree", help="fit optional ExtraTrees classifier")
    tree_training.add_argument("folder")
    tree_training.add_argument("model")
    tree_training.add_argument("report")
    tree_training.add_argument("--test-session")
    tree_training.add_argument("--train-on-validation", action="store_true",
                               help="tune the threshold with an estimator that has already seen the validation session")
    dl_training = sub.add_parser("train-dl",
                                 help="train and evaluate the convolutional classifier")
    dl_training.add_argument("folder")
    dl_training.add_argument("model")
    dl_training.add_argument("report")
    dl_training.add_argument("--test-session")
    dl_training.add_argument("--epochs", type=int, default=60)
    dl_training.add_argument("--seed", type=int, default=0)
    dl_training.add_argument("--rate", type=int, default=RATE,
                             help="resampling rate for the raw window ablation")
    dl_training.add_argument("--no-features", action="store_true",
                             help="ablation: drop the hand-crafted feature branch")
    dl_training.add_argument("--no-detrend", action="store_true",
                             help="ablation: keep the ring's resting orientation")
    dl_training.add_argument("--no-augment", action="store_true",
                             help="ablation: train without the augmentation pass")
    dl_training.add_argument("--align-gravity", action="store_true",
                             help="rotate each window so the resting direction is +Z")
    dl_training.add_argument("--train-on-validation", action="store_true",
                             help="let the weights see the validation session too")
    dl_training.add_argument("--rotation-augmentation", type=float,
                             help="augmentation rotation in degrees (default 12)")
    dl_training.add_argument("--gate-objective", choices=("protocol", "safe-recall"),
                             default="protocol",
                             help="threshold/margin selection objective")
    dl_training.add_argument("--retired-as-negative", action="store_true",
                             help="train on retired labels (pet, ...) as hard negatives")
    dl_training.add_argument("--retired-repeat", type=int, default=1,
                             help="repeat those retired windows this many times in fitting")
    dl_training.add_argument("--mine-negatives", type=float, default=0.0,
                             help="fraction of the most gesture-like negative windows to repeat")
    dl_training.add_argument("--mine-repeat", type=int, default=4,
                             help="how many times each mined window enters the fitting pool")
    dl_training.add_argument("--mine-from", choices=("fitting", "validation"), default="fitting",
                             help="which split the mined negatives are scored on")
    dl_training.add_argument("--mine-at", type=int, default=None,
                             help="epoch of the mining round (default: a sixth of --epochs)")
    dl_training.add_argument("--window", type=float, default=0.8,
                             help="window length in seconds (default 0.8); shorter means "
                                  "less fill latency and less compute")
    dl_training.add_argument("--deploy", action="store_true",
                             help="train the shipped model on every session (nothing held out); "
                                  "requires --threshold and --margin")
    dl_training.add_argument("--threshold", type=float, default=None,
                             help="softmax confidence gate (required with --deploy)")
    dl_training.add_argument("--margin", type=float, default=None,
                             help="runner-up margin gate (required with --deploy)")
    dl_training.add_argument("--verbose", action="store_true")
    sub.add_parser("demo", help="live gesture demo window (PyQt6); see 'demo --help'")
    recognize = sub.add_parser("recognize", help="recognize live gestures")
    recognize.add_argument("model")
    recognize.add_argument("--ring", required=True)
    recognize.add_argument("--observe-only", action="store_true")
    recognize.add_argument("--move-speed", type=float, default=90,
                           help="maximum tilt-driven movement in pixels per second")
    recognize.add_argument("--tilt-dead-zone", type=float, default=.12)
    recognize.add_argument("--direction-calibration", help="四向平移校准记录")
    recognize.add_argument("--move-step", type=float, default=160, help="校准平移的最大单步像素数")
    recognize.add_argument("--inference-interval", type=float, default=.05,
                           help="seconds between two live window scores (default .05); this is "
                                "the latency knob and the CPU knob at the same time")
    recognize.add_argument("--debounce", type=float, default=.05,
                           help="seconds the same label must survive before it fires (default .05)")
    args = parser.parse_args()
    try:
        if args.mode == "collect":
            print(json.dumps({"samples": collect(args.path, label=args.label, session=args.session,
                                                 ring=args.ring, duration=args.duration,
                                                 wearing=args.wearing,
                                                 prepare=args.prepare)}))
            return 0
        if args.mode == "train":
            print(json.dumps(train(args.folder, args.model, args.report,
                                   test_session=args.test_session,
                                   train_on_validation=args.train_on_validation),
                             ensure_ascii=False))
            return 0
        if args.mode == "train-tree":
            from .tree import train_tree
            result = train_tree(args.folder, args.model, args.report,
                                test_session=args.test_session,
                                train_on_validation=args.train_on_validation)
            print(json.dumps({k: result[k] for k in ("algorithm", "threshold", "approved")},
                             ensure_ascii=False))
            return 0
        if args.mode == "train-dl":
            from .dl import train_dl
            report = train_dl(args.folder, args.model, args.report,
                              test_session=args.test_session, epochs=args.epochs,
                              seed=args.seed, rate=args.rate, detrend=not args.no_detrend,
                              use_features=not args.no_features,
                              augment_training=not args.no_augment,
                              align_gravity=args.align_gravity,
                              train_on_validation=args.train_on_validation,
                              rotation_augmentation=args.rotation_augmentation,
                              gate_objective=args.gate_objective,
                              retired_as_negative=args.retired_as_negative,
                              retired_repeat=args.retired_repeat,
                              mine_negatives=args.mine_negatives,
                              mine_repeat=args.mine_repeat,
                              mine_from=args.mine_from,
                              mine_at=args.mine_at,
                              window=args.window,
                              deploy=args.deploy, threshold=args.threshold, margin=args.margin,
                              verbose=args.verbose)
            print(json.dumps({k: report[k] for k in ("deploy", "test_session", "threshold",
                                                     "precision", "recall",
                                                     "false_positives_on_negative",
                                                     "approved")}, ensure_ascii=False))
            return 0
        if args.mode == "recognize":
            if not 1 <= args.move_step <= 800:
                raise ValueError("平移步长必须在 1 到 800 像素之间")
            if not 0 < args.move_speed <= 500 or not 0 <= args.tilt_dead_zone < 1:
                raise ValueError("invalid movement calibration")
            model = Model.load(args.model)
            if not args.observe_only and not (model.approved
                                              or getattr(model, "deploy", False)):
                raise ValueError("model has not passed the offline acceptance gate; use --observe-only")
            if getattr(model, "deploy", False) and not model.approved:
                print("warning: deployment model trained on every session, so no held-out "
                      "evaluation exists and the offline gate was never applied; the known "
                      "risk is the runtime false-trigger rate", file=sys.stderr)
            recognizer = StreamRecognizer(model, inference_interval=args.inference_interval,
                                          debounce=args.debounce)
            if args.observe_only:
                for item in live_ringo_messages(args.ring):
                    if item.get("type") == "stream_waiting":
                        print("戒指推流中断，等待 Ring Studio 恢复连接。", file=sys.stderr, flush=True)
                    elif item.get("type") == "stream_resumed":
                        print("戒指推流已恢复。", flush=True)
                    event = recognizer.push(item)
                    if event:
                        print(json.dumps(event, ensure_ascii=False), flush=True)
            else:
                with VPetSession() as session:
                    movement = (CalibratedMovement(args.direction_calibration)
                                if args.direction_calibration else None)
                    controller = Controller(session, speed=args.move_speed,
                                            dead_zone=args.tilt_dead_zone,
                                            movement=movement, step=args.move_step)
                    next_ping = time.monotonic()
                    try:
                        for item in live_ringo_messages(args.ring):
                            # 戒指持续推流时，即使没有手势，也要保持桌宠连接。
                            now = time.monotonic()
                            if now >= next_ping:
                                controller.send("PING")
                                next_ping = time.monotonic() + 2
                            if item.get("type") != "imu":
                                if item.get("type") == "stream_waiting":
                                    controller.end_move()
                                    recognizer.push(item)
                                    print("戒指推流中断，等待 Ring Studio 恢复连接。", file=sys.stderr, flush=True)
                                elif item.get("type") == "stream_resumed":
                                    print("戒指推流已恢复。", flush=True)
                                if item.get("type") == "status" and not any(
                                        r.get("address") == args.ring and r.get("connected") for r in item.get("rings", [])):
                                    controller.end_move()
                                continue
                            event = recognizer.push(item)
                            if event:
                                print(json.dumps(event, ensure_ascii=False), flush=True)
                                try:
                                    controller.event(event)
                                except VPetCommandError as error:
                                    print(f"本次手势未执行，继续识别：{error}", file=sys.stderr, flush=True)
                            if controller.moving:
                                try:
                                    controller.tick(item)
                                except VPetCommandError as error:
                                    print(f"本次移动未执行，继续识别：{error}", file=sys.stderr, flush=True)
                    finally:
                        controller.end_move()
            return 0
        if args.mode == "send":
            response = send_command(args.command, dx=args.dx, dy=args.dy)
            print(json.dumps(response, ensure_ascii=False))
            return 0 if response.get("ok") is True else 1
        if args.mode == "move":
            with VPetSession() as session:
                for command, kwargs in (("MOVE_START", {}),
                                        ("MOVE_DELTA", {"dx": args.dx, "dy": args.dy}),
                                        ("MOVE_END", {})):
                    response = session.send(command, **kwargs)
                    print(json.dumps(response, ensure_ascii=False))
                    if response.get("ok") is not True:
                        return 1
            return 0
        seen = 0
        for message in ringo_messages(ring_address=args.ring):
            print(json.dumps(message, ensure_ascii=False))
            if args.status_only and message.get("type") == "status":
                break
            if message.get("type") == "imu":
                seen += 1
                if seen >= args.count:
                    break
        return 0
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError, KeyboardInterrupt) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
