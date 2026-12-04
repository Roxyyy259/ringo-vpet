"""Manual VPet command and Ringo connection diagnostics."""
import argparse
import json
import time

from .bridge import COMMANDS, VPetSession, ringo_messages, send_command
from .dataset import collect, train
from .gestures import LABELS, Model, StreamRecognizer
from .control import Controller


def main() -> int:
    parser = argparse.ArgumentParser(description="Ringo to Steam VPet bridge")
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
    recording.add_argument("--duration", type=float, default=1.2)
    training = sub.add_parser("train", help="train and evaluate held-out sessions")
    training.add_argument("folder")
    training.add_argument("model")
    training.add_argument("report")
    training.add_argument("--test-session")
    recognize = sub.add_parser("recognize", help="recognize live gestures")
    recognize.add_argument("model")
    recognize.add_argument("--ring", required=True)
    recognize.add_argument("--observe-only", action="store_true")
    recognize.add_argument("--move-speed", type=float, default=90,
                           help="maximum tilt-driven movement in pixels per second")
    recognize.add_argument("--tilt-dead-zone", type=float, default=.12)
    args = parser.parse_args()
    try:
        if args.mode == "collect":
            print(json.dumps({"samples": collect(args.path, label=args.label, session=args.session,
                                                 ring=args.ring, duration=args.duration,
                                                 wearing=args.wearing)}))
            return 0
        if args.mode == "train":
            print(json.dumps(train(args.folder, args.model, args.report,
                                   test_session=args.test_session), ensure_ascii=False))
            return 0
        if args.mode == "recognize":
            if not 0 < args.move_speed <= 500 or not 0 <= args.tilt_dead_zone < 1:
                raise ValueError("invalid movement calibration")
            model = Model.load(args.model)
            if not args.observe_only and not model.approved:
                raise ValueError("model has not passed the offline acceptance gate; use --observe-only")
            recognizer = StreamRecognizer(model)
            if args.observe_only:
                for item in ringo_messages(ring_address=args.ring):
                    event = recognizer.push(item)
                    if event:
                        print(json.dumps(event, ensure_ascii=False), flush=True)
            else:
                with VPetSession() as session:
                    controller = Controller(session, speed=args.move_speed,
                                            dead_zone=args.tilt_dead_zone)
                    try:
                        for item in ringo_messages(ring_address=args.ring):
                            if item.get("type") != "imu":
                                if item.get("type") == "status" and not any(
                                        r.get("address") == args.ring and r.get("connected") for r in item.get("rings", [])):
                                    controller.end_move()
                                continue
                            event = recognizer.push(item)
                            if event:
                                print(json.dumps(event, ensure_ascii=False), flush=True)
                                controller.event(event)
                            if controller.moving:
                                controller.tick(item)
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
