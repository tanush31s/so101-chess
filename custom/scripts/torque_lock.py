#!/usr/bin/env python3
"""Interactive torque lock for posing the SO-101 follower arm without sag."""
import argparse
import json
import os
import select
import sys
import termios
import time
import tty
from pathlib import Path

import scservo_sdk as scs

MOTORS = [
    (1, "shoulder_pan"),
    (2, "shoulder_lift"),
    (3, "elbow_flex"),
    (4, "wrist_flex"),
    (5, "wrist_roll"),
    (6, "gripper"),
]
ADDR_TORQUE_ENABLE = 40
ADDR_GOAL_POSITION = 42
ADDR_PRESENT_POSITION = 56
BAUDRATE = 1_000_000


def load_limits():
    repo_root = Path(__file__).resolve().parents[2]
    candidates = list((repo_root / "custom/config/motor_calibration").rglob("*.json"))
    if not candidates:
        cache_dir = Path(os.environ.get("HF_LEROBOT_CALIBRATION", Path.home() / ".cache/huggingface/lerobot/calibration"))
        candidates = list(cache_dir.rglob("*.json"))
    if not candidates:
        return {}
    data = json.loads(candidates[0].read_text())
    limits = {}
    for _, name in MOTORS:
        if name in data:
            lo = (data[name]["range_min"] - 2048) * 360.0 / 4096.0
            hi = (data[name]["range_max"] - 2048) * 360.0 / 4096.0
            limits[name] = (lo, hi)
    return limits


def ticks_to_deg(ticks: int) -> float:
    return (ticks - 2048) * 360.0 / 4096.0


def read_all_ticks(port_h, pkt_h):
    ticks = {}
    for mid, name in MOTORS:
        val, comm, err = pkt_h.read2ByteTxRx(port_h, mid, ADDR_PRESENT_POSITION)
        if comm != scs.COMM_SUCCESS or err != 0:
            raise RuntimeError(f"Failed reading {name} (ID {mid}): comm={comm}, err={err}")
        ticks[name] = val
    return ticks


def lock_torque(port_h, pkt_h):
    ticks = read_all_ticks(port_h, pkt_h)
    for mid, name in MOTORS:
        pkt_h.write2ByteTxRx(port_h, mid, ADDR_GOAL_POSITION, ticks[name])
    for mid, _ in MOTORS:
        pkt_h.write1ByteTxRx(port_h, mid, ADDR_TORQUE_ENABLE, 1)
    return ticks


def release_torque(port_h, pkt_h):
    for mid, _ in MOTORS:
        pkt_h.write1ByteTxRx(port_h, mid, ADDR_TORQUE_ENABLE, 0)


def format_status(ticks, limits):
    degs = [ticks_to_deg(ticks[name]) for _, name in MOTORS]
    warnings = []
    for _, name in MOTORS:
        d = ticks_to_deg(ticks[name])
        if name in limits:
            lo, hi = limits[name]
            margin = min(d - lo, hi - d)
            if margin < 5.0:
                warnings.append(f"{name}={d:.1f}° (limit [{lo:.1f}°, {hi:.1f}°])")
    q_str = "[" + ", ".join(f"{d:6.1f}" for d in degs) + "]"
    warn_str = ("  !! NEAR LIMIT: " + ", ".join(warnings)) if warnings else "  OK (>=5° margin)"
    return q_str + warn_str


def main():
    ap = argparse.ArgumentParser(description="Pose and torque-lock SO-101 follower arm")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--lock-now", action="store_true", help="Lock torque immediately at current position")
    group.add_argument("--release", action="store_true", help="Safely release torque after confirmation")
    ap.add_argument("--port", default=os.environ.get("SO101_FOLLOWER_PORT", "/dev/ttyACM0"))
    args = ap.parse_args()

    limits = load_limits()
    port_h = scs.PortHandler(args.port)
    pkt_h = scs.PacketHandler(0)
    if not port_h.openPort() or not port_h.setBaudRate(BAUDRATE):
        sys.exit(f"ERROR: Could not open {args.port} at {BAUDRATE} baud")

    try:
        if args.release:
            ticks = read_all_ticks(port_h, pkt_h)
            print("Current joints:", format_status(ticks, limits))
            input("Support the arm with your hand, then press Enter to release torque...")
            release_torque(port_h, pkt_h)
            print("Torque RELEASED.")
            return

        if args.lock_now:
            ticks = lock_torque(port_h, pkt_h)
            print("Torque LOCKED at:", format_status(ticks, limits))
            return

        # Interactive mode: release torque -> live joint readout -> press Enter to freeze
        input("Support the arm, then press Enter to relax torque for hand-posing...")
        release_torque(port_h, pkt_h)
        print("Torque OFF — pose the arm over the board (keep shoulder_lift around -85° to -65°).")
        print("Press [Enter] while holding the pose to LOCK torque:\n")

        fd = sys.stdin.fileno()
        old_term = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            while True:
                ticks = read_all_ticks(port_h, pkt_h)
                sys.stdout.write("\r" + format_status(ticks, limits) + "   ")
                sys.stdout.flush()
                if select.select([sys.stdin], [], [], 0.08)[0]:
                    ch = sys.stdin.read(1)
                    if ch in ("\n", "\r"):
                        ticks = lock_torque(port_h, pkt_h)
                        print("\n\nTorque LOCKED at:", format_status(ticks, limits))
                        break
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_term)
    finally:
        port_h.closePort()


if __name__ == "__main__":
    main()
