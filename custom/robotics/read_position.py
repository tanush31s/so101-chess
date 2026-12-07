"""Live view of raw encoder positions (0-4095) for both arms, read-only: no motion, no torque change.

    python calibration/read_positions.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root
import so101_config  # noqa: E402  (ports and ids from config.yaml)

from lerobot.robots.so_follower import SO101FollowerConfig, SOFollower
from lerobot.teleoperators.so_leader import SO101LeaderConfig, SOLeader

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def read_raw(bus):
    raw = bus.sync_read("Present_Position", normalize=False, num_retry=3)
    return [raw[j] for j in JOINTS]


def row(label, q):
    vals = "  ".join(f"{v:6d}" for v in q)
    return f"{label:10s} {vals}"


def main():
    follower = SOFollower(SO101FollowerConfig(port=so101_config.FOLLOWER_PORT, id=so101_config.FOLLOWER_ID))
    leader = SOLeader(SO101LeaderConfig(port=so101_config.LEADER_PORT, id=so101_config.LEADER_ID))
    follower.bus.connect()
    leader.bus.connect()

    if not follower.calibration or not follower.bus.is_calibrated:
        follower.bus.disconnect(disable_torque=False)
        leader.bus.disconnect(disable_torque=False)
        raise SystemExit("follower calibration mismatch - recalibrate before trusting these readings")
    if not leader.calibration or not leader.bus.is_calibrated:
        follower.bus.disconnect(disable_torque=False)
        leader.bus.disconnect(disable_torque=False)
        raise SystemExit("leader calibration mismatch - recalibrate before trusting these readings")

    header = "  ".join(f"{j[:6]:>6s}" for j in JOINTS)
    print(f"{'':10s} {header}")
    print(row("follower", read_raw(follower.bus)))
    print(row("leader", read_raw(leader.bus)))
    print("(Ctrl-C to stop)")

    try:
        while True:
            time.sleep(0.1)
            lines = [row("follower", read_raw(follower.bus)), row("leader", read_raw(leader.bus))]
            sys.stdout.write("\033[3A")           # cursor up 3 lines (2 rows + hint line)
            for line in lines:
                sys.stdout.write("\033[2K" + line + "\n")   # clear line, redraw
            sys.stdout.write("\033[2K(Ctrl-C to stop)\n")
            sys.stdout.flush()
    except KeyboardInterrupt:
        print()
    finally:
        follower.bus.disconnect(disable_torque=False)
        leader.bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
