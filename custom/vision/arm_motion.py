"""Tier-2 verification motion: watch_pose <-> verify_pose ONLY (custom/config/poses.yaml). Phase 3 vision helper.

SAFETY (CLAUDE.md hardware gate): this module is imported ONLY by game_state_tracker.py --allow-motion after the
operator typed MOVE at the confirmation prompt. It never moves to any other pose.

  * the bus is opened once and owned for the whole tracker session (no other process may use the follower port)
  * torque engages holding the CURRENT pose (Goal_Position := Present_Position first, as upstream shake_test /
    move_to_rest do); LeRobot configure() (PID / mode, briefly torque-off) runs only if torque was not already on
  * before every move: LIVE Present_Position must be within start_tol_deg (3) of the expected start pose, both
    endpoints inside the LeRobot calibration ranges, and the largest joint delta < max_joint_delta_deg (75)
    -> SafetyError with ZERO motion otherwise
  * min-jerk joint path at <= max_speed_dps (same profile as custom/robotics/shake_test_custom.minjerk / move; that
    module cannot be imported: it reads custom/recording/ready_pose.json at import time), gripper held
  * backlash: the last segment always approaches the target from +approach_deg on shoulder_lift / wrist_flex
    (one-directional settle -> repeatable STS3215 gear backlash)
  * a joint lagging its command by > 15 deg for 0.4 s stops the move and holds the present pose
  * Ctrl-C mid-move: the present pose is commanded as the goal (hold) and KeyboardInterrupt is re-raised; nothing
    blocks on input() here
  * settle(): wait settle_s, read back; error vs target reported (callers decide: verify_pose > tol_deg -> no read;
    watch_pose > return_tol_deg -> the watch homography is invalidated)
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
HZ = 50
START_TOL_DEG = 3.0
LAG_ABORT_DEG, LAG_ABORT_S = 15.0, 0.4
DEFAULT_APPROACH = {"shoulder_lift": 5.0, "wrist_flex": 5.0}


class SafetyError(RuntimeError):
    """A pre-move / settle check failed. Raised before any motion for pre-move checks."""


def minjerk(s):
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def plan_segment(q0, q1, speed_dps: float, min_t: float = 1.0) -> list[np.ndarray]:
    """Min-jerk joint path q0 -> q1; peak joint speed = 1.875 * delta / T <= speed_dps."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    T = max(min_t, 1.875 * np.abs(q1 - q0)[:5].max() / max(speed_dps, 1e-6))
    n = int(np.ceil(T * HZ))
    return [q0 + (q1 - q0) * minjerk(i / n) for i in range(1, n + 1)]


def plan_path(q_now, q_target, speed_dps: float, approach: dict | None = None) -> list[np.ndarray]:
    """q_now -> (q_target + approach offsets) -> q_target; gripper held at q_now's value throughout."""
    q_now, q_t = np.asarray(q_now, float), np.asarray(q_target, float).copy()
    q_t[5] = q_now[5]
    via = q_t.copy()
    for j, d in (DEFAULT_APPROACH if approach is None else approach).items():
        via[JOINTS.index(j)] += float(d)
    return plan_segment(q_now, via, speed_dps) + plan_segment(via, q_t, min(speed_dps, 10.0), min_t=0.6)


def load_joint_limits(follower_id: str | None = None) -> dict:
    """{joint: (lo, hi)} in LeRobot use_degrees units (0 = range midpoint); gripper (0, 100) %."""
    fid = follower_id or os.environ.get("SO101_FOLLOWER_ID", "follower_arm_1")
    p = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower" / f"{fid}.json"
    if not p.exists():
        raise SafetyError(f"no LeRobot calibration at {p}: cannot check joint limits")
    cal = json.loads(p.read_text())
    lim = {}
    for j in JOINTS[:5]:
        half = (cal[j]["range_max"] - cal[j]["range_min"]) / 2.0 * 360.0 / 4095.0
        lim[j] = (-half, half)
    lim["gripper"] = (0.0, 100.0)
    return lim


class LeRobotBus:
    """Thin follower adapter: read() -> q6 (deg / %), write(q6) -> Goal_Position. Owns the serial port."""

    def __init__(self):
        from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig
        port = os.environ["SO101_FOLLOWER_PORT"]
        fid = os.environ.get("SO101_FOLLOWER_ID", "follower_arm_1")
        self.robot = SOFollower(SOFollowerRobotConfig(port=port, id=fid, use_degrees=True))
        self.bus = self.robot.bus
        self.bus.connect()
        here = self.bus.sync_read("Present_Position")
        self.bus.sync_write("Goal_Position", here)              # torque (re)engages holding this exact pose
        torque = self.bus.sync_read("Torque_Enable", normalize=False)
        if all(int(v) == 1 for v in torque.values()):
            pass                                                 # already holding (posed with torque on): no drop
        else:
            self.robot.configure()                               # PID / mode; enables torque at Goal = here
        self.port = port

    def read(self) -> np.ndarray:
        p = self.bus.sync_read("Present_Position", num_retry=3)
        return np.array([float(p[j]) for j in JOINTS])

    def write(self, q6):
        self.bus.sync_write("Goal_Position", {j: float(v) for j, v in zip(JOINTS, q6)})

    def close(self, release_torque: bool):
        self.bus.disconnect(disable_torque=release_torque)


class PoseMover:
    def __init__(self, poses: dict, cfg: dict, bus=None, limits: dict | None = None, sleep=time.sleep,
                 clock=time.monotonic):
        """poses: {"watch_pose": q6, "verify_pose": q6}; cfg: poses.yaml motion block; bus: LeRobotBus or a mock
        with read() / write(q6) / close(release_torque)."""
        self.poses = {k: np.asarray(v, float) for k, v in poses.items()}
        for k in ("watch_pose", "verify_pose"):
            if k not in self.poses or self.poses[k] is None or len(self.poses[k]) != 6:
                raise SafetyError(f"poses.yaml:{k} is not set (6 joints)")
        self.cfg = dict(cfg)
        self.bus = bus
        self.limits = limits if limits is not None else load_joint_limits()
        self.sleep, self.clock = sleep, clock
        self.at = "watch_pose"
        self.log: list = []
        for name, q in self.poses.items():
            self._check_limits(q, name)

    @classmethod
    def connect(cls, poses: dict, cfg: dict) -> "PoseMover":
        return cls(poses, cfg, bus=LeRobotBus())

    # ------------------------------------------------------------------ checks
    def _check_limits(self, q, what):
        for j, v in zip(JOINTS, np.asarray(q, float)):
            lo, hi = self.limits[j]
            if not lo <= v <= hi:
                raise SafetyError(f"{what}: {j} = {v:+.1f} outside its calibrated range [{lo:+.1f}, {hi:+.1f}]")

    def check_move(self, start: str, target: str) -> np.ndarray:
        """Live pre-move checks. Returns the live joints; raises SafetyError (no motion) if any check fails."""
        if target not in ("watch_pose", "verify_pose") or start not in ("watch_pose", "verify_pose"):
            raise SafetyError(f"only watch_pose <-> verify_pose moves are allowed (asked {start} -> {target})")
        q_now = self.bus.read()
        dev = np.abs(q_now[:5] - self.poses[start][:5])
        if dev.max() > START_TOL_DEG:
            raise SafetyError(f"arm is not at {start}: {JOINTS[int(dev.argmax())]} off by {dev.max():.1f} deg "
                              f"(> {START_TOL_DEG:.0f}); not moving")
        self._check_limits(q_now, "present pose")
        self._check_limits(self.poses[target], target)
        delta = np.abs(self.poses[target][:5] - q_now[:5])
        if delta.max() >= float(self.cfg.get("max_joint_delta_deg", 75.0)):
            raise SafetyError(f"{start} -> {target}: {JOINTS[int(delta.argmax())]} would move {delta.max():.1f} deg "
                              f"(>= max_joint_delta_deg {self.cfg.get('max_joint_delta_deg', 75.0)})")
        return q_now

    # ------------------------------------------------------------------ motion
    def hold(self):
        q = self.bus.read()
        self.bus.write(q)
        return q

    def move_to(self, target: str, start: str | None = None) -> float:
        """Checked min-jerk move; returns the settle error (deg, max over the 5 arm joints)."""
        start = start or self.at
        q_now = self.check_move(start, target)
        path = plan_path(q_now, self.poses[target], float(self.cfg.get("max_speed_dps", 30.0)),
                         self.cfg.get("approach_deg"))
        self.at = f"moving:{start}->{target}"
        lag_since = None
        try:
            for q in path:
                t0 = self.clock()
                self.bus.write(q)
                pv = self.bus.read()
                err = np.abs(pv[:5] - q[:5]).max()
                if err > LAG_ABORT_DEG:
                    lag_since = lag_since or t0
                    if t0 - lag_since > LAG_ABORT_S:
                        self.bus.write(pv)
                        raise SafetyError(f"joint lag {err:.0f} deg during {start} -> {target}: holding")
                else:
                    lag_since = None
                self.sleep(max(0.0, 1.0 / HZ - (self.clock() - t0)))
        except KeyboardInterrupt:
            self.hold()
            raise
        err = self.settle(target)
        self.at = target
        self.log.append({"move": f"{start}->{target}", "settle_err_deg": round(err, 3)})
        return err

    def settle(self, target: str) -> float:
        self.sleep(float(self.cfg.get("settle_s", 0.8)))
        q = self.bus.read()
        return float(np.abs(q[:5] - self.poses[target][:5]).max())

    def close(self, release_torque: bool):
        if self.bus is not None:
            self.bus.close(release_torque)
