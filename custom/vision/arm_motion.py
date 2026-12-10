"""Vision arm motion: to the configured poses ONLY (custom/config/poses.yaml watch_pose / verify_pose).

SAFETY (CLAUDE.md hardware gate): this module moves the follower only after the operator typed MOVE at a confirmation
prompt -- game_state_tracker.py --allow-motion (Tier 2 + the start-up move into watch_pose) or this file's own CLI
(--goto). It never moves to any pose that is not in poses.yaml.

  move_to_watch(target='watch_pose', steps=120, dt=0.02): from ANY resting pose (no start-pose check: the arm may be
    sagging / parked) to a configured pose. Zero-write SafetyError unless the live pose and the goal are inside the
    calibrated ranges and the largest joint delta < max_joint_delta_deg. Min-jerk path with >= steps samples at dt
    (more when max_speed_dps needs it), +approach_deg backlash approach, gripper held. Optional
    poses.yaml motion.watch_droop_deg {joint: deg} is added to the watch_pose goal (gravity sag under torque); the
    settle error is measured against the pose itself.
  move_to(target, start): watch_pose <-> verify_pose (Tier 2) with the checks below.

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
  * torque: close(release_torque=False) keeps the arm holding; only an explicit --release-torque releases it

CLI (moves the arm; typed MOVE confirmation; torque held on exit unless --release-torque):
  python custom/vision/arm_motion.py --goto watch_pose [--release-torque]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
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


def plan_timed(q0, q1, speed_dps: float, n_min: int, dt: float) -> list[np.ndarray]:
    """Min-jerk q0 -> q1 sampled every dt: max(n_min, speed-limited) samples (peak speed 1.875 delta / T)."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    T = 1.875 * np.abs(q1 - q0)[:5].max() / max(speed_dps, 1e-6)
    n = max(int(n_min), int(np.ceil(T / dt)), 1)
    return [q0 + (q1 - q0) * minjerk(i / n) for i in range(1, n + 1)]


def plan_watch_path(q_now, goal, speed_dps: float, approach: dict | None, steps: int, dt: float) -> list[np.ndarray]:
    """move_to_watch path: q_now -> goal + approach (>= steps samples) -> goal (approach at <= 10 deg/s, >= 0.6 s);
    gripper held at q_now's value."""
    q_now, q_t = np.asarray(q_now, float), np.asarray(goal, float).copy()
    q_t[5] = q_now[5]
    via = q_t.copy()
    for j, d in (DEFAULT_APPROACH if approach is None else approach).items():
        via[JOINTS.index(j)] += float(d)
    return (plan_timed(q_now, via, speed_dps, steps, dt)
            + plan_timed(via, q_t, min(speed_dps, 10.0), int(np.ceil(0.6 / dt)), dt))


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
        """release_torque=False (default everywhere): the port closes, the arm keeps holding its pose."""
        self.bus.disconnect(disable_torque=bool(release_torque))


class PoseMover:
    def __init__(self, poses: dict, cfg: dict, bus=None, limits: dict | None = None, sleep=time.sleep,
                 clock=time.monotonic):
        """poses: {"watch_pose": q6, "verify_pose": q6 or None}; cfg: poses.yaml motion block; bus: LeRobotBus or a
        mock with read() / write(q6) / close(release_torque). verify_pose may be unset (no Tier-2 motion then)."""
        self.poses = {k: None if v is None else np.asarray(v, float) for k, v in poses.items()}
        if self.poses.get("watch_pose") is None or len(self.poses["watch_pose"]) != 6:
            raise SafetyError("poses.yaml:watch_pose is not set (6 joints)")
        if self.poses.get("verify_pose") is not None and len(self.poses["verify_pose"]) != 6:
            raise SafetyError("poses.yaml:verify_pose must have 6 joints")
        self.poses.setdefault("verify_pose", None)
        self.cfg = dict(cfg)
        self.bus = bus
        self.limits = limits if limits is not None else load_joint_limits()
        self.sleep, self.clock = sleep, clock
        self.at = "watch_pose"
        self.log: list = []
        for name, q in self.poses.items():
            if q is not None:
                self._check_limits(q, name)
                if name == "watch_pose":
                    self._check_limits(self.goal_for(name), "watch_pose + watch_droop_deg")

    @classmethod
    def connect(cls, poses: dict, cfg: dict) -> "PoseMover":
        return cls(poses, cfg, bus=LeRobotBus())

    # ------------------------------------------------------------------ checks
    def _check_limits(self, q, what):
        for j, v in zip(JOINTS, np.asarray(q, float)):
            lo, hi = self.limits[j]
            if not lo <= v <= hi:
                raise SafetyError(f"{what}: {j} = {v:+.1f} outside its calibrated range [{lo:+.1f}, {hi:+.1f}]")

    def goal_for(self, target: str) -> np.ndarray:
        """The commanded goal for a pose: watch_pose + motion.watch_droop_deg (gravity sag under torque), else the
        pose itself."""
        q = self.poses[target].copy()
        if target == "watch_pose":
            for j, d in (self.cfg.get("watch_droop_deg") or {}).items():
                if j not in JOINTS[:5]:
                    raise SafetyError(f"watch_droop_deg: unknown joint {j!r} (one of {JOINTS[:5]})")
                if abs(float(d)) > 5.0:
                    raise SafetyError(f"watch_droop_deg.{j} = {d} deg: more than 5 deg is not a droop correction")
                q[JOINTS.index(j)] += float(d)
        return q

    def _require(self, name: str):
        if name not in ("watch_pose", "verify_pose"):
            raise SafetyError(f"only the configured poses (watch_pose / verify_pose) are allowed (asked {name})")
        if self.poses.get(name) is None:
            raise SafetyError(f"poses.yaml:{name} is not set: no move to / from it")

    def check_move(self, start: str, target: str) -> np.ndarray:
        """Live pre-move checks. Returns the live joints; raises SafetyError (no motion) if any check fails."""
        if target not in ("watch_pose", "verify_pose") or start not in ("watch_pose", "verify_pose"):
            raise SafetyError(f"only watch_pose <-> verify_pose moves are allowed (asked {start} -> {target})")
        self._require(start)
        self._require(target)
        q_now = self.bus.read()
        dev = np.abs(q_now[:5] - self.poses[start][:5])
        if dev.max() > START_TOL_DEG:
            raise SafetyError(f"arm is not at {start}: {JOINTS[int(dev.argmax())]} off by {dev.max():.1f} deg "
                              f"(> {START_TOL_DEG:.0f}); not moving")
        self._check_limits(q_now, "present pose")
        self._check_limits(self.goal_for(target), target)
        delta = np.abs(self.goal_for(target)[:5] - q_now[:5])
        if delta.max() >= float(self.cfg.get("max_joint_delta_deg", 75.0)):
            raise SafetyError(f"{start} -> {target}: {JOINTS[int(delta.argmax())]} would move {delta.max():.1f} deg "
                              f"(>= max_joint_delta_deg {self.cfg.get('max_joint_delta_deg', 75.0)})")
        return q_now

    # ------------------------------------------------------------------ motion
    def hold(self):
        q = self.bus.read()
        self.bus.write(q)
        return q

    def _run_path(self, path, label: str, dt: float = 1.0 / HZ):
        """Stream the path to the bus every dt. A joint lagging its command by > LAG_ABORT_DEG for > LAG_ABORT_S holds
        the present pose (SafetyError); Ctrl-C holds the present pose and re-raises."""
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
                        raise SafetyError(f"joint lag {err:.0f} deg during {label}: holding")
                else:
                    lag_since = None
                self.sleep(max(0.0, dt - (self.clock() - t0)))
        except KeyboardInterrupt:
            self.hold()
            raise

    def move_to(self, target: str, start: str | None = None) -> float:
        """Checked min-jerk move; returns the settle error (deg, max over the 5 arm joints)."""
        start = start or self.at
        q_now = self.check_move(start, target)
        path = plan_path(q_now, self.goal_for(target), float(self.cfg.get("max_speed_dps", 30.0)),
                         self.cfg.get("approach_deg"))
        self.at = f"moving:{start}->{target}"
        self._run_path(path, f"{start} -> {target}")
        err = self.settle(target)
        self.at = target
        self.log.append({"move": f"{start}->{target}", "settle_err_deg": round(err, 3)})
        return err

    def plan_watch(self, target: str = "watch_pose", steps: int = 120, dt: float = 0.02, q_now=None):
        """move_to_watch's checks + path, no motion. -> (path, q_now, goal, info). SafetyError if the live pose or the
        goal is outside the calibrated ranges or the largest joint delta >= max_joint_delta_deg. No start-pose check."""
        self._require(target)
        if steps < 1 or not 0.005 <= dt <= 0.1:
            raise SafetyError(f"steps {steps} / dt {dt}: need steps >= 1 and 0.005 <= dt <= 0.1 s")
        q_now = self.bus.read() if q_now is None else np.asarray(q_now, float)
        self._check_limits(q_now, "present pose")
        goal = self.goal_for(target)
        self._check_limits(goal, f"{target} goal")
        delta = np.abs(goal[:5] - q_now[:5])
        lim = float(self.cfg.get("max_joint_delta_deg", 75.0))
        if delta.max() >= lim:
            raise SafetyError(f"present pose -> {target}: {JOINTS[int(delta.argmax())]} would move {delta.max():.1f} deg "
                              f"(>= max_joint_delta_deg {lim}); move the arm closer by hand first")
        path = plan_watch_path(q_now, goal, float(self.cfg.get("max_speed_dps", 30.0)), self.cfg.get("approach_deg"),
                               int(steps), float(dt))
        info = {"max_delta_deg": round(float(delta.max()), 2), "joint": JOINTS[int(delta.argmax())],
                "samples": len(path), "duration_s": round(len(path) * float(dt), 2),
                "droop_deg": dict(self.cfg.get("watch_droop_deg") or {}) if target == "watch_pose" else {}}
        return path, q_now, goal, info

    def move_to_watch(self, target: str = "watch_pose", steps: int = 120, dt: float = 0.02) -> float:
        """Smooth checked move from ANY resting pose into a configured pose (see the module docstring). Returns the
        settle error (deg, max over the 5 arm joints) against the pose itself (not the droop-compensated goal)."""
        path, q_now, goal, info = self.plan_watch(target, steps, dt)
        self.at = f"moving:rest->{target}"
        self._run_path(path, f"present pose -> {target}", dt)
        err = self.settle(target)
        self.at = target
        self.log.append({"move": f"rest->{target}", "settle_err_deg": round(err, 3), **info,
                         "from": np.round(q_now, 2).tolist(), "goal": np.round(goal, 2).tolist()})
        return err

    def settle(self, target: str) -> float:
        self.sleep(float(self.cfg.get("settle_s", 0.8)))
        q = self.bus.read()
        return float(np.abs(q[:5] - self.poses[target][:5]).max())

    def close(self, release_torque: bool = False):
        if self.bus is not None:
            self.bus.close(release_torque)


# --------------------------------------------------------------------------- CLI
def _load_poses(cvn) -> dict:
    out = {}
    for k in ("watch_pose", "verify_pose"):
        e = cvn.load_pose(k, required=k == "watch_pose")
        out[k] = None if e is None else np.asarray(e["joints"], float)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--goto", required=True, choices=["watch_pose", "verify_pose"],
                    help="move smoothly from the present pose to this poses.yaml pose (move_to_watch)")
    ap.add_argument("--steps", type=int, default=120, help="minimum path samples (default 120)")
    ap.add_argument("--dt", type=float, default=0.02, help="sample period in s (default 0.02)")
    ap.add_argument("--release-torque", action="store_true",
                    help="disable torque at the end (default: the arm keeps holding the pose)")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import common_vision as cvn
    mcfg = cvn.motion_cfg()
    poses = _load_poses(cvn)
    if poses[args.goto] is None:
        raise SystemExit(f"poses.yaml:{args.goto} is not set")
    q_ro = cvn.read_joints_readonly(keep_torque=True)                   # read-only: no torque change, no motion
    preview = PoseMover(poses, mcfg, bus=None)
    _, _, goal, info = preview.plan_watch(args.goto, args.steps, args.dt, q_now=q_ro)
    print(f"\n*** arm_motion.py --goto {args.goto}: this MOVES the follower arm ***")
    print(f"  port     {os.environ.get('SO101_FOLLOWER_PORT')}")
    print(f"  present  {np.round(q_ro, 2).tolist()}")
    print(f"  goal     {np.round(goal, 2).tolist()}  (droop {info['droop_deg'] or 'none'})")
    print(f"  largest move {info['max_delta_deg']} deg ({info['joint']}), ~{info['duration_s']} s, "
          f"<= {mcfg['max_speed_dps']} deg/s, gripper held")
    if input("Clear the workspace and type MOVE to move the arm (anything else = no motion): ").strip() != "MOVE":
        raise SystemExit("not confirmed: no motion")
    mover = PoseMover.connect(poses, mcfg)
    done = False
    try:
        err = mover.move_to_watch(args.goto, args.steps, args.dt)
        done = True
        print(f"at {args.goto}: settle error {err:.2f} deg (max over the 5 arm joints)", flush=True)
    finally:
        if done and args.release_torque:
            input("--release-torque: support the arm, then press Enter to disable torque ")
            mover.close(release_torque=True)
            print("torque disabled", flush=True)
        else:
            mover.close(release_torque=False)
            print("arm HOLDING its pose (torque on); port released", flush=True)


if __name__ == "__main__":
    main()
