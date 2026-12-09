"""Shared helpers for Phase 3 board vision (custom/vision/).

Builds on custom/calibration/common.py (env, sys.path, camera, Intrinsics, upstream loader). Commands NO motion:
the only serial access is a single read-only joint read (connect -> sync_read -> disconnect, torque untouched).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

VISION = Path(__file__).resolve().parent
sys.path.insert(0, str(VISION.parent / "calibration"))
import common  # noqa: E402  (loads .env, puts upstream + custom on sys.path)

OUT = VISION / "output"
WATCH_POSE_JSON = common.CONFIG / "watch_pose.json"          # legacy (archived toy board)
POSES_YAML = common.CONFIG / "poses.yaml"
BOARD_POSES_JSON = common.CONFIG / "board_poses.json"
BASELINE_JSON = common.CONFIG / "empty_board_baseline.json"
BASELINE_NPZ = common.CONFIG / "empty_board_baseline.npz"


def baseline_path(pose: str = "watch_pose") -> Path:
    """watch_pose keeps the default empty_board_baseline.json; other poses get empty_board_baseline_<pose>.json."""
    return BASELINE_JSON if pose in (None, "", "watch_pose") else common.CONFIG / f"empty_board_baseline_{pose}.json"


DEFAULT_SIZE = tuple(common.camera_cfg().get("runtime_resolution", (1280, 720)))


def out_dir(kind: str) -> Path:
    d = OUT / f"{kind}_{time.strftime('%Y%m%d_%H%M%S')}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def parse_size(s: str | None):
    if not s:
        return DEFAULT_SIZE
    w, h = s.lower().split("x")
    return int(w), int(h)


# --------------------------------------------------------------------------- joints
POSES_HEADER = """# Arm poses for board vision (custom/vision). Joint order: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex,
# wrist_roll (deg, LeRobot use_degrees) + gripper (%). Written by board_calibration.py --save-watch-pose and
# square_classifier.py / board_projector.py --save-pose NAME (read-only joint read). Motion between watch_pose and
# verify_pose happens ONLY in game_state_tracker.py --allow-motion after a typed MOVE confirmation (arm_motion.py).
"""
DEFAULT_MOTION = {"max_speed_dps": 30.0, "settle_s": 0.8, "tol_deg": 1.0, "return_tol_deg": 1.0,
                  "max_joint_delta_deg": 75.0}


def load_poses() -> dict:
    import yaml
    if not POSES_YAML.exists():
        return {}
    return yaml.safe_load(POSES_YAML.read_text()) or {}


def load_pose(name: str = "watch_pose", required: bool = True) -> dict | None:
    """{joints: [6], source, time} from custom/config/poses.yaml. watch_pose falls back to the legacy
    custom/config/watch_pose.json only when poses.yaml does not exist."""
    if not POSES_YAML.exists():
        if name == "watch_pose" and WATCH_POSE_JSON.exists():
            print(f"WARNING: {common.rel(POSES_YAML)} missing; using legacy {common.rel(WATCH_POSE_JSON)}", flush=True)
            return json.loads(WATCH_POSE_JSON.read_text())
    else:
        entry = load_poses().get(name) or {}
        if entry.get("joints") is not None:
            if len(entry["joints"]) != 6:
                raise SystemExit(f"{common.rel(POSES_YAML)}:{name}.joints must have 6 values")
            return entry
    if required:
        hint = ("custom/calibration/board_calibration.py --save-watch-pose" if name == "watch_pose" else
                f"custom/vision/board_projector.py --pose {name} --save-pose")
        raise SystemExit(f"no '{name}' joints in {common.rel(POSES_YAML)}: pose the arm and run {hint}")
    return None


def save_pose(name: str, q6, source: str) -> dict:
    import yaml
    doc = load_poses()
    doc.setdefault("watch_pose", {"joints": None})
    doc.setdefault("verify_pose", {"joints": None})
    doc["motion"] = {**DEFAULT_MOTION, **(doc.get("motion") or {})}
    doc[name] = {"joints": [round(float(v), 3) for v in q6], "source": source,
                 "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    POSES_YAML.write_text(POSES_HEADER + yaml.safe_dump(doc, sort_keys=False, default_flow_style=None))
    print(f"saved {name} = {doc[name]['joints']} -> {common.rel(POSES_YAML)}", flush=True)
    return doc[name]


def motion_cfg() -> dict:
    return {**DEFAULT_MOTION, **(load_poses().get("motion") or {})}


def load_watch_pose() -> dict:
    return load_pose("watch_pose")


def read_joints_readonly() -> np.ndarray:
    """One read-only follower read (same path as Phase 2C; no torque change, no motion)."""
    import board_calibration  # custom/calibration (on sys.path)
    return board_calibration.read_follower_joints()


def get_joints(no_serial: bool = False, pose: str = "watch_pose") -> tuple[np.ndarray, str]:
    """Joints read ONCE at startup (the arm is posed with torque on and the port is free); falls back to the saved
    pose in poses.yaml. Returns (q6, source)."""
    saved = load_pose(pose, required=no_serial)
    ref = None if saved is None else np.asarray(saved["joints"], float)
    if no_serial:
        return ref, f"poses.yaml:{pose}"
    try:
        q = read_joints_readonly()
    except Exception as e:  # port busy / unplugged
        if ref is None:
            raise SystemExit(f"joint read failed ({type(e).__name__}: {e}) and no saved '{pose}' in poses.yaml")
        print(f"WARNING: joint read failed ({type(e).__name__}: {e}); using poses.yaml:{pose}", flush=True)
        return ref, f"poses.yaml:{pose} (fallback)"
    if ref is not None:
        d = np.abs(q[:5] - ref[:5]).max()
        if d > 2.0:
            print(f"note: arm is {d:.1f} deg from the saved {pose} (fine if the whole board is in view)", flush=True)
    return q, "follower (read-only)"


# --------------------------------------------------------------------------- camera controls
def get_controls(dev: str, names) -> dict:
    if not shutil.which("v4l2-ctl"):
        return {}
    r = subprocess.run(["v4l2-ctl", "-d", dev, "-C", ",".join(names)], capture_output=True, text=True)
    out = {}
    for line in r.stdout.splitlines():
        m = re.match(r"\s*(\w+):\s*(-?\d+)", line)
        if m:
            out[m.group(1)] = int(m.group(2))
    return out


def _mean_grey(cap, n=5) -> float:
    vals = []
    for _ in range(n):
        ok, f = cap.read()
        if ok:
            vals.append(float(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).mean()))
    return float(np.mean(vals)) if vals else 0.0


def apply_vision_controls(cap, dev: str, locked: dict | None = None) -> dict:
    """Stable exposure / white balance for board reading.

    locked given (e.g. from the baseline) -> set exactly those values.
    Otherwise camera.yaml `vision_controls.mode`:
      auto_then_lock (default): auto exposure + auto WB for settle_s while streaming, read back the settled values,
                                lock them, then nudge the exposure so the locked brightness matches the auto one
                                (some UVC cameras do not report the auto exposure value back).
      fixed:                    use exposure_time_absolute / white_balance_temperature from camera.yaml.
    Returns the locked control dict (store it with the baseline)."""
    cfg = common.camera_cfg()
    common.set_controls(dev, cfg.get("controls", {}))
    vc = cfg.get("vision_controls", {}) or {}
    if locked:
        # backlight_compensation is a scene-dependent in-camera brightness adjustment (UVC default 1): an empty
        # board and a board full of pieces then come out at different brightness with identical exposure / gain
        common.set_controls(dev, {"auto_exposure": 1, "exposure_time_absolute": locked["exposure_time_absolute"],
                                  "gain": int(locked.get("gain", 35)),
                                  "gamma": int(locked.get("gamma", 135)),
                                  "backlight_compensation": int(locked.get("backlight_compensation", 0)),
                                  "white_balance_automatic": 0,
                                  "white_balance_temperature": locked["white_balance_temperature"]})
        _mean_grey(cap, 10)
        return dict(locked)
    if vc.get("mode", "auto_then_lock") == "fixed":
        locked = {"exposure_time_absolute": int(vc.get("exposure_time_absolute", 300)),
                  "white_balance_temperature": int(vc.get("white_balance_temperature", 4600)),
                  "gain": int(vc.get("gain", 35)), "gamma": int(vc.get("gamma", 135)),
                  "backlight_compensation": int(vc.get("backlight_compensation", 0))}
        return apply_vision_controls(cap, dev, locked)
    common.set_controls(dev, {"auto_exposure": 3, "white_balance_automatic": 1})
    t0 = time.time()
    while time.time() - t0 < float(vc.get("settle_s", 2.0)):
        cap.read()
    target = _mean_grey(cap, 8)
    got = get_controls(dev, ["exposure_time_absolute", "white_balance_temperature"])
    exp = int(got.get("exposure_time_absolute", 300))
    wb = int(got.get("white_balance_temperature", 4600))
    common.set_controls(dev, {"auto_exposure": 1, "exposure_time_absolute": exp,
                              "white_balance_automatic": 0, "white_balance_temperature": wb})
    for _ in range(5):  # match the auto brightness
        _mean_grey(cap, 6)
        cur = _mean_grey(cap, 4)
        if target <= 0 or cur <= 0 or abs(cur / target - 1) < 0.06:
            break
        exp = int(np.clip(exp * target / cur, 1, 5000))
        common.set_controls(dev, {"exposure_time_absolute": exp})
    locked = {"exposure_time_absolute": exp, "white_balance_temperature": wb, "auto_brightness": round(target, 1)}
    print(f"camera locked: exposure {exp}, white balance {wb} K (auto brightness {target:.0f})", flush=True)
    return locked


def open_vision_camera(size=DEFAULT_SIZE, locked: dict | None = None):
    cap = common.open_camera(tuple(size))
    locked = apply_vision_controls(cap, common.camera_device(), locked)
    return cap, locked


def average_frames(cap, n: int = 5, gap_s: float = 0.08) -> tuple[np.ndarray, list]:
    """Median of n fresh frames (sensor noise / MJPEG artefacts); also returns the frames."""
    frames = []
    for _ in range(n):
        f = common.grab(cap, flush=3)
        if f is not None:
            frames.append(f)
        time.sleep(gap_s)
    if not frames:
        raise SystemExit("camera returned no frames")
    return np.median(np.stack(frames), axis=0).astype(np.uint8), frames
