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
                  "max_joint_delta_deg": 75.0,
                  "watch_droop_deg": {}}   # {joint: deg} added to the watch_pose GOAL (gravity sag under torque, <= 5)


def load_poses(path: Path | None = None) -> dict:
    import yaml
    path = Path(path) if path else POSES_YAML
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text()) or {}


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


def save_pose(name: str, q6, source: str, path: Path | None = None) -> dict:
    """Store q6 as poses.yaml:name (default custom/config/poses.yaml; written atomically)."""
    import os
    import yaml
    path = Path(path) if path else POSES_YAML
    doc = load_poses(path)
    doc.setdefault("watch_pose", {"joints": None})
    doc.setdefault("verify_pose", {"joints": None})
    doc["motion"] = {**DEFAULT_MOTION, **(doc.get("motion") or {})}
    doc[name] = {"joints": [round(float(v), 3) for v in q6], "source": source,
                 "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(POSES_HEADER + yaml.safe_dump(doc, sort_keys=False, default_flow_style=None))
    os.replace(tmp, path)
    print(f"saved {name} = {doc[name]['joints']} -> {common.rel(path)}", flush=True)
    return doc[name]


def motion_cfg() -> dict:
    return {**DEFAULT_MOTION, **(load_poses().get("motion") or {})}


# tracker settle gate after an 'occluded' / 'lighting_changed' read: >= settle_frames consecutive clean probes spanning
# >= settle_s before a move may be accepted or verify_manual / Tier 2 may fire; one reminder after settle_warn_s
VISION_DEFAULTS = {"settle_s": 0.8, "settle_frames": 5, "settle_warn_s": 10.0}


def vision_cfg() -> dict:
    """VISION_DEFAULTS overridden by the optional `vision:` block of custom/config/camera.yaml."""
    return {**VISION_DEFAULTS, **(common.camera_cfg().get("vision") or {})}


# piece geometry for the height-aware perspective model (game_state_tracker.ParallaxModel). Heights: measured on this
# set, top of the piece above the sheet incl. the +3 mm ruler offset (2026-12-09). Radii (base, top) are ESTIMATES of
# the silhouette (top = crown / head / mitre / battlements), override with board.yaml piece_radii_mm: {K: [12, 6], ...}
PIECE_HEIGHTS_MM = {"K": 58.0, "Q": 56.0, "B": 46.0, "R": 36.0, "N": 33.0, "P": 29.0}
PIECE_RADII_MM = {"K": (12.0, 6.0), "Q": (12.0, 7.0), "B": (11.0, 5.0), "R": (11.0, 8.0), "N": (11.0, 8.0),
                  "P": (10.0, 6.0)}


def piece_heights_mm(cfg: dict | None = None) -> dict:
    """{K, Q, B, R, N, P: height mm}: PIECE_HEIGHTS_MM overridden by board.yaml piece_heights_mm."""
    cfg = common.load_yaml("board.yaml") if cfg is None else cfg
    out = dict(PIECE_HEIGHTS_MM)
    for k, v in (cfg.get("piece_heights_mm") or {}).items():
        if str(k).upper() not in out:
            raise ValueError(f"board.yaml piece_heights_mm: unknown piece {k!r} (use K Q B R N P)")
        out[str(k).upper()] = float(v)
    return out


def piece_geometry(cfg: dict | None = None) -> dict:
    """{K, Q, B, R, N, P: (height_mm, base_radius_mm, top_radius_mm)} from board.yaml (heights / optional radii)."""
    cfg = common.load_yaml("board.yaml") if cfg is None else cfg
    h = piece_heights_mm(cfg)
    radii = dict(PIECE_RADII_MM)
    for k, v in (cfg.get("piece_radii_mm") or {}).items():
        radii[str(k).upper()] = (float(v[0]), float(v[1]))
    return {k: (h[k], *radii[k]) for k in h}


def load_watch_pose() -> dict:
    return load_pose("watch_pose")


def read_joints_readonly(keep_torque: bool = True) -> np.ndarray:
    """One read-only follower read (same path as Phase 2C; no motion). keep_torque=True (default): torque is left
    exactly as it was -- a held arm stays held; False disables it on the way out (only behind --release-torque)."""
    import board_calibration  # custom/calibration (on sys.path)
    return board_calibration.read_follower_joints(keep_torque=keep_torque)


def release_follower_torque():
    """Opt-in only (--release-torque): disable follower torque. The arm goes limp: support it first."""
    import board_calibration  # custom/calibration (on sys.path)
    board_calibration.release_follower_torque()


def get_joints(no_serial: bool = False, pose: str = "watch_pose", keep_torque: bool = True) -> tuple[np.ndarray, str]:
    """Joints read ONCE at startup (the arm is posed with torque on and the port is free); falls back to the saved
    pose in poses.yaml. The read never changes torque unless keep_torque=False. Returns (q6, source)."""
    saved = load_pose(pose, required=no_serial)
    ref = None if saved is None else np.asarray(saved["joints"], float)
    if no_serial:
        return ref, f"poses.yaml:{pose}"
    try:
        q = read_joints_readonly(keep_torque=keep_torque)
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
# V4L2 control name -> OpenCV property (OpenCV's V4L2 backend passes raw driver values: no range normalisation)
CV_PROP = {"auto_exposure": cv2.CAP_PROP_AUTO_EXPOSURE, "exposure_time_absolute": cv2.CAP_PROP_EXPOSURE,
           "gain": cv2.CAP_PROP_GAIN, "white_balance_automatic": cv2.CAP_PROP_AUTO_WB,
           "white_balance_temperature": cv2.CAP_PROP_WB_TEMPERATURE, "brightness": cv2.CAP_PROP_BRIGHTNESS,
           "contrast": cv2.CAP_PROP_CONTRAST, "gamma": cv2.CAP_PROP_GAMMA,
           "backlight_compensation": cv2.CAP_PROP_BACKLIGHT}
MANUAL_FLAGS = {"auto_exposure": 1, "white_balance_automatic": 0}   # V4L2 auto_exposure: 1 = manual, 3 = aperture prio
AE_MANUAL_ALT = 0.25          # the other OpenCV spelling of "manual exposure" (DirectShow-style backends)
AE_AUTO = 3
# numeric values, applied AFTER the manual flags (a UVC camera ignores / rejects manual values while auto is on)
LOCK_ORDER = ("exposure_time_absolute", "gain", "white_balance_temperature", "brightness", "contrast", "gamma",
              "backlight_compensation")
CONTROL_KEYS = tuple(MANUAL_FLAGS) + LOCK_ORDER


def get_controls(dev: str, names) -> dict:
    """v4l2-ctl readback {name: int} ({} when v4l2-ctl is missing)."""
    if not dev or not shutil.which("v4l2-ctl"):
        return {}
    r = subprocess.run(["v4l2-ctl", "-d", dev, "-C", ",".join(names)], capture_output=True, text=True)
    out = {}
    for line in r.stdout.splitlines():
        m = re.match(r"\s*(\w+):\s*(-?\d+)", line)
        if m:
            out[m.group(1)] = int(m.group(2))
    return out


def _is_manual_ae(v) -> bool:
    return v is not None and (abs(float(v) - 1) < 1e-3 or abs(float(v) - AE_MANUAL_ALT) < 1e-3)


def read_camera_controls(cap, dev: str | None, names=CONTROL_KEYS) -> dict:
    """Exact control values the camera reports: cap.get(CAP_PROP_*) (-1 = unsupported), overridden by the v4l2-ctl
    readback (exact driver integers) where available. Disagreements are printed as a note."""
    cvv = {}
    for k in names:
        try:
            v = float(cap.get(CV_PROP[k]))
        except Exception:
            continue
        if v != -1.0:
            cvv[k] = v
    v4l = get_controls(dev, names)
    out = {}
    for k in names:
        if k in v4l:
            out[k] = int(v4l[k])
        elif k in cvv:
            v = cvv[k]
            out[k] = round(v, 3) if (k == "auto_exposure" and abs(v - round(v)) > 1e-6) else int(round(v))
    diff = {k: (cvv[k], v4l[k]) for k in v4l if k in cvv and abs(cvv[k] - v4l[k]) > 0.5}
    if diff:
        print(f"note: OpenCV / v4l2-ctl readbacks differ (using v4l2-ctl): {diff}", flush=True)
    return out


def _set(cap, dev: str | None, k: str, v) -> bool:
    """One control write through the capture (cap.set); falls back to v4l2-ctl when OpenCV refuses it."""
    try:
        ok = bool(cap.set(CV_PROP[k], float(v)))
    except Exception:
        ok = False
    if not ok and dev:
        common.set_controls(dev, {k: v})
    return ok


def apply_camera_controls(cap, dev: str | None, ctrl: dict) -> None:
    """Pin the camera: camera.yaml `controls` (power line), then the MANUAL FLAGS FIRST (auto exposure off -> manual = 1,
    falling back to 0.25; auto white balance off), then the numeric values of `ctrl` in LOCK_ORDER. Keys of `ctrl` that
    are not controls (verified, problems, auto_brightness, ...) are ignored."""
    if dev:
        common.set_controls(dev, common.camera_cfg().get("controls", {}))
    _set(cap, dev, "auto_exposure", MANUAL_FLAGS["auto_exposure"])
    ae = read_camera_controls(cap, dev, ["auto_exposure"]).get("auto_exposure")
    if ae is not None and not _is_manual_ae(ae):
        try:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, AE_MANUAL_ALT)
        except Exception:
            pass
        ae = read_camera_controls(cap, dev, ["auto_exposure"]).get("auto_exposure")
        if ae is not None and not _is_manual_ae(ae) and dev:
            common.set_controls(dev, {"auto_exposure": MANUAL_FLAGS["auto_exposure"]})
    _set(cap, dev, "white_balance_automatic", MANUAL_FLAGS["white_balance_automatic"])
    for k in LOCK_ORDER:
        if ctrl.get(k) is not None:
            _set(cap, dev, k, int(round(float(ctrl[k]))))


def verify_camera_controls(got: dict, want: dict) -> tuple[list, list]:
    """(problems, unverified): manual flags must read back as manual, every requested numeric value within
    +-max(1, 1 %). Controls that could not be read back are 'unverified' (not a failure)."""
    problems, unverified = [], []
    for k, need in MANUAL_FLAGS.items():
        if k not in got:
            unverified.append(k)
        elif not (_is_manual_ae(got[k]) if k == "auto_exposure" else int(round(float(got[k]))) == need):
            problems.append(f"{k}={got[k]} (want {'manual (1 / 0.25)' if k == 'auto_exposure' else need})")
    for k in LOCK_ORDER:
        if want.get(k) is None:
            continue
        if k not in got:
            unverified.append(k)
        elif abs(float(got[k]) - float(want[k])) > max(1.0, 0.01 * abs(float(want[k]))):
            problems.append(f"{k}={got[k]} (want {want[k]})")
    return problems, unverified


def _mean_grey(cap, n=5) -> float:
    vals = []
    for _ in range(n):
        ok, f = cap.read()
        if ok:
            vals.append(float(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).mean()))
    return float(np.mean(vals)) if vals else 0.0


def _finish(cap, dev: str | None, want: dict, extra: dict | None = None) -> dict:
    """Let the values take effect, read everything back, verify, and build the record stored as camera_controls:
    the exact read-back values (requested values where a control cannot be read), plus verified / problems."""
    _mean_grey(cap, 10)
    got = read_camera_controls(cap, dev)
    problems, unverified = verify_camera_controls(got, want)
    rec = {k: want[k] for k in LOCK_ORDER if want.get(k) is not None}
    rec.update(got)
    rec.update(extra or {})
    rec.update(verified=not problems, problems=problems)
    if problems:
        print(f"WARNING camera controls not locked: {'; '.join(problems)}\n  a hand or the light can now change the "
              f"exposure: check `v4l2-ctl -d {dev} -l`, re-run, or recalibrate", flush=True)
    if unverified:
        print(f"note: no readback for {sorted(set(unverified))} (applied, not verified)", flush=True)
    return rec


def apply_vision_controls(cap, dev: str, locked: dict | None = None) -> dict:
    """Stable exposure / white balance for board reading. Returns the record to store as camera_controls.

    locked given (e.g. the baseline's camera_controls) -> re-apply exactly those values (manual flags first).
    Otherwise camera.yaml `vision_controls.mode`:
      auto_then_lock (default): auto exposure + auto WB for settle_s while streaming (on the cleared board), read back
                                the settled values, lock them in manual mode, then nudge the exposure so the locked
                                brightness matches the auto one (some UVC cameras do not report the auto exposure).
      fixed:                    the exposure_time_absolute / white_balance_temperature / gain / gamma /
                                backlight_compensation values from camera.yaml.
    Every path reads the controls back and verifies them (record['verified'], record['problems'])."""
    vc = common.camera_cfg().get("vision_controls", {}) or {}
    if locked:
        want = {k: locked[k] for k in LOCK_ORDER if locked.get(k) is not None}
        # backlight_compensation is a scene-dependent in-camera brightness adjustment (UVC default 1): an empty board
        # and a board full of pieces then come out at different brightness with identical exposure / gain
        want.setdefault("backlight_compensation", 0)
        apply_camera_controls(cap, dev, want)
        return _finish(cap, dev, want, {k: locked[k] for k in ("auto_brightness",) if k in locked})
    if vc.get("mode", "auto_then_lock") == "fixed":
        locked = {"exposure_time_absolute": int(vc.get("exposure_time_absolute", 300)),
                  "white_balance_temperature": int(vc.get("white_balance_temperature", 4600)),
                  "gain": int(vc.get("gain", 35)), "gamma": int(vc.get("gamma", 135)),
                  "backlight_compensation": int(vc.get("backlight_compensation", 0))}
        return apply_vision_controls(cap, dev, locked)
    if dev:
        common.set_controls(dev, common.camera_cfg().get("controls", {}))
    pipeline = {k: int(vc[k]) for k in ("gamma", "backlight_compensation") if vc.get(k) is not None}
    for k, v in pipeline.items():                    # non-auto image pipeline settings first: AE settles with them
        _set(cap, dev, k, v)
    _set(cap, dev, "auto_exposure", AE_AUTO)
    _set(cap, dev, "white_balance_automatic", 1)
    t0 = time.time()
    while time.time() - t0 < float(vc.get("settle_s", 2.0)):
        cap.read()
    target = _mean_grey(cap, 8)
    got = read_camera_controls(cap, dev)
    want = {k: got[k] for k in LOCK_ORDER if k in got}
    want.update(pipeline)
    want.setdefault("exposure_time_absolute", int(vc.get("exposure_time_absolute", 300)))
    want.setdefault("white_balance_temperature", int(vc.get("white_balance_temperature", 4600)))
    apply_camera_controls(cap, dev, want)
    exp = int(want["exposure_time_absolute"])
    for _ in range(5):  # match the auto brightness
        _mean_grey(cap, 6)
        cur = _mean_grey(cap, 4)
        if target <= 0 or cur <= 0 or abs(cur / target - 1) < 0.06:
            break
        exp = int(np.clip(exp * target / cur, 1, 5000))
        _set(cap, dev, "exposure_time_absolute", exp)
    want["exposure_time_absolute"] = exp
    rec = _finish(cap, dev, want, {"auto_brightness": round(target, 1)})
    print(f"camera locked (manual): exposure {rec.get('exposure_time_absolute')}, gain {rec.get('gain')}, white balance "
          f"{rec.get('white_balance_temperature')} K, brightness {rec.get('brightness')}, contrast {rec.get('contrast')} "
          f"(auto brightness {target:.0f}; readback {'OK' if rec['verified'] else 'MISMATCH'})", flush=True)
    return rec


def update_vision_controls(values: dict, path: Path | None = None) -> Path:
    """Set keys of camera.yaml's `vision_controls:` block IN PLACE (every other line, comments included, is kept;
    a missing key is appended to the block, a missing block to the file). Written atomically (temp + os.replace) and
    re-read to check the values landed. -> the path written."""
    import os
    import yaml
    path = Path(path) if path else common.CONFIG / "camera.yaml"
    lines = path.read_text().splitlines()
    start = next((i for i, ln in enumerate(lines) if re.match(r"^vision_controls:\s*(#.*)?$", ln)), None)
    if start is None:
        lines += ["vision_controls:"] + [f"  {k}: {v}" for k, v in values.items()]
    else:
        end = start + 1
        while end < len(lines) and (lines[end].startswith((" ", "\t")) or not lines[end].strip()):
            end += 1
        while end > start + 1 and not lines[end - 1].strip():          # trailing blank lines stay outside the block
            end -= 1
        todo = dict(values)
        for i in range(start + 1, end):
            m = re.match(r"^(\s+)(\w+):\s*([^#]*?)(\s*#.*)?$", lines[i])
            if m and m.group(2) in todo:
                lines[i] = f"{m.group(1)}{m.group(2)}: {todo.pop(m.group(2))}{m.group(4) or ''}"
        lines[end:end] = [f"  {k}: {v}" for k, v in todo.items()]
    text = "\n".join(lines) + "\n"
    got = (yaml.safe_load(text) or {}).get("vision_controls") or {}
    bad = {k: (v, got.get(k)) for k, v in values.items() if str(got.get(k)) != str(v)}
    if bad:
        raise ValueError(f"camera.yaml vision_controls update did not round-trip: {bad}")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)
    return path


def camera_controls_to_store(rec: dict) -> dict:
    """The part of a control record that belongs in empty_board_baseline.json:camera_controls."""
    keep = CONTROL_KEYS + ("auto_brightness", "verified", "problems", "locked_at", "photometric_check")
    return {k: rec[k] for k in keep if k in rec}


def open_vision_camera(size=DEFAULT_SIZE, locked: dict | None = None):
    """Open the wrist camera and pin exposure / white balance (re-applied on EVERY open, manual flags first).
    Returns (cap, record) - record = read-back control values + verified / problems."""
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
