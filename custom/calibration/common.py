"""Shared helpers for the Linux-adapted Phase 2 calibration scripts (custom/calibration/).

Importing this module:
  * loads custom/config/.env into os.environ (values already set in the environment win),
  * puts upstream/so101-chess and custom/ on sys.path,
so upstream modules (so101_config, chess_sim.*) can be imported afterwards without modifying upstream.

Upstream calibration modules have the same file names as ours (calibration/hand_eye.py, ...) and both
`calibration/` directories are namespace packages, so upstream modules are loaded BY FILE PATH (load_upstream).
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
UPSTREAM = REPO / "upstream" / "so101-chess"
CUSTOM = REPO / "custom"
CONFIG = CUSTOM / "config"
OUTPUT = CUSTOM / "calibration" / "output"
INTRINSICS_JSON = CONFIG / "wrist_camera_intrinsics.json"
INTRINSICS_FULL_JSON = CONFIG / "wrist_camera_intrinsics_full.json"
HAND_EYE_JSON = CONFIG / "hand_eye.json"
HAND_EYE_FULL_JSON = CONFIG / "hand_eye_full.json"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


# --------------------------------------------------------------------------- environment
def load_env(path: Path = CONFIG / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env()
for _p in (str(CUSTOM), str(UPSTREAM)):  # upstream first in the search order
    if _p not in sys.path:
        sys.path.insert(0, _p)


def load_upstream(relpath: str, name: str | None = None):
    """Import an upstream module from its file path (e.g. 'calibration/hand_eye.py') under a unique name."""
    path = UPSTREAM / relpath
    name = name or "upstream_" + relpath.replace("/", "_").removesuffix(".py")
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    saved = list(sys.path)          # upstream modules insert their own dirs at sys.path[0]: undo that so they
    try:                            # never shadow our same-named modules (hand_eye, camera_calibration, ...)
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved
    return mod


def rel(path) -> str:
    """Path relative to the repo when inside it, else absolute (for logs / JSON)."""
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def load_yaml(name: str) -> dict:
    import yaml
    p = CONFIG / name
    return yaml.safe_load(p.read_text()) if p.exists() else {}


def camera_cfg() -> dict:
    return load_yaml("camera.yaml")


def target_cfg(argv=None):
    """(inner_corners (cols, rows), square_m) from camera.yaml, overridable by --pattern=CxR / --square-mm=."""
    argv = sys.argv if argv is None else argv
    t = camera_cfg().get("target", {})
    pattern = tuple(t.get("inner_corners", (7, 7)))
    square_mm = float(t.get("square_mm", 26.0))
    for a in argv:
        if a.startswith("--pattern="):
            c, r = a.split("=", 1)[1].lower().split("x")
            pattern = (int(c), int(r))
        elif a.startswith("--square-mm="):
            square_mm = float(a.split("=", 1)[1])
    return pattern, square_mm / 1000.0


def board_object_points(pattern, square_m) -> np.ndarray:
    """Same corner order as upstream: x (cols) varies fastest."""
    obj = np.zeros((pattern[0] * pattern[1], 3), np.float64)
    obj[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_m
    return obj


def run_dir(kind: str) -> Path:
    d = OUTPUT / f"{kind}_{time.strftime('%Y%m%d_%H%M%S')}"
    d.mkdir(parents=True, exist_ok=True)
    return d


# --------------------------------------------------------------------------- camera
def camera_device() -> str:
    return os.environ.get("SO101_WRIST_CAM") or camera_cfg().get("device")


def set_controls(device: str, controls: dict) -> None:
    """Apply v4l2 controls in the given order (auto modes must be switched off before manual values)."""
    if not controls:
        return
    if not shutil.which("v4l2-ctl"):
        print("v4l2-ctl not found: camera controls not applied", flush=True)
        return
    for k, v in controls.items():
        r = subprocess.run(["v4l2-ctl", "-d", device, "-c", f"{k}={int(v)}"], capture_output=True, text=True)
        if r.returncode != 0:
            print(f"v4l2 control {k}={v} failed: {r.stderr.strip()}", flush=True)


def open_camera(resolution=None, calibration: bool = False):
    """Open the wrist camera with V4L2 + MJPG at `resolution` (default: calib_resolution)."""
    cfg = camera_cfg()
    W, H = resolution or cfg.get("calib_resolution", (1920, 1080))
    dev = camera_device()
    if not dev or not os.path.exists(dev):
        raise SystemExit(f"wrist camera not found at {dev!r} (set SO101_WRIST_CAM in custom/config/.env)")
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise SystemExit(f"could not open {dev}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*cfg.get("fourcc", "MJPG")))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    ok, frame = False, None
    for _ in range(40):
        ok, frame = cap.read()
        if ok:
            break
        time.sleep(0.1)
    if not ok:
        raise SystemExit("camera delivered no frames")
    if (frame.shape[1], frame.shape[0]) != (W, H):
        raise SystemExit(f"camera gave {frame.shape[1]}x{frame.shape[0]}, expected {W}x{H}")
    set_controls(dev, cfg.get("controls", {}))
    if calibration:
        set_controls(dev, cfg.get("calibration_controls", {}))
    return cap


def grab(cap, flush: int = 4):
    """Latest frame (drops buffered ones)."""
    for _ in range(flush):
        cap.grab()
    ok, frame = cap.read()
    return frame if ok else None


# --------------------------------------------------------------------------- intrinsics
@dataclass
class Intrinsics:
    model: str            # "fisheye" | "pinhole"
    K: np.ndarray
    D: np.ndarray
    size: tuple           # (W, H)

    def scaled(self, size) -> "Intrinsics":
        """Same lens at another resolution, assuming that mode is a full-sensor downscale (verify!)."""
        sx, sy = size[0] / self.size[0], size[1] / self.size[1]
        K = self.K.copy()
        K[0] *= sx
        K[1] *= sy
        return Intrinsics(self.model, K, self.D.copy(), tuple(size))

    def undistort_points(self, px) -> np.ndarray:
        """Pixels (N,2) -> normalised image coordinates (N,2) (x/z, y/z)."""
        p = np.asarray(px, np.float64).reshape(-1, 1, 2)
        if self.model == "fisheye":
            u = cv2.fisheye.undistortPoints(p, self.K, self.D.reshape(4, 1))
        else:
            u = cv2.undistortPointsIter(p, self.K, self.D, None, None,
                                        (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 50, 1e-9))
        return u.reshape(-1, 2)

    def project(self, P_cam) -> np.ndarray:
        """Camera-frame points (N,3) -> pixels (N,2), with distortion."""
        P = np.asarray(P_cam, np.float64).reshape(-1, 1, 3)
        z = np.zeros((3, 1))
        if self.model == "fisheye":
            out, _ = cv2.fisheye.projectPoints(P, z, z, self.K, self.D.reshape(4, 1))
        else:
            out, _ = cv2.projectPoints(P, z, z, self.K, self.D)
        return out.reshape(-1, 2)

    def undistort_image(self, img, balance: float = 0.0):
        h, w = img.shape[:2]
        if self.model == "fisheye":
            newK = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(self.K, self.D.reshape(4, 1), (w, h), np.eye(3), balance=balance)
            mx, my = cv2.fisheye.initUndistortRectifyMap(self.K, self.D.reshape(4, 1), np.eye(3), newK, (w, h), cv2.CV_16SC2)
            return cv2.remap(img, mx, my, cv2.INTER_LINEAR), newK
        newK, _ = cv2.getOptimalNewCameraMatrix(self.K, self.D, (w, h), balance)
        return cv2.undistort(img, self.K, self.D, None, newK), newK


def intrinsics_from_dict(d: dict) -> Intrinsics:
    model = d.get("model", "fisheye")
    model = "fisheye" if model.startswith("fisheye") or model.startswith("opencv_fisheye") else "pinhole"
    D = d["dist_k1k2k3k4"] if model == "fisheye" else d["dist_k1k2p1p2k3"]
    return Intrinsics(model, np.array(d["K"], float), np.array(D, float), tuple(d["image_size"]))


def load_intrinsics(size=None, path: Path = INTRINSICS_JSON) -> Intrinsics:
    if not path.exists():
        raise SystemExit(f"{path} missing: run custom/calibration/camera_calibration.py first")
    intr = intrinsics_from_dict(json.loads(path.read_text()))
    return intr if size is None or tuple(size) == intr.size else intr.scaled(size)


# --------------------------------------------------------------------------- target detection
def detect_board(gray, pattern, scale: float = 0.5, fast: bool = False):
    """Classic chessboard detector (upstream: findChessboardCornersSB segfaulted on live frames) on a downscaled
    image, refined with cornerSubPix at full resolution. Returns (N,2) float64 pixels or None."""
    small = cv2.resize(gray, None, fx=scale, fy=scale) if scale != 1 else gray
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | (cv2.CALIB_CB_FAST_CHECK if fast else 0)
    ok, c = cv2.findChessboardCorners(np.ascontiguousarray(small), pattern, flags)
    if not ok:
        return None
    c = cv2.cornerSubPix(gray, (c / scale).astype(np.float32), (11, 11), (-1, -1),
                         (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4))
    return c.reshape(-1, 2).astype(np.float64)


# --------------------------------------------------------------------------- symmetric-pattern disambiguation
def grid_orderings(pattern):
    """Index permutations of the detected corner list that map onto the same physical grid.

    A 7x7 (square) pattern has 8 symmetries (4 rotations x transpose); a non-square pattern with an even/odd mix
    still has the 180 deg ambiguity. Each entry is an index array `perm` such that corners[perm] is a candidate
    re-labelling consistent with board_object_points(pattern)."""
    cols, rows = pattern
    idx = np.arange(cols * rows).reshape(rows, cols)
    cands = []
    if cols == rows:
        for k in range(4):
            r = np.rot90(idx, k)
            cands += [r, r.T]
    elif (cols % 2) == (rows % 2):
        cands = [idx, idx[::-1, ::-1]]
    else:
        cands = [idx]
    out, seen = [], set()
    for c in cands:
        key = tuple(c.ravel())
        if key not in seen:
            seen.add(key)
            out.append(c.ravel())
    return out


def pnp_normalised(obj, und):
    """PnP on undistorted normalised coordinates. Returns (R, t, rms in normalised units)."""
    ok, rvec, tvec = cv2.solvePnP(obj, und.reshape(-1, 1, 2), np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    proj, _ = cv2.projectPoints(obj, rvec, tvec, np.eye(3), None)
    rms = float(np.sqrt(((proj.reshape(-1, 2) - und) ** 2).sum(-1).mean()))
    return cv2.Rodrigues(rvec)[0], tvec.ravel(), rms


def target_pose_candidates(obj, und, pattern):
    """All physically valid target poses for one view: one per grid symmetry whose board +z points AWAY from the
    camera (fixes the mirror ambiguity: the camera always sees the same face). Returns list of (perm, R, t, rms)."""
    res = []
    for perm in grid_orderings(pattern):
        # corners[perm[k]] is the detection that object point k corresponds to
        r = pnp_normalised(obj, und[perm])
        if r is None:
            continue
        R, t, rms = r
        if R[:, 2] @ t <= 0:     # board normal must point away from the camera
            continue
        res.append((perm, R, t, rms))
    return res


def rot_angle(R) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def resolve_orderings(Rg_list, cand_lists):
    """Pick one target-pose candidate per sample so the hand-eye rotation invariant holds:
    angle(Rg_j^T Rg_i) == angle(Rt_j Rt_i^T) for every pair (the angle of a rotation is invariant under the
    unknown conjugation by the camera mount). Greedy from sample 0, scoring against all already-resolved samples.
    Returns (chosen index per sample, per-sample (best score, runner-up score) in degrees)."""
    n = len(Rg_list)
    chosen = [0] * n
    margins = [(0.0, float("inf"))]
    for i in range(1, n):
        scores = []
        for c in cand_lists[i]:
            Rti = c[1]
            s = 0.0
            for j in range(i):
                Rtj = cand_lists[j][chosen[j]][1]
                a_g = rot_angle(Rg_list[j].T @ Rg_list[i])
                a_c = rot_angle(Rtj @ Rti.T)
                s += abs(a_g - a_c)
            scores.append(s / i)
        order = np.argsort(scores)
        chosen[i] = int(order[0])
        margins.append((float(scores[order[0]]), float(scores[order[1]]) if len(order) > 1 else float("inf")))
    return chosen, margins
