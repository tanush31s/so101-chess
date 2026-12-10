"""Phase 2C — Board Pose Calibration (Linux-adapted, custom/config/board_poses.json).

Default (automatic, EMPTY board): the 49 inner corners of the 8x8 grid are found and ordered independently of FK
(board_projector.detect_lattice / lattice_check / label_lattice: straight rows, cross ratio 4/3, seen from above, a1
dark; FK and the camera side only vote 0 vs 180 deg). solvePnP on the 49 corners gives the sheet pose in the camera,
T_cam_board, and with the hand-eye + FK camera pose at the capture joints T_base_board, the full 6-DoF sheet pose that
BoardProjector uses ('pnp' FK model). The legacy 2D fit (dx, dy, yaw_deg, scale_rank, scale_file at z =
board_height_mm) is kept for upstream readers.
--click (or when the lattice is not found): click the 4 outer corners clockwise from bottom-left (h8, a8, a1, h1 for
Black-facing); the same session is built from those 4 points.
Soft gate: the session is always written (accepted: true). PnP rms > 5 px, a sheet height > 10 mm off board.yaml, the
legacy scale / residual checks and an orientation mismatch are printed and stored as `warnings`. --force is a no-op.

Usage:
    PYTHONPATH=upstream/so101-chess:custom python custom/calibration/board_calibration.py [--save-watch-pose] [--flip]
    PYTHONPATH=upstream/so101-chess:custom python custom/calibration/board_calibration.py --click
    PYTHONPATH=upstream/so101-chess:custom python custom/calibration/board_calibration.py --reclick custom/calibration/output/board_<timestamp>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import sim_overrides  # noqa: E402

BOARD_POSES_JSON = common.CONFIG / "board_poses.json"


def _follower_bus():
    from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig
    port = os.environ["SO101_FOLLOWER_PORT"]
    fid = os.environ.get("SO101_FOLLOWER_ID", "follower_arm_1")
    return SOFollower(SOFollowerRobotConfig(port=port, id=fid, use_degrees=True)).bus


def _close_bus(bus, keep_torque: bool):
    """Close the follower port. keep_torque=True never disables torque: LeRobot's disconnect() defaults to
    disable_torque=True, so a disconnect() without that keyword is never called; the port is closed directly."""
    try:
        bus.disconnect(disable_torque=not keep_torque)
    except TypeError:                       # an older bus without the keyword
        if not keep_torque:
            bus.disconnect()
            return
        ph = getattr(bus, "port_handler", None)
        if ph is not None and hasattr(ph, "closePort"):
            ph.closePort()
        else:
            print("WARNING: could not close the follower port without disabling torque; it stays open until exit",
                  flush=True)


def read_follower_joints(keep_torque: bool = True) -> np.ndarray:
    """Read current 6-DOF follower joint positions (deg / %). Read-only: torque is neither enabled nor disabled --
    a held arm stays held (keep_torque=True, default). keep_torque=False disables torque on the way out
    (--release-torque)."""
    bus = _follower_bus()
    bus.connect(handshake=False)
    try:
        obs = bus.sync_read("Present_Position")
        return np.array([float(obs[j]) for j in common.JOINTS], dtype=np.float64)
    finally:
        _close_bus(bus, keep_torque)


def release_follower_torque():
    """Opt-in (--release-torque): disable torque on every follower motor. The arm goes limp and sags: support it."""
    bus = _follower_bus()
    bus.connect(handshake=False)
    try:
        bus.disable_torque()
    finally:
        _close_bus(bus, keep_torque=True)


def board_centre_xy(scene, square_m: float) -> np.ndarray:
    """Grid centre (rotation / scale pivot) for a nominal square S: board_gap + 4 S along X, upstream Y.
    Identical to upstream cfg.board_centre for S = C.SQUARE (28 mm); for the 30 mm sheet it keeps
    scale_rank / scale_file ~ 1.0 (no double scaling)."""
    return np.array([float(scene.cfg.board_gap) + 4.0 * square_m, float(scene.cfg.board_centre[1])])


def joint_limit_warnings(q6, margin_deg: float = 5.0) -> list[str]:
    """Joints within margin_deg of the LeRobot calibration range (use_degrees: 0 deg = range midpoint)."""
    cal_p = (Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower"
             / f"{os.environ.get('SO101_FOLLOWER_ID', 'follower_arm_1')}.json")
    if not cal_p.exists():
        return [f"no LeRobot calibration at {cal_p}"]
    cal = json.loads(cal_p.read_text())
    out = []
    for j, q in zip(common.JOINTS[:5], np.asarray(q6, float)[:5]):
        c = cal.get(j)
        if not c:
            continue
        half = (c["range_max"] - c["range_min"]) / 2.0 * 360.0 / 4096.0
        if half - abs(q) < margin_deg:
            out.append(f"{j} = {q:+.1f} deg is within {margin_deg:.0f} deg of its limit (+/-{half:.1f} deg)")
    return out


def cam_pose_world_exact(q6: np.ndarray):
    """Compute exact OpenCV camera-to-world (R_cw, t_cw) directly from hand_eye.json + gripper FK."""
    he_data = json.loads(common.HAND_EYE_JSON.read_text())
    R_cg = np.array(he_data["R_cam2gripper_opencv"], dtype=np.float64)
    t_cg = np.array(he_data["t_cam2gripper_m"], dtype=np.float64)
    off_dict = he_data.get("joint_zero_offsets_deg", {})
    off5 = np.array([float(off_dict.get(j, 0.0)) for j in common.JOINTS[:5]], dtype=np.float64)

    qa = np.asarray(q6, dtype=np.float64).copy()
    qa[:5] += off5

    scene = sim_overrides.solve_scene()
    he_up = common.load_upstream("calibration/hand_eye.py")
    Rg, tg = he_up.gripper_pose(scene, qa)
    R_cw = Rg @ R_cg
    t_cw = Rg @ t_cg + tg
    return R_cw, t_cw


HEADER_BG = (20, 20, 20)
SCALE_TOL = 0.03          # accept scale_rank / scale_file in 1 +/- SCALE_TOL (30.0 +/- 0.9 mm)
RMS_PX_MAX = 8.0


def _header_px(h: int) -> int:
    """Header strip height: 70 px at 720p, proportional for other frame heights (readable when the window scales)."""
    return int(round(70 * max(1.0, h / 720.0)))


def _canvas_to_frame(x: int, y: int, hdr: int, w: int, h: int):
    """Canvas (header + frame) click -> frame pixel; None for clicks in the header strip."""
    y = y - hdr
    if y < 0:
        return None
    return int(min(max(x, 0), w - 1)), int(min(max(y, 0), h - 1))


def _click_canvas(frame_bgr: np.ndarray, pts, labels, hdr: int) -> np.ndarray:
    """Header strip ABOVE the frame (prompt + key hints); the frame itself is untouched except the clicked markers."""
    h = frame_bgr.shape[0]
    vis = frame_bgr.copy()
    for i, (px, py) in enumerate(pts):
        cv2.circle(vis, (int(px), int(py)), 8, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.putText(vis, labels[i], (int(px) + 12, int(py) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
    if len(pts) >= 2:
        cv2.polylines(vis, [np.array(pts, np.int32)], len(pts) == 4, (0, 220, 0), 2, cv2.LINE_AA)
    canvas = cv2.copyMakeBorder(vis, hdr, 0, 0, 0, cv2.BORDER_CONSTANT, value=HEADER_BG)
    fs = max(1.0, h / 720.0)
    prompt = (f"Click {labels[len(pts)]}" if len(pts) < 4 else
              "All 4 corners clicked: ENTER/SPACE to solve, 'r' to reset")
    cv2.putText(canvas, prompt, (12, int(30 * fs)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * fs, (0, 255, 255), max(1, int(2 * fs)),
                cv2.LINE_AA)
    cv2.putText(canvas, "clockwise from bottom-left   r reset   Enter/Space solve   q quit",
                (12, int(58 * fs)), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * fs, (200, 200, 200), 1, cv2.LINE_AA)
    return canvas


def click_four_corners(frame_bgr: np.ndarray, orientation: str) -> np.ndarray:
    """Click the 4 outer corners of the 8x8 grid clockwise starting from bottom-left in the image. Instructions live in
    a header strip above the frame, so no board pixel (e.g. the far corners a1 / h1 near the top) is ever covered."""
    labels = (
        ["1: bottom-left (h8)", "2: bottom-right (a8)", "3: top-right (a1)", "4: top-left (h1)"]
        if orientation == "black"
        else ["1: bottom-left (a1)", "2: bottom-right (h1)", "3: top-right (h8)", "4: top-left (a8)"]
    )
    h, w = frame_bgr.shape[:2]
    hdr = _header_px(h)
    pts: list[tuple[int, int]] = []
    win = "Phase 2C: Click 4 Outer Corners Clockwise from Bottom-Left (r=reset, Enter=solve, q=quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            p = _canvas_to_frame(x, y, hdr, w, h)
            if p is not None:
                pts.append(p)

    cv2.setMouseCallback(win, on_mouse)
    while True:
        cv2.imshow(win, _click_canvas(frame_bgr, pts, labels, hdr))
        key = cv2.waitKey(30) & 0xFF
        if key in (13, 32) and len(pts) == 4:
            break
        elif key == ord("r"):
            pts.clear()
        elif key in (27, ord("q")):
            cv2.destroyAllWindows()
            raise SystemExit("Aborted by user.")
    cv2.destroyAllWindows()
    return np.array(pts, dtype=np.float64)


def fit_acceptance(fit: dict, square_m: float, scale_tol: float = SCALE_TOL, rms_px_max: float = RMS_PX_MAX) -> list:
    """Phase 2C acceptance: scales within 1 +/- scale_tol and corner residual < rms_px_max. -> list of problems."""
    problems = []
    for k in ("scale_rank", "scale_file"):
        if not 1.0 - scale_tol <= fit[k] <= 1.0 + scale_tol:
            problems.append(f"{k} = {fit[k]:.4f} outside {1 - scale_tol:.2f}..{1 + scale_tol:.2f} (square "
                            f"{fit[k] * square_m * 1000:.2f} mm vs {square_m * 1000:.1f} +/- "
                            f"{scale_tol * square_m * 1000:.1f} mm): wrong clicks, print scale, board.yaml "
                            f"square_size_mm or board_height_mm")
    if fit["rms_px"] >= rms_px_max:
        problems.append(f"corner residual {fit['rms_px']:.2f} px >= {rms_px_max:.1f} px")
    return problems


def fit_board_from_four_corners(clicked_px: np.ndarray, intr: common.Intrinsics,
                                R_cw: np.ndarray, t_cw: np.ndarray,
                                square_m: float, board_z_m: float, orientation: str, scene) -> dict:
    """Intersect camera rays with z = board_z_m and fit exact (dx, dy, yaw_deg, scale_rank, scale_file)."""
    und = intr.undistort_points(clicked_px)
    rays_c = np.column_stack([und, np.ones(4)])
    rays_w = rays_c @ R_cw.T
    if np.any(rays_w[:, 2] >= -0.05):
        raise RuntimeError(f"Camera is not looking downward at the table (ray_z={rays_w[:, 2].round(3).tolist()}).")
    scale_t = (board_z_m - t_cw[2]) / rays_w[:, 2]
    pts_w = t_cw + rays_w * scale_t[:, None]  # [h8, a8, a1, h1] in world frame

    # Edge vectors in world XY:
    # From rank 8 (pts_w[0], pts_w[1]) -> rank 1 (pts_w[3], pts_w[2]) is the +rank direction (~+X)
    # From file a (pts_w[1], pts_w[2]) -> file h (pts_w[0], pts_w[3]) is the +file direction (~+Y)
    v_rank = 0.5 * ((pts_w[3, :2] - pts_w[0, :2]) + (pts_w[2, :2] - pts_w[1, :2]))
    v_file = 0.5 * ((pts_w[0, :2] - pts_w[1, :2]) + (pts_w[3, :2] - pts_w[2, :2]))

    span_rank_m = float(np.linalg.norm(v_rank))
    span_file_m = float(np.linalg.norm(v_file))
    nominal_span_m = 8.0 * square_m
    scale_rank = span_rank_m / nominal_span_m
    scale_file = span_file_m / nominal_span_m

    yaw_rad = float(np.arctan2(v_rank[1], v_rank[0]))
    R2 = np.array([[np.cos(yaw_rad), -np.sin(yaw_rad)], [np.sin(yaw_rad), np.cos(yaw_rad)]])

    bc = board_centre_xy(scene, square_m)
    centre_xy = pts_w[:, :2].mean(axis=0)
    dxy = centre_xy - bc

    # Evaluate residual at the 4 corners using Projector's exact formula
    gap = scene.cfg.board_gap
    outer_grid = [(7.5, 8.5), (-0.5, 8.5), (-0.5, 0.5), (7.5, 0.5)] if orientation == "black" else [
        (-0.5, 0.5), (7.5, 0.5), (7.5, 8.5), (-0.5, 8.5)
    ]
    pred_w3 = []
    for f, r in outer_grid:
        if orientation == "white":
            nom = np.array([gap + (r - 0.5) * square_m, (3.5 - f) * square_m])
        else:
            nom = np.array([gap + (8.5 - r) * square_m, (f - 3.5) * square_m])
        xy = R2 @ ((nom - bc) * np.array([scale_rank, scale_file])) + bc + dxy
        pred_w3.append([xy[0], xy[1], board_z_m])
    pred_w3 = np.array(pred_w3, dtype=np.float64)

    err_mm = float(np.sqrt(((pts_w[:, :2] - pred_w3[:, :2]) ** 2).sum(axis=1).mean()) * 1000.0)
    uv_proj = intr.project((pred_w3 - t_cw) @ R_cw)
    rms_px = float(np.sqrt(((uv_proj - clicked_px) ** 2).sum(axis=1).mean()))

    return {
        "dx": float(dxy[0]),
        "dy": float(dxy[1]),
        "yaw_deg": float(np.degrees(yaw_rad)),
        "scale_rank": float(scale_rank),
        "scale_file": float(scale_file),
        "sq_rank_mm": float(span_rank_m / 8.0 * 1000.0),
        "sq_file_mm": float(span_file_m / 8.0 * 1000.0),
        "rms_mm": err_mm,
        "rms_px": rms_px,
        "pts_w": pts_w,
    }


PNP_RMS_WARN_PX = 5.0     # soft gate: a PnP reprojection rms above this is stored as a warning (never blocks)
Z_WARN_MM = 10.0          # PnP sheet height vs board.yaml board_height_mm
TILT_WARN_DEG = 5.0       # PnP sheet normal vs the base z axis


def _vision_import(name: str):
    """Import a custom/vision module (board_projector / common_vision) from this calibration script."""
    vdir = str(Path(__file__).resolve().parents[1] / "vision")
    if vdir not in sys.path:
        sys.path.insert(0, vdir)
    import importlib
    return importlib.import_module(name)


def legacy_nom(fr, square_m: float, orientation: str, gap: float) -> np.ndarray:
    """Upstream nominal board XY (targets.Projector.board_xyz) of board coordinates fr (N, 2) = (f, r)."""
    fr = np.asarray(fr, float).reshape(-1, 2)
    f, r = fr[:, 0], fr[:, 1]
    if orientation == "white":
        return np.column_stack([gap + (r - 0.5) * square_m, (3.5 - f) * square_m])
    return np.column_stack([gap + (8.5 - r) * square_m, (f - 3.5) * square_m])


def ray_plane_points(px, intr: common.Intrinsics, R_cw: np.ndarray, t_cw: np.ndarray, z_m: float) -> np.ndarray:
    """World points where the camera rays through pixels px meet the plane z = z_m."""
    und = intr.undistort_points(np.asarray(px, float).reshape(-1, 2))
    rays_w = np.column_stack([und, np.ones(len(und))]) @ R_cw.T
    if np.any(rays_w[:, 2] >= -0.05):
        raise RuntimeError(f"Camera is not looking downward at the table (ray_z={rays_w[:, 2].round(3).tolist()}).")
    s = (z_m - t_cw[2]) / rays_w[:, 2]
    return t_cw + rays_w * s[:, None]


def fit_board_from_corners(px, fr, intr: common.Intrinsics, R_cw: np.ndarray, t_cw: np.ndarray,
                           square_m: float, board_z_m: float, orientation: str, scene) -> dict:
    """fit_board_from_four_corners for any N >= 3 sheet points of known board coordinates fr (e.g. the 49 lattice
    corners): the rays meet z = board_z_m, and the legacy 2D model xy = R(yaw) diag(scale_rank, scale_file)
    (nom - bc) + bc + d is fitted by least squares (the rotation-times-diagonal closest to the free affine)."""
    px = np.asarray(px, float).reshape(-1, 2)
    fr = np.asarray(fr, float).reshape(-1, 2)
    if len(px) < 3:
        raise ValueError(f"need >= 3 points ({len(px)})")
    pts_w = ray_plane_points(px, intr, R_cw, t_cw, board_z_m)
    bc = board_centre_xy(scene, square_m)
    X = legacy_nom(fr, square_m, orientation, float(scene.cfg.board_gap)) - bc
    Y = pts_w[:, :2]
    sol, *_ = np.linalg.lstsq(np.column_stack([X, np.ones(len(X))]), Y, rcond=None)
    A = sol[:2].T
    th0 = np.arctan2(A[1, 0], A[0, 0])                 # rank axis direction
    th1 = np.arctan2(-A[0, 1], A[1, 1])                # file axis direction, turned back by 90 deg
    yaw = float(np.arctan2(np.sin(th0) + np.sin(th1), np.cos(th0) + np.cos(th1)))
    R2 = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    s_rank, s_file = float(A[:, 0] @ R2[:, 0]), float(A[:, 1] @ R2[:, 1])
    A2 = R2 @ np.diag([s_rank, s_file])
    c = (Y - X @ A2.T).mean(0)
    pred = X @ A2.T + c
    pred_w3 = np.column_stack([pred, np.full(len(pred), board_z_m)])
    rms_mm = float(np.sqrt(((Y - pred) ** 2).sum(1).mean()) * 1000.0)
    uv = intr.project((pred_w3 - t_cw) @ R_cw)
    rms_px = float(np.sqrt(((uv - px) ** 2).sum(1).mean()))
    dxy = c - bc
    return {"dx": float(dxy[0]), "dy": float(dxy[1]), "yaw_deg": float(np.degrees(yaw)),
            "scale_rank": s_rank, "scale_file": s_file,
            "sq_rank_mm": s_rank * square_m * 1000.0, "sq_file_mm": s_file * square_m * 1000.0,
            "rms_mm": rms_mm, "rms_px": rms_px, "pts_w": pts_w, "n": int(len(px))}


def legacy_session_fields(fit: dict, square_m: float, board_z_m: float, orientation: str) -> dict:
    """The upstream-compatible 2D fields of a board_poses.json session (dx, dy, yaw, scales, drop / spare XY)."""
    import chess_sim.config as C
    centre_w = fit["pts_w"].mean(axis=0) if fit.get("centre_w") is None else np.asarray(fit["centre_w"], float)
    half_file = 0.5 * fit["scale_file"] * 8 * square_m
    return {
        "dx": round(fit["dx"], 6),
        "dy": round(fit["dy"], 6),
        "yaw_deg": round(fit["yaw_deg"], 4),
        "scale_rank": round(fit["scale_rank"], 5),
        "scale_file": round(fit["scale_file"], 5),
        "nominal_square_mm": round(square_m * 1000.0, 3),
        "scale_rank_c28": round(fit["scale_rank"] * square_m / C.SQUARE, 5),
        "scale_file_c28": round(fit["scale_file"] * square_m / C.SQUARE, 5),
        "rms_mm": round(fit["rms_mm"], 3),
        "rms_px": round(fit["rms_px"], 3),
        "board_height_mm": round(board_z_m * 1000.0, 2),
        "square_size_mm": round(0.5 * (fit["sq_rank_mm"] + fit["sq_file_mm"]), 2),
        "square_rank_mm": round(fit["sq_rank_mm"], 2),
        "square_file_mm": round(fit["sq_file_mm"], 2),
        "orientation": orientation,
        "board_centre_world": np.round(centre_w, 5).tolist(),
        "drop_xy": [round(float(centre_w[0]), 4), round(float(centre_w[1] - half_file - 0.045), 4)],
        "spare_xy": [round(float(centre_w[0] - 0.02), 4), round(float(centre_w[1] - half_file - 0.085), 4)],
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def board_session(px, fr, q6, intr: common.Intrinsics, square_m: float, board_z_m: float, scene,
                  orientation_cfg: str = "black", R_cw=None, t_cw=None, method: str = "lattice_7x7_pnp") -> dict:
    """A board_poses.json session from sheet points px of known board coordinates fr (the 49 labelled lattice corners,
    or 4 clicked outer corners): the full 6-DoF sheet pose T_base_board = T_base_cam(q6) . T_cam_board (solvePnP),
    which BoardProjector uses (FK model 'pnp'), plus the legacy 2D fit (rays at board.yaml board_height_mm) for
    upstream readers. Soft gate: nothing here refuses a session; PnP rms > 5 px, a sheet height > 10 mm off
    board.yaml, a tilt > 5 deg, the legacy scale / residual checks (fit_acceptance) and an orientation that disagrees
    with board.yaml are stored as `warnings` and the session is `accepted: true`."""
    bp = _vision_import("board_projector")
    px = np.asarray(px, float).reshape(-1, 2)
    fr = np.asarray(fr, float).reshape(-1, 2)
    if R_cw is None or t_cw is None:
        R_cw, t_cw = cam_pose_world_exact(np.asarray(q6, float))
    S_mm = square_m * 1000.0
    pnp = bp.pnp_from_points(px, fr, intr, S_mm)
    T_cb = pnp["T_cam_board"]
    T_bb = bp.T_base_cam(R_cw, t_cw) @ T_cb

    def world(f, r):
        return T_bb[:3, :3] @ bp.board_frame_xyz(f, r, 0.0, S_mm) + T_bb[:3, 3]
    centre = world(3.5, 4.5)
    tilt = float(np.degrees(np.arccos(np.clip(T_bb[2, 2], -1.0, 1.0))))
    # which end of the board faces the robot base (legacy convention: black = rank 8 nearest the base)
    orientation = "black" if np.linalg.norm(world(3.5, 8)[:2]) < np.linalg.norm(world(3.5, 1)[:2]) else "white"
    fit = fit_board_from_corners(px, fr, intr, R_cw, t_cw, square_m, board_z_m, orientation, scene)
    problems = fit_acceptance(fit, square_m)
    warnings = []
    if pnp["rms_px"] > PNP_RMS_WARN_PX:
        warnings.append(f"PnP reprojection rms {pnp['rms_px']:.2f} px > {PNP_RMS_WARN_PX:.0f} px (max "
                        f"{pnp['max_px']:.1f} px): check the corner labels / intrinsics")
    if abs(centre[2] * 1000.0 - board_z_m * 1000.0) > Z_WARN_MM:
        warnings.append(f"PnP puts the sheet at z = {centre[2] * 1000:.1f} mm but board.yaml board_height_mm = "
                        f"{board_z_m * 1000:.1f} mm (hand-eye / FK height error; the PnP pose is used)")
    if tilt > TILT_WARN_DEG:
        warnings.append(f"PnP sheet tilted {tilt:.1f} deg from the base plane (sheet not flat, or hand-eye / FK error)")
    if orientation != str(orientation_cfg).lower():
        warnings.append(f"board.yaml orientation is '{orientation_cfg}' but rank {'8' if orientation == 'black' else '1'}"
                        f" is nearest the robot: the session uses '{orientation}'")
    warnings += [f"legacy 2D fit: {p}" for p in problems]
    fit["centre_w"] = centre
    s = legacy_session_fields(fit, square_m, board_z_m, orientation)
    s.update({
        "fk_model": "pnp",
        "T_base_board": np.round(T_bb, 9).tolist(),
        "T_cam_board": np.round(T_cb, 9).tolist(),
        "pnp_rms_px": round(pnp["rms_px"], 3),
        "pnp_max_px": round(pnp["max_px"], 3),
        "pnp_board_z_mm": round(float(centre[2] * 1000.0), 2),
        "tilt_deg": round(tilt, 3),
        "capture_joints": np.round(np.asarray(q6, float), 4).tolist(),
        "accepted": True,
        "acceptance": {"scale_tol": SCALE_TOL, "rms_px_max": RMS_PX_MAX, "pnp_rms_warn_px": PNP_RMS_WARN_PX,
                       "problems": problems, "gate": "soft (warnings only)"},
        "warnings": warnings,
        "n": int(len(px)),
        "n_used": int(pnp["n"]),
        "method": method,
        "source": f"Phase 2C ({method}: {len(px)} points, PnP rms {pnp['rms_px']:.2f} px, "
                  f"{time.strftime('%Y-%m-%d %H:%M:%S')})",
    })
    if len(px) == 49:
        s["lattice_px"] = np.round(px, 2).tolist()
    return s


def board_session_from_pnp(px49, q6, intr: common.Intrinsics, square_m: float, board_z_m: float, scene,
                           orientation_cfg: str = "black", R_cw=None, t_cw=None) -> dict:
    """board_session() from the 49 labelled inner corners (board_projector.inner_corners_fr order)."""
    bp = _vision_import("board_projector")
    return board_session(px49, bp.inner_corners_fr(), q6, intr, square_m, board_z_m, scene, orientation_cfg,
                         R_cw, t_cw, method="lattice_7x7_pnp")


def outer_corner_fr(orientation: str) -> np.ndarray:
    """Board coordinates of the 4 outer grid corners in the click order (BoardProjector.outer_corner_fr)."""
    if orientation == "black":   # h8, a8, a1, h1
        return np.array([(7.5, 8.5), (-0.5, 8.5), (-0.5, 0.5), (7.5, 0.5)], float)
    return np.array([(-0.5, 0.5), (7.5, 0.5), (7.5, 8.5), (-0.5, 8.5)], float)   # a1, h1, h8, a8


def board_poses_doc(session: dict) -> dict:
    return {"sessions": {"0": session}, "episodes": {"0": 0}}


def write_board_poses(doc: dict, path=None) -> Path:
    """Atomic write (temp file + os.replace) of board_poses.json (default custom/config/board_poses.json)."""
    path = Path(path or BOARD_POSES_JSON)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2))
    os.replace(tmp, path)
    return path


def auto_lattice(frame_bgr: np.ndarray, intr: common.Intrinsics, q6, orientation: str, square_m: float,
                 flip: bool = False) -> dict:
    """FK-independent 7x7 lattice of an empty board (board_projector.detect_lattice / lattice_check / label_lattice).
    The current board_poses.json, when present, only votes 0 vs 180 deg by direction. -> label_lattice() dict."""
    bp = _vision_import("board_projector")
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    c = bp.detect_lattice(gray)
    if c is None:
        return {"ok": False, "reason": "7x7 inner corners not detected (board not empty / not fully in view?)"}
    good, metrics = bp.lattice_check(c, intr)
    if not good:
        return {"ok": False, "reason": f"not a regular 7x7 lattice ({metrics['why']})"}
    prior = None
    if BOARD_POSES_JSON.exists():
        try:
            size = (frame_bgr.shape[1], frame_bgr.shape[0])
            prior = bp.BoardProjector(q6=q6, size=size, intr=intr, verbose=False).fk_board_to_px(bp.inner_corners_fr())
        except (Exception, SystemExit) as e:   # noqa: BLE001 -- the prior is optional
            print(f"note: no FK direction prior ({e})", flush=True)
    lab = bp.label_lattice(c, intr, gray, prior_uv=prior, flip=flip, side=orientation, square_mm=square_m * 1000.0)
    lab.setdefault("info", {})["lattice_check"] = metrics
    return lab


def draw_overlay(frame_bgr: np.ndarray, intr: common.Intrinsics, R_cw: np.ndarray, t_cw: np.ndarray,
                 fit: dict, scene, square_m: float, board_z_m: float, orientation: str) -> np.ndarray:
    """Project all 64 square centers (a1..h8) and 9x9 grid lines onto the image."""
    vis = frame_bgr.copy()
    gap = scene.cfg.board_gap
    bc = board_centre_xy(scene, square_m)
    a = np.radians(fit["yaw_deg"])
    R2 = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    dxy = np.array([fit["dx"], fit["dy"]])
    scale = np.array([fit["scale_rank"], fit["scale_file"]])

    def board_to_w(f, r):
        if orientation == "white":
            nom = np.array([gap + (r - 0.5) * square_m, (3.5 - f) * square_m])
        else:
            nom = np.array([gap + (8.5 - r) * square_m, (f - 3.5) * square_m])
        xy = R2 @ ((nom - bc) * scale) + bc + dxy
        return np.array([xy[0], xy[1], board_z_m])

    for i in range(9):
        p_file = np.array([board_to_w(i - 0.5, 0.5), board_to_w(i - 0.5, 8.5)])
        p_rank = np.array([board_to_w(-0.5, i + 0.5), board_to_w(7.5, i + 0.5)])
        cv2.polylines(vis, [intr.project((p_file - t_cw) @ R_cw).astype(np.int32)], False, (0, 220, 0), 2, cv2.LINE_AA)
        cv2.polylines(vis, [intr.project((p_rank - t_cw) @ R_cw).astype(np.int32)], False, (0, 220, 0), 2, cv2.LINE_AA)

    for r in range(1, 9):
        for f, file_ch in enumerate("abcdefgh"):
            pw = board_to_w(f, r)
            uv = intr.project((pw[None, :] - t_cw) @ R_cw)[0]
            u, v = int(round(uv[0])), int(round(uv[1]))
            cv2.circle(vis, (u, v), 5, (0, 255, 0), -1, cv2.LINE_AA)
            if f in (0, 7) or r in (1, 8):
                cv2.putText(vis, f"{file_ch}{r}", (u - 14, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)

    cv2.putText(vis, f"dx={fit['dx']*1000:+.1f}mm dy={fit['dy']*1000:+.1f}mm yaw={fit['yaw_deg']:+.2f}deg | "
                f"sq={fit['sq_rank_mm']:.1f}x{fit['sq_file_mm']:.1f}mm | fit={fit['rms_mm']:.2f}mm ({fit['rms_px']:.2f}px)",
                (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (0, 255, 0), 2)
    return vis


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--click", action="store_true",
                    help="click the 4 outer corners instead of the automatic 7x7 lattice (also the fallback when the "
                         "lattice is not found)")
    ap.add_argument("--flip", action="store_true",
                    help="automatic mode: take the other 0/180 deg labelling (when the overlay shows a1 at the wrong end)")
    ap.add_argument("--reclick", default=None,
                    help="re-fit from the saved board_raw.jpg + capture.json in this run dir (no camera / arm access)")
    ap.add_argument("--save-watch-pose", action="store_true",
                    help="store the capture joints as custom/config/poses.yaml:watch_pose")
    ap.add_argument("--force", action="store_true",
                    help="no-op, kept for old command lines: the fit is always written and problems are stored as "
                         "warnings (soft gate)")
    ap.add_argument("--release-torque", action="store_true",
                    help="disable follower torque when done (default: torque is never touched; a held arm stays held)")
    args = ap.parse_args()
    try:
        _main(args)
    finally:
        if args.release_torque and not args.reclick:
            input("--release-torque: support the arm, then press Enter to disable follower torque ")
            release_follower_torque()
            print("follower torque disabled", flush=True)


def _main(args):
    bcfg = common.load_yaml("board.yaml")
    # NOMINAL square = board.yaml square_size_mm (30.0 mm printed sheet). board_poses.json stores it as
    # nominal_square_mm so scale_rank / scale_file (~1.0 on a 100 % print) are relative to it; legacy sessions without
    # the field are relative to upstream C.SQUARE (28 mm). *_c28 fields give the upstream-relative scales.
    import chess_sim.config as C
    square_m = float(bcfg.get("square_size_mm", C.SQUARE * 1000.0)) / 1000.0
    print(f"nominal square {square_m * 1000:.2f} mm (board.yaml)", flush=True)
    board_z_m = float(bcfg.get("board_height_mm", 0.5)) / 1000.0
    orientation = str(bcfg.get("orientation", "black")).lower()
    scene = sim_overrides.custom_scene()
    intr = common.load_intrinsics((1920, 1080))
    if args.force:
        print("note: --force is a no-op now (soft gate: problems are stored as warnings)", flush=True)

    if args.reclick:
        out_dir = Path(args.reclick)
        frame = cv2.imread(str(out_dir / "board_raw.jpg"))
        meta = json.loads((out_dir / "capture.json").read_text())
        q6 = np.array(meta["joints"], dtype=np.float64)
    else:
        out_dir = common.run_dir("board")
        print("Reading follower arm joint angles (read-only; torque left as it is)...", flush=True)
        q6 = read_follower_joints(keep_torque=True)
        print(f"Follower joints: {np.round(q6, 2).tolist()}", flush=True)
        cap = common.open_camera((1920, 1080), calibration=True)
        try:
            frame = common.grab(cap, flush=6)
            if frame is None:
                raise SystemExit("Camera returned no frame.")
        finally:
            cap.release()
        cv2.imwrite(str(out_dir / "board_raw.jpg"), frame)
        (out_dir / "capture.json").write_text(json.dumps({"joints": q6.tolist()}, indent=2))

    for w in joint_limit_warnings(q6):
        print(f"WARNING: {w}", flush=True)
    R_cw, t_cw = cam_pose_world_exact(q6)

    session = None
    if not args.click:
        lab = auto_lattice(frame, intr, q6, orientation, square_m, flip=args.flip)
        if lab["ok"]:
            info = lab["info"]
            print(f"7x7 lattice: 49 corners, labelled by {info.get('chosen_by')} (parity {info.get('parity_chosen')}, "
                  f"camera over board {info.get('camera_in_board')})", flush=True)
            for w in info.get("warnings", []):
                print(f"WARNING: {w}", flush=True)
            session = board_session_from_pnp(lab["px"], q6, intr, square_m, board_z_m, scene, orientation, R_cw, t_cw)
            session["lattice_info"] = {k: info[k] for k in ("chosen_by", "votes", "parity_chosen", "camera_in_board",
                                                            "fk_direction") if k in info}
        else:
            print(f"7x7 lattice not found ({lab['reason']}): falling back to 4 clicks", flush=True)
    if session is None:
        clicked = click_four_corners(frame, orientation)
        session = board_session(clicked, outer_corner_fr(orientation), q6, intr, square_m, board_z_m, scene, orientation, R_cw, t_cw,
                                method="four_corner_click_pnp")
        session["clicked_outer_px"] = clicked.round(1).tolist()

    poses_doc = board_poses_doc(session)
    bp = _vision_import("board_projector")
    proj = bp.BoardProjector(q6=q6, size=(frame.shape[1], frame.shape[0]), poses=poses_doc, intr=intr, verbose=False)
    overlay = proj.draw(frame, show_fk=False)
    overlay_path = out_dir / "board_overlay.jpg"
    cv2.imwrite(str(overlay_path), overlay)

    for w in session["warnings"]:
        print(f"WARNING: {w}", flush=True)
    write_board_poses(poses_doc)
    if args.save_watch_pose:
        _vision_import("common_vision").save_pose("watch_pose", q6, f"Phase 2C capture {common.rel(out_dir)}")

    cw = np.asarray(session["board_centre_world"])
    print(f"\nPhase 2C Board Calibration COMPLETE ({session['method']}):")
    print(f"  Board centre (world, PnP): {np.round(cw * 1000, 1).tolist()} mm; tilt {session['tilt_deg']:.2f} deg; "
          f"PnP rms {session['pnp_rms_px']:.2f} px")
    print(f"  Legacy 2D fit at z = {board_z_m * 1000:.1f} mm: square {session['square_rank_mm']:.2f} (rank) x "
          f"{session['square_file_mm']:.2f} (file) mm, dx={session['dx'] * 1000:+.2f} mm dy={session['dy'] * 1000:+.2f} mm "
          f"yaw={session['yaw_deg']:+.2f} deg, residual {session['rms_mm']:.2f} mm ({session['rms_px']:.2f} px)")
    print(f"  {len(session['warnings'])} warning(s) stored; accepted (soft gate)")
    print(f"  Saved: {common.rel(BOARD_POSES_JSON)}")
    print(f"  Verify overlay image: {common.rel(overlay_path)}")
    print("  Next: square_classifier.py --calibrate-empty / --calibrate-start (or custom/scripts/setup_board.py)")

    win = "Phase 2C Overlay Verification (press any key to close)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)
    cv2.imshow(win, overlay)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
