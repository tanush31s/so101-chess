"""Phase 3 / Deliverable 1 -- project the chessboard (a1..h8) into live wrist-camera frames.

Geometry (identical to upstream goal/targets.Projector.board_xyz and custom/calibration/board_calibration.py):
  nom (black) = [gap + (8.5 - r) * S, (f - 3.5) * S]        S = session nominal_square_mm (30 mm sheet; legacy: C.SQUARE 28 mm), board_centre = gap + 4 S
  nom (white) = [gap + (r - 0.5) * S, (3.5 - f) * S]        are relative to it, NOT to board.yaml's 24.6 mm
  xy = R(yaw) @ ((nom - board_centre) * [scale_rank, scale_file]) + board_centre + [dx, dy],  z = board_height_mm
Board coordinates: file f = 0 (a) .. 7 (h), rank r = 1 .. 8; square centres at integers, the grid's edges at
f = -0.5 / 7.5 and r = 0.5 / 8.5.

Camera: hand-eye (custom/config/hand_eye.json) on the gripper FK at the follower joints + the calibrated joint zero
offsets, with model kinematics (sim_overrides.solve_scene: the upstream author's offsets are zeroed).

Projection modes
  FK (default, refined=False)           board_poses.json + joints -> pixels. A session with T_base_board (49-corner
                                        solvePnP, board_calibration.py / setup_board.py) places the sheet with that
                                        full 6-DoF pose; legacy sessions use the 2D fit above.
  refined (H set)                       a board-plane homography H: (f, r) -> UNDISTORTED normalised camera
                                        coordinates, then the lens model re-applies distortion (k1 = +0.20 here, so a
                                        raw-pixel homography would bend). Resolution-independent. Sources:
      refine_with_corners(gray)         the 7x7 inner corners, ordered FK-independently (lattice_7x7): detector rows /
                                        columns must be straight with equal projective spacing (cross ratio 4/3); of
                                        the 8 grid symmetries the board must be seen from above (handedness) with a1
                                        dark (colour parity), and FK / the camera side only pick 0 vs 180 deg (no
                                        distance gate, so FK may be any number of px off)
      refine_with_four_corners(px)      4 clicked outer corners (same order as Phase 2C: h8, a8, a1, h1 for black)
  H is only used while the joints stay within 0.3 deg of the pose it was measured at.
  3D (board_to_pixel(x, y, z_mm), camera_in_board()): points ABOVE the sheet (piece bodies). Refined: metric plane pose
  from the planar decomposition of H with the nominal square size (no FK error at z = 0); else FK.
  Live drift (GridRegistration): the wrist camera creeps a few px during a game; the unoccupied inner corners measure
  the image drift (translation / affine) and the frame is warped back onto the calibration pixel grid.

CLI (no motion; one read-only joint read unless --no-serial):
  python custom/vision/board_projector.py --live [--refine | --click-refine] [--res 1920x1080] [--no-serial]
  python custom/vision/board_projector.py --image f.jpg [--joints-json capture.json] [--refine | --click-refine]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_vision as cvn  # noqa: E402
from common_vision import common  # noqa: E402

FILES = "abcdefgh"
H_JOINT_TOL_DEG = 0.3


def sq_name(f: int, r: int) -> str:
    return f"{FILES[f]}{r}"


def all_squares():
    """(name, f, r) in python-chess square order (a1=0, b1=1, ..., h8=63)."""
    return [(sq_name(f, r), f, r) for r in range(1, 9) for f in range(8)]


def plane_from_H(H, square_mm: float):
    """Metric board plane from a (f, r, 1) -> normalised-camera homography: (P0, Pf, Pr, n, handed) in mm, camera frame.
    P0 + f * Pf + r * Pr is board (f, r) on the sheet, n the unit normal toward the camera. handed: the labelling is
    right-handed seen from above (files x ranks = up, toward the camera); a mirrored grid ordering gives False."""
    H = np.asarray(H, float) / H[2, 2]
    lam = 0.5 * (np.linalg.norm(H[:, 0]) + np.linalg.norm(H[:, 1])) / float(square_mm)
    Pf, Pr, P0 = H[:, 0] / lam, H[:, 1] / lam, H[:, 2] / lam
    if P0[2] + 3.5 * Pf[2] + 4.5 * Pr[2] < 0:            # sign of H: the board lies in front of the camera
        Pf, Pr, P0 = -Pf, -Pr, -P0
    n = np.cross(Pf, Pr)
    n /= np.linalg.norm(n)
    c = P0 + 3.5 * Pf + 4.5 * Pr
    handed = bool(n @ c < 0)
    if n @ c > 0:                                        # up = toward the camera (origin)
        n = -n
    return P0, Pf, Pr, n, handed


def rot_T(rot: int) -> np.ndarray:
    """3x3 map of NEW board coordinates (f', r', 1) to the OLD ones for a relabelling turned by rot deg (0/90/180/270)
    about the board centre (f 3.5, r 4.5): old - c = R(rot) (new - c)."""
    k = int(rot) % 360
    if k not in (0, 90, 180, 270):
        raise ValueError(f"rotation {rot}: use 0, 90, 180 or 270")
    a = np.radians(k)
    R = np.round(np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]))
    c = np.array([3.5, 4.5])
    T = np.eye(3)
    T[:2, :2] = R
    T[:2, 2] = c - R @ c
    return T


def board_frame_xyz(f, r, z_mm=0.0, square_mm: float = 30.0) -> np.ndarray:
    """Board coordinates (f, r, z mm above the sheet) -> the metric board frame of T_cam_board / T_base_board (m):
    origin at a1's outer corner, x along the files (a -> h), y along the ranks (1 -> 8), z up (toward the camera)."""
    f, r, z = np.broadcast_arrays(np.asarray(f, float), np.asarray(r, float), np.asarray(z_mm, float))
    S = float(square_mm) / 1000.0
    return np.stack([(f + 0.5) * S, (r - 0.5) * S, z / 1000.0], -1)


def T_board_rot(rot: int, square_mm: float = 30.0) -> np.ndarray:
    """4x4 board-frame transform matching rot_T: new board-frame point -> old board-frame point."""
    T2 = rot_T(rot)
    S = float(square_mm) / 1000.0
    T = np.eye(4)
    T[:2, :2] = T2[:2, :2]
    c = np.array([4.0 * S, 4.0 * S])                      # board centre in the board frame
    T[:2, 3] = c - T2[:2, :2] @ c
    return T


class BoardProjector:
    _scene = None
    _gripper_pose = None

    def __init__(self, q6=None, size=cvn.DEFAULT_SIZE, session: str = "0", poses: dict | None = None,
                 intr: common.Intrinsics | None = None, hand_eye: dict | None = None, verbose: bool = True):
        import chess_sim.config as C
        self.size = tuple(int(v) for v in size)
        self.intr = intr or common.load_intrinsics(self.size)
        if poses is None and not cvn.BOARD_POSES_JSON.exists():
            raise SystemExit(f"{common.rel(cvn.BOARD_POSES_JSON)} missing: run Phase 2C "
                             f"(custom/calibration/board_calibration.py --save-watch-pose) for the current board")
        doc = poses or json.loads(cvn.BOARD_POSES_JSON.read_text())
        self.session = str(session)
        p = doc["sessions"][self.session]
        self.pose = p
        # Nominal square: the session's nominal_square_mm (written by Phase 2C since the 30 mm sheet); legacy sessions
        # without it are relative to upstream C.SQUARE (28 mm). The scales in board_poses.json are relative to it.
        self.S = float(p.get("nominal_square_mm", C.SQUARE * 1000.0)) / 1000.0
        ycfg = common.load_yaml("board.yaml")
        yaml_sq = ycfg.get("square_size_mm")
        yaml_z = ycfg.get("board_height_mm")
        if verbose and yaml_z is not None and abs(float(p.get("board_height_mm", 0.5)) - float(yaml_z)) > 0.5:
            print(f"WARNING: board_poses.json was fitted at z = {float(p.get('board_height_mm', 0.5)):.1f} mm but "
                  f"board.yaml says board_height_mm = {float(yaml_z):.1f} mm: re-run Phase 2C "
                  f"(custom/calibration/board_calibration.py)", flush=True)
        if verbose and p.get("accepted") is False:
            print(f"WARNING: board_poses.json was saved with --force and FAILED acceptance "
                  f"({'; '.join((p.get('acceptance') or {}).get('problems', [])) or 'see Phase 2C log'}): re-run Phase 2C",
                  flush=True)
        if verbose and p.get("T_base_board") is not None and p.get("warnings"):
            print(f"note: board_poses.json (49-corner PnP) was saved with warnings: {'; '.join(p['warnings'])}",
                  flush=True)
        # full 6-DoF sheet pose from the 49-corner PnP (FK model 'pnp'); legacy sessions: the 2D fit below
        self.T_base_board = (np.asarray(p["T_base_board"], float).reshape(4, 4)
                             if p.get("T_base_board") is not None else None)
        self.fk_model = "pnp" if self.T_base_board is not None else "2d_fit"
        if verbose and "nominal_square_mm" in p and yaml_sq and abs(float(yaml_sq) - self.S * 1000.0) > 0.05:
            print(f"WARNING: board_poses.json was fitted for {self.S * 1000:.2f} mm squares but board.yaml says "
                  f"{float(yaml_sq):.2f} mm: re-run Phase 2C (custom/calibration/board_calibration.py)", flush=True)
        self.scale = np.array([p.get("scale_rank") or 1.0, p.get("scale_file") or 1.0], float)
        a = np.radians(p["yaw_deg"])
        self.R2 = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        self.dxy = np.array([p["dx"], p["dy"]], float)
        self.z = float(p.get("board_height_mm", 0.5)) / 1000.0
        self.orientation = str(p.get("orientation", "black")).lower()
        self.gap = float(C.DEFAULT_CONFIG.board_gap)
        self.bc = np.array([self.gap + 4.0 * self.S, float(C.DEFAULT_CONFIG.board_centre[1])])   # = board_calibration.board_centre_xy
        he = hand_eye or json.loads(common.HAND_EYE_JSON.read_text())
        self.R_cg = np.array(he["R_cam2gripper_opencv"], float)
        self.t_cg = np.array(he["t_cam2gripper_m"], float)
        offs = he.get("joint_zero_offsets_deg", {})
        self.off5 = np.array([float(offs.get(j, 0.0)) for j in common.JOINTS[:5]])
        self.q6 = np.asarray(q6 if q6 is not None else cvn.load_watch_pose()["joints"], float)
        self._pose_cache: dict = {}
        self.R_cw, self.t_cw = self.cam_pose(self.q6)
        self.H = None              # (f, r, 1) -> undistorted normalised camera coordinates
        self.H_q6 = None
        self.refined = False
        self.refine_source = None
        self.refine_info: dict = {}
        self.verbose = verbose
        self._warned_stale = False
        self._maps: dict = {}

    # ------------------------------------------------------------------ board geometry
    def board_xy(self, f, r) -> np.ndarray:
        if self.T_base_board is not None:
            return self.board_point(f, r)[..., :2]
        f = np.asarray(f, float)
        r = np.asarray(r, float)
        if self.orientation == "white":
            nom = np.stack([self.gap + (r - 0.5) * self.S, (3.5 - f) * self.S], -1)
        else:
            nom = np.stack([self.gap + (8.5 - r) * self.S, (f - 3.5) * self.S], -1)
        return ((nom - self.bc) * self.scale) @ self.R2.T + self.bc + self.dxy

    def board_point(self, f, r, z: float = 0.0) -> np.ndarray:
        """World (robot base) point of board (f, r), z metres above the sheet."""
        if self.T_base_board is not None:
            P = board_frame_xyz(f, r, np.asarray(z, float) * 1000.0, self.S * 1000.0)
            return P @ self.T_base_board[:3, :3].T + self.T_base_board[:3, 3]
        xy = self.board_xy(f, r)
        zz = np.full(xy.shape[:-1] + (1,), self.z + z)
        return np.concatenate([xy, zz], -1)

    def square_xyz(self, sq: str, session=None, z: float = 0.0) -> np.ndarray:
        """Upstream-compatible (targets.Projector.square_xyz)."""
        return self.board_point(FILES.index(sq[0]), int(sq[1]), z)

    def outer_corner_fr(self) -> np.ndarray:
        """The 4 outer grid corners in the Phase 2C click order."""
        if self.orientation == "black":   # h8, a8, a1, h1
            return np.array([(7.5, 8.5), (-0.5, 8.5), (-0.5, 0.5), (7.5, 0.5)], float)
        return np.array([(-0.5, 0.5), (7.5, 0.5), (7.5, 8.5), (-0.5, 8.5)], float)   # a1, h1, h8, a8

    # ------------------------------------------------------------------ camera
    @classmethod
    def _kin(cls):
        if cls._scene is None:
            import sim_overrides  # custom/calibration (on sys.path via common_vision)
            cls._scene = sim_overrides.solve_scene()
            cls._gripper_pose = common.load_upstream("calibration/hand_eye.py").gripper_pose
        return cls._scene, cls._gripper_pose

    def cam_pose(self, q6):
        """OpenCV camera -> world (R_cw, t_cw): hand-eye on the gripper FK at q6 + calibrated zero offsets."""
        key = tuple(np.round(np.asarray(q6, float), 4))
        if key not in self._pose_cache:
            scene, gripper_pose = self._kin()
            qa = np.asarray(q6, float).copy()
            qa[:5] += self.off5
            Rg, tg = gripper_pose(scene, qa)
            self._pose_cache[key] = (Rg @ self.R_cg, Rg @ self.t_cg + tg)
        return self._pose_cache[key]

    def _intr_for(self, width):
        if width is None or int(width) == self.size[0]:
            return self.intr
        return self.intr.scaled((int(width), int(round(width * self.size[1] / self.size[0]))))

    def project(self, q6, pts, width=None):
        """World points -> (pixels, visible). Same signature as upstream targets.Projector.project."""
        R, t = self.cam_pose(q6)
        intr = self._intr_for(width)
        Pc = (np.asarray(pts, float).reshape(-1, 3) - t) @ R
        uv = intr.project(Pc)
        W, H = intr.size
        vis = (Pc[:, 2] > 0.01) & (uv[:, 0] > -50) & (uv[:, 0] < W + 50) & (uv[:, 1] > -50) & (uv[:, 1] < H + 50)
        return uv, vis

    # ------------------------------------------------------------------ board -> pixels
    def invalidate(self, reason: str):
        """Drop to FK projection (e.g. the arm came back from verify_pose > return_tol_deg off the watch pose)."""
        self.invalid_reason = reason
        self._maps = {}
        print(f"WARNING: refined homography disabled: {reason}", flush=True)

    def h_valid(self) -> bool:
        if self.H is None or getattr(self, "invalid_reason", None):
            return False
        tol = float(getattr(self, "h_tol_deg", H_JOINT_TOL_DEG))
        ok = self.H_q6 is None or self.h_joint_dev() <= tol
        if not ok and not self._warned_stale:
            print(f"WARNING: joints differ from the refined pose by > {tol:g} deg: using FK projection", flush=True)
            self._warned_stale = True
        return ok

    def h_joint_dev(self) -> float:
        """Max |joint - H_q6| over the 5 arm joints (0 without a refined pose)."""
        return 0.0 if self.H_q6 is None else float(np.abs(np.asarray(self.q6)[:5] - self.H_q6[:5]).max())

    def set_h_tol(self, tol_deg: float):
        """Joint tolerance for using the refined H (default 0.3 deg). Widened by the tracker only when live drift
        registration confirms the refined grid still fits the image after the joints crept (see GridRegistration)."""
        self.h_tol_deg = float(tol_deg)
        self._maps, self._warned_stale = {}, False

    def fk_board_to_px(self, fr) -> np.ndarray:
        fr = np.asarray(fr, float).reshape(-1, 2)
        P = self.board_point(fr[:, 0], fr[:, 1])
        return self.intr.project((P - self.t_cw) @ self.R_cw)

    def _board_to_px(self, fr) -> np.ndarray:
        fr = np.asarray(fr, float).reshape(-1, 2)
        if not self.h_valid():
            return self.fk_board_to_px(fr)
        hom = np.column_stack([fr, np.ones(len(fr))]) @ self.H.T
        norm = hom[:, :2] / hom[:, 2:3]
        return self.intr.project(np.column_stack([norm, np.ones(len(norm))]))

    # ------------------------------------------------------------------ 3D: points above the board plane
    def plane_pose(self):
        """Metric pose of the board plane in the camera frame: (P0, Pf, Pr, n) in mm such that the camera-frame point
        of board (f, r) at height z mm above the sheet is P0 + f * Pf + r * Pr + z * n (n = unit normal toward the
        camera). With a valid refined H it comes from the planar decomposition of H (H ~ [Pf Pr P0], metric scale from
        the nominal square size), so it is exact at z = 0 wherever the refined grid is; otherwise from FK."""
        key = ("H", self.H.tobytes()) if self.h_valid() else ("FK", tuple(np.round(self.q6, 4)))
        cache = getattr(self, "_plane", None)
        if cache is None or cache[0] != key:
            S_mm = self.S * 1000.0
            if key[0] == "H":
                P0, Pf, Pr, n, _ = plane_from_H(self.H, S_mm)
            else:
                def cam(f, r):
                    return (self.board_point(f, r) - self.t_cw) @ self.R_cw * 1000.0
                P0 = cam(0.0, 0.0)
                Pf, Pr = cam(1.0, 0.0) - P0, cam(0.0, 1.0) - P0
                up = self.T_base_board[:3, 2] if self.T_base_board is not None else np.array([0.0, 0.0, 1.0])
                n = up @ self.R_cw                                         # sheet normal in the camera frame
            if n @ (P0 + 3.5 * Pf + 4.5 * Pr) > 0:                          # up = toward the camera (origin)
                n = -n
            self._plane = (key, (P0, Pf, Pr, n))
        return self._plane[1]

    def board_to_pixel(self, x, y, z=0.0) -> np.ndarray:
        """Board coordinates (x = file f, y = rank r, the square-centre grid of _board_to_px; z = mm ABOVE the sheet)
        -> pixels. Broadcasts; returns (..., 2). z = 0 reproduces _board_to_px (refined H or FK)."""
        P0, Pf, Pr, n = self.plane_pose()
        x, y, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
        P = P0 + x[..., None] * Pf + y[..., None] * Pr + z[..., None] * n
        return self.intr.project(P.reshape(-1, 3)).reshape(x.shape + (2,))

    def camera_in_board(self) -> tuple:
        """(f, r, height_mm): the board point straight below the camera centre, and its height above the sheet."""
        P0, Pf, Pr, n = self.plane_pose()
        f, r, h = np.linalg.solve(np.column_stack([Pf, Pr, n]), -P0)
        return float(f), float(r), float(h)

    def square_centres_px(self) -> dict:
        sq = all_squares()
        uv = self._board_to_px([(f, r) for _, f, r in sq])
        return {n: uv[i] for i, (n, _, _) in enumerate(sq)}

    def square_polygons_px(self, inset: float = 0.18) -> dict:
        h = 0.5 - inset
        out = {}
        for n, f, r in all_squares():
            out[n] = self._board_to_px([(f - h, r - h), (f + h, r - h), (f + h, r + h), (f - h, r + h)])
        return out

    def square_boxes_px(self, inset: float = 0.18) -> dict:
        return {n: (*p.min(0), *p.max(0)) for n, p in self.square_polygons_px(inset).items()}

    def grid_lines_px(self, samples: int = 24):
        t = np.linspace(-0.5, 7.5, samples)
        lines = []
        for i in range(9):
            lines.append(self._board_to_px(np.column_stack([np.full(samples, i - 0.5), t + 1.0])))   # file lines
            lines.append(self._board_to_px(np.column_stack([t, np.full(samples, i + 0.5)])))         # rank lines
        return lines

    def board_mask(self, margin: float = 0.0) -> np.ndarray:
        e0, e1 = -0.5 - margin, 7.5 + margin
        t = np.linspace(0, 1, 16)
        edge = np.concatenate([np.column_stack([e0 + (e1 - e0) * t, np.full(16, 0.5 - margin)]),
                               np.column_stack([np.full(16, e1), 0.5 - margin + (8 + 2 * margin) * t]),
                               np.column_stack([e1 - (e1 - e0) * t, np.full(16, 8.5 + margin)]),
                               np.column_stack([np.full(16, e0), 8.5 + margin - (8 + 2 * margin) * t])])
        m = np.zeros(self.size[::-1], np.uint8)
        cv2.fillPoly(m, [self._board_to_px(edge).round().astype(np.int32)], 255)
        return m > 0

    # ------------------------------------------------------------------ rectified square patches
    def rectify_maps(self, n: int = 32, margin: float = 0.06):
        """remap() maps sampling every square on an n x n grid in board coordinates (cached per projection state).
        Returns (map_x, map_y) of shape (64 * n, n), squares stacked in python-chess order; row = rank direction."""
        key = (n, margin, self.h_valid(), None if self.H is None else self.H.tobytes(), tuple(self.q6))
        if key not in self._maps:
            g = (np.arange(n) + 0.5) / n * (1 - 2 * margin) - (0.5 - margin)
            gu, gv = np.meshgrid(g, g)                         # gu along files, gv along ranks
            pts = []
            for _, f, r in all_squares():
                pts.append(np.column_stack([f + gu.ravel(), r - gv.ravel()]))   # image-row 0 = far rank edge
            uv = self._board_to_px(np.concatenate(pts)).astype(np.float32)
            self._maps = {key: (uv[:, 0].reshape(64 * n, n).copy(), uv[:, 1].reshape(64 * n, n).copy())}
        return self._maps[key]

    def rectify_all(self, frame, n: int = 32, margin: float = 0.06) -> np.ndarray:
        """All 64 squares resampled to n x n board-plane patches: (64, n, n, C)."""
        mx, my = self.rectify_maps(n, margin)
        out = cv2.remap(frame, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return out.reshape(64, n, n, *frame.shape[2:])

    # ------------------------------------------------------------------ refinement
    def _set_H(self, H, source, info):
        self.H = np.asarray(H, float) / H[2, 2]
        self.H_q6 = self.q6.copy()
        self.refined = True
        self.refine_source = source
        self.refine_info = info
        self._warned_stale = False
        self._maps = {}

    def lattice(self, gray, flip: bool = False, fast: bool = False) -> dict:
        """The 49 inner corners of the frame, ordered FK-independently (detect_lattice + lattice_check +
        label_lattice); FK only votes 0 vs 180 deg by direction. Nothing is applied. -> label_lattice() dict
        (ok, px (49, 2) in inner_corners_fr order, H, info) with info.fk_vs_detected_rms_px."""
        g = gray if gray.ndim == 2 else cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        c = detect_lattice(g, fast=fast)
        if c is None:
            return {"ok": False, "reason": "7x7 inner corners not detected (board not empty / not fully in view?)",
                    "info": {"auto_detect_corners": 0}}
        good, metrics = lattice_check(c, self.intr)
        if not good:
            return {"ok": False, "reason": f"detected corners are not a regular 7x7 lattice ({metrics['why']})",
                    "info": {"auto_detect_corners": 49, "lattice_check": metrics}}
        prior = self.fk_board_to_px(inner_corners_fr())
        lab = label_lattice(c, self.intr, g, prior_uv=prior, flip=flip, side=self.orientation,
                            square_mm=self.S * 1000.0)
        lab.setdefault("info", {}).update(auto_detect_corners=49, lattice_check=metrics)
        if lab["ok"]:
            lab["info"]["fk_vs_detected_rms_px"] = round(float(np.sqrt(((prior - lab["px"]) ** 2).sum(1).mean())), 2)
        return lab

    def refine_with_corners(self, gray, flip: bool = False) -> bool:
        """Automatic refinement from the empty board's 7x7 inner corners, independent of how far FK is off (lattice()).
        Never corrupts H: if the corners are not found / not a clean lattice / the labelling is undecided it logs a
        notice and keeps the current (FK or previously refined) projection. flip: take the other 0 / 180 deg label."""
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        if gray.shape[::-1] != self.size:
            print(f"refine_with_corners: frame {gray.shape[1]}x{gray.shape[0]} != projector {self.size}: skipped", flush=True)
            return False
        lab = self.lattice(gray, flip=flip)
        if not lab["ok"]:
            print(f"7x7 lattice not used ({lab['reason']}): keeping {'refined' if self.refined else 'FK'} projection",
                  flush=True)
            self.refine_info = dict(self.refine_info, auto_detect_corners=lab["info"].get("auto_detect_corners", 0))
            return False
        info = dict(lab["info"])
        self._set_H(lab["H"], "lattice_7x7", info)
        rt = self._board_to_px(inner_corners_fr()) - lab["px"]
        self.refine_info["roundtrip_rms_px"] = round(float(np.sqrt((rt ** 2).sum(1).mean())), 3)
        self.lattice_px = lab["px"]
        for w in info.get("warnings", []):
            print(f"WARNING: {w}", flush=True)
        print(f"refined from the 49 inner corners (lattice, {info.get('chosen_by')}): FK was off by "
              f"{info['fk_vs_detected_rms_px']:.2f} px rms; homography rms {self.refine_info['roundtrip_rms_px']:.2f} px",
              flush=True)
        return True

    def relabel(self, rot: int):
        """Turn the board labelling by rot deg (0 / 90 / 180 / 270) about the centre: the square formerly at
        rot_T(rot) @ (f', r') is called (f', r'). H, the PnP pose (T_base_board / T_cam_board) and, for 180, the
        legacy 2D fit (orientation black <-> white is exactly a half turn) follow. Used when the starting pieces show
        the lattice was labelled the wrong way round."""
        rot = int(rot) % 360
        if rot == 0:
            return
        T = rot_T(rot)
        if self.H is not None:
            self.H = self.H @ T
            self.H /= self.H[2, 2]
        pose = dict(self.pose)
        S_mm = self.S * 1000.0
        for k in ("T_base_board", "T_cam_board"):
            if pose.get(k) is not None:
                pose[k] = (np.asarray(pose[k], float).reshape(4, 4) @ T_board_rot(rot, S_mm)).round(9).tolist()
        if rot == 180:
            self.orientation = "white" if self.orientation == "black" else "black"
            pose["orientation"] = self.orientation
        elif self.T_base_board is None:
            print(f"WARNING: relabel({rot}) leaves the legacy 2D board fit (FK) unrotated", flush=True)
        pose["relabelled_deg"] = (int(pose.get("relabelled_deg", 0)) + rot) % 360
        self.pose = pose
        self.T_base_board = (np.asarray(pose["T_base_board"], float) if pose.get("T_base_board") is not None
                             else None)
        if getattr(self, "lattice_px", None) is not None:
            k_old = np.array([int(round((fo - 0.5) + 7 * (ro - 1.5))) for fo, ro in
                              (inner_corners_fr() @ T[:2, :2].T + T[:2, 2])])
            self.lattice_px = np.asarray(self.lattice_px)[k_old]
        self.refine_info = dict(self.refine_info, relabelled_deg=pose["relabelled_deg"])
        self._maps, self._plane = {}, None
        self._warned_stale = False

    def refine_with_four_corners(self, outer_px) -> dict:
        """Exact board-plane homography from the 4 clicked outer corners (Phase 2C order)."""
        outer_px = np.asarray(outer_px, float).reshape(4, 2)
        fr = self.outer_corner_fr()
        norm = self.intr.undistort_points(outer_px)
        H, _ = cv2.findHomography(fr, norm, 0)
        fk = self.fk_board_to_px(fr)
        info = {"clicked_outer_px": outer_px.round(2).tolist(),
                "fk_vs_click_rms_px": float(np.sqrt(((fk - outer_px) ** 2).sum(1).mean())),
                "fk_vs_click_max_px": float(np.linalg.norm(fk - outer_px, axis=1).max())}
        self._set_H(H, "four_corner_click", info)
        rt = self._board_to_px(fr) - outer_px
        self.refine_info["roundtrip_max_px"] = float(np.linalg.norm(rt, axis=1).max())
        if self.verbose:
            print(f"refined from 4 clicked corners: FK was off by {info['fk_vs_click_rms_px']:.2f} px rms "
                  f"(max {info['fk_vs_click_max_px']:.2f}); round trip {self.refine_info['roundtrip_max_px']:.3f} px", flush=True)
        return self.refine_info

    def click_refine(self, frame_bgr) -> dict:
        import board_calibration   # reuse the Phase 2C click UI
        pts = board_calibration.click_four_corners(frame_bgr, self.orientation)
        return self.refine_with_four_corners(pts)

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        return {"q6": self.q6.tolist(), "size": list(self.size), "session": self.session,
                "orientation": self.orientation, "fk_model": self.fk_model,
                "refined": self.refined, "refine_source": self.refine_source,
                "H": None if self.H is None else self.H.tolist(),
                "H_q6": None if self.H_q6 is None else self.H_q6.tolist(),
                "refine_info": self.refine_info, "H_maps": "board (f, r, 1) -> undistorted normalised camera coords",
                "board_pose": self.pose}

    @classmethod
    def from_dict(cls, d: dict, q6=None, size=None, **kw) -> "BoardProjector":
        """Rebuild a saved projector. q6: the CURRENT joints (H is dropped to FK if they moved > 0.3 deg); size: the
        current frame size (H is resolution-independent)."""
        if d.get("board_pose") and "poses" not in kw:     # the board pose the baseline was calibrated with
            kw["poses"] = {"sessions": {str(d.get("session", "0")): d["board_pose"]}}
        p = cls(q6=d["q6"] if q6 is None else q6, size=size or d["size"], session=d.get("session", "0"), **kw)
        if d.get("H") is not None:
            p.H = np.array(d["H"], float)
            p.H_q6 = np.array(d["H_q6"] if d.get("H_q6") is not None else d["q6"], float)
            p.refined = True
            p.refine_source = d.get("refine_source")
            p.refine_info = d.get("refine_info", {})
        return p

    # ------------------------------------------------------------------ debug drawing
    def draw(self, frame, inset: float = 0.18, labels: bool = True, show_fk: bool = True) -> np.ndarray:
        vis = frame.copy()
        if show_fk and self.h_valid():
            H, self.H = self.H, None
            try:
                for ln in self.grid_lines_px():
                    cv2.polylines(vis, [ln.round().astype(np.int32)], False, (150, 150, 150), 1, cv2.LINE_AA)
            finally:
                self.H = H
        col = (0, 220, 0) if self.h_valid() else (0, 200, 255)
        for ln in self.grid_lines_px():
            cv2.polylines(vis, [ln.round().astype(np.int32)], False, col, 2, cv2.LINE_AA)
        for n, poly in self.square_polygons_px(inset).items():
            cv2.polylines(vis, [poly.round().astype(np.int32)], True, (255, 160, 0), 1, cv2.LINE_AA)
        fs = vis.shape[1] / 1920
        for n, c in self.square_centres_px().items():
            cv2.circle(vis, (int(c[0]), int(c[1])), max(2, int(4 * fs)), col, -1, cv2.LINE_AA)
            if labels:
                cv2.putText(vis, n, (int(c[0] - 14 * fs), int(c[1] - 8 * fs)), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * fs + 0.15,
                            (255, 255, 0), 1, cv2.LINE_AA)
        mode = f"refined ({self.refine_source})" if self.h_valid() else "FK (board_poses.json + joints)"
        cv2.putText(vis, f"projection: {mode}", (12, int(30 * fs) + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * fs + 0.2,
                    col, 2, cv2.LINE_AA)
        return vis


# --------------------------------------------------------------------------- FK-independent 7x7 lattice + PnP
# The old auto_7x7 refinement matched each detected corner to the nearest FK-predicted corner within 0.4 square
# (~17-22 px). FK + hand-eye are 22-26 px off on this rig, so it never fired and every calibration needed clicks.
# The detector already returns a 7x7 grid; what it cannot know is which of the grid's 8 symmetries is (f, r).
# Seen from above (handedness) with a1 dark (colour parity) leaves 0 vs 180 deg, and only that coarse choice uses FK
# (the direction of two board vectors, any number of px off) or the camera side (board.yaml orientation). The
# starting pieces settle it for good (square_classifier.infer_start_orientation).
LATTICE = {
    "line_tol": 0.05,         # rms distance of a detector row / column from its straight line, in units of its spacing
    "cr_med_tol": 0.04,       # |median cross ratio - 4/3| of 4 consecutive corners (equal spacing in perspective)
    "cr_max_tol": 0.15,       # ... any single 4-corner window
    "h_rms_px": 1.5,          # board-plane homography round trip over the 49 corners (pixels)
    "parity_min": 6.0,        # light minus dark square centres (median grey, 0..255) to accept the colour parity
    "prior_min": 0.5,         # FK direction vote decisive above this mean cosine (two half-turned labels: +-s)
    "side_min_sq": 1.0,       # camera-side vote decisive when the camera foot is > this many ranks from the centre
}
CROSS_RATIO_EQUAL = 4.0 / 3.0
_LIGHT64 = np.array([(f + r) % 2 == 0 for _, f, r in all_squares()])     # h1 light, a1 dark


def detect_lattice(gray, fast: bool = False):
    """The 49 inner corners in DETECTOR order (7 rows of 7, row-major) or None: the classic detector on the 0.5x image,
    then at full resolution (findChessboardCornersSB is not used: it segfaulted on live frames upstream)."""
    g = gray if gray.ndim == 2 else cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    for scale in ((0.5,) if fast else (0.5, 1.0)):
        try:
            c = common.detect_board(g, (7, 7), scale=scale, fast=fast)
        except cv2.error:
            c = None
        if c is not None and len(c) == 49 and np.isfinite(c).all():
            return c.astype(np.float64)
    return None


def lattice_check(px, intr, cfg: dict | None = None) -> tuple:
    """Is this a regular 7x7 lattice of one plane? In undistorted coordinates every detector row and column must be a
    straight line, monotonic, with projectively equal spacing (cross ratio of any 4 consecutive corners = 4/3), and one
    homography must explain all 49. Pure 2D: no FK, no labelling. -> (ok, metrics incl. 'why')."""
    c = {**LATTICE, **(cfg or {})}
    px = np.asarray(px, float).reshape(49, 2)
    und = intr.undistort_points(px).reshape(7, 7, 2)
    dev, crs, monotonic = [], [], True
    for p in [und[i] for i in range(7)] + [und[:, j] for j in range(7)]:
        m = p.mean(0)
        _, _, vt = np.linalg.svd(p - m)
        t, e = (p - m) @ vt[0], (p - m) @ vt[1]
        step = np.diff(t)
        if not (np.all(step > 0) or np.all(step < 0)):
            monotonic = False
        sp = float(np.abs(step).mean())
        dev.append(float(np.sqrt((e ** 2).mean())) / max(sp, 1e-12))
        for k in range(4):
            t0, t1, t2, t3 = t[k:k + 4]
            den = (t2 - t1) * (t3 - t0)
            crs.append(((t2 - t0) * (t3 - t1)) / den if abs(den) > 1e-15 else np.inf)
    crd = np.abs(np.asarray(crs) - CROSS_RATIO_EQUAL)
    grid = np.array([(j, i) for i in range(7) for j in range(7)], float)
    H, _ = cv2.findHomography(grid, und.reshape(-1, 2), 0)
    h_rms = float("inf")
    if H is not None:
        hom = np.column_stack([grid, np.ones(49)]) @ H.T
        uv = intr.project(np.column_stack([hom[:, :2] / hom[:, 2:3], np.ones(49)]))
        h_rms = float(np.sqrt(((uv - px) ** 2).sum(1).mean()))
    m = {"line_dev_max": round(max(dev), 4), "cross_ratio_med_dev": round(float(np.median(crd)), 4),
         "cross_ratio_max_dev": round(float(crd.max()), 4), "homography_rms_px": round(h_rms, 3),
         "monotonic": monotonic}
    why = []
    if not monotonic:
        why.append("a row / column folds back")
    if m["line_dev_max"] > c["line_tol"]:
        why.append(f"row / column not straight ({m['line_dev_max']:.3f} > {c['line_tol']} spacing)")
    if m["cross_ratio_med_dev"] > c["cr_med_tol"] or m["cross_ratio_max_dev"] > c["cr_max_tol"]:
        why.append(f"uneven spacing (cross ratio off 4/3 by median {m['cross_ratio_med_dev']:.3f}, "
                   f"max {m['cross_ratio_max_dev']:.3f})")
    if not h_rms <= c["h_rms_px"]:
        why.append(f"not one plane (homography rms {h_rms:.2f} px > {c['h_rms_px']})")
    m["why"] = "; ".join(why) or None
    return not why, m


def square_grey(gray, intr, H, n: int = 5, half: float = 0.22) -> np.ndarray:
    """(64,) median grey of the central +-half square of every square (python-chess order) through the board-plane
    homography H; NaN where it falls outside the frame."""
    g = gray if gray.ndim == 2 else cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    off = np.linspace(-half, half, n)
    dx, dy = [a.ravel() for a in np.meshgrid(off, off)]
    pts = np.concatenate([np.column_stack([f + dx, r + dy]) for _, f, r in all_squares()])
    hom = np.column_stack([pts, np.ones(len(pts))]) @ np.asarray(H, float).T
    uv = intr.project(np.column_stack([hom[:, :2] / hom[:, 2:3], np.ones(len(pts))])).astype(np.float32)
    h, w = g.shape[:2]
    val = cv2.remap(g.astype(np.float32), uv[:, 0].reshape(1, -1).copy(), uv[:, 1].reshape(1, -1).copy(),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
    inside = (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h - 1)
    val[~inside] = np.nan
    val = val.reshape(64, -1)
    out = np.full(64, np.nan)
    for i in range(64):
        v = val[i][np.isfinite(val[i])]
        if len(v) >= max(3, val.shape[1] // 3):
            out[i] = float(np.median(v))
    return out


def label_lattice(px, intr, gray, prior_uv=None, flip: bool = False, side: str = "black",
                  square_mm: float = 30.0, cfg: dict | None = None) -> dict:
    """Order detector corners into board labels. Of the 8 grid symmetries keep those seen from above (handedness of
    the plane decomposition), then those with a1 dark (median grey of light minus dark squares >= parity_min); the
    remaining two differ by a half turn and are chosen by (1) the direction of the FK prediction prior_uv (two board
    vectors, cosine; no distance gate), else (2) the camera side (board.yaml orientation: black = camera beyond rank 8).
    flip takes the other one (the setup wizard's R key). -> {ok, px (49, 2) in inner_corners_fr order, H, info} or
    {ok False, reason, info}."""
    c = {**LATTICE, **(cfg or {})}
    px = np.asarray(px, float).reshape(49, 2)
    g = gray if gray.ndim == 2 else cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    fr = inner_corners_fr()
    cands = []
    for perm in common.grid_orderings((7, 7)):
        o = px[np.asarray(perm).ravel()]
        H, _ = cv2.findHomography(fr, intr.undistort_points(o), 0)
        if H is None:
            continue
        P0, Pf, Pr, n, handed = plane_from_H(H, square_mm)
        if not handed:
            continue
        L = square_grey(g, intr, H)
        parity = float(np.nanmedian(L[_LIGHT64]) - np.nanmedian(L[~_LIGHT64]))
        fc, rc, hc = np.linalg.solve(np.column_stack([Pf, Pr, n]), -P0)
        cands.append({"px": o, "H": H / H[2, 2], "parity": parity, "cam": (float(fc), float(rc), float(hc))})
    info = {"right_handed": len(cands), "parity": [round(k["parity"], 1) for k in cands]}
    if len(cands) != 4:
        return {"ok": False, "reason": f"{len(cands)} right-handed grid orderings (expected 4)", "info": info}
    good = [k for k in cands if k["parity"] >= c["parity_min"]]
    if len(good) != 2:
        return {"ok": False, "reason": f"colour parity undecided (light - dark grey {info['parity']}; needs one "
                                       f"half-turn pair >= {c['parity_min']})", "info": info}
    votes, warnings = {}, []
    if prior_uv is not None:
        P = np.asarray(prior_uv, float).reshape(49, 2)

        def dirscore(o):
            s = []
            for a, b in ((0, 48), (0, 6), (0, 42)):
                v1, v2 = o[b] - o[a], P[b] - P[a]
                s.append(float(v1 @ v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
            return float(np.mean(s))
        sc = [dirscore(k["px"]) for k in good]
        info["fk_direction"] = [round(s, 3) for s in sc]
        if max(abs(s) for s in sc) >= c["prior_min"]:
            votes["fk_direction"] = int(np.argmax(sc))
    beyond = [k["cam"][1] - 4.5 for k in good]                   # camera foot, ranks past the centre
    info["camera_rank"] = [round(k["cam"][1], 2) for k in good]
    want_high = str(side).lower() != "white"
    if max(abs(b) for b in beyond) >= c["side_min_sq"]:
        votes["camera_side"] = int(np.argmax(beyond) if want_high else np.argmin(beyond))
    if "fk_direction" in votes and "camera_side" in votes and votes["fk_direction"] != votes["camera_side"]:
        warnings.append(f"FK direction and the camera side ({side}) disagree on the 0/180 deg label: using FK; the "
                        f"starting pieces will decide (setup_board.py / --calibrate-start)")
    if "fk_direction" in votes:
        choice, by = votes["fk_direction"], "fk_direction"
    elif "camera_side" in votes:
        choice, by = votes["camera_side"], "camera_side"
    else:
        choice, by = int(np.argmax(beyond) if want_high else np.argmin(beyond)), "undecided"
        warnings.append("0/180 deg label undecided (no FK direction, camera above the centre): the starting pieces "
                        "will decide")
    if flip:
        choice, by = 1 - choice, by + "+flip"
    k = good[choice]
    info.update(chosen_by=by, votes=votes, camera_in_board=[round(v, 2) for v in k["cam"]], warnings=warnings,
                parity_chosen=round(k["parity"], 1))
    return {"ok": True, "px": k["px"], "H": k["H"], "info": info}


def pnp_board_pose(px, intr, square_mm: float = 30.0, idx=None) -> dict:
    """T_cam_board (4x4, m; board frame of board_frame_xyz) of the sheet from labelled inner corners px (49 x 2 in
    inner_corners_fr order; NaN rows / idx select a subset). IPPE + Levenberg-Marquardt on undistorted coordinates.
    -> {T_cam_board, rms_px, max_px, n}. Raises ValueError for < 6 corners or a mirrored labelling."""
    px = np.asarray(px, float).reshape(49, 2)
    if idx is None:
        idx = np.where(np.isfinite(px).all(1))[0]
    idx = np.asarray(idx, int)
    if len(idx) < 6:
        raise ValueError(f"PnP needs >= 6 corners ({len(idx)})")
    return pnp_from_points(px[idx], inner_corners_fr()[idx], intr, square_mm)


def pnp_from_points(px, fr, intr, square_mm: float = 30.0) -> dict:
    """pnp_board_pose for any >= 4 sheet points of known board coordinates fr (e.g. 4 clicked outer corners)."""
    px = np.asarray(px, float).reshape(-1, 2)
    fr = np.asarray(fr, float).reshape(-1, 2)
    if len(px) < 4:
        raise ValueError(f"PnP needs >= 4 points ({len(px)})")
    obj = board_frame_xyz(fr[:, 0], fr[:, 1], 0.0, square_mm).astype(np.float64)
    und = intr.undistort_points(px).reshape(-1, 1, 2)
    K, D = np.eye(3), np.zeros(5)
    ok, rvec, tvec = cv2.solvePnP(obj, und, K, D, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        ok, rvec, tvec = cv2.solvePnP(obj, und, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("solvePnP failed")
    rvec, tvec = cv2.solvePnPRefineLM(obj, und, K, D, rvec, tvec)
    R = cv2.Rodrigues(rvec)[0]
    t = tvec.ravel()
    if R[:, 2] @ t >= 0:
        raise ValueError("PnP: the board's up axis points away from the camera (mirrored labelling)")
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    uv = intr.project(obj @ R.T + t)
    err = np.linalg.norm(uv - px, axis=1)
    return {"T_cam_board": T, "rms_px": float(np.sqrt((err ** 2).mean())), "max_px": float(err.max()),
            "n": int(len(px))}


def T_base_cam(R_cw, t_cw) -> np.ndarray:
    """4x4 camera -> robot base (world) from BoardProjector.cam_pose / board_calibration.cam_pose_world_exact."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.asarray(R_cw, float), np.asarray(t_cw, float).ravel()
    return T


# --------------------------------------------------------------------------- live drift registration
# The wrist camera creeps while the arm holds the watch pose: game_20261210_141147 drifted +0.8 -> +5.8 px over one game
# (~0.5 deg of joint creep; the paper edge, table and floor all moved together). Everything calibrated at the watch pose
# (refined H, rectification maps, the 3D column pixels, the empty-board baseline) then slides off the pieces. A camera
# that moves by a fraction of a degree moves the image by a near-affine map, so the frame is warped back onto the
# calibration pixel grid instead of re-deriving any of those.
#
# Drift is measured against the corner pixels MEASURED in the calibration's own empty-board frames
# (SquareClassifier.registration_ref, stored by --calibrate-empty), so an unmoved camera reads (0, 0). The H / FK
# projection of the corners is only a fallback: a 4-corner-click H sits up to ~2 px off the printed X-junctions
# (calib_20261210_153824: +1.7 px in y) and an FK-only projection ~23 px off, which read as fake drift.
# Pieces on the board pull cornerSubPix off the X-junctions next to them, and such a false lock is persistent (the
# pieces do not move): `--test` at the start position locked dy -6.9 px on 13 of 30 clear corners and shifted h1/h2
# off their squares. So an update needs strong consensus AND may move the drift by at most max_step_px per read.
REGISTRATION = {
    "win_px": 6.0,           # cornerSubPix half window at 1280 px width (scaled with the frame width)
    "rearm_win_px": 12.0,    # after a deliberate arm move (rearm): wider capture range, then refined with win_px
    "inlier_px": 1.5,        # a corner is an inlier within this of the median displacement
    "min_inliers": 18,       # an update needs >= this many agreeing corners ...
    "min_inlier_frac": 0.60,  # ... and >= this fraction of the clear corners measured; else the previous drift is kept
    "affine_min": 8,         # >= this many inliers spanning >= 3 files and >= 3 ranks -> affine, else translation
    "affine_max_dev": 0.03,  # |A - I| bound for the affine part (rotation / scale of a creeping camera are tiny)
    "affine_gain_px": 0.15,  # ... and used only if it lowers the rms by >= this vs translation (no fitted noise)
    "max_step_px": 2.5,      # an update moves the drift by at most this per read (from (0, 0) at the first read):
    #                          creep (0.5 -> 5.7 px over a game) is tracked, a sudden multi-px lock is ignored
    "startup_max_px": 4.0,   # read 0 only (first estimate after reset): up to this step when the consensus is strong,
    "startup_min_inliers": 24,  # ... >= this many agreeing corners
    "startup_min_frac": 0.80,   # ... and >= this fraction of the clear corners (game_20261210_160625 started at
    #                             +3.0 px on 29/29 corners and ran 44 reads uncorrected under the 2.5 px clamp)
    # The same strong consensus also lets a later read step BACK toward the calibration zero by up to startup_max_px
    # (the step must bring the drift >= half its length closer to (0, 0)): in 160625 the +3 px offset went away after
    # read 44, and with the read-0 allowance alone the tracker then held a stale +3 px for the rest of the game.
    # Steps away from zero (or sideways) keep the 2.5 px clamp.
    "jump_report_n": 3,      # the same ignored jump on this many consecutive reads is reported (never applied)
    "deadband_px": 0.25,     # stabilise() leaves the frame untouched below this displacement (no resampling blur)
    "warn_px": 3.0,          # tracker warns once above this
    "max_px": 15.0,          # beyond this the estimate is not applied ('lost': recalibrate)
}


def inner_corners_fr() -> np.ndarray:
    """The 49 inner grid corners (f + 0.5, r + 0.5), f 0..6, r 1..7; index k = (r - 1) * 7 + f."""
    return np.array([(f + 0.5, r + 0.5) for r in range(1, 8) for f in range(7)], float)


def corner_squares(k: int) -> tuple:
    """python-chess indices of the 4 squares around inner corner k."""
    r, f = divmod(int(k), 7)
    return r * 8 + f, r * 8 + f + 1, (r + 1) * 8 + f, (r + 1) * 8 + f + 1


REF_MIN_CORNERS = 40        # a calibration reference needs this many of the 49 inner corners measured


def measure_grid_reference(frames, projector) -> dict:
    """Zero reference of the drift: the pixels of the 49 inner corners in the calibration's EMPTY-board frames
    (median frame). 1) the 7x7 chessboard detector, ordered by the best of its 8 grid symmetries against the
    projection (independent of how far the projection is off); 2) else cornerSubPix from the projected corners, kept
    where three start points converge to the same pixel (< 0.3 px) within 0.35 square. Nothing is applied here.
    -> {"px": 49 x [x, y] | None, "n", "method", "size", "vs_projection_px": {median, max}} ('px' all None if < 40)."""
    frames = frames if isinstance(frames, (list, tuple)) else [frames]
    med = np.median(np.stack([np.asarray(f) for f in frames]), 0).astype(np.uint8)
    gray = cv2.cvtColor(med, cv2.COLOR_BGR2GRAY) if med.ndim == 3 else med
    h, w = gray.shape[:2]
    pred = projector._board_to_px(inner_corners_fr()).astype(np.float32)
    sq = float(np.median(np.linalg.norm(np.diff(pred.reshape(7, 7, 2), axis=1), axis=2)))
    px, ok, method = None, np.zeros(49, bool), "none"
    try:
        c = common.detect_board(gray, (7, 7))
    except Exception:
        c = None
    if c is not None and len(c) == 49:
        best = None
        for perm in common.grid_orderings((7, 7)):
            perm = np.asarray(perm).ravel()
            d = c[perm] - pred
            s = float(np.linalg.norm(d - np.median(d, 0), axis=1).max())
            if best is None or s < best[0]:
                best = (s, perm)
        if best[0] < 0.25 * sq:
            px, ok, method = c[best[1]].astype(np.float32), np.ones(49, bool), "detect_7x7"
    if px is None:
        win = max(3, int(round(0.15 * sq)))
        inside = (pred[:, 0] > win + 4) & (pred[:, 0] < w - win - 5) & (pred[:, 1] > win + 4) & (pred[:, 1] < h - win - 5)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 60, 0.005)
        runs = []
        for off in ((0.0, 0.0), (2.5, 2.5), (-2.5, 2.5)):
            o = pred.copy()
            if inside.any():
                p = (pred[inside] + np.float32(off)).reshape(-1, 1, 2).copy()
                o[inside] = cv2.cornerSubPix(gray, p, (win, win), (-1, -1), crit).reshape(-1, 2)
            runs.append(o)
        ok = inside & (np.linalg.norm(runs[0] - pred, axis=1) < 0.35 * sq)
        for r in runs[1:]:
            ok &= np.linalg.norm(runs[0] - r, axis=1) < 0.3
        px, method = runs[0], f"subpix_converged(win {win})"
    n = int(ok.sum())
    d = (px - pred)[ok]
    out = {"n": n, "method": method, "size": [int(w), int(h)],
           "vs_projection_px": ({"median": np.round(np.median(d, 0), 2).tolist(),
                                 "max": round(float(np.linalg.norm(d, axis=1).max()), 2)} if n else None)}
    out["px"] = ([[round(float(x), 3), round(float(y), 3)] if k else None for (x, y), k in zip(px, ok)]
                 if n >= REF_MIN_CORNERS else [None] * 49)
    return out


def reference_array(reg_ref: dict | None, size=None):
    """(49, 2) float32 corner pixels (NaN = not measured) from a measure_grid_reference() dict, scaled to `size`;
    None if there is no usable reference."""
    if not reg_ref or sum(p is not None for p in reg_ref.get("px") or []) < REF_MIN_CORNERS:
        return None
    a = np.array([[np.nan, np.nan] if p is None else p for p in reg_ref["px"]], np.float32)
    if size is not None and reg_ref.get("size") and int(size[0]) != int(reg_ref["size"][0]):
        a = a * np.float32(float(size[0]) / float(reg_ref["size"][0]))
    return a


class GridRegistration:
    """Image drift of the board since calibration, measured on the X-junctions of inner corners the caller knows to
    be clear (all 4 squares empty, nothing overhanging them).

    estimate(gray, idx) -> M (2x3): calibration pixel -> current pixel; translation, or an affine fit when >= 8
    corners spread over >= 3 files and ranks. stabilise(frame) warps the current frame back onto the calibration pixel
    grid, so the projector, rectification maps, column pixels and baselines are used unchanged. Pure (no camera).

    ref: (49, 2) corner pixels measured in the calibration frames (NaN = not measured), e.g.
    SquareClassifier.registration_ref(size); default: projector.registration_ref if set, else the projection of the
    corners (exact for a synthetic render, biased for a clicked / FK projection: ref_source 'projection')."""

    def __init__(self, projector, cfg: dict | None = None, ref=None):
        self.cfg = {**REGISTRATION, **(cfg or {})}
        proj_ref = projector._board_to_px(inner_corners_fr()).astype(np.float32)      # (49, 2) projected corners
        if ref is None:
            ref = getattr(projector, "registration_ref", None)
        if ref is not None:
            ref = np.asarray(ref, np.float32).reshape(49, 2)
            self.ref_ok = np.isfinite(ref).all(1)
            self.ref = np.where(self.ref_ok[:, None], ref, proj_ref).astype(np.float32)
            self.ref_source = "calibration"
        else:
            self.ref, self.ref_ok, self.ref_source = proj_ref, np.ones(49, bool), "projection"
        self.size = tuple(int(v) for v in projector.size)
        k = self.size[0] / 1280.0
        self.win = max(3, int(round(self.cfg["win_px"] * k)))
        self.rearm_win = max(self.win, int(round(self.cfg["rearm_win_px"] * k)))
        self.centre = self.ref.mean(0)
        self.reset()

    def reset(self):
        """Back to the calibration reference: drift (0, 0)."""
        self.M = np.float32([[1, 0, 0], [0, 1, 0]])
        self.have = False
        self.lost = False
        self.reads = 0                  # estimate() calls since reset(); read 0 gets the start-up allowance
        self._pending = None            # (shift, count) of an ignored jump: reported after jump_report_n agreeing reads
        self._rearm = False             # next estimate: wide window, step up to max_px (the arm was moved on purpose)
        self.last: dict = {"ok": False, "dx": 0.0, "dy": 0.0, "model": None, "n": 0, "reason": "no estimate yet"}

    def rearm(self):
        """The arm moved away and back on purpose (Tier 2, move_to_watch, joints re-validated off the calibrated pose):
        the next accepted read may move the drift by up to max_px (wide window), with the same consensus gate. Every
        other read moves it by at most max_step_px."""
        self._rearm, self._pending = True, None

    @staticmethod
    def _apply(M, pts) -> np.ndarray:
        return cv2.transform(np.asarray(pts, np.float32).reshape(-1, 1, 2), np.asarray(M, np.float32)).reshape(-1, 2)

    def shift_px(self, M=None) -> np.ndarray:
        """Displacement of the board centre under M (default: the current estimate)."""
        return self._apply(self.M if M is None else M, self.centre[None])[0] - self.centre

    def _subpix(self, g, pts, win):
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 40, 0.01)
        return cv2.cornerSubPix(g, pts.reshape(-1, 1, 2).astype(np.float32).copy(), (win, win), (-1, -1),
                                crit).reshape(-1, 2)

    def estimate(self, gray, idx) -> dict:
        """Update the estimate from the corners `idx` (indices into inner_corners_fr). An update needs >= min_inliers
        corners agreeing within inlier_px AND >= min_inlier_frac of the clear corners measured, and may move the drift
        by at most max_step_px (max_px after rearm(); startup_max_px on read 0 when >= startup_min_inliers corners and
        >= startup_min_frac agree: a real start-up offset, and with the same consensus on a later read when the step goes
        back toward the calibration zero by >= half its length). Anything else keeps the previous accepted drift (ok False,
        reason set; jump / jump_px / jump_persistent for an ignored step). Returns the summary dict (also .last)."""
        c = self.cfg
        g = gray if gray.ndim == 2 else cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        idx = np.array(sorted({int(i) for i in idx if self.ref_ok[int(i)]}), int)
        rearm = self._rearm
        first = self.reads == 0
        self.reads += 1
        need = int(c["min_inliers"])
        out = {"ok": False, "n_clear": int(len(idx)), "n": 0, "model": None, "ref": self.ref_source}

        def hold(reason, **kw):
            d = self.shift_px()
            self.last = {**out, **kw, "ok": False, "reason": reason, "dx": round(float(d[0]), 2),
                         "dy": round(float(d[1]), 2), "held": self.have}
            return self.last

        if len(idx) < need:
            return hold(f"{len(idx)} clear corners (< {need})")
        h, w = g.shape[:2]
        win = self.rearm_win if rearm else self.win
        pred = self._apply(self.M, self.ref[idx])
        inside = ((pred[:, 0] > win + 2) & (pred[:, 0] < w - win - 3) & (pred[:, 1] > win + 2)
                  & (pred[:, 1] < h - win - 3))
        idx, pred = idx[inside], pred[inside]
        out["n_clear"] = int(len(idx))
        if len(idx) < need:
            return hold(f"{len(idx)} clear corners inside the frame (< {need})")
        found = self._subpix(g, pred, win)
        if rearm:                                   # second pass with the normal window around the coarse estimate
            med = np.median(found - self.ref[idx], 0)
            found = self._subpix(g, self.ref[idx] + med, self.win)
        src = self.ref[idx]
        disp = found - src
        med = np.median(disp, 0)
        inl = np.linalg.norm(disp - med, axis=1) < c["inlier_px"]
        n_in, frac = int(inl.sum()), float(inl.mean())
        if n_in < need or frac < c["min_inlier_frac"]:
            return hold(f"weak consensus: {n_in} of {len(idx)} clear corners agree on ({med[0]:+.1f}, {med[1]:+.1f}) px "
                        f"(needs >= {need} and >= {c['min_inlier_frac']:.0%}): previous drift kept", n=n_in,
                        candidate=[round(float(med[0]), 2), round(float(med[1]), 2)])
        s, d = src[inl], found[inl]
        t = (d - s).mean(0)
        M = np.float32([[1, 0, t[0]], [0, 1, t[1]]])
        model = "translation"
        rms = float(np.sqrt(((self._apply(M, s) - d) ** 2).sum(1).mean()))
        fr = inner_corners_fr()[idx[inl]]
        if inl.sum() >= c["affine_min"] and len(np.unique(fr[:, 0])) >= 3 and len(np.unique(fr[:, 1])) >= 3:
            A, mask = cv2.estimateAffine2D(s, d, method=cv2.RANSAC, ransacReprojThreshold=1.0)
            if (A is not None and int(mask.sum()) >= c["affine_min"]
                    and float(np.abs(A[:, :2] - np.eye(2)).max()) <= c["affine_max_dev"]):
                A = A.astype(np.float32)
                rms_a = float(np.sqrt(((self._apply(A, s) - d) ** 2).sum(1).mean()))
                if rms - rms_a >= c["affine_gain_px"]:
                    M, model, rms = A, "affine", rms_a
        new, old = self.shift_px(M), self.shift_px()
        out.update(n=n_in, model=model, rms=round(rms, 3))
        step = float(np.linalg.norm(new - old))
        limit = float(c["max_px"] if rearm else c["max_step_px"])
        strong = n_in >= int(c["startup_min_inliers"]) and frac >= float(c["startup_min_frac"])
        if not rearm and strong and float(c["startup_max_px"]) > limit:
            if first:
                limit = float(c["startup_max_px"])  # read 0 with strong consensus: a real start-up offset
                out["startup"] = True
            elif float(np.linalg.norm(old)) - float(np.linalg.norm(new)) >= 0.5 * step:
                limit = float(c["startup_max_px"])  # back toward the calibration zero (an offset that went away)
                out["toward_zero"] = True
        if step > limit:            # never applied: a real step needs rearm() (deliberate move) or recalibration
            p = self._pending
            n_agree = p[1] + 1 if p is not None and np.linalg.norm(new - p[0]) <= c["inlier_px"] else 1
            self._pending = (new, n_agree)
            return hold(f"jump {step:.1f} px > {limit:g} px in one read (to ({new[0]:+.1f}, {new[1]:+.1f})): ignored",
                        jump=True, jump_px=round(step, 2), jump_reads=n_agree,
                        jump_persistent=n_agree >= int(c["jump_report_n"]),
                        candidate=[round(float(new[0]), 2), round(float(new[1]), 2)])
        self._pending = None
        if float(np.linalg.norm(new)) > c["max_px"]:
            self.lost = True
            return hold(f"drift {np.linalg.norm(new):.1f} px > {c['max_px']}: camera moved, recalibrate", lost=True)
        self.M, self.have, self.lost, self._rearm = M, True, False, False
        self.last = {**out, "ok": True, "reason": None, "dx": round(float(new[0]), 2), "dy": round(float(new[1]), 2)}
        return self.last

    def stabilise(self, frame) -> np.ndarray:
        """The frame resampled onto the calibration pixel grid; the frame itself when the estimate moves no pixel by
        deadband_px or more (no resampling blur at ~zero drift)."""
        if not self.have:
            return frame
        h, w = frame.shape[:2]
        box = np.float32([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]])
        if float(np.linalg.norm(self._apply(self.M, box) - box, axis=1).max()) < self.cfg["deadband_px"]:
            return frame
        return cv2.warpAffine(frame, self.M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)

    def summary(self) -> dict:
        d = self.shift_px()
        out = {"dx": round(float(d[0]), 2), "dy": round(float(d[1]), 2), "model": self.last.get("model"),
               "n": self.last.get("n", 0), "n_clear": self.last.get("n_clear", 0), "ok": bool(self.last.get("ok")),
               "lost": self.lost, "ref": self.ref_source}
        if not out["ok"]:
            out["reason"] = self.last.get("reason")
        return out


# --------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--live", action="store_true", help="grab a frame from the wrist camera")
    src.add_argument("--image", help="use a saved frame")
    ap.add_argument("--joints-json", help="JSON with 'joints' (e.g. a Phase 2C capture.json) for --image")
    ap.add_argument("--res", help="WxH for --live (default runtime 1280x720)")
    ap.add_argument("--no-serial", action="store_true", help="never read the follower; use watch_pose.json")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--refine", action="store_true", help="try automatic 7x7 corner refinement")
    g.add_argument("--click-refine", action="store_true", help="refine from 4 clicked outer corners")
    ap.add_argument("--show", action="store_true", help="show the overlay in a window")
    ap.add_argument("--pose", default="watch_pose", help="poses.yaml entry (watch_pose / verify_pose) used as the "
                                                         "joint fallback and by --save-pose")
    ap.add_argument("--save-pose", action="store_true", help="--live: store the read-only joint read as poses.yaml:POSE")
    args = ap.parse_args()

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise SystemExit(f"cannot read {args.image}")
        size = (frame.shape[1], frame.shape[0])
        if args.joints_json:
            q6, qsrc = np.array(json.loads(Path(args.joints_json).read_text())["joints"], float), args.joints_json
        else:
            q6, qsrc = cvn.get_joints(no_serial=True, pose=args.pose)
    else:
        size = cvn.parse_size(args.res)
        q6, qsrc = cvn.get_joints(args.no_serial, pose=args.pose)
        if args.save_pose:
            if not qsrc.startswith("follower"):
                raise SystemExit("--save-pose needs a live read-only joint read (drop --no-serial; free the port)")
            cvn.save_pose(args.pose, q6, "board_projector.py --save-pose")
        cap, _ = cvn.open_vision_camera(size)
        try:
            frame, _ = cvn.average_frames(cap, 5)
        finally:
            cap.release()
    print(f"joints ({qsrc}): {np.round(q6, 2).tolist()}  frame {size[0]}x{size[1]}", flush=True)
    proj = BoardProjector(q6=q6, size=size)
    if args.refine:
        proj.refine_with_corners(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    elif args.click_refine:
        proj.click_refine(frame)
    od = cvn.out_dir("projector")
    cv2.imwrite(str(od / "frame.png"), frame)
    vis = proj.draw(frame)
    cv2.imwrite(str(od / "overlay.jpg"), vis)
    (od / "projector.json").write_text(json.dumps(proj.to_dict(), indent=2))
    print(f"overlay: {common.rel(od / 'overlay.jpg')}  (grey = FK, green = refined, orange = inner crop boxes)", flush=True)
    if args.show:
        cv2.namedWindow("board projector", cv2.WINDOW_NORMAL)
        cv2.imshow("board projector", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
