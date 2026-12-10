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
  FK (default, refined=False)           board_poses.json + joints -> pixels.
  refined (H set)                       a board-plane homography H: (f, r) -> UNDISTORTED normalised camera
                                        coordinates, then the lens model re-applies distortion (k1 = +0.20 here, so a
                                        raw-pixel homography would bend). Resolution-independent. Sources:
      refine_with_corners(gray)         automatic 7x7 inner-corner detection (often fails on the designer sheet's
                                        outlined squares -> clean fallback to FK)
      refine_with_four_corners(px)      4 clicked outer corners (same order as Phase 2C: h8, a8, a1, h1 for black)
  H is only used while the joints stay within 0.3 deg of the pose it was measured at.
  3D (board_to_pixel(x, y, z_mm), camera_in_board()): points ABOVE the sheet (piece bodies). Refined: metric plane pose
  from the planar decomposition of H with the nominal square size (no FK error at z = 0); else FK.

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
        f = np.asarray(f, float)
        r = np.asarray(r, float)
        if self.orientation == "white":
            nom = np.stack([self.gap + (r - 0.5) * self.S, (3.5 - f) * self.S], -1)
        else:
            nom = np.stack([self.gap + (8.5 - r) * self.S, (f - 3.5) * self.S], -1)
        return ((nom - self.bc) * self.scale) @ self.R2.T + self.bc + self.dxy

    def board_point(self, f, r, z: float = 0.0) -> np.ndarray:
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
        ok = self.H_q6 is None or np.abs(self.q6[:5] - self.H_q6[:5]).max() <= H_JOINT_TOL_DEG
        if not ok and not self._warned_stale:
            print("WARNING: joints differ from the refined pose by > 0.3 deg: using FK projection", flush=True)
            self._warned_stale = True
        return ok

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
                H = self.H / self.H[2, 2]
                lam = 0.5 * (np.linalg.norm(H[:, 0]) + np.linalg.norm(H[:, 1])) / S_mm
                Pf, Pr, P0 = H[:, 0] / lam, H[:, 1] / lam, H[:, 2] / lam
                if P0[2] + 3.5 * Pf[2] + 4.5 * Pr[2] < 0:            # sign of H: the board lies in front of the camera
                    Pf, Pr, P0 = -Pf, -Pr, -P0
                n = np.cross(Pf, Pr)
                n /= np.linalg.norm(n)
            else:
                def cam(f, r):
                    return (self.board_point(f, r) - self.t_cw) @ self.R_cw * 1000.0
                P0 = cam(0.0, 0.0)
                Pf, Pr = cam(1.0, 0.0) - P0, cam(0.0, 1.0) - P0
                n = np.array([0.0, 0.0, 1.0]) @ self.R_cw                  # world up in the camera frame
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

    def refine_with_corners(self, gray) -> bool:
        """Automatic refinement from the empty board's 7x7 inner corners. Never corrupts H: on < 40 corners it logs a
        notice and keeps the current (FK or previously refined) projection."""
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        if gray.shape[::-1] != self.size:
            print(f"refine_with_corners: frame {gray.shape[1]}x{gray.shape[0]} != projector {self.size}: skipped", flush=True)
            return False
        c = common.detect_board(gray, (7, 7))
        n = 0 if c is None else len(c)
        if n < 40:
            print(f"7x7 auto-detect failed on this board (n={n}): keeping "
                  f"{'refined' if self.refined else 'FK'} projection", flush=True)
            self.refine_info = dict(self.refine_info, auto_detect_corners=n)
            return False
        fr_pred = np.array([(f + 0.5, r + 0.5) for r in range(1, 8) for f in range(7)], float)
        uv_pred = self.fk_board_to_px(fr_pred)
        d = np.linalg.norm(c[:, None, :] - uv_pred[None, :, :], axis=2)
        nn = d.argmin(1)
        sq_px = float(np.median(np.linalg.norm(np.diff(uv_pred[:7], axis=0), axis=1)))
        good = (d[np.arange(len(c)), nn] < 0.4 * sq_px)
        if len(set(nn[good])) < good.sum() or good.sum() < 40:
            print(f"7x7 corners do not match the FK prediction uniquely ({int(good.sum())} matched): keeping FK", flush=True)
            return False
        src = fr_pred[nn[good]]
        dst = self.intr.undistort_points(c[good])
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 2.0 / self.intr.K[0, 0])
        if H is None or inl.sum() < 40:
            print("homography fit failed: keeping FK", flush=True)
            return False
        fk_res = float(np.sqrt(((uv_pred[nn[good]] - c[good]) ** 2).sum(1).mean()))
        self._set_H(H, "auto_7x7", {"auto_detect_corners": n, "inliers": int(inl.sum()), "fk_vs_detected_rms_px": fk_res})
        rt = self._board_to_px(src) - c[good]
        self.refine_info["roundtrip_rms_px"] = float(np.sqrt((rt ** 2).sum(1).mean()))
        print(f"refined from {n} inner corners: FK was off by {fk_res:.2f} px rms; "
              f"homography rms {self.refine_info['roundtrip_rms_px']:.2f} px", flush=True)
        return True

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
                "orientation": self.orientation, "refined": self.refined, "refine_source": self.refine_source,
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
