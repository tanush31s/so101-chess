#!/usr/bin/env python3
"""Vision-first board setup (Phase 3): from an empty sheet to a verified 64/64 baseline in one command.

    source custom/config/.env
    PYTHONPATH=upstream/so101-chess:custom python custom/scripts/setup_board.py [--release-torque] [--keep-exposure]
                                                                               [--target-light-L LO HI] [--frames N]
    PYTHONPATH=upstream/so101-chess:custom python custom/scripts/setup_board.py --reanchor [--fen FEN]

Full setup (EMPTY board first):
  0. --release-torque only: type RELEASE (support the arm) -> follower torque off, so the arm can be posed by hand.
  1. Preview: live 7x7 lattice found independently of FK (board_projector.detect_lattice / lattice_check /
     label_lattice), a1 / h8 labels, the 81 grid corners' margin to the frame edge (>= 15 px), clipped pixels and the
     light squares' L*. R takes the other 0/180 deg labelling, Q quits, Enter accepts: torque is engaged at the PRESENT
     pose (Goal = Present: no motion; arm_motion.LeRobotBus), the joints are read and must be >= 5 deg inside their
     calibrated ranges. The port is closed with torque kept.
  2. Exposure sweep (--keep-exposure: camera.yaml values as they are): binary search of exposure_time_absolute for the
     largest value whose light-square median L* stays <= the top of the band (default 62-68) with < 0.5 % clipped
     board pixels; locked manual and read back (must verify).
  3. Baseline, all in memory: 5 empty frames -> lattice -> 49-corner solvePnP (board_poses.json session with
     T_base_board) -> pre-flight -> empty baseline (3d_column) -> the starting position (6 frames): the pieces decide
     0 vs 180 deg (relabelled automatically; 90 / 270 refused) -> trained -> self-test on fresh frames, loaded exactly
     as the tracker loads it. 64/64 required: R re-captures the starting position, Q aborts.
  4. Only after 64/64: the old files are backed up to custom/vision/output/setup_<ts>/backup/, then written atomically
     (temp + os.replace): empty_board_baseline.json / .npz, board_poses.json, poses.yaml:watch_pose and camera.yaml
     vision_controls (in place, comments kept). Quitting or failing at any earlier point writes nothing to
     custom/config/.

--reanchor [--fen FEN] (pieces may stay on the board; FEN default: the starting position): the camera / arm moved a
little or the light changed since the baseline. Torque is engaged at the present pose, the baseline's own camera
controls are re-applied, and the inner corners no piece hides (height-aware parallax shadows of FEN) are measured
(>= 12 agreeing corners and >= 60 %, at most 15 px). The refined H is moved by the affine fitted on those corners, the
drift zero reference, the column pixels and the board pose (PnP) follow, and the photometric anchor (gain, offset of
the light now vs the baseline) is fitted on the clean empty squares. The result must read FEN 64/64 before anything is
written (same backup + atomic writes; poses.yaml:watch_pose is updated when the joints moved > 0.3 deg).

Torque is never disabled by this script except by --release-torque + typed RELEASE before the preview.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import chess
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent / "vision", HERE.parent / "calibration"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import common_vision as cvn  # noqa: E402
import board_projector as bp  # noqa: E402
import square_classifier as sqc  # noqa: E402

SETUP = {
    "light_L": (62.0, 68.0),        # target band of the light squares' median L* (the sweep aims at its top)
    "max_clip": 0.005,              # fraction of board pixels with any channel >= sqc.CLIP_U8
    "exposure_range": (50, 600),    # exposure_time_absolute search range
    "exposure_tol": 4,              # binary search stops when the bracket is this narrow
    "edge_margin_px": 15.0,         # the 81 grid corners >= this far inside the frame (at 1280 px width)
    "joint_margin_deg": 5.0,        # watch pose: every joint >= this inside its calibrated range
    "empty_frames": 5, "start_frames": 6, "test_frames": 3,
    "frame_gap_s": 0.08,
    "reanchor_min_inliers": 12,     # --reanchor: agreeing clear corners needed ...
    "reanchor_min_frac": 0.60,      # ... and this fraction of the clear corners measured
    "reanchor_max_px": 15.0,        # larger moves: run the full setup
    "reanchor_affine_max_dev": 0.05,  # |A - I| bound of the normalised-coordinate affine (else translation only)
    "reanchor_max_rms_px": 1.5,     # measured corners vs the moved H
    "pose_moved_deg": 0.3,          # watch_pose is rewritten when the joints moved more than this
}
WIN = "setup_board (R flip 0/180, Enter accept, Q quit)"


class SetupAbort(Exception):
    """The user quit: nothing was written to custom/config/."""


class SetupError(Exception):
    """The setup cannot continue: nothing was written to custom/config/."""


@dataclasses.dataclass
class SetupPaths:
    baseline: Path
    board_poses: Path
    poses_yaml: Path
    camera_yaml: Path
    out_root: Path

    @classmethod
    def default(cls) -> "SetupPaths":
        return cls(cvn.BASELINE_JSON, cvn.BOARD_POSES_JSON, cvn.POSES_YAML, common.CONFIG / "camera.yaml", cvn.OUT)


# --------------------------------------------------------------------------- hardware adapters (lazy, injectable)
class CvCamera:
    """The wrist camera: grab() a fresh frame, apply(locked) manual controls with readback (record['verified'])."""

    def __init__(self, cap, dev):
        self.cap, self.dev = cap, dev

    @classmethod
    def open(cls, size) -> "CvCamera":
        return cls(common.open_camera(tuple(size)), common.camera_device())

    def grab(self) -> np.ndarray:
        f = common.grab(self.cap, flush=3)
        if f is None:
            raise SetupError("the camera returned no frame")
        return f

    def apply(self, locked: dict) -> dict:
        return cvn.apply_vision_controls(self.cap, self.dev, locked)

    def release(self):
        self.cap.release()


class FollowerArm:
    """read_joints(): read-only (torque untouched). lock_here(): torque on at the PRESENT pose (Goal = Present, no
    motion), joints read, port closed with torque kept. release(): torque off (only after a typed RELEASE)."""

    def read_joints(self) -> np.ndarray:
        import board_calibration as bc
        return bc.read_follower_joints(keep_torque=True)

    def lock_here(self) -> np.ndarray:
        import arm_motion
        bus = arm_motion.LeRobotBus()
        try:
            return bus.read()
        finally:
            bus.close(release_torque=False)

    def release(self):
        import board_calibration as bc
        bc.release_follower_torque()


class ConsoleUI:
    def say(self, msg: str):
        print(msg, flush=True)

    def ask(self, prompt: str) -> str:
        return input(prompt)

    def show(self, name: str, img):
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.imshow(name, img)
        cv2.waitKey(1)                         # paint now (also between prompts)

    def key(self, ms: int = 30):
        k = cv2.waitKey(ms) & 0xFF
        if k == 255:
            return None
        return {13: "enter", 10: "enter", 27: "q"}.get(k, chr(k).lower())

    def close(self):
        cv2.destroyAllWindows()


# --------------------------------------------------------------------------- helpers
def _median(frames) -> np.ndarray:
    return np.median(np.stack(frames), 0).astype(np.uint8)


def _gray(img) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def _tmp(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


def stage_classifier(base: dict, arr: dict, path: Path) -> list:
    """Write the baseline json + npz to temp files next to `path`. -> [(tmp, final), ...] for os.replace."""
    path = Path(path)
    npz = path.with_suffix(".npz")
    tj, tn = _tmp(path), _tmp(npz)
    tj.write_text(json.dumps(base, indent=1, default=_jsonable))
    with open(tn, "wb") as fh:                                   # a file object: np.savez adds no '.npz' suffix
        np.savez_compressed(fh, **arr)
    return [(tn, npz), (tj, path)]


def stage_json(doc: dict, path: Path) -> list:
    path = Path(path)
    t = _tmp(path)
    t.write_text(json.dumps(doc, indent=2, default=_jsonable))
    return [(t, path)]


class SetupWizard:
    def __init__(self, cam, arm, ui, paths: SetupPaths | None = None, size=None, cfg: dict | None = None,
                 sleep=time.sleep, limit_check=None, intr=None):
        self.cam, self.arm, self.ui = cam, arm, ui
        self.paths = paths or SetupPaths.default()
        self.size = tuple(int(v) for v in (size or cvn.DEFAULT_SIZE))
        self.cfg = {**SETUP, **(cfg or {})}
        self.sleep = sleep
        self.intr = intr or common.load_intrinsics(self.size)
        bcfg = common.load_yaml("board.yaml")
        self.square_mm = float(bcfg.get("square_size_mm", 30.0))
        self.board_z_m = float(bcfg.get("board_height_mm", 0.0)) / 1000.0
        self.orientation_cfg = str(bcfg.get("orientation", "black")).lower()
        self._limit_check = limit_check
        self._scene = None
        self._prior_cache: dict = {}
        self.run_dir: Path | None = None
        self.report: dict = {}

    # ------------------------------------------------------------------ small pieces
    def _new_run_dir(self, kind: str) -> Path:
        d = Path(self.paths.out_root) / f"{kind}_{time.strftime('%Y%m%d_%H%M%S')}"
        k = 1
        while d.exists():
            d = Path(self.paths.out_root) / f"{kind}_{time.strftime('%Y%m%d_%H%M%S')}_{k}"
            k += 1
        d.mkdir(parents=True)
        self.run_dir = d
        return d

    def frames(self, n: int) -> list:
        out = []
        for k in range(int(n)):
            out.append(self.cam.grab())
            if k + 1 < n:
                self.sleep(self.cfg["frame_gap_s"])
        return out

    def limit_check(self, q6) -> list:
        if self._limit_check is not None:
            return list(self._limit_check(q6))
        import board_calibration as bc
        return bc.joint_limit_warnings(q6, self.cfg["joint_margin_deg"])

    def _read_joints_prior(self):
        try:
            return np.asarray(self.arm.read_joints(), float)
        except Exception as e:  # noqa: BLE001 -- only the FK direction vote needs it
            self.ui.say(f"note: no joint read for the FK direction prior ({type(e).__name__}: {e})")
            return None

    def _fk_prior(self, q6):
        """FK prediction of the 49 inner corners from the current board_poses.json (direction vote only)."""
        p = Path(self.paths.board_poses)
        if q6 is None or not p.exists():
            return None
        key = tuple(np.round(np.asarray(q6, float), 3))
        if key not in self._prior_cache:
            try:
                doc = json.loads(p.read_text())
                proj = bp.BoardProjector(q6=q6, size=self.size, poses=doc, intr=self.intr, verbose=False)
                self._prior_cache[key] = proj.fk_board_to_px(bp.inner_corners_fr())
            except (Exception, SystemExit):  # noqa: BLE001
                self._prior_cache[key] = None
        return self._prior_cache[key]

    def lattice(self, frame, q6=None, flip: bool = False, fast: bool = False) -> dict:
        """FK-independent 7x7 lattice of an empty board (labels: FK direction, else camera side; flip: the other)."""
        g = _gray(frame)
        c = bp.detect_lattice(g, fast=fast)
        if c is None:
            return {"ok": False, "reason": "7x7 inner corners not found (board empty and fully in view?)"}
        good, m = bp.lattice_check(c, self.intr)
        if not good:
            return {"ok": False, "reason": f"not a regular 7x7 lattice ({m['why']})"}
        lab = bp.label_lattice(c, self.intr, g, prior_uv=self._fk_prior(q6), flip=flip, side=self.orientation_cfg,
                               square_mm=self.square_mm)
        lab.setdefault("info", {})["lattice_check"] = m
        return lab

    def _H_px(self, H, fr) -> np.ndarray:
        fr = np.asarray(fr, float).reshape(-1, 2)
        hom = np.column_stack([fr, np.ones(len(fr))]) @ np.asarray(H, float).T
        return self.intr.project(np.column_stack([hom[:, :2] / hom[:, 2:3], np.ones(len(fr))]))

    def grid_margin(self, H) -> float:
        """Smallest distance of the 81 grid corners to the frame edge (px)."""
        fs, rs = np.meshgrid(np.arange(9) - 0.5, np.arange(9) + 0.5, indexing="ij")
        g = self._H_px(H, np.column_stack([fs.ravel(), rs.ravel()]))
        w, h = self.size
        return float(np.min([g[:, 0], g[:, 1], w - 1 - g[:, 0], h - 1 - g[:, 1]]))

    def board_mask(self, H) -> np.ndarray:
        outer = self._H_px(H, [(-0.5, 0.5), (7.5, 0.5), (7.5, 8.5), (-0.5, 8.5)])
        m = np.zeros((self.size[1], self.size[0]), np.uint8)
        cv2.fillConvexPoly(m, np.round(outer).astype(np.int32), 1)
        return m.astype(bool)

    def light_stats(self, frame, H) -> dict:
        """Median L* of the light / dark square centres and the clipped fraction of the board pixels."""
        L = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32) * np.float32(100.0 / 255.0)
        sq = bp.square_grey(L, self.intr, H)
        clip = float((frame >= sqc.CLIP_U8).any(-1)[self.board_mask(H)].mean())
        return {"light_L": round(float(np.nanmedian(sq[sqc.LIGHT])), 2),
                "dark_L": round(float(np.nanmedian(sq[~sqc.LIGHT])), 2), "clip": round(clip, 5)}

    def _session(self, px, q6, fr=None, method: str = "lattice_7x7_pnp") -> dict:
        """A board_poses.json session (49-corner PnP -> T_base_board, legacy 2D fields, soft-gate warnings)."""
        import board_calibration as bc
        if self._scene is None:            # the session needs the scene config only (board_gap / board_centre), the
            import chess_sim.config as C   # same one BoardProjector uses: no MuJoCo scene is built or written
            self._scene = SimpleNamespace(cfg=C.DEFAULT_CONFIG)
        R_cw, t_cw = bc.cam_pose_world_exact(np.asarray(q6, float))
        fr = bp.inner_corners_fr() if fr is None else fr
        s = bc.board_session(px, fr, q6, self.intr, self.square_mm / 1000.0, self.board_z_m, self._scene,
                             self.orientation_cfg, R_cw, t_cw, method=method)
        s["source"] = f"setup_board.py: {s['source']}"
        return s

    # ------------------------------------------------------------------ 1. preview + torque lock
    def _draw_preview(self, frame, lab, margin, stats, need, msg) -> np.ndarray:
        vis = frame.copy()
        fs = vis.shape[1] / 1280.0
        if lab.get("ok"):
            good = margin is not None and margin >= need
            col = (0, 220, 0) if good else (0, 0, 255)
            outer = self._H_px(lab["H"], [(-0.5, 0.5), (7.5, 0.5), (7.5, 8.5), (-0.5, 8.5)])
            cv2.polylines(vis, [np.round(outer).astype(np.int32)], True, col, 2, cv2.LINE_AA)
            for x, y in lab["px"]:
                cv2.circle(vis, (int(round(x)), int(round(y))), 3, col, -1, cv2.LINE_AA)
            for name, fr in (("a1", (0, 1)), ("h1", (7, 1)), ("a8", (0, 8)), ("h8", (7, 8))):
                u, v = self._H_px(lab["H"], [fr])[0]
                cv2.putText(vis, name, (int(u) - 12, int(v) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * fs + 0.2,
                            (255, 0, 255), 2, cv2.LINE_AA)
            info = lab.get("info", {})
            text = (f"lattice OK ({info.get('chosen_by')})  margin {margin:.0f} px (>= {need:.0f})  "
                    f"clip {stats['clip'] * 100:.2f} %  light L* {stats['light_L']:.1f}")
        else:
            text = f"no lattice: {lab.get('reason')}"
        for k, line in enumerate([text, msg] if msg else [text]):
            cv2.putText(vis, line, (10, int(28 * fs) + k * int(28 * fs)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * fs + 0.1,
                        (0, 255, 255), 2, cv2.LINE_AA)
        return vis

    def preview(self, flip: bool = False) -> dict:
        """Live lattice overlay until Enter accepts: torque on at the present pose, joints in range.
        -> {q6, flip, frame, lattice}."""
        q_prior = self._read_joints_prior()
        need = self.cfg["edge_margin_px"] * self.size[0] / 1280.0
        self.ui.say("PREVIEW: the whole sheet must be in view with the 7x7 lattice found. R = other 0/180 deg "
                    "labelling, Enter = accept (engages torque at the present pose, no motion), Q = quit")
        msg = ""
        while True:
            frame = self.cam.grab()
            lab = self.lattice(frame, q_prior, flip=flip, fast=True)
            margin = self.grid_margin(lab["H"]) if lab.get("ok") else None
            stats = self.light_stats(frame, lab["H"]) if lab.get("ok") else None
            self.ui.show(WIN, self._draw_preview(frame, lab, margin, stats, need, msg))
            k = self.ui.key(30)
            if k == "q":
                raise SetupAbort("quit in the preview")
            if k == "r":
                flip = not flip
                msg = f"labelling flipped ({'180' if flip else '0'} deg vs the vote)"
                continue
            if k != "enter":
                continue
            if not lab.get("ok"):
                msg = f"not accepted: {lab.get('reason')}"
                self.ui.say(msg)
                continue
            if margin < need:
                msg = f"not accepted: a grid corner is {margin:.0f} px from the frame edge (needs >= {need:.0f})"
                self.ui.say(msg)
                continue
            q6 = np.asarray(self.arm.lock_here(), float)
            warn = self.limit_check(q6)
            if warn:
                msg = "not accepted: " + "; ".join(warn)
                self.ui.say(msg + " -- torque is ON: quit (Q) and re-run with --release-torque to re-pose")
                continue
            self.ui.say(f"watch pose locked (torque on, holding): {np.round(q6, 2).tolist()}")
            return {"q6": q6, "flip": flip, "frame": frame, "lattice": lab}

    # ------------------------------------------------------------------ 2. exposure
    def base_controls(self) -> dict:
        import yaml
        vc = (yaml.safe_load(Path(self.paths.camera_yaml).read_text()) or {}).get("vision_controls") or {}
        return {"exposure_time_absolute": int(vc.get("exposure_time_absolute", 210)),
                "white_balance_temperature": int(vc.get("white_balance_temperature", 4600)),
                "gain": int(vc.get("gain", 15)), "gamma": int(vc.get("gamma", 135)),
                "backlight_compensation": int(vc.get("backlight_compensation", 0))}

    def _measure(self, locked, H, e=None) -> tuple:
        want = dict(locked) if e is None else dict(locked, exposure_time_absolute=int(e))
        rec = self.cam.apply(want)
        st = self.light_stats(_median(self.frames(3)), H)
        st.update(exposure=int(want["exposure_time_absolute"]), verified=bool(rec.get("verified")))
        return st, rec

    def exposure_sweep(self, H, band=None, keep: bool = False) -> dict:
        """-> {locked (applied + read-back record), values (camera.yaml vision_controls to write, None if kept),
        stats, trials, warnings}."""
        lo_L, hi_L = (float(v) for v in (band or self.cfg["light_L"]))
        locked = self.base_controls()
        warnings, trials = [], []
        if keep:
            st, rec = self._measure(locked, H)
            values = None
        else:
            max_clip = self.cfg["max_clip"]

            def ok(s):
                return s["light_L"] <= hi_L and s["clip"] < max_clip

            def meas(e):
                s, _ = self._measure(locked, H, e)
                trials.append(s)
                self.ui.say(f"  exposure {e:4d}: light squares L* {s['light_L']:.1f}, dark L* {s['dark_L']:.1f}, "
                            f"clipped {s['clip'] * 100:.2f} %")
                return s

            e_lo, e_hi = (int(v) for v in self.cfg["exposure_range"])
            self.ui.say(f"exposure sweep: largest exposure_time_absolute in {e_lo}..{e_hi} with light-square L* <= "
                        f"{hi_L:g} and < {max_clip * 100:.1f} % clipped")
            if not ok(meas(e_lo)):
                best = e_lo
            elif ok(meas(e_hi)):
                best = e_hi
            else:
                lo, hi = e_lo, e_hi
                while hi - lo > int(self.cfg["exposure_tol"]):
                    mid = (lo + hi) // 2
                    if ok(meas(mid)):
                        lo = mid
                    else:
                        hi = mid
                best = lo
            locked = dict(locked, exposure_time_absolute=int(best))
            st, rec = self._measure(locked, H)
            values = {"mode": "fixed", "exposure_time_absolute": int(best)}
        if not rec.get("verified"):
            raise SetupError(f"camera controls did not lock (readback: {rec.get('problems')}): check `v4l2-ctl -l`")
        if st["light_L"] < lo_L:
            warnings.append(f"light squares L* {st['light_L']:.1f} < {lo_L:g} at exposure "
                            f"{locked['exposure_time_absolute']} (more light, or --target-light-L)")
        if st["light_L"] > hi_L or st["clip"] >= self.cfg["max_clip"]:
            warnings.append(f"light squares L* {st['light_L']:.1f} / {st['clip'] * 100:.2f} % clipped at exposure "
                            f"{locked['exposure_time_absolute']}: dim or diffuse the light")
        for w in warnings:
            self.ui.say(f"WARNING: {w}")
        self.ui.say(f"camera locked: exposure {rec.get('exposure_time_absolute')}, gain {rec.get('gain')}, white "
                    f"balance {rec.get('white_balance_temperature')} K -> light L* {st['light_L']:.1f}, clipped "
                    f"{st['clip'] * 100:.2f} % (readback verified)")
        return {"locked": rec, "values": values, "stats": st, "trials": trials, "warnings": warnings}

    # ------------------------------------------------------------------ 3. baseline (in memory) + self-test
    def self_test(self, base: dict, arr: dict, q6, board: chess.Board, tag: str) -> dict:
        """Classify fresh frames with the baseline exactly as the tracker loads it (JSON round trip, projector from
        the stored dict, drift registration): every square must match `board`."""
        import game_state_tracker as gst
        clf = sqc.SquareClassifier(json.loads(json.dumps(base, default=_jsonable)), dict(arr))
        proj = clf.projector(q6=q6, size=self.size)
        raw = _median(self.frames(self.cfg["test_frames"]))
        frame, reg = gst.register_frame(proj, raw, board)
        res = clf.classify(frame, proj)
        want = sqc.labels_from_board(board)
        got = np.array([sqc.CLASSES.index(s) for s in res["states"]])
        wrong = {sqc.SQUARES[i][0]: f"{sqc.CLASSES[want[i]]}->{sqc.CLASSES[got[i]]}" for i in np.where(got != want)[0]}
        vis = sqc.draw_states(frame, proj, res, f"self-test {64 - len(wrong)}/64")
        cent = proj.square_centres_px()
        for name in wrong:
            c = cent[name]
            cv2.circle(vis, (int(c[0]), int(c[1])), int(26 * vis.shape[1] / 1280), (0, 0, 255), 3, cv2.LINE_AA)
        if self.run_dir is not None:
            cv2.imwrite(str(self.run_dir / f"{tag}.png"), raw)
            cv2.imwrite(str(self.run_dir / f"{tag}.jpg"), vis)
        self.ui.show(WIN, vis)
        ok = not wrong and bool(res["photometric_ok"])
        self.ui.say(f"self-test: {64 - len(wrong)}/64 {'OK' if ok else 'FAILED'}"
                    f"{'' if not wrong else ' misread ' + str(wrong)}; drift ({reg['dx']:+.2f}, {reg['dy']:+.2f}) px; "
                    f"photometric {res['photometric_raw']}")
        return {"ok": ok, "correct": 64 - len(wrong), "wrong": wrong, "photometric_ok": bool(res["photometric_ok"]),
                "photometric_raw": res["photometric_raw"],
                "registration": {k: reg.get(k) for k in ("ok", "dx", "dy", "n", "n_clear", "reason")}}

    def _retry(self, what: str) -> None:
        a = self.ui.ask(f"{what}: R = re-capture the starting position, Q = abort (nothing written): ").strip().lower()
        if not a.startswith("r"):
            raise SetupAbort(f"aborted ({what})")

    def build_baseline(self, q6, flip: bool, cam_rec: dict) -> dict:
        """Steps 3a-3c in memory. -> {clf, session, test, orientation}."""
        rd = self.run_dir
        self.ui.ask("The board must be EMPTY (no pieces, no hands). Enter to capture it ")
        empty = self.frames(self.cfg["empty_frames"])
        for k, f in enumerate(empty):
            cv2.imwrite(str(rd / f"empty_{k:02d}.png"), f)
        med = _median(empty)
        lab = self.lattice(med, q6, flip=flip)
        if not lab["ok"]:
            raise SetupError(f"empty board: {lab['reason']}")
        session = self._session(lab["px"], q6)
        for w in session["warnings"]:
            self.ui.say(f"WARNING (board pose, stored): {w}")
        proj = bp.BoardProjector(q6=q6, size=self.size, poses={"sessions": {"0": session}}, intr=self.intr,
                                 verbose=False)
        proj._set_H(lab["H"], "lattice_7x7", dict(lab.get("info", {})))
        proj.lattice_px = np.asarray(lab["px"], float)
        rt = proj._board_to_px(bp.inner_corners_fr()) - proj.lattice_px
        proj.refine_info["roundtrip_rms_px"] = round(float(np.sqrt((rt ** 2).sum(1).mean())), 3)
        cv2.imwrite(str(rd / "projection.jpg"), proj.draw(med, show_fk=False))
        pf = sqc.preflight(med, proj)
        self.ui.say(f"pre-flight: corner margin {pf['coverage_margin_px']} px, cream clipping "
                    f"{pf['clip_frac_light'] * 100:.2f} %, median square {pf['median_square_px']} px")
        if not pf["ok"]:
            raise SetupError("pre-flight failed:\n  " + "\n  ".join(pf["problems"]))
        clf = sqc.SquareClassifier()
        clf.calibrate_empty(empty, proj, cam_rec, source=common.rel(rd))
        clf.base.update(pose="watch_pose", preflight=pf)
        attempt = 0
        while True:
            attempt += 1
            self.ui.ask("Set up the STARTING POSITION (White on ranks 1-2: a1 is the dark corner at White's left), "
                        "hands away, then Enter ")
            start = self.frames(self.cfg["start_frames"])
            for k, f in enumerate(start):
                cv2.imwrite(str(rd / f"start_{attempt}_{k:02d}.png"), f)
            try:
                oc = sqc.orient_and_calibrate(clf, empty, start, proj, strict=True)
            except sqc.CalibrationMismatch as e:
                self.ui.say(f"NOT ACCEPTED: {e}")
                self._retry("starting position not accepted")
                continue
            if oc["relabelled"]:
                self.ui.say("the pieces show the lattice was labelled the wrong way round: relabelled by 180 deg, "
                            "board pose recomputed")
                session = self._session(proj.lattice_px, q6)
                clf.base["projector"]["board_pose"] = session
            test = self.self_test(clf.base, clf.arr, q6, chess.Board(), f"selftest_{attempt}")
            if test["ok"]:
                return {"clf": clf, "session": session, "test": test, "orientation": oc}
            self._retry(f"self-test {test['correct']}/64")

    # ------------------------------------------------------------------ 4. commit
    def commit(self, stages: list, cam_values: dict | None = None, pose_q6=None, pose_src: str = "") -> list:
        """Back up every target that exists into <run>/backup/, then replace them. stages: [(tmp, final)] from
        stage_*(); camera.yaml (in place, comments kept) and poses.yaml:watch_pose are written last, both atomic."""
        bk = self.run_dir / "backup"
        bk.mkdir(exist_ok=True)
        targets = [final for _, final in stages]
        if cam_values:
            targets.append(Path(self.paths.camera_yaml))
        if pose_q6 is not None:
            targets.append(Path(self.paths.poses_yaml))
        for p in targets:
            if Path(p).exists():
                shutil.copy2(p, bk / Path(p).name)
        try:
            if cam_values:
                cvn.update_vision_controls(cam_values, self.paths.camera_yaml)    # validates before replacing
        except Exception:
            for tmp, _ in stages:
                tmp.unlink(missing_ok=True)
            raise
        for tmp, final in stages:
            os.replace(tmp, final)
        if pose_q6 is not None:
            cvn.save_pose("watch_pose", pose_q6, pose_src, path=self.paths.poses_yaml)
        return [str(p) for p in targets]

    # ------------------------------------------------------------------ full setup
    def run(self, release_torque: bool = False, keep_exposure: bool = False, band=None) -> dict:
        rd = self._new_run_dir("setup")
        self.ui.say(f"setup_board: frames + logs in {common.rel(rd)}; nothing in custom/config/ changes before the "
                    f"64/64 self-test")
        self.ui.ask("Step 0: clear the board (no pieces, no hands). Enter to start the preview ")
        if release_torque:
            a = self.ui.ask("--release-torque: SUPPORT THE ARM (it goes limp), then type RELEASE: ")
            if a.strip() == "RELEASE":
                self.arm.release()
                self.ui.say("follower torque OFF: pose the arm by hand; Enter in the preview locks it again")
            else:
                self.ui.say("not released (torque unchanged)")
        pv = self.preview()
        ex = self.exposure_sweep(pv["lattice"]["H"], band, keep_exposure)
        out = self.build_baseline(pv["q6"], pv["flip"], ex["locked"])
        clf, session = out["clf"], out["session"]
        import board_calibration as bc
        stages = (stage_classifier(clf.base, clf.arr, self.paths.baseline)
                  + stage_json(bc.board_poses_doc(session), self.paths.board_poses))
        written = self.commit(stages, ex["values"], pv["q6"], f"setup_board.py {common.rel(rd)}")
        self.report = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "q6": pv["q6"], "flip": pv["flip"],
                       "exposure": {k: ex[k] for k in ("values", "stats", "trials", "warnings")},
                       "camera_controls": cvn.camera_controls_to_store(ex["locked"]),
                       "orientation": out["orientation"], "self_test": out["test"],
                       "board_pose": {k: session.get(k) for k in ("pnp_rms_px", "pnp_board_z_mm", "tilt_deg",
                                                                  "orientation", "warnings")},
                       "written": written}
        (rd / "setup.json").write_text(json.dumps(self.report, indent=2, default=_jsonable))
        self.ui.say("SETUP COMPLETE (64/64): written " + ", ".join(common.rel(p) for p in written)
                    + f"; backups in {common.rel(rd / 'backup')}")
        return self.report

    # ------------------------------------------------------------------ --reanchor
    def reanchor(self, fen: str | None = None) -> dict:
        import board_calibration as bc
        import game_state_tracker as gst
        board = chess.Board(fen) if fen else chess.Board()
        rd = self._new_run_dir("reanchor")
        c = self.cfg
        clf = sqc.SquareClassifier.load(self.paths.baseline)
        clf.check_compatible()
        if not clf.trained or clf.base.get("projector", {}).get("H") is None:
            raise SetupError("the baseline has no trained model / refined H: run the full setup_board.py")
        size = tuple(int(v) for v in clf.base["size"])
        if size != self.size:
            raise SetupError(f"baseline size {size} != camera size {self.size}")
        q6 = np.asarray(self.arm.lock_here(), float)
        rec = self.cam.apply(clf.base.get("camera_controls") or self.base_controls())
        if not rec.get("verified"):
            raise SetupError(f"camera controls did not lock (readback: {rec.get('problems')})")
        frames = self.frames(c["empty_frames"])
        frame = _median(frames)
        cv2.imwrite(str(rd / "reanchor_frame.png"), frame)
        proj0 = clf.projector(q6=None, size=size)          # the calibration joints: the stored H stays valid
        ref = clf.registration_ref(size)
        if ref is None:
            self.ui.say("WARNING: the baseline has no measured corner reference: using its projected corners")
        try:
            model = gst.ParallaxModel.from_projector(proj0)
        except Exception:  # noqa: BLE001
            model = None
        idx = gst.free_corners(board, model, str(proj0.orientation))
        reg = bp.GridRegistration(proj0, cfg={"min_inliers": c["reanchor_min_inliers"],
                                              "min_inlier_frac": c["reanchor_min_frac"],
                                              "max_px": c["reanchor_max_px"]}, ref=ref)
        reg.rearm()
        g = _gray(frame)
        info = reg.estimate(g, idx)
        if not info.get("ok"):
            raise SetupError(f"re-anchor refused: {info.get('reason')}")
        # every clear corner at the new pose, around the accepted estimate
        idx_ok = np.array([i for i in sorted(set(int(i) for i in idx)) if reg.ref_ok[i]], int)
        pred = reg._apply(reg.M, reg.ref[idx_ok])
        h, w = g.shape[:2]
        win = reg.win
        inside = (pred[:, 0] > win + 2) & (pred[:, 0] < w - win - 3) & (pred[:, 1] > win + 2) & (pred[:, 1] < h - win - 3)
        idx_ok, pred = idx_ok[inside], pred[inside]
        found = reg._subpix(g, pred, win)
        inl = np.linalg.norm(found - pred, axis=1) < reg.cfg["inlier_px"]
        idx_in, cur = idx_ok[inl], found[inl]
        if len(idx_in) < c["reanchor_min_inliers"]:
            raise SetupError(f"re-anchor refused: only {len(idx_in)} clear corners measured "
                             f"(needs >= {c['reanchor_min_inliers']})")
        fr_in = bp.inner_corners_fr()[idx_in]
        src_n = proj0.intr.undistort_points(reg.ref[idx_in]).astype(np.float64)
        dst_n = proj0.intr.undistort_points(cur).astype(np.float64)
        spread = len(np.unique(fr_in[:, 0])) >= 3 and len(np.unique(fr_in[:, 1])) >= 3
        A, model_name = None, "translation"
        if spread and len(idx_in) >= 8:
            X = np.column_stack([src_n, np.ones(len(src_n))])
            sol, *_ = np.linalg.lstsq(X, dst_n, rcond=None)
            A = sol.T
            if float(np.abs(A[:, :2] - np.eye(2)).max()) > c["reanchor_affine_max_dev"]:
                A = None
            else:
                model_name = "affine"
        if A is None:
            A = np.column_stack([np.eye(2), (dst_n - src_n).mean(0)])
        H_new = np.vstack([A, [0.0, 0.0, 1.0]]) @ np.asarray(proj0.H, float)
        H_new /= H_new[2, 2]
        res_px = self._H_px(H_new, fr_in) - cur
        rms = float(np.sqrt((res_px ** 2).sum(1).mean()))
        if rms > c["reanchor_max_rms_px"]:
            raise SetupError(f"re-anchor refused: the moved projection misses the measured corners by {rms:.2f} px "
                             f"rms (> {c['reanchor_max_rms_px']}): run the full setup_board.py")
        # board pose (PnP): the measured clear corners when they span the board, else the moved projection
        if spread and len(idx_in) >= 12:
            session = self._session(cur, q6, fr=fr_in, method="reanchor_pnp")
        else:
            session = self._session(self._H_px(H_new, bp.inner_corners_fr()), q6, method="reanchor_pnp_projected")
        # new drift zero reference: measured corners, the rest moved with the pixel-space estimate
        new_ref = reg._apply(reg.M, reg.ref)
        new_ref[idx_in] = cur
        reg_doc = {"px": [[round(float(x), 3), round(float(y), 3)] for x, y in new_ref], "n": 49,
                   "method": f"reanchor ({len(idx_in)} corners measured, the rest moved by the {info.get('model')} "
                             f"estimate)", "size": [int(size[0]), int(size[1])],
                   "vs_projection_px": {"median": np.round(np.median(res_px, 0), 2).tolist(),
                                        "max": round(float(np.linalg.norm(res_px, axis=1).max()), 2)}}
        pd = copy.deepcopy(clf.base["projector"])
        pd.update(q6=q6.tolist(), H=H_new.tolist(), H_q6=q6.tolist(), refine_source="reanchor", board_pose=session,
                  refine_info={"reanchor": {"from": clf.base["projector"].get("refine_source"), "model": model_name,
                                            "n": int(len(idx_in)), "rms_px": round(rms, 3)}})
        proj1 = bp.BoardProjector.from_dict(pd, q6=q6, size=size)
        pd["orientation"] = proj1.orientation
        base = copy.deepcopy(clf.base)
        arr = dict(clf.arr)
        base["projector"] = pd
        base["registration"] = reg_doc
        if clf.mode == sqc.FEATURE_MODE:
            col = {k: (base.get("column") or {}).get(k, v) for k, v in sqc.COLUMN.items()}
            arr["spine_uv"] = sqc.spine_uv(proj1, col)
        # photometric anchor: the light now vs the baseline, on the clean empty squares of FEN
        try:
            W = gst.ParallaxModel.from_projector(proj1).expected(board)
            hint = (sqc.labels_from_board(board) == 0) & (W[:, 1:].max(1) <= 0)
        except Exception:  # noqa: BLE001
            hint = sqc.labels_from_board(board) == 0
        if int(hint.sum()) < 8:
            raise SetupError(f"re-anchor refused: {int(hint.sum())} clean empty squares in this position (needs >= 8)")
        probe = sqc.SquareClassifier(base, arr)
        probe.features(frame, proj1, empty_hint=hint, anchor=(1.0, 0.0))
        a, b = (float(v) for v in probe.last_photometric_raw)
        if not sqc.photometric_readable((a, b), None):
            raise SetupError(f"re-anchor refused: the light changed too much (L*_now = {a:.3f} x L*_base {b:+.2f}): "
                             f"run the full setup_board.py")
        base["photometric_anchor"] = [round(a, 4), round(b, 3)]
        moved = float(np.abs(q6[:5] - np.asarray(clf.base["projector"].get("H_q6") or q6, float)[:5]).max())
        base["reanchor"] = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "fen": board.fen(), "dx": info.get("dx"),
                            "dy": info.get("dy"), "model": model_name, "n": int(len(idx_in)), "rms_px": round(rms, 3),
                            "joints_moved_deg": round(moved, 3), "photometric_anchor": base["photometric_anchor"],
                            "source": common.rel(rd)}
        self.ui.say(f"re-anchor: image moved ({info.get('dx'):+.2f}, {info.get('dy'):+.2f}) px on {len(idx_in)} clear "
                    f"corners ({model_name}, rms {rms:.2f} px); light L*_now = {a:.3f} x L*_base {b:+.2f}; joints "
                    f"moved {moved:.2f} deg")
        test = self.self_test(base, arr, q6, board, "selftest")
        if not test["ok"]:
            raise SetupError(f"re-anchor self-test {test['correct']}/64 (misread {test['wrong']}): nothing written; "
                             f"run the full setup_board.py")
        stages = stage_classifier(base, arr, self.paths.baseline) + stage_json(bc.board_poses_doc(session),
                                                                                self.paths.board_poses)
        pose_q6 = None
        wp = (cvn.load_poses(self.paths.poses_yaml).get("watch_pose") or {}).get("joints")
        if wp is None or float(np.abs(np.asarray(wp, float)[:5] - q6[:5]).max()) > c["pose_moved_deg"]:
            pose_q6 = q6
        written = self.commit(stages, None, pose_q6, f"setup_board.py --reanchor {common.rel(rd)}")
        self.report = {"reanchor": base["reanchor"], "self_test": test, "written": written,
                       "board_pose": {k: session.get(k) for k in ("pnp_rms_px", "tilt_deg", "warnings")}}
        (rd / "reanchor.json").write_text(json.dumps(self.report, indent=2, default=_jsonable))
        self.ui.say("RE-ANCHORED (FEN read 64/64): written " + ", ".join(common.rel(p) for p in written)
                    + f"; backups in {common.rel(rd / 'backup')}")
        return self.report


# --------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reanchor", action="store_true",
                    help="re-anchor the existing baseline to the present camera pose and light (pieces may stay)")
    ap.add_argument("--fen", default=None, help="--reanchor: the position on the board (default: the start position)")
    ap.add_argument("--release-torque", action="store_true",
                    help="before the preview: disable follower torque after a typed RELEASE, to pose the arm by hand")
    ap.add_argument("--keep-exposure", action="store_true", help="skip the exposure sweep (camera.yaml values as they are)")
    ap.add_argument("--target-light-L", nargs=2, type=float, metavar=("LO", "HI"), default=None,
                    help=f"light-square L* band for the exposure sweep (default {SETUP['light_L'][0]:g} "
                         f"{SETUP['light_L'][1]:g}; the sweep aims at HI)")
    ap.add_argument("--frames", type=int, default=SETUP["empty_frames"],
                    help="empty-board frames (the starting position uses one more)")
    args = ap.parse_args(argv)
    if args.fen and not args.reanchor:
        ap.error("--fen needs --reanchor")
    if args.reanchor and (args.release_torque or args.keep_exposure or args.target_light_L):
        ap.error("--reanchor keeps the baseline's camera controls and the present pose: no --release-torque / "
                 "--keep-exposure / --target-light-L")
    if args.target_light_L and not (0 < args.target_light_L[0] < args.target_light_L[1] < 100):
        ap.error("--target-light-L LO HI needs 0 < LO < HI < 100")
    if args.fen:
        try:
            chess.Board(args.fen)
        except ValueError as e:
            ap.error(f"--fen: {e}")
    if args.frames < 3:
        ap.error("--frames must be >= 3")
    ui = ConsoleUI()
    cam = wiz = None
    try:
        cam = CvCamera.open(cvn.DEFAULT_SIZE)
        wiz = SetupWizard(cam, FollowerArm(), ui, cfg={"empty_frames": args.frames, "start_frames": args.frames + 1})
        if args.reanchor:
            wiz.reanchor(args.fen)
        else:
            wiz.run(release_torque=args.release_torque, keep_exposure=args.keep_exposure, band=args.target_light_L)
        return 0
    except (SetupAbort, SetupError, sqc.CalibrationMismatch) as e:
        where = f" (frames: {common.rel(wiz.run_dir)})" if wiz is not None and wiz.run_dir is not None else ""
        print(f"{'ABORTED' if isinstance(e, SetupAbort) else 'NOT SAVED'}: {e}\nnothing was written to "
              f"custom/config/{where}", flush=True)
        return 1
    except KeyboardInterrupt:
        print("interrupted: nothing was written to custom/config/ (torque unchanged)", flush=True)
        return 130
    finally:
        if cam is not None:
            cam.release()
        ui.close()


if __name__ == "__main__":
    sys.exit(main())
