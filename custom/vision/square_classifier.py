"""Phase 3 / Deliverable 2 -- per-square occupancy + piece colour: empty / white / black (+ confidence).

Calibration (two snapshots at the watch pose; no motion):
  1. --calibrate-empty [--click-refine]   EMPTY board. Projection: FK, or a homography from the automatic 7x7 corners
                                          (usually fails on the designer sheet's outlined squares -> clean fallback), or
                                          from 4 clicked outer corners (--click-refine). Stores, per square, the
                                          board-plane-rectified Lab patch (perspective-free), its gradient energy and the
                                          light / dark square type, plus the projector state (H), the locked camera
                                          controls and the joints -> custom/config/empty_board_baseline.json (+ .npz).
                                          Camera: manual exposure / WB locked flags-first (camera.yaml vision_controls,
                                          mode fixed: exposure 210; auto_then_lock: AE / AWB settle on the cleared
                                          board first), read back + verified (NOT SAVED if they do not read back,
                                          unless --force); every later open re-applies the stored record.
  2. --calibrate-start                    STARTING position = labelled training data (ranks 1-2 white, 7-8 black, 3-6
                                          empty; ~8 white + 8 black + 16 empty examples per square type per frame).
                                          A Gaussian naive-Bayes model per square type (light / dark) is fitted, so the
                                          hard cases (white on light, black on dark) get their own statistics.
                                          Refused when the frames do not match the empty baseline photometrically
                                          (|gain-1| > 0.10 or |offset| > 5 L*): exposure / light changed in between.
                                          Empty gate (a square matching its empty baseline is '.'): fitted on training
                                          empties the model also reads as empty (overlap squares such as d6 / f6 are
                                          left out), and disabled per square type if any start piece would pass it.
Use:
  --test [--image f.png] [--fen FEN]      classify one frame: ASCII board + confidences + overlay. The frame is first
                                          registered (board_projector.GridRegistration) on the inner corners that FEN
                                          (default: the start position) leaves clear, and the measured camera drift is
                                          printed; --no-register skips that
  --train-from DIR                        re-run both calibrations offline from a saved calibration directory
  --lock-camera                           re-lock the baseline's own camera controls, read them back + verify, check the
                                          cleared board still matches the baseline, store the complete control record

3D sampling (feature_mode '3d_column', default for new baselines; older 'flat' baselines still load, with a note):
  base footprint  the 9 features below, on the square's rectified core at the contact plane (z = 0..6 mm band)
  upright column  the vertical axis above the square centre, z = 6..30 mm (BoardProjector.board_to_pixel), compared pixel
                  for pixel with the empty board: col_med (median dE over 9 height bins), col_frac (bins with dE > 10).
                  Column gate: a clean column means EMPTY even when the base footprint is covered by a taller piece one
                  rank toward the camera (Qd3 over d2); thresholds from the training empties, floors col_med 6 /
                  col_frac 0.45, disabled per square type if any start piece would pass it (pieces_under_gate).
  --feature-mode flat                     (--calibrate-empty / --train-from) the previous base-footprint-only model
  column edge veto  col_edge = median over the height bins of the across-band L* step in excess of the empty board's;
                  >= COL_EDGE_VETO (5) keeps the base reading although the column is clean (a piece pushed off-centre
                  leaves its silhouette edge in the band). No retraining: computed from the stored column baseline.

Torque: the follower is only READ (joints once, read-only); torque is never changed, so a held arm stays held. Only
--release-torque disables it at the end (after an Enter prompt: support the arm).

Features (per square, on its 32 x 32 rectified patch, after a robust global brightness gain vs the baseline; every
difference is shift-tolerant: a pixel is compared with the best-matching baseline pixel within +-SHIFT_PX, so a sheet
that crept a couple of pixels does not turn grid lines / printed dots into "change").
"core" = the full inner square at CORE_INSET (0.18, same as the projector's crop boxes), 100 % of its height: the
camera looks forward from behind rank 8, so pieces on ranks 7-8 sit off-centre in their squares and a centred disc
missed most of a black piece on a dark square (b8 / a7).
  d_core, d_full      mean Lab difference (dE) vs the empty baseline in the core / the whole patch
  frac_core           fraction of core pixels with dE > 10
  d_grad              log ratio of gradient energy vs the baseline (piece outlines / shading)
  dL_core             median L* change in the core (white piece: up on dark squares; black: down on light)
  L_chg, C_chg        median L* and chroma of the changed pixels (piece colour itself, independent of the square)
  p90_L_diff          90th percentile of (L_cur - L_base) in the core: specular rim highlights of a black piece are
                      positive even on a black square, while a shadow on an empty square is negative everywhere
  edge_frac           fraction of core pixels whose Sobel magnitude exceeds this square's baseline mean + 2 std
                      (+ EDGE_FLOOR): sharp piece silhouettes vs the diffuse pawn shadows on d3 / e3 / f3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import chess
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_vision as cvn  # noqa: E402
from common_vision import common  # noqa: E402
from board_projector import (BoardProjector, GridRegistration, all_squares, measure_grid_reference,  # noqa: E402
                             reference_array)

CLASSES = ("empty", "white", "black")
FEATURES = ("d_core", "d_full", "frac_core", "d_grad", "dL_core", "L_chg", "C_chg", "p90_L_diff", "edge_frac")
N = 32                 # rectified patch size (px)
MARGIN = 0.06          # square fraction trimmed from each patch edge (grid lines / outlines)
CORE_INSET = 0.18      # core = inner square, this fraction trimmed from each side (matches projector inset)
SHIFT_PX = 2           # shift-tolerant differencing: each pixel is compared with the best baseline pixel within
                       # +-SHIFT_PX rectified px (~+-4 image px at 720p): the paper sheet creeps ~2 px between
                       # captures (measured: empty -> start frames), which otherwise lights up grid lines as "change"
MARGIN_PAD = (1 - (N + 2 * SHIFT_PX) * (1 - 2 * MARGIN) / N) / 2      # same pixel pitch, SHIFT_PX px wider each side
CLIP_U8 = 253          # a pixel with any BGR channel >= this is sensor-clipped: never used for the photometric fit
                       # (NOT an L* threshold: with a raised gamma, unclipped light squares legitimately exceed L* 95)
GAIN_BOUNDS = (0.65, 1.35)   # photometric gain limits; outside them the frame is NOT comparable with the baseline
OFFSET_BOUND = 8.0     # |offset| limit (L* units)
# A light change scales linear XYZ, so L*+16, a* and b* all scale by the same cube-root factor: the L* fit implies a
# chroma scale (chroma_scale()). Applied only beyond this deadband, so reads near the baseline light (every validated
# game: gain within a few %) are unchanged; past it a* / b* are normalised too (a deep dimming otherwise looks like a
# colour change on every tan square and its column).
CHROMA_DEADBAND = 0.05
MATCH_GAIN_TOL = 0.10  # |gain - 1| above this: the camera / light no longer matches the empty-board baseline
MATCH_OFFSET_TOL = 5.0 # |offset| above this (L*): same (calibrate-start / lock-camera / tracker start-up check)
PHOTOMETRIC_FIT = "per_colour_lts"   # recorded in the baseline: features were normalised with this fit
GATE_MARGIN = 1.3      # empty gate = 1.3 x the largest value seen on training empties of the same square type
GATE_FEATURES = ("d_core", "frac_core", "edge_frac", "d_grad")   # colour AND edge/gradient similarity to the baseline
GATE_FLOORS = {"d_core": 1.5, "frac_core": 0.02, "edge_frac": 0.03, "d_grad": 0.15}
GATE_MAX_FRAC = 0.25   # a training-empty frac_core gate above this means that square type no longer matches its
                       # baseline (light / clipping changed between captures): the gate is disabled for that type
DRIFT_WARN_L = 4.0     # |median dL*| of training-empty squares above this -> warn about photometric drift
EDGE_FLOOR = 4.0       # minimum Sobel-magnitude margin over the baseline (L* units) so sensor noise is not "edge"
DE_TAU = 10.0          # dE threshold for a "changed" pixel
TEMPERATURE = 3.0      # naive-Bayes features are correlated: soften the log-likelihoods
SQUARES = all_squares()
LIGHT = np.array([(f + r) % 2 == 0 for _, f, r in SQUARES])   # h1 light, a1 dark

# 3D sampling (feature_mode "3d_column"). The base features above are the square's BASE FOOTPRINT: the rectified core
# on the contact plane (z = 0; over the base band z = 0..6 mm a point moves <= 0.19 rank, inside the 0.18 inset). The
# UPRIGHT COLUMN samples the vertical axis above the square centre, z = 6..30 mm (BoardProjector.board_to_pixel), and is
# compared pixel-for-pixel with the empty board. A piece standing on the square fills its own column; a tall piece one
# rank toward the camera only hides the column's bottom (a 56 mm queen on d3: z < ~10 mm of d2's column) and a piece one
# rank farther only shows through its top (z > ~21 mm), so the median over the column stays clean for an EMPTY square
# whose base is covered by a neighbour's body (measured, game_20261209_214744: empty d2 behind Qd3 median dE 4; pieces
# 24-68; empties 1-3). Column gate: a square whose column is clean is '.', whatever its base reads.
FEATURE_MODE = "3d_column"                    # new baselines; "flat" = older baselines (base features only)
COLUMN = {"z_mm": [6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0, 27.0, 30.0], "half_width": 0.12, "n_w": 5,
          "shift_px": 2}
COLUMN_FEATURES = ("col_med", "col_frac")      # median dE over the column bins; fraction of bins with dE > DE_TAU
COL_GATE_FLOORS = {"col_med": 6.0, "col_frac": 0.45}   # < half the column changed: occlusion / bleed only
SPINE_MIN_BINS = 5     # fewer valid (in-frame) column bins: no column reading for that square
SPINE_MAX_SHIFT_PX = 3.0   # the stored column pixels must match the current projection within this, else no column gate
COL_EDGE_VETO = 5.0    # column edge veto: col_edge (L* units) >= this keeps the base reading although the column is clean.
                       # col_edge = median over the column's height bins of the across-band L* step (max over the n_w
                       # samples) in excess of the empty board's (max over the baseline shifts). A piece pushed off-centre
                       # leaves the column's colour mostly sheet (col_med low) but puts its silhouette edge inside the band
                       # (measured, game_20261210_141147: knocked d6 pawn 10.3; centred pieces 6.5-27; empties <= 0.9;
                       # empty d2 behind Qd3 1.3). A piece entirely outside the band (a7, 1.4-2.8) is not rescued.


def _sample(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Bilinear samples of a BGR image at float pixel coordinates uv (..., 2) -> (..., 3) uint8."""
    flat = np.asarray(uv, np.float32).reshape(1, -1, 2)
    out = cv2.remap(img, np.ascontiguousarray(flat[..., 0]), np.ascontiguousarray(flat[..., 1]), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(np.shape(uv)[:-1] + (3,))


def spine_uv(projector, column: dict = COLUMN) -> np.ndarray:
    """Pixels of every square's upright column: (64, n_z, n_w, 2) -- the vertical axis above the square centre at
    column['z_mm'], +-half_width squares across the file direction."""
    z = np.asarray(column["z_mm"], float)
    u = np.linspace(-column["half_width"], column["half_width"], column["n_w"])
    fs = np.array([f for _, f, _ in SQUARES], float)[:, None, None] + u[None, None, :]
    rs = np.array([r for _, _, r in SQUARES], float)[:, None, None] + 0 * u[None, None, :]
    zz = np.broadcast_to(z[None, :, None], (64, len(z), len(u)))
    return projector.board_to_pixel(np.broadcast_to(fs, zz.shape), np.broadcast_to(rs, zz.shape), zz).astype(np.float32)


def _spine_shifts(column: dict = COLUMN):
    s = int(column["shift_px"])
    return [(dx, dy) for dy in (-s, 0, s) for dx in (-s, 0, s)]


def start_labels() -> np.ndarray:
    return labels_from_board(chess.Board())


def labels_from_board(board: chess.Board) -> np.ndarray:
    """64 class indices (python-chess square order) of a position."""
    out = np.zeros(64, int)
    for sq, pc in board.piece_map().items():
        out[sq] = 1 if pc.color == chess.WHITE else 2
    return out


def _lab(patches_u8: np.ndarray) -> np.ndarray:
    n = patches_u8.shape[1]
    img = patches_u8.reshape(-1, n, 3).astype(np.float32) / 255.0
    return cv2.cvtColor(img, cv2.COLOR_BGR2Lab).reshape(patches_u8.shape).astype(np.float32)


def _grad_mag(L: np.ndarray) -> np.ndarray:
    """Sobel magnitude of each (64, n, n) L patch (patches are stacked vertically; 3x3 bleed between them only
    touches the outermost row, which no mask uses)."""
    n = L.shape[1]
    img = np.ascontiguousarray(L.reshape(-1, n), dtype=np.float32)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy).reshape(L.shape)


def _grad(L: np.ndarray) -> np.ndarray:
    """Mean Sobel magnitude of each (64, n, n) L patch."""
    return _grad_mag(L)[:, 2:-2, 2:-2].mean((1, 2))


def _core_mask(n=N, margin=MARGIN, inset=CORE_INSET) -> np.ndarray:
    """Full inner square (inset from every side), in rectified-patch pixels; the patch spans [margin, 1 - margin]."""
    g = (np.arange(n) + 0.5) / n * (1 - 2 * margin) + margin          # square coordinate of each pixel, 0..1
    inside = (g >= inset) & (g <= 1 - inset)
    return inside[:, None] & inside[None, :]


CORE = _core_mask()


def patch_delta(L_now: np.ndarray, L_ref: np.ndarray, shift: int = SHIFT_PX) -> np.ndarray:
    """Per-square appearance change between two (64, N, N) photometrically normalised L* patch stacks (classify()'s
    patch_L): mean over the CORE of the per-pixel smallest |L_now - L_ref| within +-shift rectified px (paper creep /
    sub-pixel arm settle, as the baseline differencing). (64,) in L* units: ~0-2 for an untouched square, large where a
    piece arrived or left. Static overhang (a pawn head on the square behind it) is in both frames and cancels."""
    now = np.asarray(L_now, np.float32)
    ref = np.asarray(L_ref, np.float32)
    best = None
    for dy in range(-shift, shift + 1):
        for dx in range(-shift, shift + 1):
            d = np.abs(now - np.roll(ref, (dy, dx), axis=(1, 2)))       # CORE is inset > shift: no wrap-around
            best = d if best is None else np.minimum(best, d)
    return best[:, CORE].mean(1).astype(np.float64)


class CalibrationMismatch(RuntimeError):
    """Start-position frames cannot be compared with the empty-board baseline (light / exposure changed)."""


def _anchor(anchor) -> tuple[float, float]:
    """(gain, offset) the current light is expected to show relative to the empty-board baseline: [1, 0] = the light
    of the baseline capture; setup_board.py --reanchor / the tracker's slow adaptation move it."""
    if anchor is None:
        return 1.0, 0.0
    return float(anchor[0]), float(anchor[1])


def chroma_scale(gain: float, offset: float, L_ref: float) -> float:
    """a* / b* scale implied by the applied L* fit (L*_now = gain * L*_base + offset), evaluated at L_ref (the board's
    median baseline L*): (gain * L_ref + offset + 16) / (L_ref + 16), with the first CHROMA_DEADBAND either side of 1
    taken out (continuous; 1.0 inside it)."""
    c = (gain * L_ref + offset + 16.0) / (L_ref + 16.0)
    if not np.isfinite(c) or c <= 0:
        return 1.0
    d = c - 1.0
    return float(1.0 + np.sign(d) * max(abs(d) - CHROMA_DEADBAND, 0.0))


def photometric_readable(raw, anchor=None) -> bool:
    """Can a frame with this raw fit be read at all: gain / anchor gain within GAIN_BOUNDS, |offset - anchor offset|
    <= OFFSET_BOUND (anchor [1, 0]: the absolute bounds used before the anchor existed)."""
    a0, b0 = _anchor(anchor)
    a, b = float(raw[0]), float(raw[1])
    return bool(np.isfinite(a) and np.isfinite(b) and GAIN_BOUNDS[0] <= a / a0 <= GAIN_BOUNDS[1]
                and abs(b - b0) <= OFFSET_BOUND)


def photometric_match(raw, anchor=None) -> tuple[bool, str]:
    """Does a raw photometric fit (L*_now = gain * L*_baseline + offset) say the camera still matches the baseline
    (relative to its photometric anchor, default [1, 0])? Tighter than GAIN_BOUNDS / OFFSET_BOUND (which only decide
    whether a frame can be read at all)."""
    a, b = (float(raw[0]), float(raw[1])) if raw is not None else (float("nan"), float("nan"))
    if not (np.isfinite(a) and np.isfinite(b)):
        return False, "no photometric fit (too few usable empty squares)"
    a0, b0 = _anchor(anchor)
    ok = abs(a / a0 - 1.0) <= MATCH_GAIN_TOL and abs(b - b0) <= MATCH_OFFSET_TOL
    rel = "" if (a0, b0) == (1.0, 0.0) else f" vs the anchor {a0:.3f} x {b0:+.1f}"
    msg = (f"L*_now = {a:.3f} x L*_baseline {b:+.1f}{rel} (match needs |gain/anchor-1| <= {MATCH_GAIN_TOL}, "
           f"|offset-anchor| <= {MATCH_OFFSET_TOL})")
    return ok, msg


class SquareClassifier:
    def __init__(self, base: dict | None = None, arrays: dict | None = None):
        self.base = base or {}
        self.arr = arrays or {}
        self.last_column = self.last_spine = None          # set by features() in 3d_column mode

    # ------------------------------------------------------------------ persistence
    @classmethod
    def load(cls, path: Path | None = None, pose: str = "watch_pose") -> "SquareClassifier":
        path = Path(path) if path else cvn.baseline_path(pose)
        if not path.exists():
            raise SystemExit(f"{common.rel(path)} missing: run square_classifier.py --calibrate-empty "
                             f"--click-refine --pose {pose} first")
        base = json.loads(path.read_text())
        npz = path.with_suffix(".npz")
        arrays = dict(np.load(npz)) if npz.exists() else {}
        clf = cls(base, arrays)
        clf.check_capture()
        src = base.get("source") or "custom/vision/output/calib_<ts>"
        if base.get("photometric_fit") != PHOTOMETRIC_FIT:
            print(f"WARNING: {common.rel(path)} was built with an older photometric fit (now '{PHOTOMETRIC_FIT}'): its "
                  f"features no longer match. Re-capture (--calibrate-empty, --calibrate-start) or retrain from its "
                  f"frames: --train-from {src}", flush=True)
        if clf.mode != FEATURE_MODE:
            print(f"NOTE: {common.rel(path)} is a '{clf.mode}' baseline (base footprint only, no 3D column gate): an "
                  f"empty square behind a tall piece can read as that piece. Retrain offline (no camera) to enable "
                  f"'{FEATURE_MODE}': python custom/vision/square_classifier.py --train-from {src}", flush=True)
        return clf

    @property
    def mode(self) -> str:
        """'3d_column' (base footprint + upright column) or 'flat' (baselines saved before the column features)."""
        return self.base.get("feature_mode", "flat")

    def save(self, path: Path | None = None, pose: str | None = None):
        path = Path(path) if path else cvn.baseline_path(pose or self.base.get("pose", "watch_pose"))
        path.write_text(json.dumps(self.base, indent=1))
        np.savez_compressed(path.with_suffix(".npz"), **self.arr)
        print(f"saved {common.rel(path)} (+ .npz)", flush=True)

    def check_compatible(self):
        """A baseline written by an older feature set cannot be used with this code: retrain from its frames."""
        self.check_capture()
        self._check_features()

    def check_capture(self):
        """A baseline captured in the camera's native (centre-cropped) 1280x720 mode has another field of view than
        the full-sensor downscaled frames open_camera() delivers now: re-capture it."""
        size = tuple(self.base.get("size") or cvn.DEFAULT_SIZE)
        want = common.capture_tag(size)
        if not common.capture_ok(self.base.get("capture"), size):
            got = self.base.get("capture") or f"native {size[0]}x{size[1]} (the camera's centre-cropped mode)"
            raise SystemExit(f"empty_board_baseline frames were captured as '{got}', but frames are now captured as "
                             f"'{want}' (different field of view): re-run square_classifier.py --calibrate-empty "
                             f"--click-refine and --calibrate-start")

    def _check_features(self):
        if (self.base.get("features") != list(FEATURES) or "base_lab_pad" not in self.arr
                or ("empty_gate" in self.base and "features" not in self.base["empty_gate"])):
            src = self.base.get("source") or "custom/vision/output/calib_<ts>"
            raise SystemExit(f"empty_board_baseline was built with features {self.base.get('features')}; this code "
                             f"uses {list(FEATURES)}.\nRetrain from the saved frames (no camera needed):\n"
                             f"  python custom/vision/square_classifier.py --train-from {src}")
        if self.mode == FEATURE_MODE and ("base_spine_lab" not in self.arr or "spine_uv" not in self.arr):
            src = self.base.get("source") or "custom/vision/output/calib_<ts>"
            raise SystemExit(f"empty_board_baseline says feature_mode '{FEATURE_MODE}' but its .npz has no column "
                             f"baseline: retrain (no camera needed): python custom/vision/square_classifier.py "
                             f"--train-from {src}")

    @property
    def trained(self) -> bool:
        return "model" in self.base

    @property
    def anchor(self) -> tuple[float, float]:
        """The baseline's photometric anchor (gain, offset): [1, 0] unless setup_board.py --reanchor measured the
        light changed since the empty-board capture."""
        return _anchor(self.base.get("photometric_anchor"))

    def source_frames(self, pattern: str = "empty_*.png") -> list:
        """The calibration frames saved next to this baseline (its `source` dir), [] if gone."""
        src = self.base.get("source")
        if not src:
            return []
        d = Path(src) if Path(src).is_absolute() else common.REPO / src
        files = sorted(d.glob(pattern)) if d.is_dir() else []
        return [f for f in (cv2.imread(str(p)) for p in files) if f is not None]

    def projector(self, q6=None, size=None) -> BoardProjector:
        """The calibration-time projector (incl. a refined H) at the CURRENT joints / frame size, carrying the drift
        zero reference (.registration_ref: the inner-corner pixels measured in the calibration frames)."""
        p = BoardProjector.from_dict(self.base["projector"], q6=q6, size=size)
        p.registration_ref = self.registration_ref(p.size)
        return p

    def registration_ref(self, size=None):
        """(49, 2) inner-corner pixels of the calibration's empty-board frames (NaN = not measured) at frame `size`:
        the drift zero point (GridRegistration ref). Stored by --calibrate-empty; for a baseline saved before that,
        measured once from its saved empty_*.png frames (in memory, nothing written). None if unavailable."""
        reg = self.base.get("registration")
        if reg is None:
            if not hasattr(self, "_reg_lazy"):
                self._reg_lazy = self._measure_reference_from_source()
            reg = self._reg_lazy
        return reference_array(reg, size)

    def _measure_reference_from_source(self) -> dict | None:
        src = self.base.get("source")
        if not src or "projector" not in self.base:
            return None
        d = Path(src) if Path(src).is_absolute() else common.REPO / src
        frames = self.source_frames("empty_*.png")
        size = tuple(self.base.get("size") or ())
        if not frames or (size and (frames[0].shape[1], frames[0].shape[0]) != size):
            return None
        reg = measure_grid_reference(frames, BoardProjector.from_dict(self.base["projector"], size=size or None))
        print(f"NOTE: baseline has no stored drift reference: measured from {len(frames)} empty frames in "
              f"{common.rel(d)} ({reg['n']}/49 corners, {reg['method']}); --calibrate-empty stores it", flush=True)
        return reg

    # ------------------------------------------------------------------ features
    def _patches(self, frame, projector, with_clip: bool = False):
        raw = projector.rectify_all(frame, N, MARGIN)
        lab = _lab(raw)
        return (lab, (raw >= CLIP_U8).any(-1)) if with_clip else lab

    def features(self, frame, projector, empty_hint=None, anchor=None) -> np.ndarray:
        """(64, len(FEATURES)) feature matrix for one BGR frame. anchor: expected (gain, offset) of the current light
        (default: the baseline's photometric_anchor); the applied fit is clamped around it."""
        lab, clip = self._patches(frame, projector, with_clip=True)
        gain, offset, raw = self.photometric(lab, empty_hint, clip, anchor=self.anchor if anchor is None else anchor)
        lab = lab.copy()
        lab[..., 0] = (lab[..., 0] - offset) / gain
        cs = self.chroma_scale(gain, offset)
        if cs != 1.0:
            lab[..., 1:] /= cs
        self.last_chroma_scale = cs
        base = self._aligned_base(lab)                                   # (64, n, n, 3) best baseline pixel per pixel
        dE = np.sqrt(((lab - base) ** 2).sum(-1))                       # (64, n, n)
        core = CORE[None]
        d_core = (dE * core).sum((1, 2)) / core.sum()
        d_full = dE.mean((1, 2))
        frac_core = ((dE > DE_TAU) & core).sum((1, 2)) / core.sum()
        d_grad = np.log((_grad(lab[..., 0]) + 1.0) / (self.arr["base_grad"] + 1.0))
        dL_core = np.array([np.median((lab[i, ..., 0] - base[i, ..., 0])[CORE]) for i in range(64)])
        L_chg, C_chg = np.zeros(64), np.zeros(64)
        chroma = np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)
        for i in range(64):
            m = dE[i] > DE_TAU
            if m.sum() < 12:
                m = CORE
            L_chg[i] = np.median(lab[i, ..., 0][m])
            C_chg[i] = np.median(chroma[i][m])
        dL = lab[..., 0] - base[..., 0]
        p90_L_diff = np.percentile(dL[:, CORE], 90, axis=1)
        thr = self.arr["base_gmag_mean"] + np.maximum(2 * self.arr["base_gmag_std"], EDGE_FLOOR)
        edge_frac = (_grad_mag(lab[..., 0])[:, CORE] > thr[:, None]).mean(1)
        self.last_gain, self.last_offset, self.last_photometric_raw = gain, offset, raw
        self.last_L = lab[..., 0].astype(np.float32)                    # normalised L* patches (patch_delta)
        self.last_col_edge = None
        self.last_column, self.last_spine = (self.column_features(frame, projector, gain, offset)
                                             if self.mode == FEATURE_MODE else (None, None))
        return np.column_stack([d_core, d_full, frac_core, d_grad, dL_core, L_chg, C_chg,
                                p90_L_diff, edge_frac]).astype(np.float64)

    def _spine_pixels(self, projector) -> np.ndarray | None:
        """The stored column pixels (the baseline was sampled there), or None if the projection moved > SPINE_MAX_SHIFT_PX
        since calibration (then the column cannot be compared with the empty board pixel for pixel)."""
        uv0 = self.arr["spine_uv"]
        uv = spine_uv(projector, self.base.get("column", COLUMN))
        if uv.shape != uv0.shape or float(np.abs(uv - uv0).max()) > SPINE_MAX_SHIFT_PX:
            if not getattr(self, "_warned_spine", False):
                print("WARNING: the projection differs from the calibration's (arm moved?): 3D column gate off "
                      "(re-run --calibrate-empty at this pose)", flush=True)
                self._warned_spine = True
            return None
        return uv0

    def column_features(self, frame, projector, gain: float = 1.0, offset: float = 0.0):
        """-> ((64, 2) [col_med, col_frac] (NaN = no column reading), (64, n_z) per-height dE profile).
        dE per column pixel vs the empty board at the same pixel (best of a 3x3 grid of +-shift_px offsets, as the base
        differencing), median over the samples across each height bin; L* normalised with the frame's photometric fit."""
        uv = self._spine_pixels(projector)
        nz = len(self.base.get("column", COLUMN)["z_mm"])
        self.last_col_edge = None
        if uv is None:
            return np.full((64, 2), np.nan), np.full((64, nz), np.nan)
        cur = _lab(_sample(frame, uv))
        cur[..., 0] = (cur[..., 0] - offset) / gain
        cs = self.chroma_scale(gain, offset)
        if cs != 1.0:
            cur[..., 1:] /= cs
        dE = np.sqrt(((cur[None] - self.arr["base_spine_lab"]) ** 2).sum(-1)).min(0)      # (64, nz, nw)
        # across-band L* step (see COL_EDGE_VETO): current minus the empty board's largest (over the shifts)
        step_cur = np.abs(np.diff(cur[..., 0], axis=-1)).max(-1)                              # (64, nz)
        step_base = np.abs(np.diff(self.arr["base_spine_lab"][..., 0], axis=-1)).max(-1).max(0)
        edge = step_cur - step_base
        prof = np.median(dE, axis=2)
        h, w = frame.shape[:2]
        s = float(self.base.get("column", COLUMN)["shift_px"])
        inside = ((uv[..., 0] >= s) & (uv[..., 0] <= w - 1 - s) & (uv[..., 1] >= s) & (uv[..., 1] <= h - 1 - s)).all(2)
        prof = np.where(inside, prof, np.nan)
        n_ok = inside.sum(1)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN rows (no column reading) -> NaN
            med = np.nanmedian(np.where(n_ok[:, None] >= SPINE_MIN_BINS, prof, np.nan), axis=1)
            frac = np.nansum(prof > DE_TAU, axis=1) / np.maximum(n_ok, 1)
            self.last_col_edge = np.nanmedian(np.where(inside & (n_ok[:, None] >= SPINE_MIN_BINS), edge, np.nan), axis=1)
        frac = np.where(n_ok >= SPINE_MIN_BINS, frac, np.nan)
        return np.column_stack([med, frac]), prof

    def chroma_scale(self, gain: float, offset: float) -> float:
        """see the module function chroma_scale(); L_ref = the median baseline L* of the board (cached)."""
        bl = self.arr["base_lab"]
        key, L_ref = getattr(self, "_L_ref", (None, None))
        if key is not bl:                                  # recomputed when calibrate_empty replaces the baseline
            L_ref = float(np.median(bl[..., 0]))
            self._L_ref = (bl, L_ref)
        return chroma_scale(gain, offset, L_ref)

    def photometric(self, lab: np.ndarray, empty_hint=None, clip=None, anchor=None):
        """L_cur ~= gain * L_base + offset, fitted on per-square medians of squares believed empty (else all squares,
        with outlier rejection for pieces). Sensor-clipped pixels (any BGR >= CLIP_U8) in either image are excluded, and squares that are
        mostly clipped are dropped, so highlight clipping cannot skew it. Light and dark squares give two well
        separated clusters, so gain and offset are both determined. Returns (gain, offset, (raw_gain, raw_offset));
        the applied values are clamped to anchor gain x GAIN_BOUNDS / anchor offset +-OFFSET_BOUND (anchor None = [1, 0]:
        the absolute bounds)."""
        base_L = self.arr["base_lab"][..., 0].reshape(64, -1)
        cur_L = lab[..., 0].reshape(64, -1)
        base_clip = self.arr.get("base_clip")
        base_clip = (np.zeros_like(base_L, bool) if base_clip is None else base_clip.reshape(64, -1))
        cur_clip = np.zeros_like(cur_L, bool) if clip is None else np.asarray(clip).reshape(64, -1)
        ok = ~base_clip & ~cur_clip
        use = np.asarray(empty_hint, bool) if empty_hint is not None and np.sum(empty_hint) >= 8 else np.ones(64, bool)
        use = use & (ok.mean(1) > 0.5)
        if use.sum() < 6:
            return 1.0, 0.0, (float("nan"), float("nan"))
        x = np.array([np.median(base_L[i][ok[i]]) for i in np.where(use)[0]])
        y = np.array([np.median(cur_L[i][ok[i]]) for i in np.where(use)[0]])
        light = LIGHT[np.where(use)[0]]
        groups = [np.where(light)[0], np.where(~light)[0]]
        two = all(len(g) >= 2 for g in groups)             # both square colours usable -> gain AND offset determined
        def fit(sel):
            if sel.sum() < 4 or np.ptp(x[sel]) < 10:         # one cluster only: gain-only fit through the origin
                return float(np.median(y[sel] / np.maximum(x[sel], 1.0))), 0.0
            a_, b_ = np.polyfit(x[sel], y[sel], 1)
            return float(a_), float(b_)
        def lts(r):
            """the best ~40 % of EACH square colour (a plain global trim can converge on one colour only, which pins
            the offset to 0 and lets the raw fit jump between (0.73, 0) and (0.91, -8) for the same light)"""
            sel = np.zeros(len(x), bool)
            for g in (groups if two else [np.arange(len(x))]):
                sel[g[np.argsort(r[g])[:max(2 if two else 4, int(0.4 * len(g)))]]] = True
            return sel
        # least-trimmed squares, seeded with the robust median ratio: pieces can cover up to half of each square
        # colour (start position, no empty hint), which breaks plain least squares + MAD rejection
        a, b = float(np.median(y / np.maximum(x, 1.0))), 0.0
        for _ in range(5):
            sel = lts(np.abs(y - (a * x + b)))
            a, b = fit(sel)
        r = np.abs(y - (a * x + b))
        core = lts(r)
        sel = r <= max(3.0 * 1.4826 * np.median(r[core]), 1.5)
        if two and not all(sel[g].any() for g in groups):
            sel |= core                                      # keep both colours in the final inlier set
        a, b = fit(sel)
        raw = (float(a), float(b))
        a0, b0 = _anchor(anchor)
        return (float(np.clip(a, a0 * GAIN_BOUNDS[0], a0 * GAIN_BOUNDS[1])),
                float(np.clip(b, b0 - OFFSET_BOUND, b0 + OFFSET_BOUND)), raw)

    def _aligned_base(self, lab: np.ndarray) -> np.ndarray:
        """Per pixel, the baseline pixel within +-SHIFT_PX that is closest in Lab (shift-tolerant differencing)."""
        pad = self.arr["base_lab_pad"].astype(np.float32)
        best = None
        best_d = None
        for dy in range(2 * SHIFT_PX + 1):
            for dx in range(2 * SHIFT_PX + 1):
                cand = pad[:, dy:dy + N, dx:dx + N]
                d = ((lab - cand) ** 2).sum(-1)
                if best is None:
                    best, best_d = cand.copy(), d
                else:
                    m = d < best_d
                    best[m] = cand[m]
                    best_d = np.where(m, d, best_d)
        return best

    # ------------------------------------------------------------------ calibration
    def calibrate_empty(self, frames, projector: BoardProjector, locked: dict | None = None, source: str = "",
                        feature_mode: str = FEATURE_MODE):
        med = np.median(np.stack(frames), 0).astype(np.uint8)
        lab, base_clip = self._patches(med, projector, with_clip=True)
        lab_pad = _lab(projector.rectify_all(med, N + 2 * SHIFT_PX, MARGIN_PAD))
        L_sq = np.median(lab[..., 0].reshape(64, -1), 1)
        light_ok = float(np.mean(L_sq[LIGHT])) > float(np.mean(L_sq[~LIGHT]))
        mis = [SQUARES[i][0] for i in range(64)
               if (LIGHT[i] and L_sq[i] < np.median(L_sq[~LIGHT])) or (not LIGHT[i] and L_sq[i] > np.median(L_sq[LIGHT]))]
        if not light_ok or mis:
            print(f"WARNING: square brightness does not follow the light/dark pattern ({mis[:8]}): check the "
                  f"projection / orientation", flush=True)
        gm = _grad_mag(lab[..., 0])[:, CORE]                                   # (64, n_core)
        self.arr = {"base_lab": lab.astype(np.float32), "base_grad": _grad(lab[..., 0]).astype(np.float32),
                    "base_gmag_mean": gm.mean(1).astype(np.float32), "base_gmag_std": gm.std(1).astype(np.float32),
                    "base_lab_pad": lab_pad.astype(np.float32), "base_clip": base_clip}
        self.base = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "source": source,
                     "size": list(projector.size), "capture": common.capture_tag(projector.size),
                     "projector": projector.to_dict(),
                     "camera_controls": cvn.camera_controls_to_store(locked) if locked else {},
                     "photometric_fit": PHOTOMETRIC_FIT,
                     "patch": {"n": N, "margin": MARGIN, "core_inset": CORE_INSET, "de_tau": DE_TAU, "edge_floor": EDGE_FLOOR, "shift_px": SHIFT_PX},
                     "square_type": {SQUARES[i][0]: ("light" if LIGHT[i] else "dark") for i in range(64)},
                     "square_L": {SQUARES[i][0]: round(float(L_sq[i]), 2) for i in range(64)},
                     "light_dark_check": {"ok": bool(light_ok and not mis), "mismatched": mis},
                     "features": list(FEATURES), "classes": list(CLASSES), "feature_mode": feature_mode}
        if feature_mode == FEATURE_MODE:                   # upright-column baseline: the empty board at those pixels
            uv = spine_uv(projector, COLUMN)
            self.arr["spine_uv"] = uv
            self.arr["base_spine_lab"] = np.stack([_lab(_sample(med, uv + np.float32([dx, dy])))
                                                   for dx, dy in _spine_shifts(COLUMN)]).astype(np.float32)
            self.base["column"] = dict(COLUMN, features=list(COLUMN_FEATURES), floors=COL_GATE_FLOORS)
        elif feature_mode != "flat":
            raise ValueError(f"feature_mode {feature_mode!r}: use '{FEATURE_MODE}' or 'flat'")
        empty = [(self.features(f, projector), self.last_column) for f in frames]
        self.arr["empty_feats"] = np.stack([e[0] for e in empty])                             # (k, 64, F)
        if feature_mode == FEATURE_MODE:
            self.arr["empty_cols"] = np.stack([e[1] for e in empty])                          # (k, 64, 2)
        reg = measure_grid_reference(frames, projector)       # drift zero point: these frames' own corner pixels
        self.base["registration"] = reg
        print(f"empty baseline: {len(frames)} frames, light L {np.mean(L_sq[LIGHT]):.1f} / dark L "
              f"{np.mean(L_sq[~LIGHT]):.1f}, projection {'refined: ' + str(projector.refine_source) if projector.h_valid() else 'FK'}",
              flush=True)
        vp = reg.get("vs_projection_px") or {}
        if reference_array(reg) is not None:
            print(f"drift zero reference: {reg['n']}/49 inner corners measured ({reg['method']}); the projection is off "
                  f"them by median {vp.get('median')} px (max {vp.get('max')})", flush=True)
        else:
            print(f"WARNING: drift zero reference NOT measured ({reg['n']}/49 corners, {reg['method']}): drift "
                  f"registration falls back to the projected corners", flush=True)

    def _register_start(self, frames, projector: BoardProjector, board: chess.Board) -> list:
        """Zero-reference the start capture: measure each frame's drift against the empty-board corners (the clear
        corners of `board`, a fresh estimate from (0, 0): consensus + max_step_px) and warp it back onto the empty
        frames' pixel grid, so the piece models and the empty baseline share one pixel grid and --test / the tracker
        start at (0, 0). Recorded in base['registration']['start']; frames returned unchanged without a reference."""
        if projector is None or not hasattr(projector, "_board_to_px"):
            return list(frames)
        try:
            ref = self.registration_ref(projector.size)
            if ref is None:
                return list(frames)
            if "registration" not in self.base and getattr(self, "_reg_lazy", None):
                self.base["registration"] = self._reg_lazy          # persisted with this baseline from now on
            import game_state_tracker as gst                          # lazy: the tracker imports this module
            try:
                model = gst.ParallaxModel.from_projector(projector)
            except Exception:
                model = None
            idx = gst.free_corners(board, model, str(getattr(projector, "orientation", "black")))
            out, log = [], []
            for f in frames:
                reg = GridRegistration(projector, ref=ref)
                r = reg.estimate(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f, idx)
                out.append(reg.stabilise(f))
                log.append({k: r.get(k) for k in ("ok", "dx", "dy", "n", "n_clear", "reason")})
        except Exception as e:                                        # never blocks training: frames as captured
            print(f"NOTE: start frames not registered ({type(e).__name__}: {e})", flush=True)
            return list(frames)
        self.base.setdefault("registration", {})["start"] = log
        dxy = np.array([[e["dx"], e["dy"]] for e in log if e["ok"]], float)
        bad = [e for e in log if not e["ok"]]
        if len(dxy):
            print(f"start frames vs the empty-board corners: drift dx {np.median(dxy[:, 0]):+.2f} px, "
                  f"dy {np.median(dxy[:, 1]):+.2f} px ({len(dxy)}/{len(log)} frames registered)", flush=True)
        if bad:
            print(f"WARNING: {len(bad)}/{len(log)} start frames NOT registered ({bad[0]['reason']}): if the camera "
                  f"moved between --calibrate-empty and --calibrate-start, recapture both", flush=True)
        return out

    def calibrate_start(self, frames, projector: BoardProjector, board: chess.Board | None = None, strict: bool = True):
        """Train on frames of a KNOWN position (default: the starting position). strict: the frames must match the
        empty-board baseline photometrically (photometric_match), else CalibrationMismatch (--force: warning only)."""
        y = labels_from_board(board or chess.Board())
        empty_hint = y == 0
        frames = self._register_start(frames, projector, board or chess.Board())
        Xs, Cs = [], []
        for f in frames:
            Xs.append(self.features(f, projector, empty_hint))
            Cs.append(self.last_column)
            a, b = self.last_photometric_raw
            if not photometric_readable((a, b), self.anchor):
                raise CalibrationMismatch(
                    f"these frames are not photometrically comparable with the empty-board baseline: "
                    f"L*_now = {a:.2f} x L*_baseline {b:+.1f} (allowed gain {GAIN_BOUNDS}, |offset| <= {OFFSET_BOUND}"
                    f"{'' if self.anchor == (1.0, 0.0) else ' around the anchor ' + str(self.anchor)}).\n"
                    f"The lighting or exposure changed between --calibrate-empty and --calibrate-start. Keep the "
                    f"light and camera.yaml exposure fixed and re-run BOTH --calibrate-empty and --calibrate-start.")
            ok, msg = photometric_match(self.last_photometric_raw, self.anchor)
            if not ok:
                text = (f"the camera brightness does not match the empty-board baseline: {msg}.\nThe exposure or the "
                        f"light changed since --calibrate-empty (or the controls did not lock: check its readback). Run "
                        f"--lock-camera, or re-run BOTH --calibrate-empty and --calibrate-start.")
                if strict:
                    raise CalibrationMismatch(text)
                print(f"WARNING (--force): {text}", flush=True)
        self.arr["start_feats"] = np.stack(Xs)
        self.arr["start_labels"] = y
        if self.mode == FEATURE_MODE:
            self.arr["start_cols"] = np.stack(Cs)
        self.fit()
        acc = np.mean([np.mean(self.predict_proba(X).argmax(1) == y) for X in Xs])
        loo = []
        for k in range(len(Xs)):          # leave-one-frame-out (frames are correlated: optimistic but catches bugs)
            m, _ = self._robust_fit([X for j, X in enumerate(Xs) if j != k], y)
            loo.append(np.mean(self._proba(m, Xs[k]).argmax(1) == y))
        excl = self.base.get("excluded_from_training", {})
        pred = self.predict_proba(Xs[-1]).argmax(1)
        wrong = {SQUARES[i][0]: f"{CLASSES[y[i]]}->{CLASSES[pred[i]]}" for i in np.where(pred != y)[0]}
        self.base["training"] = {"frames": len(frames), "resubstitution_acc": round(float(acc), 4),
                                 "leave_one_frame_out_acc": round(float(np.mean(loo)), 4) if loo else None,
                                 "misread_last_frame": wrong, "excluded_from_training": excl,
                                 "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        print(f"trained on {len(frames)} start-position frames: accuracy {acc * 100:.1f}% "
              f"({int(round(acc * 64))}/64; leave-one-frame-out {np.mean(loo) * 100:.1f}%)", flush=True)
        if wrong:
            print(f"  misread: {wrong}", flush=True)
        gate = self.base.get("empty_gate", {})
        if gate.get("excluded_empties"):
            print(f"  empty gate: training empties read as pieces (overlap / shadow), left out of its thresholds: "
                  f"{gate['excluded_empties']}", flush=True)
        for tname in ("light", "dark"):
            g = gate.get(tname, {})
            thr = ", ".join(f"{k} <= {v:.3f}" for k, v in g.get("thresholds", {}).items())
            state = "ON " if g.get("enabled") else f"OFF ({g.get('disabled_reason') or 'disabled'})"
            print(f"  empty gate {tname:5s} {state}: {thr}", flush=True)
            cg = gate.get("column", {}).get(tname)
            if cg:
                cthr = ", ".join(f"{k} <= {v:.3f}" for k, v in cg.get("thresholds", {}).items())
                cstate = "ON " if cg.get("enabled") else f"OFF ({cg.get('disabled_reason') or 'disabled'})"
                print(f"  column gate {tname:5s} {cstate}: {cthr}", flush=True)
            if abs(g.get("empty_dL_median", 0)) > DRIFT_WARN_L:
                print(f"  WARNING: empty {tname} squares are {g['empty_dL_median']:+.1f} L* vs the empty-board frames: "
                      f"the light / clipping changed between the two captures (lower exposure or gain so light squares "
                      f"stay below clipping, keep the light fixed, recapture both)", flush=True)
        if excl:
            print(f"  NOT VISIBLE, left out of training: {excl}. These pieces cannot be told from their square in "
                  f"this light (more light / a higher exposure usually fixes it).", flush=True)

    # ------------------------------------------------------------------ model
    def _fit_model(self, Xs, y, exclude=None):
        """Gaussian naive Bayes per square type. exclude: squares left out of training (see _robust_fit)."""
        keep = np.ones(64, bool) if exclude is None else ~np.asarray(exclude, bool)
        X = np.concatenate([x[keep] for x in Xs])
        Y = np.tile(y[keep], len(Xs))
        T = np.tile(LIGHT[keep], len(Xs))
        if "empty_feats" in self.arr:                      # the empty-board frames are extra 'empty' examples
            E = self.arr["empty_feats"].reshape(-1, len(FEATURES))
            X = np.concatenate([X, E])
            Y = np.concatenate([Y, np.zeros(len(E), int)])
            T = np.concatenate([T, np.tile(LIGHT, len(self.arr["empty_feats"]))])
        pooled = X.std(0) + 1e-6
        model = {}
        for t, tname in ((True, "light"), (False, "dark")):
            model[tname] = {}
            for c, cname in enumerate(CLASSES):
                Xc = X[(T == t) & (Y == c)]
                if len(Xc) == 0:
                    Xc = X[Y == c]
                mu = Xc.mean(0)
                var = np.maximum(Xc.var(0), (0.15 * pooled) ** 2) + 1e-6
                model[tname][cname] = {"mu": mu.tolist(), "var": var.tolist(), "n": int(len(Xc))}
        return model

    def _robust_fit(self, Xs, y, iters: int = 2):
        """Fit, then drop squares whose OWN label the model finds implausible (mean posterior < 0.5 across frames)
        and refit. A piece that is invisible in this lighting (matte black on a black square) would otherwise
        drag its class model onto empty-looking squares and turn real empties into false pieces."""
        exclude = np.zeros(64, bool)
        model = self._fit_model(Xs, y)
        for _ in range(iters):
            p_true = np.mean([self._proba(model, X)[np.arange(64), y] for X in Xs], axis=0)
            new = (p_true < 0.5) & (y != 0)       # empty squares (ranks 3-6) anchor the empty class: never dropped
            if not (new & ~exclude).any():
                break
            exclude |= new
            model = self._fit_model(Xs, y, exclude)
        return model, exclude

    def _fit_gate(self, Xs, y, model=None) -> dict:
        """Empty-gate thresholds per square type from that type's training empties x GATE_MARGIN, with two guards
        so the gate can never turn a real piece into '.':
          1. Stage-1 screen (model given): a nominally empty training square the naive-Bayes model does NOT read as
             empty in some frame is contaminated -- perspective overlap of a rank-7 piece onto rank 6 (d6 / f6 / h6
             on the floor sheet), a shadow -- and is left out of the statistics (it would stretch the thresholds).
          2. The gate of a square type is DISABLED when any start-position piece of that type would pass it in any
             training frame (pieces_under_gate non-empty); the naive-Bayes model alone then decides those squares."""
        idx = {f: FEATURES.index(f) for f in GATE_FEATURES + ("dL_core",)}
        Xs = np.stack(Xs)                                          # (k, 64, F)
        bad = np.zeros(64, bool)
        if model is not None:
            for X in Xs:
                bad |= (self._proba(model, X).argmax(1) != 0) & (y == 0)
        gate = {"features": list(GATE_FEATURES), "margin": GATE_MARGIN,
                "excluded_empties": sorted(SQUARES[i][0] for i in np.where(bad)[0])}
        for t, tname in ((True, "light"), (False, "dark")):
            use = (y == 0) & (LIGHT == t) & ~bad
            E = [Xs[:, use].reshape(-1, len(FEATURES))]
            if "empty_feats" in self.arr:
                E.append(self.arr["empty_feats"][:, LIGHT == t].reshape(-1, len(FEATURES)))
            E = np.concatenate(E)
            if len(E) == 0:
                gate[tname] = {"enabled": False, "thresholds": {}, "empty_dL_median": 0.0, "pieces_under_gate": [],
                               "disabled_reason": "no clean training empties of this square type"}
                continue
            thr = {}
            for f in GATE_FEATURES:
                m = float(E[:, idx[f]].max())
                thr[f] = max(m * GATE_MARGIN if m > 0 else m + abs(m) * (GATE_MARGIN - 1), m + 1e-6, GATE_FLOORS[f])
            drift = float(np.median(Xs[:, use, idx["dL_core"]])) if use.any() else 0.0
            occ = (y != 0) & (LIGHT == t)
            under = np.ones(Xs[:, occ].shape[:2], bool)
            for f in GATE_FEATURES:
                under &= Xs[:, occ, idx[f]] <= thr[f]
            pieces = sorted({SQUARES[i][0] for i in np.where(occ)[0][under.any(0)]})
            why = []                                     # every cause is reported, not just the first
            if pieces:
                why.append(f"start-position pieces {pieces} would pass it (would be overwritten to empty)")
            if thr["frac_core"] > GATE_MAX_FRAC:
                why.append(f"frac_core gate {thr['frac_core']:.3f} > {GATE_MAX_FRAC}: training empties do not "
                           f"match the baseline")
            gate[tname] = {"enabled": not why, "thresholds": thr, "empty_dL_median": round(drift, 2),
                           "pieces_under_gate": pieces, "disabled_reason": "; ".join(why) or None}
        return gate

    def _fit_column_gate(self, Cs, y) -> dict:
        """Column gate thresholds per square type: the largest (col_med, col_frac) of that type's training empties x
        GATE_MARGIN, at least COL_GATE_FLOORS. All nominal empties count (an overlap square such as d6 has a covered
        base but a clean column -- the case the gate exists for). Same safeguard as the base gate: DISABLED for a square
        type if any start-position piece of that type would pass it in any training frame (pieces_under_gate)."""
        Cs = np.stack(Cs)                                          # (k, 64, 2), NaN = no column reading
        gate = {"features": list(COLUMN_FEATURES), "margin": GATE_MARGIN, "floors": dict(COL_GATE_FLOORS)}
        for t, tname in ((True, "light"), (False, "dark")):
            E = [Cs[:, (y == 0) & (LIGHT == t)].reshape(-1, len(COLUMN_FEATURES))]
            if "empty_cols" in self.arr:
                E.append(self.arr["empty_cols"][:, LIGHT == t].reshape(-1, len(COLUMN_FEATURES)))
            E = np.concatenate(E)
            E = E[np.isfinite(E).all(1)]
            if len(E) == 0:
                gate[tname] = {"enabled": False, "thresholds": {}, "pieces_under_gate": [],
                               "disabled_reason": "no column readings on training empties of this square type"}
                continue
            thr = {f: max(float(E[:, j].max()) * GATE_MARGIN, COL_GATE_FLOORS[f]) for j, f in enumerate(COLUMN_FEATURES)}
            occ = np.where((y != 0) & (LIGHT == t))[0]
            under = np.ones((len(Cs), len(occ)), bool)
            for j, f in enumerate(COLUMN_FEATURES):
                under &= Cs[:, occ, j] <= thr[f]                  # NaN compares False: never "under"
            pieces = sorted({SQUARES[i][0] for i in occ[under.any(0)]})
            gate[tname] = {"enabled": not pieces, "thresholds": thr, "pieces_under_gate": pieces,
                           "disabled_reason": (f"start-position pieces {pieces} would pass it (would be overwritten "
                                               f"to empty)") if pieces else None}
        return gate

    def column_gate_mask(self, C) -> np.ndarray:
        """Squares whose own upright column matches the empty board (see _fit_column_gate); none without a column
        reading (flat baseline, projection moved, column out of frame)."""
        gate = (self.base.get("empty_gate") or {}).get("column") or {}
        out = np.zeros(64, bool)
        if C is None:
            return out
        for t, tname in ((True, "light"), (False, "dark")):
            g = gate.get(tname)
            if not g or not g.get("enabled"):
                continue
            m = LIGHT == t
            for j, f in enumerate(COLUMN_FEATURES):
                m = m & (C[:, j] <= g["thresholds"][f])
            out |= m
        return out

    def gate_mask(self, X) -> np.ndarray:
        """Squares whose features match their empty baseline (see _fit_gate)."""
        gate = self.base.get("empty_gate") or {}
        out = np.zeros(64, bool)
        for t, tname in ((True, "light"), (False, "dark")):
            g = gate.get(tname)
            if not g or not g.get("enabled"):
                continue
            m = LIGHT == t
            for f, thr in g["thresholds"].items():
                m = m & (X[:, FEATURES.index(f)] <= thr)
            out |= m
        return out

    def fit(self):
        Xs = list(self.arr["start_feats"])
        y = self.arr["start_labels"]
        self.base["model"], excl = self._robust_fit(Xs, y)
        self.base["excluded_from_training"] = {SQUARES[i][0]: CLASSES[y[i]] for i in np.where(excl)[0]}
        # empty gate: a square whose patch matches its baseline in colour (d_core, frac_core) AND in structure
        # (edge_frac, d_grad) is EMPTY, whatever the naive-Bayes model says. Thresholds per square type (light / dark)
        # from that type's training empties (start-frame ranks 3-6 + the empty-board frames) x GATE_MARGIN.
        self.base["empty_gate"] = self._fit_gate(Xs, y, self.base["model"])
        if self.mode == FEATURE_MODE and "start_cols" in self.arr:
            # column gate (3D): a square whose own upright column is clean is EMPTY even if its base footprint is
            # covered by a taller neighbour's body (Qd3 over d2)
            self.base["empty_gate"]["column"] = self._fit_column_gate(list(self.arr["start_cols"]), y)

    @staticmethod
    def _loglik(model, X):
        ll = np.zeros((64, 3))
        for i in range(64):
            m = model["light" if LIGHT[i] else "dark"]
            for c, cname in enumerate(CLASSES):
                mu, var = np.array(m[cname]["mu"]), np.array(m[cname]["var"])
                ll[i, c] = -0.5 * (((X[i] - mu) ** 2) / var + np.log(2 * np.pi * var)).sum()
        return ll

    def _proba(self, model, X):
        ll = self._loglik(model, X) / TEMPERATURE
        ll -= ll.max(1, keepdims=True)
        p = np.exp(ll)
        return p / p.sum(1, keepdims=True)

    def predict_proba(self, X):
        return self._proba(self.base["model"], X)

    def classify(self, frame, projector, empty_hint=None, anchor=None) -> dict:
        """-> {probs (64, 3), states [64], conf [64], outlier [64], per_square {sq: {...}}, gain,
        patch_L (64, N, N) photometrically normalised L* patches (frame-to-frame patch_delta)}.
        anchor: the expected (gain, offset) of the current light (default: the baseline's photometric_anchor, [1, 0]
        unless re-anchored); photometric_ok and the applied-fit clamp are relative to it (the tracker adapts it slowly)."""
        if not self.trained:
            raise SystemExit("classifier not trained: run --calibrate-start")
        self.check_compatible()
        anchor = self.anchor if anchor is None else _anchor(anchor)
        X = self.features(frame, projector, empty_hint, anchor=anchor)
        C = self.last_column
        p = self.predict_proba(X)
        base_gated = self.gate_mask(X)
        col_gated = self.column_gate_mask(C)
        E = self.last_col_edge
        col_vetoed = np.zeros(64, bool)
        if E is not None:                  # an edge inside the column: a piece pushed off-centre, keep the base reading
            col_vetoed = col_gated & (np.nan_to_num(E, nan=-np.inf) >= COL_EDGE_VETO)
            col_gated = col_gated & ~col_vetoed
        gated = base_gated | col_gated
        if gated.any():
            p = p.copy()
            p[gated] = [0.98, 0.01, 0.01]
        # far from every class (e.g. a hand): normalised distance to the best class
        ll = self._loglik(self.base["model"], X)
        outlier = (-ll.max(1) / len(FEATURES)) > 12.0
        states = [CLASSES[k] for k in p.argmax(1)]
        conf = p.max(1)
        per = {SQUARES[i][0]: {"state": states[i], "p": np.round(p[i], 3).tolist(), "conf": round(float(conf[i]), 3),
                               "outlier": bool(outlier[i]), "empty_gate": bool(gated[i]),
                               "column_gate": bool(col_gated[i])} for i in range(64)}
        if C is not None:
            for i in range(64):
                per[SQUARES[i][0]].update(col_med=None if np.isnan(C[i, 0]) else round(float(C[i, 0]), 2),
                                          col_frac=None if np.isnan(C[i, 1]) else round(float(C[i, 1]), 3),
                                          col_edge=None if E is None or np.isnan(E[i]) else round(float(E[i]), 2),
                                          column_vetoed=bool(col_vetoed[i]))
        a, b = self.last_photometric_raw
        return {"probs": p, "states": states, "conf": conf, "outlier": outlier, "per_square": per,
                "column": C, "column_gated": col_gated, "column_vetoed": col_vetoed, "col_edge": E,
                "spine": self.last_spine, "feature_mode": self.mode,
                "features": X, "patch_L": self.last_L, "gain": self.last_gain, "offset": self.last_offset,
                "photometric_ok": photometric_readable((a, b), anchor),
                "photometric_raw": [round(a, 3), round(b, 2)], "photometric_anchor": [round(anchor[0], 4),
                                                                                       round(anchor[1], 3)]}


# --------------------------------------------------------------------------- start-position orientation
# The empty sheet fixes the labels only up to a half turn (a1 dark: 0 or 180 deg; board_projector.label_lattice). The
# starting pieces settle it: they stand on two opposite bands (ranks 1-2 + 7-8, or -- set up across the sheet --
# files a-b + g-h), and the brighter band is White. 90 / 270 deg cannot be relabelled on this sheet (a1 would be light,
# so every per-colour model would be wrong): it is refused with a fix.
ORIENT = {"occ_ratio": 1.5,      # median core dE of the occupied bands >= this x the other bands (floor 1 dE)
          "white_gap_L": 8.0}    # the two piece bands' median L* of the changed pixels must differ by >= this


def infer_start_orientation(clf: "SquareClassifier", frames, projector) -> dict:
    """Where the STARTING position stands under the current labels, from per-square change vs the empty baseline
    (calibrate_empty must have run): -> {rotation 0 / 90 / 180 / 270 (the relabel() that puts White on ranks 1-2),
    axis 'ranks' / 'files', scores}. Raises CalibrationMismatch when the bands or the colours are not clear."""
    X = np.mean([clf.features(f, projector) for f in frames], axis=0)
    d = X[:, FEATURES.index("d_core")]
    Lc = X[:, FEATURES.index("L_chg")]
    fi = np.array([f for _, f, _ in SQUARES])
    ri = np.array([r for _, _, r in SQUARES])
    rank_band = np.isin(ri, (1, 2, 7, 8)) & np.isin(fi, (2, 3, 4, 5))       # occupied only if pieces stand on ranks
    file_band = np.isin(fi, (0, 1, 6, 7)) & np.isin(ri, (3, 4, 5, 6))       # occupied only if they stand on files
    occ_r, occ_f = float(np.median(d[rank_band])), float(np.median(d[file_band]))
    scores = {"occupancy_ranks_1278": round(occ_r, 2), "occupancy_files_abgh": round(occ_f, 2)}
    k = ORIENT["occ_ratio"]
    if occ_r >= k * max(occ_f, 1.0):
        axis, A, B, names = "ranks", np.isin(ri, (1, 2)), np.isin(ri, (7, 8)), ("ranks 1-2", "ranks 7-8")
    elif occ_f >= k * max(occ_r, 1.0):
        axis, A, B, names = "files", np.isin(fi, (0, 1)), np.isin(fi, (6, 7)), ("files a-b", "files g-h")
    else:
        raise CalibrationMismatch(f"cannot tell where the starting pieces stand (median change {occ_r:.1f} on ranks "
                                  f"1-2 / 7-8 vs {occ_f:.1f} on files a-b / g-h): set up the full starting position, "
                                  f"hands away")
    LA, LB = float(np.median(Lc[A])), float(np.median(Lc[B]))
    scores.update(axis=axis, L_band={names[0]: round(LA, 1), names[1]: round(LB, 1)})
    if abs(LA - LB) < ORIENT["white_gap_L"]:
        raise CalibrationMismatch(f"cannot tell White from Black: the piece bands {names[0]} / {names[1]} read L* "
                                  f"{LA:.1f} / {LB:.1f} (needs a gap >= {ORIENT['white_gap_L']:g})")
    white_A = LA > LB
    rot = {("ranks", True): 0, ("ranks", False): 180, ("files", True): 270, ("files", False): 90}[(axis, white_A)]
    return {"rotation": rot, "axis": axis, "white_on": names[0] if white_A else names[1], "scores": scores}


def orient_and_calibrate(clf: "SquareClassifier", empty_frames, start_frames, projector, strict: bool = True) -> dict:
    """calibrate_start() after checking the labels against the starting pieces (infer_start_orientation):
    0 deg -> train; 180 deg -> projector.relabel(180), the empty baseline recomputed from empty_frames under the new
    labels, then train; 90 / 270 deg -> CalibrationMismatch (pieces along the files: a1 must be dark at White's left).
    Recorded in base['orientation_check']. -> that record."""
    o = infer_start_orientation(clf, start_frames, projector)
    rot = o["rotation"]
    if rot in (90, 270):
        raise CalibrationMismatch(
            f"the starting pieces stand along the files (White on {o['white_on']}): on this sheet a1 must be a DARK "
            f"square at White's left, so White stands on ranks 1-2. Turn the PIECES (not the sheet) by 90 deg and "
            f"set them up again")
    if rot == 180:
        if not empty_frames:
            raise CalibrationMismatch(
                "White stands on ranks 7-8 of the current labels (the board was labelled the wrong way round), and the "
                "empty-board frames needed to relabel it are gone: re-run --calibrate-empty (or setup_board.py)")
        print("NOTE: White stands on ranks 7-8 of the current labels: relabelling the board by 180 deg and "
              "recomputing the empty-board baseline from its frames", flush=True)
        keep = {k: clf.base[k] for k in ("pose", "preflight", "camera_controls", "source", "photometric_anchor")
                if k in clf.base}
        projector.relabel(180)
        clf.calibrate_empty(empty_frames, projector, None, source=keep.get("source", ""), feature_mode=clf.mode)
        clf.base.update(keep)
        o2 = infer_start_orientation(clf, start_frames, projector)
        if o2["rotation"] != 0:
            raise CalibrationMismatch(f"relabelled by 180 deg, but the pieces now read as {o2['rotation']} deg off: "
                                      f"check the starting position and recapture")
    clf.calibrate_start(start_frames, projector, strict=strict)
    clf.base["orientation_check"] = {"rotation_found": rot, "relabelled": rot == 180, "white_on": o["white_on"],
                                     "scores": o["scores"], "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    return clf.base["orientation_check"]


# --------------------------------------------------------------------------- display
def ascii_board(states, conf=None, orientation="white") -> str:
    sym = {"empty": ".", "white": "W", "black": "B"}
    ranks = range(8, 0, -1) if orientation == "white" else range(1, 9)
    files = range(8) if orientation == "white" else range(7, -1, -1)
    lines = []
    for r in ranks:
        row = []
        for f in files:
            i = (r - 1) * 8 + f
            s = sym[states[i]]
            if conf is not None and conf[i] < 0.6:
                s = s.lower() if s != "." else "?"
            row.append(s)
        lines.append(f"{r} " + " ".join(row))
    lines.append("  " + " ".join("abcdefgh"[f] for f in files))
    return "\n".join(lines)


def draw_states(frame, projector, res, extra: str = "") -> np.ndarray:
    vis = projector.draw(frame, labels=False, show_fk=False)
    cent = projector.square_centres_px()
    fs = vis.shape[1] / 1920
    for i, (name, _, _) in enumerate(SQUARES):
        c = cent[name]
        st, cf = res["states"][i], float(res["conf"][i])
        rad = int(18 * fs) + 4
        col = {"empty": (128, 128, 128), "white": (255, 255, 255), "black": (30, 30, 30)}[st]
        if st != "empty":
            cv2.circle(vis, (int(c[0]), int(c[1])), rad, col, -1, cv2.LINE_AA)
        ring = (0, 220, 0) if cf >= 0.8 else (0, 200, 255) if cf >= 0.6 else (0, 0, 255)
        cv2.circle(vis, (int(c[0]), int(c[1])), rad, ring, 2, cv2.LINE_AA)
        cv2.putText(vis, f"{cf:.2f}", (int(c[0] - 16 * fs), int(c[1] + rad + 14 * fs)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45 * fs + 0.15, ring, 1, cv2.LINE_AA)
    if extra:
        cv2.putText(vis, extra, (12, vis.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * fs + 0.2, (0, 255, 255), 2, cv2.LINE_AA)
    return vis


# --------------------------------------------------------------------------- pre-flight (30 mm floor sheet)
PREFLIGHT = {"edge_margin_px": 15.0, "max_clip_frac": 0.01, "min_square_px": 40.0}


def preflight(frame, projector: BoardProjector, edge_margin_px: float | None = None,
              max_clip_frac: float | None = None, min_square_px: float | None = None) -> dict:
    """Checks run on the EMPTY board before a baseline is saved. Thresholds are for 1280x720 and scale with the frame
    width. Returns {ok, problems, coverage_margin_px, clip_frac_light, median_square_px}."""
    sc = frame.shape[1] / 1280.0
    edge = (PREFLIGHT["edge_margin_px"] if edge_margin_px is None else edge_margin_px) * sc
    max_clip = PREFLIGHT["max_clip_frac"] if max_clip_frac is None else max_clip_frac
    min_sq = (PREFLIGHT["min_square_px"] if min_square_px is None else min_square_px) * sc
    h, w = frame.shape[:2]
    fs, rs = np.meshgrid(np.arange(9) - 0.5, np.arange(9) + 0.5, indexing="ij")
    grid = projector._board_to_px(np.column_stack([fs.ravel(), rs.ravel()])).reshape(9, 9, 2)   # [file edge, rank edge]
    margin = float(np.min(np.stack([grid[..., 0], grid[..., 1], w - 1 - grid[..., 0], h - 1 - grid[..., 1]])))
    edges = np.concatenate([np.linalg.norm(np.diff(grid, axis=0), axis=-1).ravel(),
                            np.linalg.norm(np.diff(grid, axis=1), axis=-1).ravel()])
    med_sq = float(np.median(edges))
    raw = projector.rectify_all(frame, N, MARGIN)
    clip = (raw >= CLIP_U8).any(-1)
    clip_light = float(clip[LIGHT].mean())
    problems = []
    if margin < edge:
        problems.append(f"coverage: the 81 grid corners must lie >= {edge:.0f} px inside the frame (closest "
                        f"{margin:.0f} px): re-pose the arm so the whole 240 mm board is in view")
    if clip_light > max_clip:
        problems.append(f"cream clipping: {clip_light * 100:.1f} % of light-square pixels are >= {CLIP_U8} "
                        f"(max {max_clip * 100:.0f} %): lower exposure_time_absolute in custom/config/camera.yaml "
                        f"(vision_controls) or dim / diffuse the light")
    if med_sq < min_sq:
        problems.append(f"square size: median square edge {med_sq:.1f} px < {min_sq:.0f} px: move the camera closer")
    return {"ok": not problems, "problems": problems, "coverage_margin_px": round(margin, 1),
            "clip_frac_light": round(clip_light, 4), "median_square_px": round(med_sq, 1)}


def _report_preflight(pf: dict, force: bool, od: Path | None = None):
    print(f"pre-flight: corner margin {pf['coverage_margin_px']} px, cream clipping "
          f"{pf['clip_frac_light'] * 100:.2f} %, median square {pf['median_square_px']} px", flush=True)
    if pf["ok"]:
        return
    msg = "PRE-FLIGHT FAILED:\n  " + "\n  ".join(pf["problems"])
    if not force:
        raise SystemExit(msg + f"\nbaseline NOT saved{f' (frames kept in {common.rel(od)})' if od else ''}; "
                               f"pass --force to override")
    print(msg + "\n(--force: saving anyway)", flush=True)


# --------------------------------------------------------------------------- CLI
def _projector_for_calibration(frame, q6, size, click_refine: bool) -> BoardProjector:
    proj = BoardProjector(q6=q6, size=size)
    if not proj.refine_with_corners(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)):
        if click_refine:
            proj.click_refine(frame)
        else:
            print("using FK projection (crops may be off by up to ~8 px); pass --click-refine to click the 4 outer corners",
                  flush=True)
    return proj


def cmd_calibrate_empty(args):
    size = cvn.parse_size(args.res)
    q6, qsrc = cvn.get_joints(args.no_serial, pose=args.pose)
    print(f"joints ({qsrc}): {np.round(q6, 2).tolist()}  pose {args.pose}", flush=True)
    if args.save_pose:
        if not qsrc.startswith("follower"):
            raise SystemExit("--save-pose needs a live read-only joint read (drop --no-serial; free the port)")
        cvn.save_pose(args.pose, q6, "square_classifier.py --calibrate-empty --save-pose")
    input("EMPTY the board completely (no pieces, no hands), then press Enter... ")
    cap, locked = cvn.open_vision_camera(size)          # camera.yaml vision_controls -> manual lock + readback
    try:
        med, frames = cvn.average_frames(cap, args.frames)
    finally:
        cap.release()
    if not locked.get("verified", False):
        msg = f"camera controls did not lock (readback: {locked.get('problems')})"
        if not args.force:
            raise SystemExit(f"NOT SAVED: {msg}; fix the camera (v4l2-ctl -l) and re-run, or pass --force")
        print(f"WARNING (--force): {msg}", flush=True)
    od = cvn.out_dir("calib")
    for k, f in enumerate(frames):
        cv2.imwrite(str(od / f"empty_{k:02d}.png"), f)
    proj = _projector_for_calibration(med, q6, size, args.click_refine)
    cv2.imwrite(str(od / "projection.jpg"), proj.draw(med))
    (od / "meta.json").write_text(json.dumps({"projector": proj.to_dict(),
                                              "camera_controls": cvn.camera_controls_to_store(locked),
                                              "capture": common.capture_tag(size),
                                              "joints_source": qsrc, "pose": args.pose}, indent=2))
    pf = preflight(med, proj)
    _report_preflight(pf, args.force, od)
    clf = SquareClassifier()
    clf.calibrate_empty(frames, proj, locked, source=common.rel(od), feature_mode=args.feature_mode)
    clf.base.update(pose=args.pose, preflight=pf)
    clf.save(pose=args.pose)
    print(f"frames + overlay in {common.rel(od)}; next: --calibrate-start", flush=True)


def cmd_calibrate_start(args):
    clf = SquareClassifier.load(pose=args.pose)
    size = tuple(clf.base["size"])
    q6, qsrc = cvn.get_joints(args.no_serial, pose=args.pose)
    proj = clf.projector(q6=q6, size=size)
    if clf.base["projector"].get("H") is not None and not proj.h_valid():
        print("WARNING: the arm moved since --calibrate-empty: redo --calibrate-empty at this pose", flush=True)
    cap, _ = cvn.open_vision_camera(size, clf.base.get("camera_controls") or None)
    try:
        input("Set up the STANDARD STARTING POSITION (white on ranks 1-2), hands away, then press Enter... ")
        _, frames = cvn.average_frames(cap, args.frames)
    finally:
        cap.release()
    od = Path(clf.base.get("source") or cvn.out_dir("calib"))
    od = common.REPO / od if not od.is_absolute() else od
    od.mkdir(parents=True, exist_ok=True)
    for k, f in enumerate(frames):
        cv2.imwrite(str(od / f"start_{k:02d}.png"), f)
    try:
        if args.no_orient:
            clf.calibrate_start(frames, proj, strict=not args.force)
        else:
            oc = orient_and_calibrate(clf, clf.source_frames("empty_*.png"), frames, proj, strict=not args.force)
            print(f"orientation: White on {oc['white_on']} ({'relabelled 180 deg' if oc['relabelled'] else 'labels OK'})",
                  flush=True)
            if oc["relabelled"]:
                print("WARNING: custom/config/board_poses.json still has the old labelling (the arm's board pose): "
                      "re-run custom/calibration/board_calibration.py --flip, or custom/scripts/setup_board.py",
                      flush=True)
    except CalibrationMismatch as e:
        raise SystemExit(f"NOT SAVED: {e}\n(frames kept in {common.rel(od)})")
    res = clf.classify(frames[-1], proj, empty_hint=start_labels() == 0)
    print(ascii_board(res["states"], res["conf"], "white"))
    cv2.imwrite(str(od / "start_classified.jpg"), draw_states(frames[-1], proj, res, "start position"))
    clf.save(pose=args.pose)


def cmd_test(args):
    clf = SquareClassifier.load(pose=args.pose)
    if args.image:
        frame = cv2.imread(args.image)
        q6 = None
    else:
        q6, _ = cvn.get_joints(args.no_serial, pose=args.pose)
        cap, _ = cvn.open_vision_camera(tuple(clf.base["size"]), clf.base.get("camera_controls") or None)
        try:
            frame, _ = cvn.average_frames(cap, 3)
        finally:
            cap.release()
    proj = clf.projector(q6=q6, size=(frame.shape[1], frame.shape[0]))
    raw, reg = frame, None
    if not args.no_register:
        import game_state_tracker as gst     # lazy: the tracker imports this module
        board = chess.Board(args.fen) if args.fen else chess.Board()
        kept, info = gst.revalidate_h(proj, frame, board)
        moved = info.get("joint_dev_deg") is not None and info["joint_dev_deg"] > 0.3
        if moved:
            print(f"projection: {'refined H kept (registered)' if kept else 'FK'}; joints off the calibrated pose by "
                  f"{info['joint_dev_deg']:.2f} deg ({info.get('reason') or 'registration ok'})", flush=True)
        # from (0, 0) = the calibration frames, at most max_step_px; only joints off the calibrated pose (the arm
        # really moved) allow a larger first step
        frame, reg = gst.register_frame(proj, frame, board, moved=moved)
        src = ("calibration corners" if reg.get("ref") == "calibration"
               else "PROJECTED corners (no calibration reference: re-run --calibrate-empty)")
        print(f"camera drift since calibration: dx {reg['dx']:+.2f} px, dy {reg['dy']:+.2f} px "
              f"({reg.get('model') or 'none'} on {reg.get('n', 0)} of {reg.get('n_clear', 0)} clear corners; "
              f"reference: {src}{'' if reg['ok'] else '; NOT applied: ' + str(reg.get('reason'))})", flush=True)
    res = clf.classify(frame, proj)
    print(ascii_board(res["states"], res["conf"], "white"))
    low = [n for n, d in res["per_square"].items() if d["conf"] < 0.6]
    print(f"photometric fit L*_now = {res['photometric_raw'][0]:.3f} x L*_base {res['photometric_raw'][1]:+.2f}"
          f" (applied gain {res['gain']:.3f}, offset {res['offset']:+.2f}); low-confidence squares: {low or 'none'}")
    if not res["photometric_ok"]:
        print("WARNING: lighting / exposure differs from the empty-board baseline beyond the allowed range: "
              "results are unreliable; recalibrate (--calibrate-empty, then --calibrate-start)")
    elif not photometric_match(res["photometric_raw"], _anchor(clf.base.get("photometric_anchor")))[0]:
        print(f"WARNING: camera brightness drifted from the baseline ({photometric_match(res['photometric_raw'], _anchor(clf.base.get('photometric_anchor')))[1]}): "
              f"run --lock-camera; if it still fails, --calibrate-empty + --calibrate-start")
    gated = [n for n, d in res["per_square"].items() if d["empty_gate"]]
    colg = [n for n, d in res["per_square"].items() if d.get("column_gate")]
    vet = [n for n, d in res["per_square"].items() if d.get("column_vetoed")]
    print(f"{len(gated)} squares matched their empty baseline (empty gate; {len(colg)} by their clean 3D column, "
          f"feature_mode {res['feature_mode']})")
    if vet:
        print(f"column edge veto (clean column but an edge in it: piece off-centre? re-centre it): {', '.join(vet)}")
    od = cvn.out_dir("classify")
    cv2.imwrite(str(od / "frame.png"), raw)
    cv2.imwrite(str(od / "classified.jpg"), draw_states(frame, proj, res))
    (od / "result.json").write_text(json.dumps(res["per_square"], indent=1))
    if reg is not None:            # frame.png is the RAW camera frame (re-test it with --image); the overlay is drawn
        (od / "registration.json").write_text(json.dumps(reg, indent=1, default=str))   # on the registered one
    print(f"overlay: {common.rel(od / 'classified.jpg')}")


def cmd_lock_camera(args):
    """Re-lock the baseline's OWN camera controls (manual flags first), read everything back, verify, check on the
    cleared board that the image still matches the baseline photometrically, and store the complete control record
    (incl. brightness / contrast / gamma / backlight read back) in the baseline. The board is not recalibrated."""
    clf = SquareClassifier.load(pose=args.pose)
    want = clf.base.get("camera_controls") or {}
    if not any(want.get(k) is not None for k in cvn.LOCK_ORDER):
        raise SystemExit(f"{common.rel(cvn.baseline_path(args.pose))} has no camera_controls: run --calibrate-empty")
    size = tuple(clf.base["size"])
    q6, qsrc = cvn.get_joints(args.no_serial, pose=args.pose)
    proj = clf.projector(q6=q6, size=size)
    if clf.base["projector"].get("H") is not None and not proj.h_valid():
        print("WARNING: the arm is not at the calibrated pose: the photometric check may be off", flush=True)
    input("CLEAR the board (no pieces, no hands), then press Enter... ")
    cap, got = cvn.open_vision_camera(size, want)
    try:
        med, _ = cvn.average_frames(cap, args.frames)
    finally:
        cap.release()
    res = clf.classify(med, proj, empty_hint=np.ones(64, bool))
    match, msg = photometric_match(res["photometric_raw"], _anchor(clf.base.get("photometric_anchor")))
    print(f"camera readback: {'OK' if got.get('verified') else 'MISMATCH ' + str(got.get('problems'))}\n"
          f"photometric check vs the baseline (cleared board): {msg} -> {'OK' if match else 'MISMATCH'}", flush=True)
    failed = []
    if not got.get("verified", False):
        failed.append(f"the camera did not accept the locked values ({got.get('problems')})")
    if not match:
        failed.append("the image no longer matches the empty-board baseline (light or exposure changed since it was "
                      "captured): re-run BOTH --calibrate-empty and --calibrate-start")
    if failed and not args.force:
        raise SystemExit("NOT SAVED: " + "; ".join(failed))
    for f in failed:
        print(f"WARNING (--force): {f}", flush=True)
    rec = cvn.camera_controls_to_store(got)
    rec.update(locked_at=time.strftime("%Y-%m-%d %H:%M:%S"),
               photometric_check={"raw": res["photometric_raw"], "ok": bool(match)})
    clf.base["camera_controls"] = rec
    clf.save(pose=args.pose)
    print(f"camera_controls: {rec}", flush=True)


def cmd_train_from(args):
    d = Path(args.train_from)
    meta = json.loads((d / "meta.json").read_text())
    empty = [cv2.imread(str(p)) for p in sorted(d.glob("empty_*.png"))]
    start = [cv2.imread(str(p)) for p in sorted(d.glob("start_*.png"))]
    if not empty:
        raise SystemExit(f"no empty_*.png in {d}")
    fsize = (empty[0].shape[1], empty[0].shape[0])
    if not common.capture_ok(meta.get("capture"), fsize):
        raise SystemExit(f"{d} frames were captured as {meta.get('capture') or f'the native {fsize[0]}x{fsize[1]} mode (a centre crop)'}"
                         f", not {common.capture_tag(fsize)}: re-capture with --calibrate-empty --click-refine")
    proj = BoardProjector.from_dict(meta["projector"], size=fsize)
    pose = meta.get("pose", args.pose)
    med = np.median(np.stack(empty), axis=0).astype(np.uint8)
    pf = preflight(med, proj)
    _report_preflight(pf, args.force)
    clf = SquareClassifier()
    clf.calibrate_empty(empty, proj, meta.get("camera_controls"), source=common.rel(d),
                        feature_mode=args.feature_mode)
    clf.base.update(pose=pose, preflight=pf)
    if start:
        try:
            clf.calibrate_start(start, proj, strict=not args.force)
        except CalibrationMismatch as e:
            raise SystemExit(f"NOT SAVED: {e}")
    clf.save(pose=pose)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--calibrate-empty", action="store_true")
    g.add_argument("--calibrate-start", action="store_true")
    g.add_argument("--test", action="store_true")
    g.add_argument("--train-from", metavar="DIR")
    g.add_argument("--lock-camera", action="store_true", help="re-lock the baseline's camera controls (manual "
                   "exposure / WB, read back + verified) and store the complete record; no board recalibration")
    ap.add_argument("--click-refine", action="store_true", help="with --calibrate-empty: click the 4 outer corners "
                                                                 "if the 7x7 auto-detection fails")
    ap.add_argument("--image", help="with --test: classify a saved frame")
    ap.add_argument("--res", help="WxH (default runtime 1280x720)")
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--no-serial", action="store_true", help="never read the follower; use poses.yaml:POSE")
    ap.add_argument("--pose", default="watch_pose", help="poses.yaml entry; selects empty_board_baseline[_<pose>].json")
    ap.add_argument("--save-pose", action="store_true", help="--calibrate-empty: store the read-only joint read as "
                                                              "poses.yaml:POSE")
    ap.add_argument("--force", action="store_true", help="save even if the pre-flight / camera-lock / photometric "
                                                          "checks fail")
    ap.add_argument("--feature-mode", default=FEATURE_MODE, choices=[FEATURE_MODE, "flat"],
                    help="--calibrate-empty / --train-from: '3d_column' (base footprint + upright column gate, "
                         "default) or 'flat' (base footprint only, as before 2026-12-09)")
    ap.add_argument("--fen", help="--test: the position on the board (default: start); picks the registration corners")
    ap.add_argument("--no-register", action="store_true", help="--test: no camera-drift registration")
    ap.add_argument("--no-orient", action="store_true", help="--calibrate-start: skip the start-position orientation "
                                                             "check (no 180 deg relabelling)")
    ap.add_argument("--release-torque", action="store_true",
                    help="disable follower torque at the end (default: never; the arm keeps holding its pose)")
    args = ap.parse_args()
    try:
        if args.calibrate_empty:
            cmd_calibrate_empty(args)
        elif args.calibrate_start:
            cmd_calibrate_start(args)
        elif args.test:
            cmd_test(args)
        elif args.lock_camera:
            cmd_lock_camera(args)
        else:
            cmd_train_from(args)
    finally:
        if args.release_torque and not (args.no_serial or args.image or args.train_from):
            input("--release-torque: support the arm, then press Enter to disable follower torque ")
            cvn.release_follower_torque()
            print("follower torque disabled", flush=True)


if __name__ == "__main__":
    main()
