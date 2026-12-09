"""Point upstream's sim / vision code at THIS rig's calibration, in memory only (upstream files are never written).

    import common, sim_overrides
    scene = sim_overrides.solve_scene()   # hand-eye solving: model kinematics with ZERO joint offsets
    sim_overrides.apply("use")            # later phases: our hand_eye.json / intrinsics / image window
    scene = sim_overrides.custom_scene()  # a ChessScene whose wrist camera uses our hand-eye mount

Why: chess_sim.config loads the upstream author's assets/hand_eye.json (camera mount + joint zero offsets) at import
time, and lerobot_to_qpos() adds those offsets to every joint vector. Our camera is mounted with a different (90 deg)
roll, and our arm's offsets are not the author's, so neither may leak into our calibration.

ChessScene() regenerates its MJCF inside upstream/chess_sim/scene/ whenever the config key (which includes the hand-eye
state and joint offsets) differs from the stored one. So:
  * solve_scene() builds the stock scene BEFORE touching the config (stored XML matches -> read only) and only then
    zeroes the offsets (lerobot_to_qpos reads them at call time). The scene's camera is the author's mount: never use
    it in solve mode.
  * custom_scene() writes its XML under custom/sim/ and disables the board-texture write; the jaw-geometry cache is
    read-only (raises instead of rewriting upstream's assets/jaw_geometry.json).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import common

SIM_DIR = common.CUSTOM / "sim"
ARM_JOINTS = common.JOINTS[:5]
_state = {"mode": None}


def _config():
    import chess_sim.config as C
    return C


def zero_offsets() -> None:
    C = _config()
    _state.setdefault("orig", (C.HAND_EYE, np.array(C.JOINT_ZERO_OFFSETS_DEG, float).copy()))
    C.HAND_EYE = None
    C.JOINT_ZERO_OFFSETS_DEG = np.zeros(5)
    _state["mode"] = "solve"


def solve_scene():
    """Stock scene (loaded read-only) + zero joint offsets: pure model kinematics for hand-eye solving.

    Built ONCE per process and cached: after zero_offsets() the upstream config key no longer matches the stored
    default XML, so a second ChessScene() would regenerate scene/chess_scene_<hash>.xml and assets/board_texture.png
    INSIDE upstream/ (seen in Phase 3 when the projector and cam_pose_world_exact both asked for a scene)."""
    if _state.get("solve_scene") is not None:
        zero_offsets()
        return _state["solve_scene"]
    if _state["mode"] == "use":
        raise RuntimeError("solve_scene() after apply('use'): building ChessScene now would write into upstream/; "
                           "call solve_scene() first")
    import chess
    from chess_sim.scene import ChessScene
    if "orig" in _state:             # offsets already zeroed: restore the stock config so the stored XML matches
        C = _config()
        C.HAND_EYE, C.JOINT_ZERO_OFFSETS_DEG = _state["orig"][0], _state["orig"][1].copy()
    scene = ChessScene()            # stored default XML matches the untouched config: nothing is written
    scene.set_position(chess.STARTING_FEN)
    zero_offsets()
    _state["solve_scene"] = scene
    return scene


def load_hand_eye(path: Path = common.HAND_EYE_JSON) -> dict:
    if not path.exists():
        raise SystemExit(f"{path} missing: run custom/calibration/hand_eye.py first")
    return json.loads(path.read_text())


def apply(mode: str = "use", hand_eye_path: Path = common.HAND_EYE_JSON) -> None:
    """mode='solve': zero offsets, no camera mount.  mode='use': our hand_eye.json + intrinsics + image window."""
    if mode == "solve":
        zero_offsets()
        return
    C = _config()
    he = load_hand_eye(hand_eye_path)
    C.HAND_EYE = he
    C.JOINT_ZERO_OFFSETS_DEG = np.array([he["joint_zero_offsets_deg"][j] for j in ARM_JOINTS], float)
    if common.INTRINSICS_JSON.exists():
        intr = common.load_intrinsics()
        fx, fy, cx, cy = intr.K[0, 0], intr.K[1, 1], intr.K[0, 2], intr.K[1, 2]
        W, H = intr.size
        fovy = float(np.degrees(2 * np.arctan(H / 2 / fy)))
        C.WRIST_CAMERA_INTRINSICS = dict(
            model="opencv_" + intr.model, image_size=(W, H), fx=fx, fy=fy, cx=cx, cy=cy, dist=tuple(intr.D.tolist()),
            rms_px=json.loads(common.INTRINSICS_JSON.read_text()).get("rms_px"), undistorted_f_px=float(fy),
            fov_v_deg=fovy, fov_h_deg=float(np.degrees(2 * np.arctan(W / 2 / fx))),
            source=common.rel(common.INTRINSICS_JSON))
        C.DEFAULT_CONFIG.wrist_fovy = round(fovy, 4)     # new ChessConfig() instances must set wrist_fovy themselves
    win = common.camera_cfg().get("image_window")
    if win:
        C.WRIST_IMAGE_WINDOW = tuple(float(v) for v in win)
    _state["mode"] = "use"


def patch_upstream_intrinsics(*modules) -> None:
    """Re-point module-level INTR constants of path-loaded upstream modules (scan_check / ready_view / targets).
    scan_check.INTR is a Path; ready_view / targets hold the parsed dict."""
    flat = json.loads(common.INTRINSICS_JSON.read_text())
    for m in modules:
        if not hasattr(m, "INTR"):
            continue
        m.INTR = common.INTRINSICS_JSON if isinstance(m.INTR, Path) else flat


def custom_scene(cfg=None, xml_dir: Path = SIM_DIR):
    """ChessScene built under custom/sim/ with the current (patched) config. Call apply('use') first."""
    C = _config()
    import chess_sim.build_scene as B
    from chess_sim.scene import ChessScene

    B.make_board_texture = lambda path=None, px=96: path     # texture already exists upstream: never rewrite it
    _orig_measure = B.measure_jaw_geometry

    def _measure_readonly(model=None, n_table=41, cache=True):
        if model is None:
            rec = json.loads(Path(B.JAW_GEOMETRY_JSON).read_text())
            if rec.get("arm_files") != B._arm_files_key() or rec.get("n_table") != n_table:
                raise RuntimeError("upstream jaw_geometry.json cache is stale; refusing to rewrite upstream assets")
        return _orig_measure(model, n_table, cache=cache)

    B.measure_jaw_geometry = _measure_readonly
    cfg = cfg or C.DEFAULT_CONFIG
    xml_dir.mkdir(parents=True, exist_ok=True)
    xml = xml_dir / f"chess_scene_{cfg.scene_hash()}.xml"
    return ChessScene(cfg, xml_path=str(xml), rebuild="auto")
