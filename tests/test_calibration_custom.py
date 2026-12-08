"""Offline (no hardware) checks of the Phase 2 custom calibration code.

    PYTHONPATH=upstream/so101-chess:custom conda run -n so101 python tests/test_calibration_custom.py

1. intrinsics: a synthetic 7x7 / 26 mm board seen through known pinhole and fisheye lenses -> upstream's calibrate()
   (driven by custom/calibration/camera_calibration.py) recovers fx, fy, cx, cy within 0.5 %.
2. hand-eye: synthetic photos from sim FK with a known camera mount rolled 90 deg vs the CAD mount, known joint zero
   offsets, pixel noise and a random symmetric corner ordering per photo -> solve() recovers the mount within
   1 mm / 0.2 deg and the offsets (except the unobservable shoulder_pan) within 0.2 deg, and reports ~90 deg roll vs CAD.
3. module loading: upstream calibration modules loaded by path never shadow the custom ones.
Nothing is written to custom/config/ (outputs go to a temp dir).
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom" / "calibration"))
import common  # noqa: E402
import sim_overrides  # noqa: E402
import camera_calibration as cc  # noqa: E402
import hand_eye as che  # noqa: E402

PATTERN, SQ = (7, 7), 0.026
W, H = 1920, 1080
RNG = np.random.default_rng(1)


def rot(axis, deg):
    import cv2
    v = np.asarray(axis, float) / np.linalg.norm(axis) * np.radians(deg)
    return cv2.Rodrigues(v)[0]


def synthetic_views(intr, n=24, noise=0.15):
    obj = common.board_object_points(PATTERN, SQ)
    centre = obj.mean(0)
    imgs = []
    while len(imgs) < n:
        R = rot(RNG.normal(size=3), RNG.uniform(0, 50)) @ rot([0, 0, 1], RNG.uniform(0, 360))
        z = RNG.uniform(0.25, 0.6)
        t = np.array([RNG.uniform(-0.35, 0.35) * z, RNG.uniform(-0.2, 0.2) * z, z]) - R @ centre
        Pc = (R @ obj.T).T + t
        if (Pc[:, 2] < 0.05).any():
            continue
        px = intr.project(Pc)
        if (px[:, 0] < 20).any() or (px[:, 0] > W - 20).any() or (px[:, 1] < 20).any() or (px[:, 1] > H - 20).any():
            continue
        imgs.append(px + RNG.normal(scale=noise, size=px.shape))
    return obj, imgs


def test_intrinsics():
    K = np.array([[1050.0, 0, 955.0], [0, 1048.0, 545.0], [0, 0, 1]])
    for model, D in (("pinhole", np.array([-0.08, 0.02, 0.0005, -0.0003, 0.0])),
                     ("fisheye", np.array([-0.05, 0.01, -0.004, 0.001]))):
        intr = common.Intrinsics(model, K, D, (W, H))
        obj, imgs = synthetic_views(intr)
        res = cc.up.calibrate([obj.astype(np.float32)] * len(imgs), [c.reshape(-1, 1, 2).astype(np.float32) for c in imgs])
        Kf = np.array(res[model]["K"])
        rel = np.abs(np.array([Kf[0, 0], Kf[1, 1], Kf[0, 2], Kf[1, 2]]) / np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2]]) - 1)
        assert rel.max() < 0.005, (model, Kf, rel)
        flat = cc.flat_result(res)
        errs = cc.per_image_errors(res, obj, imgs)
        print(f"intrinsics [{model}]: best={res['best_model']} rms={res[model]['rms_px']:.3f}px "
              f"max rel err {rel.max() * 100:.3f}%  median per-image {np.median(errs):.3f}px  flat keys ok={'K_runtime' in flat}")


def test_hand_eye():
    scene = sim_overrides.solve_scene()
    he_up = che.upstream_hand_eye()
    import chess_sim.build_scene as B
    import chess_sim.config as C
    import mujoco
    assert not np.any(C.JOINT_ZERO_OFFSETS_DEG), "solve mode must zero the author's offsets"
    pos, quat = B.wrist_camera_frame(C.DEFAULT_CONFIG)
    Rm = np.zeros(9)
    mujoco.mju_quat2Mat(Rm, quat)
    R_cad = Rm.reshape(3, 3) @ np.diag([1, -1, -1])
    R_true = R_cad @ rot([0, 0, 1], 90.0) @ rot([1, 0.3, 0], 4.0)
    t_true = pos + np.array([0.004, -0.003, 0.005])
    off_true = np.array([1.2, -2.0, 2.5, -3.0, 1.5])

    intr = common.Intrinsics("pinhole", np.array([[1050.0, 0, 960], [0, 1050.0, 540], [0, 0, 1]]),
                             np.array([-0.05, 0.01, 0, 0, 0]), (W, H))
    det = che.Detector.__new__(che.Detector)
    det.intr, det.obj, det.f = intr, common.board_object_points(PATTERN, SQ), 1050.0

    def cam(q_real):
        Rg, tg = he_up.gripper_pose(scene, q_real + np.r_[off_true, 0])
        return Rg @ R_true, Rg @ t_true + tg

    import json
    q0 = np.array(json.loads((common.UPSTREAM / "chess_sim/assets/watch_pose_scan.json").read_text())["views"][0]["lerobot"], float)
    Rc0, tc0 = cam(q0)
    obj = det.obj
    R_tc = rot([1, 0, 0], 10)                          # board almost facing the camera, +z away from it
    t_tc = np.array([0, 0, 0.30]) - R_tc @ obj.mean(0)
    R_tw, t_tw = Rc0 @ R_tc, Rc0 @ t_tc + tc0          # fixed board pose in the world

    perms = common.grid_orderings(PATTERN)
    samples = []
    while len(samples) < 18:
        dq = np.r_[RNG.uniform(-20, 20), RNG.uniform(-15, 15), RNG.uniform(-18, 18), RNG.uniform(-20, 20),
                   RNG.uniform(-100, 100), 0.0]
        q = q0 + dq
        Rc, tc = cam(q)
        Pw = (R_tw @ obj.T).T + t_tw
        Pc = (Rc.T @ (Pw - tc).T).T
        if (Pc[:, 2] < 0.12).any() or (Pc[:, 2] > 0.6).any():
            continue
        px = intr.project(Pc)
        if (px[:, 0] < 40).any() or (px[:, 0] > W - 40).any() or (px[:, 1] < 40).any() or (px[:, 1] > H - 40).any():
            continue
        px = px + RNG.normal(scale=0.2, size=px.shape)
        p = perms[RNG.integers(len(perms))]           # detector may label the symmetric grid any way
        shuffled = np.empty_like(px)
        shuffled[p] = px                              # shuffled[p[k]] = corner of object point k
        samples.append({"joints": q.tolist(), "corners_px": shuffled})
    with tempfile.TemporaryDirectory() as d:
        full, flat = che.solve(samples, scene, det, Path(d))
    Rc_est, tc_est = np.array(flat["R_cam2gripper_opencv"]), np.array(flat["t_cam2gripper_m"])
    dpos = np.linalg.norm(tc_est - t_true) * 1000
    dang = common.rot_angle(R_true.T @ Rc_est)
    est = np.array([flat["joint_zero_offsets_deg"][j] for j in common.JOINTS[:5]])
    # shoulder_pan offset is unobservable with a free target pose (a base-z rotation of the whole arm is absorbed by
    # target-in-world): the weak prior keeps it at 0. Only the other four are checked.
    doff = np.abs(est[1:] - off_true[1:]).max()
    assert abs(est[0]) < 0.05, est
    print(f"hand-eye: mount error {dpos:.2f} mm / {dang:.3f} deg; offsets max error {doff:.3f} deg; "
          f"rms {flat['rms_px']:.2f}px; roll vs CAD {full['vs_cad_mount']['roll_about_optical_axis_deg']:+.1f} deg")
    assert dpos < 1.0 and dang < 0.2 and doff < 0.2, (dpos, dang, doff)
    assert abs(abs(full["vs_cad_mount"]["roll_about_optical_axis_deg"]) - 90) < 5


def test_loading():
    up_he = common.load_upstream("calibration/hand_eye.py")
    assert Path(up_he.__file__).is_relative_to(common.UPSTREAM)
    assert Path(che.__file__).is_relative_to(common.CUSTOM)
    assert Path(cc.__file__).is_relative_to(common.CUSTOM)
    assert str(common.UPSTREAM / "calibration") not in sys.path, "upstream calibration dir leaked into sys.path"
    print("loading: upstream modules by path, custom modules unshadowed")


if __name__ == "__main__":
    test_loading()
    test_intrinsics()
    test_hand_eye()
    print("ALL OK")
