"""Phase 2B -- hand-eye calibration of THIS rig's wrist camera (Linux adaptation of upstream calibration/hand_eye.py).

    source custom/config/.env
    PYTHONPATH=upstream/so101-chess:custom conda run --no-capture-output -n so101 python custom/calibration/hand_eye.py [mode]

Target: the EMPTY toy chessboard lying flat and still (camera.yaml `target`: 7x7 inner corners, 26 mm squares;
override with --pattern=CxR --square-mm=X). Needs custom/config/wrist_camera_intrinsics.json (Phase 2A).

Modes
  (default) manual   NO MOTION. Torque off: move the limp arm by hand so the wrist camera sees the board, hold it
                     still, press SPACE. Vary the wrist ROLL and FLEX a lot (rotation diversity is what makes AX=XB
                     well-posed). >= 12 photos fits the joint zero offsets too; aim for 15-25. C solves, Q quits.
  --auto             MOVES THE ARM (Hardware Safety Gate: only with explicit confirmation). Upstream's search + planned
                     poses (sim-checked: >= 3 mm clearance, >= 20 mm above the table, <= 30 deg/s), with view
                     prediction from OUR previous custom/config/hand_eye.json (refuses to run without it).
                     Asks you to type MOVE before the first motion; Ctrl+C holds position (torque stays on).
  --from-samples F   re-solve offline from a saved samples.json (no hardware).

Solve: sim kinematics with ZERO joint offsets (never the upstream author's), the symmetric pattern's corner order made
consistent across photos, OpenCV calibrateHandEye (Tsai / Park / Horaud / Daniilidis), then upstream's joint
Levenberg-Marquardt refinement of camera-in-gripper + target-in-world (+ 5 joint zero offsets with >= 12 samples).

Outputs: custom/config/hand_eye.json (flat, chess_sim/assets schema; absolute joint offsets),
         custom/config/hand_eye_full.json, custom/calibration/output/hand_eye_<ts>/ (photos, samples.json, log).
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import common
import sim_overrides

PATTERN, SQUARE_M = common.target_cfg()
CAM = common.camera_cfg()
W, H = CAM.get("calib_resolution", (1920, 1080))
N_POSES = 18
MAX_PNP_ERR_PX = 1.5
LOG_PATH = None


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if LOG_PATH:
        with open(LOG_PATH, "a") as f:
            f.write(line + "\n")


def upstream_hand_eye():
    he = common.load_upstream("calibration/hand_eye.py")
    he.PRIOR, he.PRIOR_OFF = None, np.zeros(6)   # never use the author's prior
    return he


# --------------------------------------------------------------------------- detection
class Detector:
    def __init__(self):
        self.intr = common.load_intrinsics((W, H))
        self.obj = common.board_object_points(PATTERN, SQUARE_M)
        self.f = float(self.intr.K[0, 0])

    def detect(self, frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        c = common.detect_board(g, PATTERN)
        if c is None:
            return None
        return self.from_corners(c)

    def from_corners(self, corners_px):
        und = self.intr.undistort_points(corners_px)
        cands = common.target_pose_candidates(self.obj, und, PATTERN)
        if not cands:
            return None
        return dict(corners_px=np.asarray(corners_px, float), und=und, cands=cands,
                    err_px=float(cands[0][3] * self.f), centre_px=np.asarray(corners_px).mean(0).tolist())


# --------------------------------------------------------------------------- solve
def solve(samples, scene, det, out_dir: Path):
    """samples: list of dict(joints=[6 LeRobot deg/%], corners_px=(N,2)). Returns the full result dict."""
    sim_overrides.zero_offsets()          # absolute offsets: pure model kinematics
    he_up = upstream_hand_eye()
    gripper_pose = he_up.gripper_pose
    dets = [det.from_corners(np.array(s["corners_px"])) for s in samples]
    keep = [i for i, d in enumerate(dets) if d is not None]
    samples = [samples[i] for i in keep]
    dets = [dets[i] for i in keep]
    n = len(samples)
    if n < 6:
        raise SystemExit(f"only {n} usable samples: need >= 6 (>= 12 to fit joint offsets)")
    qs = [np.asarray(s["joints"], float) for s in samples]
    Rg2b, tg2b = [], []
    for q in qs:
        R, t = gripper_pose(scene, q)
        Rg2b.append(R)
        tg2b.append(t.reshape(3, 1))

    # symmetric target: choose a consistent corner labelling for every photo
    chosen, margins = common.resolve_orderings(Rg2b, [d["cands"] for d in dets])
    perms, Rt2c, tt2c = [], [], []
    for d, c in zip(dets, chosen):
        perm, R, t, _ = d["cands"][c]
        perms.append(perm)
        Rt2c.append(R)
        tt2c.append(t.reshape(3, 1))
    amb = [i for i, (b, r) in enumerate(margins) if i > 0 and r - b < 5.0]
    log(f"corner-order resolution: mean invariant error {np.mean([b for b, _ in margins[1:]]):.2f} deg; "
        f"{len(amb)} ambiguous photos {amb if amb else ''}")

    results = {}
    for name, meth in (("tsai", cv2.CALIB_HAND_EYE_TSAI), ("park", cv2.CALIB_HAND_EYE_PARK),
                       ("horaud", cv2.CALIB_HAND_EYE_HORAUD), ("daniilidis", cv2.CALIB_HAND_EYE_DANIILIDIS)):
        R, t = cv2.calibrateHandEye(Rg2b, tg2b, Rt2c, tt2c, method=meth)
        results[name] = (R, t.ravel())
    Rs = np.array([r for r, _ in results.values()])
    ts = np.array([t for _, t in results.values()])
    R_ref, t_ref = results["park"]
    spread_t = float(np.linalg.norm(ts - ts.mean(0), axis=1).max() * 1000)
    spread_r = max(common.rot_angle(R_ref.T @ r) for r in Rs)
    tw = np.array([Rg @ (R_ref @ tt.ravel() + t_ref) + tg.ravel() for Rg, tg, tt in zip(Rg2b, tg2b, tt2c)])
    target_spread = float(np.linalg.norm(tw - tw.mean(0), axis=1).max() * 1000)
    log(f"closed form: methods agree within {spread_t:.1f} mm / {spread_r:.2f} deg; target consistency {target_spread:.1f} mm")

    # ---- refinement (upstream's LM): camera-in-gripper (6) + target-in-world (6) [+ 5 joint zero offsets]
    und_ordered = [d["und"][p] for d, p in zip(dets, perms)]
    obj = det.obj
    fit_offsets = n >= 12

    def rt(v):
        return cv2.Rodrigues(v[:3].reshape(3, 1))[0], v[3:6]

    Rw0 = Rg2b[0] @ R_ref @ Rt2c[0]
    tw0 = Rg2b[0] @ (R_ref @ tt2c[0].ravel() + t_ref) + tg2b[0].ravel()
    x = np.concatenate([cv2.Rodrigues(R_ref)[0].ravel(), t_ref, cv2.Rodrigues(Rw0)[0].ravel(), tw0, np.zeros(5)])
    npar = 17 if fit_offsets else 12
    x = x[:npar]
    f = det.f

    def resid(x):
        Rc, tc = rt(x[:6])
        Rw, tw_ = rt(x[6:12])
        off = np.concatenate([x[12:17], [0.0]]) if fit_offsets else np.zeros(6)
        P = (Rw @ obj.T).T + tw_
        r = []
        for q, u in zip(qs, und_ordered):
            Rg, tg = gripper_pose(scene, q + off)
            Pg = (Rg.T @ (P - tg).T).T
            Pc = (Rc.T @ (Pg - tc).T).T
            r.append(((Pc[:, :2] / Pc[:, 2:3]) - u).ravel() * f)
        r = np.concatenate(r)
        if fit_offsets:
            r = np.concatenate([r, x[12:17] * 0.5])
        return r

    lam = 1e-2
    for _ in range(80):
        r0 = resid(x)
        J = np.zeros((r0.size, npar))
        for k in range(npar):
            dx = np.zeros(npar)
            dx[k] = 1e-5 if k >= 12 else 1e-6
            J[:, k] = (resid(x + dx) - r0) / dx[k]
        Hm = J.T @ J
        g = J.T @ r0
        step = np.linalg.solve(Hm + lam * np.diag(np.diag(Hm) + 1e-9), -g)
        if (resid(x + step) ** 2).sum() < (r0 ** 2).sum():
            x = x + step
            lam = max(lam * 0.3, 1e-7)
        else:
            lam *= 10
        if np.abs(step).max() < 1e-8 or lam > 1e8:
            break
    rf = (resid(x)[:-5] if fit_offsets else resid(x)).reshape(n, -1, 2)
    per = np.sqrt((rf ** 2).sum(-1).mean(-1))
    Rc, tc = rt(x[:6])
    offsets = dict(zip(common.JOINTS[:5], (np.round(x[12:17], 3).tolist() if fit_offsets else [0.0] * 5)))

    # ---- compare with the CAD mount (expected: ~90 deg roll for this rig, see CLAUDE.md) and the author's mount
    import mujoco
    import chess_sim.build_scene as B
    import chess_sim.config as C
    flip = np.diag([1, -1, -1])

    def mj_to_cv(quat):
        Rm = np.zeros(9)
        mujoco.mju_quat2Mat(Rm, np.asarray(quat, float))
        return Rm.reshape(3, 3) @ flip

    cad_pos, cad_quat = B.wrist_camera_frame(C.DEFAULT_CONFIG)    # HAND_EYE is None here -> CAD mount
    R_cad = mj_to_cv(cad_quat)
    rel = R_cad.T @ Rc
    roll_about_optical = float(np.degrees(np.arctan2(rel[1, 0], rel[0, 0])))
    vs_cad = {"position_diff_mm": float(np.linalg.norm(tc - cad_pos) * 1000), "angle_diff_deg": common.rot_angle(rel),
              "roll_about_optical_axis_deg": roll_about_optical}
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (Rc @ flip).ravel())

    rms = float(np.sqrt((rf ** 2).sum(-1).mean()))
    full = {"n_samples": n, "frame": "camera pose in the 'gripper' body frame (OpenCV camera: z forward, y down)",
            "target": {"inner_corners": list(PATTERN), "square_m": SQUARE_M},
            "intrinsics": common.rel(common.INTRINSICS_JSON),
            "closed_form": {"method_spread_mm": spread_t, "method_spread_deg": spread_r,
                            "target_world_consistency_mm": target_spread,
                            "methods": {k: {"R": v[0].tolist(), "t": v[1].tolist()} for k, v in results.items()}},
            "corner_order": {"chosen": chosen, "invariant_err_deg": [round(b, 3) for b, _ in margins],
                             "runner_up_deg": [round(r, 3) if np.isfinite(r) else None for _, r in margins],
                             "ambiguous_samples": amb},
            "refined": {"R_cam2gripper_opencv": Rc.tolist(), "t_cam2gripper_m": tc.tolist(), "rms_px": rms,
                        "per_sample_rms_px": per.round(3).tolist(), "joint_zero_offsets_deg": offsets,
                        "offsets_fitted": fit_offsets},
            "vs_cad_mount": vs_cad,
            "target_in_world": {"R": rt(x[6:12])[0].tolist(), "t": rt(x[6:12])[1].tolist()},
            "created": time.strftime("%Y-%m-%d %H:%M:%S"), "run_dir": common.rel(out_dir)}
    flat = {"n_samples": n, "rms_px": round(rms, 3), "per_sample_rms_px": per.round(2).tolist(),
            "R_cam2gripper_opencv": Rc.tolist(), "t_cam2gripper_m": tc.tolist(),
            "mujoco_cam_pos": tc.tolist(), "mujoco_cam_quat_wxyz": quat.tolist(),
            "joint_zero_offsets_deg": offsets, "offsets_fitted": fit_offsets,
            "note": (f"custom/calibration/hand_eye.py, {n} samples of a {PATTERN[0]}x{PATTERN[1]} / {SQUARE_M * 1000:g} mm "
                     f"board, {full['created']}. Offsets are absolute (real LeRobot deg + offset = model deg); "
                     f"shoulder_pan is unobservable here (kept ~0, absorbed by the board pose).")}
    (out_dir / "hand_eye_full.json").write_text(json.dumps(full, indent=2))
    (out_dir / "hand_eye.json").write_text(json.dumps(flat, indent=2))
    log(f"REFINED: reprojection RMS {rms:.2f} px over {n} samples (worst {per.max():.2f} px, sample {int(per.argmax())})")
    log(f"camera in gripper: t = {np.round(tc * 1000, 1).tolist()} mm; vs CAD mount {vs_cad['position_diff_mm']:.1f} mm / "
        f"{vs_cad['angle_diff_deg']:.1f} deg (roll about optical axis {roll_about_optical:+.1f} deg; ~90 expected for this rig)")
    log(f"joint zero offsets (deg): {offsets}" + ("" if fit_offsets else "  (not fitted: < 12 samples)"))
    log("note: the shoulder_pan offset is unobservable against a free target (absorbed by the board pose); "
        "Phase 2C board calibration absorbs any real pan offset")
    bad = [i for i, e in enumerate(per) if e > max(3 * np.median(per), 2.0)]
    if bad:
        log(f"WARNING outlier samples {bad}: consider removing them from samples.json and re-solving with --from-samples")
    return full, flat


def publish(full, flat):
    common.HAND_EYE_FULL_JSON.write_text(json.dumps(full, indent=2))
    common.HAND_EYE_JSON.write_text(json.dumps(flat, indent=2))
    log(f"saved {common.rel(common.HAND_EYE_JSON)} and {common.HAND_EYE_FULL_JSON.name}")


def save_samples(samples, out_dir):
    (out_dir / "samples.json").write_text(json.dumps(
        [{"joints": [float(v) for v in s["joints"]], "corners_px": np.asarray(s["corners_px"]).round(3).tolist(),
          "image": s.get("image")} for s in samples], indent=1))


# --------------------------------------------------------------------------- manual (no motion)
def manual(out_dir):
    scene = sim_overrides.solve_scene()
    he_up = upstream_hand_eye()
    det = Detector()
    follower = common.load_upstream("calibration/camera_calibration.py").Follower()   # read-only
    if follower.ph is None:
        raise SystemExit("follower not readable: check SO101_FOLLOWER_PORT and that no other process owns the port")
    cap = common.open_camera((W, H), calibration=True)
    win = "Hand-eye (manual, torque off)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)
    samples, Rgs, msg, last_dump = [], [], "", 0.0
    text = common.load_upstream("calibration/camera_calibration.py").text
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, None, fx=0.5, fy=0.5)
        ok_c, cs = cv2.findChessboardCorners(small, PATTERN, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK)
        view = frame.copy()
        if ok_c:
            cv2.drawChessboardCorners(view, PATTERN, (cs * 2).astype(np.float32), True)
        if time.time() - last_dump > 2:
            cv2.imwrite(str(out_dir / "live.jpg"), cv2.resize(frame, (960, 540)))
            last_dump = time.time()
        span = max((common.rot_angle(a.T @ b) for i, a in enumerate(Rgs) for b in Rgs[i + 1:]), default=0.0)
        text(view, f"samples: {len(samples)} (>=12 fits offsets, aim 15-25)   rotation span {span:.0f} deg (aim > 60)", 45)
        text(view, "board found - hold still, SPACE" if ok_c else "board not found", 90, (80, 255, 80) if ok_c else (60, 60, 255))
        if msg:
            text(view, msg, 135, (0, 220, 255))
        text(view, "SPACE sample   C solve   Q quit", H - 30, (220, 220, 220), 0.8)
        cv2.imshow(win, view)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord(" "):
            j1 = follower.joints()
            frame = common.grab(cap)
            j2 = follower.joints()
            if j1 is None or j2 is None or frame is None:
                msg = "joint read / frame failed"
                continue
            q1 = np.array([j1[k] for k in common.JOINTS])
            q2 = np.array([j2[k] for k in common.JOINTS])
            if np.abs(q1[:5] - q2[:5]).max() > 0.5:
                msg = "arm moved during capture - hold still and retry"
                continue
            d = det.detect(frame)
            if d is None:
                msg = "pattern not found in the full-resolution frame"
                continue
            if d["err_px"] > MAX_PNP_ERR_PX:
                msg = f"poor detection ({d['err_px']:.2f} px) - skipped"
                continue
            name = f"pose{len(samples):02d}.png"
            cv2.imwrite(str(out_dir / name), frame)
            q = (q1 + q2) / 2
            samples.append({"joints": q.tolist(), "corners_px": d["corners_px"], "image": name})
            Rgs.append(he_up.gripper_pose(scene, q)[0])
            save_samples(samples, out_dir)
            msg = f"sample {len(samples) - 1}: PnP {d['err_px']:.2f} px, joints {np.round(q[:5], 1).tolist()}"
            log(msg)
        if key == ord("c"):
            if len(samples) < 6:
                msg = "need >= 6 samples"
                continue
            full, flat = solve(samples, scene, det, out_dir)
            publish(full, flat)
            msg = f"solved: RMS {full['refined']['rms_px']:.2f} px (saved) - keep adding or Q"
    cap.release()
    cv2.destroyAllWindows()


# --------------------------------------------------------------------------- auto (MOVES THE ARM)
def auto(out_dir):
    if not common.HAND_EYE_JSON.exists():
        raise SystemExit("--auto needs our own custom/config/hand_eye.json as a prior (run manual mode first)")
    prior = json.loads(common.HAND_EYE_JSON.read_text())
    R_p, t_p = np.array(prior["R_cam2gripper_opencv"]), np.array(prior["t_cam2gripper_m"])
    prior_off = np.array([prior["joint_zero_offsets_deg"][j] for j in common.JOINTS[:5]])
    scene = sim_overrides.solve_scene()
    he_up = upstream_hand_eye()
    sc = common.load_upstream("calibration/scan_check.py")
    det = Detector()
    win = CAM.get("image_window", [0, 1, 0, 1])
    u_lo, u_hi = win[0] * W + 100, win[1] * W - 100
    v_lo, v_hi = win[2] * H + 100, win[3] * H - 100
    prior_off6 = np.append(prior_off, 0.0)

    def cam_pose(q):
        Rg, tg = he_up.gripper_pose(scene, np.asarray(q, float) + prior_off6)
        return Rg @ R_p, Rg @ t_p + tg

    print("\n*** --auto will MOVE the follower arm (<= 30 deg/s, sim-checked). Board empty and flat, area clear. ***")
    if input("Type MOVE to continue: ").strip() != "MOVE":
        raise SystemExit("aborted: no motion")
    cap = common.open_camera((W, H), calibration=True)
    arm = he_up.Arm()
    watch = arm.q().copy()
    log(f"connected; arm at {np.round(watch, 1).tolist()}")
    # Search starting right from the current watch pose, pitching wrist_flex up (-8, -16, -24 deg) to look further out
    views = [
        watch,
        watch + np.array([0.0, 0.0, 0.0, -8.0, 0.0, 0.0]),
        watch + np.array([0.0, 0.0, 0.0, -16.0, 0.0, 0.0]),
        watch + np.array([0.0, 0.0, 0.0, -24.0, 0.0, 0.0]),
        watch + np.array([-12.0, 0.0, 0.0, -12.0, 0.0, 0.0]),
        watch + np.array([12.0, 0.0, 0.0, -12.0, 0.0, 0.0]),
    ]

    def go(target, label):
        path = sc.segment(arm.q(), target)
        check_path = path[3:] if len(path) > 4 else path
        ok, c, t = he_up.safe(scene, check_path)
        if not ok:
            log(f"  skip {label}: sim clearance {c * 1000:.1f} mm to obstacles, {t * 1000:.1f} mm to the table")
            return False
        arm.follow(path)
        time.sleep(1.2)
        return True

    samples = []
    try:
        found = None
        for i, pose in enumerate(views):
            if not go(pose, f"view {i}"):
                continue
            frame = common.grab(cap)
            d = det.detect(frame) if frame is not None else None
            log(f"view {i}: {'PATTERN FOUND' if d else 'not found'}")
            if d:
                found = (arm.q(), d, frame)
                break
        if not found:
            log("board not found from any scan view; returning to the watch pose")
            go(watch, "watch")
            return
        q0, d0, frame0 = found
        Rc, tc = cam_pose(q0)
        _, Rt, tt, _ = d0["cands"][0]
        o = det.obj
        ext = np.array([o[0], o[PATTERN[0] - 1], o[-PATTERN[0]], o[-1]])
        world_corners = (Rc @ (Rt @ ext.T + tt.reshape(3, 1))).T + tc
        centre = world_corners.mean(0)
        log(f"board centre (approx, world): {np.round(centre, 3).tolist()} m")
        if centre[2] > 0.06:
            log("board estimated well above the table: stopping for safety")
            go(watch, "watch")
            return
        rng = np.random.default_rng(0)
        cands = []
        for _ in range(8000):
            dq = np.array([rng.uniform(-12, 12), rng.uniform(-10, 10), rng.uniform(-10, 10), rng.uniform(-12, 12),
                           rng.uniform(-45, 45), 0.0])
            q = q0 + dq
            R, t = cam_pose(q)
            pc = (R.T @ (world_corners - t).T).T
            if (pc[:, 2] < 0.12).any() or (pc[:, 2] > 0.45).any():
                continue
            px = det.intr.project(pc)
            if (px[:, 0] < u_lo).any() or (px[:, 0] > u_hi).any() or (px[:, 1] < v_lo).any() or (px[:, 1] > v_hi).any():
                continue
            cands.append((q, he_up.gripper_pose(scene, q)[0]))
        log(f"{len(cands)} candidate poses keep the board in the jaw-free window")
        chosen = [(q0, he_up.gripper_pose(scene, q0)[0])]
        while len(chosen) < N_POSES + 4 and cands:
            best = max(range(len(cands)), key=lambda i: min(common.rot_angle(cands[i][1].T @ R2) for _, R2 in chosen))
            chosen.append(cands.pop(best))
        cv2.imwrite(str(out_dir / "pose00.png"), frame0)
        samples.append({"joints": q0.tolist(), "corners_px": d0["corners_px"], "image": "pose00.png"})
        for i, (q, _) in enumerate(chosen[1:], 1):
            if len(samples) >= N_POSES:
                break
            if not go(q, f"pose {i}"):
                continue
            frame = common.grab(cap)
            d = det.detect(frame) if frame is not None else None
            qm = arm.q()
            if d and d["err_px"] < MAX_PNP_ERR_PX:
                name = f"pose{i:02d}.png"
                cv2.imwrite(str(out_dir / name), frame)
                samples.append({"joints": qm.tolist(), "corners_px": d["corners_px"], "image": name})
                save_samples(samples, out_dir)
                log(f"pose {i}: PnP {d['err_px']:.2f} px -> {len(samples)} samples")
            else:
                log(f"pose {i}: {'not found' if not d else 'poor detection %.1f px' % d['err_px']}")
        go(watch, "watch")
        log("back at the watch pose, holding")
    except KeyboardInterrupt:
        log("stopped by user: holding position (torque on)")
    finally:
        cap.release()
        arm.close()
    save_samples(samples, out_dir)
    if len(samples) >= 6:
        full, flat = solve(samples, scene, det, out_dir)
        publish(full, flat)
    else:
        log(f"only {len(samples)} samples: not solved")


def from_samples(path: Path, out_dir):
    samples = json.loads(path.read_text())
    scene = sim_overrides.solve_scene()
    full, flat = solve(samples, scene, Detector(), out_dir)
    if "--no-publish" not in sys.argv:
        publish(full, flat)


def main():
    global LOG_PATH
    out_dir = common.run_dir("hand_eye")
    LOG_PATH = out_dir / "hand_eye_log.txt"
    log(f"target {PATTERN[0]}x{PATTERN[1]} inner corners, {SQUARE_M * 1000:g} mm; run dir {common.rel(out_dir)}")
    src = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--from-samples=")), None)
    if src is None and "--from-samples" in sys.argv:
        src = sys.argv[sys.argv.index("--from-samples") + 1]
    if src:
        from_samples(Path(src), out_dir)
    elif "--auto" in sys.argv:
        auto(out_dir)
    else:
        manual(out_dir)


if __name__ == "__main__":
    main()
