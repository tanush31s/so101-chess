"""Phase 2A -- wrist-camera intrinsics for THIS rig (Linux / V4L2 adaptation of upstream calibration/camera_calibration.py).

    source custom/config/.env
    PYTHONPATH=upstream/so101-chess:custom conda run --no-capture-output -n so101 python custom/calibration/camera_calibration.py

No motion: the follower stays limp (torque off, read-only joint logging). Remove all pieces; hold / move the camera
(or the board) so the target is seen at many angles and distances; press SPACE when the corners are drawn.
Aim for 20-30 photos: centre, every corner and edge of the image, tilted ~30-50 deg, near and far. C computes, Q quits.

Target: camera.yaml `target` (toy chessboard: 7x7 inner corners, 26 mm), override with --pattern=CxR --square-mm=X.
Offline recompute (no camera):  ... camera_calibration.py --from-captures custom/calibration/output/intrinsics_<ts>
Options: --drop-outliers   drop photos whose reprojection error > 2x the median, then refit.

Outputs:
  custom/config/wrist_camera_intrinsics.json       flat schema (model, K, dist_*, rms_px, image_size, fov_deg, ...)
  custom/config/wrist_camera_intrinsics_full.json  both models, per-image errors
  custom/calibration/output/intrinsics_<ts>/       captures/NN.png, captures.json, undistorted_preview.png, live.jpg
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import common

up = common.load_upstream("calibration/camera_calibration.py")   # reuse calibrate / undistort / text / Follower

CAM = common.camera_cfg()
W, H = CAM.get("calib_resolution", (1920, 1080))
RUNTIME = tuple(CAM.get("runtime_resolution", (1280, 720)))
PATTERN, SQUARE_M = common.target_cfg()
up.W, up.H, up.PATTERN, up.SQUARE_M = W, H, PATTERN, SQUARE_M
WIN = "Wrist camera intrinsics (custom)"


def per_image_errors(res, obj, img_list):
    """Reprojection RMS (px) of every photo under the chosen model (pose re-solved per photo)."""
    intr = common.intrinsics_from_dict(flat_result(res))
    errs = []
    for c in img_list:
        und = intr.undistort_points(c.reshape(-1, 2))
        R, t, _ = common.pnp_normalised(obj, und)
        proj = intr.project((R @ obj.T).T + t)
        errs.append(float(np.sqrt(((proj - c.reshape(-1, 2)) ** 2).sum(-1).mean())))
    return errs


def flat_result(res):
    best = res["best_model"]
    m = res[best]
    out = {"model": best, "K": m["K"], "rms_px": round(float(m["rms_px"]), 4), "image_size": [W, H],
           "fov_deg": res["fov_deg"], "n_images": res["n_images"],
           "target": f"{PATTERN[0] + 1}x{PATTERN[1] + 1} squares of {SQUARE_M * 1000:g} mm",
           "pattern_inner_corners": list(PATTERN), "square_m": SQUARE_M}
    if best == "fisheye":
        out["dist_k1k2k3k4"] = m["dist_k1k2k3k4"]
    else:
        out["dist_k1k2p1p2k3"] = m["dist_k1k2p1p2k3"]
    sx, sy = RUNTIME[0] / W, RUNTIME[1] / H
    K = np.array(m["K"])
    K[0] *= sx
    K[1] *= sy
    out["runtime_size"] = list(RUNTIME)
    out["K_runtime"] = K.round(4).tolist()
    out["K_runtime_note"] = "K scaled to runtime_size: valid because common.open_camera captures the full-sensor mode and downscales in software (the native 1280x720 MJPG mode is a centre crop)"
    return out


def compute(obj, img_list, files, out_dir: Path, drop_outliers: bool):
    obj_list = [obj.astype(np.float32)] * len(img_list)
    imgs = [c.reshape(-1, 1, 2).astype(np.float32) for c in img_list]
    res = up.calibrate(obj_list, imgs)
    errs = per_image_errors(res, obj, img_list)
    dropped = []
    if drop_outliers and len(errs) >= 10:
        med = float(np.median(errs))
        keep = [i for i, e in enumerate(errs) if e <= 2 * med]
        dropped = [files[i] for i in range(len(files)) if i not in keep]
        if dropped:
            print(f"dropping {len(dropped)} outlier photos (> {2 * med:.2f} px): {dropped}", flush=True)
            img_list = [img_list[i] for i in keep]
            files = [files[i] for i in keep]
            res = up.calibrate([obj.astype(np.float32)] * len(img_list), [c.reshape(-1, 1, 2).astype(np.float32) for c in img_list])
            errs = per_image_errors(res, obj, img_list)
    res["pattern_inner_corners"], res["square_m"] = list(PATTERN), SQUARE_M
    res["per_image_rms_px"] = dict(zip(files, [round(e, 3) for e in errs]))
    res["dropped_outliers"] = dropped
    res["captures_dir"] = common.rel(out_dir)
    res["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
    flat = flat_result(res)
    flat["created"] = res["created"]
    flat["captures_dir"] = res["captures_dir"]
    flat["alternatives_rms_px"] = {k: res[k].get("rms_px") for k in ("pinhole", "fisheye")}
    common.INTRINSICS_FULL_JSON.write_text(json.dumps(res, indent=2))
    common.INTRINSICS_JSON.write_text(json.dumps(flat, indent=2))
    sample = cv2.imread(str(out_dir / "captures" / files[0]))
    if sample is not None:
        both = np.hstack([cv2.resize(sample, (960, 540)), cv2.resize(up.undistort(sample, res), (960, 540))])
        cv2.imwrite(str(out_dir / "undistorted_preview.png"), both)
    print(json.dumps({k: flat[k] for k in ("model", "rms_px", "fov_deg", "n_images")}), flush=True)
    for m in ("pinhole", "fisheye"):
        print(f"  {m:8s} RMS px: {res[m].get('rms_px', res[m].get('error'))}", flush=True)
    worst = sorted(res["per_image_rms_px"].items(), key=lambda kv: -kv[1])[:3]
    print(f"  worst photos: {worst}", flush=True)
    print(f"saved {common.rel(common.INTRINSICS_JSON)} and {common.INTRINSICS_FULL_JSON.name}", flush=True)
    return res


def from_captures(d: Path, drop_outliers: bool):
    cap_dir = d / "captures" if (d / "captures").is_dir() else d
    obj = common.board_object_points(PATTERN, SQUARE_M)
    img_list, files = [], []
    for f in sorted(cap_dir.glob("*.png")):
        g = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if g.shape[::-1] != (W, H):
            print(f"skip {f.name}: {g.shape[1]}x{g.shape[0]}")
            continue
        c = common.detect_board(g, PATTERN)
        if c is None:
            print(f"skip {f.name}: pattern not found")
            continue
        img_list.append(c)
        files.append(f.name)
    if len(img_list) < 8:
        raise SystemExit(f"only {len(img_list)} usable photos in {cap_dir} (need >= 8)")
    compute(obj, img_list, files, cap_dir.parent if cap_dir.name == "captures" else cap_dir, drop_outliers)


def live(drop_outliers: bool):
    out_dir = common.run_dir("intrinsics")
    (out_dir / "captures").mkdir()
    cap = common.open_camera((W, H), calibration=True)
    follower = up.Follower()          # read-only (Present_Position), torque untouched
    obj = common.board_object_points(PATTERN, SQUARE_M)
    img_list, files, meta = [], [], []
    coverage = np.zeros((H // 8, W // 8), np.uint8)
    result, flash, last_dump, t_fps, n_fps, fps = None, 0, 0.0, time.time(), 0, 0.0
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 1280, 720)
    print(f"capturing to {out_dir}; target {PATTERN[0]}x{PATTERN[1]} inner corners, {SQUARE_M * 1000:g} mm", flush=True)
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        n_fps += 1
        if time.time() - t_fps > 1:
            fps, n_fps, t_fps = n_fps / (time.time() - t_fps), 0, time.time()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, None, fx=0.5, fy=0.5)
        ok_c, c_small = cv2.findChessboardCorners(small, PATTERN, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK)
        corners = c_small * 2 if ok_c else None
        if time.time() - last_dump > 2:
            cv2.imwrite(str(out_dir / "live.jpg"), cv2.resize(frame, (960, 540)))
            last_dump = time.time()
        view = frame.copy()
        cov = cv2.resize(coverage, (W, H), interpolation=cv2.INTER_NEAREST)
        view[cov > 0] = (0.7 * view[cov > 0] + 0.3 * np.array([0, 160, 0])).astype(np.uint8)
        if corners is not None:
            cv2.drawChessboardCorners(view, PATTERN, corners.astype(np.float32), True)
        if flash:
            cv2.rectangle(view, (0, 0), (W - 1, H - 1), (255, 255, 255), 30)
            flash -= 1
        up.text(view, f"photos: {len(img_list)}  (aim 20-30; green = covered)   {fps:.0f} fps", 45)
        up.text(view, "board found - press SPACE" if corners is not None else "board not found: move / add light",
                90, (80, 255, 80) if corners is not None else (60, 60, 255))
        up.text(view, "SPACE photo   C compute   Q quit", H - 30, (220, 220, 220), 0.8)
        if result:
            b = result["best_model"]
            up.text(view, f"{b}: RMS {result[b]['rms_px']:.2f} px  FOV {result['fov_deg']} (saved)", 135, (0, 220, 255))
        cv2.imshow(WIN, view)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord(" ") and corners is not None:
            refined = common.detect_board(gray, PATTERN)
            if refined is None:
                continue
            name = f"{len(img_list):02d}.png"
            cv2.imwrite(str(out_dir / "captures" / name), frame)
            img_list.append(refined)
            files.append(name)
            meta.append({"file": name, "joints_deg": follower.joints(), "time": time.strftime("%H:%M:%S"),
                         "corners_px": refined.round(3).tolist()})
            cv2.fillConvexPoly(coverage, cv2.convexHull((refined / 8).astype(np.float32)).astype(np.int32), 1)
            (out_dir / "captures.json").write_text(json.dumps(meta, indent=1))
            flash = 4
            print(f"photo {name}: joints {meta[-1]['joints_deg']}", flush=True)
        if key == ord("c"):
            if len(img_list) < 8:
                print("need at least 8 photos", flush=True)
                continue
            print("computing...", flush=True)
            result = compute(obj, img_list, files, out_dir, drop_outliers)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    drop = "--drop-outliers" in sys.argv
    src = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--from-captures=")), None)
    if src is None and "--from-captures" in sys.argv:
        src = sys.argv[sys.argv.index("--from-captures") + 1]
    if src:
        from_captures(Path(src).resolve(), drop)
    else:
        live(drop)
