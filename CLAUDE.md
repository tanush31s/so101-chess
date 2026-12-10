# SO-101 Autonomous Chess Robot — Complete System & Hardware Specification

## 1. Critical Rules & Safety Guardrails
- **Upstream Immutability:** NEVER edit, reformat, or overwrite any file inside `upstream/so101-chess/` (including the author's reference calibration files `calibration/output/wrist_camera_intrinsics_FINAL.json`, `chess_sim/assets/hand_eye.json`, and `goal/board_poses.json`). All local adaptations and calibrated outputs must live under `custom/`.
- **Hardware Safety Gate:** NEVER run scripts that command physical serial motion on the SO-101 arm without explicit confirmation in the prompt. Only one process may own a serial port at a time.
- **macOS -> Linux Porting Rule:** Upstream scripts were authored on macOS (`avfoundation`, `/dev/tty.usbmodem*`). Always adapt camera capture for Linux (`cv2.CAP_V4L2`, `MJPG` FOURCC, `/dev/v4l/by-id/...`) and serial ports for `/dev/ttyACM*` in `custom/`.
- **Current Phase Gate:**
  - **Phase 0 (Baseline & Env):** COMPLETE (`docs/baseline-commit.txt`, `docs/baseline-freeze.txt`).
  - **Phase 1 (Physical Arm Control):** COMPLETE (ports verified, motor calibrations saved).
  - **Phase 2 (Camera & Board Calibration):** ACTIVE FOCUS — 2A Intrinsics COMPLETE (`1.04 px` RMS); 2B Hand-Eye COMPLETE (`2.74 px` per-coord / `3.87 px` 2D RMS, `custom/config/hand_eye.json`); 2C Board Calibration COMPLETE (`0.21 mm` fit, `square=28.0 mm`, `custom/config/board_poses.json`).

---

## 2. Host Machine & Software Environment
- **OS & Host:** Linux (`tanushs-omen`), Conda environment: `so101` (`conda run -n so101 python ...`)
- **Upstream Repository:** `upstream/so101-chess/` (`HakimElAyoubi/so101-chess`), `third_party/lerobot` installed editable (`-e`).
- **Python Path Convention:** Always run custom scripts with `PYTHONPATH=upstream/so101-chess:custom` and load `source custom/config/.env` first so `so101_config.py` reads environment variables (`SO101_FOLLOWER_PORT`, `SO101_LEADER_PORT`, `SO101_FOLLOWER_ID`, `SO101_LEADER_ID`, `SO101_STOCKFISH`).

---

## 3. Robotic Arm Hardware Specifications (SO-101)
- **Configuration:** 6-DOF Follower Arm + 6-DOF Leader Arm (Feetech STS3215 serial bus servos, 0–4095 raw ticks/rev).
- **Joint Order & Names:** `["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]` (Motor IDs 1–6).
- **Serial Ports & IDs (stored in `custom/config/.env`):**
  - Follower: `/dev/ttyACM0`, ID: `follower_arm_1` (12 V power supply)
  - Leader: `/dev/ttyACM1`, ID: `leader_arm_1` (5 V power supply)
- **LeRobot Motor Calibration Files:**
  - Active cache: `~/.cache/huggingface/lerobot/calibration/robots/so_follower/follower_arm_1.json` and `~/.cache/huggingface/lerobot/calibration/teleoperators/so_leader/leader_arm_1.json`
  - Backup copy: `custom/config/lerobot_calibration/`
- **Known Mechanical / Indexing Geometry:**
  - At `wrist_roll` midpoint `(range_min + range_max) / 2` (`0°`), the **gripper jaws open horizontally along the local Y-axis**, while the **wrist-mounted camera lies sideways along the local X-axis (90° roll offset)** relative to the upright gripper plane.
  - Because of this 90° camera roll offset, NEVER reuse the upstream author's `hand_eye.json`; compute `hand_eye.json` locally from this rig's kinematics and camera captures.

---

## 4. Wrist Camera Hardware Specifications (`custom/config/camera.yaml`)
- **Device Name:** `USB 2.0 Camera: HD USB Camera` (`uvcvideo`)
- **Stable Linux Path:** `/dev/v4l/by-id/usb-HD_Camera_Manufacturer_USB_2.0_Camera-video-index0` (currently `/dev/video3`; metadata on `/dev/video4`; `/dev/video0` is Iriun virtual loopback, `/dev/video1–2` are internal laptop webcam).
- **OpenCV Backend & Pixel Format:** MUST use `cv2.CAP_V4L2` and `MJPG` (`cv2.VideoWriter_fourcc(*'MJPG')`). Uncompressed `YUYV` throttles to 6–9 fps at HD resolutions.
- **Supported MJPG Modes:**
  - `1920x1080` @ `31.0 fps` — **Required for Phase 2A Intrinsics Calibration** (matches upstream `W=1920, H=1080` so `board_vision.py` scales focal lengths accurately).
  - `1280x720` @ `60.0 fps` — **Runtime / Recording Resolution** (matches upstream `chess_recorder.py` / `web_recorder.py` `1280x720` pipeline).
  - `800x600` @ `60.0 fps`, `640x480` @ `120.1 / 30.5 fps`.
- **Optical & Sensor Controls:**
  - **Focus:** Fixed-focus lens (no autofocus hardware control).
  - **Power Line Frequency:** `50 Hz` (`power_line_frequency=1`).
  - **Exposure / White Balance:** `auto_exposure=3` (Aperture Priority Mode), `white_balance_automatic=1` (can lock `auto_exposure=1` + `exposure_time_absolute` during calibration/gameplay if lighting flickers).

---

## 5. Chessboard & Workspace Specifications (`custom/config/board.yaml`)
- **Board Grid:** 8x8 logical grid (`rows: 8`, `cols: 8`), square center formula: $x(c) = x_0 + (c + 0.5)s$, $y(r) = y_0 + (r + 0.5)s$.
- **Physical Measurements (update once measured in Phase 2C):**
  - `square_size_mm`: `28.0` mm (upstream author used `28.0 mm`).
  - `board_height_mm`: `0.5` mm relative to robot base plane (flat sheet chessboard).
  - `orientation`: `black` (arm sits behind Black side of board).
- **Piece Grasp Offsets (`custom/config/pieces.yaml`):** Model piece-top and grasp $Z$-heights per piece family (`pawn`, `rook`, `knight`, `bishop`, `queen`, `king`) separately from board surface height.

---

## 6. Workspace File Architecture (`~/SO101Chess/`)
- `upstream/so101-chess/`: Unmodified upstream baseline (`so101_config.py`, `calibration/`, `chess_sim/`, `goal/`, `play/`, `recording/`, `train/`, `scripts/`).
- `custom/config/`: `.env`, `camera.yaml`, `board.yaml`, `pieces.yaml`, `lerobot_calibration/`, and calibrated JSON outputs (`wrist_camera_intrinsics.json`, `hand_eye.json`, `board_poses.json`).
- `custom/robotics/`: `shake_test_custom.py`, `read_position.py`, `dualshock_ik_v2.py`.
- `custom/calibration/`: Linux-adapted Phase 2 scripts (`camera_calibration.py`, `hand_eye.py`, `board_calibration.py`).
- `custom/vision/`, `custom/manipulation/`, `custom/chess/`, `custom/integration/`: Hardware-adapted overrides for Phases 3–8.
- `tests/`: `test_ik_convergence.py`, `test_ik_weights.py`.
- `docs/`: `baseline-commit.txt`, `baseline-freeze.txt`, `so101.pdf`, `SO101_Chess_Robot_Implementation_Plan.pdf`.
- `archive/`: Deprecated Phase 1 scripts (ignored by Claude Code).

---

## 7. Phase 2 Calibration State & Hand-Eye Diagnostics (Updated 2026-12-08)
- **Phase 2A — Wrist Camera Intrinsics (COMPLETE):**
  - Artifact: `custom/config/wrist_camera_intrinsics.json` (captures: `custom/calibration/output/intrinsics_20261208_111329`, 31 images).
  - Calibration resolution: `1920x1080` (`pinhole` model, `rms_px = 1.0438`, `fx = 1005.77`, `fy = 1007.31`, `cx = 928.09`, `cy = 539.61`, `dist_k1k2p1p2k3 = [0.2006, -0.2403, -0.0187, 0.0018, 0.1076]`).
  - Runtime `1280x720` scaled matrix `K_runtime` included (`fx = 670.51`, `fy = 671.54`, `cx = 618.73`, `cy = 359.74`).
- **Phase 2B — Hand-Eye Calibration (IN PROGRESS):**
  - Target: Printed `9x6` squares (`8x5` inner corners, `25.0 mm` square size).
  - Raw capture: `custom/calibration/output/hand_eye_20261208_115832/samples.json` (18 poses); filtered to 14 clean samples in `/tmp/he_clean14/samples.json` after removing `wrist_roll` near `±180°` samples that induced corner-order flips.
  - Kinematics & rotation consistency: All 5 joint signs (`NONE` flipped) match MuJoCo (`median_rot_err = 0.90 deg`, `mean invariant error = 1.09 deg` across all pairs). `C.lerobot_to_qpos` maps `[5 joints deg, gripper %] -> rad` directly with `sim_overrides.zero_offsets()` (`APPLY_JOINT_OFFSETS` disabled during solve).
  - Physical camera mount vs. CAD: Frozen-arm `wrist_roll` sweeps (`clean[0..2]` and `clean[8..10]`) prove the physical camera sits `~105–110 mm` radially from the `wrist_roll` axis on the `-Y` side (`t_cam_mm ≈ [-5.0, -104.4, -37.7] mm`, optical roll `+90°`), rather than the upstream CAD `[1.49, +66.26, -20.46] mm`.
  - Solver findings: `hand_eye.py`'s default `off * 0.5` regularization penalty capped joint zero-offset convergence at `16.95 px` RMS; unconstrained pure-NumPy Gauss-Newton bundle adjustment reaches `11.99 px` RMS (`joint_offsets_deg ≈ {'shoulder_pan': 0.0, 'shoulder_lift': +24.58, 'elbow_flex': -1.67, 'wrist_flex': -8.91, 'wrist_roll': +2.70}`).
  - **Immediate Next Step (Phase 2B -> 2C):** Inspect `custom/calibration/sim_overrides.py` and `so101.xml` `gripper` / `wrist_camera` body definitions (plus LeRobot motor degree conversion vs. `follower_arm_1.json` calibration) to eliminate the remaining `11.99 px` residual (`< 3.0 px` target), publish `custom/config/hand_eye.json`, and proceed to Phase 2C `board_calibration.py`.

---

## State Update — 2026-12-09 (62/64 Vision Milestone -> 30mm Floor Board & Robust Game Tracking)

### Completed Since Last Update
- Locked UVC camera controls (`exposure_time_absolute: 210`, `gain: 8`, `gamma: 135`, `backlight_compensation: 0`, `white_balance_temperature: 4600`) in `custom/config/camera.yaml` and `custom/vision/common_vision.py`, eliminating the 2.45x scene-dependent brightness jump.
- Updated `custom/vision/square_classifier.py`: filtered only true uint8 sensor clipping (`>= 253`), widened `GAIN_BOUNDS` to `(0.65, 1.35)`, and upgraded the empty gate with per-color thresholds, `edge_frac`/`d_grad` checks, and self-disabling logic (`56/64 -> 62/64`; only `a7` and `b8` black-on-black corners remained low-contrast).
- Generated press-ready 300 DPI A3 board PDFs (`custom/config/chessboard_30mm_A3.pdf` light tan `#AF825A` + cream `#EEE8DC`, and `custom/config/chessboard_30mm_dark_A3.pdf` walnut `#7A5233` + cream) with exact `30.00 mm` squares (`240.00 mm` 8x8 grid) and `100.0 mm` calibration ruler bar.

### Active Hardware & Board Transition Plan (Today's Scope)
- **Board Setup:** Mount the **light tan/cream 30 mm A3 board (`chessboard_30mm_A3.pdf`) flat on the floor (`z ≈ 0.0 mm`)** within SO101 reach (`~120–360 mm` in front of base), taped flat at all 4 corners.
- **Calibration Reuse:** Camera intrinsics (`camera.yaml`) and `hand_eye.json` remain valid (do NOT reprint Phase 2C ChArUco target). Only update `square_size_mm: 30.0`, re-anchor `board_poses.json` / 4-corner projection for the floor board, and run `--calibrate-empty --click-refine` + `--calibrate-start` to achieve 64/64.

### Next Milestones (Today's Focus — Vision & State Tracking Only)
1. **Board Recalibration (30mm Floor Sheet):** Update config to `30.0 mm` squares at floor height `z ≈ 0 mm` and verify 64/64 classification + live `game_state_tracker.py`.
2. **Two-Tier Ambiguity & Illegal-Position Recovery (`GameStateTracker`):**
   - *Tier 1 (Logical / Stockfish Filtering):* Resolve borderline or illegal states by checking candidate `board.legal_moves` (and Stockfish move plausibility) from the last confirmed legal FEN.
   - *Tier 2 (Double-Angle Verification):* Only when Tier 1 remains ambiguous/illegal, move arm to a secondary oblique `verify_pose`, re-read disputed squares, and keep the higher-confidence classification before returning to `watch_pose`.

---

## Audited Plan — 2026-12-09 (30mm Floor Board + Hardened Two-Tier Recovery)

### Stage 1: 30.0 mm Floor Board (z = 0.0 mm, Camera Only)
- Archive toy-board configs (`board_poses.json`, `watch_pose.json`, `empty_board_baseline.*`) to `custom/config/archive_toy24mm/`.
- Set `square_size_mm: 30.0` and `board_height_mm: 0.0` in `custom/config/board.yaml`; update `board_calibration.py` and `board_projector.py` to read `square_size_mm` directly from `board.yaml` instead of `C.SQUARE` (28.0) so `scale_rank`/`scale_file` fit near `1.000 +/- 0.02`.
- Add `custom/config/poses.yaml` (`watch_pose`, `verify_pose`, `motion` with `tol_deg: 1.0`, `return_tol_deg: 1.0`, `max_joint_delta_deg: 75.0`) + `load_pose`/`save_pose` in `common_vision.py`.
- Add `--save-watch-pose` and joint-limit margin warnings to `board_calibration.py`, plus pre-flight checks in `square_classifier.py --calibrate-empty` (81 corners >= 15 px inside 720p, cream clipping < 1% at >= 253, median square edge >= 40 px).

### Stage 2: Hardened Two-Tier Recovery (`game_state_tracker.py`)
- **Tier 1 (Pure Logic):** Score ALL `board.legal_moves` before masked rescoring (no premature K=8 truncation); allow `max_suspect <= 2` untouched squares; auto-accept when `P(best) >= 0.97`, margin `>= 3.0 nats` over runner-up and no-move, and changed squares `p >= 0.5`; optional `--engine-prior` capped at 1.5 nats within 3 nats.
- **Tier 2 (Second View):** Ship `verify_manual` first (`arm_motion` unimported unless `--allow-motion` + typed `MOVE`). Gate oblique `verify_pose` overrides behind legal-move validation so diagonal piece projection cannot create ghost pieces. In `PoseMover`, validate live `Present_Position` before every move, use unidirectional `+5 deg` approach ramp with `1.0 deg` return tolerance (`h_valid()`), and stop/hold immediately without blocking `input()` on Ctrl-C/error.

---

## State Update — 2026-12-09 (`checkpoint-vision-64x64` → Option A + C: 3D Column + Height-Aware Parallax)

### Current Checkpoint (`checkpoint-vision-64x64`)
- **Board:** 30.0 mm squares, cream/tan A3 sheet taped flat on the floor (`board.yaml` `board_height_mm: -35.0` = sheet 35 mm below the robot base plane; piece heights and the 3D vision model use z = 0 at the sheet). `auto_7x7` refinement (0.34 px homography RMS, 84.5 px border margin); `watch_pose` in `custom/config/poses.yaml`.
- **Camera:** `vision_controls.mode: fixed` (`exposure_time_absolute: 210`, `gain: 15`, `white_balance_temperature: 4600`, `gamma: 135`, `backlight_compensation: 0`), applied manual flags first (`auto_exposure=1`, 0.25 fallback; `white_balance_automatic=0`; v4l2-ctl fallback) with readback verification (`verified: True`).
- **Classifier:** `per_colour_lts` photometric fit (gain ~0.983, offset ~-0.60). Hardened `_fit_gate`: it excludes nominal empties that fail Stage 1, and it disables a colour's gate when `pieces_under_gate` is non-empty. 100.0 % (64/64) on `--calibrate-start` and `--test`.
- **Tracker:** Tier 1 plus the settle gate (`settle_s 0.8`, `settle_frames 5`, `settle_warn_s 10.0`). Verified through 11.5 live moves (`game_20261209_214744`).

### Invariants
- Never modify `upstream/so101-chess/`. Custom code lives in `custom/`; tests live in `tests/test_vision_custom.py`.
- `square_classifier.py` releases servo torque on exit (`close(release_torque=True)`), so `wrist_flex` sags. **Always run `python custom/scripts/torque_lock.py --lock-now` immediately after any `square_classifier.py` invocation**, and before setting up pieces or running `game_state_tracker.py`.
- Keep `vision_controls.mode: fixed` (exposure 210). `auto_then_lock` settled too dark (184).

### Measured Piece Heights (incl. the +3 mm ruler offset)
- K 58.0, Q 56.0, B 46.0, R 36.0, N 33.0, P 29.0 mm. Stored as `board.yaml piece_heights_mm`, with defaults in `common_vision.PIECE_HEIGHTS_MM` (`piece_heights_mm()` refuses unknown pieces).
- Base/top silhouette radii (`common_vision.PIECE_RADII_MM`) are **estimates, not measured**. Override them with `board.yaml piece_radii_mm: {Q: [base, top], ...}`.

### Option A + C (IMPLEMENTED 2026-12-09; offline-verified; awaiting hardware adoption)

**Root cause of the move-12 misread (`game_20261209_214744`, `frame_057`)**
- **Geometry:** the camera is behind rank 8, at board (f 3.04, r 9.52), 330 mm above the sheet. Ranks are 1-indexed in `BoardProjector` (f, r) coordinates.
- **What the classifier saw:** after 12. Qxd3, the 56 mm queen on d3 projects over d2's floor (0.96 of d2's core). The classifier read d1 `.`, d2 W 1.00 and d3 W 1.00, so **d3 was not read as empty**.
- **Why Tier 1 chose Qd2:** its arrival rule checked d2's front square in the *pre-move* board (a 29 mm black pawn) instead of the *candidate* board (the 56 mm queen). It therefore counted d2 as a new white piece and accepted 12. Qd2.
- **12... Rb1:** rejected afterwards because the tracked board was already wrong. The completed Rb1 is not in the saved frames: `frame_060` is a hand, and `frame_061` still shows the rook on b8.

**Option A: `square_classifier.py`, `feature_mode: 3d_column`**
- **Features:** the base footprint (z 0–6 mm, the existing features) plus an upright column above each square centre. The column has 9 bins at z 6–30 mm, ±0.12 square across, sampled with `BoardProjector.board_to_pixel(x, y, z)`. Each bin is compared with the empty board at the same pixels, giving `col_med` and `col_frac`.
- **Column empty gate:** floors `col_med 6.0`, `col_frac 0.45`, with a `pieces_under_gate` guard per square colour.
- **Why it works:** an empty square behind a tall piece still shows a clean column above the piece's head. Real d2 under the queen: dE 52 / 35 at 6 / 9 mm, ≤ 5 from 12 mm up.
- **Old baselines:** they load as `flat` with a NOTE. Adopt the new mode with `square_classifier.py --train-from custom/vision/output/calib_20261209_214606`. This runs offline but **overwrites `empty_board_baseline.json`**.

**Option C: `game_state_tracker.py`** (on by default; `--no-parallax` gives the old one-rank rules)
- **Parallax model:** `ParallaxModel` builds per-candidate expected readings W from `BoardProjector.camera_in_board()` and the piece heights. An empty square may read `empty` or the colour of a piece overhanging it, weighted by coverage.
- **Arrivals:** judged against each candidate board's own tall pieces.
- **Transition score:** the base-footprint patch delta against the last accepted frame. That reference frame is kept with its outlier squares masked (NaN = no evidence) instead of being discarded. Previously any outlier dropped the reference, so the delta never fired on an oblique board.

**Results (offline)**
- **Real replay** (61 saved frames):
  - flat, no parallax: reproduces Qd2;
  - parallax only: all 23 moves correct;
  - 3d only: all 23 correct;
  - 3d + parallax: all 23 correct. At `frame_057` the margin is 16.8 nats, with transition Qxd3 9.0 vs Qd2 6.0. `unresolved` / `verify_manual` reads drop from 9 to 1 (`frame_027`, a mid-move frame).
- **Synthetic rig** (tests 20–22: the real rig's homography and intrinsics, Staunton-profile pieces):
  - `3d_column` reads d3 W and d2 `.` (64/64), while flat reads d2 W;
  - the tracker accepts Qxd3 and then Rb1 directly;
  - flat with the one-rank rules reproduces Qd2.

**Caveat:** the column gate's margin is thin for this geometry. The real queen hides 2–3 of d2's 9 column bins, and the gate fails at about half. Option C is the primary fix; Option A is the second line of defence.

**Next (hardware, one step at a time)**
1. `--train-from custom/vision/output/calib_20261209_214606` (offline; overwrites the baseline).
2. `torque_lock.py --lock-now`.
3. `square_classifier.py --test` on a set position (then `torque_lock.py --lock-now` again).
4. A test game with the default parallax.
