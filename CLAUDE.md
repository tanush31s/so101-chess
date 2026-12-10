# SO-101 Autonomous Chess Robot — Complete System & Hardware Specification

## 1. Critical Rules & Safety Guardrails
- **Upstream Immutability:** NEVER edit, reformat, or overwrite any file inside `upstream/so101-chess/` (including the author's reference calibration files `calibration/output/wrist_camera_intrinsics_FINAL.json`, `chess_sim/assets/hand_eye.json`, and `goal/board_poses.json`). All local adaptations and calibrated outputs must live under `custom/`.
- **Hardware Safety Gate:** NEVER run scripts that command physical serial motion on the SO-101 arm without explicit confirmation in the prompt. Only one process may own a serial port at a time.
- **macOS -> Linux Porting Rule:** Upstream scripts were authored on macOS (`avfoundation`, `/dev/tty.usbmodem*`). Always adapt camera capture for Linux (`cv2.CAP_V4L2`, `MJPG` FOURCC, `/dev/v4l/by-id/...`) and serial ports for `/dev/ttyACM*` in `custom/`.
- **Current Phase Gate:**
  - **Phase 0 (Baseline & Env):** COMPLETE (`docs/baseline-commit.txt`, `docs/baseline-freeze.txt`).
  - **Phase 1 (Physical Arm Control):** COMPLETE (ports verified, motor calibrations saved).
  - **Phase 2 (Camera & Board Calibration):** COMPLETE — 2A Intrinsics (`1.04 px` RMS); 2B Hand-Eye (`2.74 px` per-coord / `3.87 px` 2D RMS, `custom/config/hand_eye.json`); 2C Board Calibration (`0.21 mm` fit on the original `28.0 mm` board, `custom/config/board_poses.json`; the vision stack now uses the 30 mm floor sheet, see the state updates below).
  - **Phase 3 (Vision & Game-State Tracking):** ACTIVE FOCUS — fixed-exposure camera, `3d_column` square classifier, Tier 1 + height-aware parallax tracker, live drift registration, 1-ply take-back detection. Offline suite `tests/test_vision_custom.py` sections 1–29 pass; first complete live game verified (`game_20261210_160625`, 32. Qc6#). Current state: the 2026-12-10 section at the end of this file.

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
  - **Exposure / White Balance:** `auto_exposure=3` (Aperture Priority Mode), `white_balance_automatic=1` (can lock `auto_exposure=1` + `exposure_time_absolute` during calibration/gameplay if lighting flickers). Phase 3 vision locks them: `camera.yaml vision_controls.mode: fixed` (see the state updates below).

---

## 5. Chessboard & Workspace Specifications (`custom/config/board.yaml`)
- **Board Grid:** 8x8 logical grid (`rows: 8`, `cols: 8`), square center formula: $x(c) = x_0 + (c + 0.5)s$, $y(r) = y_0 + (r + 0.5)s$.
- **Physical Measurements (current `board.yaml`):**
  - `square_size_mm`: `30.0` mm (A3 floor sheet `chessboard_30mm_A3.pdf`, 240.0 mm grid; upstream author used `28.0 mm`; the old toy-board configs are in `custom/config/archive_toy24mm/`).
  - `board_height_mm`: `-35.0` mm (sheet on the floor, 35 mm below the robot base plane).
  - `orientation`: `black` (arm sits behind Black side of board).
- **Piece Heights:** measured per piece in `board.yaml piece_heights_mm` (see "Measured Piece Heights" below). Grasp $Z$ offsets per piece family (`custom/config/pieces.yaml`) are not created yet.

---

## 6. Workspace File Architecture (`~/SO101Chess/`)
- `upstream/so101-chess/`: Unmodified upstream baseline (`so101_config.py`, `calibration/`, `chess_sim/`, `goal/`, `play/`, `recording/`, `train/`, `scripts/`).
- `custom/config/`: `.env` (git-ignored), `camera.yaml`, `board.yaml`, `poses.yaml`, `lerobot_calibration/`, `motor_calibration/`, calibrated JSON outputs (`wrist_camera_intrinsics.json`, `hand_eye.json`, `board_poses.json`), the vision baseline `empty_board_baseline.json` + `.npz` (both tracked), and `archive_toy24mm/`.
- `custom/robotics/`: `shake_test_custom.py`, `read_position.py`, `dualshock_ik_v2.py`.
- `custom/calibration/`: Linux-adapted Phase 2 scripts (`camera_calibration.py`, `hand_eye.py`, `board_calibration.py`).
- `custom/scripts/`: `torque_lock.py` (`--lock-now`), `sync_calibration.sh` (motor calibration export/install, see `TEAM_SYNC.md`).
- `custom/vision/` (Phase 3): `common_vision.py`, `board_projector.py`, `square_classifier.py`, `game_state_tracker.py`, `arm_motion.py`. Runtime output (`custom/vision/output/`: `calib_*`, `classify_*`, `game_*` with `events.jsonl`) is git-ignored and stays local.
- `custom/manipulation/`, `custom/chess/`, `custom/integration/`: Hardware-adapted overrides for Phases 4–8.
- `tests/`: `test_ik_convergence.py`, `test_ik_weights.py`, `test_calibration_custom.py`, `test_vision_custom.py` (Phase 3 offline suite).
- `docs/`: `baseline-commit.txt`, `baseline-freeze.txt`, `so101.pdf`, `SO101_Chess_Robot_Implementation_Plan.pdf`.
- `archive/`: Deprecated Phase 1 scripts (ignored by Claude Code).

---

## 7. Phase 2 Calibration State & Hand-Eye Diagnostics (Updated 2026-12-08)
- **Phase 2A — Wrist Camera Intrinsics (COMPLETE):**
  - Artifact: `custom/config/wrist_camera_intrinsics.json` (captures: `custom/calibration/output/intrinsics_20261208_111329`, 31 images).
  - Calibration resolution: `1920x1080` (`pinhole` model, `rms_px = 1.0438`, `fx = 1005.77`, `fy = 1007.31`, `cx = 928.09`, `cy = 539.61`, `dist_k1k2p1p2k3 = [0.2006, -0.2403, -0.0187, 0.0018, 0.1076]`).
  - Runtime `1280x720` scaled matrix `K_runtime` included (`fx = 670.51`, `fy = 671.54`, `cx = 618.73`, `cy = 359.74`).
- **Phase 2B — Hand-Eye Calibration (COMPLETE; result in the Phase Gate above. The notes below are the 2026-12-08 diagnostics):**
  - Target: Printed `9x6` squares (`8x5` inner corners, `25.0 mm` square size).
  - Raw capture: `custom/calibration/output/hand_eye_20261208_115832/samples.json` (18 poses); filtered to 14 clean samples in `/tmp/he_clean14/samples.json` after removing `wrist_roll` near `±180°` samples that induced corner-order flips.
  - Kinematics & rotation consistency: All 5 joint signs (`NONE` flipped) match MuJoCo (`median_rot_err = 0.90 deg`, `mean invariant error = 1.09 deg` across all pairs). `C.lerobot_to_qpos` maps `[5 joints deg, gripper %] -> rad` directly with `sim_overrides.zero_offsets()` (`APPLY_JOINT_OFFSETS` disabled during solve).
  - Physical camera mount vs. CAD: Frozen-arm `wrist_roll` sweeps (`clean[0..2]` and `clean[8..10]`) prove the physical camera sits `~105–110 mm` radially from the `wrist_roll` axis on the `-Y` side (`t_cam_mm ≈ [-5.0, -104.4, -37.7] mm`, optical roll `+90°`), rather than the upstream CAD `[1.49, +66.26, -20.46] mm`.
  - Solver findings: `hand_eye.py`'s default `off * 0.5` regularization penalty capped joint zero-offset convergence at `16.95 px` RMS; unconstrained pure-NumPy Gauss-Newton bundle adjustment reaches `11.99 px` RMS (`joint_offsets_deg ≈ {'shoulder_pan': 0.0, 'shoulder_lift': +24.58, 'elbow_flex': -1.67, 'wrist_flex': -8.91, 'wrist_roll': +2.70}`).
  - **Next step at the time (done):** Inspect `custom/calibration/sim_overrides.py` and `so101.xml` `gripper` / `wrist_camera` body definitions (plus LeRobot motor degree conversion vs. `follower_arm_1.json` calibration) to eliminate the remaining `11.99 px` residual (`< 3.0 px` target), publish `custom/config/hand_eye.json`, and proceed to Phase 2C `board_calibration.py`.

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
- **Torque (corrected 2026-12-10, see the next section):** no custom script releases follower torque by default. Joint reads are read-only and leave torque as it is; release happens only with an explicit `--release-torque`. If torque is off (power cycle, `--release-torque`, or the arm was moved by hand), run `python custom/scripts/torque_lock.py --lock-now` before setting up pieces or running `game_state_tracker.py`.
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

---

## State Update — 2026-12-10 (Camera-Drift Registration, Column Edge Veto, Torque Hold, `move_to_watch`)

### Current Checkpoint
- **Baseline:** `empty_board_baseline.json` + `.npz` are `3d_column`, from `calib_20261210_153824` (four-corner click H, 2026-12-10 15:38). This baseline predates the stored drift reference, so the reference is measured in memory from that directory's `empty_*.png`. Those frames are local only (`custom/vision/output/` is git-ignored); without them the tracker falls back to the projected corners. `verify_pose` is unset (`joints: null`), so Tier 2 is `verify_manual`.
- **Tracker:** 1-ply take-back detection (`takeback_check`). It scores the position before the last move (one `board.pop()`) against "no move" and the best legal move. It is accepted only when it wins by ≥ 3 nats over both, leaves ≤ 2 squares unexplained, and every changed square reads with p ≥ 0.5. Only the last move is undone, one ply per still period. A read that no legal move or take-back explains gives a `board_mismatch` event. When an expected-occupied square reads empty, the event asks to re-centre the piece.
- **Offline suite:** `tests/test_vision_custom.py`, sections 1–29, 249 `ok` checks, `ALL PHASE 3 VISION TESTS PASSED` (section 29 added in the drift-estimator tightening below).
- **Live verification:** `game_20261210_160625`, a complete game to 32. Qc6# (see "Live Verification" below).
- **Repository hygiene:**
  - `.gitignore` covers `custom/vision/output/`, `custom/calibration/output/`, `**/events.jsonl`, `custom/config/.env`, Python and test caches, `*.tmp` and `*.bak`.
  - An earlier local checkpoint had committed 661 output files (545 MB). On 2026-12-10 they were stripped from the unpushed commits before the first push to `origin/phase3-vision`. The files stay on disk, and the original commits are kept on the local branch `backup/phase3-vision-pre-strip`.
  - `empty_board_baseline.npz` and `archive_toy24mm/*.npz` are tracked through `!` exceptions to `*.npz`.

### Root Cause of the Rank-1 / "Column Drift" Failures: the Camera Creeps, the Projection Does Not
- **Drift measured on `game_20261210_141147`:**
  - Phase correlation on the paper, table and floor, plus `cornerSubPix` on the unoccupied inner corners, gives an image shift of +0.8 → +5.8 px in x and about −1 px in y over the game.
  - FK puts this at about 0.5° of `shoulder_pan` creep under load.
- **Effects of the drift:**
  - The fixed projection slid about 5 px off the pieces. The 3D column then missed pawns (col_med 3–7), so the column gate forced them "empty".
  - The outlier count grew until the final 10. b4 (Tier 1 margin 20.8) was rejected as `occluded`.
- **solvePnP is NOT the fix.** A PnP pose on the 49 corners and the current H-decomposition project within 1 px of each other at z 0–56 mm. The calibration-time pose is accurate; the camera moves afterwards.
- **Rank-1 same-rank moves themselves were fine.** Synthetic Qd1-c1, Rf1-e1 and Kg1-h1 are detected even with low-Lab white pieces (white vs cream dE 7). A 5 px drift alone turns every read `occluded`.

### Fixes (Offline-Verified; Live-Verified in `game_20261210_160625`)
- **Drift registration:**
  - **Where it lives:**
    - `board_projector.GridRegistration` and `REGISTRATION` constants;
    - `game_state_tracker.free_corners()`, `register_frame()`, `revalidate_h()`;
    - `GameStateTracker(register=True)`.
  - **How it works:**
    - Each read runs `cornerSubPix` on the inner corners that lie ≥ 0.25 square outside every piece's height-aware parallax shadow (typically 26–35 of 49).
    - The drift is measured against the corner pixels **measured in the calibration's own empty frames** (see the tightening below), not the H projection.
    - Median consensus (1.5 px) picks the inliers. The model is a translation, or an affine fit when that lowers rms by ≥ 0.15 px (≥ 8 inliers spanning ≥ 3 files and ≥ 3 ranks).
    - The frame is warped back into calibration pixels (`warpAffine` with `WARP_INVERSE_MAP`), so the projector, baselines and column geometry line up again.
  - **Guards:**
    - An update needs ≥ 18 agreeing corners and ≥ 60 % of the clear corners, and moves the drift by ≤ 2.5 px per read (from (0, 0) at start-up). A larger jump is never applied, however many reads agree; a persistent one gives one `registration_jump` note. Only a deliberate arm move (`rearm()`) may step further.
    - Drift above 3 px logs one `registration_drift` note.
    - Drift above 15 px gives one `registration_lost` event (recalibrate) and keeps the last good estimate.
    - Every event carries `registration: {dx, dy, model, n}`.
  - **Start-up:** with live joints ≤ 1.0° from `H_q6` (previously 0.3°), the refined H is kept if first-frame registration has ≥ 18 inliers and rms ≤ 1 px. Otherwise the projection falls back to FK.
  - **Opt-out:** `--no-register` (tracker and `square_classifier.py --test`) for A/B comparison.
  - **Where it is not used:** the `verify_pose` (SecondView) read.
- **Column edge veto** (`square_classifier.COL_EDGE_VETO = 5.0`, no retraining):
  - `col_edge` is the median over the column bins of the across-band max |ΔL*| (current) minus the baseline's (max over shifts).
  - A column-gated square with `col_edge ≥ 5` keeps its base-footprint reading, so an off-centre pawn is no longer forced "empty".
  - Real data: a knocked d6 scores 9.5–10.3; true empties ≤ 1.3; d2 behind the queen 0.8.
  - A pawn fully outside the column (a7 in `141147`) is not rescued. The `board_mismatch` message now says "a piece pushed off its square reads as empty -- re-centre it".
  - Z [4, 38] mm for the far ranks was **dropped**: rank-1 white pieces already read col_med 21–27, and the change would need a baseline rewrite.
- **Torque:**
  - **Calls:** `read_follower_joints(keep_torque=True)` / `read_joints_readonly(keep_torque=True)` call `disconnect(disable_torque=False)`. The old-LeRobot `TypeError` fallback closes the port only, never the torque-disabling default `disconnect()`.
  - **Opt-in release:** `--release-torque` on `board_calibration.py`, `square_classifier.py`, `game_state_tracker.py` and `arm_motion.py`.
  - **Tracker exit** (`close_mover`): the default is to **hold**. An exit at `verify_pose` returns to watch first.
- **`PoseMover.move_to_watch(target="watch_pose", steps=120, dt=0.02)`:**
  - **Path:** from any resting pose (no start-pose check), a min-jerk path through a +5° backlash approach. It uses ≥ `steps` samples and never exceeds `max_speed_dps`, and the gripper is held.
  - **Zero-write refusals:** a live pose outside the calibrated ranges, a goal outside them, a joint Δ ≥ 75°, or a droop > 5°.
  - **Ctrl-C:** holds the present pose and re-raises.
  - **Droop:** `poses.yaml motion.watch_droop_deg` (default `{}`) is added to the `watch_pose` goal only. Settle error is measured against the pose.
  - **CLI:** `python custom/vision/arm_motion.py --goto watch_pose` shows a read-only preview, requires a typed `MOVE`, and holds torque on exit.
  - **Tracker:** `--allow-motion` now runs `move_to_watch()` right after `MOVE`. `verify_pose` is optional.

### Real Replays (Read-Only, In-Memory Classifiers from Each Game's `calib_*`)

| Game | Registration on | `--no-register` |
|---|---|---|
| `game_20261210_141147` | 19 plies incl. 10. b4, final `r2q1rk1/p3nppp/2ppp3/3p1b2/1P1P4/2N1PN2/P1P2PPP/R2Q1RK1 b - - 0 10`; `board_mismatch` only on a7 (off-centre pawn); drift +0.8 → +5.7 px x, −1.0 px y (affine from about frame 064) | stuck at 18 plies (b4 `occluded`) |
| `game_20261209_224348` | catches the real exd5 / take-back / exd5 at frames 091–096; same final `r2q1rk1/p4ppp/1p6/3p4/3b4/1B6/PP2QPPP/R4RK1 w - - 0 19`; drift ≤ 1.1 px | misses that take-back pair |
| `game_20261209_214744` | 23 moves, final `1rbq1rk1/2pp1ppp/p1n3n1/2P1p3/2N1P3/B1PQ1N2/P4PPP/R4RK1 b - - 0 12`; drift ≤ 0.6 px | same |

### Drift Estimator Tightening (2026-12-10, after the 15:30–15:40 recalibrations)
- **Field failure:** `--test` at the start position applied `dy -6.87 px on 13 of 30 clear corners`, shifting h1/h2 off their squares.
  - **Causes:** two of the three recalibrations (`calib_20261210_153016`, `153441`) were FK-only. `refine_with_corners` refused auto 7×7 because FK was (22.5, −5.7) px off, beyond its 0.4-square match radius. The first-read path then used a 12 px window and needed only 6 inliers, and piece edges pulled corners into a lock that repeat reads agreed with (start frames −6.4 / −7.1 / −7.2 px).
  - **Bias in the live baseline:** in `calib_20261210_153824` (4-corner click H), the projected corners sit (−0.12, +1.69) px off the printed X-junctions (max 1.95), so every registered read had been warped about 1.7 px off the baseline.
- **Fix** (`board_projector.REGISTRATION`, `GridRegistration`, `measure_grid_reference`):
  - **Consensus:** an update needs ≥ 18 inliers and ≥ 60 % of the measured clear corners; otherwise the previous drift is kept.
  - **Step clamp:** ≤ 2.5 px per read, with the first read measured from (0, 0). There is no "accept after N agreeing reads" path. `rearm()` (Tier 2 return, `--allow-motion` start, joints > 0.3° off) alone allows up to 15 px, with the same consensus gate.
  - **Window:** the normal 6 px window also applies to the first read; 12 px only after `rearm()`.
  - **Deadband:** `stabilise()` leaves the frame untouched below 0.25 px.
- **Zero reference:**
  - `--calibrate-empty` stores `registration` (49 corner pixels, `detect_7x7`, or converged `cornerSubPix`) in the baseline.
  - `--calibrate-start` registers its start frames against it, warps them if needed, and logs `registration.start`.
  - Baselines saved before this measure the reference once, in memory, from their `source` `empty_*.png`. The live baseline does: 49/49 corners, `--test` on its own frame reads (+0.06, +0.02) px.
  - `--test` saves the RAW `frame.png` plus `registration.json`.
- **Real replays (unchanged outcomes, calibration reference, 0 held reads, minimum 20 inliers):**
  - `game_20261210_141147`: 19 plies, drift +0.8 → +5.8 px.
  - `game_20261209_224348`: exd5 take-back caught.
  - `game_20261209_214744`: 23 moves.
- **Open issue (not changed):** auto 7×7 refinement fails when FK is > 0.4 square off, even though `detect_board` finds all 49 corners. A symmetry-ordered match, as in `measure_grid_reference`, would fix it.

### Live Verification — `game_20261210_160625` (2026-12-10 16:06, 22 min, default flags, no `--allow-motion`)
- **Result:**
  - A complete game from the start position to **32. Qc6#** (1-0). Final FEN `8/p7/2Q5/1pk5/1N6/2P5/PP2K1PP/8 b - - 2 32`.
  - The log has 64 `move` events and 1 `takeback`: 30... Kc5 was put back, then 30... b5 31. Qxg6+ Kc5 32. Qc6#. That makes 63 plies, and replaying `events.jsonl` with python-chess reaches the same checkmate.
- **Other events:**
  - 20 `occluded` / 20 `settled` and 7 `unresolved`;
  - 4 `verify_manual` (Tier 2 without `--allow-motion`);
  - 1 `settle_timeout` (a hand over the board > 10 s);
  - 6 `board_mismatch` (c2; c2 + a3; d5 ×2; c6; c4/c5/d6), each with the re-centre prompt.
- **Drift registration:** every read used the `calibration` reference with 20–36 agreeing corners. The accepted drift stayed within 0.8 px in x and 1.6 px in y.
- **Open issue: a start-up offset above 2.5 px is never applied.**
  - The first 44 reads (to 15. Qe2) measured a consistent +3.0 px x offset on 29/29 clear corners.
  - The step clamp refused it with one `registration_jump` warning, so those reads ran uncorrected, as without registration. The offset later came back within range and was tracked.
  - Only `rearm()` lets a large start-up offset through, and it runs only after a deliberate arm move (`--allow-motion`) or when the joints are > 0.3° off `H_q6`.
  - Until that changes, re-run `--calibrate-empty` + `--calibrate-start` when the start-up drift is > 2.5 px.
- **Minor:** `game_over` is logged again on every still read after mate (18 times).

### Next (Hardware, One Step at a Time, Only on Explicit Confirmation)
1. `python custom/scripts/torque_lock.py --lock-now` (only if torque is off).
2. `square_classifier.py --test` on a set position (add `--fen` for a non-start position). It prints the measured drift and any column-vetoed squares. If the drift is > 2.5 px, recalibrate (`--calibrate-empty` + `--calibrate-start`) before a game (see the open issue above).
3. Games with the defaults. Watch `registration` dx/dy in `events.jsonl`, and any `registration_jump` / `registration_drift` / `registration_lost` events. Above about 10 px, re-check the arm's hold (`watch_droop_deg`) or recalibrate.
4. Optionally, `python custom/vision/arm_motion.py --goto watch_pose`: a typed-`MOVE`-gated smooth return to watch. Set `watch_droop_deg` only if the settle error shows a consistent sag.
