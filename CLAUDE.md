# SO-101 Autonomous Chess Robot — Complete System & Hardware Specification

## 1. Critical Rules & Safety Guardrails
- **Upstream Immutability:** NEVER edit, reformat, or overwrite any file inside `upstream/so101-chess/` (including the author's reference calibration files `calibration/output/wrist_camera_intrinsics_FINAL.json`, `chess_sim/assets/hand_eye.json`, and `goal/board_poses.json`). All local adaptations and calibrated outputs must live under `custom/`.
- **Hardware Safety Gate:** NEVER run scripts that command physical serial motion on the SO-101 arm without explicit confirmation in the prompt. Only one process may own a serial port at a time.
- **macOS -> Linux Porting Rule:** Upstream scripts were authored on macOS (`avfoundation`, `/dev/tty.usbmodem*`). Always adapt camera capture for Linux (`cv2.CAP_V4L2`, `MJPG` FOURCC, `/dev/v4l/by-id/...`) and serial ports for `/dev/ttyACM*` in `custom/`.
- **Current Phase Gate:**
  - **Phase 0 (Baseline & Env):** COMPLETE (`docs/baseline-commit.txt`, `docs/baseline-freeze.txt`).
  - **Phase 1 (Physical Arm Control):** COMPLETE (ports verified, motor calibrations saved).
  - **Phase 2 (Camera & Board Calibration):** ACTIVE FOCUS (2A Intrinsics -> 2B Hand-Eye -> 2C Board Calibration).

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
  - `square_size_mm`: `[MEASURE_YOUR_BOARD_MM]` (upstream author used `28.0 mm`).
  - `board_height_mm`: `[MEASURE_BOARD_SURFACE_Z_MM]` relative to robot base plane.
  - `orientation`: `[DEFINED_BOARD_ORIENTATION]` (upstream arm plays Black from side of board).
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
