"""Offline (no hardware, no camera) checks of the Phase 3 board-vision code in custom/vision/.

    source custom/config/.env
    PYTHONPATH=upstream/so101-chess:custom conda run -n so101 python tests/test_vision_custom.py

1. projector parity: BoardProjector at the Phase 2C capture joints reproduces board_calibration's fit
   (re-fit from clicked_outer_px == board_poses.json, outer-corner rms == stored rms_px, cam pose == cam_pose_world_exact).
2. 720p <-> 1080p: projections agree after scaling by 2/3.
3. refinement on board_raw.jpg: refine_with_corners -> graceful FK fallback if < 40 corners (H untouched, centres ==
   FK); refine_with_four_corners(clicked_outer_px) round trip < 2 px at all 4 outer corners; to_dict/from_dict
   reproduces all 64 centres to < 0.01 px.
4. classifier: pieces rendered as shaded discs on the real empty board_raw.jpg; train on a synthetic start position,
   classify random legal positions: >= 98 % square accuracy.
5. tracker: synthetic probability maps for a 30+ ply legal game (castling both sides, en passant, a capture-promotion,
   a quiet promotion), 10 % noisy squares + 2 flipped unchanged squares per frame -> every move recovered; plus the
   stability gate driven by synthetic motion / still frames.
6. upstream/so101-chess git status is the same before and after (no scene / texture regeneration).
7. 30 mm floor sheet: board.yaml 30.0 mm squares, synthetic Phase 2C fit round trip with nominal 30 mm, pre-flight checks.
8-9. Tier 1 recovery (suspect squares, low-confidence squares, castling, occlusion, near-ties) and the capped engine prior.
10. Tier 2 with a mocked PoseMover: watch -> verify -> watch, legal-move-gated fusion, one trip per stable state.
11. PoseMover safety checks on a mock bus (start deviation, limits, delta, speed, backlash approach, Ctrl-C hold).
12. Phase 2C click UI + acceptance: header strip above the frame (no board pixel covered), canvas -> frame click
    mapping, scale tolerance 0.97..1.03 / rms < 8 px, stale-fit warnings (height mismatch, --force).
13. Camera capture: 1280x720 is produced from the full-sensor 1920x1080 MJPG mode by INTER_AREA downscaling (a fake
    VideoCapture models the real camera, whose native 1280x720 mode is a 1:1 centre crop); crop-mode baselines
    and frame folders are refused.
14. Tier 1 perspective overhang: a strong new piece (p >= 0.85) on an empty square rules out 'no move' (1. e4 e5
    2. Nf3 with the g2 pawn's head still read on g1), routing of 'no_change' reads, unique destinations, and no
    invented moves from a single misread or from persistent overhang behind a piece.
15. Frame-to-frame patch delta: patch_delta on rendered boards (1 px creep + noise), the g1f3 / d1f3 / f2f3 tie
    (all from-squares read W 0.90) broken by the from-square that changed since the last accepted board, the
    safety vetoes (no / several / partly changed, unchanged arrival, no overhang, unique-move phantom), and the
    tracker's reference frames (accepted no_change / move only; cleared on set_fen).
16. Camera controls (fake UVC control block): manual exposure / WB written flags-first through CAP_PROP_* (0.25
    fallback, v4l2-ctl fallback), read back + verified (stuck-in-auto / ignored writes reported), the full record
    (incl. brightness / contrast) round-trips through open_vision_camera() and the baseline, auto_then_lock stores the
    settled values, and --lock-camera re-locks the baseline's own values / refuses a baseline the image no longer matches.
17. Settle gate: after 'occluded' / 'lighting_changed', a transitional frame cannot trigger verify_manual or a move;
    exactly one move after >= stable_s + settle_s; one event per period (no 3 s re-read spam); one settle_timeout.
18. Photometric fit: per-colour LTS recovers (0.95, -10) where the old global trim gave (0.73, 0); photometric_match
    and --calibrate-start's baseline-match refusal.
19. Empty gate vs piece overlap: training empties the stage-1 model reads as pieces (d6 / f6 under the black rank-7
    pawns) are left out of the gate thresholds, so the cream-on-cream rank-2 pawns stay outside it; a gate that any
    start piece would pass is disabled for that square type. camera.yaml defaults to mode fixed (exposure 210).
20. 3D geometry: BoardProjector.board_to_pixel(x, y, z) == _board_to_px at z = 0 (refined H and FK), camera_in_board()
    of the real rig's homography, lean direction; ParallaxModel coverage (56 mm Q on d3 hides d2, not d1) and
    piece_heights_mm (defaults, board.yaml override, unknown piece refused); a 'flat' baseline loads with a NOTE.
21. Option A on a synthetic 3D rig (the real rig's homography + intrinsics, Staunton-profile pieces rendered as solids
    of revolution): after 12. Qxd3 the 3d_column classifier reads d3 W and d2 '.' (d2's upright column is clear above
    the queen); the flat classifier reads d2 W (the live game_20261209_214744 misread).
22. Option C: GameStateTracker on those renders resolves 12. Qxd3 (not Qd2) and 12... Rb1 (36 mm rook on b1) with no
    verify_manual; Qxd3 beats Qd2 on the height-aware score AND the frame-delta transition score (the pre-move reference
    frame is kept with its overhang outlier squares masked); flat + one-rank rules reproduces the live 12. Qd2.
23. Take-backs and board_mismatch (synthetic rig): a move put back is undone ('takeback', one ply per still period) --
    a capture (12. Qxd3, d3 pawn restored), the live 19. Qd2 -> e2 of game_20261209_224348, and O-O (rank 1, four
    squares) -- then replayed; a lifted queen or a hand over a1-c2 is not a take-back; an out-of-turn h2-h3 is a
    'board_mismatch' (logged once, never the delta reference) instead of a silent 'no_change'; the geometry-free
    takeback_check (parallax=None) on clean probability maps.
24. Camera-drift registration (synthetic rig): free_corners picks inner corners no piece's camera shadow reaches (pixel
    truth: no piece pixel in their cornerSubPix windows); after a deliberate move (rearm) GridRegistration recovers
    known translations (<= 0.1 px) and a 0.3 deg rotation (affine, <= 0.6 px), while a fresh estimate refuses the same
    5 px step; a hand over a4-d6 never moves the estimate; a 3 px jump is ignored on every read and reported as
    persistent on the 3rd; > 15 px -> one registration_lost event; the tracker resolves 12. Qxd3 / 12... Rb1 while
    the camera creeps 0.5 -> 5.5 px (control without registration: 'occluded'); start-up keeps the refined H at
    0.6 deg of joint creep when registration confirms it, FK at 2 deg.
25. Rank-1 same-rank moves with low-contrast white pieces (dE ~ 15 vs cream): Qd1-c1, Rf1-e1, Kg1-h1 from move 10 of
    game_20261210_141147 are 'move' with >= 3 nats margin, still and after the camera crept to (+5, -1) px with
    registration; the same drift without registration is not read as the move.
26. Column edge veto: a pawn pushed 0.3 square off-centre leaves a clean column (col_med < 6) but col_edge >= 5 keeps
    its base reading (B; '.' without the veto); d2 under the d3 queen stays column-gated; flat baselines unchanged.
27. Torque held: read_follower_joints / common_vision.get_joints never disable torque (a bus without the keyword is
    closed via its port, never disconnect()); keep_torque=False and release_follower_torque only on request;
    close_mover holds by default and releases only on a clean exit with --release-torque, after the prompt.
28. PoseMover.move_to_watch (mock bus): from a rest pose 40 deg away (no start-pose check) to watch_pose in >= 120
    samples x 20 ms, <= 30 deg/s, +5 deg backlash approach, gripper held; watch_droop_deg raises the goal and the
    settle error is measured against the pose; delta >= 75 deg / out-of-range live pose / droop > 5 deg refused with
    zero writes; Ctrl-C holds; verify_pose may be unset (Tier-2 move refused).
29. Drift estimator consensus + step clamp + zero reference: the field false lock (13 of 30 clear corners agreeing on
    dy -6.8 px) is rejected and the frame left untouched (the same read WOULD apply with the old gate); a whole-board
    6.8 px jump with full consensus is ignored on every read (one registration_jump note, rearm() accepts it);
    gradual creep 0.5 -> 5.5 px (0.5 and 2 px steps) is tracked to <= 0.2 px from (0, 0); with a projection 1.7 px
    off the printed corners (a clicked H) --calibrate-empty measures the corners (the projection reads +1.7 px of
    fake drift), the calibration frames and the start capture register at (0, 0), the start frames are logged, and
    a baseline without a stored reference measures it from its saved empty frames.
30. FK-independent 7x7 lattice (SynthRig at a new camera angle): with the FK prior > 40 px and 3 deg off (the old
    0.4-square match refuses) detect -> lattice_check -> label_lattice locks 49/49 at <= 0.15 px median / 0.5 px max
    with the right (f, r) labels; camera rolled 90 / 180 / 270 deg labelled right; mirror orderings never chosen;
    no prior -> the camera side decides; one corner moved 0.3 square fails lattice_check.
31. Start orientation: correct labels -> 0 deg; a projector relabelled 180 deg is detected from the start pieces,
    flipped back and trained 64/64; pieces set up along the files (90 deg) refused with the "a1 must be dark" message.
32. 49-corner PnP (a synthetic camera with an exactly known pose, placed like the real rig): T_base_board within
    0.3 deg / 2 mm; a projector from the session (FK only, no H) within 1 px at z 0 and at a 56 mm queen top; 5 px
    corner noise (rms > 5 px) or a sheet 40 mm off board_height still writes (temp path, atomic) accepted with
    warnings and no --force.
33. Idle re-check + read-0 start-up allowance: Rf1-e1 below the motion wake is never read with --idle-recheck-sec 0
    and read exactly once with 1.5; further still reads are silent (no event, no frame file); GridRegistration
    applies the game_20261210_160625 start-up offset (+2.96 px on 29/29 corners) on read 0 only, and holds it on
    read 1, at 23 corners, at 77 %, and at 4.5 px; with the same consensus a later step BACK toward zero (+2.96 ->
    (+0.1, -0.6), as 160625 after read 44) is applied, a sideways step or a 23-corner return is not; the tracker's
    first read applies a 3 px offset.
34. Photometric anchor: a slow light ramp x1.0 -> x0.55 (RGB, i.e. L* and chroma) over 19 reads is followed (all
    no_change, anchor gain < 0.8; the chroma scale implied by the L* fit is applied past a 5 % deadband), while
    --no-photo-adapt reports lighting_changed and a sudden drop still trips it; clean_empty_hint leaves out d2 under
    the d3 queen.
35. setup_board.py (mock camera with exposure-dependent brightness, mock arm, scripted UI, temp config paths): a
    failed self-test + Q writes nothing; a full run locks torque once, sweeps exposure into L* 62-68 with readback,
    edits camera.yaml in place (comments kept), saves watch_pose and writes baseline + board_poses.json (PnP)
    atomically with backups after 64/64; --reanchor follows a (+4, -2) px camera move, x0.9 light and +0.5 deg joints
    and the reloaded baseline reads 64/64 at drift (0, 0); custom/config sha256 unchanged.
Nothing is written to custom/config/. Tests 1-6 are pinned to the archived toy-board run (archive_toy24mm/).
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import chess
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "custom" / "vision"))
import common_vision as cvn  # noqa: E402
from common_vision import common  # noqa: E402
import board_calibration  # noqa: E402  (custom/calibration, on sys.path via common_vision)
from board_projector import BoardProjector, all_squares  # noqa: E402
from square_classifier import SquareClassifier, labels_from_board, LIGHT, CLASSES  # noqa: E402
from game_state_tracker import GameStateTracker, decide, recover, SecondView  # noqa: E402

# Pinned to the archived 24.6 mm toy-board Phase 2C run (legacy session: no nominal_square_mm -> 28 mm C.SQUARE),
# independent of the live custom/config/board_poses.json (30 mm floor sheet).
CAP_DIR = common.OUTPUT / "board_20261208_133354"
Q_CAP = np.asarray(json.loads((CAP_DIR / "capture.json").read_text())["joints"], float)
RAW = cv2.imread(str(CAP_DIR / "board_raw.jpg"))
POSES = json.loads((common.CONFIG / "archive_toy24mm" / "board_poses.json").read_text())
S0 = POSES["sessions"]["0"]
CLICKED = np.asarray(S0["clicked_outer_px"], float)
FULL = (1920, 1080)
RT = (1280, 720)
RNG = np.random.default_rng(7)


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg, flush=True)
    if not cond:
        raise AssertionError(msg)


# --------------------------------------------------------------------------- 1. parity
def test_projector_parity():
    print("1. projector parity with Phase 2C", flush=True)
    import chess_sim.config as C
    intr = common.load_intrinsics(FULL)
    R_cw, t_cw = board_calibration.cam_pose_world_exact(Q_CAP)
    p = BoardProjector(poses=POSES, q6=Q_CAP, size=FULL, verbose=False)
    check(np.allclose(p.R_cw, R_cw, atol=1e-9) and np.allclose(p.t_cw, t_cw, atol=1e-9),
          "cam_pose == board_calibration.cam_pose_world_exact")
    fit = board_calibration.fit_board_from_four_corners(CLICKED, intr, R_cw, t_cw, C.SQUARE, S0["board_height_mm"] / 1000,
                                                        S0["orientation"], SimpleNamespace(cfg=C.DEFAULT_CONFIG))
    for k in ("dx", "dy", "yaw_deg", "scale_rank", "scale_file"):
        check(abs(fit[k] - S0[k]) < 1e-4 * max(1.0, abs(S0[k])), f"re-fit {k} = {fit[k]:.5f} (stored {S0[k]:.5f})")
    uv = p.fk_board_to_px(p.outer_corner_fr())
    rms = float(np.sqrt(((uv - CLICKED) ** 2).sum(1).mean()))
    check(abs(rms - S0["rms_px"]) < 0.05, f"outer corners vs clicks rms {rms:.3f} px (stored {S0['rms_px']:.3f})")


# --------------------------------------------------------------------------- 2. resolution
def test_resolution():
    print("2. 720p <-> 1080p consistency", flush=True)
    a = BoardProjector(poses=POSES, q6=Q_CAP, size=FULL, verbose=False).square_centres_px()
    b = BoardProjector(poses=POSES, q6=Q_CAP, size=RT, verbose=False).square_centres_px()
    d = max(np.linalg.norm(np.asarray(a[k]) * 2 / 3 - np.asarray(b[k])) for k in a)
    check(d < 1e-6, f"max |c1080 * 2/3 - c720| = {d:.2e} px")


# --------------------------------------------------------------------------- 3. refinement
def test_refinement():
    print("3. refinement on board_raw.jpg (2C empty board, 1080p)", flush=True)
    p = BoardProjector(poses=POSES, q6=Q_CAP, size=FULL, verbose=False)
    fk = p.square_centres_px()
    ok = p.refine_with_corners(cv2.cvtColor(RAW, cv2.COLOR_BGR2GRAY))
    n = p.refine_info.get("auto_detect_corners")
    if not ok:
        check(not p.refined and p.H is None, f"auto-detect fell back (n={n}): refined False, H None")
        same = max(np.linalg.norm(np.asarray(fk[k]) - np.asarray(v)) for k, v in p.square_centres_px().items())
        check(same == 0.0, "centres identical to plain FK after the fallback")
    else:
        check(n >= 40, f"auto-detect succeeded with {n} corners, FK vs detected "
                       f"{p.refine_info['fk_vs_detected_rms_px']:.2f} px")
        p = BoardProjector(poses=POSES, q6=Q_CAP, size=FULL, verbose=False)
    info = p.refine_with_four_corners(CLICKED)
    rt = np.linalg.norm(p._board_to_px(p.outer_corner_fr()) - CLICKED, axis=1)
    check(rt.max() < 2.0, f"4-corner round trip max {rt.max():.2e} px at all 4 outer corners")
    print(f"       FK vs click residual {info['fk_vs_click_rms_px']:.3f} px rms (2C stored {S0['rms_px']:.3f})")
    q = BoardProjector.from_dict(json.loads(json.dumps(p.to_dict())), verbose=False)
    a, b = p.square_centres_px(), q.square_centres_px()
    d = max(np.linalg.norm(np.asarray(a[k]) - np.asarray(b[k])) for k in a)
    check(q.h_valid() and d < 0.01, f"to_dict/from_dict reproduces 64 centres (max {d:.2e} px)")
    c720 = BoardProjector.from_dict(p.to_dict(), size=RT, verbose=False).square_centres_px()
    d2 = max(np.linalg.norm(np.asarray(a[k]) * 2 / 3 - np.asarray(c720[k])) for k in a)
    check(d2 < 1e-6, f"refined H is resolution-independent (720p vs 1080p*2/3: {d2:.2e} px)")
    moved = BoardProjector.from_dict(p.to_dict(), q6=Q_CAP + np.r_[0, 2.0, 0, 0, 0, 0], verbose=False)
    check(not moved.h_valid(), "H dropped to FK when the joints moved 2 deg")
    return p


# --------------------------------------------------------------------------- 4. classifier
def render(board: chess.Board, proj: BoardProjector, rng) -> np.ndarray:
    img = RAW.astype(np.float32).copy()
    cent = proj.square_centres_px()
    sq_px = np.median(np.linalg.norm(np.diff(np.array([cent[n] for n, _, _ in all_squares()[:8]]), axis=0), axis=1))
    for sq, pc in board.piece_map().items():
        c = np.asarray(cent[chess.square_name(sq)]) + rng.normal(0, 0.06 * sq_px, 2)
        r = sq_px * rng.uniform(0.30, 0.38)
        base = np.array([150, 188, 205]) if pc.color == chess.WHITE else np.array([28, 26, 30])
        x0, y0 = int(c[0] - r - 2), int(c[1] - r - 2)
        x1, y1 = int(c[0] + r + 3), int(c[1] + r + 3)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        d = np.hypot(xx - c[0], yy - c[1])
        a = np.clip(r - d + 0.5, 0, 1)[..., None]                       # anti-aliased disc
        shade = 1.0 + 0.25 * np.clip(1 - np.hypot(xx - c[0] + 0.3 * r, yy - c[1] + 0.3 * r) / r, 0, 1)
        roi = img[y0:y1, x0:x1]
        img[y0:y1, x0:x1] = roi * (1 - a) + (base[None, None] * shade[..., None]) * a
    img = img * rng.uniform(0.95, 1.05) + rng.normal(0, 3.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def random_position(rng) -> chess.Board:
    b = chess.Board()
    for _ in range(int(rng.integers(6, 60))):
        ms = list(b.legal_moves)
        if not ms:
            break
        b.push(ms[int(rng.integers(len(ms)))])
    return b


def test_classifier(proj):
    print("4. synthetic classifier (discs on the real empty board)", flush=True)
    clf = SquareClassifier()
    empty = [render(chess.Board(None), proj, RNG) for _ in range(5)]
    clf.calibrate_empty(empty, proj, locked={}, source="synthetic")
    check(clf.base["light_dark_check"]["ok"], "light/dark pattern matches the projected squares")
    starts = [render(chess.Board(), proj, RNG) for _ in range(6)]
    clf.calibrate_start(starts, proj)
    correct = total = 0
    hard = {"white_on_light": [0, 0], "black_on_dark": [0, 0]}
    for _ in range(12):
        b = random_position(RNG)
        y = labels_from_board(b)
        res = clf.classify(render(b, proj, RNG), proj, empty_hint=y == 0)
        pred = res["probs"].argmax(1)
        correct += int((pred == y).sum())
        total += 64
        for i in range(64):
            k = "white_on_light" if (y[i] == 1 and LIGHT[i]) else "black_on_dark" if (y[i] == 2 and not LIGHT[i]) else None
            if k:
                hard[k][0] += int(pred[i] == y[i])
                hard[k][1] += 1
    # empty gate: every truly empty square of a fresh synthetic frame must be read as empty
    b = random_position(RNG)
    y = labels_from_board(b)
    res = clf.classify(render(b, proj, RNG), proj)
    gated = np.array([res["per_square"][n]["empty_gate"] for n, _, _ in all_squares()])
    check(res["photometric_ok"] and abs(res["photometric_raw"][0] - 1) < 0.08,
          f"photometric fit without empty hint {res['photometric_raw']} (true ~1.0 +- 5 %)")
    check(np.all(res["probs"].argmax(1)[y == 0] == 0) and gated[y == 0].mean() > 0.9,
          f"empty squares stay empty ({gated[y == 0].sum()}/{(y == 0).sum()} matched the baseline gate)")
    # lighting changed between --calibrate-empty and --calibrate-start -> refused, not a broken model
    import square_classifier as sqc
    bright = [np.clip(render(chess.Board(), proj, RNG).astype(np.float32) * 1.5, 0, 255).astype(np.uint8)
              for _ in range(2)]
    try:
        SquareClassifier(dict(clf.base), dict(clf.arr)).calibrate_start(bright, proj)
        check(False, "1.5x brighter start frames were accepted")
    except sqc.CalibrationMismatch:
        check(True, "1.5x brighter start frames refused (CalibrationMismatch)")
    acc = correct / total
    print(f"       hard cases: " + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in hard.items()))
    check(acc >= 0.98, f"square accuracy {acc * 100:.2f}% over {total // 64} random positions")


# --------------------------------------------------------------------------- 5. tracker
GAME = ("e4 Nf6 e5 d5 exd6 e6 dxc7 Bd6 cxb8=Q Rxb8 Nf3 O-O Bc4 a6 O-O Qc7 d4 Be7 d5 b5 d6 Bxd6 Bd3 Bb7 "
        "c4 g5 c5 h5 cxd6 h4 d7 a5 d8=Q").split()


def game_moves():
    b = chess.Board()
    out = []
    for san in GAME:
        mv = b.parse_san(san)
        out.append(mv)
        b.push(mv)
    return out


def synth_probs(labels, rng, changed, n_flip=2, noisy=0.10):
    p = np.zeros((64, 3))
    for i in range(64):
        pc = rng.uniform(0.6, 0.75) if rng.random() < noisy else rng.uniform(0.8, 0.97)
        rest = (1 - pc) * (0.5 + rng.uniform(-0.15, 0.15))
        o = [c for c in range(3) if c != labels[i]]
        p[i, labels[i]] = pc
        p[i, o[0]], p[i, o[1]] = rest, 1 - pc - rest
    for i in rng.choice([j for j in range(64) if j not in changed], n_flip, replace=False):
        w = rng.choice([c for c in range(3) if c != labels[i]])
        p[i] = 0.1
        p[i, w], p[i, labels[i]] = 0.7, 0.2
    return p


def test_tracker_decide():
    print("5a. tracker inference on synthetic probability maps", flush=True)
    moves = game_moves()
    kinds = {"castling": 0, "en_passant": 0, "capture_promo": 0, "quiet_promo": 0}
    b = chess.Board()
    for mv in moves:
        kinds["castling"] += b.is_castling(mv)
        kinds["en_passant"] += b.is_en_passant(mv)
        kinds["capture_promo"] += bool(mv.promotion and b.is_capture(mv))
        kinds["quiet_promo"] += bool(mv.promotion and not b.is_capture(mv))
        b.push(mv)
    check(len(moves) >= 30 and kinds["castling"] >= 2 and all(kinds.values()),
          f"{len(moves)} legal plies with {kinds}")
    b = chess.Board()
    rng = np.random.default_rng(11)
    for k, mv in enumerate(moves):
        before = labels_from_board(b)
        nb = b.copy()
        nb.push(mv)
        lab = labels_from_board(nb)
        changed = set(np.where(lab != before)[0])
        nm = decide(b, synth_probs(before, rng, set()))
        if nm["type"] != "no_change":
            check(False, f"ply {k + 1}: unchanged board read as {nm['type']} {nm.get('san')}")
        ev = decide(b, synth_probs(lab, rng, changed))
        if ev["type"] != "move" or ev["uci"] != mv.uci():
            check(False, f"ply {k + 1} {b.san(mv)}: got {ev['type']} {ev.get('san')} ({ev.get('message', '')})")
        b.push(mv)
    check(True, f"all {len(moves)} moves recovered, no false move on {len(moves)} unchanged frames")
    occ = decide(chess.Board(), synth_probs(labels_from_board(chess.Board()), rng, set(), n_flip=12))
    check(occ["type"] != "move", f"12 flipped squares (hand over board) -> {occ['type']}, FEN kept")


class _StubClassifier:
    """Returns a queued probability map; lets the stability gate be tested without images of pieces."""
    def __init__(self):
        self.probs = None
        self.calls = 0

    def classify(self, frame, projector, empty_hint=None):
        self.calls += 1
        return {"probs": self.probs, "outlier": np.zeros(64, bool), "gain": 1.0}


def test_tracker_gate():
    print("5b. tracker stability gate (motion -> still -> one read per still period)", flush=True)
    proj = BoardProjector(poses=POSES, q6=Q_CAP, size=RT, verbose=False)
    clf = _StubClassifier()
    tr = GameStateTracker(clf, proj, log_dir=None)
    still = cv2.resize(RAW, RT)
    rng = np.random.default_rng(3)
    t = 0.0
    moves = game_moves()[:12]
    b = chess.Board()
    clf.probs = synth_probs(labels_from_board(b), rng, set(), n_flip=0)
    for _ in range(15):                      # initial still period -> one no_change read
        tr.observe(still, t)
        t += 0.1
    n0 = clf.calls
    check(n0 == 1, f"initial still board read once ({n0})")
    for mv in moves:
        b.push(mv)
        for _ in range(5):                    # hand moving over the board
            hand = still.copy()
            x, y = rng.integers(300, 900), rng.integers(100, 600)
            cv2.rectangle(hand, (int(x), int(y)), (int(x) + 200, int(y) + 150), (60, 120, 200), -1)
            check_none = tr.observe(hand, t)
            assert check_none is None
            t += 0.1
        clf.probs = synth_probs(labels_from_board(b), rng, set(), n_flip=0)
        for k in range(20):                   # 2 s still: exactly one read after >= 1 s
            ev = tr.observe(still, t)
            if ev is not None and ev["type"] != "move":
                check(False, f"{mv.uci()}: {ev['type']} {ev.get('message', '')}")
            t += 0.1
    check(tr.board.fen() == b.fen(), f"FEN after {len(moves)} gated moves matches ({tr.board.fen()})")
    check(clf.calls == n0 + len(moves), f"one board read per still period ({clf.calls - n0} reads, {len(moves)} moves)")
    check(tr.export_symbols() == {chess.square_name(s): p.symbol() for s, p in b.piece_map().items()},
          "export_symbols matches upstream expected_symbols format")


# --------------------------------------------------------------------------- 7. 30 mm floor sheet geometry
def test_floor_30mm():
    print("7. 30 mm floor sheet: nominal square from board.yaml, synthetic fit round trip, pre-flight", flush=True)
    import chess_sim.config as C
    ycfg = common.load_yaml("board.yaml")
    check(float(ycfg["square_size_mm"]) == 30.0 and isinstance(ycfg.get("board_height_mm"), (int, float)),
          f"board.yaml square_size_mm {ycfg['square_size_mm']}, board_height_mm {ycfg['board_height_mm']} (measured)")
    true = {"dx": 0.012, "dy": -0.018, "yaw_deg": 6.5, "scale_rank": 1.004, "scale_file": 0.997,
            "nominal_square_mm": 30.0, "board_height_mm": 0.0, "orientation": "black"}
    proj = BoardProjector(poses={"sessions": {"0": true}}, q6=Q_CAP, size=FULL, verbose=False)
    check(abs(proj.S - 0.030) < 1e-12 and abs(proj.bc[0] - (C.DEFAULT_CONFIG.board_gap + 4 * 0.030)) < 1e-12,
          f"projector nominal {proj.S * 1000:.1f} mm, pivot gap + 4 S = {proj.bc[0]:.3f} m")
    uv = proj.fk_board_to_px(proj.outer_corner_fr())
    fit = board_calibration.fit_board_from_four_corners(uv, common.load_intrinsics(FULL), proj.R_cw, proj.t_cw, 0.030,
                                                        0.0, "black", SimpleNamespace(cfg=C.DEFAULT_CONFIG))
    err = {k: abs(fit[k] - true[k]) for k in ("dx", "dy", "yaw_deg", "scale_rank", "scale_file")}
    check(max(err.values()) < 1e-6 and fit["rms_px"] < 1e-3,
          f"fit -> project round trip: scale {fit['scale_rank']:.4f} / {fit['scale_file']:.4f} (true 1.004 / 0.997), "
          f"square {fit['sq_rank_mm']:.2f} x {fit['sq_file_mm']:.2f} mm, rms {fit['rms_px']:.1e} px")
    legacy = BoardProjector(poses=POSES, q6=Q_CAP, size=FULL, verbose=False)
    check(abs(legacy.S - C.SQUARE) < 1e-12, "legacy session (no nominal_square_mm) stays relative to C.SQUARE 28 mm")
    import square_classifier as sqc
    pf = sqc.preflight(RAW, legacy)
    print(f"       pre-flight on the toy-board capture: {pf}")
    check(pf["median_square_px"] > 60 and pf["clip_frac_light"] < 0.01, "pre-flight square size / clipping measured")
    hot = np.clip(RAW.astype(np.float32) * 6.0, 0, 255).astype(np.uint8)
    pf2 = sqc.preflight(hot, legacy)
    check(not pf2["ok"] and any("cream clipping" in m for m in pf2["problems"]),
          f"6x over-exposed frame refused: {pf2['clip_frac_light'] * 100:.0f} % clipped light-square pixels")
    shifted = BoardProjector(poses={"sessions": {"0": dict(true, dx=0.25)}}, q6=Q_CAP, size=FULL, verbose=False)
    pf3 = sqc.preflight(RAW, shifted)
    check(not pf3["ok"] and any("coverage" in m for m in pf3["problems"]), "board partly out of view refused (coverage)")


# --------------------------------------------------------------------------- 8. Tier 1
def clean_probs(labels, conf=0.95):
    p = np.full((64, 3), (1 - conf) / 2)
    p[np.arange(64), labels] = conf
    return p


def set_sq(p, sq, e, w, b):
    p[chess.parse_square(sq)] = [e, w, b]


def changed_union(board):
    none = labels_from_board(board)
    U = np.zeros(64, bool)
    for mv in board.legal_moves:
        b = board.copy(stack=False)
        b.push(mv)
        U |= labels_from_board(b) != none
    return U


def test_tier1():
    print("8. Tier 1 recovery (masked legal-move posterior)", flush=True)
    rng = np.random.default_rng(5)
    moves = game_moves()
    b = chess.Board()
    for k, mv in enumerate(moves[:10]):                          # one confident misread no legal move explains
        nb = b.copy()
        nb.push(mv)
        p = clean_probs(labels_from_board(nb))
        cand = [i for i in np.where(~changed_union(b))[0]]
        i = int(rng.choice(cand))
        wrong = (labels_from_board(nb)[i] + 1) % 3
        p[i] = 0.05
        p[i, wrong] = 0.9
        ev = recover(b, p)
        if not (ev["type"] == "move" and ev["uci"] == mv.uci() and ev["suspect_squares"] == [chess.square_name(i)]):
            check(False, f"ply {k + 1} {b.san(mv)} with suspect {chess.square_name(i)}: {ev['type']} {ev.get('message')}")
        b.push(mv)
    check(True, "10 plies: true move recovered, the unexplained misread reported as suspect_squares")
    b = chess.Board()
    n_legal = b.legal_moves.count()
    p = clean_probs(labels_from_board(b))
    set_sq(p, "e2", 0.9, 0.08, 0.02)
    set_sq(p, "e4", 0.62, 0.36, 0.02)                            # heavily shadowed destination (true: white pawn)
    ev = recover(b, p)
    check(ev["type"] == "needs_verify" and {"e2", "e4"} <= set(ev["disputed_squares"])
          and len(ev["top"]) >= 2 and any(t["uci"] == "e2e4" for t in ev["top"]),
          f"shadowed e4: all {n_legal} legal moves scored, e2e4 kept in the ranking -> {ev['type']} "
          f"disputed {ev.get('disputed_squares')}")
    b = chess.Board()
    nb = b.copy()
    nb.push_san("Nf3")
    p = clean_probs(labels_from_board(nb))
    set_sq(p, "g1", 0.55, 0.05, 0.40)                            # true empty
    set_sq(p, "f3", 0.05, 0.55, 0.40)                            # true white (alternative: black)
    d = decide(b, p)
    ev = recover(b, p)
    check(d["type"] != "move" and ev["type"] == "move" and ev["uci"] == "g1f3",
          f"two low-confidence changed squares (p 0.55): decide {d['type']} -> Tier 1 {ev['type']} "
          f"{ev.get('san')} P={ev['posterior']}")
    b = chess.Board("r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 4 8")
    nb = b.copy()
    nb.push_san("O-O")
    p = clean_probs(labels_from_board(nb), 0.97)
    set_sq(p, "h1", 0.52, 0.43, 0.05)                            # rook source square misread-ish
    d = decide(b, p)
    ev = recover(b, p)
    check(ev["type"] == "move" and ev["san"] == "O-O",
          f"castling with a misread rook square: decide {d['type']} -> Tier 1 {ev['type']} {ev.get('san')} "
          f"P={ev['posterior']}")
    p = clean_probs(labels_from_board(chess.Board()))
    for sq in ("a6", "h6", "d5"):                                # 3 squares nothing explains: hand / knocked pieces
        set_sq(p, sq, 0.05, 0.9, 0.05)
    ev = recover(chess.Board(), p)
    check(ev["type"] == "occluded", f"3 suspect squares -> {ev['type']} (max_suspect 2)")
    p = clean_probs(labels_from_board(chess.Board()))
    set_sq(p, "e2", 0.95, 0.03, 0.02)
    set_sq(p, "e3", 0.5, 0.48, 0.02)
    set_sq(p, "e4", 0.5, 0.48, 0.02)
    ev = recover(chess.Board(), p)
    check(ev["type"] == "needs_verify" and {"e2", "e3", "e4"} <= set(ev["disputed_squares"]),
          f"e3 / e4 near-tie -> {ev['type']} disputed {ev.get('disputed_squares')}")


def test_engine_prior():
    print("9. --engine-prior (fake engine): breaks near-ties, never overrules clear vision", flush=True)
    calls = []

    def fake(board, moves):
        calls.append([m.uci() for m in moves])
        return {m.uci(): (40 if m.uci() == "e2e4" else -400) for m in moves}

    p = clean_probs(labels_from_board(chess.Board()))
    set_sq(p, "e2", 0.95, 0.03, 0.02)
    set_sq(p, "e3", 0.80, 0.18, 0.02)
    set_sq(p, "e4", 0.18, 0.80, 0.02)                            # vision prefers e2e4 by ~2.9 nats (< 3)
    no = recover(chess.Board(), p)
    yes = recover(chess.Board(), p, engine=fake)
    check(no["type"] == "needs_verify" and yes["type"] == "move" and yes["uci"] == "e2e4" and yes["engine_prior"],
          f"near-tie: without engine {no['type']}, with engine {yes['type']} {yes.get('san')} "
          f"(margin {yes['margin_vs_next']} nats)")

    def hates_e3(board, moves):
        return {m.uci(): (-1000 if m.uci() == "e2e3" else 50) for m in moves}

    p = clean_probs(labels_from_board(chess.Board()))
    set_sq(p, "e2", 0.95, 0.03, 0.02)
    set_sq(p, "e3", 0.05, 0.95, 0.00)
    set_sq(p, "e4", 0.95, 0.05, 0.00)                            # vision: e2e3 by ~5.9 nats
    n0 = len(calls)
    ev = recover(chess.Board(), p, engine=hates_e3)
    check(ev["type"] == "move" and ev["uci"] == "e2e3" and not ev["engine_prior"],
          f"5.9-nat vision decision kept against the engine: {ev.get('san')} (engine consulted: {ev['engine_prior']})")


# --------------------------------------------------------------------------- 10. Tier 2 (mocked motion)
class MockMover:
    def __init__(self, return_err=0.2, verify_err=0.3):
        self.at, self.calls = "watch_pose", []
        self.return_err, self.verify_err = return_err, verify_err

    def move_to(self, target, start=None):
        self.calls.append(f"{start}->{target}")
        self.at = target
        return self.verify_err if target == "verify_pose" else self.return_err


class _QueueClassifier:
    def __init__(self, probs):
        self.probs = probs

    def classify(self, frame, projector, empty_hint=None):
        return {"probs": self.probs, "outlier": np.zeros(64, bool), "gain": 1.0, "photometric_ok": True}


def test_tier2():
    print("10. Tier 2 second view (mock PoseMover, per-pose classifiers)", flush=True)
    check("arm_motion" not in sys.modules, "arm_motion not imported by the vision modules (no --allow-motion)")
    frame = cv2.resize(RAW, RT)
    proj = BoardProjector(poses=POSES, q6=Q_CAP, size=RT, verbose=False)
    proj.refine_with_four_corners(CLICKED * 2 / 3)
    fen = "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 4 8"
    b = chess.Board(fen)
    nb = b.copy()
    nb.push_san("O-O")
    pw = clean_probs(labels_from_board(nb), 0.97)
    set_sq(pw, "h1", 0.20, 0.75, 0.05)                           # watch view: rook square badly misread
    pv = clean_probs(labels_from_board(nb), 0.6)
    set_sq(pv, "h1", 0.97, 0.02, 0.01)                           # verify view sees h1 empty
    set_sq(pv, "a8", 0.05, 0.90, 0.05)                           # verify view is worse elsewhere (not disputed)
    # no motion allowed -> verify_manual
    tr = GameStateTracker(_QueueClassifier(pw), proj, fen=fen)
    ev = tr.evaluate(frame, 0.0)
    check(ev["type"] == "verify_manual" and "h1" in ev["disputed_squares"] and tr.board.fen() == fen,
          f"without motion: {ev['type']} disputed {ev['disputed_squares']}, FEN kept")
    mover = MockMover()
    sv = SecondView(mover, lambda f, hint: {"probs": pv, "photometric_ok": True}, lambda: frame)
    tr = GameStateTracker(_QueueClassifier(pw), proj, fen=fen, second_view=sv)
    ev = tr.evaluate(frame, 0.0)
    check(ev["type"] == "move" and ev["san"] == "O-O" and ev["recovered"] == "tier2" and tr.board.fen() == nb.fen(),
          f"misread rook square resolved by the second view: {ev['type']} {ev.get('san')} "
          f"(verify view used on {ev['tier2']['verify_used']})")
    check(mover.calls == ["watch_pose->verify_pose", "verify_pose->watch_pose"] and mover.at == "watch_pose",
          f"motion order {mover.calls}")
    check("a8" not in ev["tier2"]["verify_used"], "undisputed squares keep the watch reading")
    # ghost pieces from the oblique view -> illegal -> rejected, FEN kept, one trip per stable state
    pw = clean_probs(labels_from_board(chess.Board()))
    set_sq(pw, "e2", 0.95, 0.03, 0.02)
    set_sq(pw, "e3", 0.5, 0.48, 0.02)
    set_sq(pw, "e4", 0.5, 0.48, 0.02)
    pv = clean_probs(labels_from_board(chess.Board()))
    set_sq(pv, "e3", 0.02, 0.97, 0.01)
    set_sq(pv, "e4", 0.02, 0.97, 0.01)                           # both look occupied from the side (projection)
    mover = MockMover(return_err=1.4)
    sv = SecondView(mover, lambda f, hint: {"probs": pv, "photometric_ok": True}, lambda: frame)
    tr = GameStateTracker(_QueueClassifier(pw), proj, second_view=sv)
    check(proj.h_valid(), "watch homography valid before the trip")
    ev = tr.evaluate(frame, 0.0)
    check(ev["type"] == "unresolved" and tr.board.fen() == chess.Board().fen(),
          f"oblique ghost piece (e3 + e4 both occupied) rejected: {ev['type']} - {ev['message']}")
    check(not proj.h_valid(), "return error 1.4 deg > return_tol 1.0 -> watch homography invalidated (FK)")
    ev2 = tr.evaluate(frame, 3.0)
    check(ev2["type"] == "unresolved" and len(mover.calls) == 2, f"same stable state: no second trip ({mover.calls})")
    tr.tier2_done = False                                        # what human motion does in observe()
    tr.evaluate(frame, 6.0)
    check(len(mover.calls) == 4, "after new human motion a new trip is allowed")


# --------------------------------------------------------------------------- 11. PoseMover safety (no bus)
class MockBus:
    def __init__(self, q, land_err=None, interrupt_after=None):
        self.q = np.asarray(q, float).copy()
        self.writes = []
        self.land_err = land_err
        self.interrupt_after = interrupt_after

    def read(self):
        return self.q.copy()

    def write(self, q6):
        if self.interrupt_after is not None and len(self.writes) >= self.interrupt_after:
            self.interrupt_after = None
            raise KeyboardInterrupt
        self.writes.append(np.asarray(q6, float).copy())
        self.q = np.asarray(q6, float).copy()

    def close(self, release_torque):
        self.closed = release_torque


def test_pose_mover():
    print("11. PoseMover safety checks (mock bus, no serial)", flush=True)
    import arm_motion as am
    W = np.array([3.0, -25.0, -20.0, 100.0, 100.0, 1.0])
    V = np.array([10.0, -10.0, -40.0, 80.0, 100.0, 1.0])
    lim = {j: (-150.0, 150.0) for j in am.JOINTS[:5]}
    lim["gripper"] = (0.0, 100.0)
    cfg = {"max_speed_dps": 30.0, "settle_s": 0.0, "tol_deg": 1.0, "return_tol_deg": 1.0, "max_joint_delta_deg": 75.0}
    nosleep = dict(sleep=lambda s: None)
    bus = MockBus(W + np.r_[4.0, 0, 0, 0, 0, 0])
    m = am.PoseMover({"watch_pose": W, "verify_pose": V}, cfg, bus=bus, limits=lim, **nosleep)
    try:
        m.move_to("verify_pose", "watch_pose")
        check(False, "4 deg start deviation accepted")
    except am.SafetyError as e:
        check(not bus.writes, f"start-pose deviation > 3 deg refused with zero writes ({e})")
    try:
        am.PoseMover({"watch_pose": W, "verify_pose": V + np.r_[0, 0, 0, 80.0, 0, 0]}, cfg, bus=MockBus(W), limits=lim)
        check(False, "out-of-range verify_pose accepted")
    except am.SafetyError as e:
        check(True, f"verify_pose outside the calibrated range refused ({e})")
    bus = MockBus(W)
    m = am.PoseMover({"watch_pose": W, "verify_pose": W + np.r_[0, 0, 80.0, 0, 0, 0]}, cfg, bus=bus, limits=lim,
                     **nosleep)
    try:
        m.move_to("verify_pose", "watch_pose")
        check(False, "80 deg joint delta accepted")
    except am.SafetyError as e:
        check(not bus.writes, f"joint delta >= 75 deg refused with zero writes ({e})")
    try:
        m.check_move("watch_pose", "rest")
        check(False, "non-configured target accepted")
    except am.SafetyError:
        check(True, "only watch_pose <-> verify_pose targets accepted")
    bus = MockBus(W)
    m = am.PoseMover({"watch_pose": W, "verify_pose": V}, cfg, bus=bus, limits=lim, **nosleep)
    err = m.move_to("verify_pose", "watch_pose")
    path = np.array(bus.writes)
    v = np.abs(np.diff(np.vstack([W, path]), axis=0))[:, :5].max() * am.HZ
    sl, wf = am.JOINTS.index("shoulder_lift"), am.JOINTS.index("wrist_flex")
    tail = path[-10:]
    check(err < 1e-9 and np.allclose(path[-1], np.r_[V[:5], W[5]]), "verify_pose reached, gripper held")
    check(v <= 30.0 * 1.01, f"peak joint speed {v:.1f} deg/s <= max_speed_dps 30")
    check(np.all(np.diff(tail[:, sl]) <= 1e-9) and np.all(np.diff(tail[:, wf]) <= 1e-9)
          and path[:, sl].max() > V[sl] + 4.9, "final approach from +5 deg on shoulder_lift / wrist_flex (backlash)")
    bus.q = bus.q + np.r_[0, 1.4, 0, 0, 0, 0]                    # lands 1.4 deg off on the way back

    class Sticky(MockBus):
        def write(self, q6):
            super().write(q6)
            self.q = self.q + np.r_[0, 1.4, 0, 0, 0, 0]

    sb = Sticky(V)
    m2 = am.PoseMover({"watch_pose": W, "verify_pose": V}, cfg, bus=sb, limits=lim, **nosleep)
    m2.at = "verify_pose"
    e2 = m2.move_to("watch_pose", "verify_pose")
    check(abs(e2 - 1.4) < 1e-6, f"settle error reported ({e2:.2f} deg > return_tol 1.0 -> caller invalidates H)")
    ib = MockBus(W, interrupt_after=20)
    m3 = am.PoseMover({"watch_pose": W, "verify_pose": V}, cfg, bus=ib, limits=lim, **nosleep)
    try:
        m3.move_to("verify_pose", "watch_pose")
        check(False, "Ctrl-C swallowed")
    except KeyboardInterrupt:
        check(np.allclose(ib.writes[-1], ib.writes[-2]) and len(ib.writes) == 21,
              "Ctrl-C mid-move: present pose commanded (hold), KeyboardInterrupt re-raised, no input()")


# --------------------------------------------------------------------------- 12. Phase 2C click UI + acceptance
def test_click_ui_acceptance():
    print("12. Phase 2C click UI header strip, scale tolerance 0.97..1.03, stale-fit warnings", flush=True)
    import contextlib
    import io
    bc = board_calibration
    labels = ["1: bottom-left", "2: bottom-right", "3: top-right", "4: top-left"]
    for (w, h), hdr_exp in (((1280, 720), 70), ((1920, 1080), 105)):
        frame = cv2.resize(RAW, (w, h))
        hdr = bc._header_px(h)
        check(hdr == hdr_exp, f"{w}x{h}: header strip {hdr} px")
        canvas = bc._click_canvas(frame, [], labels, hdr)
        check(canvas.shape == (h + hdr, w, 3), f"{w}x{h}: canvas {canvas.shape[1]}x{canvas.shape[0]} = frame + header")
        check(np.array_equal(canvas[hdr:], frame), f"{w}x{h}: frame rows identical below the header (no banner over a1/h1)")
        top = canvas[:hdr].reshape(-1, 3)
        bg = np.all(top == np.array(bc.HEADER_BG, np.uint8), axis=1).mean()
        check(0.5 < bg < 1.0, f"{w}x{h}: header = background {bg * 100:.0f} % + prompt text")
    check(bc._canvas_to_frame(400, 70 + 5, 70, 1280, 720) == (400, 5), "click (400, hdr + 5) -> frame (400, 5)")
    check(bc._canvas_to_frame(400, 69, 70, 1280, 720) is None and bc._canvas_to_frame(5, 0, 70, 1280, 720) is None,
          "clicks in the header strip ignored")
    check(bc._canvas_to_frame(-3, 70 + 900, 70, 1280, 720) == (0, 719) and
          bc._canvas_to_frame(1400, 100, 70, 1280, 720) == (1279, 30), "out-of-frame clicks clamped")
    pts = [(100, 80), (1180, 80), (1180, 650), (100, 650)]
    c4 = bc._click_canvas(cv2.resize(RAW, RT), pts, labels, 70)
    px = c4[70 + 80, 100].astype(int)
    check(px[1] >= 200 and px[0] < 60 and px[2] < 60, f"clicked marker drawn at its frame pixel (+hdr): BGR {px.tolist()}")
    ok = {"scale_rank": 0.9846, "scale_file": 1.0212, "rms_px": 3.1}
    check(bc.fit_acceptance(ok, 0.030) == [], "29.5 x 30.6 mm (scale_file 1.0212), rms 3.1 px accepted")
    check(bc.SCALE_TOL == 0.03 and bc.RMS_PX_MAX == 8.0, "SCALE_TOL 0.03, RMS_PX_MAX 8.0")
    bad = bc.fit_acceptance(dict(ok, scale_file=1.031), 0.030)
    check(len(bad) == 1 and "scale_file" in bad[0] and "0.97..1.03" in bad[0], f"scale_file 1.031 rejected: {bad[0]}")
    bad = bc.fit_acceptance(dict(ok, scale_rank=0.969), 0.030)
    check(len(bad) == 1 and "scale_rank" in bad[0], "scale_rank 0.969 rejected")
    bad = bc.fit_acceptance(dict(ok, rms_px=8.2), 0.030)
    check(len(bad) == 1 and "8.20 px" in bad[0], "rms 8.2 px rejected (stays strict)")
    yaml_z = float(common.load_yaml("board.yaml")["board_height_mm"])
    sess = {"dx": 0.0, "dy": 0.0, "yaw_deg": 0.0, "scale_rank": 1.0, "scale_file": 1.0, "nominal_square_mm": 30.0,
            "board_height_mm": yaml_z + 35.0, "orientation": "black", "accepted": False,
            "acceptance": {"problems": ["scale_file = 0.9120 outside 0.97..1.03"]}}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        BoardProjector(poses={"sessions": {"0": sess}}, q6=Q_CAP, size=FULL, verbose=True)
    out = buf.getvalue()
    check(f"fitted at z = {yaml_z + 35.0:.1f} mm" in out, "projector warns: session height != board.yaml board_height_mm")
    check("--force" in out and "0.9120" in out, "projector warns: session saved with --force (failed acceptance)")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        BoardProjector(poses={"sessions": {"0": dict(sess, board_height_mm=yaml_z, accepted=True)}}, q6=Q_CAP,
                       size=FULL, verbose=True)
    check("WARNING" not in buf.getvalue(), "accepted session at the board.yaml height: no warning")


# --------------------------------------------------------------------------- 13. full-sensor capture + downscale
class FakeUVC:
    """Models the wrist camera: MJPG 1920x1080 = full sensor; MJPG 1280x720 = 1:1 centre crop (measured 2026-12-09)."""
    instances = []

    def __init__(self, dev, api=None):
        self.dev, self.api, self.sets, self.props, self.released = dev, api, [], {}, False
        self.full = self.sensor_frame()
        FakeUVC.instances.append(self)

    @staticmethod
    def sensor_frame():
        yy, xx = np.mgrid[0:1080, 0:1920]
        f = np.dstack([(xx * 255 // 1919), (yy * 255 // 1079), ((xx + yy) % 256)]).astype(np.uint8)
        for (y0, x0), c in zip(((0, 0), (0, 1860), (1020, 0), (1020, 1860)),
                               ((0, 0, 255), (0, 255, 0), (255, 0, 0), (255, 255, 255))):
            f[y0:y0 + 60, x0:x0 + 60] = c          # 60x60 corner blocks: TL red, TR green, BL blue, BR white
        return f

    def isOpened(self):
        return True

    def set(self, prop, val):
        self.sets.append((prop, val))
        self.props[prop] = val
        return True

    def get(self, prop):
        return float(self.props.get(prop, 0))

    def mode(self):
        return int(self.props.get(cv2.CAP_PROP_FRAME_WIDTH, 640)), int(self.props.get(cv2.CAP_PROP_FRAME_HEIGHT, 480))

    def read(self):
        w, h = self.mode()
        if (w, h) == (1920, 1080):
            return True, self.full.copy()
        if (w, h) == (1280, 720):
            return True, self.full[180:900, 320:1600].copy()      # native 720p mode = centre crop
        return False, None

    def grab(self):
        return True

    def retrieve(self, *a):
        return self.read()

    def release(self):
        self.released = True


def test_full_sensor_capture():
    print("13. camera: full-sensor 1920x1080 MJPG + INTER_AREA downscale (fake V4L2 device, no hardware)", flush=True)
    import os
    import tempfile
    from unittest import mock
    from square_classifier import SquareClassifier as SC
    check(common.sensor_resolution() == (1920, 1080), "camera.yaml sensor_resolution 1920x1080")
    applied = []
    with tempfile.NamedTemporaryFile() as dev, \
            mock.patch.dict(os.environ, {"SO101_WRIST_CAM": dev.name}), \
            mock.patch.object(cv2, "VideoCapture", FakeUVC), \
            mock.patch.object(common, "set_controls", lambda d, c: applied.append(dict(c))):
        FakeUVC.instances.clear()
        cap = common.open_camera((1280, 720))
        fake = FakeUVC.instances[-1]
        check(fake.api == cv2.CAP_V4L2, "opened with cv2.CAP_V4L2")
        props = [k for k, _ in fake.sets]
        mjpg = cv2.VideoWriter_fourcc(*"MJPG")
        check((cv2.CAP_PROP_FOURCC, mjpg) in fake.sets and
              props.index(cv2.CAP_PROP_FOURCC) < props.index(cv2.CAP_PROP_FRAME_WIDTH),
              "MJPG FOURCC set before the frame size")
        check(fake.mode() == (1920, 1080) and (cv2.CAP_PROP_FRAME_WIDTH, 1280) not in fake.sets
              and (cv2.CAP_PROP_FRAME_HEIGHT, 720) not in fake.sets,
              f"V4L2 configured {fake.mode()[0]}x{fake.mode()[1]}, never the cropped native 1280x720 mode")
        check(isinstance(cap, common.DownscaledCapture), "runtime size returned as DownscaledCapture")
        ok, f = cap.read()
        check(ok and f.shape == (720, 1280, 3), f"read() -> {f.shape}")
        ref = cv2.resize(fake.full, (1280, 720), interpolation=cv2.INTER_AREA)
        check(np.array_equal(f, ref), "frame == cv2.resize(1080p, (1280, 720), INTER_AREA) (full field of view)")
        corners = {"TL": f[10, 10], "TR": f[10, 1269], "BL": f[709, 10], "BR": f[709, 1269]}
        want = {"TL": (0, 0, 255), "TR": (0, 255, 0), "BL": (255, 0, 0), "BR": (255, 255, 255)}
        check(all(tuple(int(v) for v in corners[k]) == want[k] for k in want),
              "all four 1080p corner markers present in the 720p frame (no crop)")
        g = common.grab(cap, flush=2)
        check(g is not None and g.shape == (720, 1280, 3), "common.grab() (flush + read) also downscaled")
        check(cap.get(cv2.CAP_PROP_FRAME_WIDTH) == 1280 and cap.get(cv2.CAP_PROP_FRAME_HEIGHT) == 720,
              "get(FRAME_WIDTH / HEIGHT) reports the delivered 1280x720")
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            check(False, "frame size change on the wrapper accepted")
        except ValueError:
            check(True, "frame size change on the wrapper refused (sensor mode is fixed)")
        cap.release()
        check(fake.released, "release() reaches the device")
        check(applied and applied[0] == dict(common.camera_cfg().get("controls", {})), "camera.yaml controls applied")

        cap = common.open_camera((1920, 1080), calibration=True)
        ok, f = cap.read()
        check(isinstance(cap, FakeUVC) and f.shape == (1080, 1920, 3),
              "1920x1080 (board_calibration / hand_eye / intrinsics) unchanged: native mode, no wrapper")

        class IgnoresMode(FakeUVC):
            def read(self):
                return True, self.full[180:900, 320:1600].copy()
        with mock.patch.object(cv2, "VideoCapture", IgnoresMode):
            try:
                common.open_camera((1280, 720))
                check(False, "camera ignoring the 1920x1080 request accepted")
            except SystemExit as e:
                check("full-sensor 1920x1080" in str(e), f"camera ignoring the 1920x1080 request refused: {e}")
        try:
            common.open_camera((2560, 1440))
            check(False, "size above the sensor accepted")
        except SystemExit:
            check(True, "size above the sensor mode refused")

    tag = common.capture_tag((1280, 720))
    check(tag == "sensor 1920x1080 -> 1280x720 INTER_AREA" and common.capture_tag((1920, 1080)) == "native 1920x1080",
          f"capture tags: '{tag}'")
    check(not common.capture_ok(None, (1280, 720)) and common.capture_ok(tag, (1280, 720))
          and common.capture_ok(None, (1920, 1080)),
          "untagged 720p data (native crop mode) rejected; tagged 720p and legacy 1080p accepted")
    try:
        SC({"size": [1280, 720]}, {}).check_capture()
        check(False, "crop-mode baseline accepted")
    except SystemExit as e:
        check("--calibrate-empty" in str(e), "untagged 1280x720 empty_board_baseline refused -> re-run --calibrate-empty")
    SC({"size": [1280, 720], "capture": tag}, {}).check_capture()
    check(True, "baseline tagged with the downscaled capture accepted")


# --------------------------------------------------------------------------- 14. Tier 1 perspective overhang
def test_overhang():
    print("14. Tier 1 perspective overhang (camera looks from rank 8 toward rank 1)", flush=True)
    from game_state_tracker import strong_arrivals, front_square
    sq = chess.parse_square
    check(front_square(sq("g1")) == sq("g2") and front_square(sq("g8")) is None
          and front_square(sq("g2"), "white") == sq("g1"), "front_square: g2 overhangs g1 (orientation black)")
    b = chess.Board()
    for san in ("e4", "e5"):
        b.push_san(san)
    fen = b.fen()
    nb = b.copy()
    nb.push_san("Nf3")
    p = clean_probs(labels_from_board(nb))
    set_sq(p, "f3", 0.01, 0.98, 0.01)                            # the knight arrived: clear
    set_sq(p, "g1", 0.15, 0.80, 0.05)                            # g2 pawn's head still read on the vacated g1
    d = decide(b, p)
    ev = recover(b, p)
    check(ev["type"] == "move" and ev["uci"] == "g1f3" and ev["recovered"] == "tier1",
          f"1. e4 e5 2. Nf3, g1 still W p=0.80: decide {d['type']} -> Tier 1 {ev['type']} {ev.get('san')} "
          f"P={ev['posterior']}")
    check(ev["arrivals"] == ["f3"] and ev["overhang_squares"] == ["g1"] and "none" in ev["excluded"]
          and {"d1f3", "f2f3"} <= set(ev["excluded"]),
          f"no move ruled out by the f3 arrival; Qf3 / f3 ruled out ({ev['excluded']['d1f3']}; "
          f"{ev['excluded']['f2f3']}); g1 = overhang")
    proj = BoardProjector(poses=POSES, q6=Q_CAP, size=RT, verbose=False)
    frame = cv2.resize(RAW, RT)
    tr = GameStateTracker(_QueueClassifier(p), proj, fen=fen, parallax=None)     # geometry-free one-rank rules
    ev = tr.evaluate(frame, 0.0)
    check(ev["type"] == "move" and ev["san"] == "Nf3" and ev.get("recovered") == "tier1" and tr.board.fen() == nb.fen(),
          f"tracker: MOVE {ev.get('san')} [{ev.get('recovered')}], FEN advanced")
    # the reported live failure: g1 read as confidently as f3 -> decide's no-move ties Nf3 -> plain no_change
    pt = clean_probs(labels_from_board(nb), 0.98)                # every square as confident as f3 ...
    set_sq(pt, "g1", 0.01, 0.98, 0.01)                           # ... including the overhung g1
    d = decide(b, pt)
    tr = GameStateTracker(_QueueClassifier(pt), proj, fen=fen, parallax=None)
    ev = tr.evaluate(frame, 0.0)
    check(d["type"] == "no_change" and ev["type"] == "verify_manual" and {"f3", "g1", "d1", "f2"} <= set(
          ev["disputed_squares"]) and tr.board.fen() == fen,
          f"g1 read W p=0.98: decide {d['type']} no longer accepted -> Tier 1 {ev['top'][0]['san']}/"
          f"{ev['top'][1]['san']}/{ev['top'][2]['san']} indistinguishable -> {ev['type']} {ev['disputed_squares']}")
    # unique destination: only Bc1 reaches f4; c1 still reads W strongly under the c2 pawn's head -> accepted
    ub = chess.Board("4k3/8/8/8/8/8/2P5/2B1K3 w - - 0 1")
    unb = ub.copy()
    unb.push_san("Bf4")
    pu = clean_probs(labels_from_board(unb))
    set_sq(pu, "c1", 0.03, 0.95, 0.02)
    ev = recover(ub, pu)
    check(ev["type"] == "move" and ev["uci"] == "c1f4" and ev["overhang_squares"] == ["c1"],
          f"unique legal move to f4, vacated c1 behind the c2 pawn reads W p=0.95: {ev['type']} {ev.get('san')}")
    nb2 = chess.Board("4k3/8/8/8/8/8/8/2B1K3 w - - 0 1")
    nnb2 = nb2.copy()
    nnb2.push_san("Bf4")
    pn = clean_probs(labels_from_board(nnb2))
    set_sq(pn, "c1", 0.03, 0.95, 0.02)
    ev = recover(nb2, pn)
    check(ev["type"] == "needs_verify" and "c1" in ev["disputed_squares"],
          f"same but nothing in front of c1 (no overhang to explain it): {ev['type']} {ev['disputed_squares']}")
    # safety: one strong misread on an empty square does not invent a move
    ps = clean_probs(labels_from_board(chess.Board()))
    set_sq(ps, "f3", 0.01, 0.98, 0.01)
    ev = recover(chess.Board(), ps)
    check(ev["type"] == "needs_verify", f"start position, f3 misread W p=0.98 (g1 / f2 still clearly W): {ev['type']} "
                                        f"{ev['message']}")
    # persistent overhang behind a piece is not an arrival (empty g1 behind the g2 pawn after Nf3 ... Nc6)
    ob = chess.Board()
    for san in ("Nf3", "Nc6"):
        ob.push_san(san)
    po = clean_probs(labels_from_board(ob))
    set_sq(po, "g1", 0.02, 0.96, 0.02)
    ev = recover(ob, po)
    check(strong_arrivals(ob, po) == [] and ev["type"] != "move" and "arrivals" not in ev,
          f"W p=0.96 on the empty g1 behind the g2 pawn: not an arrival, no move invented ({ev['type']}: "
          f"{ev['message']})")


# --------------------------------------------------------------------------- 15. frame-to-frame patch delta
class _NoJitter:
    """render() rng stand-in: pieces exactly at the square centres, no brightness change, no noise."""
    def normal(self, loc, scale, size=None):
        return np.zeros(size) if size is not None else 0.0

    def uniform(self, a, b, size=None):
        return (a + b) / 2


class _SeqClassifier:
    def __init__(self, results):
        self.results = list(results)

    def classify(self, frame, projector, empty_hint=None):
        return self.results.pop(0)


def test_patch_delta():
    print("15. frame-to-frame patch delta breaks the g1f3 / d1f3 / f2f3 overhang tie", flush=True)
    import square_classifier as sqc
    rng = np.random.default_rng(11)
    proj = BoardProjector(poses=POSES, q6=Q_CAP, size=FULL, verbose=False)
    b = chess.Board()
    for san in ("e4", "e5"):
        b.push_san(san)
    fen = b.fen()
    nb = b.copy()
    nb.push_san("Nf3")

    def L_of(img):
        return sqc._lab(proj.rectify_all(img, sqc.N, sqc.MARGIN))[..., 0]

    def noisy(img):
        return np.clip(img.astype(np.float32) + rng.normal(0, 3.0, img.shape), 0, 255).astype(np.uint8)

    fA = noisy(render(b, proj, _NoJitter()))                                     # last accepted board
    fB = noisy(np.roll(render(nb, proj, _NoJitter()), (1, 1), axis=(0, 1)))      # after Nf3, sheet crept 1 px
    LA, LB = L_of(fA), L_of(fB)
    dl = sqc.patch_delta(LB, LA)
    sq = chess.parse_square
    untouched = [i for i in range(64) if i not in (sq("g1"), sq("f3"))]
    check(dl[sq("g1")] > 6 and dl[sq("f3")] > 6 and np.percentile(dl[untouched], 95) < 3,
          f"patch_delta: g1 {dl[sq('g1')]:.1f}, f3 {dl[sq('f3')]:.1f} L*; untouched 95th pct "
          f"{np.percentile(dl[untouched], 95):.2f} (d1 {dl[sq('d1')]:.2f}, f2 {dl[sq('f2')]:.2f}) despite 1 px creep")

    p = clean_probs(labels_from_board(nb))
    set_sq(p, "f3", 0.01, 0.98, 0.01)
    for s_ in ("g1", "d1", "f2"):
        set_sq(p, s_, 0.05, 0.90, 0.05)                         # g1 under the g2 pawn's head reads like d1 / f2
    no = recover(b, p)
    ev = recover(b, p, delta=dl)
    check(no["type"] == "needs_verify" and ev["type"] == "move" and ev["uci"] == "g1f3"
          and ev["recovered"] == "tier1" and ev["delta_choice"] == "g1f3" and ev["overhang_squares"] == ["g1"],
          f"g1 / d1 / f2 all W 0.90: without delta {no['type']}; with delta {ev['type']} {ev.get('san')} "
          f"[{ev['recovered']}] from_delta {ev['from_delta']} (thr {ev['delta_thr']})")
    check("unchanged (delta" in ev["excluded"]["d1f3"] and "unchanged (delta" in ev["excluded"]["f2f3"],
          f"Qf3 / f3 excluded: {ev['excluded']['d1f3']} | {ev['excluded']['f2f3']}")

    def veto(d, why):
        e = recover(b, p, delta=d)
        check(e["type"] == "needs_verify" and why in e["message"], f"{e['type']}: {e['message']}")

    base = np.abs(rng.normal(0.8, 0.3, 64))
    d = base.copy(); d[sq("f3")] = 25.0
    veto(d, "no from-square changed")                                           # phantom: nothing left g1 / d1 / f2
    d = base.copy(); d[[sq("f3"), sq("g1"), sq("d1")]] = 25.0
    veto(d, "cannot tell")                                                      # two from-squares changed
    d = base.copy(); d[[sq("f3"), sq("g1")]] = 25.0; d[sq("f2")] = 4.0
    veto(d, "cannot tell")                                                      # f2 partly changed (>= thr / 2)
    d = base.copy(); d[sq("g1")] = 25.0
    veto(d, "unchanged since the last accepted board")                          # arrival square never changed
    d = base.copy(); d[[sq("f3"), sq("d1")]] = 25.0
    e = recover(b, p, delta=d)
    check(e["type"] == "move" and e["uci"] == "d1f3", f"d1 changed instead (queen left): {e['type']} {e.get('san')}")

    ub = chess.Board("4k3/8/8/8/8/8/2P5/2B1K3 w - - 0 1")                       # Bf4 is the only move to f4
    unb = ub.copy()
    unb.push_san("Bf4")
    pu = clean_probs(labels_from_board(unb))
    set_sq(pu, "c1", 0.03, 0.95, 0.02)
    d = np.full(64, 0.8); d[sq("f4")] = 25.0
    e = recover(ub, pu, delta=d)
    check(e["type"] == "needs_verify" and "no from-square changed" in e["message"],
          f"unique Bf4 but c1 unchanged since the last accepted board: {e['type']} (delta vetoes the unique rule)")
    d[sq("c1")] = 25.0
    e = recover(ub, pu, delta=d)
    check(e["type"] == "move" and e["uci"] == "c1f4", f"unique Bf4 with c1 changed: {e['type']} {e.get('san')}")
    bare = chess.Board("4k3/8/8/8/8/8/8/2B1K3 w - - 0 1")                     # same, nothing in front of c1
    e = recover(bare, pu, delta=d)
    check(e["type"] == "needs_verify" and "no overhang" in e["message"],
          f"c1 changed but nothing in front of it explains its W reading: {e['type']}: {e['message']}")

    # tracker: reference = patches of the last ACCEPTED board; the Nf3 read is resolved from it
    clean_b = {"probs": clean_probs(labels_from_board(b)), "outlier": np.zeros(64, bool), "gain": 1.0,
               "photometric_ok": True, "patch_L": LA}
    tie = {"probs": p, "outlier": np.zeros(64, bool), "gain": 1.0, "photometric_ok": True, "patch_L": LB}
    tr = GameStateTracker(_SeqClassifier([clean_b, tie]), proj, fen=fen, parallax=None)   # one-rank rules + tie-break
    e0 = tr.evaluate(fA, 0.0)
    check(e0["type"] == "no_change" and tr.ref_fen == fen and tr.ref_L is not None,
          "clean no_change read of 1. e4 e5 stored as the reference frame")
    e1 = tr.evaluate(fB, 1.0)
    check(e1["type"] == "move" and e1["san"] == "Nf3" and e1.get("delta_choice") == "g1f3"
          and tr.board.fen() == nb.fen() and tr.ref_fen == nb.fen(),
          f"tracker: MOVE {e1.get('san')} [{e1.get('recovered')}] via from_delta {e1.get('from_delta')}; "
          f"reference advanced to the new FEN")
    tr.set_fen(fen)
    check(tr.ref_L is None and tr.patch_delta(tie) is None, "set_fen clears the reference (no stale delta)")
    tr2 = GameStateTracker(_SeqClassifier([tie]), proj, fen=fen, parallax=None)
    e2 = tr2.evaluate(fB, 0.0)
    check(e2["type"] == "verify_manual" and tr2.board.fen() == fen,
          f"no accepted reference yet -> no delta -> {e2['type']} (FEN kept)")


# --------------------------------------------------------------------------- 16. camera controls lock + readback
class FakeCamCtl:
    """A UVC camera's control block, seen through OpenCV (cap.get / cap.set) AND v4l2-ctl (common.set_controls /
    cvn.get_controls patched onto the same store). While auto exposure / auto WB are on, every frame makes the camera
    pick its own exposure / gain / WB (auto_values); the frame brightness follows the exposure."""
    PROP = {v: k for k, v in cvn.CV_PROP.items()}

    def __init__(self, reject_ae=(), reject_ae_v4l2=(), ignore=(), v4l2=True, auto_values=None):
        self.ctl = {"auto_exposure": 3, "exposure_time_absolute": 157, "gain": 0, "white_balance_automatic": 1,
                    "white_balance_temperature": 4000, "brightness": 0, "contrast": 32, "gamma": 100,
                    "backlight_compensation": 1, "power_line_frequency": 2}
        self.reject_ae, self.reject_ae_v4l2, self.ignore = set(reject_ae), set(reject_ae_v4l2), set(ignore)
        self.v4l2 = v4l2
        self.auto_values = auto_values or {"exposure_time_absolute": 333, "gain": 22, "white_balance_temperature": 5100}
        self.log = []                                  # (source, control, value) in write order
        self.released = False

    def _write(self, src, k, v):
        self.log.append((src, k, v))
        if k == "auto_exposure" and v in (self.reject_ae if src == "cv" else self.reject_ae_v4l2):
            return False
        if k not in self.ignore:
            self.ctl[k] = v
        return True

    # OpenCV side
    def set(self, prop, val):
        k = self.PROP.get(prop)
        return True if k is None else self._write("cv", k, val)

    def get(self, prop):
        k = self.PROP.get(prop)
        return float(self.ctl[k]) if k in self.ctl else -1.0

    def read(self):
        if self.ctl["auto_exposure"] == 3:             # aperture priority: the camera meters this frame
            self.ctl.update({k: v for k, v in self.auto_values.items() if k != "white_balance_temperature"})
        if self.ctl["white_balance_automatic"] == 1:
            self.ctl["white_balance_temperature"] = self.auto_values["white_balance_temperature"]
        g = int(np.clip(self.ctl["exposure_time_absolute"] * 0.36, 0, 255))
        return True, np.full((72, 128, 3), g, np.uint8)

    def release(self):
        self.released = True

    # v4l2-ctl side
    def v4l2_set(self, dev, controls):
        if self.v4l2:
            for k, v in controls.items():
                self._write("v4l2", k, int(v))

    def v4l2_get(self, dev, names):
        return {k: int(self.ctl[k]) for k in names if k in self.ctl} if self.v4l2 else {}


def _cam_patches(fake, mode="fixed"):
    import copy
    from unittest import mock
    cfg = copy.deepcopy(common.camera_cfg())
    cfg["vision_controls"] = {**cfg.get("vision_controls", {}), "mode": mode, "settle_s": 0.05}
    return [mock.patch.object(common, "camera_cfg", lambda: cfg),
            mock.patch.object(common, "open_camera", lambda size=None, calibration=False: fake),
            mock.patch.object(common, "camera_device", lambda: "/dev/fake-uvc"),
            mock.patch.object(common, "set_controls", fake.v4l2_set),
            mock.patch.object(cvn, "get_controls", fake.v4l2_get)]


def _open_with(fake, locked=None, mode="fixed"):
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.ExitStack() as st:
        for p in _cam_patches(fake, mode):
            st.enter_context(p)
        with contextlib.redirect_stdout(buf):
            cap, rec = cvn.open_vision_camera((1280, 720), locked)
    return cap, rec, buf.getvalue()


def _first(log, pred):
    return next((i for i, e in enumerate(log) if pred(e)), None)


def test_camera_lock():
    print("16. camera controls: manual exposure / WB locked flags-first, read back, verified, round-tripped "
          "(fake UVC control block, no hardware)", flush=True)
    import tempfile
    from unittest import mock
    import square_classifier as sqc
    numeric = set(cvn.LOCK_ORDER)
    vc = common.camera_cfg()["vision_controls"]
    check(vc["mode"] == "fixed" and vc["exposure_time_absolute"] == 210 and vc["gain"] == 15
          and vc["white_balance_temperature"] == 4600 and vc["gamma"] == 135 and vc["backlight_compensation"] == 0,
          f"camera.yaml vision_controls default: mode fixed, exposure 210 / gain 15 / WB 4600 / gamma 135 / backlight 0")
    fake0 = FakeCamCtl()                                  # --calibrate-empty with the default (fixed) mode
    _, rec0, _ = _open_with(fake0, None, mode="fixed")
    i0_ae = _first(fake0.log, lambda e: e[1] == "auto_exposure" and e[2] == 1)
    i0_num = _first(fake0.log, lambda e: e[1] in numeric)
    check(rec0["verified"] and rec0["exposure_time_absolute"] == 210 and rec0["gain"] == 15
          and rec0["white_balance_temperature"] == 4600 and rec0["auto_exposure"] == 1
          and not any(e[1] == "auto_exposure" and e[2] == cvn.AE_AUTO for e in fake0.log) and i0_ae < i0_num,
          "fixed mode: 210 locked manual-flags-first and verified; AE never switched on")
    baseline_cc = {"exposure_time_absolute": 210, "white_balance_temperature": 4600, "gain": 15, "gamma": 135,
                   "backlight_compensation": 0}                      # today's empty_board_baseline.json record
    fake = FakeCamCtl()
    cap, rec, out = _open_with(fake, baseline_cc)
    check(rec["verified"] and rec["problems"] == [] and "WARNING" not in out,
          f"baseline controls re-applied and verified ({rec['problems']})")
    i_ae = _first(fake.log, lambda e: e[1] == "auto_exposure" and e[2] == 1)
    i_wb = _first(fake.log, lambda e: e[1] == "white_balance_automatic" and e[2] == 0)
    i_num = _first(fake.log, lambda e: e[1] in numeric)
    check(None not in (i_ae, i_wb, i_num) and i_ae < i_num and i_wb < i_num,
          f"manual flags written before any numeric value (AE@{i_ae}, AWB@{i_wb}, first value@{i_num})")
    check(all(fake.ctl[k] == v for k, v in baseline_cc.items()) and fake.ctl["auto_exposure"] == 1
          and fake.ctl["white_balance_automatic"] == 0, "camera holds exactly the stored values, auto modes off")
    check(all(rec[k] == v for k, v in baseline_cc.items()) and rec["auto_exposure"] == 1
          and rec["white_balance_automatic"] == 0 and rec["brightness"] == 0 and rec["contrast"] == 32,
          "record = exact read-back values (+ brightness / contrast read back: the record is complete)")
    for _ in range(30):                                   # a hand over the bright board: AE would react here
        cap.read()
    check(fake.ctl["exposure_time_absolute"] == 210 and fake.ctl["white_balance_temperature"] == 4600,
          "30 more frames: exposure / WB unchanged (locked)")

    stored = cvn.camera_controls_to_store(rec)
    fake2 = FakeCamCtl()                                  # next session: the camera powers up in auto again
    _, rec2, _ = _open_with(fake2, stored)
    check(rec2["verified"] and all(rec2[k] == rec[k] for k in cvn.CONTROL_KEYS if k in rec),
          "re-open with the stored record -> identical read-back (round trip)")
    check(any(e[1] == "brightness" for e in fake2.log) and any(e[1] == "contrast" for e in fake2.log),
          "the completed record also pins brightness / contrast on the next open")
    check(all(e[0] == "cv" for e in fake2.log if e[1] in numeric),
          "values written through cap.set (OpenCV CAP_PROP_*), v4l2-ctl only as fallback")

    fake3 = FakeCamCtl(reject_ae={1}, v4l2=False)
    _, rec3, _ = _open_with(fake3, baseline_cc)
    check(("cv", "auto_exposure", 0.25) in fake3.log and rec3["auto_exposure"] == 0.25 and rec3["verified"],
          "CAP_PROP_AUTO_EXPOSURE=1 refused -> fallback 0.25 accepted and verified")

    fake4 = FakeCamCtl(reject_ae={1, 0.25}, reject_ae_v4l2={1})
    _, rec4, out4 = _open_with(fake4, baseline_cc)
    check(not rec4["verified"] and any("auto_exposure" in p for p in rec4["problems"])
          and "camera controls not locked" in out4, f"camera stuck in auto exposure -> verified False + warning "
                                                   f"({rec4['problems']})")
    fake5 = FakeCamCtl(ignore={"exposure_time_absolute"})
    _, rec5, _ = _open_with(fake5, baseline_cc)
    check(not rec5["verified"] and any("exposure_time_absolute" in p for p in rec5["problems"]),
          "exposure write silently ignored -> read-back mismatch reported")

    fake6 = FakeCamCtl()
    _, rec6, out6 = _open_with(fake6, None, mode="auto_then_lock")
    check(rec6["verified"] and rec6["exposure_time_absolute"] == 333 and rec6["gain"] == 22
          and rec6["white_balance_temperature"] == 5100 and rec6["auto_exposure"] == 1
          and rec6["white_balance_automatic"] == 0 and "auto_brightness" in rec6,
          f"auto_then_lock (--calibrate-empty): stores the values AE / AWB settled on, locked manual ({out6.strip()})")
    i_auto = _first(fake6.log, lambda e: e[1] == "auto_exposure" and e[2] == cvn.AE_AUTO)
    i_pipe = _first(fake6.log, lambda e: e[1] == "backlight_compensation" and e[2] == 0)
    i_ae6 = _first(fake6.log, lambda e: e[1] == "auto_exposure" and e[2] == 1)
    i_lock = _first(fake6.log[i_ae6:], lambda e: e[1] == "exposure_time_absolute")
    check(None not in (i_auto, i_pipe, i_ae6, i_lock) and i_pipe < i_auto < i_ae6,
          "backlight 0 / gamma applied before AE settles; manual flags set after the settle, before the values")

    # baseline helpers: camera_controls survives save -> load
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "empty_board_baseline.json"
        base = {"size": [1280, 720], "capture": common.capture_tag((1280, 720)), "camera_controls": stored,
                "photometric_fit": sqc.PHOTOMETRIC_FIT}
        SquareClassifier(base, {"x": np.zeros(3)}).save(path)
        got = SquareClassifier.load(path).base["camera_controls"]
        check(got == json.loads(json.dumps(stored)), "camera_controls round-trips through the baseline save / load")

    # --lock-camera: re-locks the baseline's own values, stores the complete record; refuses on mismatch
    class _Clf:
        def __init__(self, raw):
            self.base = {"size": [1280, 720], "camera_controls": dict(baseline_cc), "projector": {"H": None}}
            self.raw, self.saved = raw, 0

        def projector(self, q6=None, size=None):
            return SimpleNamespace(h_valid=lambda: True)

        def classify(self, frame, proj, empty_hint=None):
            return {"photometric_raw": list(self.raw)}

        def save(self, path=None, pose=None):
            self.saved += 1

    import builtins
    import contextlib
    import io
    for raw, want_saved in (((1.01, -0.6), True), ((0.986, -11.8), False)):
        clf = _Clf(raw)
        fake7 = FakeCamCtl()
        args = SimpleNamespace(pose="watch_pose", no_serial=True, frames=3, force=False)
        with contextlib.ExitStack() as st:
            for p in _cam_patches(fake7):
                st.enter_context(p)
            st.enter_context(mock.patch.object(sqc.SquareClassifier, "load", classmethod(lambda cls, **k: clf)))
            st.enter_context(mock.patch.object(cvn, "get_joints", lambda no_serial=False, pose="watch_pose":
                                               (np.zeros(6), "poses.yaml")))
            st.enter_context(mock.patch.object(cvn, "average_frames",
                                               lambda cap, n=5, gap_s=0.08: (np.zeros((72, 128, 3), np.uint8), [])))
            st.enter_context(mock.patch.object(builtins, "input", lambda *a: ""))
            st.enter_context(contextlib.redirect_stdout(io.StringIO()))
            try:
                sqc.cmd_lock_camera(args)
                err = None
            except SystemExit as e:
                err = str(e)
        if want_saved:
            cc = clf.base["camera_controls"]
            check(clf.saved == 1 and err is None and cc["verified"] and cc["brightness"] == 0 and cc["contrast"] == 32
                  and cc["auto_exposure"] == 1 and cc["exposure_time_absolute"] == 210 and "locked_at" in cc
                  and cc["photometric_check"]["ok"],
                  "--lock-camera: baseline values re-locked, complete read-back record + photometric check stored")
        else:
            check(clf.saved == 0 and err and "NOT SAVED" in err and "--calibrate-empty" in err,
                  f"--lock-camera on a baseline the image no longer matches (0.986, -11.8) -> NOT SAVED")


# --------------------------------------------------------------------------- 17. settle gate after occlusion / light
class _PhaseClassifier:
    """Returns queued results first, then the current one; counts calls."""
    def __init__(self, res):
        self.res, self.queue, self.calls = res, [], 0

    def classify(self, frame, projector, empty_hint=None):
        self.calls += 1
        r = self.queue.pop(0) if self.queue else self.res
        return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in r.items()}


def _reading(probs, light_ok=True):
    return {"probs": probs, "outlier": np.zeros(64, bool), "gain": 1.0, "photometric_ok": light_ok,
            "photometric_raw": [1.0, 0.0] if light_ok else [0.91, -8.6]}


def test_settle_gate():
    print("17. settle gate: occluded / lighting_changed -> >= 0.8 s of clean frames before a move or verify_manual",
          flush=True)
    proj = BoardProjector(poses=POSES, q6=Q_CAP, size=RT, verbose=False)
    still = cv2.resize(RAW, RT)
    rest = still.copy()                                   # a hand RESTING over the board (no motion, many squares)
    cv2.rectangle(rest, (500, 250), (760, 470), (60, 120, 200), -1)
    hands = []
    for k in range(4):
        h = still.copy()
        cv2.rectangle(h, (300 + 120 * k, 150 + 60 * k), (520 + 120 * k, 330 + 60 * k), (60, 120, 200), -1)
        hands.append(h)
    b4 = chess.Board()
    b4.push_san("e4")
    b5 = b4.copy()
    b5.push_san("e5")
    clean4, clean5 = _reading(clean_probs(labels_from_board(b4))), _reading(clean_probs(labels_from_board(b5)))
    occl = clean_probs(labels_from_board(b4))
    for sq in ("c4", "d4", "f4", "c5", "d5", "f5", "c6", "d6", "e6", "f6"):   # the hand's colour: nothing legal explains
        set_sq(occl, sq, 0.05, 0.05, 0.90)
    occluded = _reading(occl)
    trans = clean_probs(labels_from_board(b4))           # e7 pawn lifted: e7 empty, e5 / e6 undecided
    set_sq(trans, "e7", 0.95, 0.02, 0.03)
    set_sq(trans, "e5", 0.50, 0.02, 0.48)
    set_sq(trans, "e6", 0.50, 0.02, 0.48)
    transitional = _reading(trans)

    ctrl = GameStateTracker(_PhaseClassifier(transitional), proj, fen=b4.fen(), log_dir=None)
    e = ctrl.evaluate(still, 0.0)
    check(e["type"] == "verify_manual", f"control: the transitional frame alone triggers {e['type']} (no gate)")
    ctrl2 = GameStateTracker(_PhaseClassifier(occluded), proj, fen=b4.fen(), log_dir=None)
    check(ctrl2.evaluate(still, 0.0)["type"] == "occluded", "control: the resting-hand reading is 'occluded'")

    clf = _PhaseClassifier(clean4)
    tr = GameStateTracker(clf, proj, fen=b4.fen(), log_dir=None)
    check(tr.settle_s == 0.8 and tr.settle_frames == cvn.VISION_DEFAULTS["settle_frames"],
          f"settle defaults from common_vision.VISION_DEFAULTS ({tr.settle_s} s, {tr.settle_frames} frames)")
    t, dt, evs = 0.0, 0.1, []

    def run(frames, n=1):
        nonlocal t
        for _ in range(n):
            for f in frames:
                ev = tr.observe(f, t)
                if ev is not None:
                    evs.append((round(t, 2), ev))
                t += dt

    run([still], 15)                                      # 1.5 s still: one clean read
    check([e["type"] for _, e in evs] == ["no_change"], f"initial read: {[e['type'] for _, e in evs]}")
    evs.clear()
    clf.res = occluded
    run(hands, 2)                                         # the hand comes in (motion) ...
    run([rest], 40)                                       # ... and rests over the board for 4 s
    kinds = [e["type"] for _, e in evs]
    check(kinds == ["occluded"] and tr.settling and tr.settle_reason == "hand",
          f"resting hand: ONE 'occluded' event, then settling (no repeats over 3 s of probes: {kinds})")
    check(sum(h["event"] == "settling" for h in tr.history) == 1, "'settling' logged once")
    evs.clear()
    clf.res, clf.queue = clean5, [transitional]          # the hand leaves; the first probe sees a transitional frame
    run(hands[:1], 1)
    t_still = t
    n_before = clf.calls
    run([still], 30)
    kinds = [e["type"] for _, e in evs]
    moves = [(ts, e) for ts, e in evs if e["type"] == "move"]
    check(not any(k in ("verify_manual", "needs_verify", "unresolved") for k in kinds)
          and not any(h["event"] in ("verify_manual", "unresolved") for h in tr.history),
          f"transitional frame inside the settle window never triggers verify_manual ({kinds})")
    check(len(moves) == 1 and moves[0][1]["san"] == "e5" and tr.board.fen() == b5.fen(),
          f"exactly one move after the window: {[(ts, e.get('san')) for ts, e in moves]}")
    t_first_probe = t_still + tr.stable_s
    check(moves and moves[0][0] >= t_first_probe + tr.settle_s - 1e-6,
          f"move accepted only after stable_s + settle_s ({moves[0][0] - t_still:.1f} s after the hand left; "
          f">= {tr.stable_s + tr.settle_s:.1f})")
    check(clf.calls - n_before >= tr.settle_frames + 1, f"{clf.calls - n_before} probes + 1 read inside the window")
    check(sum(h["event"] == "settled" for h in tr.history) == 1 and not tr.settling, "'settled' logged once; gate open")

    evs.clear()                                           # lighting burst (AE pumping / a shadow) after a hand
    clf.res = _reading(clean_probs(labels_from_board(b5)), light_ok=False)
    run(hands, 1)
    run([still], 50)                                      # 5 s of lighting_changed frames
    kinds = [e["type"] for _, e in evs]
    check(kinds == ["lighting_changed"] and tr.settling and tr.settle_reason == "lighting",
          f"5 s of bad light: ONE lighting_changed event, no 3 s re-read spam ({kinds})")
    evs.clear()
    clf.res = clean5
    run([still], 12)
    kinds = [e["type"] for _, e in evs]
    check(kinds == ["no_change"] and not tr.settling and tr.board.fen() == b5.fen(),
          f"light restored: read again after the clean window, FEN kept ({kinds})")
    check(sum(h["event"] == "settling" for h in tr.history) == 2 and sum(h["event"] == "settled" for h in tr.history) == 2,
          "one settling / settled pair per period")

    evs.clear()                                           # a hand left on the board: one reminder only
    clf.res = occluded
    run(hands, 1)
    run([rest], 150)
    kinds = [e["type"] for _, e in evs]
    check(kinds == ["occluded", "settle_timeout"] and "still not readable" in evs[-1][1]["message"],
          f"dirty for > settle_warn_s ({tr.settle_warn_s:.0f} s): a single settle_timeout reminder ({kinds})")
    clf.res = clean5
    e = tr.evaluate(still, t)                             # R key: manual read-now bypasses the gate
    check(e["type"] == "no_change" and not tr.settling, "R (read now) with a clean board ends the settle period")


# --------------------------------------------------------------------------- 18. photometric fit
def test_photometric_fit():
    print("18. photometric fit: per-colour LTS (no silent offset = 0), baseline match check", flush=True)
    import square_classifier as sqc
    rng = np.random.default_rng(5)
    n = sqc.N
    L_base = np.where(LIGHT, 80.0, 45.0)[:, None, None] + rng.normal(0, 0.6, (64, n, n))
    base_lab = np.zeros((64, n, n, 3), np.float32)
    base_lab[..., 0] = L_base
    clf = SquareClassifier({}, {"base_lab": base_lab})
    occupied = sqc.start_labels() != 0
    hint = ~occupied

    def frame(a, b):
        lab = np.zeros_like(base_lab)
        lab[..., 0] = a * L_base + b + rng.normal(0, 0.6, (64, n, n))
        lab[occupied, ..., 0] = rng.uniform(10, 90, (int(occupied.sum()), 1, 1))   # pieces on ranks 1-2 / 7-8
        return lab

    lab = frame(0.95, -10.0)
    _, _, raw = clf.photometric(lab, hint)
    check(abs(raw[0] - 0.95) < 0.03 and abs(raw[1] + 10.0) < 1.5,
          f"start position, L*_now = 0.95 L*_base - 10: fit ({raw[0]:.3f}, {raw[1]:+.2f})")

    def old_fit(lab, hint):                               # the previous global trim, for comparison
        x = np.median(base_lab[hint, ..., 0].reshape(int(hint.sum()), -1), 1)
        y = np.median(lab[hint, ..., 0].reshape(int(hint.sum()), -1), 1)
        def fit(sel):
            if sel.sum() < 4 or np.ptp(x[sel]) < 10:
                return float(np.median(y[sel] / np.maximum(x[sel], 1.0))), 0.0
            a_, b_ = np.polyfit(x[sel], y[sel], 1)
            return float(a_), float(b_)
        a, b = float(np.median(y / np.maximum(x, 1.0))), 0.0
        h = max(4, int(0.4 * len(x)))
        for _ in range(5):
            sel = np.zeros(len(x), bool)
            sel[np.argsort(np.abs(y - (a * x + b)))[:h]] = True
            a, b = fit(sel)
        return a, b
    oa, ob = old_fit(lab, hint)
    check(ob == 0.0 and abs(oa - 0.73) < 0.03,
          f"(the old global trim converged on one colour: ({oa:.3f}, {ob:+.1f}) - the live game's 0.73 / 0.0)")
    _, _, raw1 = clf.photometric(frame(1.0, 0.0), hint)
    check(abs(raw1[0] - 1) < 0.02 and abs(raw1[1]) < 1.0, f"identity frames fit ({raw1[0]:.3f}, {raw1[1]:+.2f})")
    one = hint & LIGHT
    _, _, raw2 = clf.photometric(frame(0.95, -10.0), one)
    check(raw2[1] == 0.0 and abs(raw2[0] - (0.95 * 80 - 10) / 80) < 0.02,
          f"only one square colour usable -> gain-only fallback ({raw2[0]:.3f}, {raw2[1]:+.1f})")
    ok_a, _ = sqc.photometric_match((0.73, 0.0))
    ok_b, _ = sqc.photometric_match((0.98, -1.0))
    ok_c, _ = sqc.photometric_match((0.986, -11.8))
    ok_d, msg = sqc.photometric_match((float("nan"), float("nan")))
    check(not ok_a and ok_b and not ok_c and not ok_d, "photometric_match: rejects (0.73, 0) / (0.986, -11.8) / no fit; "
                                                       "accepts (0.98, -1)")

    for raw, why in (((0.90, -6.5), "--lock-camera"), ((0.986, -11.8), "not photometrically comparable")):
        clf2 = SquareClassifier({}, {})                   # calibrate_start refuses frames that do not match
        def fake_features(frame_, projector, empty_hint=None, _raw=raw, _c=clf2):
            _c.last_photometric_raw = _raw
            return np.zeros((64, 9))
        clf2.features = fake_features
        try:
            clf2.calibrate_start([np.zeros((8, 8, 3), np.uint8)], None)
            check(False, f"calibrate_start accepted frames fitted as {raw}")
        except sqc.CalibrationMismatch as e:
            check(why in str(e) and "--calibrate-empty" in str(e),
                  f"--calibrate-start: frames fitted as {raw} vs the empty baseline -> CalibrationMismatch ('{why}')")


# --------------------------------------------------------------------------- 19. empty gate vs piece overlap
def test_empty_gate_overlap():
    print("19. empty gate: overlap empties (d6 / f6) left out of its thresholds; disabled if a start piece passes it",
          flush=True)
    import square_classifier as sqc
    F = list(sqc.FEATURES)
    y = sqc.start_labels()
    W, B = sqc.CLASSES.index("white"), sqc.CLASSES.index("black")
    kinds = {   # per-feature means of synthetic square appearances (floor sheet, 2026-12-09 calibration)
        "empty": dict(d_core=1.0, d_full=1.0, frac_core=0.005, d_grad=0.05, dL_core=0.0, L_chg=0.0, C_chg=0.0,
                      p90_L_diff=1.0, edge_frac=0.02),
        "black": dict(d_core=14.0, d_full=10.0, frac_core=0.60, d_grad=0.9, dL_core=-25.0, L_chg=25.0, C_chg=4.0,
                      p90_L_diff=6.0, edge_frac=0.30),
        "white": dict(d_core=9.0, d_full=7.0, frac_core=0.40, d_grad=0.6, dL_core=12.0, L_chg=88.0, C_chg=6.0,
                      p90_L_diff=14.0, edge_frac=0.25),
        # cream-on-cream rank-2 pawn: weak in the gate features, white in colour
        "faint": dict(d_core=4.0, d_full=3.0, frac_core=0.09, d_grad=0.30, dL_core=3.0, L_chg=88.0, C_chg=6.0,
                      p90_L_diff=8.0, edge_frac=0.09),
        # d6 / f6: the black rank-7 pawn heads overhang these EMPTY squares (camera behind rank 8)
        # (black-like enough that stage 1 reads them black in every frame, as on the real 20:25 floor-sheet data)
        "overlap": dict(d_core=11.0, d_full=8.0, frac_core=0.45, d_grad=0.8, dL_core=-22.0, L_chg=25.0, C_chg=4.0,
                        p90_L_diff=5.5, edge_frac=0.26),
        "invisible": None}                               # set per test
    names = [sq[0] for sq in sqc.SQUARES]

    def build(kind_of, k=5, seed=19):
        rng = np.random.default_rng(seed)
        def row(kind):
            mu = np.array([kinds[kind][f] for f in F])
            return mu + rng.normal(0, 1, len(F)) * np.maximum(np.abs(mu) * 0.05, 0.01)
        X = np.stack([np.stack([row(kind_of(i)) for i in range(64)]) for _ in range(k)])
        E = np.stack([np.stack([row("empty") for _ in range(64)]) for _ in range(k)])
        clf = SquareClassifier({}, {"start_feats": X, "start_labels": y, "empty_feats": E})
        clf.fit()
        return clf, X

    def kind_overlap(i):
        n = names[i]
        if n in ("d6", "f6"):
            return "overlap"
        if n[1] == "2":
            return "faint"
        return {0: "empty", W: "white", B: "black"}[int(y[i])]

    clf, X = build(kind_overlap)
    gate = clf.base["empty_gate"]
    d6 = names.index("d6")
    t = "light" if LIGHT[d6] else "dark"
    stage1 = clf.predict_proba(X[-1]).argmax(1)
    check(stage1[d6] == B and stage1[names.index("f6")] == B, "stage 1 reads the overlap empties d6 / f6 as black")
    check(gate["excluded_empties"] == ["d6", "f6"], f"d6 / f6 left out of the gate thresholds ({gate['excluded_empties']})")
    g = gate[t]
    check(g["enabled"] and g["pieces_under_gate"] == [] and g["thresholds"]["d_core"] < kinds["faint"]["d_core"],
          f"{t} gate stays ON and tight (d_core <= {g['thresholds']['d_core']:.2f} < rank-2 pawn "
          f"{kinds['faint']['d_core']}), no pieces under it")
    rank2 = [names.index(f"{c}2") for c in "abcdefgh"]
    m = np.zeros(64, bool)
    for Xf in X:
        m |= clf.gate_mask(Xf)
    check(not m[rank2].any(), "no rank-2 white pawn is ever gated to empty")

    old = clf._fit_gate(list(X), y, None)                # without the stage-1 screen: the d6 / f6 values stretch it
    og = old[t]
    under2 = [n for n in og["pieces_under_gate"] if n[1] == "2"]
    check(og["thresholds"]["d_core"] > 1.3 * kinds["overlap"]["d_core"] * 0.9 and under2,
          f"(unscreened: d_core <= {og['thresholds']['d_core']:.2f} swallows {under2} ...)")
    check(not og["enabled"] and "would pass it" in og["disabled_reason"],
          f"... and is then DISABLED, never overwriting them ({og['disabled_reason']})")

    kinds["invisible"] = kinds["empty"]                  # a2: a pawn that looks exactly like its empty square
    clf2, X2 = build(lambda i: "invisible" if names[i] == "a2" else kind_overlap(i), seed=23)
    a2 = names.index("a2")
    t2 = "light" if LIGHT[a2] else "dark"
    g2 = clf2.base["empty_gate"][t2]
    m2 = np.zeros(64, bool)
    for Xf in X2:
        m2 |= clf2.gate_mask(Xf)
    check("a2" in g2["pieces_under_gate"] and not g2["enabled"] and not m2[LIGHT == (t2 == "light")].any(),
          f"a start piece under the {t2} gate ({g2['pieces_under_gate']}) -> {t2} gate disabled, no {t2} square gated")
    other = "dark" if t2 == "light" else "light"
    check(clf2.base["empty_gate"][other]["enabled"] in (True, False) and "disabled_reason" in clf2.base["empty_gate"][other],
          f"the {other} gate is decided on its own ({'ON' if clf2.base['empty_gate'][other]['enabled'] else 'OFF'})")


# --------------------------------------------------------------------------- 20-22. 3D column + height-aware parallax
# The real rig's refined homography (custom/vision/output/calib_20261209_214606, auto_7x7 0.34 px): camera at board
# (f 3.04, r 9.52) 330.1 mm above the 30 mm floor sheet, behind rank 8 looking toward rank 1 (rank 1 at the image top).
H_RIG = np.array([[-0.076448, -0.005553, 0.344248],
                  [-0.003694, 0.072233, -0.412541],
                  [0.006884, -0.023494, 1.0]])
FEN12 = "1rbq1rk1/2pp1ppp/p1n3n1/2P1p3/2N1P3/B1Pp1N2/P4PPP/R2Q1RK1 w - - 4 12"   # game_20261209_214744 before 12. Qxd3


def rig_projector() -> BoardProjector:
    import copy
    poses = copy.deepcopy(POSES)
    poses["sessions"]["0"]["nominal_square_mm"] = 30.0            # metric scale of the plane pose: 30 mm squares
    p = BoardProjector(poses=poses, q6=Q_CAP, size=RT, verbose=False)
    p._set_H(H_RIG, "synthetic rig (calib_20261209_214606 homography)", {})
    return p


def piece_profile(piece: str, z):
    """Staunton-like radius (mm) at height z for the synthetic renders: wide base, slender stem, collar, neck, crown
    tapering to a finial. Fitted so a 56 mm queen on d3 hides d2's upright column only below ~13 mm, as the real queen
    does in frame_057 (column dE 52 / 35 at z 6 / 9 mm, <= 5 from 12 mm up)."""
    h, rb, rt = cvn.piece_geometry()[piece.upper()]
    return np.interp(np.asarray(z, float) / h, [0.0, 0.10, 0.20, 0.70, 0.74, 0.80, 0.84, 0.92, 1.0],
                     [rb, rb, 0.50 * rb, 0.34 * rb, 0.75 * rt, 0.75 * rt, 0.40 * rt, 0.50 * rt, 0.15 * rt])


class SynthRig:
    """Renders the 30 mm cream / tan sheet on the floor through the projector's homography + lens distortion, with
    pieces as solids of revolution (stacked cross-section discs projected with board_to_pixel, far -> near)."""
    SHEET = 0.9
    CREAM, TAN, FLOOR = (220, 232, 238), (90, 130, 175), (62, 74, 86)
    WHITE, BLACK = np.array([150, 188, 205], float), np.array([30, 28, 33], float)

    def __init__(self, proj: BoardProjector, seed: int = 0):
        self.p = proj
        W, H = proj.size
        uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        nrm = proj.intr.undistort_points(np.column_stack([uu.ravel(), vv.ravel()]))
        hom = np.column_stack([nrm, np.ones(len(nrm))]) @ np.linalg.inv(proj.H).T
        f, r = (hom[:, 0] / hom[:, 2]).reshape(H, W), (hom[:, 1] / hom[:, 2]).reshape(H, W)
        fi, ri = np.floor(f + 0.5).astype(int), np.floor(r + 0.5).astype(int)
        on = (fi >= 0) & (fi <= 7) & (ri >= 1) & (ri <= 8)
        m = self.SHEET
        sheet = (f > -0.5 - m) & (f < 7.5 + m) & (r > 0.5 - m) & (r < 8.5 + m)
        img = np.empty((H, W, 3), np.float32)
        img[:] = self.FLOOR
        img[sheet] = self.CREAM
        img[on & ~LIGHT[np.clip(fi, 0, 7) + 8 * (np.clip(ri, 1, 8) - 1)]] = self.TAN
        grain = cv2.GaussianBlur(np.random.default_rng(seed).normal(0, 4.0, (H, W)).astype(np.float32), (0, 0), 1.5)
        self.base = np.clip(img + grain[..., None], 0, 255).astype(np.uint8)
        self.cam = proj.camera_in_board()

    def render(self, board: chess.Board, rng, noise: float = 2.0) -> np.ndarray:
        img = self.base.copy()
        fc, rc, _ = self.cam
        S = self.p.S * 1000.0
        a = np.linspace(0, 2 * np.pi, 28, endpoint=False)
        pcs = sorted(((-np.hypot(chess.square_file(q) - fc, chess.square_rank(q) + 1 - rc), q, pc)
                      for q, pc in board.piece_map().items()), key=lambda x: x[0])
        for _, q, pc in pcs:
            f0, r0 = chess.square_file(q), chess.square_rank(q) + 1
            h = cvn.piece_geometry()[pc.symbol().upper()][0]
            col = self.WHITE if pc.color == chess.WHITE else self.BLACK
            for z in np.arange(0.0, h + 1e-6, 0.75):
                rho = float(piece_profile(pc.symbol(), z)) / S
                uv = self.p.board_to_pixel(f0 + rho * np.cos(a), r0 + rho * np.sin(a), np.full(len(a), z))
                shade = tuple(float(c) for c in np.clip(col * (0.80 + 0.35 * z / h), 0, 255))
                cv2.fillConvexPoly(img, np.round(uv * 16).astype(np.int32), shade, lineType=cv2.LINE_AA, shift=4)
        out = img.astype(np.float32) * rng.uniform(0.99, 1.01) + rng.normal(0, noise, img.shape)
        return np.clip(out, 0, 255).astype(np.uint8)


def test_3d_geometry():
    print("20. 3D geometry: board_to_pixel(x, y, z), camera_in_board, ParallaxModel coverage, piece heights", flush=True)
    from game_state_tracker import ParallaxModel
    rig = rig_projector()
    fk = BoardProjector(poses=POSES, q6=Q_CAP, size=RT, verbose=False)
    g = np.stack(np.meshgrid(np.linspace(-0.5, 7.5, 9), np.linspace(0.5, 8.5, 9)), -1).reshape(-1, 2)
    for name, p in (("refined H", rig), ("FK", fk)):
        d = np.abs(p.board_to_pixel(g[:, 0], g[:, 1], 0.0) - p._board_to_px(g)).max()
        check(d < 1e-3, f"{name}: board_to_pixel(x, y, z=0) == _board_to_px on 81 grid corners (max {d:.1e} px)")
    fc, rc, hc = rig.camera_in_board()
    check(abs(fc - 3.04) < 0.02 and abs(rc - 9.52) < 0.02 and abs(hc - 330.1) < 1.0,
          f"camera_in_board of the rig homography: f {fc:.2f}, r {rc:.2f}, {hc:.1f} mm above the sheet")
    sq = chess.parse_square
    top = rig.board_to_pixel(3.0, 3.0, 56.0)
    poly = rig.square_polygons_px(inset=0.0)
    inside = {n: cv2.pointPolygonTest(poly[n].astype(np.float32), tuple(float(v) for v in top), False) >= 0
              for n in ("d1", "d2", "d3")}
    check(inside["d2"] and not inside["d3"] and not inside["d1"],
          f"the top of a 56 mm piece on d3 projects inside d2 (away from the camera): {np.round(top, 1).tolist()}")
    pm = ParallaxModel.from_projector(rig)
    cq, cp = pm.coverage(sq("d3"), "Q"), pm.coverage(sq("g2"), "P")
    W = pm.expected(chess.Board("4k3/8/8/8/8/3Q4/8/4K3 w - - 0 1"))
    check(cq[sq("d2")] >= 0.6 and cq[sq("d1")] < 0.05 and cp[sq("g1")] < 0.35 and W[sq("d2")].tolist() == [1.0, 1.0, 0.0]
          and W[sq("d1")].tolist() == [1.0, 0.0, 0.0],
          f"ParallaxModel: Q d3 hides {cq[sq('d2')]:.2f} of d2's core, {cq[sq('d1')]:.2f} of d1's; P g2 -> g1 "
          f"{cp[sq('g1')]:.2f}; W[d2] = {W[sq('d2')].tolist()} (empty or white)")
    try:
        ParallaxModel((3.0, 9.0, 60.0))
        check(False, "a camera 60 mm above the sheet was accepted")
    except ValueError:
        check(True, "ParallaxModel refuses a camera < 70 mm above the sheet")
    defaults = {"K": 58.0, "Q": 56.0, "B": 46.0, "R": 36.0, "N": 33.0, "P": 29.0}
    over = cvn.piece_heights_mm({"piece_heights_mm": {"q": 60}})
    check(cvn.piece_heights_mm({}) == defaults and cvn.piece_heights_mm() == defaults and over["Q"] == 60.0
          and over["K"] == 58.0, f"piece_heights_mm: defaults == board.yaml {cvn.piece_heights_mm()}; override Q -> 60")
    try:
        cvn.piece_heights_mm({"piece_heights_mm": {"X": 10}})
        check(False, "unknown piece X accepted")
    except ValueError:
        check(True, "piece_heights_mm refuses an unknown piece")


def _rig_scene():
    """Rig projector, renderer, 3d_column + flat classifiers trained on 5 empty + 6 start renders, and the renders of
    FEN12 before 12. Qxd3, after it, and after 12... Rb1 (cached)."""
    global _RIG_SCENE
    if "_RIG_SCENE" in globals():
        return _RIG_SCENE
    import contextlib
    import io
    proj = rig_projector()
    rig = SynthRig(proj)
    rng = np.random.default_rng(12)
    empty = [rig.render(chess.Board(None), rng) for _ in range(5)]
    start = [rig.render(chess.Board(), rng) for _ in range(6)]
    clfs = {}
    for mode in ("3d_column", "flat"):
        clf = SquareClassifier()
        with contextlib.redirect_stdout(io.StringIO()):
            clf.calibrate_empty(empty, proj, locked={}, source="synthetic rig", feature_mode=mode)
            clf.calibrate_start(start, proj)
        clfs[mode] = clf
    b0 = chess.Board(FEN12)
    b1 = b0.copy()
    b1.push_san("Qxd3")
    b2 = b1.copy()
    b2.push_san("Rb1")
    frames = [rig.render(b, rng) for b in (b0, b1, b2)]
    _RIG_SCENE = SimpleNamespace(proj=proj, rig=rig, clfs=clfs, boards=(b0, b1, b2), frames=frames)
    return _RIG_SCENE


def test_option_a_column():
    print("21. Option A: 3D base + upright column on a synthetic rig (56 mm Q on d3 leaning into d2)", flush=True)
    sc = _rig_scene()
    sq = chess.parse_square
    c3, cf = sc.clfs["3d_column"], sc.clfs["flat"]
    cg = c3.base["empty_gate"].get("column") or {}
    check(c3.mode == "3d_column" and cf.mode == "flat" and cf.base["empty_gate"].get("column") is None
          and all(cg.get(k, {}).get("enabled") for k in ("light", "dark")),
          f"3d_column baseline: column gate ON for light / dark (thresholds {cg.get('light', {}).get('thresholds')}); "
          f"flat baseline: none")
    y1 = labels_from_board(sc.boards[1])
    r3 = c3.classify(sc.frames[1], sc.proj)
    rf = cf.classify(sc.frames[1], sc.proj)
    p3, pf = r3["probs"].argmax(1), rf["probs"].argmax(1)
    d2 = r3["per_square"]["d2"]
    prof = np.round(r3["spine"][sq("d2")], 0).astype(int).tolist()
    check(p3[sq("d3")] == 1 and p3[sq("d2")] == 0 and p3[sq("d1")] == 0 and d2["column_gate"],
          f"3d_column after 12. Qxd3: d3 {sqc_name(p3[sq('d3')])}, d2 {sqc_name(p3[sq('d2')])} (column gate: col_med "
          f"{d2['col_med']}, col_frac {d2['col_frac']}; dE by height 6..30 mm {prof}), d1 {sqc_name(p3[sq('d1')])}")
    check(int((p3 == y1).sum()) == 64, f"3d_column: {int((p3 == y1).sum())}/64 squares of the Qxd3 position")
    check(pf[sq("d3")] == 1 and pf[sq("d2")] == 1,
          f"flat (control): d2 {sqc_name(pf[sq('d2')])} -- the queen's body over d2's floor, the live misread")
    r3b = c3.classify(sc.frames[2], sc.proj)
    y2 = labels_from_board(sc.boards[2])
    check(int((r3b["probs"].argmax(1) == y2).sum()) == 64,
          f"3d_column after 12... Rb1: {int((r3b['probs'].argmax(1) == y2).sum())}/64 (b1 black rook, b8 empty)")
    # an older baseline (saved before the column features: no feature_mode) loads as 'flat' with a NOTE, still works
    import contextlib
    import io
    import tempfile
    import square_classifier as sqc
    old = SquareClassifier(dict(cf.base), dict(cf.arr))
    old.base.pop("feature_mode")
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "empty_board_baseline.json"
        old.save(path)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ld = SquareClassifier.load(path)
    ro = ld.classify(sc.frames[1], sc.proj)
    check(ld.mode == "flat" and "NOTE" in buf.getvalue() and "--train-from" in buf.getvalue() and sqc.FEATURE_MODE ==
          "3d_column" and not np.any(ro["column_gated"]) and ro["probs"].argmax(1)[chess.parse_square("d3")] == 1,
          "a baseline without feature_mode loads as 'flat' (NOTE: retrain with --train-from), classifies, no column gate")


def sqc_name(k) -> str:
    return "W" if k == 1 else "B" if k == 2 else "."


def test_option_c_tracker():
    print("22. Option C: tracker resolves 12. Qxd3 / 12... Rb1 with height-aware parallax + frame delta", flush=True)
    import contextlib
    import io
    sc = _rig_scene()
    want = [m.uci() for m in sc.boards[2].move_stack[-2:]]

    def run(mode, parallax):
        tr = GameStateTracker(sc.clfs[mode], sc.proj, fen=FEN12, save_frames=False, parallax=parallax)
        evs, masks = [], []
        with contextlib.redirect_stdout(io.StringIO()):
            for i, fr in enumerate(sc.frames):
                evs.append(tr.evaluate(fr, float(i)))
                masks.append(None if tr.ref_L is None else
                             [chess.square_name(int(v)) for v in np.flatnonzero(tr.ref_mask)] if tr.ref_mask is not None
                             else [])
        return tr, evs, masks

    def scores(ev):
        top = {t_["san"]: t_ for t_ in ((ev.get("scores") or {}).get("top") or ev.get("top") or [])}
        return {k: (top[k]["score"], top[k]["transition"]) for k in ("Qxd3", "Qd2") if k in top}

    tr, evs, masks = run("3d_column", "auto")
    desc = tr.parallax.describe() if tr.parallax is not None else {}
    check(tr.parallax is not None and abs(desc["camera_height_mm"] - 330.1) < 1.0 and desc["pieces"]["Q"][0] == 56.0,
          f"parallax 'auto' from the projector: camera ({desc.get('camera_f')}, {desc.get('camera_r')}) "
          f"{desc.get('camera_height_mm')} mm, Q {desc.get('pieces', {}).get('Q')}")
    kinds = [e["type"] for e in evs]
    e1, e2 = evs[1], evs[2]
    sc1 = scores(e1)
    check(kinds[0] == "no_change" and masks[0] is not None and "d2" in masks[0],
          f"pre-move read: {kinds[0]}, stored as the delta reference with its outlier squares masked {masks[0]} "
          f"(d2 under the d3 pawn's head)")
    check(e1["type"] == "move" and e1["san"] == "Qxd3" and "verify_manual" not in kinds and set(sc1) == {"Qxd3", "Qd2"}
          and sc1["Qxd3"][1] > sc1["Qd2"][1] and sum(sc1["Qxd3"]) > sum(sc1["Qd2"]),
          f"3d_column + parallax: {e1['type']} {e1.get('san')} [{e1.get('recovered') or 'direct'}]; (score, transition) "
          f"{sc1} -- Qxd3 strictly beats Qd2 on both")
    check(e2["type"] == "move" and e2["san"] == "Rb1" and [m.uci() for m in tr.board.move_stack] == want
          and tr.board.fen() == sc.boards[2].fen(),
          f"then {e2['type']} {e2.get('san')} [{e2.get('recovered') or 'direct'}]: FEN {tr.board.fen()}")
    trc, evc, mc = run("flat", None)
    check(evc[1]["type"] == "move" and evc[1]["san"] == "Qd2" and mc[0] is None,
          f"control, flat + one-rank rules (before this change): {evc[1]['type']} {evc[1].get('san')} "
          f"[{evc[1].get('recovered')}] -- the live misread reproduced (geometry-free: no reference from a frame with "
          f"outlier squares)")
    _, ev, _ = run("flat", "auto")
    s1 = scores(ev[1])
    check(ev[1]["type"] == "move" and ev[1]["san"] == "Qxd3" and ev[2].get("san") == "Rb1"
          and sum(s1["Qxd3"]) > sum(s1["Qd2"]) and s1["Qxd3"][1] > s1["Qd2"][1],
          f"Option C alone (flat, parallax on): {ev[1]['type']} {ev[1].get('san')} {s1}, {ev[2]['type']} {ev[2].get('san')}")
    _, ev, _ = run("3d_column", None)
    check(ev[1]["type"] == "move" and ev[1]["san"] == "Qxd3" and ev[2].get("san") == "Rb1",
          f"Option A alone (3d_column, one-rank rules): {ev[1]['type']} {ev[1].get('san')}, {ev[2]['type']} "
          f"{ev[2].get('san')}")


FEN19 = "r2q1rk1/p4ppp/1p6/3p4/3b4/1B6/PP2QPPP/R4RK1 w - - 0 19"   # game_20261209_224348 before 19. Qd2
FEN_OO = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"


def test_takeback():
    print("23. take-backs (last move put back -> auto-undo, one ply per still period) and board_mismatch", flush=True)
    import contextlib
    import io
    from game_state_tracker import takeback_check
    sc = _rig_scene()
    clf = sc.clfs["3d_column"]
    rng = np.random.default_rng(23)
    render = lambda b: sc.rig.render(b, rng)                                   # noqa: E731

    def after(fen, *sans):
        b = chess.Board(fen)
        for s in sans:
            b.push_san(s)
        return b

    def tracker(fen):
        return GameStateTracker(clf, sc.proj, fen=fen, save_frames=False, parallax="auto")

    def feed(tr, frames, t0=0.0):
        with contextlib.redirect_stdout(io.StringIO()):
            return [tr.evaluate(fr, t0 + float(i)) for i, fr in enumerate(frames)]

    def kinds(evs):
        return [(e["type"], e.get("san")) for e in evs]

    def top_tr(ev):
        top = (ev.get("scores") or {}).get("top") or ev.get("top") or [{}]
        return top[0].get("transition", 0.0)

    # a. capture take-back: the black pawn reappears on d3, the queen goes back to d1
    tr = tracker(FEN12)
    evs = feed(tr, [sc.frames[0], sc.frames[1], render(chess.Board(FEN12)), render(sc.boards[1])])
    check(kinds(evs) == [("no_change", None), ("move", "Qxd3"), ("takeback", "Qxd3"), ("move", "Qxd3")]
          and evs[2]["fen"] == FEN12 and top_tr(evs[3]) > 0 and not any(e["type"] == "verify_manual" for e in evs),
          f"capture: {kinds(evs)}; after the take-back FEN == FEN12 (d3 pawn back): {evs[2]['fen'] == FEN12}; "
          f"take-back margin {evs[2].get('margin_vs_none')} / {evs[2].get('margin_vs_best')} nats, changed "
          f"{evs[2].get('changed_squares')}; replayed Qxd3 transition {top_tr(evs[3])}")

    # b + d. the live case (19. Qd2, queen back on e2), then one ply per still period, then Qd2 replayed
    b19, bq = chess.Board(FEN19), after(FEN19, "Qd2")
    tr = tracker(FEN19)
    evs = feed(tr, [render(b19), render(bq), render(b19)])
    e1 = evs[1]
    check(kinds(evs) == [("no_change", None), ("move", "Qd2"), ("takeback", "Qd2")] and tr.board.fen() == FEN19
          and "d1" not in e1.get("disagree_best", []),
          f"19. Qd2 then the queen back on e2: {kinds(evs)} -> FEN {tr.board.fen()} (white to move); d1 under the d2 "
          f"queen: overhang {e1.get('overhang_squares')}, not a disagreement")
    still = render(b19)                                 # the take-back position, board left untouched
    n0, ply0 = tr.n_eval, len(tr.board.move_stack)
    with contextlib.redirect_stdout(io.StringIO()):
        outs = [tr.observe(still, 10.0 + 0.5 * k) for k in range(int(2 * tr.reeval_s / 0.5) + 4)]
    check(all(o is None for o in outs) and tr.n_eval == n0 and len(tr.board.move_stack) == ply0,
          f"one ply per still period: {len(outs)} still frames over {0.5 * len(outs):.1f} s (> 2 x reeval_s "
          f"{tr.reeval_s}) -> {tr.n_eval - n0} further reads, move stack {ply0} -> {len(tr.board.move_stack)}")
    ev = feed(tr, [render(bq)], t0=30.0)[0]
    check(ev["type"] == "move" and ev["san"] == "Qd2" and top_tr(ev) > 0,
          f"Qd2 replayed: {ev['type']} {ev.get('san')} (transition {top_tr(ev)} vs the take-back frame)")

    # c. castling taken back (rank 1: e1, f1, g1, h1)
    boo = chess.Board(FEN_OO)
    tr = tracker(FEN_OO)
    evs = feed(tr, [render(boo), render(after(FEN_OO, "O-O")), render(boo)])
    check(kinds(evs) == [("no_change", None), ("move", "O-O"), ("takeback", "O-O")] and tr.board.fen() == FEN_OO
          and set(evs[2].get("changed_squares", [])) >= {"e1", "f1", "g1", "h1"},
          f"O-O: {kinds(evs)}; changed {evs[2].get('changed_squares')}; castling rights restored "
          f"({tr.board.fen().split()[2]})")

    # e. no false take-back: queen lifted (d2 and e2 empty); a hand over a1-c2 on the take-back frame
    tr = tracker(FEN19)
    feed(tr, [render(b19), render(bq)])
    fen_q = tr.board.fen()
    lifted = bq.copy()
    lifted.remove_piece_at(chess.D2)
    e_l = feed(tr, [render(lifted)], t0=5.0)[0]
    f = np.array([-0.7, 2.7, 2.7, -0.7], float)
    r = np.array([-1.5, -1.5, 2.6, 2.6], float)
    hand = render(b19)
    uv = sc.proj.board_to_pixel(f, r, np.zeros(4))
    cv2.fillPoly(hand, [np.round(uv).astype(np.int32)], (70, 90, 120))
    e_h, e_c = feed(tr, [hand, render(b19)], t0=6.0)
    check(e_l["type"] != "takeback" and e_h["type"] != "takeback" and e_c["type"] == "takeback" and e_c["san"] == "Qd2"
          and tr.board.fen() == FEN19,
          f"queen lifted: {e_l['type']} {e_l.get('squares') or ''}; hand over a1-c2: {e_h['type']}; FEN kept "
          f"{fen_q == e_h['fen']}; hand gone: {e_c['type']} {e_c.get('san')}")

    # f. board_mismatch: an out-of-turn h2-h3 after 19. Qd2 is reported, logged once, never the delta reference
    tr = tracker(FEN19)
    feed(tr, [render(b19), render(bq)])
    ref0, fen_q = tr.ref_L, tr.board.fen()
    bad = bq.copy()
    bad.remove_piece_at(chess.H2)
    bad.set_piece_at(chess.H3, chess.Piece(chess.PAWN, chess.WHITE))
    fb = render(bad)
    evs = feed(tr, [fb, fb, fb], t0=5.0)
    logged = [h for h in tr.history if h["event"] == "board_mismatch"]
    sq = evs[0].get("squares") or []
    check(all(e["type"] == "board_mismatch" for e in evs) and "h3" in sq and set(sq) <= {"h2", "h3"}
          and len(logged) == 1 and tr.ref_L is ref0 and tr.board.fen() == fen_q,
          f"out-of-turn h2-h3: {[e['type'] for e in evs]} squares {sq}; logged {len(logged)}x; reference kept "
          f"{tr.ref_L is ref0}; FEN kept {tr.board.fen() == fen_q}; status '{tr.status}'")
    n0 = tr.n_eval
    with contextlib.redirect_stdout(io.StringIO()):
        for k in range(16):
            tr.observe(fb, 20.0 + 0.5 * k)
    e_r = feed(tr, [render(bq)], t0=40.0)[0]
    check(tr.n_eval - n0 >= 3 and e_r["type"] == "no_change" and tr.ref_L is not ref0,
          f"board_mismatch is re-read every reeval_s ({tr.n_eval - n0 - 1} re-reads in 7.5 s still); h-pawn restored: "
          f"{e_r['type']}, new delta reference {tr.ref_L is not ref0}")

    # g. geometry-free (parallax=None) takeback_check on clean probability maps
    b = chess.Board()
    for s in ("e4", "e5", "Nf3"):
        b.push_san(s)
    p1, p2 = b.copy(), b.copy()
    p1.pop()
    p2.pop()
    p2.pop()
    tb1 = takeback_check(b, clean_probs(labels_from_board(p1)))
    tb0 = takeback_check(b, clean_probs(labels_from_board(b)))
    tb2 = takeback_check(b, clean_probs(labels_from_board(p2)))
    b.pop()
    tb2b = takeback_check(b, clean_probs(labels_from_board(p2)))
    empty = takeback_check(chess.Board(), clean_probs(labels_from_board(chess.Board())))
    check(tb1 and tb1["san"] == "Nf3" and tb0 is None and tb2 and tb2["san"] == "Nf3" and tb2b and tb2b["san"] == "e5"
          and empty is None,
          f"geometry-free: put-back Nf3 -> {tb1 and tb1['san']} ({tb1 and tb1['margin_vs_none']} nats); current "
          f"position -> {tb0}; both plies back -> {tb2 and tb2['san']} now, then {tb2b and tb2b['san']}; no move "
          f"stack -> {empty}")



# --------------------------------------------------------------------------- 24. camera-drift registration
def _warp(img, M):
    return cv2.warpAffine(img, np.float32(M), (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)


def _T(dx, dy):
    return [[1.0, 0.0, dx], [0.0, 1.0, dy]]


def test_registration():
    print("24. camera-drift registration (GridRegistration on the clear inner corners) + tracker / start-up use", flush=True)
    import contextlib
    import io
    from board_projector import GridRegistration, inner_corners_fr
    from game_state_tracker import free_corners, revalidate_h, ParallaxModel
    sc = _rig_scene()
    proj, b0, b1 = sc.proj, sc.boards[0], sc.boards[1]
    pm = ParallaxModel.from_projector(proj)
    ref = proj._board_to_px(inner_corners_fr()).astype(np.float32)
    # a. corner selection: every selected corner's cornerSubPix window shows only the printed grid (pixel truth: the
    #    noise-free render with pieces == the empty render there)
    rq = SynthRig(proj)
    mk = lambda b: rq.render(b, np.random.default_rng(0), noise=0.0).astype(np.int16)  # noqa: E731
    piece_px = np.abs(mk(b1) - mk(chess.Board(None))).max(2) > 8
    idx1, strict = free_corners(b1, pm), free_corners(b1, None)
    win = GridRegistration(proj).win + 1
    dirty = [int(k) for k in idx1 if piece_px[int(ref[k, 1]) - win:int(ref[k, 1]) + win + 1,
                                              int(ref[k, 0]) - win:int(ref[k, 0]) + win + 1].any()]
    occ = labels_from_board(b1) != 0
    from board_projector import corner_squares
    check(len(idx1) >= 20 and not dirty and all(not occ[q] for k in strict for q in corner_squares(k)),
          f"free_corners after 12. Qxd3: {len(idx1)} of 49 (height-aware shadows, 0.25-square margin), none with a "
          f"piece pixel inside its +-{win} px window; geometry-free fallback {len(strict)} (all 4 squares empty)")
    # b. accuracy on known drifts, after a deliberate arm move (rearm: the only way to step > 2.5 px in one read)
    idx0 = free_corners(b0, pm)
    for name, M in (("translation (+5, -1)", _T(5, -1)), ("translation (-3, +2)", _T(-3, 2)),
                    ("rotation 0.3 deg", cv2.getRotationMatrix2D((640.0, 360.0), 0.3, 1.0))):
        reg = GridRegistration(proj)
        reg.rearm()
        info = reg.estimate(cv2.cvtColor(_warp(sc.frames[0], M), cv2.COLOR_BGR2GRAY), idx0)
        err = float(np.linalg.norm(reg._apply(reg.M, ref) - reg._apply(np.float32(M), ref), axis=1).max())
        want = "affine" if "rotation" in name else "translation"
        tol = 0.6 if want == "affine" else 0.1
        check(info["ok"] and info["model"] == want and info["n"] >= 18 and err <= tol,
              f"{name} (rearm): {info['model']} on {info['n']}/{info['n_clear']} corners, rms {info['rms']} px, max "
              f"error over all 49 corners {err:.2f} px (<= {tol})")
    fresh = GridRegistration(proj)
    fi = fresh.estimate(cv2.cvtColor(_warp(sc.frames[0], _T(5, -1)), cv2.COLOR_BGR2GRAY), idx0)
    check(not fi["ok"] and fi.get("jump") and np.allclose(fresh.shift_px(), 0),
          f"fresh estimate (starts at (0, 0)) on the same +5 px frame: not applied ({fi['reason']})")
    # c. a hand over part of the board: rejected by consensus or held, never applied wrongly
    reg = GridRegistration(proj)
    reg.rearm()
    reg.estimate(cv2.cvtColor(_warp(sc.frames[0], _T(5, -1)), cv2.COLOR_BGR2GRAY), idx0)
    hand = _warp(sc.frames[0], _T(5, -1)).copy()
    poly = proj._board_to_px(np.array([[-0.5, 3.6], [3.4, 3.6], [3.4, 6.4], [-0.5, 6.4]])) + np.array([5.0, -1.0])
    cv2.fillPoly(hand, [poly.round().astype(np.int32)], (120, 150, 205), cv2.LINE_AA)
    hinfo = reg.estimate(cv2.cvtColor(hand, cv2.COLOR_BGR2GRAY), idx0)
    hs = reg.shift_px()
    check(np.allclose(hs, [5, -1], atol=0.3),
          f"hand over a4-d6: {'held: ' + str(hinfo['reason']) if not hinfo['ok'] else 'consensus on ' + str(hinfo['n']) + ' corners'}"
          f", estimate stays ({hs[0]:+.2f}, {hs[1]:+.2f})")
    # d. a jump > 2.5 px is never applied (a persistent false lock agrees with itself); persistent -> reported
    g8 = cv2.cvtColor(_warp(sc.frames[0], _T(8, -1)), cv2.COLOR_BGR2GRAY)
    j = [reg.estimate(g8, idx0) for _ in range(3)]
    hs = reg.shift_px()
    check(not any(x["ok"] for x in j) and all(x.get("jump") for x in j) and not j[1].get("jump_persistent")
          and j[2].get("jump_persistent") and np.allclose(hs, [5, -1], atol=0.3),
          f"jump +3 px: ignored on all 3 reads ({j[0]['reason']}), reported as persistent on the 3rd; estimate stays "
          f"({hs[0]:+.2f}, {hs[1]:+.2f})")
    # e. tracker: Qxd3 then Rb1 while the camera creeps 0.5 -> 5.5 px; control without registration
    def run(register):
        tr = GameStateTracker(sc.clfs["3d_column"], proj, fen=FEN12, save_frames=False, register=register)
        evs = []
        with contextlib.redirect_stdout(io.StringIO()):
            for i, (fr, d) in enumerate(zip((sc.frames[0],) + tuple(sc.frames),
                                            ((0.5, -0.2), (2.5, -0.6), (4.0, -1.0), (5.5, -1.5)))):
                evs.append(tr.evaluate(_warp(fr, _T(*d)), float(i)))
        return tr, evs
    tr, evs = run(True)
    rg = [e.get("registration") or {} for e in evs]
    check([e.get("san") for e in evs[2:]] == ["Qxd3", "Rb1"] and all(e["type"] != "occluded" for e in evs)
          and abs(rg[-1].get("dx", 0) - 5.5) < 0.2 and abs(rg[-1].get("dy", 0) + 1.5) < 0.2
          and all(r.get("ok") for r in rg) and any(h["event"] == "registration_drift" for h in tr.history),
          f"tracker, camera creeping 0.5 -> 5.5 px: {[(e['type'], e.get('san')) for e in evs]}; every read updated "
          f"(last dx {rg[-1].get('dx')}, dy {rg[-1].get('dy')}, {rg[-1].get('model')} on {rg[-1].get('n')}, ref "
          f"{rg[-1].get('ref')}); one drift note")
    _, evc = run(False)
    check(evc[-1]["type"] == "occluded",
          f"control (--no-register): {[(e['type'], e.get('san')) for e in evc]} -- {evc[-1].get('message', '')[:70]}")
    # f. drift beyond 15 px: one registration_lost event, the last good estimate is kept
    tr = GameStateTracker(sc.clfs["3d_column"], proj, fen=FEN12, save_frames=False)
    with contextlib.redirect_stdout(io.StringIO()):
        for i, dx in enumerate(np.arange(1.0, 19.0, 1.8)):
            tr.evaluate(_warp(sc.frames[0], _T(float(dx), 0.0)), float(i))
    lost = [h for h in tr.history if h["event"] == "registration_lost"]
    last = tr.reg.shift_px()
    check(len(lost) == 1 and tr.reg.lost and 13.0 <= last[0] <= 15.0,
          f"drift 1 -> 17.2 px in 1.8 px steps: {len(lost)} registration_lost event, estimate kept at "
          f"{last[0]:+.1f} px ({lost[0]['message'][:60] if lost else ''}...)")
    # g. start-up: joints 0.6 deg off the calibrated pose keep the refined H when registration confirms it; 2 deg -> FK
    out = {}
    for off in (0.6, 2.0):
        q = Q_CAP.copy()
        q[0] += off
        p2 = BoardProjector.from_dict(proj.to_dict(), q6=q, size=RT)
        with contextlib.redirect_stdout(io.StringIO()):
            before = p2.h_valid()
            kept, info = revalidate_h(p2, _warp(sc.frames[0], _T(4, -1)), b0)
            out[off] = (before, kept, p2.h_valid(), info)
    r6 = out[0.6][3].get("registration") or {}
    check(out[0.6][:3] == (False, True, True) and r6.get("n", 0) >= 8 and out[2.0][:3] == (False, False, False),
          f"start-up: shoulder_pan +0.6 deg -> refined H kept (registered on {r6.get('n')} corners, rms {r6.get('rms')}); "
          f"+2.0 deg -> FK ({out[2.0][3].get('reason')})")


# --------------------------------------------------------------------------- 25. low-contrast rank-1 same-rank moves
FEN10 = "r2q1rk1/p3nppp/2ppp3/3p1b2/3P4/2N1PN2/PPP2PPP/R2Q1RK1 w - - 0 10"   # game_20261210_141147 after 9... O-O


class LowLab(SynthRig):
    """White pieces almost the colour of the cream squares (dE ~ 10-15, a dull matte finish under diffuse light), with a
    slightly darker silhouette limb: the low-Lab case for rank-1 pieces on light squares."""
    WHITE = np.array([196, 214, 224], float)

    def render(self, board: chess.Board, rng, noise: float = 2.0) -> np.ndarray:
        img = self.base.copy()
        fc, rc, _ = self.cam
        S = self.p.S * 1000.0
        a = np.linspace(0, 2 * np.pi, 28, endpoint=False)
        pcs = sorted(((-np.hypot(chess.square_file(q) - fc, chess.square_rank(q) + 1 - rc), q, pc)
                      for q, pc in board.piece_map().items()), key=lambda x: x[0])
        for _, q, pc in pcs:
            f0, r0 = chess.square_file(q), chess.square_rank(q) + 1
            h = cvn.piece_geometry()[pc.symbol().upper()][0]
            col = self.WHITE if pc.color == chess.WHITE else self.BLACK
            for z in np.arange(0.0, h + 1e-6, 0.75):
                rho = float(piece_profile(pc.symbol(), z)) / S
                uv = self.p.board_to_pixel(f0 + rho * np.cos(a), r0 + rho * np.sin(a), np.full(len(a), z))
                pts = np.round(uv * 16).astype(np.int32)
                cv2.fillConvexPoly(img, pts, tuple(float(c) for c in np.clip(col * (0.92 + 0.10 * z / h), 0, 255)),
                                   lineType=cv2.LINE_AA, shift=4)
                if pc.color == chess.WHITE:
                    cv2.polylines(img, [pts], True, tuple(float(c) * 0.80 for c in col), 1, cv2.LINE_AA, shift=4)
        out = img.astype(np.float32) * rng.uniform(0.99, 1.01) + rng.normal(0, noise, img.shape)
        return np.clip(out, 0, 255).astype(np.uint8)


def test_rank1_same_rank():
    print("25. rank-1 same-rank moves (Qd1-c1, Rf1-e1, Kg1-h1) with low-contrast white pieces, with / without drift",
          flush=True)
    import contextlib
    import io
    proj = rig_projector()
    rig = LowLab(proj, seed=4)
    rng = np.random.default_rng(5)
    clf = SquareClassifier()
    with contextlib.redirect_stdout(io.StringIO()):
        clf.calibrate_empty([rig.render(chess.Board(None), rng) for _ in range(5)], proj, locked={},
                            source="low-Lab rig", feature_mode="3d_column")
        clf.calibrate_start([rig.render(chess.Board(), rng) for _ in range(6)], proj, strict=False)
    r = clf.classify(rig.render(chess.Board(), rng), proj)
    n_ok = int((r["probs"].argmax(1) == labels_from_board(chess.Board())).sum())
    wq = chess.parse_square("d1")
    from square_classifier import _lab
    pl = _lab(np.uint8([[rig.WHITE]]))[0, 0]
    cl = _lab(np.uint8([[SynthRig.CREAM]]))[0, 0]
    check(n_ok == 64, f"low-Lab start position {n_ok}/64 (white piece vs cream dE {np.linalg.norm(pl - cl):.1f}; "
                      f"Qd1 read {sqc_name(r['probs'].argmax(1)[wq])} p {r['probs'][wq].max():.2f})")
    b0 = chess.Board(FEN10)
    f0 = rig.render(b0, rng)
    for san in ("Qc1", "Re1", "Kh1"):
        b1 = b0.copy()
        b1.push_san(san)
        f1 = rig.render(b1, rng)
        res = {}
        for label, drift, register in (("still", (0, 0), True), ("drift +5,-1", (5, -1), True),
                                       ("drift, --no-register", (5, -1), False)):
            tr = GameStateTracker(clf, proj, fen=FEN10, save_frames=False, register=register)
            with contextlib.redirect_stdout(io.StringIO()):     # the camera creeps there (<= 2.5 px per read)
                for k, a in enumerate((1 / 3, 2 / 3)):
                    tr.evaluate(_warp(f0, _T(drift[0] * a, drift[1] * a)), -2.0 + k)
                e0 = tr.evaluate(_warp(f0, _T(*drift)), 0.0)
                e1 = tr.evaluate(_warp(f1, _T(*drift)), 1.0)
            res[label] = (e0["type"], e1["type"], e1.get("san"), e1.get("margin_vs_next"), e1.get("recovered"))
        ok = all(res[k][0] == "no_change" and res[k][1] == "move" and res[k][2] == san and (res[k][3] or 0) >= 3.0
                 for k in ("still", "drift +5,-1"))
        check(ok and res["drift, --no-register"][1] != "move",
              f"{san}: still -> {res['still'][1]} {res['still'][2]} (margin "
              f"{res['still'][3]}); drift + registration -> {res['drift +5,-1'][1]} {res['drift +5,-1'][2]} (margin "
              f"{res['drift +5,-1'][3]}); drift without registration -> {res['drift, --no-register'][1]}")


# --------------------------------------------------------------------------- 26. column edge veto
def _render_offset(rig: SynthRig, board: chess.Board, rng, offsets: dict, noise: float = 2.0) -> np.ndarray:
    """SynthRig.render with some pieces pushed off their square centre by (df, dr) squares."""
    img = rig.base.copy()
    fc, rc, _ = rig.cam
    S = rig.p.S * 1000.0
    a = np.linspace(0, 2 * np.pi, 28, endpoint=False)
    at = {q: (chess.square_file(q) + offsets.get(q, (0, 0))[0], chess.square_rank(q) + 1 + offsets.get(q, (0, 0))[1])
          for q in board.piece_map()}
    for q in sorted(board.piece_map(), key=lambda q: -np.hypot(at[q][0] - fc, at[q][1] - rc)):
        pc = board.piece_at(q)
        f0, r0 = at[q]
        h = cvn.piece_geometry()[pc.symbol().upper()][0]
        col = rig.WHITE if pc.color == chess.WHITE else rig.BLACK
        for z in np.arange(0.0, h + 1e-6, 0.75):
            rho = float(piece_profile(pc.symbol(), z)) / S
            uv = rig.p.board_to_pixel(f0 + rho * np.cos(a), r0 + rho * np.sin(a), np.full(len(a), z))
            cv2.fillConvexPoly(img, np.round(uv * 16).astype(np.int32),
                               tuple(float(c) for c in np.clip(col * (0.80 + 0.35 * z / h), 0, 255)),
                               lineType=cv2.LINE_AA, shift=4)
    out = img.astype(np.float32) * rng.uniform(0.99, 1.01) + rng.normal(0, noise, img.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def test_column_edge_veto():
    print("26. column edge veto: an off-centre piece keeps its base reading; empty / overhung columns stay gated",
          flush=True)
    import square_classifier as sqc
    sc = _rig_scene()
    clf = sc.clfs["3d_column"]
    a7 = chess.parse_square("a7")
    frame = _render_offset(sc.rig, chess.Board(), np.random.default_rng(3), {a7: (0.3, 0.0)})
    r = clf.classify(frame, sc.proj)
    ps = r["per_square"]["a7"]
    veto0 = sqc.COL_EDGE_VETO
    try:
        sqc.COL_EDGE_VETO = float("inf")                 # the same frame without the veto
        rn = clf.classify(frame, sc.proj)
    finally:
        sqc.COL_EDGE_VETO = veto0
    check(ps["column_vetoed"] and not ps["column_gate"] and ps["col_med"] < sqc.COL_GATE_FLOORS["col_med"]
          and ps["col_edge"] >= sqc.COL_EDGE_VETO and ps["state"] == "black" and rn["per_square"]["a7"]["state"] == "empty",
          f"a7 pawn 0.3 square off-centre: column clean (col_med {ps['col_med']}) but col_edge {ps['col_edge']} >= "
          f"{sqc.COL_EDGE_VETO} -> vetoed, reads {ps['state']} (without the veto: {rn['per_square']['a7']['state']})")
    r1 = clf.classify(sc.frames[1], sc.proj)
    d2 = r1["per_square"]["d2"]
    occ = r1["probs"].argmax(1)
    emax = float(np.nanmax(np.where(occ == 0, r1["col_edge"], np.nan)))
    check(d2["column_gate"] and not d2["column_vetoed"] and d2["state"] == "empty" and emax < 2.0
          and not r1["column_vetoed"].any(),
          f"after 12. Qxd3: d2 under the queen still column-gated (col_edge {d2['col_edge']}); max col_edge on empty "
          f"squares {emax:.2f}; nothing vetoed")
    rf = sc.clfs["flat"].classify(sc.frames[1], sc.proj)
    check(rf["col_edge"] is None and not rf["column_vetoed"].any() and "col_edge" not in rf["per_square"]["d2"],
          "flat baseline: no column, no col_edge, no veto (unchanged)")


# --------------------------------------------------------------------------- 27. torque is held unless asked
class _FakeFollowerBus:
    def __init__(self, log, kw_ok=True):
        self.log, self.kw_ok = log, kw_ok
        self.port_handler = SimpleNamespace(closePort=lambda: log.append("closePort"))

    def connect(self, handshake=True):
        self.log.append(f"connect(handshake={handshake})")

    def sync_read(self, what, **kw):
        self.log.append(f"sync_read({what})")
        return {j: float(i) for i, j in enumerate(common.JOINTS)}

    def disable_torque(self, *a, **kw):
        self.log.append("disable_torque")

    def disconnect(self, *a, **kw):
        if kw and not self.kw_ok:
            raise TypeError("disconnect() got an unexpected keyword argument 'disable_torque'")
        dt = kw.get("disable_torque", True)              # LeRobot's default: torque OFF
        self.log.append(f"disconnect(disable_torque={dt})")
        if dt:
            self.log.append("disable_torque")


def _fake_lerobot(log, kw_ok=True):
    mod = SimpleNamespace(SOFollowerRobotConfig=lambda **kw: SimpleNamespace(**kw),
                          SOFollower=lambda cfg: SimpleNamespace(bus=_FakeFollowerBus(log, kw_ok)))
    return mod


def test_torque_hold():
    print("27. torque held by default: read-only joint reads, --release-torque only on request, close_mover", flush=True)
    import os
    from game_state_tracker import close_mover
    bc = board_calibration
    key = "lerobot.robots.so_follower"
    saved = sys.modules.get(key)
    os.environ.setdefault("SO101_FOLLOWER_PORT", "/dev/null-fake")
    runs = {}
    try:
        for name, kw_ok, call in (("default", True, lambda: bc.read_follower_joints()),
                                  ("old bus (no keyword)", False, lambda: bc.read_follower_joints()),
                                  ("keep_torque=False", True, lambda: bc.read_follower_joints(keep_torque=False)),
                                  ("common_vision.get_joints", True, lambda: cvn.get_joints(False)[0]),
                                  ("release_follower_torque", True, lambda: bc.release_follower_torque())):
            log = []
            sys.modules[key] = _fake_lerobot(log, kw_ok)
            q = call()
            runs[name] = (log, q)
    finally:
        if saved is None:
            sys.modules.pop(key, None)
        else:
            sys.modules[key] = saved
    lg = {k: v[0] for k, v in runs.items()}
    check("disconnect(disable_torque=False)" in lg["default"] and "disable_torque" not in lg["default"]
          and np.allclose(runs["default"][1], np.arange(6)),
          f"read_follower_joints(): {lg['default']}")
    check("closePort" in lg["old bus (no keyword)"] and "disable_torque" not in lg["old bus (no keyword)"]
          and not any(s.startswith("disconnect") for s in lg["old bus (no keyword)"]),
          f"a bus without the keyword: the port is closed directly, never disconnect() (which disables torque): "
          f"{lg['old bus (no keyword)']}")
    check("disconnect(disable_torque=True)" in lg["keep_torque=False"],
          f"keep_torque=False (only behind --release-torque): {lg['keep_torque=False']}")
    check("disable_torque" not in lg["common_vision.get_joints"],
          f"common_vision.get_joints (square_classifier / tracker / board_projector): {lg['common_vision.get_joints']}")
    check(lg["release_follower_torque"].count("disable_torque") == 1
          and "disconnect(disable_torque=False)" in lg["release_follower_torque"],
          f"release_follower_torque(): {lg['release_follower_torque']}")

    class M:
        def __init__(self, at="watch_pose"):
            self.at, self.calls = at, []

        def move_to(self, target, start=None):
            self.calls.append(f"move_to({target})")
            self.at = target

        def close(self, release_torque=False):
            self.calls.append(f"close({release_torque})")

    asked = []
    out = {}
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        for name, args in (("clean", dict(clean=True)), ("clean at verify", dict(clean=True)),
                           ("interrupted + --release-torque", dict(clean=False, release_torque=True)),
                           ("clean + --release-torque", dict(clean=True, release_torque=True))):
            m = M("verify_pose" if "verify" in name else "watch_pose")
            res = close_mover(m, prompt=lambda s: asked.append(name), **args)
            out[name] = (res, m.calls)
    check(out["clean"] == ("held", ["close(False)"]) and out["clean at verify"] == ("held", ["move_to(watch_pose)",
          "close(False)"]) and out["interrupted + --release-torque"] == ("held", ["close(False)"])
          and out["clean + --release-torque"] == ("released", ["close(True)"]) and asked == ["clean + --release-torque"],
          f"close_mover: default HOLD {out['clean']}; at verify -> back to watch, hold; interrupted -> hold even with "
          f"--release-torque; clean + --release-torque -> Enter prompt, then {out['clean + --release-torque']}")


# --------------------------------------------------------------------------- 28. PoseMover.move_to_watch
def test_move_to_watch():
    print("28. PoseMover.move_to_watch from any resting pose (mock bus): smooth, bounded, droop, zero-write refusals",
          flush=True)
    import arm_motion as am
    W = np.array([3.0, -25.0, -20.0, 100.0, 100.0, 1.0])
    lim = {j: (-150.0, 150.0) for j in am.JOINTS[:5]}
    lim["gripper"] = (0.0, 100.0)
    cfg = {"max_speed_dps": 30.0, "settle_s": 0.0, "tol_deg": 1.0, "return_tol_deg": 1.0, "max_joint_delta_deg": 75.0}
    nosleep = dict(sleep=lambda s: None)
    sl, ef, wf = (am.JOINTS.index(j) for j in ("shoulder_lift", "elbow_flex", "wrist_flex"))
    rest = W + np.r_[0, 40.0, -40.0, 0, 0, 0] + np.r_[0, 0, 0, 0, 0, 7.0]
    bus = MockBus(rest)
    m = am.PoseMover({"watch_pose": W, "verify_pose": None}, cfg, bus=bus, limits=lim, **nosleep)
    err = m.move_to_watch()
    path = np.array(bus.writes)
    v = np.abs(np.diff(np.vstack([rest, path]), axis=0))[:, :5].max() / 0.02
    tail = path[-10:]
    check(err < 1e-9 and m.at == "watch_pose" and np.allclose(path[-1], np.r_[W[:5], rest[5]]) and len(path) >= 120
          and np.allclose(path[:, 5], rest[5]),
          f"rest pose 40 deg away (shoulder_lift / elbow_flex; > 3 deg start tolerance): reached watch_pose in "
          f"{len(path)} samples x 20 ms, gripper held at {rest[5]:.0f} %")
    check(v <= 30.0 * 1.01, f"peak joint speed {v:.1f} deg/s <= max_speed_dps 30")
    check(np.all(np.diff(tail[:, sl]) <= 1e-9) and np.all(np.diff(tail[:, wf]) <= 1e-9) and path[:, sl].max() > W[sl] + 4.9,
          "final approach from +5 deg on shoulder_lift / wrist_flex (backlash)")
    near = MockBus(W + np.r_[0, 1.0, 0, 0, 0, 0])
    am.PoseMover({"watch_pose": W}, cfg, bus=near, limits=lim, **nosleep).move_to_watch(steps=120, dt=0.02)
    check(len(near.writes) >= 120, f"1 deg away: still >= 120 samples ({len(near.writes)}): steps is a minimum")

    class Sag(MockBus):                                       # gravity: lands 2 deg below the goal on wrist_flex
        def write(self, q6):
            super().write(q6)
            self.q = self.q - np.r_[0, 0, 0, 2.0, 0, 0]

    e_plain = am.PoseMover({"watch_pose": W}, cfg, bus=Sag(rest), limits=lim, **nosleep).move_to_watch()
    sb = Sag(rest)
    md = am.PoseMover({"watch_pose": W}, dict(cfg, watch_droop_deg={"wrist_flex": 2.0}), bus=sb, limits=lim, **nosleep)
    e_droop = md.move_to_watch()
    check(abs(e_plain - 2.0) < 1e-6 and e_droop < 1e-6 and abs(sb.writes[-1][wf] - (W[wf] + 2.0)) < 1e-9
          and md.log[-1]["droop_deg"] == {"wrist_flex": 2.0},
          f"watch_droop_deg {{wrist_flex: 2}}: goal {sb.writes[-1][wf]:.1f} (pose {W[wf]:.0f}); settle error vs the "
          f"POSE {e_droop:.2f} deg (without droop {e_plain:.2f})")
    for name, q0, c2 in (("joint delta >= 75 deg", W + np.r_[0, 80.0, 0, 0, 0, 0], cfg),
                         ("live pose outside the calibrated range", W + np.r_[150.0, 0, 0, 0, 0, 0], cfg),
                         ("droop > 5 deg", rest, dict(cfg, watch_droop_deg={"wrist_flex": 9.0}))):
        b = MockBus(q0)
        try:
            am.PoseMover({"watch_pose": W}, c2, bus=b, limits=lim, **nosleep).move_to_watch()
            check(False, f"{name} accepted")
        except am.SafetyError as e:
            check(not b.writes, f"{name}: refused with zero writes ({e})")
    ib = MockBus(rest, interrupt_after=30)
    m3 = am.PoseMover({"watch_pose": W}, cfg, bus=ib, limits=lim, **nosleep)
    try:
        m3.move_to_watch()
        check(False, "Ctrl-C swallowed")
    except KeyboardInterrupt:
        check(np.allclose(ib.writes[-1], ib.writes[-2]) and len(ib.writes) == 31,
              "Ctrl-C mid-move: present pose commanded (hold), KeyboardInterrupt re-raised")
    b = MockBus(W)
    mv = am.PoseMover({"watch_pose": W, "verify_pose": None}, cfg, bus=b, limits=lim, **nosleep)
    try:
        mv.move_to("verify_pose", "watch_pose")
        check(False, "move to an unset verify_pose accepted")
    except am.SafetyError as e:
        check(not b.writes, f"verify_pose unset: watch moves allowed, Tier-2 move refused with zero writes ({e})")


# --------------------------------------------------------------------------- 29. drift estimator: consensus + clamp + zero ref
def _corner_table_subpix(reg, table):
    """A GridRegistration._subpix stand-in: each requested point (M . ref[k]) comes back as ref[k] + table[k] (k found
    by nearest reference corner), i.e. a controlled cornerSubPix outcome per corner."""
    def sub(g, pts, win):
        pts = np.asarray(pts, np.float32).reshape(-1, 2)
        k = np.linalg.norm(reg._apply(reg.M, reg.ref)[None] - pts[:, None], axis=2).argmin(1)
        return np.stack([reg.ref[i] + table.get(int(i), np.zeros(2, np.float32)) for i in k]).astype(np.float32)
    return sub


def test_drift_consensus_clamp():
    print("29. drift estimator: consensus (>= 18 corners and >= 60 %), <= 2.5 px per read, calibration zero reference",
          flush=True)
    import contextlib
    import io
    import tempfile
    from board_projector import GridRegistration, REGISTRATION, inner_corners_fr
    from game_state_tracker import free_corners, register_frame, ParallaxModel
    sc = _rig_scene()
    proj, rig = sc.proj, sc.rig
    rng = np.random.default_rng(29)
    start = chess.Board()
    fs = rig.render(start, rng)
    gs = cv2.cvtColor(fs, cv2.COLOR_BGR2GRAY)
    idx = np.array(sorted(free_corners(start, ParallaxModel.from_projector(proj))), int)
    check(len(idx) >= 26 and REGISTRATION["min_inliers"] == 18 and REGISTRATION["min_inlier_frac"] == 0.60
          and REGISTRATION["max_step_px"] == 2.5,
          f"start position: {len(idx)} clear corners; gate >= {REGISTRATION['min_inliers']} corners and >= "
          f"{REGISTRATION['min_inlier_frac']:.0%}, <= {REGISTRATION['max_step_px']} px per read")
    # a. the field false lock: 13 of 30 clear corners agree on dy -6.8 px (pieces pulling corners), the rest scatter
    sel = idx[:30]
    r2 = np.random.default_rng(7)
    perm = r2.permutation(30)
    lock, low, high = perm[:13], perm[13:22], perm[22:]
    disp = np.zeros((30, 2), np.float32)
    disp[lock] = np.float32([0.0, -6.8]) + r2.normal(0, 0.12, (13, 2))
    disp[low] = np.c_[r2.uniform(-4, 4, 9), r2.uniform(-14, -9.5, 9)]
    disp[high] = np.c_[r2.uniform(-4, 4, 8), r2.uniform(-3, 3, 8)]
    table = {int(k): d for k, d in zip(sel, disp)}
    reg = GridRegistration(proj)
    reg._subpix = _corner_table_subpix(reg, table)
    reads = [reg.estimate(gs, sel) for _ in range(3)]
    out = reg.stabilise(fs)
    r0 = reads[0]
    check(not any(r["ok"] for r in reads) and r0["n"] == 13 and r0["n_clear"] == 30 and "weak consensus" in r0["reason"]
          and abs(r0["candidate"][1] + 6.8) < 0.3 and np.allclose(reg.shift_px(), 0) and out is fs,
          f"13 of 30 clear corners locked on dy {r0['candidate'][1]:+.2f} px: rejected on 3 reads ({r0['reason'][:72]}...); "
          f"drift stays (0, 0), the frame is not warped")
    old = GridRegistration(proj, cfg={"min_inliers": 6, "min_inlier_frac": 0.0, "max_step_px": 99.0})
    old._subpix = _corner_table_subpix(old, table)
    ro = old.estimate(gs, sel)
    check(ro["ok"] and abs(ro["dy"] + 6.8) < 0.3,
          f"control: the same read with the old gate (>= 6 corners, no fraction, no step limit) applies dy "
          f"{ro['dy']:+.2f} px (h1 / h2 shifted off their squares)")
    spread = np.c_[r2.uniform(-4, 4, 12), r2.uniform(-3, 3, 12)].astype(np.float32)
    t18 = {int(k): (np.float32([0.0, -6.8]) if i < 18 else spread[i - 18]) for i, k in enumerate(sel)}
    reg = GridRegistration(proj)
    reg._subpix = _corner_table_subpix(reg, t18)
    r18 = reg.estimate(gs, sel)
    check(not r18["ok"] and r18.get("jump") and r18["n"] >= 18 and np.allclose(reg.shift_px(), 0),
          f"18 of 30 agreeing on dy -6.8 (passes consensus): ignored by the step clamp ({r18['reason']})")
    # b. a real whole-board jump (all corners agree) is never applied by a read: reported once, rearm() accepts it
    reg = GridRegistration(proj)
    base_r = reg.estimate(gs, idx)
    gj = cv2.cvtColor(_warp(fs, _T(0.0, -4.0)), cv2.COLOR_BGR2GRAY)
    jr = [reg.estimate(gj, idx) for _ in range(3)]
    stay = reg.shift_px()
    reg.rearm()
    ra = reg.estimate(gj, idx)
    check(base_r["ok"] and not any(r["ok"] for r in jr) and all(r.get("jump") and r["n"] >= 18 for r in jr)
          and jr[2].get("jump_persistent") and np.allclose(stay, 0, atol=0.1) and ra["ok"] and abs(ra["dy"] + 4.0) < 0.1,
          f"whole board 4 px off in one read ({jr[0]['n']}/{jr[0]['n_clear']} corners agree): ignored x3, persistent on "
          f"the 3rd, drift stays ({stay[0]:+.2f}, {stay[1]:+.2f}); after rearm() (deliberate move) dy {ra['dy']:+.2f}")
    shifts = {}
    for dy in (-4.0, -6.8):
        tr = GameStateTracker(sc.clfs["3d_column"], proj, save_frames=False)
        with contextlib.redirect_stdout(io.StringIO()):
            tr.evaluate(fs, 0.0)
            evj = [tr.evaluate(_warp(fs, _T(0.0, dy)), 1.0 + k) for k in range(4)]
        shifts[dy] = (tr.reg.shift_px(), [h for h in tr.history if h["event"] == "registration_jump"],
                      [e.get("registration") or {} for e in evj])
    s4, nj4, rg4 = shifts[-4.0]
    s68 = shifts[-6.8][0]
    check(len(nj4) == 1 and all(not r.get("ok") for r in rg4) and np.allclose(s4, 0, atol=0.1)
          and np.allclose(s68, 0, atol=0.1),
          f"tracker, board image 4 px off on 4 reads: never applied (drift ({s4[0]:+.2f}, {s4[1]:+.2f})), one "
          f"registration_jump note; 6.8 px off (beyond the {GridRegistration(proj).win} px cornerSubPix window, "
          f"the corners do not lock): never applied either (drift ({s68[0]:+.2f}, {s68[1]:+.2f}))")
    # c. gradual creep 0.5 -> 5.5 px from (0, 0): every read applied, tracked to <= 0.2 px (single-pass reads of a
    #    resampled render measure 0.05-0.13 px; the classifier tolerates ~1 px)
    for name, steps in (("0.5 px steps", np.arange(0.5, 5.51, 0.5)), ("2 px steps", [0.5, 2.5, 4.5, 5.5])):
        reg = GridRegistration(proj)
        errs, oks = [], []
        for dx in steps:
            M = _T(float(dx), -0.2 * float(dx))
            r = reg.estimate(cv2.cvtColor(_warp(fs, M), cv2.COLOR_BGR2GRAY), idx)
            oks.append(r["ok"])
            errs.append(float(np.linalg.norm(reg.shift_px() - np.array([dx, -0.2 * dx]))))
        check(all(oks) and max(errs) <= 0.2,
              f"creep 0.5 -> 5.5 px in {name}: {sum(oks)}/{len(oks)} reads applied, max error {max(errs):.3f} px "
              f"(final ({reg.shift_px()[0]:+.2f}, {reg.shift_px()[1]:+.2f}))")
    rb = reg.estimate(cv2.cvtColor(_warp(fs, _T(8.1, -1.1)), cv2.COLOR_BGR2GRAY), idx)
    check(not rb["ok"] and rb.get("jump") and abs(reg.shift_px()[0] - 5.5) < 0.1,
          f"... then +2.6 px in one read: ignored ({rb['reason']})")
    # d. zero reference: a projection 1.7 px off the printed corners (as the 4-corner click H of calib_20261210_153824)
    d = proj.to_dict()
    fy = float(proj.intr.K[1, 1])
    d["H"] = (np.array([[1, 0, 0], [0, 1, 1.7 / fy], [0, 0, 1]]) @ np.array(d["H"], float)).tolist()
    pb = BoardProjector.from_dict(d, size=RT, verbose=False)
    true_px = proj._board_to_px(inner_corners_fr())
    bias = np.median(pb._board_to_px(inner_corners_fr()) - true_px, 0)
    empty = [rig.render(chess.Board(None), rng) for _ in range(4)]
    startf = [rig.render(start, rng) for _ in range(4)]
    with tempfile.TemporaryDirectory() as td:
        for k, f in enumerate(empty):
            cv2.imwrite(str(Path(td) / f"empty_{k:02d}.png"), f)
        clf = SquareClassifier()
        with contextlib.redirect_stdout(io.StringIO()):
            clf.calibrate_empty(empty, pb, locked={}, source=td, feature_mode="3d_column")
            clf.calibrate_start(startf, pb, strict=False)
        ref = clf.registration_ref(RT)
        rd = np.linalg.norm(ref - true_px, axis=1)  # vs the analytic corners: the renderer's pixel convention (~0.3 px)
        rmed, rmax = float(np.median(rd)), float(rd.max())
        _, rc = register_frame(pb, empty[0], chess.Board(None), ref=ref)
        _, rp = register_frame(pb, empty[0], chess.Board(None))                # pb carries no reference: projection
        p_live = clf.projector(size=RT)
        _, rl = register_frame(p_live, rig.render(start, rng), start)
        st = clf.base["registration"].get("start") or []
        check(abs(bias[1] - 1.7) < 0.3 and clf.base["registration"]["n"] == 49 and rmax <= 1.0
              and rc["ok"] and abs(rc["dx"]) < 0.1 and abs(rc["dy"]) < 0.1 and rp["ok"] and abs(rp["dy"] + bias[1]) < 0.2
              and rl["ok"] and rl["ref"] == "calibration" and abs(rl["dx"]) < 0.1 and abs(rl["dy"]) < 0.1
              and len(st) == 4 and all(e["ok"] and abs(e["dx"]) < 0.1 and abs(e["dy"]) < 0.1 for e in st),
              f"projection off the printed corners by ({bias[0]:+.2f}, {bias[1]:+.2f}) px: --calibrate-empty measured "
              f"{clf.base['registration']['n']}/49 corners ({clf.base['registration']['method']}; median {rmed:.2f} / "
              f"max {rmax:.2f} px from the analytic corners); calibration frame vs that reference ({rc['dx']:+.2f}, {rc['dy']:+.2f}) [vs the projection: "
              f"({rp['dx']:+.2f}, {rp['dy']:+.2f}) of fake drift]; --test / tracker start ({rl['dx']:+.2f}, "
              f"{rl['dy']:+.2f}); 4 start frames logged at ~0")
        base2 = {k: v for k, v in clf.base.items() if k != "registration"}
        clf2 = SquareClassifier(base2, clf.arr)
        with contextlib.redirect_stdout(io.StringIO()) as note:
            ref2 = clf2.registration_ref(RT)
        check(ref2 is not None and float(np.abs(ref2 - ref).max()) < 0.05 and "no stored drift reference" in note.getvalue(),
              f"baseline without a stored reference: measured from its saved empty frames (max diff "
              f"{float(np.abs(ref2 - ref).max()) if ref2 is not None else float('nan'):.3f} px, in memory)")


# --------------------------------------------------------------------------- 30-35: vision-first setup, self-healing
def _look_at_H(eye_mm, target_mm, square_mm: float = 30.0, roll_deg: float = 0.0, with_T: bool = False):
    """(f, r, 1) -> normalised-camera homography of a pinhole at eye_mm (board frame of board_frame_xyz, mm) looking at
    target_mm and rolled roll_deg about its optical axis (with_T: also the exact T_cam_board, m)."""
    eye, tgt = np.asarray(eye_mm, float), np.asarray(target_mm, float)
    z = (tgt - eye) / np.linalg.norm(tgt - eye)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    a = np.radians(roll_deg)
    Rz = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    R = Rz @ np.column_stack([x, y, z]).T                     # board -> camera
    t = -R @ eye
    S = float(square_mm)
    H = np.column_stack([R[:, 0] * S, R[:, 1] * S, 0.5 * S * (R[:, 0] - R[:, 1]) + t])
    if not with_T:
        return H / H[2, 2]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t / 1000.0
    return H / H[2, 2], T


def _synth_projector(H) -> BoardProjector:
    p = rig_projector()
    p._set_H(H, "synthetic camera", {})
    return p


def test_lattice_new_angle():
    print("30. FK-independent 7x7 lattice: new camera angle, rolled 0/90/180/270, FK prior 54 px off and turned 3 deg",
          flush=True)
    from board_projector import detect_lattice, label_lattice, lattice_check, inner_corners_fr
    S = 30.0
    centre = np.array([4 * S, 4 * S, 0.0])
    yaw = np.radians(25.0)
    eye = centre + np.array([-150.0 * np.sin(yaw), 150.0 * np.cos(yaw), 340.0])   # beyond rank 8, 25 deg round
    fr = inner_corners_fr()
    rng = np.random.default_rng(30)
    for roll in (0, 90, 180, 270):
        p = _synth_projector(_look_at_H(eye, centre, S, roll))
        img = SynthRig(p, seed=30 + roll).render(chess.Board(None), rng)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        truth = p._board_to_px(fr)
        sq = float(np.median(np.linalg.norm(np.diff(truth.reshape(7, 7, 2), axis=1), axis=2)))
        a = np.radians(3.0)
        c0 = truth.mean(0)
        prior = (truth - c0) @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]).T + c0 + np.array([45.0, -30.0])
        off = float(np.median(np.linalg.norm(prior - truth, axis=1)))
        c = detect_lattice(g)
        good, m = lattice_check(c, p.intr) if c is not None else (False, {})
        lab = label_lattice(c, p.intr, g, prior_uv=prior, side="black", square_mm=S) if good else {"ok": False}
        d = np.linalg.norm(lab["px"] - truth, axis=1) if lab.get("ok") else np.full(49, np.inf)
        err, med = float(d.max()), float(np.median(d))
        info = lab.get("info", {})
        check(good and lab["ok"] and med <= 0.15 and err <= 0.5 and info.get("right_handed") == 4
              and info.get("chosen_by") == "fk_direction" and off > 0.4 * sq,
              f"roll {roll:3d} deg: 49 corners, straight / cross ratio {m.get('cross_ratio_med_dev')} / H rms "
              f"{m.get('homography_rms_px')} px; labels within {med:.3f} px (max {err:.3f}) of the truth (4 right-handed of 8 orderings, "
              f"by {info.get('chosen_by')}) with the FK prior {off:.0f} px off (> 0.4 square = {0.4 * sq:.0f} px: the "
              f"old FK match refused it)")
        if roll == 0:
            k180 = np.array([int(round((6 - k % 7) + 7 * (6 - k // 7))) for k in range(49)])
            no_prior = label_lattice(c, p.intr, g, prior_uv=None, side="black", square_mm=S)
            other = label_lattice(c, p.intr, g, prior_uv=None, side="white", square_mm=S)
            flipped = label_lattice(c, p.intr, g, prior_uv=prior, side="black", square_mm=S, flip=True)
            e_np = float(np.linalg.norm(no_prior["px"] - truth, axis=1).max())
            e_ot = float(np.linalg.norm(other["px"] - truth[k180], axis=1).max())
            e_fl = float(np.linalg.norm(flipped["px"] - truth[k180], axis=1).max())
            check(no_prior["info"]["chosen_by"] == "camera_side" and e_np <= 0.5 and e_ot <= 0.5 and e_fl <= 0.5,
                  f"no FK prior: the camera side decides (black: correct, {e_np:.3f} px; white: the half turn, "
                  f"{e_ot:.3f} px); flip=True (the wizard's R key) takes the half turn ({e_fl:.3f} px)")
            bad = c.copy()
            bad[24] += np.float64([0.3 * sq, 0.0])
            ok_bad, mb = lattice_check(bad, p.intr)
            check(not ok_bad and mb["why"],
                  f"one corner moved 0.3 square: refused ({mb['why'][:80]})")


def test_start_orientation():
    print("31. orientation from the starting pieces: 0 deg trains, 180 deg relabelled + retrained 64/64, 90 deg refused",
          flush=True)
    import contextlib
    import io
    from board_projector import inner_corners_fr
    from square_classifier import infer_start_orientation, orient_and_calibrate, CalibrationMismatch
    sc = _rig_scene()
    rig = sc.rig
    rng = np.random.default_rng(31)
    empty = [rig.render(chess.Board(None), rng) for _ in range(3)]
    start = [rig.render(chess.Board(), rng) for _ in range(4)]
    with contextlib.redirect_stdout(io.StringIO()):
        p0 = rig_projector()
        clf0 = SquareClassifier()
        clf0.calibrate_empty(empty, p0, locked={}, source="synthetic rig")
        o0 = infer_start_orientation(clf0, start, p0)
    check(o0["rotation"] == 0 and o0["white_on"] == "ranks 1-2",
          f"correct labels: rotation {o0['rotation']}, White on {o0['white_on']} ({o0['scores']})")
    p1 = rig_projector()
    p1.relabel(180)
    clf1 = SquareClassifier()
    with contextlib.redirect_stdout(io.StringIO()):
        clf1.calibrate_empty(empty, p1, locked={}, source="synthetic rig")
        o1 = infer_start_orientation(clf1, start, p1)
        oc = orient_and_calibrate(clf1, empty, start, p1)
    res = clf1.classify(start[-1], p1)
    acc = int(sum(s == CLASSES[y] for s, y in zip(res["states"], labels_from_board(chess.Board()))))
    dH = float(np.abs(p1._board_to_px(inner_corners_fr()) - p0._board_to_px(inner_corners_fr())).max())
    check(o1["rotation"] == 180 and oc["relabelled"] and dH < 1e-6 and acc == 64 and p1.orientation == p0.orientation
          and clf1.base["orientation_check"]["rotation_found"] == 180,
          f"labels a half turn off: inferred {o1['rotation']} deg -> relabelled back (corners {dH:.1e} px from the "
          f"truth), empty baseline recomputed, trained: {acc}/64")
    b90 = chess.Board(None)
    for s, pc in chess.Board().piece_map().items():
        b90.set_piece_at(chess.square(chess.square_rank(s), 7 - chess.square_file(s)), pc)
    side = [rig.render(b90, rng) for _ in range(3)]
    clf2 = SquareClassifier()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            clf2.calibrate_empty(empty, rig_projector(), locked={}, source="synthetic rig")
            orient_and_calibrate(clf2, empty, side, rig_projector())
        check(False, "pieces set up along the files were accepted")
    except CalibrationMismatch as e:
        check("DARK" in str(e) and "files" in str(e) and not clf2.trained,
              f"pieces along the files: refused, nothing trained ({str(e)[:110]}...)")


def test_pnp_session():
    print("32. 49-corner PnP: T_base_board within 0.3 deg / 2 mm, FK 'pnp' projector within 1 px, soft gate", flush=True)
    import tempfile
    import board_calibration as bc
    import chess_sim.config as Cfg
    from board_projector import (plane_from_H, T_base_cam, inner_corners_fr, detect_lattice, label_lattice,
                                 lattice_check)
    S = 30.0
    # a synthetic camera with an exactly known pose, placed like the real rig (over f 3.04, r 9.52, 330 mm up)
    eye = np.array([(3.04 + 0.5) * S, (9.52 - 0.5) * S, 330.0])
    H, T_cb = _look_at_H(eye, np.array([4 * S, 4 * S, 0.0]), S, with_T=True)
    proj = _synth_projector(H)
    handed = plane_from_H(H, S)[4]
    R_cw, t_cw = proj.cam_pose(Q_CAP)
    T_true = T_base_cam(R_cw, t_cw) @ T_cb
    z_true = float((T_true @ np.array([4 * S / 1000, 4 * S / 1000, 0.0, 1.0]))[2])
    rng = np.random.default_rng(32)
    img = SynthRig(proj, seed=32).render(chess.Board(None), rng)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    c = detect_lattice(g)
    good, _ = lattice_check(c, proj.intr)
    lab = label_lattice(c, proj.intr, g, prior_uv=proj._board_to_px(inner_corners_fr()), side="black", square_mm=S)
    scene = SimpleNamespace(cfg=Cfg.DEFAULT_CONFIG)
    s = bc.board_session_from_pnp(lab["px"], Q_CAP, proj.intr, S / 1000.0, z_true, scene, "black", R_cw, t_cw)
    T = np.asarray(s["T_base_board"], float)
    dR = np.degrees(np.arccos(np.clip((np.trace(T[:3, :3].T @ T_true[:3, :3]) - 1) / 2, -1, 1)))
    dt = float(np.linalg.norm(T[:3, 3] - T_true[:3, 3]) * 1000)
    check(handed and good and lab["ok"] and dR <= 0.3 and dt <= 2.0 and s["accepted"] and s["fk_model"] == "pnp"
          and s["pnp_rms_px"] < 0.5,
          f"PnP on the detected lattice: rms {s['pnp_rms_px']:.3f} px; T_base_board vs the rig truth {dR:.3f} deg, "
          f"{dt:.2f} mm (z {s['pnp_board_z_mm']:.1f} mm, tilt {s['tilt_deg']:.1f} deg)")
    pj = BoardProjector(q6=Q_CAP, size=RT, poses=bc.board_poses_doc(s), verbose=False)
    e2 = float(np.linalg.norm(pj.fk_board_to_px(inner_corners_fr()) - proj._board_to_px(inner_corners_fr()), axis=1).max())
    e3 = float(np.linalg.norm(pj.board_to_pixel(3.0, 3.0, 56.0) - proj.board_to_pixel(3.0, 3.0, 56.0)))
    check(pj.fk_model == "pnp" and not pj.h_valid() and e2 <= 1.0 and e3 <= 1.0,
          f"a projector from the session (FK only, no H): 49 corners within {e2:.2f} px, a 56 mm queen top within "
          f"{e3:.2f} px of the rig")
    noisy = lab["px"] + np.random.default_rng(5).normal(0, 5.0, lab["px"].shape)
    sn = bc.board_session_from_pnp(noisy, Q_CAP, proj.intr, S / 1000.0, z_true, scene, "black", R_cw, t_cw)
    sz = bc.board_session_from_pnp(lab["px"], Q_CAP, proj.intr, S / 1000.0, z_true + 0.040, scene, "black", R_cw, t_cw)
    wn, wz = " | ".join(sn["warnings"]), " | ".join(sz["warnings"])
    with tempfile.TemporaryDirectory() as td:
        out = bc.write_board_poses(bc.board_poses_doc(sn), Path(td) / "board_poses.json")
        back = json.loads(out.read_text())
        left = sorted(p.name for p in Path(td).iterdir())
    check(sn["accepted"] and "PnP reprojection rms" in wn and sz["accepted"] and "PnP puts the sheet at z" in wz
          and "legacy 2D fit" in wz and back["sessions"]["0"]["accepted"] is True
          and back["sessions"]["0"]["warnings"] == sn["warnings"] and left == ["board_poses.json"],
          f"soft gate: 5 px corner noise (rms {sn['pnp_rms_px']:.1f} px) and board_height 40 mm off both written "
          f"accepted with warnings, no --force ({wn[:60]}... | {wz[:60]}...); atomic write, no temp file left")


def test_idle_recheck_startup():
    print("33. idle re-check (a move below the motion wake) + read-0 start-up allowance (<= 4 px, >= 24 corners, >= 80 %)",
          flush=True)
    import contextlib
    import io
    import tempfile
    from board_projector import GridRegistration, REGISTRATION
    from game_state_tracker import free_corners, ParallaxModel
    sc = _rig_scene()
    clf, proj = sc.clfs["3d_column"], sc.proj
    rng = np.random.default_rng(33)
    b0 = chess.Board(FEN10)
    b1 = b0.copy()
    b1.push_san("Re1")
    f0, f1 = sc.rig.render(b0, rng), sc.rig.render(b1, rng)

    def run(idle, td):
        tr = GameStateTracker(clf, proj, fen=FEN10, save_frames=True, log_dir=Path(td), parallax="auto",
                              motion_thr=1e9, idle_recheck_s=idle)
        evs, files = [], []
        with contextlib.redirect_stdout(io.StringIO()):
            for k in range(32):
                ev = tr.observe(f0 if k < 6 else f1, 0.5 * k)
                if ev is not None:
                    evs.append((round(0.5 * k, 1), ev["type"], ev.get("san"), bool(ev.get("idle_recheck"))))
                if k in (11, 31):
                    files.append(sorted(p.name for p in Path(td).rglob("*") if p.is_file()))
        log = (Path(td) / "events.jsonl").read_text().splitlines() if (Path(td) / "events.jsonl").exists() else []
        return tr, evs, files, log

    with tempfile.TemporaryDirectory() as td0, tempfile.TemporaryDirectory() as td1:
        tr0, ev0, _, _ = run(0.0, td0)
        tr1, ev1, files, log = run(1.5, td1)
    mv = [e for e in ev1 if e[1] == "move"]
    check(tr0.board.fen() == FEN10 and not any(e[1] == "move" for e in ev0),
          f"--idle-recheck-sec 0: Rf1-e1 below the motion wake threshold is never read ({ev0})")
    check(len(mv) == 1 and mv[0][2] == "Re1" and mv[0][3] and tr1.board.fen() == b1.fen(),
          f"--idle-recheck-sec 1.5: exactly one move, read by the idle re-check ({ev1})")
    check(files[0] == files[1] and len(ev1) == 2 and tr1.n_idle >= 5 and len(log) == len([ln for ln in log]),
          f"10 s more of the still board: {tr1.n_idle} silent idle reads, no new event, no frame file "
          f"({len(files[1])} files, {len(log)} log lines unchanged)")
    # read-0 allowance
    fs = sc.rig.render(chess.Board(), rng)
    gs = cv2.cvtColor(fs, cv2.COLOR_BGR2GRAY)
    idx = np.array(sorted(free_corners(chess.Board(), ParallaxModel.from_projector(proj))), int)
    shift = np.float32([2.96, 0.0])
    jit = np.random.default_rng(3).normal(0, 0.05, (49, 2)).astype(np.float32)

    def table(sel, agree, d=shift):
        r = np.random.default_rng(4)
        return {int(k): (d + jit[k] if i < agree else np.float32(r.uniform(-6, 6, 2)) + np.float32([0, 9]))
                for i, k in enumerate(sel)}

    def first(sel, tab, warm=False):
        reg = GridRegistration(proj)
        if warm:
            reg._subpix = _corner_table_subpix(reg, {int(k): jit[k] for k in sel})
            reg.estimate(gs, sel)
        reg._subpix = _corner_table_subpix(reg, tab)
        return reg.estimate(gs, sel)

    n = len(idx)
    sel29 = idx[:29]
    ra = first(sel29, table(sel29, 29))
    rb = first(sel29, table(sel29, 29), warm=True)
    rc = first(idx[:23], table(idx[:23], 23))
    sel_f = idx[:min(n, 31)]
    rd = first(sel_f, table(sel_f, 24))
    re_ = first(sel29, table(sel29, 29, np.float32([4.5, 0.0])))
    check(REGISTRATION["startup_max_px"] == 4.0 and ra["ok"] and ra.get("startup") and abs(ra["dx"] - 2.96) < 0.1,
          f"read 0, 29/29 corners agree on +2.96 px (game_20261210_160625 start-up): applied (dx {ra['dx']:+.2f}, "
          f"start-up allowance)")
    check(not rb["ok"] and rb.get("jump") and not rc["ok"] and rc.get("jump") and not re_["ok"] and re_.get("jump")
          and (len(sel_f) < 31 or (not rd["ok"] and rd.get("jump"))),
          f"held: the same step on read 1 ({rb['reason'][:40]}), 23/23 corners ({rc['reason'][:40]}), "
          f"24/{len(sel_f)} = {24 / len(sel_f):.0%} ({rd['reason'][:40]}), 4.5 px ({re_['reason'][:40]})")

    def seq(sel, tabs):
        reg = GridRegistration(proj)
        out = []
        for tab in tabs:
            reg._subpix = _corner_table_subpix(reg, tab)
            out.append(reg.estimate(gs, sel))
        return out

    back = np.float32([0.1, -0.6])               # 160625: the +3 px start-up offset went away after read 44
    side = np.float32([0.0, 2.96])
    sa = seq(sel29, [table(sel29, 29), table(sel29, 29), table(sel29, 29, back)])
    sb = seq(sel29, [table(sel29, 29), table(sel29, 29, side)])
    s23 = idx[:23]
    sc_ = seq(s23, [table(s23, 23, np.float32([2.0, 0.0])), table(s23, 23, np.float32([4.0, 0.0])),
                    table(s23, 23, back)])
    check(sa[0]["ok"] and sa[1]["ok"] and sa[2]["ok"] and sa[2].get("toward_zero") and abs(sa[2]["dx"] - 0.1) < 0.1
          and not sb[1]["ok"] and sb[1].get("jump") and sc_[0]["ok"] and sc_[1]["ok"] and not sc_[2]["ok"]
          and sc_[2].get("jump"),
          f"back toward zero: +2.96 -> ({back[0]:+.1f}, {back[1]:+.1f}) px on 29/29 corners applied on read 2 "
          f"(dx {sa[2]['dx']:+.2f}); a sideways 4.2 px step held ({sb[1]['reason'][:30]}); +4 px -> back with 23 "
          f"corners held ({sc_[2]['reason'][:30]})")
    tr = GameStateTracker(clf, proj, fen=chess.STARTING_FEN, save_frames=False, parallax="auto")
    with contextlib.redirect_stdout(io.StringIO()):
        ev = tr.evaluate(_warp(fs, _T(3.0, 0.0)), 0.0)
    rg = ev.get("registration") or {}
    check(ev["type"] == "no_change" and rg.get("ok") and abs(rg.get("dx", 0) - 3.0) < 0.3,
          f"tracker, first read with the camera 3.0 px off: drift applied on read 0 (dx {rg.get('dx')}, "
          f"{rg.get('n')} corners), {ev['type']}")


def test_photometric_anchor():
    print("34. photometric anchor: slow light drift adapted (no lighting_changed), sudden drop still trips it, clean "
          "empty hint", flush=True)
    import contextlib
    import io
    sc = _rig_scene()
    clf, proj = sc.clfs["3d_column"], sc.proj
    rng = np.random.default_rng(34)
    b = chess.Board()
    raw = sc.rig.render(b, rng).astype(np.float32)

    def lit(s):
        return np.clip(raw * s + rng.normal(0, 2.0, raw.shape), 0, 255).astype(np.uint8)

    ramp = np.linspace(1.0, 0.55, 19)

    def run(adapt, gains):
        tr = GameStateTracker(clf, proj, fen=b.fen(), save_frames=False, parallax="auto", photo_adapt=adapt)
        with contextlib.redirect_stdout(io.StringIO()):
            evs = [tr.evaluate(lit(g), float(i)) for i, g in enumerate(gains)]
        return tr, evs

    tra, eva = run(True, ramp)
    trn, evn = run(False, ramp)
    ka, kn = [e["type"] for e in eva], [e["type"] for e in evn]
    first_n = next((float(ramp[i]) for i, k in enumerate(kn) if k == "lighting_changed"), None)
    check("lighting_changed" not in ka and all(k == "no_change" for k in ka) and tra.anchor[0] < 0.8
          and tra.board.fen() == b.fen(),
          f"adaptive: light ramp x1.0 -> x0.55 over 19 reads: {sorted(set(ka))}, anchor gain "
          f"{tra.anchor[0]:.3f} (event photometric {eva[-1]['photometric']})")
    check(first_n is not None and trn.anchor == (1.0, 0.0),
          f"--no-photo-adapt: lighting_changed from x{first_n} on (anchor fixed at {trn.anchor})")
    trs, evs = run(True, [1.0, 0.55])
    check([e["type"] for e in evs] == ["no_change", "lighting_changed"],
          f"adaptive, sudden x1.0 -> x0.55: {[e['type'] for e in evs]}")
    sq = chess.parse_square
    tq = GameStateTracker(clf, proj, fen=sc.boards[1].fen(), save_frames=False, parallax="auto")
    h = tq.clean_empty_hint()
    n_empty = int((labels_from_board(sc.boards[1]) == 0).sum())
    check(not h[sq("d2")] and h[sq("d4")] and h.sum() < n_empty and h.sum() >= 8,
          f"clean_empty_hint after 12. Qxd3: d2 (under the queen) left out, d4 kept; {int(h.sum())} of {n_empty} "
          f"empty squares fit the light")


class _RigCap(FakeCamCtl):
    """FakeCamCtl whose frames are SynthRig renders: brightness x exposure / 210 x light, optionally shifted;
    `switch` = (read number, board) swaps the position mid-capture."""

    def __init__(self, rig):
        super().__init__()
        self.rig, self.rng = rig, np.random.default_rng(35)
        self.board, self.light, self.shift, self.n, self.switch = chess.Board(None), 1.0, (0.0, 0.0), 0, None
        self._cache = {}

    def grab(self):
        return True

    def read(self):
        super().read()
        self.n += 1
        if self.switch is not None and self.n >= self.switch[0]:
            self.board, self.switch = self.switch[1], None
        key = self.board.board_fen()
        if key not in self._cache:
            self._cache[key] = self.rig.render(self.board, np.random.default_rng(len(self._cache)), noise=0.0)
        img = self._cache[key].astype(np.float32) * (self.ctl["exposure_time_absolute"] / 210.0) * self.light
        img = np.clip(img + self.rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)
        if self.shift != (0.0, 0.0):
            img = _warp(img, _T(*self.shift))
        return True, img


class _ScriptedUI:
    def __init__(self, answers=(), keys=()):
        self.answers, self.keys = list(answers), list(keys)
        self.said, self.asked, self.shown = [], [], 0

    def say(self, m):
        self.said.append(str(m))

    def ask(self, p):
        self.asked.append(p)
        a = self.answers.pop(0) if self.answers else "q"
        return a() if callable(a) else a

    def show(self, name, img):
        self.shown += 1

    def key(self, ms=30):
        return self.keys.pop(0) if self.keys else "q"

    def close(self):
        pass


class _MockArm:
    def __init__(self, q):
        self.q, self.log = np.asarray(q, float), []

    def read_joints(self):
        self.log.append("read")
        return self.q.copy()

    def lock_here(self):
        self.log.append("lock")
        return self.q.copy()

    def release(self):
        self.log.append("release")


def _load_setup_board():
    import importlib.util
    spec = importlib.util.spec_from_file_location("setup_board", ROOT / "custom" / "scripts" / "setup_board.py")
    if "setup_board" in sys.modules:
        return sys.modules["setup_board"]
    m = importlib.util.module_from_spec(spec)
    sys.modules["setup_board"] = m                    # dataclasses resolve their module through sys.modules
    try:
        spec.loader.exec_module(m)
    except BaseException:
        sys.modules.pop("setup_board", None)
        raise
    return m


def _sha(p: Path) -> str:
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).exists() else "missing"


def test_setup_board():
    print("35. setup_board.py (mock camera / arm / UI, temp config): abort writes nothing, full run 64/64, --reanchor",
          flush=True)
    import contextlib
    import copy
    import io
    import shutil
    import tempfile
    import yaml
    sb = _load_setup_board()
    real = [cvn.BASELINE_JSON, cvn.BASELINE_NPZ, cvn.BOARD_POSES_JSON, cvn.POSES_YAML, common.CONFIG / "camera.yaml"]
    sha_real = {p.name: _sha(p) for p in real}
    proj0 = rig_projector()
    rig = SynthRig(proj0, seed=35)
    cap = _RigCap(rig)
    tmp = Path(tempfile.mkdtemp(prefix="setup_board_test_"))
    try:
        poses = copy.deepcopy(POSES)
        poses["sessions"]["0"]["nominal_square_mm"] = 30.0
        (tmp / "board_poses.json").write_text(json.dumps(poses))
        shutil.copy2(cvn.POSES_YAML, tmp / "poses.yaml")
        shutil.copy2(common.CONFIG / "camera.yaml", tmp / "camera.yaml")
        paths = sb.SetupPaths(tmp / "empty_board_baseline.json", tmp / "board_poses.json", tmp / "poses.yaml",
                              tmp / "camera.yaml", tmp / "output")
        sha0 = {p: _sha(p) for p in (paths.board_poses, paths.poses_yaml, paths.camera_yaml)}
        cam_yaml0 = paths.camera_yaml.read_text().splitlines()
        arm = _MockArm(Q_CAP)

        def wizard(ui):
            return sb.SetupWizard(sb.CvCamera(cap, "/dev/fake-uvc"), arm, ui, paths, size=RT, intr=proj0.intr,
                                  sleep=lambda s: None, limit_check=lambda q: [])

        no_e2 = chess.Board()
        no_e2.remove_piece_at(chess.E2)

        def start_then_lose_e2():
            cap.board, cap.switch = chess.Board(), (cap.n + 7, no_e2)
            return ""

        def start():
            cap.board = chess.Board()
            return ""

        with contextlib.ExitStack() as st:
            for pt in _cam_patches(cap):
                st.enter_context(pt)
            buf = io.StringIO()
            # a. the self-test fails (a pawn taken away after training) and the user aborts: nothing written
            ui = _ScriptedUI(["", "", start_then_lose_e2, "q"], [None, "enter"])
            wa = wizard(ui)
            try:
                with contextlib.redirect_stdout(buf):
                    wa.run(keep_exposure=True)
                aborted = False
            except sb.SetupAbort:
                aborted = True
            st_line = next((m for m in ui.said if m.startswith("self-test")), "")
            check(aborted and not paths.baseline.exists() and not paths.baseline.with_suffix(".npz").exists()
                  and all(_sha(p) == h for p, h in sha0.items()) and (wa.run_dir / "selftest_1.jpg").exists()
                  and "e2" in st_line and not list(tmp.glob("*.tmp")),
                  f"self-test failed ({st_line[:60]}), Q: aborted, nothing written (baseline absent, board_poses / "
                  f"poses / camera.yaml byte-identical)")
            # b. full run: preview -> torque lock -> exposure sweep -> baseline -> 64/64 -> atomic writes
            cap.board, cap.switch = chess.Board(None), None
            arm.log.clear()
            ui = _ScriptedUI(["", "", start], [None, "enter"])
            wb = wizard(ui)
            with contextlib.redirect_stdout(buf):
                rep = wb.run()
            ex = rep["exposure"]
            e_best = ex["values"]["exposure_time_absolute"]
            check(arm.log.count("lock") == 1 and "release" not in arm.log and 62.0 <= ex["stats"]["light_L"] <= 68.0
                  and ex["stats"]["clip"] < 0.005 and rep["camera_controls"].get("verified") is True
                  and 50 < e_best < 210 and len(ex["trials"]) >= 4,
                  f"torque locked once at the preview (never released: {arm.log}); exposure sweep -> {e_best} (light L* "
                  f"{ex['stats']['light_L']}, clipped {ex['stats']['clip'] * 100:.2f} %, {len(ex['trials'])} trials), "
                  f"readback verified")
            cam_yaml1 = paths.camera_yaml.read_text().splitlines()
            vc = yaml.safe_load(paths.camera_yaml.read_text())["vision_controls"]
            changed = [(a, b) for a, b in zip(cam_yaml0, cam_yaml1) if a != b]
            comments0 = [ln for ln in cam_yaml0 if ln.strip().startswith("#")]
            comments1 = [ln for ln in cam_yaml1 if ln.strip().startswith("#")]
            check(vc["exposure_time_absolute"] == e_best and vc["mode"] == "fixed" and comments0 == comments1
                  and len(cam_yaml0) == len(cam_yaml1) and all("exposure_time_absolute" in a for a, _ in changed),
                  f"camera.yaml vision_controls updated in place: exposure {e_best}, {len(changed)} line(s) changed, "
                  f"{len(comments1)} comment lines kept")
            wp = yaml.safe_load(paths.poses_yaml.read_text())
            orig = yaml.safe_load((wb.run_dir / "backup" / "poses.yaml").read_text())
            check(np.allclose(wp["watch_pose"]["joints"], np.round(Q_CAP, 3)) and wp["motion"] == orig["motion"]
                  and wp.get("verify_pose") == orig.get("verify_pose"),
                  f"poses.yaml: watch_pose = the locked joints, motion / verify_pose kept")
            with contextlib.redirect_stdout(buf):
                clf = SquareClassifier.load(paths.baseline)
            s0 = json.loads(paths.board_poses.read_text())["sessions"]["0"]
            bk = sorted(p.name for p in (wb.run_dir / "backup").iterdir())
            check(clf.trained and clf.mode == "3d_column" and clf.base.get("registration", {}).get("n") == 49
                  and clf.base["projector"]["board_pose"].get("T_base_board") is not None
                  and s0["method"] == "lattice_7x7_pnp" and s0["accepted"] is True and rep["self_test"]["correct"] == 64
                  and bk == ["board_poses.json", "camera.yaml", "poses.yaml"] and not list(tmp.glob("*.tmp")),
                  f"baseline (3d_column, 49-corner reference, PnP board pose) + board_poses.json ({s0['method']}, PnP "
                  f"rms {s0['pnp_rms_px']} px) written atomically after self-test {rep['self_test']['correct']}/64; "
                  f"backups {bk}")
            # c. --reanchor: camera moved (+4, -2) px, light x0.9, joints +0.5 deg, pieces on the board
            ref_old = clf.registration_ref(RT)
            cap.board, cap.shift, cap.light = chess.Board(), (4.0, -2.0), 0.9
            arm.q = Q_CAP + np.array([0.5, 0, 0, 0, 0, 0])
            ui = _ScriptedUI([], [])
            wc = wizard(ui)
            with contextlib.redirect_stdout(buf):
                rr = wc.reanchor()
                clf2 = SquareClassifier.load(paths.baseline)
            ra = clf2.base["reanchor"]
            ref_new = clf2.registration_ref(RT)
            dref = np.median(ref_new - ref_old, 0)
            anc = clf2.base["photometric_anchor"]
            s1 = json.loads(paths.board_poses.read_text())["sessions"]["0"]
            wp = yaml.safe_load(paths.poses_yaml.read_text())
            check(abs(ra["dx"] - 4.0) < 0.3 and abs(ra["dy"] + 2.0) < 0.3 and np.allclose(dref, [4.0, -2.0], atol=0.3)
                  and 0.80 < anc[0] < 0.97 and s1["method"].startswith("reanchor_pnp") and s1["T_base_board"] != s0["T_base_board"]
                  and np.allclose(wp["watch_pose"]["joints"], np.round(arm.q, 3)) and rr["self_test"]["correct"] == 64,
                  f"re-anchored: image ({ra['dx']:+.2f}, {ra['dy']:+.2f}) px on {ra['n']} clear corners ({ra['model']}), "
                  f"reference moved {np.round(dref, 2).tolist()} px, anchor {anc}, board pose {s1['method']}, "
                  f"watch_pose updated (+0.5 deg), self-test 64/64")
            import game_state_tracker as gst
            proj2 = clf2.projector(q6=arm.q, size=RT)
            fr = _median_frames([cap.read()[1] for _ in range(3)])
            frm, reg = gst.register_frame(proj2, fr, chess.Board())
            res = clf2.classify(frm, proj2)
            acc = int(sum(s == CLASSES[y] for s, y in zip(res["states"], labels_from_board(chess.Board()))))
            check(proj2.h_valid() and abs(reg["dx"]) < 0.5 and abs(reg["dy"]) < 0.5 and acc == 64 and res["photometric_ok"],
                  f"the re-anchored baseline, reloaded: drift ({reg['dx']:+.2f}, {reg['dy']:+.2f}) px, {acc}/64, "
                  f"photometric {res['photometric_raw']} vs anchor {res['photometric_anchor']}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    check({p.name: _sha(p) for p in real} == sha_real,
          "custom/config (baseline json / npz, board_poses.json, poses.yaml, camera.yaml): sha256 unchanged")


def _median_frames(frames):
    return np.median(np.stack(frames), 0).astype(np.uint8)


def upstream_status() -> str:
    import subprocess
    return subprocess.run(["git", "-C", str(ROOT / "upstream" / "so101-chess"), "status", "--porcelain"],
                          capture_output=True, text=True).stdout


if __name__ == "__main__":
    up0 = upstream_status()
    test_projector_parity()
    test_resolution()
    p = test_refinement()
    test_classifier(p)
    test_tracker_decide()
    test_tracker_gate()
    test_floor_30mm()
    test_tier1()
    test_engine_prior()
    test_tier2()
    test_pose_mover()
    test_click_ui_acceptance()
    test_full_sensor_capture()
    test_overhang()
    test_patch_delta()
    test_camera_lock()
    test_settle_gate()
    test_photometric_fit()
    test_empty_gate_overlap()
    test_3d_geometry()
    test_option_a_column()
    test_option_c_tracker()
    test_takeback()
    test_registration()
    test_rank1_same_rank()
    test_column_edge_veto()
    test_torque_hold()
    test_move_to_watch()
    test_drift_consensus_clamp()
    test_lattice_new_angle()
    test_start_orientation()
    test_pnp_session()
    test_idle_recheck_startup()
    test_photometric_anchor()
    test_setup_board()
    print("6. upstream/so101-chess untouched", flush=True)
    check(upstream_status() == up0, f"git status unchanged ({upstream_status().strip() or 'clean'})")
    print("ALL PHASE 3 VISION TESTS PASSED")
