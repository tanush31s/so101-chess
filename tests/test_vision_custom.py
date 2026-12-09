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
from square_classifier import SquareClassifier, labels_from_board, LIGHT  # noqa: E402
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
    tr = GameStateTracker(_QueueClassifier(p), proj, fen=fen)
    ev = tr.evaluate(frame, 0.0)
    check(ev["type"] == "move" and ev["san"] == "Nf3" and ev.get("recovered") == "tier1" and tr.board.fen() == nb.fen(),
          f"tracker: MOVE {ev.get('san')} [{ev.get('recovered')}], FEN advanced")
    # the reported live failure: g1 read as confidently as f3 -> decide's no-move ties Nf3 -> plain no_change
    pt = clean_probs(labels_from_board(nb), 0.98)                # every square as confident as f3 ...
    set_sq(pt, "g1", 0.01, 0.98, 0.01)                           # ... including the overhung g1
    d = decide(b, pt)
    tr = GameStateTracker(_QueueClassifier(pt), proj, fen=fen)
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
    tr = GameStateTracker(_SeqClassifier([clean_b, tie]), proj, fen=fen)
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
    tr2 = GameStateTracker(_SeqClassifier([tie]), proj, fen=fen)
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
    print("6. upstream/so101-chess untouched", flush=True)
    check(upstream_status() == up0, f"git status unchanged ({upstream_status().strip() or 'clean'})")
    print("ALL PHASE 3 VISION TESTS PASSED")
