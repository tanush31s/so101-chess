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
    print("6. upstream/so101-chess untouched", flush=True)
    check(upstream_status() == up0, f"git status unchanged ({upstream_status().strip() or 'clean'})")
    print("ALL PHASE 3 VISION TESTS PASSED")
