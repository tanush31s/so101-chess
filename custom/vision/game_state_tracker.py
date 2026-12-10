"""Phase 3 / Deliverable 3 -- infer human moves from the wrist camera and keep the live FEN. NO serial motion.

Pipeline per frame:
  1. stability gate (cf. upstream play/human_move_watch.py): mean |grey(t) - grey(t-1)| over the board mask; the board
     must be still for >= stable_s before it is read (a moving hand = motion; a resting hand = many squares that no
     legal move explains -> 'occluded').
  1b. settle gate: after an 'occluded' (hand resting over the board) or 'lighting_changed' read the board is SETTLING:
     every still frame is probed (classify + decide + Tier 1, no Tier 2, nothing logged) and only after >= settle_frames
     consecutive clean probes spanning >= settle_s (camera.yaml vision:, default 0.8 s) is the board read normally, so
     a transitional frame can neither be accepted as a move nor trigger verify_manual / Tier 2. 'settling' and
     'settled' are logged once each; one 'settle_timeout' reminder if the board stays dirty for > settle_warn_s.
  2. SquareClassifier -> p(empty / white / black) for all 64 squares.
  3. Likelihood over the LEGAL moves (replaces upstream board_reader.infer_move's exact match, which one misread square
     defeats): score(m) = sum_sq log p(obs_sq = expected_sq after m), plus a 'no move' candidate. Captures, en passant
     (3 squares) and castling (4 squares) need no special cases. Promotions differ only in piece type (invisible to
     the colour classifier): the configured promotion piece (default queen; P key / --promotion) is used.
  4. Accept when best beats the runner-up and 'no move' by >= margin nats, every square the move changes is read with
     p >= min_conf, and at most max_disagree other squares disagree; else 'ambiguous' / 'unexplained' / 'occluded'
     events (the FEN is kept).

  5. Tier 1 (recover): on ambiguous / unexplained / occluded, or 1-2 low-confidence squares on a no-change read, score
     ALL legal moves, mask the likelihood to squares some legal move changes (others = suspect_squares, <= 2), softmax
     posterior (+ optional --engine-prior Stockfish tie-break, <= 1.5 nats); accept only P >= 0.97 and >= 3 nats.
     A new piece read with p >= 0.85 on an empty square rules out 'no move' (also routes a 'no_change' read here);
     a vacated square still reading the colour of the piece in front of it is perspective overhang (g2 pawn over
     g1 after Nf3: the camera looks from rank 8 toward rank 1). If that leaves several moves (g1 / d1 / f2 all still
     read W >= 0.85), the per-square patch delta against the frame of the last ACCEPTED board picks the one whose
     from-square visibly changed; none / several changed -> needs_verify.
  5b. Height-aware parallax (Option C, default; --no-parallax = the one-rank rules of step 5): ParallaxModel puts
     every piece's frustum (board.yaml piece_heights_mm) into the camera geometry (BoardProjector.camera_in_board) and
     gives each candidate board its expected readings -- an empty square under a tall piece may read that piece's
     colour (12. Qxd3: the 56 mm queen on d3 covers d2, so a W reading on d2 is explained by Qxd3, not an arrival for
     Qd2). decide() and Tier 1 score every candidate with them, plus the transition score from the frame-to-frame
     base-footprint delta vs the last accepted frame: the squares a candidate changes (occupant, colour, overhang) must
     have changed, the others not (soft, +-3 nats per square), so Qxd3 (d1, d2, d3 changed) beats Qd2 (d3 changed
     although Qd2 leaves it untouched).
  6. Tier 2 (needs_verify, once per stable board state): without --allow-motion -> 'verify_manual' (check the
     disputed squares). With --allow-motion + typed MOVE: arm_motion.PoseMover watch_pose -> verify_pose (its own
     baseline / homography: square_classifier.py --pose verify_pose) -> watch_pose; per disputed square keep the
     higher-confidence view; accepted only if the fused reading resolves to a legal outcome, else 'unresolved'.

CLI (the arm sits at the watch pose with torque on; joints are read once, read-only, unless --no-serial):
  python custom/vision/game_state_tracker.py [--fen FEN] [--promotion q] [--no-serial] [--engine-prior] [--allow-motion]
      keys: Q quit, U undo last move, P cycle promotion piece, R re-read the board now
  python custom/vision/game_state_tracker.py --replay custom/vision/output/game_<ts>     (offline, saved frames)
Outputs: custom/vision/output/game_<ts>/ events.jsonl, eval_NNN.jpg overlays, frame_NNN.png (+ frames.jsonl for replay)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import chess
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_vision as cvn  # noqa: E402
from common_vision import common  # noqa: E402
from square_classifier import (SquareClassifier, labels_from_board, draw_states, patch_delta, photometric_match,  # noqa: E402
                               CLASSES)

DIRTY = ("occluded", "lighting_changed")    # reads that put the tracker into the settle gate
_OWN_ENGINE = object()                        # tier1(): use the tracker's own engine prior
PROMO = {"q": chess.QUEEN, "r": chess.ROOK, "b": chess.BISHOP, "n": chess.KNIGHT}
AR = np.arange(64)


# --------------------------------------------------------------------------- Option C: height-aware parallax
PARALLAX = {"cov_lo": 0.05, "cov_hi": 0.35, "core_inset": 0.18, "n_circle": 24}
TRANSITION = {"delta_min_L": 6.0, "delta_ratio": 2.0, "cap": 3.0, "weight": 1.0}


class ParallaxModel:
    """Where each piece's body hides the board, from the camera centre and the measured piece heights (Option C).

    A piece standing on square q is modelled as a frustum (base radius, top radius, height: board.yaml piece_heights_mm /
    common_vision.piece_geometry). Its camera shadow on the sheet -- the central projection from the camera centre onto
    z = 0 of its base and top circles, convex hull -- is the board area whose pixels show the piece instead of the
    sheet. coverage(q, piece)[s] = fraction of square s's core (the classifier's 0.18-inset core, the same board area the
    base features are measured on) inside that shadow. A 56 mm queen on d3 covers ~90 % of d2's core and none of d1's;
    a 29 mm pawn covers little beyond its own square.

    expected(board) -> W (64, 3): which readings each square may show for that board. Occupied: its colour. Empty: 'empty'
    (weight 1) plus the colour of every piece overhanging it, weighted by its coverage (0 below cov_lo, 1 above cov_hi).
    A candidate's score is sum_s log(sum_k p[s, k] W[s, k]): 'empty or the overhanging colour' costs nothing."""

    def __init__(self, camera_frh, square_mm: float = 30.0, pieces: dict | None = None, **kw):
        self.fc, self.rc, self.hc = (float(v) for v in camera_frh)
        if self.hc <= 70.0:
            raise ValueError(f"camera {self.hc:.0f} mm above the sheet: too low for the parallax model")
        self.S = float(square_mm)
        self.pieces = pieces or cvn.piece_geometry()
        self.cfg = {**PARALLAX, **kw}
        self._cov: dict = {}

    @classmethod
    def from_projector(cls, projector, **kw) -> "ParallaxModel":
        return cls(projector.camera_in_board(), float(projector.S) * 1000.0, **kw)

    def describe(self) -> dict:
        return {"camera_f": round(self.fc, 2), "camera_r": round(self.rc, 2), "camera_height_mm": round(self.hc, 1),
                "square_mm": self.S, "pieces": {k: list(v) for k, v in self.pieces.items()}}

    def floor_point(self, f, r, z_mm):
        """Board (f, r) where the camera ray through (f, r, z_mm) meets the sheet."""
        t = self.hc / (self.hc - np.asarray(z_mm, float))
        return self.fc + (np.asarray(f, float) - self.fc) * t, self.rc + (np.asarray(r, float) - self.rc) * t

    def shadow(self, sq: int, piece: str) -> np.ndarray:
        """Convex polygon (N, 2) in board (f, r): the sheet area the piece on sq hides from the camera."""
        h, rb, rt = self.pieces[piece.upper()]
        f0, r0 = chess.square_file(sq), chess.square_rank(sq) + 1
        a = np.linspace(0, 2 * np.pi, self.cfg["n_circle"], endpoint=False)
        cs, sn = np.cos(a), np.sin(a)
        base = np.column_stack([f0 + rb / self.S * cs, r0 + rb / self.S * sn])
        tf, tr = self.floor_point(f0 + rt / self.S * cs, r0 + rt / self.S * sn, h)
        pts = np.concatenate([base, np.column_stack([tf, tr])]).astype(np.float32)
        return cv2.convexHull(pts).reshape(-1, 2)

    def coverage(self, sq: int, piece: str) -> np.ndarray:
        """(64,) fraction of each OTHER square's core hidden by the piece on sq (0 for sq itself)."""
        key = (int(sq), piece.upper())
        if key not in self._cov:
            poly = self.shadow(sq, piece)
            lo, hi = poly.min(0), poly.max(0)
            hw = 0.5 - self.cfg["core_inset"]
            out = np.zeros(64)
            k = 1000.0                                          # integer-friendly scale for cv2's polygon clipper
            P = (poly * k).astype(np.float32)
            for s in range(64):
                if s == sq:
                    continue
                f, r = chess.square_file(s), chess.square_rank(s) + 1
                if f + hw < lo[0] or f - hw > hi[0] or r + hw < lo[1] or r - hw > hi[1]:
                    continue
                Q = (np.array([[f - hw, r - hw], [f + hw, r - hw], [f + hw, r + hw], [f - hw, r + hw]]) * k)
                area, _ = cv2.intersectConvexConvex(P, Q.astype(np.float32))
                out[s] = float(area) / (2 * hw * k) ** 2
            self._cov[key] = out
        return self._cov[key]

    def expected(self, board: chess.Board) -> np.ndarray:
        """W (64, 3): allowed readings per square for this board (see the class docstring)."""
        lo, hi = self.cfg["cov_lo"], self.cfg["cov_hi"]
        W = np.zeros((64, 3))
        over = np.zeros((64, 3))
        for sq, pc in board.piece_map().items():
            c = 1 if pc.color == chess.WHITE else 2
            W[sq, c] = 1.0
            over[:, c] = np.maximum(over[:, c], np.clip((self.coverage(sq, pc.symbol()) - lo) / (hi - lo), 0, 1))
        empty = W.sum(1) == 0
        W[empty, 0] = 1.0
        W[empty, 1:] = over[empty, 1:]
        return W


def _allowed_logp(p: np.ndarray, W: np.ndarray) -> np.ndarray:
    """(64,) log of the probability mass the reading puts on the readings W allows."""
    return np.log(np.clip((p * W).sum(1), 1e-4, 1.0))


def _delta_llr(delta, W0, Ws, c=TRANSITION):
    """Per-square log-likelihood ratio 'the square changed' vs 'unchanged' from the frame-to-frame base-footprint delta
    (patch_delta vs the frame of the last ACCEPTED board). Noise floor = median delta of the squares no candidate
    touches; thr = max(delta_min_L, delta_ratio x floor); llr = (delta - thr/2) / (thr/4), clipped to +-cap.
    NaN delta (an outlier square in the reference frame) = no evidence: llr 0. -> (llr (64,), thr, floor)"""
    delta = np.asarray(delta, float)
    known = np.isfinite(delta)
    touched = np.zeros(64, bool)
    for W in Ws:
        touched |= np.abs(W - W0).sum(1) > 0.25
    quiet = ~touched & known
    floor = (float(np.median(delta[quiet])) if quiet.any() else float(np.median(delta[known])) if known.any() else 0.0)
    thr = max(c["delta_min_L"], c["delta_ratio"] * floor)
    llr = np.clip((np.where(known, delta, 0.0) - thr / 2) / (thr / 4), -c["cap"], c["cap"])
    return np.where(known, llr, 0.0), thr, floor


def _transition(W0, W, llr, c=TRANSITION) -> float:
    """Transition score of one candidate board: sum of llr over the squares whose expected appearance it changes
    (occupant, colour, or overhang), each weighted by how much it changes (<= 1). 'No move' scores 0."""
    w = np.minimum(1.0, np.abs(W - W0).sum(1))
    return float(c["weight"] * (w * llr).sum())


def _candidates_px(board: chess.Board, parallax: ParallaxModel, promotion: str):
    """[(move, labels, W)] for every legal move (one per promotion square pair)."""
    out = []
    for mv in board.legal_moves:
        if mv.promotion and mv.promotion != PROMO[promotion]:
            continue
        b = board.copy(stack=False)
        b.push(mv)
        out.append((mv, labels_from_board(b), parallax.expected(b)))
    return out


# --------------------------------------------------------------------------- pure inference
def score_candidates(board: chess.Board, logp: np.ndarray, promotion: str = "q"):
    """-> (none_score, none_labels, [(score, move, labels)] best first). One candidate per promotion square pair."""
    none_lab = labels_from_board(board)
    s_none = float(logp[AR, none_lab].sum())
    cands = []
    for mv in board.legal_moves:
        if mv.promotion and mv.promotion != PROMO[promotion]:
            continue
        b = board.copy(stack=False)
        b.push(mv)
        lab = labels_from_board(b)
        cands.append((float(logp[AR, lab].sum()), mv, lab))
    cands.sort(key=lambda c: -c[0])
    return s_none, none_lab, cands


def decide(board: chess.Board, probs: np.ndarray, promotion: str = "q", margin: float = 2.0,
           min_conf: float = 0.6, max_disagree: int = 4, outlier=None, parallax: ParallaxModel | None = None,
           delta=None) -> dict:
    """Pure decision from a (64, 3) probability map. Returns an event dict (type: move / no_change / ambiguous /
    unexplained / occluded). parallax (ParallaxModel): every candidate board is scored with its height-aware expected
    readings (an empty square under a tall piece may read that piece's colour), and with delta ((64,) patch_delta vs the
    last accepted frame) also with the transition score (the squares it changes must have changed). Without parallax:
    the geometry-free exact-label likelihood (delta unused)."""
    if parallax is not None:
        return _decide_px(board, probs, promotion, margin, min_conf, max_disagree, outlier, parallax, delta)
    p = np.clip(np.asarray(probs, float), 1e-4, 1.0)
    logp = np.log(p / p.sum(1, keepdims=True))
    obs = p.argmax(1)
    s_none, none_lab, cands = score_candidates(board, logp, promotion)
    if not cands:
        return {"type": "game_over", "result": board.result()}
    best_s, best_mv, best_lab = cands[0]
    second_s = cands[1][0] if len(cands) > 1 else -np.inf
    changed = np.where(best_lab != none_lab)[0]
    dis_best = [chess.square_name(i) for i in np.where(obs != best_lab)[0]]
    dis_none = [chess.square_name(i) for i in np.where(obs != none_lab)[0]]
    n_out = int(np.sum(outlier)) if outlier is not None else 0
    top = [{"uci": m.uci(), "san": board.san(m), "score": round(s - s_none, 2)} for s, m, _ in cands[:3]]
    ev = {"scores": {"none": 0.0, "top": top}, "disagree_none": dis_none}
    if s_none >= best_s:
        if len(dis_none) > max_disagree or n_out > max_disagree:
            return dict(ev, type="occluded", message=f"{len(dis_none)} squares differ but no legal move explains them "
                                                       f"(hand over the board, or pieces knocked?)")
        return dict(ev, type="no_change")
    weak = [chess.square_name(i) for i in changed if p[i, best_lab[i]] < min_conf]
    base = dict(ev, uci=best_mv.uci(), san=board.san(best_mv), changed_squares=[chess.square_name(i) for i in changed],
                disagree_best=dis_best, margin_vs_next=round(best_s - second_s, 2), margin_vs_none=round(best_s - s_none, 2))
    if len(dis_best) > max_disagree or n_out > max_disagree:
        return dict(base, type="occluded" if n_out > max_disagree else "unexplained",
                    message=f"best legal move {base['san']} still leaves {len(dis_best)} squares unexplained")
    if best_s - second_s < margin or best_s - s_none < margin or weak:
        why = (f"weak squares {weak}" if weak else
               f"runner-up {top[1]['san'] if len(top) > 1 else '-'} within {best_s - second_s:.1f} nats"
               if best_s - second_s < margin else f"only {best_s - s_none:.1f} nats over no move")
        return dict(base, type="ambiguous", message=why)
    return dict(base, type="move", promotion=chess.piece_symbol(best_mv.promotion) if best_mv.promotion else None)


def _decide_px(board, probs, promotion, margin, min_conf, max_disagree, outlier, parallax, delta) -> dict:
    """decide() with the height-aware expected readings (+ transition score when delta is given)."""
    p = np.clip(np.asarray(probs, float), 1e-4, 1.0)
    p = p / p.sum(1, keepdims=True)
    obs = p.argmax(1)
    none_lab, W0 = labels_from_board(board), parallax.expected(board)
    cands = _candidates_px(board, parallax, promotion)
    if not cands:
        return {"type": "game_over", "result": board.result()}
    llr = _delta_llr(delta, W0, [W for _, _, W in cands])[0] if delta is not None else None
    s_none = float(_allowed_logp(p, W0).sum())
    scored = []
    for mv, lab, W in cands:
        tr = _transition(W0, W, llr) if llr is not None else 0.0
        scored.append((float(_allowed_logp(p, W).sum()) + tr, tr, mv, lab, W))
    scored.sort(key=lambda c: -c[0])
    best_s, best_tr, best_mv, best_lab, best_W = scored[0]
    second_s = scored[1][0] if len(scored) > 1 else -np.inf
    changed = np.where(best_lab != none_lab)[0]
    dis_best = [chess.square_name(i) for i in np.where(best_W[AR, obs] < 0.5)[0]]
    dis_none = [chess.square_name(i) for i in np.where(W0[AR, obs] < 0.5)[0]]
    n_out = int(np.sum(outlier)) if outlier is not None else 0
    top = [{"uci": m.uci(), "san": board.san(m), "score": round(s - s_none, 2), "transition": round(t, 2)}
           for s, t, m, _, _ in scored[:3]]
    ev = {"scores": {"none": 0.0, "top": top}, "disagree_none": dis_none, "parallax": True}
    if s_none >= best_s:
        if len(dis_none) > max_disagree or n_out > max_disagree:
            return dict(ev, type="occluded", message=f"{len(dis_none)} squares differ but no legal move explains them "
                                                       f"(hand over the board, or pieces knocked?)")
        return dict(ev, type="no_change")
    mass = (p * best_W).sum(1)
    weak = [chess.square_name(i) for i in changed if mass[i] < min_conf]
    over = [chess.square_name(i) for i in np.where((best_lab == 0) & (obs != 0) & (best_W[AR, obs] >= 0.5))[0]]
    base = dict(ev, uci=best_mv.uci(), san=board.san(best_mv), changed_squares=[chess.square_name(i) for i in changed],
                disagree_best=dis_best, overhang_squares=over, margin_vs_next=round(best_s - second_s, 2),
                margin_vs_none=round(best_s - s_none, 2))
    if len(dis_best) > max_disagree or n_out > max_disagree:
        return dict(base, type="occluded" if n_out > max_disagree else "unexplained",
                    message=f"best legal move {base['san']} still leaves {len(dis_best)} squares unexplained")
    if best_s - second_s < margin or best_s - s_none < margin or weak:
        why = (f"weak squares {weak}" if weak else
               f"runner-up {top[1]['san'] if len(top) > 1 else '-'} within {best_s - second_s:.1f} nats"
               if best_s - second_s < margin else f"only {best_s - s_none:.1f} nats over no move")
        return dict(base, type="ambiguous", message=why)
    return dict(base, type="move", promotion=chess.piece_symbol(best_mv.promotion) if best_mv.promotion else None)



# --------------------------------------------------------------------------- Tier 1: logic recovery (pure)
TIER1 = {"max_suspect": 2, "p_accept": 0.97, "margin": 3.0, "min_p_changed": 0.5, "engine_window": 3.0,
         "engine_cap": 1.5, "engine_cp_per_nat": 200.0, "p_strong": 0.85, "delta_min_L": 6.0, "delta_ratio": 2.0}


def front_square(sq: int, orientation: str = "black"):
    """The square one rank TOWARD the camera on the same file (None off the board). The camera looks from behind the
    `orientation` side (board.yaml, default black = behind rank 8), so a piece's head projects onto the square one rank
    farther away: the piece on front_square(sq) overhangs sq (e.g. the g2 pawn over g1)."""
    r = chess.square_rank(sq) + (1 if str(orientation).lower() == "black" else -1)
    return chess.square(chess.square_file(sq), r) if 0 <= r < 8 else None


def _arrival_squares(none_lab, obs, conf, move_labs, mover: int, orientation: str, p_strong: float) -> list:
    """Squares empty in the last legal board that now read the side to move's colour with p >= p_strong, that some
    legal move fills with that colour, and that are NOT behind a piece of that colour (whose head could be the
    reading). Such a square makes 'no move' physically impossible."""
    dest = np.zeros(64, bool)
    for lab in move_labs:
        dest |= (lab == mover) & (none_lab == 0)
    out = []
    for sq in np.where(dest & (obs == mover) & (conf >= p_strong))[0]:
        f = front_square(int(sq), orientation)
        if f is None or none_lab[f] != mover:
            out.append(int(sq))
    return out


def _arrivals_px(W0, Ws, obs, conf, mover: int, p_strong: float, delta=None, thr=None) -> list:
    """Height-aware arrivals: squares where the last legal board does NOT allow the mover's colour (empty and not under
    an overhanging piece of that colour), that now read it with p >= p_strong, that some candidate board allows it on
    (a piece arrives there OR a piece arriving in front of it overhangs it: Qxd3 explains a W reading on d2), and -- with
    a delta -- whose base footprint changed since the last accepted board (a persistent misread is not an arrival)."""
    can = np.zeros(64, bool)
    for W in Ws:
        can |= W[:, mover] >= 0.5
    a = (W0[:, mover] < 0.5) & (obs == mover) & (conf >= p_strong) & can
    if delta is not None and thr is not None:
        d = np.asarray(delta, float)
        a &= (d >= thr) | ~np.isfinite(d)              # NaN: no reference for that square -> no veto
    return [int(s) for s in np.where(a)[0]]


def strong_arrivals(board: chess.Board, probs: np.ndarray, orientation: str = "black",
                    p_strong: float = TIER1["p_strong"], parallax: ParallaxModel | None = None, delta=None) -> list:
    """Square indices that contradict 'no move' (see _arrival_squares / _arrivals_px): a 'no_change' read with any of
    them goes to Tier 1 instead of being accepted."""
    p = np.clip(np.asarray(probs, float), 1e-4, 1.0)
    p = p / p.sum(1, keepdims=True)
    if parallax is not None:
        W0 = parallax.expected(board)
        Ws = [W for _, _, W in _candidates_px(board, parallax, "q")]
        thr = _delta_llr(delta, W0, Ws)[1] if delta is not None else None
        mover = 1 if board.turn == chess.WHITE else 2
        return _arrivals_px(W0, Ws, p.argmax(1), p.max(1), mover, p_strong, delta, thr)
    none_lab = labels_from_board(board)
    labs = []
    for mv in board.legal_moves:
        b = board.copy(stack=False)
        b.push(mv)
        labs.append(labels_from_board(b))
    mover = 1 if board.turn == chess.WHITE else 2
    return _arrival_squares(none_lab, p.argmax(1), p.max(1), labs, mover, orientation, p_strong)


def _softmax(x):
    x = np.asarray(x, float)
    e = np.exp(x - x.max())
    return e / e.sum()


class StockfishPrior:
    """Optional tie-breaker (--engine-prior): {uci: centipawns for the side to move} for the given root moves, from a
    50 ms multipv search (SO101_STOCKFISH, as upstream chess_sim/play_game.py)."""

    def __init__(self, path: str | None = None, time_s: float = 0.05):
        import os
        import chess.engine
        import shutil
        path = path or os.environ.get("SO101_STOCKFISH")
        if not path or not os.path.exists(path):
            found = shutil.which("stockfish")
            if not found:
                raise SystemExit(f"--engine-prior: SO101_STOCKFISH={path!r} not found and no stockfish on PATH")
            print(f"WARNING: SO101_STOCKFISH={path!r} does not exist; using {found} (fix custom/config/.env)", flush=True)
            path = found
        self.engine = chess.engine.SimpleEngine.popen_uci(path)
        self.limit = chess.engine.Limit(time=time_s)

    def __call__(self, board: chess.Board, moves) -> dict:
        infos = self.engine.analyse(board, self.limit, multipv=len(moves), root_moves=list(moves))
        out = {}
        for info in (infos if isinstance(infos, list) else [infos]):
            if info.get("pv"):
                out[info["pv"][0].uci()] = info["score"].pov(board.turn).score(mate_score=100000)
        return out

    def close(self):
        self.engine.quit()


def _delta_tiebreak(C, ruled_out, overhang, arrivals, none_lab, labs, names, delta, c):
    """Every arrival-explaining move is ruled out by a vacated square that still reads strongly occupied (g1 under
    the g2 pawn's head vs the untouched d1 / f2). The frame-to-frame patch delta against the last ACCEPTED board
    separates them: the square a piece really left changed, the others did not. -> (keep, info, veto message)."""
    delta = np.asarray(delta, float)
    touched = np.zeros(64, bool)
    for i in C:
        touched |= labs[i] != none_lab
    untouched = (none_lab != 0) & ~touched                     # occupied squares no candidate changes: noise floor
    floor = float(np.median(delta[untouched])) if untouched.any() else 0.0
    thr = max(c["delta_min_L"], c["delta_ratio"] * floor)
    sq = chess.square_name
    info = {"from_delta": {sq(v): round(float(delta[v]), 1) for i in C for v in ruled_out[i]},
            "arrival_delta": {sq(a): round(float(delta[a]), 1) for a in arrivals},
            "delta_floor": round(floor, 2), "delta_thr": round(thr, 2)}
    still = [sq(a) for a in arrivals if delta[a] < thr]
    if still:
        return C, info, (f"arrival {still} unchanged since the last accepted board (delta < {thr:.1f}): "
                         f"no piece arrived (persistent misread?)")
    moved = [i for i in C if all(delta[v] >= thr for v in ruled_out[i])]
    unclear = [i for i in C if i not in moved and any(delta[v] >= thr / 2 for v in ruled_out[i])]
    if not moved:
        return C, info, f"no from-square changed since the last accepted board (all delta < {thr:.1f}): phantom arrival?"
    if len(moved) > 1 or unclear:
        both = [names[i] for i in moved + unclear]
        return C, info, f"from-squares of {both} all changed since the last accepted board: cannot tell which moved"
    i = moved[0]
    bare = [sq(v) for v in ruled_out[i] if v not in overhang[i]]
    if bare:
        return C, info, f"{bare} changed but still reads occupied with no piece in front of it (no overhang)"
    info["delta_choice"] = names[i]
    return [i], info, None


def _engine_prior(engine, board, cands_mv, names, logit_wo, active, c):
    """--engine-prior: Stockfish penalty (<= engine_cap nats) for the moves within engine_window of the best."""
    prior = np.zeros(len(names))
    order = np.argsort(-logit_wo)
    mv_idx = [i for i in order if i > 0 and active[i]]
    if engine is None or len(mv_idx) < 2 or logit_wo[mv_idx[0]] - logit_wo[mv_idx[1]] >= c["engine_window"]:
        return prior, False
    close = [i for i in mv_idx if logit_wo[mv_idx[0]] - logit_wo[i] < c["engine_window"]][:8]
    cp = engine(board, [cands_mv[i] for i in close])
    if not cp:
        return prior, False
    best_cp = max(cp.values())
    for i in close:
        if names[i] in cp:
            prior[i] = -min(c["engine_cap"], (best_cp - cp[names[i]]) / c["engine_cp_per_nat"])
    return prior, True


def _recover_px(board, probs, outlier, promotion, engine, min_conf, max_outliers, parallax, delta, c) -> dict:
    """Tier 1 with the height-aware expected readings (see recover; ParallaxModel; _transition)."""
    p = np.clip(np.asarray(probs, float), 1e-4, 1.0)
    p = p / p.sum(1, keepdims=True)
    obs, conf = p.argmax(1), p.max(1)
    none_lab, W0 = labels_from_board(board), parallax.expected(board)
    cands = _candidates_px(board, parallax, promotion)
    if not cands:
        return {"type": "game_over", "result": board.result()}
    names = ["none"] + [m.uci() for m, _, _ in cands]
    mvs = [None] + [m for m, _, _ in cands]
    labs = [none_lab] + [lab for _, lab, _ in cands]
    Ws = [W0] + [W for _, _, W in cands]
    U = np.zeros(64, bool)                             # squares whose expected reading some legal move changes
    for W in Ws[1:]:
        U |= np.abs(W - W0).sum(1) > 0.25
    suspects = [chess.square_name(i) for i in np.where(~U & (W0[AR, obs] < 0.5))[0]]
    low = [chess.square_name(i) for i in np.where(conf < min_conf)[0]]
    n_out = int(np.sum(outlier)) if outlier is not None else 0
    score = np.array([float(_allowed_logp(p, W)[U].sum()) for W in Ws])      # masked rescoring
    trans, tinfo, thr = np.zeros(len(Ws)), {}, None
    if delta is not None:
        llr, thr, floor = _delta_llr(delta, W0, Ws[1:], c)
        trans = np.array([0.0] + [_transition(W0, W, llr, c) for W in Ws[1:]])
        tinfo = {"delta_floor": round(floor, 2), "delta_thr": round(thr, 2)}
    mover = 1 if board.turn == chess.WHITE else 2
    arrivals = _arrivals_px(W0, Ws[1:], obs, conf, mover, c["p_strong"], delta, thr)
    active = np.ones(len(Ws), bool)
    excluded = {}
    C = [i for i in range(1, len(Ws)) if all(Ws[i][a, mover] >= 0.5 for a in arrivals)] if arrivals else []
    if C:
        active[:] = False
        active[C] = True
        excluded["none"] = "new {} piece on {}".format(
            CLASSES[mover], ", ".join(f"{chess.square_name(a)} (p {conf[a]:.2f})" for a in arrivals))
    prior, engine_used = _engine_prior(engine, board, mvs, names, score + trans, active, c)
    logit = score + trans + prior
    act = np.where(active)[0]
    post = np.zeros(len(Ws))
    post[act] = _softmax(logit[act])
    order = act[np.argsort(-logit[act])]
    b = order[0]
    r = order[1] if len(order) > 1 else None
    best_move_logit = max(logit[i] for i in act if i > 0) if any(i > 0 for i in act) else -np.inf
    top = [{"uci": names[i], "san": "no move" if i == 0 else board.san(mvs[i]),
            "posterior": round(float(post[i]), 4), "score": round(float(score[i] - score[0]), 2),
            "transition": round(float(trans[i]), 2), "prior": round(float(prior[i]), 2)} for i in order[:4]]
    over = [chess.square_name(i) for i in np.where((labs[b] == 0) & (obs != 0) & (Ws[b][AR, obs] >= 0.5))[0]]
    ev = {"recovered": "tier1", "parallax": True, "posterior": round(float(post[b]), 4), "suspect_squares": suspects,
          "low_conf_squares": low, "top": top, "engine_prior": engine_used, "overhang_squares": over,
          "margin_vs_next": round(float(logit[b] - logit[r]), 2) if r is not None else None, **tinfo}
    if arrivals:
        ev.update(arrivals=[chess.square_name(a) for a in arrivals], excluded=excluded)
    if len(suspects) > c["max_suspect"] or n_out > max_outliers:
        return dict(ev, type="occluded", message=f"{len(suspects)} squares no legal move explains "
                                                 f"(> {c['max_suspect']}): hand over the board / pieces knocked?")
    changed = np.where(labs[b] != none_lab)[0]
    mass = (p * Ws[b]).sum(1)
    weak = [chess.square_name(i) for i in changed if mass[i] < c["min_p_changed"]]
    if b == 0:
        if post[0] >= c["p_accept"] and logit[0] - best_move_logit >= c["margin"]:
            return dict(ev, type="no_change")
    else:
        mv = mvs[b]
        if (post[b] >= c["p_accept"] and (r is None or logit[b] - logit[r] >= c["margin"])
                and (not active[0] or logit[b] - logit[0] >= c["margin"]) and not weak):
            return dict(ev, type="move", uci=mv.uci(), san=board.san(mv),
                        changed_squares=[chess.square_name(i) for i in changed],
                        promotion=chess.piece_symbol(mv.promotion) if mv.promotion else None)
    disputed = set(suspects) | set(low)
    for i in [k for k in order if k > 0][:4 if C else 2]:
        disputed |= {chess.square_name(j) for j in np.where(np.abs(Ws[i] - W0).sum(1) > 0.25)[0]}
    why = (f"weak squares {weak}" if weak else
           f"P({top[0]['san']}) = {post[b]:.3f} < {c['p_accept']}" if post[b] < c["p_accept"] else
           f"{top[0]['san']} only {logit[b] - logit[r]:.1f} nats over {top[1]['san']}" if r is not None else
           f"{top[0]['san']}: only {logit[b] - logit[0]:.1f} nats over no move")
    return dict(ev, type="needs_verify", disputed_squares=sorted(disputed, key=chess.parse_square), message=why)


def recover(board: chess.Board, probs: np.ndarray, outlier=None, promotion: str = "q", engine=None,
            min_conf: float = 0.6, max_outliers: int = 4, orientation: str = "black", delta=None,
            parallax: ParallaxModel | None = None, **kw) -> dict:
    """Tier 1. Scores EVERY legal move (+ no move) first, then masks the likelihood to the union U of squares that some
    legal move changes. A square outside U that disagrees with the last legal board cannot be explained by any legal
    move: it is a 'suspect' (finger, shadow, isolated misread) and no longer blocks acceptance (at most max_suspect).
    Posterior = softmax(masked score + engine prior). Accept the best candidate only with P >= p_accept, >= margin nats
    over the runner-up AND over no-move (or over the best move, for no-move), and p >= min_p_changed on every square it
    changes. Otherwise type 'needs_verify' with disputed_squares (Tier 2) or 'occluded' (too many suspects).

    Arrival rule (perspective overhang): if an empty square now reads the mover's colour with p >= p_strong (and is not
    behind such a piece, see _arrival_squares), 'no move' is ruled out and only legal moves that fill every such
    square compete. A square such a move vacates that still reads the colour of the piece now directly in front of it
    (camera side) is overhang: it is exempt from min_p_changed, and a WEAK reading (p < p_strong) scores as
    'empty or overhang'. A vacated square read occupied with p >= p_strong rules the move out unless every arrival-
    explaining move is ruled out (then likelihood decides; a unique such move wins).

    delta (optional, (64,) patch_delta vs the frame of the last accepted board): when EVERY arrival-explaining move is
    ruled out, the one move whose vacated square visibly changed (>= max(delta_min_L, delta_ratio x median delta of
    untouched occupied squares)) and sits behind a piece wins; no / several / partly changed from-squares, an
    unchanged arrival square, or no overhang geometry -> needs_verify (this also vetoes the unique-move rule).

    parallax (ParallaxModel, Option C): the overhang rules above are replaced by the height-aware expected readings of
    EACH candidate board (a tall piece arriving on d3 explains a W reading on d2; a vacated square under a piece's body
    may read that piece) and, with delta, every candidate also gets the transition score (_transition: the squares whose
    appearance it changes must have changed since the last accepted board, the others must not) -- soft evidence in
    the posterior instead of the hard delta tie-break. Same acceptance thresholds."""
    c = {**TIER1, **TRANSITION, **kw}
    if parallax is not None:
        return _recover_px(board, probs, outlier, promotion, engine, min_conf, max_outliers, parallax, delta, c)
    p = np.clip(np.asarray(probs, float), 1e-4, 1.0)
    p = p / p.sum(1, keepdims=True)
    logp = np.log(p)
    obs, conf = p.argmax(1), p.max(1)
    s_none, none_lab, cands = score_candidates(board, logp, promotion)      # all legal moves, unmasked
    if not cands:
        return {"type": "game_over", "result": board.result()}
    U = np.zeros(64, bool)
    for _, _, lab in cands:
        U |= lab != none_lab
    suspects = [chess.square_name(i) for i in np.where(~U & (obs != none_lab))[0]]
    low = [chess.square_name(i) for i in np.where(conf < min_conf)[0]]
    n_out = int(np.sum(outlier)) if outlier is not None else 0
    names = ["none"] + [m.uci() for _, m, _ in cands]
    labs = [none_lab] + [lab for _, _, lab in cands]
    score = np.array([float(logp[U, lab[U]].sum()) for lab in labs])        # masked rescoring
    # ---- arrival rule: a strong new piece on an empty square rules out 'no move'
    mover = 1 if board.turn == chess.WHITE else 2
    arrivals = _arrival_squares(none_lab, obs, conf, labs[1:], mover, orientation, c["p_strong"])
    active = np.ones(len(labs), bool)
    overhang = {}                                    # candidate index -> vacated squares explained by overhang
    excluded = {}
    delta_info, veto = {}, None
    C = [i for i in range(1, len(labs)) if all(labs[i][a] == mover for a in arrivals)] if arrivals else []
    if C:
        arr_txt = ", ".join(f"{chess.square_name(a)} (p {conf[a]:.2f})" for a in arrivals)
        excluded["none"] = f"new {CLASSES[mover]} piece on {arr_txt}"
        ruled_out = {}
        for i in C:
            vac = np.where((none_lab != 0) & (labs[i] == 0))[0]
            sh = []
            for v in vac:
                f = front_square(int(v), orientation)
                X = labs[i][f] if f is not None else 0
                if X != 0 and obs[v] == X:                               # reads the colour of the piece in front
                    sh.append(int(v))
                    if p[v, X] < c["p_strong"]:                          # weak reading: empty OR overhang
                        score[i] += float(np.log(p[v, 0] + p[v, X]) - logp[v, 0])
            overhang[i] = sh
            strong = [int(v) for v in vac if obs[v] != 0 and conf[v] >= c["p_strong"]]
            if strong:
                ruled_out[i] = strong
        keep = [i for i in C if i not in ruled_out] or C
        if len(ruled_out) == len(C) and delta is not None:               # every candidate ruled out: patch delta
            keep, delta_info, veto = _delta_tiebreak(C, ruled_out, overhang, arrivals, none_lab, labs, names, delta, c)
        active[:] = False
        active[keep] = True
        for i in C:
            if i not in keep:
                excluded[names[i]] = "; ".join(
                    f"{chess.square_name(v)} still reads {CLASSES[obs[v]]} (p {conf[v]:.2f})"
                    + (f", unchanged (delta {float(delta[v]):.1f})" if delta_info else "") for v in ruled_out[i])
    prior = np.zeros(len(labs))
    engine_used = False
    order = np.argsort(-score)
    mv_idx = [i for i in order if i > 0 and active[i]]
    if engine is not None and len(mv_idx) >= 2 and score[mv_idx[0]] - score[mv_idx[1]] < c["engine_window"]:
        close = [i for i in mv_idx if score[mv_idx[0]] - score[i] < c["engine_window"]][:8]
        cp = engine(board, [cands[i - 1][1] for i in close])
        if cp:
            best_cp = max(cp.values())
            for i in close:
                if names[i] in cp:
                    prior[i] = -min(c["engine_cap"], (best_cp - cp[names[i]]) / c["engine_cp_per_nat"])
            engine_used = True
    logit = score + prior
    act = np.where(active)[0]
    post = np.zeros(len(labs))
    post[act] = _softmax(logit[act])
    order = act[np.argsort(-logit[act])]
    b = order[0]
    r = order[1] if len(order) > 1 else None
    best_move_logit = max(logit[i] for i in act if i > 0) if any(i > 0 for i in act) else -np.inf
    top = [{"uci": names[i], "san": "no move" if i == 0 else board.san(cands[i - 1][1]),
            "posterior": round(float(post[i]), 4), "score": round(float(score[i] - score[0]), 2),
            "prior": round(float(prior[i]), 2)} for i in order[:4]]
    ev = {"recovered": "tier1", "posterior": round(float(post[b]), 4), "suspect_squares": suspects,
          "low_conf_squares": low, "top": top, "engine_prior": engine_used,
          "margin_vs_next": round(float(logit[b] - logit[r]), 2) if r is not None else None}
    if C:
        ev.update(arrivals=[chess.square_name(a) for a in arrivals], excluded=excluded,
                  overhang_squares=[chess.square_name(v) for v in overhang.get(b, [])], **delta_info)
    if len(suspects) > c["max_suspect"] or n_out > max_outliers:
        return dict(ev, type="occluded", message=f"{len(suspects)} squares no legal move explains "
                                                 f"(> {c['max_suspect']}): hand over the board / pieces knocked?")
    changed = np.where(labs[b] != none_lab)[0]
    weak = [chess.square_name(i) for i in changed
            if p[i, labs[b][i]] < c["min_p_changed"] and int(i) not in overhang.get(b, [])]
    if b == 0:
        ok = post[0] >= c["p_accept"] and logit[0] - best_move_logit >= c["margin"]
        if ok:
            return dict(ev, type="no_change")
    else:
        mv = cands[b - 1][1]
        ok = (post[b] >= c["p_accept"] and (r is None or logit[b] - logit[r] >= c["margin"])
              and (not active[0] or logit[b] - logit[0] >= c["margin"]) and not weak and veto is None)
        if ok:
            return dict(ev, type="move", uci=mv.uci(), san=board.san(mv),
                        changed_squares=[chess.square_name(i) for i in changed],
                        promotion=chess.piece_symbol(mv.promotion) if mv.promotion else None)
    disputed = set(suspects) | set(low)
    for i in [k for k in order if k > 0][:4 if C else 2]:      # arrival mode: every competing move's squares
        disputed |= {chess.square_name(j) for j in np.where(labs[i] != none_lab)[0]}
    why = (veto if veto else f"weak squares {weak}" if weak else
           f"P({top[0]['san']}) = {post[b]:.3f} < {c['p_accept']}" if post[b] < c["p_accept"] else
           f"{top[0]['san']} only {logit[b] - logit[r]:.1f} nats over {top[1]['san']}" if r is not None else
           f"{top[0]['san']}: only {logit[b] - logit[0]:.1f} nats over no move")
    return dict(ev, type="needs_verify", disputed_squares=sorted(disputed, key=chess.parse_square), message=why)


def fuse(watch: dict, verify: dict, disputed) -> tuple[np.ndarray, list]:
    """Per disputed square keep the view with the higher confidence. -> (probs, squares taken from the verify view)."""
    pw, pv = np.asarray(watch["probs"], float), np.asarray(verify["probs"], float)
    out = pw.copy()
    used = []
    for sq in disputed:
        i = chess.parse_square(sq)
        if pv[i].max() > pw[i].max():
            out[i] = pv[i]
            used.append(sq)
    return out, used


class SecondView:
    """Tier 2 with motion: watch_pose -> verify_pose, read, -> watch_pose (arm_motion.PoseMover). grab() returns a
    fresh averaged BGR frame; classify(frame, empty_hint) uses the verify_pose baseline + projector."""

    def __init__(self, mover, classify, grab, tol_deg: float = 1.0):
        self.mover, self.classify, self.grab, self.tol_deg = mover, classify, grab, tol_deg

    def look(self, empty_hint=None) -> dict:
        """watch -> verify -> read -> watch. Pre-move refusals raise before any motion. Ctrl-C: the mover holds the
        present pose and KeyboardInterrupt propagates (no return move is started)."""
        res, frame, err_v = None, None, None
        try:
            err_v = self.mover.move_to("verify_pose", start="watch_pose")
            if err_v <= self.tol_deg:
                frame = self.grab()
                res = self.classify(frame, empty_hint)
        except KeyboardInterrupt:
            raise
        except BaseException:
            if self.mover.at != "watch_pose":        # got (part way) to verify_pose: try to go back, then re-raise
                self.mover.move_to("watch_pose", start="verify_pose")
            raise
        err_w = self.mover.move_to("watch_pose", start="verify_pose")
        return {"result": res, "frame": frame, "verify_err_deg": err_v, "return_err_deg": err_w,
                "skipped": None if res is not None else f"verify_pose settle error {err_v:.2f} deg > {self.tol_deg}"}


# --------------------------------------------------------------------------- tracker
class GameStateTracker:
    def __init__(self, classifier: SquareClassifier, projector, fen: str | None = None, promotion: str = "q",
                 log_dir: Path | None = None, stable_s: float = 1.0, motion_thr: float = 2.5, reeval_s: float = 3.0,
                 margin: float = 2.0, min_conf: float = 0.6, max_disagree: int = 4, save_frames: bool = True,
                 engine=None, second_view: SecondView | None = None, return_tol_deg: float = 1.0,
                 settle_s: float = cvn.VISION_DEFAULTS["settle_s"],
                 settle_frames: int = cvn.VISION_DEFAULTS["settle_frames"],
                 settle_warn_s: float = cvn.VISION_DEFAULTS["settle_warn_s"], parallax="auto"):
        self.clf, self.proj = classifier, projector
        if isinstance(parallax, str) and parallax == "auto":    # height-aware model from the projector's geometry
            try:
                parallax = ParallaxModel.from_projector(projector) if hasattr(projector, "camera_in_board") else None
            except Exception as e:                                 # no metric geometry: geometry-free overhang rules
                print(f"NOTE: no height-aware parallax model ({type(e).__name__}: {e}): one-rank overhang rules", flush=True)
                parallax = None
        self.parallax: ParallaxModel | None = parallax
        self.engine, self.second_view, self.return_tol_deg = engine, second_view, return_tol_deg
        self.tier2_done = False             # at most one Tier-2 trip per stable board state (reset by human motion)
        self.board = chess.Board(fen) if fen else chess.Board()
        self.promotion = promotion
        self.stable_s, self.motion_thr, self.reeval_s = stable_s, motion_thr, reeval_s
        self.margin, self.min_conf, self.max_disagree = margin, min_conf, max_disagree
        self.log_dir = log_dir
        self.save_frames = save_frames
        self.prev = None
        self.still_since = None
        self.last_eval_t = None
        self.need_eval = True
        self.status = "waiting for a still board"
        self.last_result = None
        self.last_event = None
        self.history: list = []
        self.n_eval = 0
        self.ref_L, self.ref_fen = None, None   # patch_L of the last frame ACCEPTED as self.board (patch_delta reference)
        self.ref_mask = None                    # its outlier squares (parallax mode): no delta evidence there
        self._proj_epoch = 0                    # bumped when the projection changes (references become invalid)
        self.settle_s, self.settle_frames, self.settle_warn_s = float(settle_s), int(settle_frames), float(settle_warn_s)
        self.settling = False                   # after 'occluded' / 'lighting_changed': wait for a clean window
        self.settle_reason = None               # 'hand' / 'lighting'
        self.settle_since = None                # when the settle period began
        self.settle_t0, self.settle_n = None, 0  # start / length of the current clean-probe streak
        self._settle_warned = False
        m = projector.board_mask(margin=0.25)
        self._mask_small = cv2.resize(m.astype(np.uint8), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST) > 0
        if log_dir:
            log_dir.mkdir(parents=True, exist_ok=True)
            self._log("start", fen=self.board.fen(), projection=projector.refine_source if projector.h_valid() else "FK",
                      parallax=self.parallax.describe() if self.parallax is not None else None)

    # ------------------------------------------------------------------ logging
    def _log(self, kind, **data):
        row = dict(event=kind, t=round(time.time(), 3), **data)
        self.history.append(row)
        if self.log_dir:
            with open(self.log_dir / "events.jsonl", "a") as f:
                f.write(json.dumps(row, default=str) + "\n")

    # ------------------------------------------------------------------ API
    def set_fen(self, fen: str):
        self.board = chess.Board(fen)
        self.need_eval = True
        self.ref_L, self.ref_fen = None, None
        self._log("set_fen", fen=fen)

    def undo(self):
        if self.board.move_stack:
            mv = self.board.pop()
            self.ref_L, self.ref_fen = None, None
            self._log("undo", uci=mv.uci(), fen=self.board.fen())
            self.need_eval = False          # the physical board still shows the undone move until the human fixes it

    def export_symbols(self) -> dict:
        """{square: symbol}: same format as upstream chess_sim.board_reader.expected_symbols."""
        return {chess.square_name(sq): pc.symbol() for sq, pc in self.board.piece_map().items()}

    def motion(self, frame) -> float:
        g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame, None, fx=0.25, fy=0.25), cv2.COLOR_BGR2GRAY), (5, 5), 0)
        g = g.astype(np.float32)
        if self.prev is None or self.prev.shape != g.shape:
            self.prev = g
            return 0.0
        mask = self._mask_small if self._mask_small.shape == g.shape else np.ones_like(g, bool)
        m = float(np.abs(g - self.prev)[mask].mean())
        self.prev = g
        return m

    def observe(self, frame, t: float | None = None):
        """Feed every camera frame. Returns an event dict when the board was read (else None)."""
        t = time.monotonic() if t is None else t
        mot = self.motion(frame)
        if mot > self.motion_thr:
            self.still_since = None
            self.need_eval = True
            self.tier2_done = False
            self.settle_t0, self.settle_n = None, 0        # a hand (back) over the board restarts the clean streak
            self.status = f"motion ({mot:.1f}) - waiting for a still board" + (" (settling)" if self.settling else "")
            return None
        if self.still_since is None:
            self.still_since = t
        still = t - self.still_since
        if self.settling:
            if still < self.stable_s:
                self.status = f"settling ({self.settle_reason}): still {still:.1f}/{self.stable_s:.1f} s"
                return None
            return self._settle_probe(frame, t)
        due = self.need_eval or (self.last_eval_t is not None and t - self.last_eval_t >= self.reeval_s
                                 and self.last_event is not None and self.last_event["type"] not in ("move", "no_change"))
        if still < self.stable_s or not due:
            if self.need_eval:
                self.status = f"still {still:.1f}/{self.stable_s:.1f} s"
            return None
        return self.evaluate(frame, t)

    def _read(self, frame, engine=_OWN_ENGINE):
        """classify + decide + Tier 1 -- no Tier 2, no FEN change, no logging. -> (res, delta, event, empty_hint)"""
        empty_hint = labels_from_board(self.board) == 0
        res = self.clf.classify(frame, self.proj, empty_hint=empty_hint)
        delta = self.patch_delta(res)
        if res.get("photometric_ok", True):
            ev = decide(self.board, res["probs"], self.promotion, self.margin, self.min_conf, self.max_disagree,
                        res["outlier"], parallax=self.parallax, delta=delta)
            n_low = int((np.asarray(res["probs"]).max(1) < self.min_conf).sum())
            if ev["type"] in ("ambiguous", "unexplained", "occluded") or (ev["type"] == "no_change" and (
                    1 <= n_low <= 2 or strong_arrivals(self.board, res["probs"], self.orientation,
                                                       parallax=self.parallax, delta=delta))):
                ev = self.tier1(res, delta, engine=engine)
        else:   # lighting / exposure no longer matches the baseline: never infer a move from such a frame
            ev = {"type": "lighting_changed", "message": f"L*_now = {res['photometric_raw'][0]:.2f} x baseline "
                  f"{res['photometric_raw'][1]:+.1f}: restore the light or recalibrate"}
        return res, delta, ev, empty_hint

    def _settle_probe(self, frame, t: float):
        """One settle-gate probe (see the module docstring, step 1b). Returns None, a single 'settle_timeout' reminder,
        or -- once the clean window is complete -- the normal evaluate() event."""
        res, _, ev, _ = self._read(frame, engine=None)     # cheap: no engine prior, no Tier 2, nothing logged
        self.last_result = res                             # overlay shows the live reading
        if ev["type"] in DIRTY:
            self.settle_t0, self.settle_n = None, 0
            self.settle_reason = "lighting" if ev["type"] == "lighting_changed" else "hand"
            self.status = f"SETTLING ({self.settle_reason}): {ev.get('message', '')}"
            waited = t - self.settle_since
            if not self._settle_warned and waited >= self.settle_warn_s:
                self._settle_warned = True
                hint = ("restore the light, or run square_classifier.py --lock-camera (then --calibrate-empty + "
                        "--calibrate-start if it reports a mismatch)" if ev["type"] == "lighting_changed" else
                        "move the hand away / put knocked pieces back")
                msg = f"board still not readable after {waited:.0f} s ({ev['type']}): {hint}"
                self._log("settle_timeout", reason=ev["type"], message=msg, fen=self.board.fen())
                return {"type": "settle_timeout", "reason": ev["type"], "message": msg, "fen": self.board.fen(),
                        "fen_before": self.board.fen(), "ply": len(self.board.move_stack)}
            return None
        if self.settle_t0 is None:
            self.settle_t0 = t
        self.settle_n += 1
        span = t - self.settle_t0
        if self.settle_n < self.settle_frames or span < self.settle_s:
            self.status = (f"settling ({self.settle_reason}): {self.settle_n}/{self.settle_frames} clean, "
                           f"{span:.1f}/{self.settle_s:.1f} s")
            return None
        self._log("settled", reason=self.settle_reason, after_s=round(t - self.settle_since, 2), probes=self.settle_n)
        self.settling = False
        return self.evaluate(frame, t)

    def _enter_settle(self, kind: str, t: float):
        self.settling, self._settle_warned = True, False
        self.settle_reason = "lighting" if kind == "lighting_changed" else "hand"
        self.settle_since, self.settle_t0, self.settle_n = t, None, 0
        self._log("settling", reason=kind, settle_s=self.settle_s, settle_frames=self.settle_frames)

    def evaluate(self, frame, t: float | None = None) -> dict:
        """Read the board now (no stability / settle gate) and apply a move if one is clearly explained."""
        self.last_eval_t = time.monotonic() if t is None else t
        self.need_eval = False
        epoch = self._proj_epoch
        res, delta, ev, empty_hint = self._read(frame)
        if ev["type"] == "needs_verify":
            ev = self.tier2(ev, res, empty_hint, delta)
        fen_before = self.board.fen()
        if ev["type"] == "move":
            self.board.push(chess.Move.from_uci(ev["uci"]))
        accepted, mask = self._reference_ok(ev, res)
        if accepted and res.get("patch_L") is not None and self._proj_epoch == epoch:
            self.ref_L, self.ref_fen = np.array(res["patch_L"], np.float32), self.board.fen()
            self.ref_mask = mask
        ev.update(fen_before=fen_before, fen=self.board.fen(), gain=round(res["gain"], 3), ply=len(self.board.move_stack))
        self.last_result, self.last_event = res, ev
        self.n_eval += 1
        tag = f" [{ev['recovered']}]" if ev.get("recovered") else ""
        self.status = {"move": f"MOVE {ev.get('san')}{tag}", "no_change": f"no change{tag}",
                       }.get(ev["type"], f"{ev['type'].upper()}: {ev.get('message', '')}")
        if self.log_dir:
            k = self.n_eval
            if self.save_frames:
                cv2.imwrite(str(self.log_dir / f"frame_{k:03d}.png"), frame)
                with open(self.log_dir / "frames.jsonl", "a") as f:
                    f.write(json.dumps({"file": f"frame_{k:03d}.png", "t": self.last_eval_t}) + "\n")
            if ev["type"] != "no_change":
                cv2.imwrite(str(self.log_dir / f"eval_{k:03d}.jpg"), self.overlay(frame))
        if ev["type"] != "no_change":
            self._log(ev["type"], **{k: v for k, v in ev.items() if k != "type"})
        if ev["type"] in DIRTY:
            if not self.settling:
                self._enter_settle(ev["type"], self.last_eval_t)
        elif accepted:
            self.settling = False                       # e.g. an R read-now that saw a clean, accepted board
        return ev

    # ------------------------------------------------------------------ recovery
    @property
    def orientation(self) -> str:
        return str(getattr(self.proj, "orientation", "black"))

    def _reference_ok(self, ev: dict, res: dict):
        """Is this read's frame the new patch_delta reference? -> (ok, mask). Accepted moves and plain no_change reads.
        Geometry-free: a no_change frame with any outlier square is not a reference. With the parallax model a few
        outlier squares (<= max_disagree; typically empty squares under a leaning piece, e.g. d2 under a d3 pawn) are
        masked instead -- they give no delta evidence, every other square does."""
        out = np.asarray(res.get("outlier") if res.get("outlier") is not None else np.zeros(64, bool), bool)
        n = int(out.sum())
        mask = out.copy() if (self.parallax is not None and n) else None
        if ev["type"] == "move":
            return True, mask
        if ev["type"] != "no_change" or ev.get("recovered"):
            return False, None
        if n == 0:
            return True, None
        return (True, mask) if self.parallax is not None and n <= self.max_disagree else (False, None)

    def patch_delta(self, res):
        """(64,) appearance change vs the frame of the last accepted board, or None (no / stale reference). Squares
        that were outliers in the reference frame are NaN (parallax mode only; see _reference_ok)."""
        L = res.get("patch_L")
        if L is None or self.ref_L is None or self.ref_fen != self.board.fen() or np.shape(L) != self.ref_L.shape:
            return None
        d = patch_delta(L, self.ref_L)
        return np.where(self.ref_mask, np.nan, d) if self.ref_mask is not None else d

    def tier1(self, res, delta=None, engine=_OWN_ENGINE) -> dict:
        eng = self.engine if engine is _OWN_ENGINE else engine
        return recover(self.board, res["probs"], res.get("outlier"), self.promotion, eng, self.min_conf,
                       self.max_disagree, orientation=self.orientation, delta=delta, parallax=self.parallax)

    def tier2(self, ev1: dict, res: dict, empty_hint=None, delta=None) -> dict:
        """needs_verify -> second view (motion) or verify_manual; fused reading accepted only if it resolves to a legal
        outcome (decide or Tier 1), otherwise 'unresolved' and the FEN is kept."""
        disputed = ev1["disputed_squares"]
        if self.tier2_done:
            return dict(ev1, type="unresolved", message=f"already verified this board state; check {disputed}, then "
                                                        f"move a piece / U undo / set the FEN")
        self.tier2_done = True
        if self.second_view is None:
            return dict(ev1, type="verify_manual", message=f"check squares {disputed} (no --allow-motion)")
        try:
            look = self.second_view.look(empty_hint)
        except Exception as e:     # SafetyError / bus error: no read; the FEN is kept
            return dict(ev1, type="unresolved", message=f"verify motion refused or failed: {type(e).__name__}: {e}")
        finally:
            self.prev, self.still_since = None, None       # the camera moved: restart the motion baseline
        info = {k: look.get(k) for k in ("verify_err_deg", "return_err_deg")}
        if look.get("return_err_deg") is not None and look["return_err_deg"] > self.return_tol_deg:
            self.proj.invalidate(f"returned {look['return_err_deg']:.2f} deg from watch_pose "
                                 f"(> return_tol_deg {self.return_tol_deg})")
            self._proj_epoch += 1                                  # watch patches no longer line up with ref_L
            self.ref_L, self.ref_fen = None, None
        if look.get("result") is None:
            return dict(ev1, type="unresolved", tier2=info, message=look.get("skipped") or "no verify reading")
        r2 = look["result"]
        if not r2.get("photometric_ok", True):
            return dict(ev1, type="unresolved", tier2=info, message="verify view: lighting differs from its baseline")
        fused, used = fuse(res, r2, disputed)
        info.update(verify_used=used, disputed_squares=disputed)
        ev = decide(self.board, fused, self.promotion, self.margin, self.min_conf, self.max_disagree,
                    parallax=self.parallax, delta=delta)
        if ev["type"] not in ("move", "no_change") or (
                ev["type"] == "no_change" and strong_arrivals(self.board, fused, self.orientation,
                                                              parallax=self.parallax, delta=delta)):
            ev = recover(self.board, fused, None, self.promotion, self.engine, self.min_conf, self.max_disagree,
                         orientation=self.orientation, delta=delta, parallax=self.parallax)
        if ev["type"] in ("move", "no_change"):
            res["probs"] = fused                                   # overlay shows the fused reading
            return dict(ev, recovered="tier2", tier2=info)
        return dict(ev1, type="unresolved", tier2=info,
                    message=f"second view did not resolve a legal move ({ev['type']}: {ev.get('message', '')})")

    def expect(self, move: chess.Move, frame) -> dict:
        """Verify an EXPECTED move (e.g. the robot's) without changing the FEN."""
        res = self.clf.classify(frame, self.proj, empty_hint=labels_from_board(self.board) == 0)
        p = np.clip(res["probs"], 1e-4, 1)
        logp = np.log(p)
        none_lab = labels_from_board(self.board)
        b = self.board.copy(stack=False)
        b.push(move)
        lab = labels_from_board(b)
        gain = float(logp[AR, lab].sum() - logp[AR, none_lab].sum())
        changed = np.where(lab != none_lab)[0]
        weak = [chess.square_name(i) for i in changed if p[i, lab[i]] < self.min_conf]
        return {"confirmed": gain >= self.margin and not weak, "nats_over_none": round(gain, 2), "weak_squares": weak}

    # ------------------------------------------------------------------ display
    def overlay(self, frame) -> np.ndarray:
        if self.last_result is None:
            vis = self.proj.draw(frame, labels=False, show_fk=False)
        else:
            vis = draw_states(frame, self.proj, self.last_result)
        fs = vis.shape[1] / 1920
        lines = [self.status, f"FEN {self.board.fen()}", f"to move: {'white' if self.board.turn else 'black'}   "
                 f"promotion piece: {self.promotion.upper()}   moves: {' '.join(m.uci() for m in self.board.move_stack[-6:])}"]
        if self.last_event and self.last_event.get("disputed_squares"):
            cent = self.proj.square_centres_px()
            for sq in self.last_event["disputed_squares"]:
                c = cent[sq]
                cv2.circle(vis, (int(c[0]), int(c[1])), int(30 * fs) + 4, (0, 165, 255), 3, cv2.LINE_AA)
        if self.last_event and self.last_event.get("changed_squares"):
            cent = self.proj.square_centres_px()
            for sq in self.last_event["changed_squares"]:
                c = cent[sq]
                cv2.circle(vis, (int(c[0]), int(c[1])), int(34 * fs) + 6, (255, 0, 255), 3, cv2.LINE_AA)
        for k, s in enumerate(lines):
            y = int(40 * fs) + 14 + k * (int(34 * fs) + 10)
            cv2.putText(vis, s, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75 * fs + 0.25, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(vis, s, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75 * fs + 0.25, (0, 255, 255), 2, cv2.LINE_AA)
        return vis


# --------------------------------------------------------------------------- CLI
def _confirm_motion(poses: dict, mcfg: dict) -> bool:
    import os
    print("\n*** --allow-motion: Tier-2 verification will MOVE the follower arm ***")
    print(f"  port         {os.environ.get('SO101_FOLLOWER_PORT')}  (this process owns it for the whole session)")
    for k in ("watch_pose", "verify_pose"):
        print(f"  {k:12s} {np.round(poses[k], 2).tolist()}")
    print(f"  max speed {mcfg['max_speed_dps']} deg/s, settle {mcfg['settle_s']} s, only watch <-> verify moves")
    return input("Clear the workspace and type MOVE to allow motion (anything else = no motion): ").strip() == "MOVE"


def run_live(args):
    clf = SquareClassifier.load()
    if not clf.trained:
        raise SystemExit("classifier not trained: run square_classifier.py --calibrate-start")
    size = tuple(clf.base["size"])
    mover, second, engine, clean = None, None, None, False
    if args.allow_motion:
        mcfg = cvn.motion_cfg()
        poses = {k: np.asarray(cvn.load_pose(k)["joints"], float) for k in ("watch_pose", "verify_pose")}
        clf_v = SquareClassifier.load(pose="verify_pose")
        if not clf_v.trained:
            raise SystemExit("verify_pose classifier not trained: square_classifier.py --calibrate-start --pose verify_pose")
        if not _confirm_motion(poses, mcfg):
            raise SystemExit("motion NOT confirmed: re-run without --allow-motion (Tier 2 = verify_manual)")
        import arm_motion                                  # imported ONLY after the typed confirmation
        mover = arm_motion.PoseMover.connect(poses, mcfg)
        q6, qsrc = mover.bus.read(), "follower (owned bus)"
    else:
        q6, qsrc = cvn.get_joints(args.no_serial)
    proj = clf.projector(q6=q6, size=size)
    if clf.base["projector"].get("H") is not None and not proj.h_valid():
        print("WARNING: arm is not at the calibrated pose: FK projection; re-run --calibrate-empty for best results")
    if args.engine_prior:
        engine = StockfishPrior()
    od = cvn.out_dir("game")
    cap, cam = cvn.open_vision_camera(size, clf.base.get("camera_controls") or None)
    if mover is not None:
        proj_v = clf_v.projector(q6=poses["verify_pose"], size=size)
        second = SecondView(mover, lambda f, hint: clf_v.classify(f, proj_v, empty_hint=hint),
                            lambda: cvn.average_frames(cap, 5)[0], tol_deg=float(mcfg["tol_deg"]))
    vcfg = cvn.vision_cfg()
    tr = GameStateTracker(clf, proj, fen=args.fen, promotion=args.promotion, log_dir=od, engine=engine,
                          second_view=second, return_tol_deg=float(cvn.motion_cfg()["return_tol_deg"]),
                          settle_s=float(vcfg["settle_s"]), settle_frames=int(vcfg["settle_frames"]),
                          settle_warn_s=float(vcfg["settle_warn_s"]), parallax=None if args.no_parallax else "auto")
    tr._log("camera", **cvn.camera_controls_to_store(cam))
    first, _ = cvn.average_frames(cap, 3)                # start-up check: does the camera still match the baseline?
    r0 = clf.classify(first, proj, empty_hint=labels_from_board(tr.board) == 0)
    ok0, msg0 = photometric_match(r0["photometric_raw"])
    tr._log("camera_check", photometric_raw=r0["photometric_raw"], ok=ok0)
    if not ok0:
        print(f"\n*** WARNING: camera brightness differs from the empty-board baseline: {msg0}\n    (hands off the board "
              f"for this check). Moves may be missed or the tracker may report lighting_changed. Run "
              f"square_classifier.py --lock-camera; if it still reports a mismatch, --calibrate-empty + "
              f"--calibrate-start.\n", flush=True)
    win = "Phase 3 game-state tracker (Q quit, U undo, P promotion, R read now)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)
    print(f"joints ({qsrc}); Tier 2: {'MOTION (watch <-> verify)' if second else 'verify_manual'}; engine prior: "
          f"{'on' if engine else 'off'}; logging to {common.rel(od)}\n{tr.board}", flush=True)
    order = "qrbn"
    last_line, was_settling = None, False
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            ev = tr.observe(frame)
            if ev and ev["type"] != "no_change":
                extra = f" disputed {ev['disputed_squares']}" if ev.get("disputed_squares") else ""
                line = (f"[{ev['type']}{'/' + ev['recovered'] if ev.get('recovered') else ''}] {ev.get('san', '')} "
                        f"{ev.get('message', '')}{extra}  fen {ev['fen']}")
                if line != last_line or ev["type"] == "move":     # no console spam from identical re-reads
                    print(line, flush=True)
                last_line = line
                if ev["type"] == "move":
                    print(tr.board, flush=True)
            if tr.settling and not was_settling:
                print(f"[settling] {tr.settle_reason}: waiting for >= {tr.settle_s:.1f} s of clean frames "
                      f"(no moves / verify_manual until then)", flush=True)
            was_settling = tr.settling
            cv2.imshow(win, tr.overlay(frame))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                clean = True
                break
            if key == ord("u"):
                tr.undo()
                print(f"undo -> {tr.board.fen()}", flush=True)
            if key == ord("p"):
                tr.promotion = order[(order.index(tr.promotion) + 1) % 4]
                print(f"promotion piece: {tr.promotion}", flush=True)
            if key == ord("r"):
                tr.evaluate(frame)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if engine is not None:
            engine.close()
        if mover is not None:
            if clean:
                if mover.at != "watch_pose":
                    mover.move_to("watch_pose", start="verify_pose")
                input("support the arm, press Enter to release torque ")
                mover.close(release_torque=True)
            else:
                print("interrupted: arm left HOLDING its present pose (torque on); port released", flush=True)
                mover.close(release_torque=False)
        print(f"final FEN {tr.board.fen()}\nlog: {common.rel(od / 'events.jsonl')}", flush=True)


def run_replay(args):
    d = Path(args.replay)
    clf = SquareClassifier.load()
    proj = clf.projector()
    rows = [json.loads(l) for l in (d / "frames.jsonl").read_text().splitlines() if l.strip()]
    start = next((json.loads(l) for l in (d / "events.jsonl").read_text().splitlines() if '"start"' in l), {}) \
        if (d / "events.jsonl").exists() else {}
    od = cvn.out_dir("replay")
    engine = StockfishPrior() if args.engine_prior else None
    tr = GameStateTracker(clf, proj, fen=args.fen or start.get("fen"), promotion=args.promotion, log_dir=od,
                          save_frames=False, engine=engine, parallax=None if args.no_parallax else "auto")
    for r in rows:
        ev = tr.evaluate(cv2.imread(str(d / r["file"])), r["t"])
        print(f"{r['file']}: {ev['type']:10s} {ev.get('san', '')}  {ev.get('message', '')}")
    print(f"final FEN {tr.board.fen()}")
    if engine is not None:
        engine.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fen", help="starting FEN (default: standard start)")
    ap.add_argument("--promotion", default="q", choices=list("qrbn"))
    ap.add_argument("--side", default="both", choices=["both"], help="Phase 3: the human plays both sides")
    ap.add_argument("--no-serial", action="store_true", help="never read the follower; use poses.yaml:watch_pose")
    ap.add_argument("--engine-prior", action="store_true", help="Tier 1: Stockfish (SO101_STOCKFISH) breaks near-ties "
                                                                "(<= 1.5 nats, only when the top two are within 3 nats)")
    ap.add_argument("--allow-motion", action="store_true", help="Tier 2: move watch_pose -> verify_pose -> watch_pose "
                                                                "(asks for a typed MOVE confirmation first)")
    ap.add_argument("--replay", metavar="DIR", help="re-run on the frames saved by a live session")
    ap.add_argument("--no-parallax", action="store_true", help="geometry-free one-rank overhang rules instead of the "
                                                               "height-aware model (board.yaml piece_heights_mm)")
    args = ap.parse_args()
    run_replay(args) if args.replay else run_live(args)


if __name__ == "__main__":
    main()
