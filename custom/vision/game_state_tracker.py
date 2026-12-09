"""Phase 3 / Deliverable 3 -- infer human moves from the wrist camera and keep the live FEN. NO serial motion.

Pipeline per frame:
  1. stability gate (cf. upstream play/human_move_watch.py): mean |grey(t) - grey(t-1)| over the board mask; the board
     must be still for >= stable_s before it is read (a moving hand = motion; a resting hand = many squares that no
     legal move explains -> 'occluded').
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
from square_classifier import SquareClassifier, labels_from_board, draw_states, CLASSES  # noqa: E402

PROMO = {"q": chess.QUEEN, "r": chess.ROOK, "b": chess.BISHOP, "n": chess.KNIGHT}
AR = np.arange(64)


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
           min_conf: float = 0.6, max_disagree: int = 4, outlier=None) -> dict:
    """Pure decision from a (64, 3) probability map. Returns an event dict (type: move / no_change / ambiguous /
    unexplained / occluded)."""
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



# --------------------------------------------------------------------------- Tier 1: logic recovery (pure)
TIER1 = {"max_suspect": 2, "p_accept": 0.97, "margin": 3.0, "min_p_changed": 0.5, "engine_window": 3.0,
         "engine_cap": 1.5, "engine_cp_per_nat": 200.0}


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


def recover(board: chess.Board, probs: np.ndarray, outlier=None, promotion: str = "q", engine=None,
            min_conf: float = 0.6, max_outliers: int = 4, **kw) -> dict:
    """Tier 1. Scores EVERY legal move (+ no move) first, then masks the likelihood to the union U of squares that some
    legal move changes. A square outside U that disagrees with the last legal board cannot be explained by any legal
    move: it is a 'suspect' (finger, shadow, isolated misread) and no longer blocks acceptance (at most max_suspect).
    Posterior = softmax(masked score + engine prior). Accept the best candidate only with P >= p_accept, >= margin nats
    over the runner-up AND over no-move (or over the best move, for no-move), and p >= min_p_changed on every square it
    changes. Otherwise type 'needs_verify' with disputed_squares (Tier 2) or 'occluded' (too many suspects)."""
    c = {**TIER1, **kw}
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
    prior = np.zeros(len(labs))
    engine_used = False
    order = np.argsort(-score)
    mv_idx = [i for i in order if i > 0]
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
    post = _softmax(logit)
    order = np.argsort(-logit)
    b, r = order[0], order[1]
    best_move_logit = max(logit[i] for i in range(1, len(logit)))
    top = [{"uci": names[i], "san": "no move" if i == 0 else board.san(cands[i - 1][1]),
            "posterior": round(float(post[i]), 4), "score": round(float(score[i] - score[0]), 2),
            "prior": round(float(prior[i]), 2)} for i in order[:4]]
    ev = {"recovered": "tier1", "posterior": round(float(post[b]), 4), "suspect_squares": suspects,
          "low_conf_squares": low, "top": top, "engine_prior": engine_used,
          "margin_vs_next": round(float(logit[b] - logit[r]), 2)}
    if len(suspects) > c["max_suspect"] or n_out > max_outliers:
        return dict(ev, type="occluded", message=f"{len(suspects)} squares no legal move explains "
                                                 f"(> {c['max_suspect']}): hand over the board / pieces knocked?")
    changed = np.where(labs[b] != none_lab)[0]
    weak = [chess.square_name(i) for i in changed if p[i, labs[b][i]] < c["min_p_changed"]]
    if b == 0:
        ok = post[0] >= c["p_accept"] and logit[0] - best_move_logit >= c["margin"]
        if ok:
            return dict(ev, type="no_change")
    else:
        mv = cands[b - 1][1]
        ok = (post[b] >= c["p_accept"] and logit[b] - logit[r] >= c["margin"] and logit[b] - logit[0] >= c["margin"]
              and not weak)
        if ok:
            return dict(ev, type="move", uci=mv.uci(), san=board.san(mv),
                        changed_squares=[chess.square_name(i) for i in changed],
                        promotion=chess.piece_symbol(mv.promotion) if mv.promotion else None)
    disputed = set(suspects) | set(low)
    for i in [k for k in order if k > 0][:2]:
        disputed |= {chess.square_name(j) for j in np.where(labs[i] != none_lab)[0]}
    why = (f"weak squares {weak}" if weak else
           f"P({top[0]['san']}) = {post[b]:.3f} < {c['p_accept']}" if post[b] < c["p_accept"] else
           f"{top[0]['san']} only {logit[b] - logit[r]:.1f} nats over {top[1]['san']}")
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
                 engine=None, second_view: SecondView | None = None, return_tol_deg: float = 1.0):
        self.clf, self.proj = classifier, projector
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
        m = projector.board_mask(margin=0.25)
        self._mask_small = cv2.resize(m.astype(np.uint8), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST) > 0
        if log_dir:
            log_dir.mkdir(parents=True, exist_ok=True)
            self._log("start", fen=self.board.fen(), projection=projector.refine_source if projector.h_valid() else "FK")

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
        self._log("set_fen", fen=fen)

    def undo(self):
        if self.board.move_stack:
            mv = self.board.pop()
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
            self.status = f"motion ({mot:.1f}) - waiting for a still board"
            return None
        if self.still_since is None:
            self.still_since = t
        still = t - self.still_since
        due = self.need_eval or (self.last_eval_t is not None and t - self.last_eval_t >= self.reeval_s
                                 and self.last_event is not None and self.last_event["type"] not in ("move", "no_change"))
        if still < self.stable_s or not due:
            if self.need_eval:
                self.status = f"still {still:.1f}/{self.stable_s:.1f} s"
            return None
        return self.evaluate(frame, t)

    def evaluate(self, frame, t: float | None = None) -> dict:
        """Read the board now (no stability gate) and apply a move if one is clearly explained."""
        self.last_eval_t = time.monotonic() if t is None else t
        self.need_eval = False
        empty_hint = labels_from_board(self.board) == 0
        res = self.clf.classify(frame, self.proj, empty_hint=empty_hint)
        if res.get("photometric_ok", True):
            ev = decide(self.board, res["probs"], self.promotion, self.margin, self.min_conf, self.max_disagree,
                        res["outlier"])
            n_low = int((np.asarray(res["probs"]).max(1) < self.min_conf).sum())
            if ev["type"] in ("ambiguous", "unexplained", "occluded") or (ev["type"] == "no_change" and 1 <= n_low <= 2):
                ev = self.tier1(res)
                if ev["type"] == "needs_verify":
                    ev = self.tier2(ev, res, empty_hint)
        else:   # lighting / exposure no longer matches the baseline: never infer a move from such a frame
            ev = {"type": "lighting_changed", "message": f"L*_now = {res['photometric_raw'][0]:.2f} x baseline "
                  f"{res['photometric_raw'][1]:+.1f}: restore the light or recalibrate"}
        fen_before = self.board.fen()
        if ev["type"] == "move":
            self.board.push(chess.Move.from_uci(ev["uci"]))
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
        return ev

    # ------------------------------------------------------------------ recovery
    def tier1(self, res) -> dict:
        return recover(self.board, res["probs"], res.get("outlier"), self.promotion, self.engine, self.min_conf,
                       self.max_disagree)

    def tier2(self, ev1: dict, res: dict, empty_hint=None) -> dict:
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
        if look.get("result") is None:
            return dict(ev1, type="unresolved", tier2=info, message=look.get("skipped") or "no verify reading")
        r2 = look["result"]
        if not r2.get("photometric_ok", True):
            return dict(ev1, type="unresolved", tier2=info, message="verify view: lighting differs from its baseline")
        fused, used = fuse(res, r2, disputed)
        info.update(verify_used=used, disputed_squares=disputed)
        ev = decide(self.board, fused, self.promotion, self.margin, self.min_conf, self.max_disagree)
        if ev["type"] not in ("move", "no_change"):
            ev = recover(self.board, fused, None, self.promotion, self.engine, self.min_conf, self.max_disagree)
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
    cap, _ = cvn.open_vision_camera(size, clf.base.get("camera_controls") or None)
    if mover is not None:
        proj_v = clf_v.projector(q6=poses["verify_pose"], size=size)
        second = SecondView(mover, lambda f, hint: clf_v.classify(f, proj_v, empty_hint=hint),
                            lambda: cvn.average_frames(cap, 5)[0], tol_deg=float(mcfg["tol_deg"]))
    tr = GameStateTracker(clf, proj, fen=args.fen, promotion=args.promotion, log_dir=od, engine=engine,
                          second_view=second, return_tol_deg=float(cvn.motion_cfg()["return_tol_deg"]))
    win = "Phase 3 game-state tracker (Q quit, U undo, P promotion, R read now)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)
    print(f"joints ({qsrc}); Tier 2: {'MOTION (watch <-> verify)' if second else 'verify_manual'}; engine prior: "
          f"{'on' if engine else 'off'}; logging to {common.rel(od)}\n{tr.board}", flush=True)
    order = "qrbn"
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            ev = tr.observe(frame)
            if ev and ev["type"] != "no_change":
                extra = f" disputed {ev['disputed_squares']}" if ev.get("disputed_squares") else ""
                print(f"[{ev['type']}{'/' + ev['recovered'] if ev.get('recovered') else ''}] {ev.get('san', '')} "
                      f"{ev.get('message', '')}{extra}  fen {ev['fen']}", flush=True)
                if ev["type"] == "move":
                    print(tr.board, flush=True)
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
                          save_frames=False, engine=engine)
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
    args = ap.parse_args()
    run_replay(args) if args.replay else run_live(args)


if __name__ == "__main__":
    main()
