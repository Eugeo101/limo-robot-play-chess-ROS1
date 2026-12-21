#!/usr/bin/env python3
"""Step 7: Chess Game State, Move Validator & Stockfish / Alpha-Beta Engine Node.

Connects Step 5 perception (/chess_perception/occupancy & confidence) to Step 6
manipulation (/chess_manipulation/move_cmd) via clean FlexBE-ready ROS services:

Services:
  - /chess_engine/check_human_move   (Trigger) -> detects & validates human move from camera
  - /chess_engine/compute_robot_move (Trigger) -> returns pick-and-place step list for best reply
  - /chess_engine/reset_game         (Trigger) -> resets board & graveyard counter

Topics (latched):
  - /chess_engine/board_fen          (String)  -> current FEN
  - /chess_engine/status             (String)  -> ROBOT_TURN | HUMAN_TURN | GAME_OVER:<result>
"""
import os
import shutil
import subprocess
import threading
import time

import chess
import rospy
from std_msgs.msg import Bool, Float32MultiArray, String
from std_srvs.srv import Trigger, TriggerResponse

from robot_chess_sim.pieces import PIECE_TYPE_NAME, color_name

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000,
}


def board_to_occ(board):
    """Convert python-chess Board -> 64-char occupancy string (a1..h8: 'w', 'b', '.')."""
    out = []
    for sq in chess.SQUARES:
        pc = board.piece_at(sq)
        out.append("." if pc is None else ("w" if pc.color == chess.WHITE else "b"))
    return "".join(out)


def evaluate_board(board):
    """Material + center-control heuristic (positive = White better)."""
    if board.is_checkmate():
        return -99999 if board.turn == chess.WHITE else 99999
    if board.is_stalemate() or board.is_insufficient_material():
        return 0
    score = 0
    for sq, pc in board.piece_map().items():
        f, r = chess.square_file(sq), chess.square_rank(sq)
        center = (3.5 - abs(f - 3.5)) + (3.5 - abs(r - 3.5))
        val = PIECE_VALUES[pc.piece_type] + int(center * 5)
        score += val if pc.color == chess.WHITE else -val
    return score


def alphabeta(board, depth, alpha, beta, maximizing):
    """Depth-limited minimax with alpha-beta pruning (fallback when Stockfish is absent)."""
    if depth == 0 or board.is_game_over():
        return evaluate_board(board), None
    best_move = None
    # Order captures first for faster pruning
    moves = sorted(board.legal_moves, key=lambda m: board.is_capture(m), reverse=True)
    if maximizing:
        best_val = -10**9
        for mv in moves:
            board.push(mv)
            val, _ = alphabeta(board, depth - 1, alpha, beta, False)
            board.pop()
            if val > best_val:
                best_val, best_move = val, mv
            alpha = max(alpha, val)
            if beta <= alpha:
                break
        return best_val, best_move
    else:
        best_val = 10**9
        for mv in moves:
            board.push(mv)
            val, _ = alphabeta(board, depth - 1, alpha, beta, True)
            board.pop()
            if val < best_val:
                best_val, best_move = val, mv
            beta = min(beta, val)
            if beta <= alpha:
                break
        return best_val, best_move


def game_over_summary(board, robot_color=chess.WHITE):
    """Return clear human-readable GAME_OVER message for both Robot and Human sides."""
    res = board.result()
    if board.is_checkmate():
        white_role = "Robot" if robot_color == chess.WHITE else "Human"
        black_role = "Robot" if robot_color == chess.BLACK else "Human"
        winner = ("WHITE (%s)" % white_role) if res == "1-0" else ("BLACK (%s)" % black_role)
        return "GAME_OVER:%s (CHECKMATE - %s wins!)" % (res, winner)
    if board.is_stalemate():
        return "GAME_OVER:%s (STALEMATE - Draw)" % res
    if board.is_insufficient_material():
        return "GAME_OVER:%s (INSUFFICIENT MATERIAL - Draw)" % res
    if board.can_claim_fifty_moves() or board.is_seventyfive_moves():
        return "GAME_OVER:%s (50-MOVE RULE - Draw)" % res
    if board.can_claim_threefold_repetition() or board.is_fivefold_repetition():
        return "GAME_OVER:%s (REPETITION - Draw)" % res
    return "GAME_OVER:%s" % res


def match_legal_move(board, observed_occ, conf=None, preferred_promo=chess.QUEEN):
    """Match a 64-char camera occupancy string against all legal moves in `board`.

    Uses Step 5 per-square confidence so occluded red squares (conf < 0.5) are ignored
    while high-confidence visible squares decide the exact legal move.
    Groups promotion variants of the same (from_square, to_square) so e2e1q/r/b/n do NOT
    tie against each other and block promotion detection!
    Returns (best_move_or_None, weighted_error, curr_error).
    """
    if conf is None or len(conf) != 64:
        conf = [1.0] * 64

    def w_diff(occ_a, occ_b):
        return sum(c for a, b, c in zip(occ_a, occ_b, conf) if a != b and c >= 0.5)

    curr_err = w_diff(board_to_occ(board), observed_occ)
    # Deduplicate promotion variants sharing the same (from_sq, to_sq) occupancy signature
    unique_moves = {}
    for mv in list(board.legal_moves):
        key = (mv.from_square, mv.to_square)
        if key not in unique_moves or mv.promotion == preferred_promo:
            unique_moves[key] = mv

    best_err, second_err, best_mv = 999.0, 999.0, None
    # In-place push/pop avoids allocating ~30 full chess.Board copies every poll
    for mv in unique_moves.values():
        board.push(mv)
        err = w_diff(board_to_occ(board), observed_occ)
        board.pop()
        if err < best_err:
            second_err, best_err, best_mv = best_err, err, mv
        elif err < second_err:
            second_err = err

    # Accept move if it uniquely beats no-move (+0.85) and clearly beats 2nd-best legal move (+0.4).
    # Allow up to ~4.5 weighted baseline error from grazing-angle noise as long as margin is clean!
    if (best_mv is not None and best_err <= 4.5
            and (best_err + 0.85) < curr_err
            and (best_err + 0.4) <= second_err):
        return best_mv, best_err, curr_err
    return None, best_err, curr_err


def move_to_robot_steps(board, move, graveyard_idx, graveyard_slots=16):
    """Expand a chess.Move into ordered pick-and-place commands for Step 6 pick_place_node.

    Format of each command: '<from> <to>' or '<from> <to> <color> <piece_type>' (promotion).
    Multiple steps (e.g. capture -> move, or castling king -> rook) are joined with ';'.
    Returns (steps_list, next_graveyard_idx).
    """
    steps = []
    # 0. Castling: handled automatically without arm (prints FlexBE instruction for real-life human)
    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        k_from = chess.square_name(move.from_square)
        k_to = chess.square_name(move.to_square)
        if chess.square_file(move.to_square) == 6:  # kingside O-O
            r_from, r_to = chess.square_name(chess.square(7, rank)), chess.square_name(chess.square(5, rank))
        else:                                       # queenside O-O-O
            r_from, r_to = chess.square_name(chess.square(0, rank)), chess.square_name(chess.square(3, rank))
        return ["CASTLE %s %s %s %s" % (k_from, k_to, r_from, r_to)], graveyard_idx

    # 1. Capture: move opponent piece to our right-side graveyard first
    if board.is_capture(move):
        if board.is_en_passant(move):
            cap_sq = chess.square(chess.square_file(move.to_square),
                                  chess.square_rank(move.from_square))
        else:
            cap_sq = move.to_square
        gy = "graveyard-%d" % min(graveyard_idx, graveyard_slots - 1)
        graveyard_idx += 1
        steps.append("%s %s" % (chess.square_name(cap_sq), gy))

    # 2. Main piece move (with optional pawn promotion swap)
    src = chess.square_name(move.from_square)
    dst = chess.square_name(move.to_square)
    if move.promotion:
        col = color_name(board.turn)
        pt = PIECE_TYPE_NAME[move.promotion]
        steps.append("%s %s %s %s" % (src, dst, col, pt))
    else:
        steps.append("%s %s" % (src, dst))

    return steps, graveyard_idx


class StockfishUCI(object):
    """Minimal, thread-safe UCI wrapper around /usr/games/stockfish using subprocess pipes.

    Avoids python-chess asyncio event-loop issues inside rospy service worker threads.
    """

    def __init__(self, path):
        self.proc = subprocess.Popen(
            [path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            universal_newlines=True,
            bufsize=1,
        )
        self._send("uci")
        self._wait_for("uciok")
        self._send("isready")
        self._wait_for("readyok")

    def _send(self, cmd):
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _wait_for(self, token):
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Stockfish process exited unexpectedly")
            if line.strip().startswith(token):
                return line.strip()

    def best_move(self, board, movetime_ms=500):
        """Return chess.Move chosen by Stockfish for `board`."""
        self._send("position fen %s" % board.fen())
        self._send("go movetime %d" % int(movetime_ms))
        line = self._wait_for("bestmove")
        uci = line.split()[1]
        return None if uci in ("(none)", "0000") else chess.Move.from_uci(uci)

    def quit(self):
        if self.proc.poll() is None:
            try:
                self._send("quit")
                self.proc.wait(timeout=2.0)
            except Exception:
                self.proc.kill()


class ChessEngineNode(object):

    def __init__(self):
        color_str = str(rospy.get_param("~robot_color", "auto")).lower()
        self.auto_side = (color_str == "auto")
        if self.auto_side:
            # Initial guess from configured board_yaw until front ArUco markers confirm live side
            byaw = float(rospy.get_param("/chess_sim/board/board_yaw", -1.5708))
            self.robot_color = chess.BLACK if byaw > 0.0 else chess.WHITE
        else:
            self.robot_color = chess.WHITE if color_str == "white" else chess.BLACK
        self.engine_time = float(rospy.get_param("~engine_time", 0.5))
        self.graveyard_slots = int(rospy.get_param("/chess_sim/board/graveyard_slots", 16))
        self.use_sim_occ = bool(rospy.get_param("~use_sim_occ", False))

        self.lock = threading.Lock()
        self.board = chess.Board()
        self.graveyard_used = 0
        self.latest_occ = None
        self.latest_conf = [1.0] * 64
        self.pose_fresh = True  # pose-gated observation: rejects drifted odom views (fresh=False)
        self.candidate_mv = None
        self.candidate_since = 0.0
        # Baseline captured when human turn starts (prevents false LOW_CONFIDENCE before human moves!)
        self.turn_baseline_ply = -1
        self.turn_baseline_occ = None
        self.turn_baseline_err = 0.0
        self.low_conf_streak = 0
        self.stale_pose_streak = 0
        # Industrial steady-state debouncing (pure vision: separates persistent board changes from 1-sq noise!)
        self._prev_live_occ = None
        self._persist_changed = set()
        self._persist_since = 0.0
        self._forced_next_uci = None  # optional 1-shot move for deterministic demo scenario recording

        # Auto-detect Stockfish UCI; fall back cleanly to depth-3 alpha-beta
        self.sf = None
        sf_path = shutil.which("stockfish") or (
            "/usr/games/stockfish" if os.path.exists("/usr/games/stockfish") else None)
        if sf_path:
            try:
                self.sf = StockfishUCI(sf_path)
                rospy.loginfo("[ENGINE] Stockfish UCI active at %s", sf_path)
            except Exception as exc:
                rospy.logwarn("[ENGINE] Stockfish start failed (%s) -> alpha-beta fallback", exc)
        else:
            rospy.loginfo("[ENGINE] Using built-in depth-3 alpha-beta (install stockfish for UCI)")

        self.fen_pub = rospy.Publisher("/chess_engine/board_fen", String, queue_size=1, latch=True)
        self.status_pub = rospy.Publisher("/chess_engine/status", String, queue_size=1, latch=True)
        self.color_pub = rospy.Publisher("/chess_engine/robot_color", String, queue_size=1, latch=True)

        occ_topic = "/chess_sim/occupancy" if self.use_sim_occ else "/chess_perception/occupancy"
        rospy.Subscriber(occ_topic, String, self._on_occ, queue_size=1)
        rospy.Subscriber("/chess_perception/confidence", Float32MultiArray, self._on_conf, queue_size=1)
        rospy.Subscriber("/chess_perception/pose_fresh", Bool, self._on_pose_fresh, queue_size=1)
        rospy.Subscriber("/chess_perception/detected_side", String, self._on_detected_side, queue_size=1)
        rospy.Subscriber("/chess_engine/set_fen", String, self._on_set_fen, queue_size=1)

        rospy.Service("/chess_engine/check_human_move", Trigger, self._on_check_human)
        rospy.Service("/chess_engine/compute_robot_move", Trigger, self._on_compute_robot)
        rospy.Service("/chess_engine/reset_game", Trigger, self._on_reset)

        self._publish_state()
        rospy.loginfo("[ENGINE] Ready (robot=%s [mode=%s], perception=%s)",
                      color_name(self.robot_color).upper(),
                      "auto-ArUco" if self.auto_side else "fixed", occ_topic)

    def _on_detected_side(self, msg):
        """Auto-configure robot color from front ArUco IDs ([0,1]=white, [2,3]=black) at game start."""
        side = msg.data.strip().lower()
        if side not in ("white", "black"):
            return
        new_color = chess.WHITE if side == "white" else chess.BLACK
        with self.lock:
            # Only switch sides at start of game (ply == 0) so mid-game noise never flips color
            if self.auto_side and len(self.board.move_stack) == 0 and new_color != self.robot_color:
                self.robot_color = new_color
                self.turn_baseline_ply = -1
                self._prev_live_occ = None
                self._publish_state()
                rospy.loginfo("[ENGINE] ArUco side locked -> Robot plays %s (Human = %s)",
                              side.upper(), "BLACK" if side == "white" else "WHITE")

    def _on_occ(self, msg):
        if len(msg.data) == 64:
            with self.lock:
                self.latest_occ = msg.data

    def _on_conf(self, msg):
        if len(msg.data) == 64:
            with self.lock:
                self.latest_conf = list(msg.data)

    def _on_pose_fresh(self, msg):
        with self.lock:
            self.pose_fresh = bool(msg.data)

    def _on_set_fen(self, msg):
        """Load a custom FEN (optional '<fen>|<forced_uci>') for instant demo scenario setup."""
        raw = msg.data.strip()
        if "|" in raw:
            fen, forced = [p.strip() for p in raw.split("|", 1)]
        else:
            fen, forced = raw, None
        try:
            new_board = chess.Board(fen)
        except Exception as exc:
            rospy.logerr("[ENGINE] set_fen invalid FEN '%s': %s", fen, exc)
            return
        with self.lock:
            self.board = new_board
            self.graveyard_used = 0
            self.candidate_mv = None
            self.turn_baseline_ply = -1
            self.turn_baseline_occ = None
            self.turn_baseline_err = 0.0
            self.low_conf_streak = 0
            self.stale_pose_streak = 0
            self._prev_live_occ = None
            self._persist_changed = set()
            self._persist_since = 0.0
            self._forced_next_uci = forced or None
            self._publish_state()
        rospy.loginfo("[ENGINE] Scenario FEN loaded: %s (forced_next=%s)", fen, forced)

    def _publish_state(self):
        self.fen_pub.publish(String(data=self.board.fen()))
        self.color_pub.publish(String(data=color_name(self.robot_color)))
        if self.board.is_game_over():
            st = game_over_summary(self.board, self.robot_color)
        elif self.board.turn == self.robot_color:
            st = "ROBOT_TURN"
        else:
            st = "HUMAN_TURN"
        self.status_pub.publish(String(data=st))

    def _on_reset(self, _req):
        with self.lock:
            self.board = chess.Board()
            self.graveyard_used = 0
            self.candidate_mv = None
            self.turn_baseline_ply = -1
            self.turn_baseline_occ = None
            self.turn_baseline_err = 0.0
            self.low_conf_streak = 0
            self.stale_pose_streak = 0
            self._prev_live_occ = None
            self._persist_changed = set()
            self._persist_since = 0.0
            self._publish_state()
        return TriggerResponse(True, "Game reset to starting position")

    def _on_check_human(self, _req):
        """Check whether camera occupancy shows a stable legal human move."""
        with self.lock:
            if self.board.is_game_over():
                return TriggerResponse(False, game_over_summary(self.board, self.robot_color))
            if self.board.turn == self.robot_color:
                return TriggerResponse(False, "ROBOT_TURN")
            if self.latest_occ is None:
                return TriggerResponse(False, "NO_PERCEPTION")
            # Pose-gated outlier rejection: ignore brief stale frames, but never deadlock forever!
            if not self.use_sim_occ and not self.pose_fresh:
                self.low_conf_streak = 0
                self.stale_pose_streak += 1
                if self.stale_pose_streak >= 10:
                    self.stale_pose_streak = 0
                    return TriggerResponse(False, "LOW_CONFIDENCE (stale ArUco pose >10s -> side scan)")
                return TriggerResponse(False, "WAITING (pose_fresh=False %d/10, waiting for ArUco lock)" %
                                       self.stale_pose_streak)
            self.stale_pose_streak = 0

            # Read human's promotion choice (q/r/b/n) ONLY to disambiguate piece type after camera sees (from->to)
            promo_map = {"q": chess.QUEEN, "r": chess.ROOK, "b": chess.BISHOP, "n": chess.KNIGHT}
            pref_promo = promo_map.get(str(rospy.get_param("/chess_cli/last_promotion", "q")).lower(), chess.QUEEN)
            mv, err, curr_err = match_legal_move(
                self.board, self.latest_occ, self.latest_conf, preferred_promo=pref_promo)

            # Settled baseline warm-up: require 2 consecutive consistent frames (<=1 sq diff) before latching
            # turn_baseline_occ so early settling frames never corrupt the baseline!
            ply = len(self.board.move_stack)
            if self.turn_baseline_ply != ply:
                if self._prev_live_occ is None:
                    self._prev_live_occ = self.latest_occ
                    return TriggerResponse(False, "WAITING (settling front baseline...)")
                frame_diff = sum(
                    1 for a, b, c in zip(self._prev_live_occ, self.latest_occ, self.latest_conf)
                    if a != b and c >= 0.5
                )
                self._prev_live_occ = self.latest_occ
                if frame_diff > 1:
                    return TriggerResponse(False, "WAITING (settling front baseline, diff=%d...)" % frame_diff)
                self.turn_baseline_ply = ply
                self.turn_baseline_occ = self.latest_occ
                self.turn_baseline_err = curr_err
                self._persist_changed = set()
                self._persist_since = 0.0
            elif curr_err < self.turn_baseline_err:
                self.turn_baseline_occ = self.latest_occ
                self.turn_baseline_err = curr_err

            if mv is None:
                self.candidate_mv = None
                low_cnt = sum(1 for c in self.latest_conf if c < 0.5)
                # Track the EXACT set of confident squares that changed since settled baseline
                changed_set = {
                    i for i, (a, b, c) in enumerate(zip(self.turn_baseline_occ, self.latest_occ, self.latest_conf))
                    if a != b and c >= 0.5
                }
                changed = len(changed_set)
                now = time.time()

                # Industrial steady-state hysteresis: a real move keeps the SAME changed square(s)
                # persistently for >= 3.0 s; trigger side scan whenever ANY occluded square (low >= 1)
                # could be hiding the destination (e.g. e7->e5 behind White's e4 pawn)!
                if changed >= 1 and curr_err >= (self.turn_baseline_err + 0.8) and low_cnt >= 1:
                    common = (self._persist_changed & changed_set) if self._persist_changed else changed_set
                    if common:
                        if self._persist_since == 0.0:
                            self._persist_since = now
                        self._persist_changed = common
                        held_s = now - self._persist_since
                        if held_s >= 3.0:
                            self._persist_changed = set()
                            self._persist_since = 0.0
                            return TriggerResponse(
                                False,
                                "LOW_CONFIDENCE (persistent change on %d sq for %.1fs, low=%d, err=%.2f, base=%.2f)" % (
                                    len(common), held_s, low_cnt, curr_err, self.turn_baseline_err))
                    else:
                        # Different random square flickered -> noise, reset timer
                        self._persist_changed = changed_set
                        self._persist_since = now
                else:
                    self._persist_changed = set()
                    self._persist_since = 0.0

                return TriggerResponse(False, "WAITING (changed=%d, low=%d, err=%.2f, base=%.2f, best_err=%.2f)" % (
                    changed, low_cnt, curr_err, self.turn_baseline_err, err))

            self._persist_changed = set()
            self._persist_since = 0.0

            # Require 1.5 s stability before locking in the move
            now = time.time()
            if mv != self.candidate_mv:
                self.candidate_mv = mv
                self.candidate_since = now
                rospy.loginfo("[ENGINE] Candidate human move: %s (w_err=%.2f)", mv.uci(), err)
                return TriggerResponse(False, "VERIFYING:%s" % mv.uci())

            if now - self.candidate_since < 1.5:
                return TriggerResponse(False, "VERIFYING:%s" % mv.uci())

            self.board.push(mv)
            self.candidate_mv = None
            self._prev_live_occ = None
            self._publish_state()
            rospy.loginfo("[ENGINE] Confirmed human move: %s", mv.uci())
            return TriggerResponse(True, mv.uci())

    def _on_compute_robot(self, _req):
        """Compute best move for robot and return semicolon-separated Step 6 pick-place steps."""
        with self.lock:
            if self.board.is_game_over():
                return TriggerResponse(False, game_over_summary(self.board, self.robot_color))
            if self.board.turn != self.robot_color:
                return TriggerResponse(False, "HUMAN_TURN")

            mv = None
            if self._forced_next_uci:
                cand = chess.Move.from_uci(self._forced_next_uci)
                self._forced_next_uci = None
                if cand in self.board.legal_moves:
                    mv = cand
            if mv is None and self.sf is not None:
                try:
                    mv = self.sf.best_move(self.board, movetime_ms=int(self.engine_time * 1000))
                except Exception as exc:
                    rospy.logwarn("[ENGINE] Stockfish error (%s) -> falling back to depth-3 alpha-beta!", exc)
                    self.sf = None
            if mv is None:
                _, mv = alphabeta(self.board, 3, -10**9, 10**9, self.board.turn == chess.WHITE)

            if mv is None:
                return TriggerResponse(False, "NO_LEGAL_MOVES")

            steps, self.graveyard_used = move_to_robot_steps(
                self.board, mv, self.graveyard_used, self.graveyard_slots)
            self.board.push(mv)
            self._publish_state()
            payload = ";".join(steps)
            rospy.loginfo("[ENGINE] Robot plays %s -> steps: %s", mv.uci(), payload)
            return TriggerResponse(True, "%s|%s" % (mv.uci(), payload))

    def shutdown(self):
        if self.sf is not None:
            self.sf.quit()


if __name__ == "__main__":
    rospy.init_node("chess_engine_node")
    node = ChessEngineNode()
    rospy.on_shutdown(node.shutdown)
    rospy.spin()
