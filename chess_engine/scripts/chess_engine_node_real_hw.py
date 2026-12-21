#!/usr/bin/env python3
"""Part C (Real Hardware): Real-Match Chess Engine & Human-Hand-Safe Move Detector.

Separate real-hardware node (leaves Gazebo chess_engine_node.py 100% untouched).

Real-world human-safety enhancements:
  1. Human-Hand Guard: if > 6 squares suddenly change from the baseline, assumes a real human
     hand/arm is currently reaching over the board -> pauses detection & resets stability timer
     so the robot NEVER starts driving or moving the arm while a hand is over the board!
  2. 2.0 s post-move stability confirmation (extra margin for real human piece placement & retreat).
  3. Pure camera perception only (no Gazebo /chess_sim/* topics!).
  4. Auto-detects Robot = WHITE (ArUco [0,1]) vs Robot = BLACK (ArUco [2,3]) from front markers.
  5. Optional /chess_hw/human_promotion (String: q/r/b/n) for real-board under-promotions.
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
    chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
    chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 20000,
}


def board_to_occ(board):
    return "".join(
        "." if board.piece_at(sq) is None else ("w" if board.piece_at(sq).color == chess.WHITE else "b")
        for sq in chess.SQUARES
    )


def evaluate_board(board):
    if board.is_checkmate():
        return -99999 if board.turn == chess.WHITE else 99999
    if board.is_stalemate() or board.is_insufficient_material():
        return 0
    score = 0
    for sq, pc in board.piece_map().items():
        f, r = chess.square_file(sq), chess.square_rank(sq)
        val = PIECE_VALUES[pc.piece_type] + int(((3.5 - abs(f - 3.5)) + (3.5 - abs(r - 3.5))) * 5)
        score += val if pc.color == chess.WHITE else -val
    return score


def alphabeta(board, depth, alpha, beta, maximizing):
    if depth == 0 or board.is_game_over():
        return evaluate_board(board), None
    best_move = None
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
    res = board.result()
    if board.is_checkmate():
        w_role = "Robot" if robot_color == chess.WHITE else "Human"
        b_role = "Robot" if robot_color == chess.BLACK else "Human"
        winner = ("WHITE (%s)" % w_role) if res == "1-0" else ("BLACK (%s)" % b_role)
        return "GAME_OVER:%s (CHECKMATE - %s wins!)" % (res, winner)
    if board.is_stalemate():
        return "GAME_OVER:%s (STALEMATE - Draw)" % res
    if board.is_insufficient_material():
        return "GAME_OVER:%s (INSUFFICIENT MATERIAL - Draw)" % res
    return "GAME_OVER:%s" % res


def match_legal_move(board, observed_occ, conf=None, preferred_promo=chess.QUEEN):
    if conf is None or len(conf) != 64:
        conf = [1.0] * 64

    def w_diff(occ_a, occ_b):
        return sum(c for a, b, c in zip(occ_a, occ_b, conf) if a != b and c >= 0.5)

    curr_err = w_diff(board_to_occ(board), observed_occ)
    unique_moves = {}
    for mv in list(board.legal_moves):
        key = (mv.from_square, mv.to_square)
        if key not in unique_moves or mv.promotion == preferred_promo:
            unique_moves[key] = mv

    best_err, second_err, best_mv = 999.0, 999.0, None
    for mv in unique_moves.values():
        board.push(mv)
        err = w_diff(board_to_occ(board), observed_occ)
        board.pop()
        if err < best_err:
            second_err, best_err, best_mv = best_err, err, mv
        elif err < second_err:
            second_err = err

    if (best_mv is not None and best_err <= 4.5
            and (best_err + 0.85) < curr_err
            and (best_err + 0.4) <= second_err):
        return best_mv, best_err, curr_err
    return None, best_err, curr_err


def move_to_robot_steps(board, move, graveyard_idx, graveyard_slots=16):
    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        k_from, k_to = chess.square_name(move.from_square), chess.square_name(move.to_square)
        if chess.square_file(move.to_square) == 6:
            r_from, r_to = chess.square_name(chess.square(7, rank)), chess.square_name(chess.square(5, rank))
        else:
            r_from, r_to = chess.square_name(chess.square(0, rank)), chess.square_name(chess.square(3, rank))
        return ["CASTLE %s %s %s %s" % (k_from, k_to, r_from, r_to)], graveyard_idx

    steps = []
    if board.is_capture(move):
        cap_sq = (chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square))
                  if board.is_en_passant(move) else move.to_square)
        gy = "graveyard-%d" % min(graveyard_idx, graveyard_slots - 1)
        graveyard_idx += 1
        steps.append("%s %s" % (chess.square_name(cap_sq), gy))

    src, dst = chess.square_name(move.from_square), chess.square_name(move.to_square)
    if move.promotion:
        steps.append("%s %s %s %s" % (src, dst, color_name(board.turn), PIECE_TYPE_NAME[move.promotion]))
    else:
        steps.append("%s %s" % (src, dst))
    return steps, graveyard_idx


class StockfishUCI(object):

    def __init__(self, path):
        self.proc = subprocess.Popen(
            [path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, universal_newlines=True, bufsize=1)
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
                raise RuntimeError("Stockfish exited unexpectedly")
            if line.strip().startswith(token):
                return line.strip()

    def best_move(self, board, movetime_ms=500):
        self._send("position fen %s" % board.fen())
        self._send("go movetime %d" % int(movetime_ms))
        uci = self._wait_for("bestmove").split()[1]
        return None if uci in ("(none)", "0000") else chess.Move.from_uci(uci)

    def quit(self):
        if self.proc.poll() is None:
            try:
                self._send("quit")
                self.proc.wait(timeout=2.0)
            except Exception:
                self.proc.kill()


class ChessEngineRealHW(object):

    def __init__(self):
        color_str = str(rospy.get_param("~robot_color", "auto")).lower()
        self.auto_side = (color_str == "auto")
        if self.auto_side:
            byaw = float(rospy.get_param("/chess_hw/board/board_yaw",
                                         rospy.get_param("/chess_sim/board/board_yaw", -1.5708)))
            self.robot_color = chess.BLACK if byaw > 0.0 else chess.WHITE
        else:
            self.robot_color = chess.WHITE if color_str == "white" else chess.BLACK

        self.engine_time = float(rospy.get_param("~engine_time", 0.5))
        self.graveyard_slots = int(rospy.get_param("/chess_hw/board/graveyard_slots", 16))
        self.hand_confirm_s = float(rospy.get_param("~hand_confirm_s", 2.0))
        self.hand_blob_thresh = int(rospy.get_param("~hand_blob_thresh", 6))

        self.lock = threading.Lock()
        self.board = chess.Board()
        self.graveyard_used = 0
        self.latest_occ = None
        self.latest_conf = [1.0] * 64
        self.pose_fresh = True
        self.candidate_mv = None
        self.candidate_since = 0.0
        self.turn_baseline_ply = -1
        self.turn_baseline_occ = None
        self.turn_baseline_err = 0.0
        self.stale_pose_streak = 0
        self._prev_live_occ = None
        self._persist_changed = set()
        self._persist_since = 0.0
        self._human_promo = chess.QUEEN

        self.sf = None
        sf_path = shutil.which("stockfish") or (
            "/usr/games/stockfish" if os.path.exists("/usr/games/stockfish") else None)
        if sf_path:
            try:
                self.sf = StockfishUCI(sf_path)
                rospy.loginfo("[real_hw/engine] Stockfish UCI active at %s", sf_path)
            except Exception as exc:
                rospy.logwarn("[real_hw/engine] Stockfish error (%s) -> alpha-beta fallback", exc)

        self.fen_pub = rospy.Publisher("/chess_engine/board_fen", String, queue_size=1, latch=True)
        self.status_pub = rospy.Publisher("/chess_engine/status", String, queue_size=1, latch=True)
        self.color_pub = rospy.Publisher("/chess_engine/robot_color", String, queue_size=1, latch=True)

        rospy.Subscriber("/chess_perception/occupancy", String, self._on_occ, queue_size=1)
        rospy.Subscriber("/chess_perception/confidence", Float32MultiArray, self._on_conf, queue_size=1)
        rospy.Subscriber("/chess_perception/pose_fresh", Bool, self._on_pose_fresh, queue_size=1)
        rospy.Subscriber("/chess_perception/detected_side", String, self._on_detected_side, queue_size=1)
        rospy.Subscriber("/chess_hw/human_promotion", String, self._on_human_promo, queue_size=1)

        rospy.Service("/chess_engine/check_human_move", Trigger, self._on_check_human)
        rospy.Service("/chess_engine/compute_robot_move", Trigger, self._on_compute_robot)
        rospy.Service("/chess_engine/reset_game", Trigger, self._on_reset)

        self._publish_state()
        rospy.loginfo("[real_hw/engine] Ready (robot=%s, hand_confirm=%.1fs, pure real RGB-D)",
                      color_name(self.robot_color).upper(), self.hand_confirm_s)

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

    def _on_human_promo(self, msg):
        pmap = {"q": chess.QUEEN, "r": chess.ROOK, "b": chess.BISHOP, "n": chess.KNIGHT}
        ch = msg.data.strip().lower()[:1]
        if ch in pmap:
            self._human_promo = pmap[ch]

    def _on_detected_side(self, msg):
        side = msg.data.strip().lower()
        if side not in ("white", "black"):
            return
        new_color = chess.WHITE if side == "white" else chess.BLACK
        with self.lock:
            if self.auto_side and len(self.board.move_stack) == 0 and new_color != self.robot_color:
                self.robot_color = new_color
                self.turn_baseline_ply = -1
                self._prev_live_occ = None
                self._publish_state()
                rospy.loginfo("[real_hw/engine] ArUco side locked -> Robot plays %s", side.upper())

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
            self._prev_live_occ = None
            self._persist_changed = set()
            self._persist_since = 0.0
            self._publish_state()
        return TriggerResponse(True, "Real match reset to start position")

    def _on_check_human(self, _req):
        with self.lock:
            if self.board.is_game_over():
                return TriggerResponse(False, game_over_summary(self.board, self.robot_color))
            if self.board.turn == self.robot_color:
                return TriggerResponse(False, "ROBOT_TURN")
            if self.latest_occ is None:
                return TriggerResponse(False, "NO_PERCEPTION")
            if not self.pose_fresh:
                self.stale_pose_streak += 1
                if self.stale_pose_streak >= 10:
                    self.stale_pose_streak = 0
                    return TriggerResponse(False, "LOW_CONFIDENCE (stale ArUco pose >10s -> side scan)")
                return TriggerResponse(False, "WAITING (pose_fresh=False %d/10)" % self.stale_pose_streak)
            self.stale_pose_streak = 0

            mv, err, curr_err = match_legal_move(
                self.board, self.latest_occ, self.latest_conf, preferred_promo=self._human_promo)

            ply = len(self.board.move_stack)
            if self.turn_baseline_ply != ply:
                if self._prev_live_occ is None:
                    self._prev_live_occ = self.latest_occ
                    return TriggerResponse(False, "WAITING (settling front baseline...)")
                diff = sum(1 for a, b, c in zip(self._prev_live_occ, self.latest_occ, self.latest_conf)
                           if a != b and c >= 0.5)
                self._prev_live_occ = self.latest_occ
                if diff > 1:
                    return TriggerResponse(False, "WAITING (settling front baseline, diff=%d...)" % diff)
                self.turn_baseline_ply = ply
                self.turn_baseline_occ = self.latest_occ
                self.turn_baseline_err = curr_err
                self._persist_changed = set()
                self._persist_since = 0.0
            elif curr_err < self.turn_baseline_err:
                self.turn_baseline_occ = self.latest_occ
                self.turn_baseline_err = curr_err

            # REAL HUMAN-HAND SAFETY GUARD: if > 6 squares suddenly changed, a human hand/arm is
            # over the board -> pause immediately until hand leaves the board!
            changed_set = {
                i for i, (a, b, c) in enumerate(zip(self.turn_baseline_occ, self.latest_occ, self.latest_conf))
                if a != b and c >= 0.5
            }
            if len(changed_set) > self.hand_blob_thresh:
                self.candidate_mv = None
                self._persist_changed = set()
                self._persist_since = 0.0
                return TriggerResponse(False, "WAITING (human hand over board: changed=%d -> waiting to clear)" %
                                       len(changed_set))

            if mv is None:
                self.candidate_mv = None
                low_cnt = sum(1 for c in self.latest_conf if c < 0.5)
                now = time.time()
                if len(changed_set) >= 1 and curr_err >= (self.turn_baseline_err + 0.8) and low_cnt >= 1:
                    common = (self._persist_changed & changed_set) if self._persist_changed else changed_set
                    if common:
                        if self._persist_since == 0.0:
                            self._persist_since = now
                        self._persist_changed = common
                        if (now - self._persist_since) >= 3.5:
                            self._persist_changed = set()
                            self._persist_since = 0.0
                            return TriggerResponse(False, "LOW_CONFIDENCE (occluded human move -> side scan)")
                    else:
                        self._persist_changed = changed_set
                        self._persist_since = now
                else:
                    self._persist_changed = set()
                    self._persist_since = 0.0
                return TriggerResponse(False, "WAITING (changed=%d, low=%d, err=%.2f, best_err=%.2f)" % (
                    len(changed_set), low_cnt, curr_err, err))

            now = time.time()
            if mv != self.candidate_mv:
                self.candidate_mv = mv
                self.candidate_since = now
                return TriggerResponse(False, "VERIFYING:%s" % mv.uci())
            if (now - self.candidate_since) < self.hand_confirm_s:
                return TriggerResponse(False, "VERIFYING:%s" % mv.uci())

            self.board.push(mv)
            self.candidate_mv = None
            self._prev_live_occ = None
            self._publish_state()
            rospy.loginfo("[real_hw/engine] Confirmed real human move: %s", mv.uci())
            return TriggerResponse(True, mv.uci())

    def _on_compute_robot(self, _req):
        with self.lock:
            if self.board.is_game_over():
                return TriggerResponse(False, game_over_summary(self.board, self.robot_color))
            if self.board.turn != self.robot_color:
                return TriggerResponse(False, "HUMAN_TURN")
            mv = None
            if self.sf is not None:
                try:
                    mv = self.sf.best_move(self.board, movetime_ms=int(self.engine_time * 1000))
                except Exception:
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
            rospy.loginfo("[real_hw/engine] Robot plays %s -> %s", mv.uci(), payload)
            return TriggerResponse(True, "%s|%s" % (mv.uci(), payload))

    def shutdown(self):
        if self.sf is not None:
            self.sf.quit()


if __name__ == "__main__":
    rospy.init_node("chess_engine_node_real_hw")
    node = ChessEngineRealHW()
    rospy.on_shutdown(node.shutdown)
    rospy.spin()
