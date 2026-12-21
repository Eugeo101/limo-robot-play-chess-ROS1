#!/usr/bin/env python3
"""Human Move CLI: execute a legal human (Black) chess move directly in Gazebo.

Validates legality strictly with python-chess. Automatically locks input while the
robot is moving (/chess_match/human_turn_ready). Illegal moves are rejected in the CLI
without changing Gazebo. Legal moves respawn the piece without notifying the robot so
the robot's DaBai RGB-D camera detects the move independently.

Usage:
    rosrun chess_engine human_cli.py e7e5
    rosrun chess_engine human_cli.py "e7 to e5"
    rosrun chess_engine human_cli.py          # interactive prompt mode
"""
import math
import re
import sys

import chess
import rospy
from gazebo_msgs.msg import ModelState, ModelStates
from gazebo_msgs.srv import DeleteModel, SetModelState, SpawnModel
from geometry_msgs.msg import Pose
from std_msgs.msg import Bool, String as RosString

from robot_chess_sim.board_geometry import BoardGeometry
from robot_chess_sim.piece_models import piece_sdf
from robot_chess_sim.pieces import PIECE_TYPE_NAME, color_name


def parse_move_text(text):
    """Accept 'e7e5', 'e7 to e5', 'e7-e5', 'e2e1q'."""
    cleaned = text.strip().lower()
    m = re.match(r"^([a-h][1-8])\s*(?:to|->|-)?\s*([a-h][1-8])([qrbn])?$", cleaned)
    if not m:
        return None
    return m.group(1) + m.group(2) + (m.group(3) or "")


def parse_move_list(text):
    """Parse 1 or 2 comma/semicolon-separated moves (e.g. 'e7e5' or 'e7e5, d7d5').

    Returns (moves_list, error_msg_or_None). Rejects > 2 moves or malformed entries upfront.
    """
    parts = [p.strip() for p in re.split(r"[,;]+", text.strip()) if p.strip()]
    if not parts:
        return [], "Empty input"
    if len(parts) > 2:
        return [], "Max 2 moves allowed at once (got %d). Enter 1 or 2 moves." % len(parts)
    parsed = []
    for raw in parts:
        uci = parse_move_text(raw)
        if not uci:
            return [], "Invalid move format '%s' (use e.g. 'e7e5' or 'e7 to e5'). Cancelled all." % raw
        parsed.append(uci)
    return parsed, None


class HumanMoveCLI(object):

    def __init__(self):
        self.g = BoardGeometry.from_dict(rospy.get_param("/chess_sim/board", {}))
        self.models = {}
        self.captured_count = rospy.get_param("/chess_cli/captured_count", 0)
        self.promo_count = rospy.get_param("/chess_cli/promo_count", 0)

        for srv in ("/gazebo/set_model_state", "/gazebo/delete_model", "/gazebo/spawn_sdf_model"):
            rospy.wait_for_service(srv, timeout=15)
        self.set_state = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)
        self.state_pub = rospy.Publisher("/gazebo/set_model_state", ModelState, queue_size=5)
        self.delete_model = rospy.ServiceProxy("/gazebo/delete_model", DeleteModel)
        self.spawn_model = rospy.ServiceProxy("/gazebo/spawn_sdf_model", SpawnModel)

        # Track FlexBE turn lock & auto-detected play side (/chess_engine/robot_color)
        self.robot_color = chess.BLACK if self.g.is_rotated_black else chess.WHITE
        self.human_turn_ready = None  # None if FlexBE is not running (standalone test mode)
        self.latest_engine_fen = None
        self.engine_status = ""
        rospy.Subscriber("/chess_match/human_turn_ready", Bool, self._on_turn_ready, queue_size=1)
        rospy.Subscriber("/chess_engine/board_fen", RosString, self._on_engine_fen, queue_size=1)
        rospy.Subscriber("/chess_engine/status", RosString, self._on_engine_status, queue_size=1)
        rospy.Subscriber("/chess_engine/robot_color", RosString, self._on_robot_color, queue_size=1)
        rospy.sleep(0.3)

        # Sync FEN from chess_engine_node if running, else fall back to /chess_cli/fen
        fen = self.latest_engine_fen or rospy.get_param("/chess_cli/fen", chess.STARTING_FEN)
        self.board = chess.Board(fen)
        self._refresh_models()

    @property
    def human_color(self):
        return chess.BLACK if self.robot_color == chess.WHITE else chess.WHITE

    @property
    def human_label(self):
        return "WHITE" if self.human_color == chess.WHITE else "BLACK"

    @property
    def robot_label(self):
        return "WHITE" if self.robot_color == chess.WHITE else "BLACK"

    def _on_robot_color(self, msg):
        s = msg.data.strip().lower()
        if s in ("white", "black"):
            self.robot_color = chess.WHITE if s == "white" else chess.BLACK

    def _on_turn_ready(self, msg):
        self.human_turn_ready = bool(msg.data)

    def _on_engine_fen(self, msg):
        if msg.data:
            self.latest_engine_fen = msg.data

    def _on_engine_status(self, msg):
        if msg.data:
            self.engine_status = msg.data

    def is_game_over(self):
        return self.engine_status.startswith("GAME_OVER") or self.board.is_game_over()

    def is_locked(self):
        """Return True if FlexBE is active and robot is still thinking/moving."""
        return (self.human_turn_ready is False) and (not self.is_game_over())

    def wait_until_unlocked(self):
        """Block cleanly in interactive mode while robot is still moving (unblocks immediately on GAME_OVER)."""
        if self.is_game_over():
            print("\n=== %s ===" % (self.engine_status or ("GAME_OVER:" + self.board.result())))
            return
        if not self.is_locked():
            return
        print("[Human CLI] LOCKED — Robot (%s) is currently playing/moving. Please wait..." % self.robot_label)
        rate = rospy.Rate(4)
        while not rospy.is_shutdown() and self.is_locked():
            rate.sleep()
        if self.is_game_over():
            print("\n=== %s ===" % (self.engine_status or ("GAME_OVER:" + self.board.result())))
            return
        if not rospy.is_shutdown():
            print("[Human CLI] UNLOCKED — Robot finished! Your turn (%s)." % self.human_label)

    def wait_for_next_human_turn(self, prev_fen=None):
        """Wait until the robot detects move 1, finishes its reply (engine FEN advances),
        AND FlexBE unlocks Human CLI for the NEXT Human turn."""
        if self.human_turn_ready is None:
            return
        print("[Human CLI] Waiting for robot (%s) to detect move 1 and play its reply..." % self.robot_label)
        rate = rospy.Rate(4)
        # Wait until BOTH: CLI is unlocked AND chess_engine actually advanced past prev_fen to human's next turn
        while not rospy.is_shutdown():
            if self.is_game_over():
                return
            if self.human_turn_ready is True:
                fen = self.latest_engine_fen
                if prev_fen is None or (fen and fen != prev_fen and chess.Board(fen).turn == self.human_color):
                    print("[Human CLI] UNLOCKED — Robot (%s) replied! Running queued 2nd move..." % self.robot_label)
                    return
            rate.sleep()

    def _refresh_models(self):
        msg = rospy.wait_for_message("/gazebo/model_states", ModelStates, timeout=25)
        self.models = {n: p for n, p in zip(msg.name, msg.pose)
                       if n.startswith(("white_", "black_"))}

    def _board_xy(self, pose):
        dx = pose.position.x - self.g.board_x
        dy = pose.position.y - self.g.board_y
        c, s = math.cos(self.g.board_yaw), math.sin(self.g.board_yaw)
        return c * dx + s * dy, -s * dx + c * dy

    def piece_at_square(self, sq):
        """Return Gazebo model name currently standing on chess.Square `sq`."""
        self._refresh_models()
        for name, pose in self.models.items():
            if abs(pose.position.z - self.g.board_z) > 0.02:
                continue
            found = self.g.square_at_board(*self._board_xy(pose))
            if found == sq:
                return name
        return None

    def _teleport(self, model_name, x, y, z):
        """Move a <static>true</static> Gazebo piece cleanly (delete + respawn).

        In Gazebo 11, SetModelState updates /gazebo/model_states but OGRE/camera sensors
        do not always redraw static models; delete + respawn updates physics, GUI, RGB & depth!
        """
        parts = model_name.split("_")
        if len(parts) >= 2 and parts[0] in ("white", "black"):
            color, ptype = parts[0], parts[1]
            # Use a fresh unique model name so Gazebo 11's async delete_model NEVER deletes the respawned piece!
            seq = int(rospy.get_param("/chess_cli/move_seq", 0)) + 1
            rospy.set_param("/chess_cli/move_seq", seq)
            new_name = "%s_%s_m%d" % (color, ptype, seq)

            self.delete_model(model_name=model_name)
            pose = Pose()
            pose.position.x = float(x)
            pose.position.y = float(y)
            pose.position.z = float(z)
            pose.orientation.w = 1.0
            resp = self.spawn_model(
                model_name=new_name,
                model_xml=piece_sdf(
                    new_name, color, ptype,
                    waist_diameter=self.g.piece_waist_diameter,
                    king_height=self.g.king_height,
                    rotated_black=self.g.is_rotated_black,
                ),
                robot_namespace="",
                initial_pose=pose,
                reference_frame="world",
            )
            if not resp.success:
                raise RuntimeError("Failed to respawn %s: %s" % (new_name, resp.status_message))
            return

        # Fallback for non-piece models
        st = ModelState()
        st.model_name = model_name
        st.reference_frame = "world"
        st.pose.position.x = float(x)
        st.pose.position.y = float(y)
        st.pose.position.z = float(z)
        st.pose.orientation.w = 1.0
        resp = self.set_state(model_state=st)
        if not resp.success:
            raise RuntimeError("Failed to move %s: %s" % (model_name, resp.status_message))

    def _move_to_offboard(self, model_name):
        """Human takes their captured piece off the board (clears board & robot lanes)."""
        self.captured_count += 1
        rospy.set_param("/chess_cli/captured_count", self.captured_count)
        resp = self.delete_model(model_name=model_name)
        if not resp.success:
            # Fallback: tuck far behind the human if delete fails
            self._teleport(model_name, 1.40, 0.20 + 0.03 * self.captured_count, 0.0)

    def _sync_board_from_gazebo(self):
        """If the robot made a move since our last CLI call, advance self.board to match."""
        self._refresh_models()
        occ = ["."] * 64
        for name, pose in self.models.items():
            if abs(pose.position.z - self.g.board_z) > 0.02:
                continue
            sq = self.g.square_at_board(*self._board_xy(pose))
            if sq is not None:
                occ[sq] = "w" if name.startswith("white_") else "b"
        gazebo_occ = "".join(occ)

        def board_occ(b):
            out = []
            for s in chess.SQUARES:
                pc = b.piece_at(s)
                out.append("." if pc is None else ("w" if pc.color == chess.WHITE else "b"))
            return "".join(out)

        if board_occ(self.board) == gazebo_occ:
            return
        # Check if 1 legal move (from the robot) transitions self.board -> gazebo_occ
        for mv in self.board.legal_moves:
            b2 = self.board.copy()
            b2.push(mv)
            if board_occ(b2) == gazebo_occ:
                print("[sync] Detected robot move %s on board" % mv.uci())
                self.board = b2
                rospy.set_param("/chess_cli/fen", self.board.fen())
                return

    def apply_move(self, raw_text):
        # Refuse move if robot is currently moving / thinking (prevents colliding with arm/vision!)
        if self.is_locked():
            print("[Human CLI] LOCKED — Robot (%s) is still moving! Wait until it finishes." % self.robot_label)
            return False

        # Re-sync latest board FEN from chess_engine_node before validating
        if self.latest_engine_fen:
            self.board = chess.Board(self.latest_engine_fen)
        self._sync_board_from_gazebo()
        if self.board.turn == self.robot_color and self.human_turn_ready is not None:
            print("[Human CLI] LOCKED — It is %s (robot)'s turn, not %s (human)'s turn." % (
                self.robot_label, self.human_label))
            return False
        uci = parse_move_text(raw_text)
        if not uci:
            print("INVALID FORMAT: '%s' (use e.g. 'e7e5' or 'e7 to e5')" % raw_text)
            return False

        # Auto-append queen promotion if pawn reaches last rank without suffix
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            print("INVALID MOVE: '%s'" % raw_text)
            return False

        if move not in self.board.legal_moves and len(uci) == 4:
            # Check if this is a pawn promotion — let Human choose q / r / b / n interactively!
            if chess.Move.from_uci(uci + "q") in self.board.legal_moves:
                promo_ch = "q"
                if sys.stdin.isatty():
                    try:
                        ans = input("Pawn promotion! Choose piece [q=Queen, r=Rook, b=Bishop, n=Knight] (default q): ").strip().lower()
                        if ans in ("q", "r", "b", "n"):
                            promo_ch = ans
                        elif ans in ("queen", "rook", "bishop", "knight"):
                            promo_ch = "n" if ans == "knight" else ans[0]
                    except (EOFError, KeyboardInterrupt):
                        promo_ch = "q"
                move = chess.Move.from_uci(uci + promo_ch)

        if move not in self.board.legal_moves:
            turn = "WHITE" if self.board.turn == chess.WHITE else "BLACK"
            sample = ", ".join(m.uci() for m in list(self.board.legal_moves)[:10])
            print("ILLEGAL MOVE: '%s' for %s! Sample legal moves: %s" % (uci, turn, sample))
            return False

        mover_name = self.piece_at_square(move.from_square)
        if not mover_name:
            print("ERROR: No Gazebo piece found on %s" % chess.square_name(move.from_square))
            return False

        # 1. Capture (normal or en passant): remove White piece cleanly BEFORE spawning Black piece on same square
        if self.board.is_capture(move):
            if self.board.is_en_passant(move):
                cap_sq = chess.square(chess.square_file(move.to_square),
                                      chess.square_rank(move.from_square))
            else:
                cap_sq = move.to_square
            victim = self.piece_at_square(cap_sq)
            if victim:
                self._move_to_offboard(victim)
                rospy.sleep(0.10)  # let Gazebo delete victim cleanly before placing attacker
                print("Captured %s -> removed from board" % victim)

        # 2. Move main piece (or directly replace pawn with chosen promoted piece — zero ghost pawn!)
        p_to = self.g.to_robot(*self.g.square_center_board(move.to_square), 0.0)
        if move.promotion:
            self.delete_model(model_name=mover_name)
            rospy.sleep(0.08)
            self.promo_count += 1
            rospy.set_param("/chess_cli/promo_count", self.promo_count)
            cname = color_name(self.board.turn)
            ptype = PIECE_TYPE_NAME[move.promotion]
            promo_letter = chess.piece_symbol(move.promotion)
            rospy.set_param("/chess_cli/last_promotion", promo_letter)
            new_name = "%s_%s_cli_promo_%d" % (cname, ptype, self.promo_count)
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = p_to[0], p_to[1], self.g.board_z
            pose.orientation.w = 1.0
            self.spawn_model(
                model_name=new_name,
                model_xml=piece_sdf(
                    new_name, cname, ptype,
                    waist_diameter=self.g.piece_waist_diameter,
                    king_height=self.g.king_height,
                    rotated_black=self.g.is_rotated_black,
                ),
                robot_namespace="", initial_pose=pose, reference_frame="world")
            print("Promoted %s -> %s (%s) on %s" % (
                mover_name, new_name, ptype.upper(), chess.square_name(move.to_square)))
        else:
            self._teleport(mover_name, p_to[0], p_to[1], self.g.board_z)

        # 3. Castling rook
        if self.board.is_castling(move):
            rank = chess.square_rank(move.from_square)
            if chess.square_file(move.to_square) == 6:  # kingside
                r_from, r_to = chess.square(7, rank), chess.square(5, rank)
            else:  # queenside
                r_from, r_to = chess.square(0, rank), chess.square(3, rank)
            rook_name = self.piece_at_square(r_from)
            if rook_name:
                p_rt = self.g.to_robot(*self.g.square_center_board(r_to), 0.0)
                self._teleport(rook_name, p_rt[0], p_rt[1], self.g.board_z)
                print("Castled rook %s: %s -> %s" % (
                    rook_name, chess.square_name(r_from), chess.square_name(r_to)))

        self.board.push(move)
        rospy.set_param("/chess_cli/fen", self.board.fen())
        if self.board.is_checkmate():
            winner = ("%s (Human)" % self.human_label) if self.board.turn == self.robot_color else (
                "%s (Robot)" % self.robot_label)
            print("OK: Moved %s (%s -> %s) | CHECKMATE! %s wins (%s)!" % (
                mover_name, chess.square_name(move.from_square),
                chess.square_name(move.to_square), winner, self.board.result()))
        elif self.board.is_game_over():
            print("OK: Moved %s (%s -> %s) | DRAW (%s)!" % (
                mover_name, chess.square_name(move.from_square),
                chess.square_name(move.to_square), self.board.result()))
        else:
            print("OK: Moved %s (%s -> %s) | next turn: %s" % (
                mover_name, chess.square_name(move.from_square),
                chess.square_name(move.to_square),
                "WHITE" if self.board.turn == chess.WHITE else "BLACK"))
        return True


def main():
    rospy.init_node("human_move_cli", anonymous=True)
    cli = HumanMoveCLI()
    args = rospy.myargv(argv=sys.argv)[1:]
    if args:
        ok = cli.apply_move(" ".join(args))
        return 0 if ok else 1

    sample_mv = "'e2e4' or 'e2e4, d2d4'" if cli.human_color == chess.WHITE else "'e7e5' or 'e7e5, d7d5'"
    print("[Human CLI] Ready! Side: Human = %s, Robot = %s." % (cli.human_label, cli.robot_label))
    print("[Human CLI] Enter 1 or 2 %s moves (e.g. %s), 'reset', or 'quit':" % (cli.human_label, sample_mv))
    queued_move = None
    queued_prev_fen = None
    while not rospy.is_shutdown():
        if queued_move is not None:
            cli.wait_for_next_human_turn(prev_fen=queued_prev_fen)
            if rospy.is_shutdown() or cli.is_game_over():
                break
            mv_next = queued_move
            queued_move = None
            queued_prev_fen = None
            print("[Human CLI] Running queued 2nd move: %s" % mv_next)
            if not cli.apply_move(mv_next):
                print("[Human CLI] Queued move '%s' failed/illegal -> cancelled! Enter 1 or 2 new move(s)." % mv_next)
            continue

        cli.wait_until_unlocked()
        if rospy.is_shutdown() or cli.is_game_over():
            break
        try:
            line = input("Human (%s) move [1 or 2]> " % cli.human_label).strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line or line in ("quit", "exit", "q"):
            break
        if line == "reset":
            queued_move = None
            rospy.set_param("/chess_cli/fen", chess.STARTING_FEN)
            rospy.set_param("/chess_cli/captured_count", 0)
            cli.board = chess.Board()
            cli.captured_count = 0
            print("[Human CLI] Reset CLI board state to start position.")
            continue

        moves, err = parse_move_list(line)
        if err:
            print("[Human CLI] %s" % err)
            continue

        # Execute move 1 immediately; if it fails, drop BOTH and re-prompt
        fen_before_m1 = cli.latest_engine_fen
        if not cli.apply_move(moves[0]):
            if len(moves) == 2:
                print("[Human CLI] Move 1 failed -> cancelled both [%s, %s]. Enter 1 or 2 new move(s)." % (
                    moves[0], moves[1]))
            continue

        if len(moves) == 2:
            queued_move = moves[1]
            queued_prev_fen = fen_before_m1
            print("[Human CLI] Queued 2nd move '%s' (will run automatically after %s replies if legal)." % (
                queued_move, cli.robot_label))
    return 0


if __name__ == "__main__":
    sys.exit(main())
