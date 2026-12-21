#!/usr/bin/env python3
"""FlexBE State [chess_engine / stockfish]: Compute best White move & lock Human CLI."""
import threading

import chess
import rospy
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from flexbe_core import EventState, Logger

from robot_chess_sim.board_geometry import BoardGeometry


def _preset_for_label(label):
    """Mirror Step 6 geometric preset mapping (works for White, 180-deg Black & custom tables)."""
    try:
        g = BoardGeometry.from_dict(rospy.get_param('/chess_sim/board', {}))
        presets = rospy.get_param('/chess_sim/base_presets', g.compute_base_presets())
        return g.preset_for_location(label, presets=presets)
    except Exception:
        if label.startswith('graveyard-'):
            row = int(label.split('-')[1]) % 8
            return 'play_right_near' if row < 3 else ('play_right' if row < 5 else 'play_right_far')
        sq = chess.parse_square(label)
        f, r = chess.square_file(sq), chess.square_rank(sq)
        if f < 5:
            return 'play_left_near' if r < 3 else ('play_left' if r < 5 else 'play_left_far')
        return 'play_right_near' if r < 3 else ('play_right' if r < 5 else 'play_right_far')


def _format_steps_with_presets(steps_str):
    pretty = []
    for step in steps_str.split(';'):
        parts = step.strip().split()
        if parts and parts[0] == 'CASTLE' and len(parts) == 5:
            pretty.append('CASTLE (auto/human-assist: King %s->%s, Rook %s->%s)' % (
                parts[1], parts[2], parts[3], parts[4]))
        elif len(parts) >= 2:
            s_from, s_to = parts[0], parts[1]
            extra = (' [' + ' '.join(parts[2:]) + ']') if len(parts) > 2 else ''
            pretty.append('%s (%s) -> %s (%s)%s' % (
                s_from, _preset_for_label(s_from), s_to, _preset_for_label(s_to), extra))
    return ' ; '.join(pretty) if pretty else steps_str


class ComputeRobotMoveState(EventState):
    """
    Locks Human CLI, asks /chess_engine/compute_robot_move (Stockfish 11 UCI + alpha-beta
    fallback) for White's best move, and outputs Step 6 pick-and-place commands.

    #> move_uci     string  Chosen move in UCI format (e.g. 'e2e4').
    #> move_steps   string  Semicolon-separated pick-place commands (e.g. 'd5 graveyard-0;e4 d5').

    <= move_ready           Best move computed and ready to execute.
    <= game_over            Checkmate, stalemate, or draw reached.
    <= failed               Engine service error.
    """

    def __init__(self):
        super(ComputeRobotMoveState, self).__init__(
            outcomes=['move_ready', 'game_over', 'failed'],
            output_keys=['move_uci', 'move_steps'])
        self._turn_pub = rospy.Publisher('/chess_match/human_turn_ready', Bool, queue_size=1, latch=True)
        self._robot_color = 'WHITE'
        rospy.Subscriber('/chess_engine/robot_color', String, self._on_robot_color, queue_size=1)
        self._done = False
        self._outcome = 'failed'
        self._uci = ''
        self._steps = ''
        self._msg = ''

    def _on_robot_color(self, msg):
        if msg.data:
            self._robot_color = msg.data.strip().upper()

    def on_enter(self, userdata):
        self._done = False
        self._outcome = 'failed'
        self._uci = ''
        self._steps = ''
        self._msg = ''
        # Lock Human CLI during robot's turn
        self._turn_pub.publish(Bool(data=False))
        Logger.loginfo('[chess_engine/stockfish] Computing best %s move...' % self._robot_color)

        def _worker():
            try:
                rospy.wait_for_service('/chess_engine/compute_robot_move', timeout=15.0)
                srv = rospy.ServiceProxy('/chess_engine/compute_robot_move', Trigger)
                for attempt in range(1, 3):
                    try:
                        resp = srv()
                    except Exception as exc:
                        self._msg = str(exc)
                        Logger.logwarn('[chess_engine/stockfish] RPC error (%d/2): %s' % (attempt, exc))
                        rospy.sleep(0.5)
                        continue
                    self._msg = resp.message
                    if resp.success and '|' in resp.message:
                        self._uci, self._steps = resp.message.split('|', 1)
                        self._outcome = 'move_ready'
                        break
                    if resp.message.startswith('GAME_OVER'):
                        self._outcome = 'game_over'
                        break
                    Logger.logwarn('[chess_engine/stockfish] Attempt %d/2 failed (%s) -> retrying...' % (
                        attempt, resp.message))
                    rospy.sleep(0.5)
            except Exception as exc:
                self._msg = str(exc)
                self._outcome = 'failed'
            finally:
                self._done = True

        threading.Thread(target=_worker, daemon=True).start()

    def execute(self, userdata):
        if not self._done:
            return None
        if self._outcome == 'move_ready':
            userdata.move_uci = self._uci
            userdata.move_steps = self._steps
            Logger.loginfo('[chess_engine/stockfish] Best move: %s -> %s' % (
                self._uci, _format_steps_with_presets(self._steps)))
        elif self._outcome == 'game_over':
            Logger.loginfo('[chess_engine/stockfish] Match finished: %s' % self._msg)
        else:
            Logger.logwarn('[chess_engine/stockfish] Failed: %s' % self._msg)
        return self._outcome
