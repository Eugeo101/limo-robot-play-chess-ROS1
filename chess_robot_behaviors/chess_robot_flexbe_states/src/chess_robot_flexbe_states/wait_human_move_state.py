#!/usr/bin/env python3
"""FlexBE State [chess_engine / move_detector]: Watch camera for Human (Black) move.

Active-Vision human-turn monitoring (100% pure vision, zero CLI signal!):
  1. Unlocks Human CLI while watching live RGB-D at observe_front.
  2. If a legal move is clearly visible -> confirms after 1.5 s and transitions to 'move_detected'.
  3. If no move is detected after `front_sweep_after` (6.0 s) at observe_front:
       - Performs a symmetric Active-Vision forward/back micro-sweep (+4 cm forward -> check -> -4 cm back -> check)
         to break thin pawn shadows right from observe_front.
       - If still no move detected AND occluded squares exist (low >= 1) -> escalates to
         'need_side_view' (multi-view probabilistic fusion across front + left + right!).
       - If all 64 squares are clearly visible (low == 0) -> resets the 6 s watch timer and keeps waiting.
  4. In post-fusion mode (allow_side=False, max_wait=6.0 s): evaluates the fused 8x8 probabilistic
     map immediately; if confirmed -> 'move_detected', else returns to observe_front.
"""
import re
import time

import rospy
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from flexbe_core import EventState, Logger


class WaitHumanMoveState(EventState):
    """
    Polls /chess_engine/check_human_move against live/fused DaBai RGB-D perception.

    -- poll_period        float   Seconds between perception checks [s].
    -- allow_side         bool    True at observe_front (unlocks Human CLI & runs active vision);
                                  False after multi-view fusion (evaluates fused grid, then returns).
    -- max_wait           float   Max seconds to wait in post-fusion mode before returning (0 = unlimited).
    -- front_sweep_after  float   Seconds of no detection at observe_front before front +4/-4 cm sweep [s].

    <= move_detected        Stable legal Black move confirmed -> robot computes & plays reply!
    <= need_side_view       Occlusion detected (or fused check timed out -> return to observe_front).
    <= game_over            Checkmate, stalemate, or draw reached.
    <= failed               Service error.
    """

    def __init__(self, poll_period=1.0, allow_side=True, max_wait=0.0, front_sweep_after=12.0):
        super(WaitHumanMoveState, self).__init__(
            outcomes=['move_detected', 'need_side_view', 'game_over', 'failed'])
        self._poll_period = float(poll_period)
        self._allow_side = bool(allow_side)
        self._max_wait = float(max_wait)
        self._front_sweep_after = float(front_sweep_after)
        self._turn_pub = rospy.Publisher('/chess_match/human_turn_ready', Bool, queue_size=1, latch=True)
        self._human_color = 'BLACK'
        rospy.Subscriber('/chess_engine/robot_color', String, self._on_robot_color, queue_size=1)
        self._enter_time = 0.0
        self._watch_since = 0.0
        self._cli_unlocked = False  # True only after arriving at observe_front & settling front baseline
        self._timer_started = False # 12 s watch timer starts strictly after CLI unlocks at observe_front
        self._sweep_stage = 0       # 0=watching, 1=nudged +4cm fwd, 2=nudged -4cm back
        self._last_low_cnt = 0
        self._err_streak = 0
        self._last_poll = 0.0
        self._last_status = ''
        self._proxy = None
        self._nudge_proxy = None

    def _on_robot_color(self, msg):
        s = msg.data.strip().lower()
        if s in ('white', 'black'):
            self._human_color = 'BLACK' if s == 'white' else 'WHITE'

    def on_enter(self, userdata):
        self._enter_time = time.time()
        self._watch_since = 0.0
        self._cli_unlocked = False
        self._timer_started = False
        self._sweep_stage = 0
        self._last_low_cnt = 0
        self._err_streak = 0
        self._last_poll = 0.0
        self._last_status = ''
        # Keep CLI locked until front baseline finishes settling at observe_front (then unlock + start timer!)
        self._turn_pub.publish(Bool(data=False))
        if self._allow_side:
            Logger.loginfo('[chess_engine/move_detector] At observe_front — settling camera baseline before unlocking Human (%s) CLI...' % self._human_color)
        else:
            Logger.loginfo('[chess_engine/move_detector] Evaluating fused multi-view board for Human (%s) move...' % self._human_color)

        try:
            rospy.wait_for_service('/chess_engine/check_human_move', timeout=10.0)
            self._proxy = rospy.ServiceProxy('/chess_engine/check_human_move', Trigger)
        except Exception as exc:
            Logger.logwarn('[chess_engine/move_detector] check_human_move unavailable: %s' % exc)
            self._proxy = None
        try:
            rospy.wait_for_service('/chess_manipulation/active_nudge', timeout=2.0)
            self._nudge_proxy = rospy.ServiceProxy('/chess_manipulation/active_nudge', Trigger)
        except Exception:
            self._nudge_proxy = None

    def on_exit(self, userdata):
        # Immediately lock Human CLI whenever leaving wait state
        self._turn_pub.publish(Bool(data=False))

    def execute(self, userdata):
        if self._proxy is None:
            return 'failed'
        now = time.time()
        if now - self._last_poll < self._poll_period:
            return None
        self._last_poll = now

        try:
            resp = self._proxy()
            self._err_streak = 0
        except Exception as exc:
            self._err_streak += 1
            Logger.logwarn('[chess_engine/move_detector] Service error (%d/3): %s' % (self._err_streak, exc))
            return 'failed' if self._err_streak >= 3 else None

        if resp.success:
            Logger.loginfo('[chess_engine/move_detector] Human move CONFIRMED from camera: %s -> Robot turn!' % resp.message)
            return 'move_detected'
        if resp.message.startswith('GAME_OVER'):
            Logger.loginfo('[chess_engine/move_detector] Game over: %s' % resp.message)
            return 'game_over'
        if resp.message.startswith('LOW_CONFIDENCE') and self._allow_side:
            Logger.loginfo('[chess_engine/move_detector] %s -> triggering multi-view side scan!' % resp.message)
            return 'need_side_view'

        # Track live occluded-square count; unlock Human CLI & start watch timer strictly AFTER
        # robot is parked at observe_front AND front baseline has settled!
        m_low = re.search(r'low=(\d+)', resp.message)
        if m_low:
            self._last_low_cnt = int(m_low.group(1))
        if 'settling front baseline' in resp.message or 'pose_fresh=False' in resp.message:
            if resp.message != self._last_status:
                self._last_status = resp.message
                Logger.loginfo('[chess_engine/move_detector] Status: %s' % resp.message)
            return None

        if self._allow_side and not self._cli_unlocked:
            self._cli_unlocked = True
            self._timer_started = True
            self._watch_since = now
            self._turn_pub.publish(Bool(data=True))
            Logger.loginfo('[chess_engine/move_detector] Baseline settled at observe_front -> Human CLI UNLOCKED (%.0fs timer started NOW!)' % self._front_sweep_after)

        if resp.message.startswith('VERIFYING'):
            self._watch_since = now  # candidate detected — let 1.5 s confirmation finish!

        # Log status changes cleanly without spamming
        if resp.message != self._last_status:
            self._last_status = resp.message
            Logger.loginfo('[chess_engine/move_detector] Status: %s' % resp.message)

        # Active-Vision timer at observe_front (only runs after _timer_started=True!)
        if self._allow_side and self._timer_started and self._front_sweep_after > 0.0:
            elapsed = now - self._watch_since
            if self._sweep_stage == 0 and elapsed >= self._front_sweep_after:
                if self._nudge_proxy is not None:
                    Logger.loginfo('[chess_engine/move_detector] %.0fs elapsed (low=%d) -> Active-Vision +4 cm forward peek...' % (
                        elapsed, self._last_low_cnt))
                    try:
                        n_resp = self._nudge_proxy()
                        Logger.loginfo('[chess_manipulation/base_driver] %s' % n_resp.message)
                    except Exception:
                        pass
                self._sweep_stage = 1
                self._watch_since = time.time()
                return None
            elif self._sweep_stage == 1 and elapsed >= 2.5:
                if self._nudge_proxy is not None:
                    Logger.loginfo('[chess_engine/move_detector] Active-Vision -4 cm back to observe_front...')
                    try:
                        n_resp = self._nudge_proxy()
                        Logger.loginfo('[chess_manipulation/base_driver] %s' % n_resp.message)
                    except Exception:
                        pass
                self._sweep_stage = 2
                self._watch_since = time.time()
                return None
            elif self._sweep_stage == 2 and elapsed >= 2.0:
                if self._last_low_cnt >= 1:
                    Logger.loginfo('[chess_engine/move_detector] Still occluded (low=%d) after front forward/back sweep -> launching multi-view left/right fusion!' % self._last_low_cnt)
                    return 'need_side_view'
                # All 64 squares clearly visible (low=0): human simply hasn't moved yet -> keep watching
                self._sweep_stage = 0
                self._watch_since = time.time()

        # In post-fusion mode (Wait_Human_Fused), don't stall forever if no move was detected yet
        if self._max_wait > 0.0 and (now - self._enter_time) >= self._max_wait:
            Logger.logwarn('[chess_engine/move_detector] No confirmed move after %.1fs on fused grid -> returning to observe_front' % self._max_wait)
            return 'need_side_view'
        return None
