#!/usr/bin/env python3
"""FlexBE State [chess_perception / side_detector]: Auto-detect Robot play side from front ArUco IDs.

Called at match startup once the robot arrives at observe_front:
  - Front ArUco IDs [0, 1] (board yaw ~ -90 deg) -> Robot plays WHITE (moves 1st -> Compute_Robot_Move)
  - Front ArUco IDs [2, 3] (board yaw ~ +90 deg) -> Robot plays BLACK (Human = WHITE moves 1st -> Prepare_Live_View)

If ArUco markers are not immediately visible, performs one gentle Active-Vision +4/-4 cm
micro-sweep before falling back to /chess_engine/robot_color.
"""
import time

import rospy
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from flexbe_core import EventState, Logger


class DetectRobotSideState(EventState):
    """
    Listens to /chess_perception/detected_side (published by board_localizer.py from
    front ArUco markers) to decide whether Robot moves first (WHITE) or waits for Human (BLACK).

    -- timeout          float   Max seconds to wait for front ArUco side detection [s].

    <= robot_white              ArUco [0, 1] detected -> Robot = WHITE, moves first!
    <= robot_black              ArUco [2, 3] detected -> Robot = BLACK, waits for Human WHITE first!
    <= failed                   Neither ArUco nor engine side available.
    """

    def __init__(self, timeout=12.0):
        super(DetectRobotSideState, self).__init__(
            outcomes=['robot_white', 'robot_black', 'failed'])
        self._timeout = float(timeout)
        self._turn_pub = rospy.Publisher('/chess_match/human_turn_ready', Bool, queue_size=1, latch=True)
        self._detected_side = None
        self._engine_side = None
        self._enter_time = 0.0
        self._nudged = False
        self._nudge_proxy = None
        self._side_sub = rospy.Subscriber('/chess_perception/detected_side', String, self._on_side, queue_size=1)
        self._eng_sub = rospy.Subscriber('/chess_engine/robot_color', String, self._on_eng_side, queue_size=1)

    def _on_side(self, msg):
        s = msg.data.strip().lower()
        if s in ('white', 'black'):
            self._detected_side = s

    def _on_eng_side(self, msg):
        s = msg.data.strip().lower()
        if s in ('white', 'black'):
            self._engine_side = s

    def on_enter(self, userdata):
        self._detected_side = None
        self._enter_time = time.time()
        self._nudged = False
        self._turn_pub.publish(Bool(data=False))
        Logger.loginfo('[chess_perception/side_detector] Inspecting front ArUco markers at observe_front ([0,1]=WHITE, [2,3]=BLACK)...')
        try:
            rospy.wait_for_service('/chess_manipulation/active_nudge', timeout=1.5)
            self._nudge_proxy = rospy.ServiceProxy('/chess_manipulation/active_nudge', Trigger)
        except Exception:
            self._nudge_proxy = None

    def execute(self, userdata):
        if self._detected_side == 'white':
            Logger.loginfo('[chess_perception/side_detector] Front ArUco [0, 1] -> Robot = WHITE (moves first!) -> Compute_Robot_Move')
            return 'robot_white'
        if self._detected_side == 'black':
            Logger.loginfo('[chess_perception/side_detector] Front ArUco [2, 3] (180-deg board) -> Robot = BLACK (Human WHITE moves first!) -> Prepare_Live_View')
            return 'robot_black'

        elapsed = time.time() - self._enter_time
        # After 5 s without ArUco lock, perform one symmetric Active-Vision micro-nudge
        if not self._nudged and elapsed >= 5.0 and self._nudge_proxy is not None:
            self._nudged = True
            Logger.loginfo('[chess_perception/side_detector] No front ArUco yet after 5s -> Active-Vision +4/-4 cm peek...')
            try:
                self._nudge_proxy()
                rospy.sleep(0.6)
                if self._detected_side is None:
                    self._nudge_proxy()
            except Exception:
                pass
            return None

        if elapsed >= self._timeout:
            if self._engine_side in ('white', 'black'):
                Logger.logwarn('[chess_perception/side_detector] Front ArUco timed out after %.0fs -> falling back to configured side: Robot = %s' % (
                    self._timeout, self._engine_side.upper()))
                return 'robot_white' if self._engine_side == 'white' else 'robot_black'
            Logger.logwarn('[chess_perception/side_detector] Failed to detect play side after %.0fs!' % self._timeout)
            return 'failed'
        return None
