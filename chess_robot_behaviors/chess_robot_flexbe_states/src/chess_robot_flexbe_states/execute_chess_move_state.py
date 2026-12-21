#!/usr/bin/env python3
"""FlexBE State [chess_manipulation / pick_place]: Execute MoveIt pick-and-place steps.

Keeps Human CLI locked while the robot drives to play_left / play_right and moves the arm.
"""
import threading
import time

import rospy
from std_msgs.msg import Bool, String
from flexbe_core import EventState, Logger


class ExecuteChessMoveState(EventState):
    """
    Sends semicolon-separated pick-and-place steps (e.g. 'd5 graveyard-0;e4 d5')
    one by one to Step 6 pick_place_node (/chess_manipulation/move_cmd) and waits
    for each /chess_manipulation/move_result confirmation.

    ># move_steps   string  Semicolon-separated '<from> <to> [color type]' commands.

    <= done                 All pick-and-place steps completed cleanly.
    <= failed               Manipulation failed or timed out.
    """

    def __init__(self, step_timeout=600.0):
        super(ExecuteChessMoveState, self).__init__(
            outcomes=['done', 'failed'],
            input_keys=['move_steps'])
        self._timeout = float(step_timeout)
        self._cmd_pub = rospy.Publisher('/chess_manipulation/move_cmd', String, queue_size=5)
        self._turn_pub = rospy.Publisher('/chess_match/human_turn_ready', Bool, queue_size=1, latch=True)
        self._done = False
        self._ok = False
        self._msg = ''
        self._step_event = threading.Event()
        self._step_result = ''
        self._expected_tag = ''
        self._active = False
        self._waiting = False
        self._last_activity = 0.0
        rospy.Subscriber('/chess_manipulation/move_result', String, self._on_result, queue_size=5)
        rospy.Subscriber('/chess_manipulation/progress', String, self._on_progress, queue_size=20)

    def _on_progress(self, msg):
        if self._active:
            self._last_activity = time.time()
            Logger.loginfo('[chess_manipulation/pick_place]   -> %s' % msg.data)

    def _on_result(self, msg):
        # Accept ONLY a result matching the exact current step '<from>-><to>' (never stale echoes!)
        if not self._waiting or self._step_event.is_set():
            return
        data = msg.data.strip()
        if self._expected_tag and self._expected_tag not in data and not data.startswith('FAIL:'):
            Logger.logwarn('[chess_manipulation/pick_place] Ignoring stale move_result "%s" (expecting %s)' % (
                data, self._expected_tag))
            return
        self._step_result = data
        self._step_event.set()

    def on_enter(self, userdata):
        self._done = False
        self._ok = False
        self._msg = ''
        self._active = True
        self._turn_pub.publish(Bool(data=False))
        raw = str(userdata.move_steps or '').strip()
        steps = [s.strip() for s in raw.split(';') if s.strip()]
        Logger.loginfo('[chess_manipulation/pick_place] Executing %d step(s): %s (Human CLI LOCKED)' % (
            len(steps), steps))

        def _worker():
            try:
                t0 = time.time()
                while not rospy.is_shutdown() and self._cmd_pub.get_num_connections() == 0:
                    if time.time() - t0 > 15.0:
                        self._msg = 'pick_place_node not subscribed to /chess_manipulation/move_cmd'
                        return
                    time.sleep(0.2)

                for i, step in enumerate(steps, 1):
                    step_ok = False
                    s_parts = step.split()
                    if s_parts and s_parts[0] == 'CASTLE' and len(s_parts) == 5:
                        expected_tag = 'CASTLE->%s%s' % (s_parts[1], s_parts[2])
                    else:
                        expected_tag = ('%s->%s' % (s_parts[0], s_parts[1])) if len(s_parts) >= 2 else ''
                    for attempt in range(1, 3):
                        self._step_event.clear()
                        self._step_result = ''
                        self._expected_tag = expected_tag
                        self._last_activity = time.time()
                        self._waiting = True
                        Logger.loginfo('[chess_manipulation/pick_place] Step %d/%d (try %d/2) -> "%s" (driving + MoveIt)...' % (
                            i, len(steps), attempt, step))
                        self._cmd_pub.publish(String(data=step))
                        # Activity-based watchdog: only times out if NO progress arrives for step_timeout s
                        # (so MoveIt retries at low Gazebo RTF never prematurely stop the FlexBE behavior!)
                        while not rospy.is_shutdown() and not self._step_event.wait(timeout=1.0):
                            if (time.time() - self._last_activity) >= self._timeout:
                                break
                        self._waiting = False
                        if not self._step_event.is_set():
                            self._msg = 'Timed out after %.0fs idle waiting for /chess_manipulation/move_result' % self._timeout
                            continue
                        if self._step_result.startswith('OK'):
                            step_ok = True
                            break
                        self._msg = self._step_result
                        Logger.logwarn('[chess_manipulation/pick_place] Step %d/%d attempt %d/2 failed (%s) -> retrying...' % (
                            i, len(steps), attempt, self._step_result))
                        time.sleep(1.0)
                    if not step_ok:
                        return
                    Logger.loginfo('[chess_manipulation/pick_place] Step %d/%d complete: %s' % (
                        i, len(steps), self._step_result))
                self._ok = True
                self._msg = 'All %d step(s) OK' % len(steps)
            except Exception as exc:
                self._msg = str(exc)
            finally:
                self._active = False
                self._done = True

        threading.Thread(target=_worker, daemon=True).start()

    def on_exit(self, userdata):
        self._active = False

    def execute(self, userdata):
        if not self._done:
            return None
        if self._ok:
            Logger.loginfo('[chess_manipulation/pick_place] Done: %s' % self._msg)
            return 'done'
        Logger.logwarn('[chess_manipulation/pick_place] FAILED: %s' % self._msg)
        return 'failed'
