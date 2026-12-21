#!/usr/bin/env python3
"""FlexBE State [chess_manipulation / base_driver]: Drive LIMO Pro to a fixed preset.

Uses fused /odom (XY) + /limo/imu (yaw) via /chess_manipulation/go/<preset>.
Also locks Human CLI (/chess_match/human_turn_ready = False) while the base is driving.
"""
import threading

import rospy
from std_msgs.msg import Bool
from std_srvs.srv import Trigger
from flexbe_core import EventState, Logger


class DrivePresetState(EventState):
    """
    Drives the LIMO Pro mobile base to a fixed preset (observe_front, observe_left,
    observe_right, play_front, play_left, play_right) using Step 6 base_driver.

    -- preset   string  Preset name (e.g. 'observe_front', 'observe_left', 'observe_right').

    <= arrived          Base reached the target preset cleanly.
    <= failed           Service call failed or timed out.
    """

    def __init__(self, preset='observe_front'):
        super(DrivePresetState, self).__init__(outcomes=['arrived', 'failed'])
        self._preset = preset
        self._srv_name = '/chess_manipulation/go/%s' % preset
        self._turn_pub = rospy.Publisher('/chess_match/human_turn_ready', Bool, queue_size=1, latch=True)
        self._done = False
        self._ok = False
        self._msg = ''

    def on_enter(self, userdata):
        self._done = False
        self._ok = False
        self._msg = ''
        # Lock Human CLI while mobile base is driving
        self._turn_pub.publish(Bool(data=False))
        Logger.loginfo('[chess_manipulation/base_driver] Driving to preset "%s" (LiDAR + IMU + odom)...' % self._preset)

        def _worker():
            try:
                rospy.wait_for_service(self._srv_name, timeout=15.0)
                srv = rospy.ServiceProxy(self._srv_name, Trigger)
                # Retry preset drive up to 2 times on BOTH failed response and transient RPC error
                for attempt in range(1, 3):
                    try:
                        resp = srv()
                        self._ok = bool(resp.success)
                        self._msg = resp.message
                    except Exception as exc:
                        self._ok = False
                        self._msg = str(exc)
                    if self._ok:
                        break
                    Logger.logwarn('[chess_manipulation/base_driver] Drive "%s" attempt %d/2 failed (%s) -> retrying...' % (
                        self._preset, attempt, self._msg))
                    rospy.sleep(1.0)
            except Exception as exc:
                self._ok = False
                self._msg = str(exc)
            finally:
                self._done = True

        threading.Thread(target=_worker, daemon=True).start()

    def execute(self, userdata):
        if not self._done:
            return None
        if self._ok:
            Logger.loginfo('[chess_manipulation/base_driver] Arrived: %s' % self._msg)
            return 'arrived'
        Logger.logwarn('[chess_manipulation/base_driver] FAILED (%s): %s' % (self._preset, self._msg))
        return 'failed'
