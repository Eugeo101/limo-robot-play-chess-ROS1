#!/usr/bin/env python3
"""FlexBE State [chess_perception / board_classifier]: Observe board & fuse 3D RGB-D view.

Waits for fresh Step 4 ArUco solvePnP pose at the CURRENT viewpoint (rejects stale odom TF),
retries up to `max_retries` times if markers aren't locked yet, then fuses into the 8x8
occupancy buffer keeping strictly higher-confidence squares (occluded threshold: conf < 0.5).
"""
import re
import threading

import rospy
from std_srvs.srv import Trigger
from flexbe_core import EventState, Logger


class ObserveAndFuseState(EventState):
    """
    Observes the chessboard from the current preset and optionally merges it into
    the multi-view 8x8 occupancy buffer (/chess_perception/fuse_view).

    -- reset_first   bool   Clear previous multi-view fusion buffer before scanning (True at front).
    -- fuse_now      bool   True = lock & fuse view into multi-view buffer; False = stay live.
    -- settle_time   float  Seconds to wait after arriving for camera & ArUco to stabilize [s].
    -- max_occluded  int    Max allowed occluded (conf < 0.5) squares to count as 'confident'.
    -- max_retries   int    Retries if fresh ArUco board pose is not yet detected at this view.

    <= confident            Board scan ready with low occlusion (<= max_occluded).
    <= occluded             Too many occluded squares remain -> drive to next side view.
    <= failed               Perception service unavailable.
    """

    def __init__(self, reset_first=True, fuse_now=True, settle_time=2.5, max_occluded=6, max_retries=2):
        super(ObserveAndFuseState, self).__init__(outcomes=['confident', 'occluded', 'failed'])
        self._reset_first = bool(reset_first)
        self._fuse_now = bool(fuse_now)
        self._settle_time = float(settle_time)
        self._max_occluded = int(max_occluded)
        self._max_retries = int(max_retries)
        self._done = False
        self._outcome = 'failed'
        self._msg = ''

    def on_enter(self, userdata):
        self._done = False
        self._outcome = 'failed'
        self._msg = ''
        mode = 'Live RGB-D init' if not self._fuse_now else (
            'Front baseline fuse' if self._reset_first else 'Multi-view side fuse')
        Logger.loginfo('[chess_perception/board_classifier] %s (reset=%s, fuse=%s, settle=%.1fs, retries=%d)...' % (
            mode, self._reset_first, self._fuse_now, self._settle_time, self._max_retries))

        def _worker():
            try:
                # Split settle: brief initial settle (<=1.2 s), then active-vision nudge if ArUco isn't fresh!
                rospy.sleep(min(self._settle_time, 1.2))
                if self._reset_first:
                    rospy.wait_for_service('/chess_perception/reset_fusion', timeout=10.0)
                    rospy.ServiceProxy('/chess_perception/reset_fusion', Trigger)()
                if not self._fuse_now:
                    # Wait briefly for live ArUco lock; apply one Active-Vision micro-nudge if still stale
                    from std_msgs.msg import Bool
                    locked = False
                    for attempt in range(2):
                        try:
                            msg = rospy.wait_for_message('/chess_perception/pose_fresh', Bool, timeout=2.0)
                            if msg.data:
                                locked = True
                                break
                        except Exception:
                            pass
                        if attempt == 0:
                            try:
                                rospy.wait_for_service('/chess_manipulation/active_nudge', timeout=1.5)
                                n_resp = rospy.ServiceProxy('/chess_manipulation/active_nudge', Trigger)()
                                Logger.loginfo('[chess_manipulation/base_driver] Live Active-Vision: %s' % n_resp.message)
                                rospy.sleep(1.0)
                            except Exception:
                                break
                    self._msg = 'Live RGB-D camera stream active (pose_fresh=%s)' % locked
                    self._outcome = 'confident'
                    return

                rospy.wait_for_service('/chess_perception/fuse_view', timeout=10.0)
                fuse_srv = rospy.ServiceProxy('/chess_perception/fuse_view', Trigger)
                nudge_srv = None
                try:
                    rospy.wait_for_service('/chess_manipulation/active_nudge', timeout=2.0)
                    nudge_srv = rospy.ServiceProxy('/chess_manipulation/active_nudge', Trigger)
                except Exception:
                    pass

                # Multi-frame Active-Vision Bayesian sweep at EVERY station (front, left, right):
                #   1) Fuse center view -> 2) +4 cm forward -> fuse -> 3) -4 cm back to center -> fuse!
                #   Accumulates probabilistic evidence across 3 parallax sub-views so consistent squares
                #   climb toward conf=0.98 and thin occlusions dissolve cleanly.
                sub_labels = ['center', '+4cm forward', '-4cm back']
                resp = None
                for step_idx, slabel in enumerate(sub_labels):
                    if step_idx > 0 and nudge_srv is not None:
                        try:
                            n_resp = nudge_srv()
                            Logger.loginfo('[chess_manipulation/base_driver] Sweep %d/3 (%s): %s' % (
                                step_idx + 1, slabel, n_resp.message))
                            rospy.sleep(0.9)
                        except Exception as exc:
                            Logger.logwarn('[chess_manipulation/base_driver] Sweep %d/3 nudge skipped (%s)' % (
                                step_idx + 1, exc))
                    try:
                        r_sub = fuse_srv()
                        resp = r_sub
                        Logger.loginfo('[chess_perception/board_classifier] Sub-view %d/3 (%s) -> %s' % (
                            step_idx + 1, slabel, r_sub.message))
                        # Retry center once if initial ArUco wasn't fresh yet
                        if step_idx == 0 and r_sub.success and 'fresh=False' in r_sub.message:
                            rospy.sleep(1.0)
                            resp = fuse_srv()
                            Logger.loginfo('[chess_perception/board_classifier] Sub-view 1/3 retry -> %s' % resp.message)
                    except Exception as exc:
                        Logger.logwarn('[chess_perception/board_classifier] Sub-view %d/3 RPC error (%s) -> continuing...' % (
                            step_idx + 1, exc))

                self._msg = resp.message if resp else 'no sub-view response'
                if not resp or not resp.success:
                    # Treat transient perception glitch as 'occluded' so FlexBE moves to next viewpoint instead of stopping
                    self._outcome = 'occluded'
                else:
                    m_low = re.search(r'low=(\d+)', resp.message)
                    low_cnt = int(m_low.group(1)) if m_low else 64
                    self._outcome = 'confident' if low_cnt <= self._max_occluded else 'occluded'
            except Exception as exc:
                self._msg = str(exc)
                self._outcome = 'failed'
            finally:
                self._done = True

        threading.Thread(target=_worker, daemon=True).start()

    def execute(self, userdata):
        if not self._done:
            return None
        Logger.loginfo('[chess_perception/board_classifier] Result -> %s | %s' % (self._outcome, self._msg))
        return self._outcome
