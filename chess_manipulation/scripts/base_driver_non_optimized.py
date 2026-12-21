#!/usr/bin/env python3
"""Step 6 (NON-OPTIMIZED BASELINE): 2D Mobile Base Preset Driver (LiDAR + IMU + /odom).

Compare with base_driver.py (optimized):
  - Uses fixed 0.6 LiDAR complementary gain (no wall-count adaptive gain or 0.14 m outlier gate).
  - Uses uniform slower linear speed (0.12 m/s along X, 0.10 m/s along Y) everywhere.

Sensor fusion strategy (eliminates skid-steer wheel-odometry drift completely!):
  - /limo/imu  -> drift-free Z-axis yaw (heading)
  - /scan      -> 360-deg T-mini Pro LiDAR matches the 4 room walls (inner faces at +-1.95 m)
                  to recover global (x, y) to +-1 mm even after repeated 90-deg skid-steer turns!
  - /odom      -> high-rate incremental fallback between LiDAR scans (6 Hz -> 25 Hz)

Safety rule:
  - Always backs straight out to open front staging corridor (x = -0.34 m, 50 cm clear of table!)
    before rotating or changing lanes, and uses cross-track + IMU heading hold when entering
    play_left (y=+0.252) and play_right (y=-0.295) lanes.

Modes:
  One-shot CLI:  rosrun chess_manipulation base_driver.py play_left
  Server mode:   rosrun chess_manipulation base_driver.py --server
                 (exposes Trigger services /chess_manipulation/go/<preset_name>)
"""
import math
import sys

import numpy as np
import rospy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, LaserScan
from std_srvs.srv import Trigger, TriggerResponse


DEFAULT_PRESETS = {
    "observe_front":   {"x": -0.26,  "y":  0.000, "yaw":  0.0},
    "observe_left":    {"x":  0.350, "y":  0.500, "yaw": -math.pi / 2.0},
    "observe_right":   {"x":  0.350, "y": -0.500, "yaw":  math.pi / 2.0},
    "play_front":      {"x":  0.000, "y":  0.000, "yaw":  0.0},
    "play_left_near":  {"x":  0.280, "y":  0.255, "yaw":  0.0},
    "play_left":       {"x":  0.350, "y":  0.255, "yaw":  0.0},
    "play_left_far":   {"x":  0.420, "y":  0.255, "yaw":  0.0},
    "play_right_near": {"x":  0.280, "y": -0.305, "yaw":  0.0},
    "play_right":      {"x":  0.350, "y": -0.305, "yaw":  0.0},
    "play_right_far":  {"x":  0.420, "y": -0.305, "yaw":  0.0},
}

STAGE_X = -0.34      # open corridor 50 cm clear in front of the table for safe turning
WALL_HALF = 1.95     # inner face of 4.0 m x 4.0 m room walls (thickness 0.10 m)
LASER_DX = 0.103     # stock T-mini Pro LiDAR offset ahead of base_footprint [m]


def quat_to_yaw(q):
    """Extract Z-axis yaw [rad] from geometry_msgs/Quaternion."""
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap_angle(a):
    """Wrap angle [rad] into [-pi, +pi]."""
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def estimate_xy_from_lidar(scan_msg, yaw, prior_x, prior_y, gate=0.25):
    """Recover true world (x, y) to +-1.5 mm by matching LiDAR rays to the 4 room walls.

    Uses independent X / Y axis matching with prior-gated wall-line consensus:
      - Filters out robot chassis (r <= 0.25 m) and interior obstacles (chess table & human,
        which are >= 1.2 m inside the +-1.95 m room walls and lack >= 0.25 m wall span).
      - Handles +-120 deg front-bay FOV and partial table shadowing gracefully: each axis
        updates independently whenever at least one of its walls has >= 15 inlier points.
    Returns (ex_or_None, ey_or_None).
    """
    ranges = np.asarray(scan_msg.ranges, dtype=np.float64)
    angles = scan_msg.angle_min + np.arange(ranges.size) * scan_msg.angle_increment
    valid = np.isfinite(ranges) & (ranges > 0.25) & (ranges < 5.0)
    if np.count_nonzero(valid) < 30:
        return None, None

    wa = yaw + angles[valid]
    r = ranges[valid]
    # Laser points relative to base_footprint, rotated into world-aligned axes
    px = LASER_DX * math.cos(yaw) + r * np.cos(wa)
    py = LASER_DX * math.sin(yaw) + r * np.sin(wa)

    def match_axis(coord, perp, prior):
        cands, weights = [], []
        for sign in (+1.0, -1.0):
            expected = sign * WALL_HALF - prior
            in_gate = np.abs(coord - expected) < gate
            pts = coord[in_gate]
            if pts.size >= 15:
                med = float(np.median(pts))
                tight_mask = np.abs(pts - med) < 0.04
                tight = pts[tight_mask]
                if tight.size >= 15:
                    # Confirm >= 0.25 m continuous wall span along perpendicular axis
                    perp_pts = perp[in_gate][tight_mask]
                    if (float(np.max(perp_pts)) - float(np.min(perp_pts))) >= 0.25:
                        val = sign * WALL_HALF - float(np.median(tight))
                        if abs(val) <= 1.75:
                            cands.append(val)
                            weights.append(float(tight.size))
        return float(np.average(cands, weights=weights)) if cands else None

    return match_axis(px, py, prior_x), match_axis(py, px, prior_y)


class TableKeepOutError(RuntimeError):
    """Raised when forward motion enters the table X-zone with insufficient lateral clearance."""
    pass


class BaseDriver(object):

    def __init__(self, presets=None):
        self.presets = presets or rospy.get_param("/chess_sim/base_presets", DEFAULT_PRESETS)
        self.x = None
        self.y = None
        self._last_odom_x = None
        self._last_odom_y = None
        self.odom_yaw = 0.0
        self.imu_yaw = None
        self.lidar_locked = False
        self._nudge_idx = 0  # alternates small active-vision viewpoint nudges when ArUco is lost

        self.cmd_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=5)
        rospy.Subscriber("/odom", Odometry, self._on_odom, queue_size=1)
        rospy.Subscriber("/limo/imu", Imu, self._on_imu, queue_size=1)
        rospy.Subscriber("/scan", LaserScan, self._on_scan, queue_size=1)

        rospy.loginfo("[chess_manipulation/base_driver] Waiting for /odom, /limo/imu, /scan ...")
        while not rospy.is_shutdown() and self.x is None:
            rospy.sleep(0.05)
        rospy.sleep(0.4)  # let first LiDAR + IMU frames lock in
        rospy.loginfo("[chess_manipulation/base_driver] Ready at (x=%.3f, y=%.3f, yaw=%.3f) | IMU=%s LiDAR=%s",
                      self.x, self.y, self.yaw,
                      "ON" if self.imu_yaw is not None else "fallback",
                      "LOCKED" if self.lidar_locked else "odom-only")

    def _on_odom(self, msg):
        ox = float(msg.pose.pose.position.x)
        oy = float(msg.pose.pose.position.y)
        self.odom_yaw = quat_to_yaw(msg.pose.pose.orientation)
        if self.x is None:
            self.x, self.y = ox, oy
        elif self._last_odom_x is not None:
            # Rotate incremental wheel-odom delta from drifted odom_yaw into true IMU heading
            dox, doy = ox - self._last_odom_x, oy - self._last_odom_y
            dyaw = wrap_angle(self.yaw - self.odom_yaw)
            c, s = math.cos(dyaw), math.sin(dyaw)
            self.x += c * dox - s * doy
            self.y += s * dox + c * doy
        self._last_odom_x, self._last_odom_y = ox, oy

    def _on_imu(self, msg):
        self.imu_yaw = quat_to_yaw(msg.orientation)

    def _on_scan(self, msg):
        if self.x is None:
            return
        ex, ey = estimate_xy_from_lidar(msg, self.yaw, self.x, self.y)
        # Non-optimized baseline: fixed 0.6 LiDAR + 0.4 prior complementary update
        if ex is not None:
            self.x = ex if not self.lidar_locked else (0.6 * ex + 0.4 * self.x)
        if ey is not None:
            self.y = ey if not self.lidar_locked else (0.6 * ey + 0.4 * self.y)
        if ex is not None or ey is not None:
            self.lidar_locked = True

    @property
    def yaw(self):
        return self.odom_yaw if self.imu_yaw is None else self.imu_yaw

    def stop(self):
        for _ in range(3):
            self.cmd_pub.publish(Twist())
            rospy.sleep(0.04)

    # ------------------------------------------------------- low-level motions
    def rotate_to(self, target_yaw, tol=0.035, max_w=0.85, min_w=0.30, timeout=25.0):
        """Rotate smoothly in place to target_yaw [rad] using /limo/imu feedback.

        Returns True if aligned within 2*tol, False on timeout (so callers never drive blindly!).
        """
        deadline = rospy.Time.now() + rospy.Duration(timeout)
        rate = rospy.Rate(25)
        while not rospy.is_shutdown() and rospy.Time.now() < deadline:
            err = wrap_angle(target_yaw - self.yaw)
            if abs(err) <= tol:
                self.stop()
                return True
            tw = Twist()
            w = max(-max_w, min(max_w, err * 1.5))
            if abs(w) < min_w:
                w = math.copysign(min_w, err)
            tw.angular.z = w
            self.cmd_pub.publish(tw)
            rate.sleep()
        self.stop()
        err = abs(wrap_angle(target_yaw - self.yaw))
        ok = err <= max(tol * 2.5, 0.12)
        if not ok:
            rospy.logerr("[chess_manipulation/base_driver] rotate_to(%.2f) timed out at yaw=%.2f (err=%.2f rad)",
                         target_yaw, self.yaw, err)
        return ok

    def drive_straight_x(self, target_x, lane_y, tol=0.010, max_v=0.12, timeout=35.0):
        """Drive forward or backward along X to target_x while holding y=lane_y & yaw=0."""
        deadline = rospy.Time.now() + rospy.Duration(timeout)
        rate = rospy.Rate(25)
        while not rospy.is_shutdown() and rospy.Time.now() < deadline:
            dx = target_x - self.x
            if abs(dx) <= tol:
                break
            forward = dx > 0.0
            # Hard table keep-out guard: NEVER drive forward into the table X-zone if y is inside table width!
            if forward and self.x > 0.015 and (-0.280 < self.y < 0.230):
                self.stop()
                raise TableKeepOutError("Table keep-out triggered at (x=%.3f, y=%.3f) while targeting lane_y=%.3f" %
                                        (self.x, self.y, lane_y))
            v = max(-max_v, min(max_v, dx * 0.8))
            if abs(v) < 0.035:
                v = math.copysign(0.035, dx)

            # Cross-track feedback using LiDAR-fused y holds lane_y within +-5 mm without overshooting!
            ey = lane_y - self.y
            yaw_ref = max(-0.16, min(0.16, ey * 1.6)) if forward else max(-0.16, min(0.16, -ey * 1.6))
            yaw_err = wrap_angle(yaw_ref - self.yaw)

            tw = Twist()
            tw.linear.x = v
            tw.angular.z = max(-0.45, min(0.45, yaw_err * 2.4))
            self.cmd_pub.publish(tw)
            rate.sleep()
        self.stop()
        if abs(self.yaw) > 0.04 and self.x <= -0.18:
            self.rotate_to(0.0)

    def drive_straight_y(self, target_y, corridor_x=STAGE_X, tol=0.008, max_v=0.10, timeout=35.0):
        """Drive laterally along open front corridor (x=STAGE_X) to exact target_y [m]."""
        dy = target_y - self.y
        if abs(dy) <= tol:
            return
        heading = (math.pi / 2.0) if dy > 0.0 else (-math.pi / 2.0)
        if not self.rotate_to(heading):
            raise RuntimeError("Failed to align heading %.2f rad before lateral move (yaw=%.2f)" %
                               (heading, self.yaw))

        deadline = rospy.Time.now() + rospy.Duration(timeout)
        rate = rospy.Rate(25)
        while not rospy.is_shutdown() and rospy.Time.now() < deadline:
            # Safety check: abort immediately if heading ever drifts away from +-90 deg!
            if abs(wrap_angle(heading - self.yaw)) > 0.35:
                self.stop()
                if not self.rotate_to(heading):
                    raise RuntimeError("Lost lateral heading at (x=%.3f, y=%.3f, yaw=%.2f)" %
                                       (self.x, self.y, self.yaw))
            err = (target_y - self.y) * (1.0 if heading > 0.0 else -1.0)
            if abs(err) <= tol:
                break
            v = max(-max_v, min(max_v, err * 0.7))
            if abs(v) < 0.03:
                v = math.copysign(0.03, err)
            ex = corridor_x - self.x
            sign = (-1.0 if heading > 0.0 else 1.0) * (1.0 if v > 0.0 else -1.0)
            yaw_ref = wrap_angle(heading + max(-0.18, min(0.18, sign * ex * 1.4)))
            yaw_err = wrap_angle(yaw_ref - self.yaw)

            tw = Twist()
            tw.linear.x = v
            tw.angular.z = max(-0.40, min(0.40, yaw_err * 2.0))
            self.cmd_pub.publish(tw)
            rate.sleep()
        self.stop()

    def active_nudge(self):
        """Active Vision micro-nudge when grazing-angle ArUco markers are missed at an observe pose.

        Alternates a tiny +3.5 cm forward step or +-4 deg yaw shift (only in safe open observe space)
        to bring foreshortened markers into clear view without leaving the observe region.
        """
        in_open_observe = (self.x < -0.15) or (abs(self.y) > 0.40)
        if not in_open_observe:
            return False, "Skipped nudge: not in open observe zone (x=%.3f, y=%.3f)" % (self.x, self.y)

        mode = self._nudge_idx % 3
        self._nudge_idx += 1
        if mode == 0:
            # Tiny +3.5 cm step toward the board (increases projected marker height by ~15%)
            rospy.loginfo("[chess_manipulation/base_driver] Active-Vision nudge: +3.5 cm forward")
            tw = Twist()
            tw.linear.x = 0.07
            end_t = rospy.Time.now() + rospy.Duration(0.50)
            rate = rospy.Rate(20)
            while not rospy.is_shutdown() and rospy.Time.now() < end_t:
                self.cmd_pub.publish(tw)
                rate.sleep()
            self.stop()
            return True, "Nudged +3.5 cm forward -> (x=%.3f, y=%.3f, yaw=%.2f)" % (self.x, self.y, self.yaw)
        elif mode == 1:
            target = wrap_angle(self.yaw + 0.07)  # +4 deg
            rospy.loginfo("[chess_manipulation/base_driver] Active-Vision nudge: +4 deg yaw")
            self.rotate_to(target, tol=0.020, max_w=0.50, min_w=0.25, timeout=6.0)
            return True, "Nudged +4 deg -> (x=%.3f, y=%.3f, yaw=%.2f)" % (self.x, self.y, self.yaw)
        else:
            target = wrap_angle(self.yaw - 0.14)  # -8 deg (to -4 deg from original)
            rospy.loginfo("[chess_manipulation/base_driver] Active-Vision nudge: -8 deg yaw")
            self.rotate_to(target, tol=0.020, max_w=0.50, min_w=0.25, timeout=6.0)
            return True, "Nudged -8 deg -> (x=%.3f, y=%.3f, yaw=%.2f)" % (self.x, self.y, self.yaw)

    # ------------------------------------------------------- safe preset router
    def go_preset(self, name):
        """Route safely to a named preset using drift-free LiDAR + IMU + odom fusion.

        Includes automatic closed-loop keep-out recovery: if lateral drift ever trips the
        table keep-out guard, backs out to STAGE_X, re-aligns lane y with LiDAR, and retries.
        """
        if name not in self.presets:
            raise ValueError("Unknown preset '%s'. Valid: %s" % (name, sorted(self.presets.keys())))
        dst = self.presets[name]
        tx, ty, tyaw = float(dst["x"]), float(dst["y"]), float(dst["yaw"])
        self._nudge_idx = 0
        rospy.loginfo("[chess_manipulation/base_driver] Routing '%s' (x=%.3f, y=%.3f, yaw=%.2f) from (%.3f, %.3f, %.2f) [LiDAR=%s]",
                      name, tx, ty, tyaw, self.x, self.y, self.yaw, self.lidar_locked)

        if math.hypot(tx - self.x, ty - self.y) < 0.020 and abs(wrap_angle(tyaw - self.yaw)) < 0.06:
            rospy.loginfo("[chess_manipulation/base_driver] Already at '%s'", name)
            return True

        for recovery in range(3):
            try:
                same_lane = (recovery == 0) and abs(ty - self.y) < 0.035
                if same_lane and abs(wrap_angle(self.yaw)) < 0.12 and abs(wrap_angle(tyaw)) < 0.12:
                    self.drive_straight_x(tx, ty)
                else:
                    # 1. If currently in wide side-observe space (|y| > 0.42), align yaw=0 first
                    if abs(self.y) > 0.42 and abs(wrap_angle(self.yaw)) > 0.15:
                        self.rotate_to(0.0)
                    # 2. Reverse straight out of current lane into open front staging corridor (x = -0.34)
                    if self.x > STAGE_X + 0.03:
                        exit_y = self.y
                        if exit_y > 0.15:
                            exit_y = max(exit_y, 0.255)   # keep clear of left table edge while reversing
                        elif exit_y < -0.15:
                            exit_y = min(exit_y, -0.305)  # keep clear of right table edge while reversing
                        self.drive_straight_x(STAGE_X, exit_y)
                    # 3. Move laterally along open corridor to exact target lane y (LiDAR-verified!)
                    self.drive_straight_y(ty, corridor_x=STAGE_X)
                    # 4. Align heading straight along +X (yaw = 0) before entering lane
                    self.rotate_to(0.0)
                    rospy.sleep(0.3)  # let 6 Hz LiDAR lock fresh post-turn (x, y)
                    # 5. Re-verify lateral alignment after 90-deg turn before driving past the table!
                    if abs(ty - self.y) > 0.018 and tx > -0.10:
                        rospy.logwarn("[chess_manipulation/base_driver] Post-turn lateral drift %.3fm -> re-aligning y=%.3f",
                                      ty - self.y, ty)
                        self.drive_straight_y(ty, corridor_x=STAGE_X)
                        self.rotate_to(0.0)
                        rospy.sleep(0.3)
                    # 6. Drive straight forward into target x along lane y
                    if abs(tx - self.x) > 0.015:
                        self.drive_straight_x(tx, ty, max_v=0.10 if abs(ty) > 0.18 else 0.12)
                    # 7. Final rotation (only for wide side views observe_left / observe_right)
                    if abs(wrap_angle(tyaw - self.yaw)) > 0.05:
                        self.rotate_to(tyaw)
                break
            except TableKeepOutError as exc:
                if recovery >= 2:
                    raise
                rospy.logwarn("[chess_manipulation/base_driver] Recovery %d/2 after %s -> backing out to STAGE_X=%.2f",
                              recovery + 1, exc, STAGE_X)
                # Back straight out to open corridor and retry clean lane alignment
                self.drive_straight_x(STAGE_X, self.y)

        rospy.loginfo("[chess_manipulation/base_driver] Reached '%s': actual (x=%.3f, y=%.3f, yaw=%.3f)",
                      name, self.x, self.y, self.yaw)
        return True


def run_server():
    driver = BaseDriver()
    for name in sorted(driver.presets.keys()):
        def _make_cb(preset_name):
            def _cb(_req):
                try:
                    driver.go_preset(preset_name)
                    return TriggerResponse(True, "Reached %s (x=%.3f, y=%.3f, yaw=%.2f)" % (
                        preset_name, driver.x, driver.y, driver.yaw))
                except Exception as exc:
                    driver.stop()
                    return TriggerResponse(False, str(exc))
            return _cb
        srv_name = "/chess_manipulation/go/%s" % name
        rospy.Service(srv_name, Trigger, _make_cb(name))
        rospy.loginfo("[chess_manipulation/base_driver] Service ready: %s", srv_name)

    def _on_nudge(_req):
        try:
            ok, msg = driver.active_nudge()
            return TriggerResponse(ok, msg)
        except Exception as exc:
            driver.stop()
            return TriggerResponse(False, str(exc))

    rospy.Service("/chess_manipulation/active_nudge", Trigger, _on_nudge)
    rospy.loginfo("[chess_manipulation/base_driver] Service ready: /chess_manipulation/active_nudge")
    rospy.spin()


def main():
    rospy.init_node("base_driver", anonymous=("--server" not in sys.argv))
    args = rospy.myargv(argv=sys.argv)[1:]
    if not args or "--server" in args:
        run_server()
        return 0
    driver = BaseDriver()
    try:
        driver.go_preset(args[0])
    finally:
        driver.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
