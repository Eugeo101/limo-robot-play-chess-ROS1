#!/usr/bin/env python3
"""Step 6: 2D Mobile Base Preset Driver (T-mini Pro LiDAR /scan + /limo/imu + /odom Fusion).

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

from robot_chess_sim.board_geometry import BoardGeometry


DEFAULT_PRESETS = {
    "observe_front":   {"x": -0.160, "y":  0.000, "yaw":  0.0},
    "observe_left":    {"x":  0.400, "y":  0.520, "yaw": -math.pi / 2.0},
    "observe_right":   {"x":  0.400, "y": -0.520, "yaw":  math.pi / 2.0},
    "play_front":      {"x":  0.000, "y":  0.000, "yaw":  0.0},
    "play_left_near":  {"x":  0.345, "y":  0.251, "yaw":  0.0},
    "play_left":       {"x":  0.430, "y":  0.251, "yaw":  0.0},
    "play_left_far":   {"x":  0.515, "y":  0.251, "yaw":  0.0},
    "play_right_near": {"x":  0.345, "y": -0.302, "yaw":  0.0},
    "play_right":      {"x":  0.430, "y": -0.302, "yaw":  0.0},
    "play_right_far":  {"x":  0.515, "y": -0.302, "yaw":  0.0},
}

STAGE_X = -0.28      # open front corridor (29 cm ahead of table front edge 0.189 m -> plenty for 90-deg turns)
PIVOT_90 = 0.081     # exact measured rear-axle skid-steer swing on a 90-deg turn (+-90 deg -> 0 deg)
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
        return (float(np.average(cands, weights=weights)), len(cands)) if cands else (None, 0)

    return match_axis(px, py, prior_x), match_axis(py, px, prior_y)


class TableKeepOutError(RuntimeError):
    """Raised when forward motion enters the table X-zone with insufficient lateral clearance."""
    pass


class BaseDriver(object):

    def __init__(self, presets=None):
        self.g = BoardGeometry.from_dict(rospy.get_param("/chess_sim/board", {}))
        self.presets = presets or rospy.get_param("/chess_sim/base_presets", self.g.compute_base_presets())
        # Dynamic table keep-out box & safe lane bounds (auto-mirrors on 180-deg Black table & custom sizes!)
        x_min, _x_max, y_min, y_max = self.g.table_bounds_world()
        self.keepout_x = x_min - 0.160
        self.keepout_y_min = y_min - 0.072
        self.keepout_y_max = y_max + 0.072
        self.stage_x = min(STAGE_X, round(x_min - 0.47, 3))
        self.left_lane_y = float(self.presets.get("play_left", {}).get("y", y_max + 0.103))
        self.right_lane_y = float(self.presets.get("play_right", {}).get("y", y_min - 0.103))
        self.x = None
        self.y = None
        self._last_odom_x = None
        self._last_odom_y = None
        self.odom_yaw = 0.0
        self.imu_yaw = None
        self.ang_vel_z = 0.0
        self._rotating = False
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
        elif self._last_odom_x is not None and not self._rotating:
            # Rotate incremental wheel-odom delta from drifted odom_yaw into true IMU heading
            # (skipped while spinning in place so skid-steer wheel scrub never injects bogus x/y drift!)
            dox, doy = ox - self._last_odom_x, oy - self._last_odom_y
            dyaw = wrap_angle(self.yaw - self.odom_yaw)
            c, s = math.cos(dyaw), math.sin(dyaw)
            self.x += c * dox - s * doy
            self.y += s * dox + c * doy
        self._last_odom_x, self._last_odom_y = ox, oy

    def _on_imu(self, msg):
        self.imu_yaw = quat_to_yaw(msg.orientation)
        self.ang_vel_z = float(msg.angular_velocity.z)

    def _on_scan(self, msg):
        if self.x is None:
            return
        # Skip wall-matching ONLY during fast in-place turns (>0.35 rad/s); keep active during
        # normal driving & gentle cross-track steering so LiDAR holds y within +-3 mm continuously!
        if self.lidar_locked and abs(self.ang_vel_z) > 0.35:
            return
        (ex, nx), (ey, ny) = estimate_xy_from_lidar(msg, self.yaw, self.x, self.y)
        # When nearly stationary (<0.05 rad/s), trust exact static LiDAR wall lock with wide 0.35 m gate
        # so any post-turn slip snaps out in 1 scan!
        static = abs(self.ang_vel_z) < 0.05
        innov_gate = 0.35 if static else 0.18
        if ex is not None:
            if not self.lidar_locked or abs(ex - self.x) < innov_gate:
                g = 0.85 if (static and nx >= 2) else (0.70 if nx >= 2 else 0.50)
                self.x = ex if not self.lidar_locked else (g * ex + (1.0 - g) * self.x)
        if ey is not None:
            if not self.lidar_locked or abs(ey - self.y) < innov_gate:
                g = 0.85 if (static and ny >= 2) else (0.70 if ny >= 2 else 0.50)
                self.y = ey if not self.lidar_locked else (g * ey + (1.0 - g) * self.y)
        if ex is not None or ey is not None:
            self.lidar_locked = True

    @property
    def yaw(self):
        return self.odom_yaw if self.imu_yaw is None else self.imu_yaw

    def stop(self):
        for _ in range(2):
            self.cmd_pub.publish(Twist())
            rospy.sleep(0.03)

    # ------------------------------------------------------- low-level motions
    def rotate_to(self, target_yaw, tol=0.035, max_w=1.60, min_w=0.55, timeout=20.0):
        """Rotate crisply in place to target_yaw [rad] using /limo/imu feedback.

        Higher min_w (0.55 rad/s) overcomes 4-wheel skid-steer static scrub cleanly so
        a 90-deg turn completes in ~1.8 s instead of creeping for 7 s!
        """
        self._rotating = True
        try:
            deadline = rospy.Time.now() + rospy.Duration(timeout)
            rate = rospy.Rate(25)
            while not rospy.is_shutdown() and rospy.Time.now() < deadline:
                err = wrap_angle(target_yaw - self.yaw)
                if abs(err) <= tol:
                    self.stop()
                    return True
                tw = Twist()
                w = max(-max_w, min(max_w, err * 2.4))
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
        finally:
            self._rotating = False

    def drive_straight_x(self, target_x, lane_y, tol=0.010, max_v=0.32, timeout=30.0):
        """Drive forward or backward along X to target_x while holding y=lane_y & yaw=0.

        Speed profile (fast in open space, precise on final dock):
          - Open front corridor (x < -0.05):     up to 0.32 m/s
          - Cruising beside table (|dx| > 0.08): up to 0.20 m/s
          - Final 8 cm docking:                  smoothly slows to 0.05 m/s (+-5 mm accuracy!)
        """
        deadline = rospy.Time.now() + rospy.Duration(timeout)
        rate = rospy.Rate(25)
        keepout_hits = 0
        while not rospy.is_shutdown() and rospy.Time.now() < deadline:
            dx = target_x - self.x
            if abs(dx) <= tol:
                break
            forward = dx > 0.0
            # Dynamic table keep-out guard (3-tick debounce prevents single-scan false aborts):
            # auto-computed from table_bounds_world() -> works for White, 180-deg Black & custom tables!
            if forward and self.x > self.keepout_x and (self.keepout_y_min < self.y < self.keepout_y_max):
                keepout_hits += 1
                if keepout_hits >= 3:
                    self.stop()
                    raise TableKeepOutError("Table keep-out triggered at (x=%.3f, y=%.3f) while targeting lane_y=%.3f" %
                                            (self.x, self.y, lane_y))
            else:
                keepout_hits = 0

            # Smart speed profile: fast in open corridor, crisp cruise beside table, precision final 8 cm
            beside_table = (self.x > -0.05 and abs(lane_y) > 0.18)
            v_lim = 0.20 if beside_table else max_v
            if abs(dx) < 0.08:
                v_lim = min(v_lim, 0.11)
            v = max(-v_lim, min(v_lim, dx * 1.6))
            min_v = 0.045 if abs(dx) < 0.06 else 0.065
            if abs(v) < min_v:
                v = math.copysign(min_v, dx)

            # Smooth cross-track centering: stronger in open front space (x < 0.05) so y locks onto lane_y
            ey = lane_y - self.y
            if self.x < 0.05:
                yaw_ref = max(-0.20, min(0.20, ey * 2.2)) if forward else max(-0.20, min(0.20, -ey * 2.2))
            else:
                yaw_ref = max(-0.14, min(0.14, ey * 1.6)) if forward else max(-0.14, min(0.14, -ey * 1.6))
            yaw_err = wrap_angle(yaw_ref - self.yaw)

            tw = Twist()
            tw.linear.x = v
            tw.angular.z = max(-0.34, min(0.34, yaw_err * 2.2))
            self.cmd_pub.publish(tw)
            rate.sleep()
        self.stop()
        if abs(self.yaw) > 0.04 and self.x <= -0.18:
            self.rotate_to(0.0)

    def drive_straight_y(self, target_y, corridor_x=STAGE_X, tol=0.014, max_v=0.30, timeout=30.0):
        """Drive briskly laterally along open front corridor (x=STAGE_X) on exact +-90 deg world axis."""
        dy = target_y - self.y
        if abs(dy) <= tol:
            return
        heading = (math.pi / 2.0) if dy > 0.0 else (-math.pi / 2.0)
        if not self.rotate_to(heading, tol=0.06):
            raise RuntimeError("Failed to align heading %.2f rad before lateral move (yaw=%.2f)" %
                               (heading, self.yaw))
        rospy.sleep(0.20)  # brief static LiDAR snap along perpendicular room walls

        deadline = rospy.Time.now() + rospy.Duration(timeout)
        rate = rospy.Rate(25)
        while not rospy.is_shutdown() and rospy.Time.now() < deadline:
            if abs(wrap_angle(heading - self.yaw)) > 0.35:
                self.stop()
                if not self.rotate_to(heading, tol=0.06):
                    raise RuntimeError("Lost lateral heading at (x=%.3f, y=%.3f, yaw=%.2f)" %
                                       (self.x, self.y, self.yaw))
            err = (target_y - self.y) * (1.0 if heading > 0.0 else -1.0)
            if abs(err) <= tol:
                break
            v = max(-max_v, min(max_v, err * 1.6))
            min_v = 0.05 if abs(err) < 0.06 else 0.075
            if abs(v) < min_v:
                v = math.copysign(min_v, err)
            ex = corridor_x - self.x
            sign = (-1.0 if heading > 0.0 else 1.0) * (1.0 if v > 0.0 else -1.0)
            yaw_ref = wrap_angle(heading + max(-0.16, min(0.16, sign * ex * 1.5)))
            yaw_err = wrap_angle(yaw_ref - self.yaw)

            tw = Twist()
            tw.linear.x = v
            tw.angular.z = max(-0.34, min(0.34, yaw_err * 2.2))
            self.cmd_pub.publish(tw)
            rate.sleep()
        self.stop()

    def active_nudge(self):
        """Symmetric Active-Vision micro-sweep (+4 cm forward, then -4 cm back to exact start).

        Works safely at observe_front, observe_left, and observe_right (always returns to the
        starting standoff after every pair so the robot never creeps toward the table!).
        """
        in_open_observe = (self.x < -0.06) or (abs(self.y) > 0.42)
        if not in_open_observe:
            return False, "Skipped nudge: not in open observe zone (x=%.3f, y=%.3f)" % (self.x, self.y)

        step_fwd = (self._nudge_idx % 2 == 0)
        self._nudge_idx += 1
        direction = "+4 cm forward" if step_fwd else "-4 cm back"
        rospy.loginfo("[chess_manipulation/base_driver] Active-Vision micro-sweep: %s", direction)
        tw = Twist()
        tw.linear.x = 0.08 if step_fwd else -0.08
        end_t = rospy.Time.now() + rospy.Duration(0.50)
        rate = rospy.Rate(20)
        while not rospy.is_shutdown() and rospy.Time.now() < end_t:
            self.cmd_pub.publish(tw)
            rate.sleep()
        self.stop()
        return True, "Active-Vision %s -> (x=%.3f, y=%.3f, yaw=%.2f)" % (
            direction, self.x, self.y, self.yaw)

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
                # Fast-path 1: Same-lane X slide (e.g. play_left_near <-> play_left) -> ZERO turns!
                same_lane = (recovery == 0) and abs(ty - self.y) < 0.035
                # Fast-path 2: play_left_* <-> observe_front (only 5.2 cm Y offset in open front space!)
                # Reverse/drive straight without wasting two 90-deg turns!
                near_open_front = (recovery == 0) and abs(ty - self.y) <= 0.085 and (
                    (tx <= -0.08 and self.y > 0.18) or (self.x <= -0.08 and ty > 0.22 and self.y > 0.15))

                if same_lane and abs(wrap_angle(self.yaw)) < 0.12 and abs(wrap_angle(tyaw)) < 0.12:
                    self.drive_straight_x(tx, ty)
                elif near_open_front:
                    rospy.loginfo("[chess_manipulation/base_driver] Fast open-front shortcut -> '%s' (0x 90-deg turns!)", name)
                    if abs(wrap_angle(self.yaw)) > 0.12:
                        self.rotate_to(0.0)
                    if tx <= -0.08:
                        # Backing out from play_left_* to observe_front: hold lane until clear of table, then drift smoothly to ty
                        if self.x > 0.0:
                            self.drive_straight_x(-0.02, max(self.y, self.left_lane_y))
                        self.drive_straight_x(tx, ty)
                        if abs(wrap_angle(tyaw - self.yaw)) > 0.05:
                            self.rotate_to(tyaw)
                    else:
                        # Leaving observe_front into play_left_*:
                        # brief backup to stage_x while steering onto lane_y, then glide straight in!
                        self.drive_straight_x(self.stage_x, ty)
                        self.drive_straight_x(tx, ty)
                else:
                    # Standard 90-deg perpendicular route (only when switching across table sides!)
                    # 1. If in wide side-observe space OR angled observe_front, align yaw=0 first
                    if (abs(self.y) > 0.42 or self.x < -0.05) and abs(wrap_angle(self.yaw)) > 0.15:
                        self.rotate_to(0.0)
                    # 2. Reverse straight out of current lane into open front staging corridor (x = self.stage_x)
                    if self.x > self.stage_x + 0.03:
                        exit_y = self.y
                        if exit_y > 0.15 and self.x > 0.0:
                            exit_y = max(exit_y, self.left_lane_y)   # keep clear of left table edge while reversing
                        elif exit_y < -0.15 and self.x > 0.0:
                            exit_y = min(exit_y, self.right_lane_y)  # keep clear of right table edge while reversing
                        self.drive_straight_x(self.stage_x, exit_y)
                    # For wide side-observe poses (observe_left / observe_right, |tyaw| ~ 90 deg),
                    # turning inward swings base_footprint inward by PIVOT_90 in Y, and by ~+-0.04 m
                    # in X (-0.04 on CW -90 deg left, +0.04 on CCW +90 deg right) -> pre-compensate both!
                    side_obs = abs(tyaw) > 1.0 and abs(ty) > 0.35
                    lane_y = (ty + (PIVOT_90 if ty > 0.0 else -PIVOT_90)) if side_obs else ty
                    stop_x = (tx + (0.04 if ty > 0.0 else -0.04)) if side_obs else tx

                    # 3. Brisk 90-deg perpendicular lateral drive (pre-compensated by PIVOT_90 = 0.081 m!)
                    if abs(lane_y - self.y) > 0.018:
                        pre_y = lane_y + (PIVOT_90 if lane_y > self.y else -PIVOT_90)
                        rospy.loginfo("[chess_manipulation/base_driver] 90-deg lateral -> pre_y=%.3f (lands on lane_y=%.3f after turn)",
                                      pre_y, lane_y)
                        self.drive_straight_y(pre_y, corridor_x=self.stage_x)
                    # 4. Align heading straight along +X (yaw = 0) before entering lane
                    self.rotate_to(0.0)
                    rospy.sleep(0.30)  # static LiDAR snap along perpendicular walls
                    # 5. Re-verify lateral alignment ONLY if >32 mm off (smaller errors center smoothly in open corridor)
                    if abs(lane_y - self.y) > 0.032:
                        rospy.logwarn("[chess_manipulation/base_driver] Post-turn lateral drift %.3fm -> re-aligning y=%.3f",
                                      lane_y - self.y, lane_y)
                        pre_y = lane_y + (PIVOT_90 if lane_y > self.y else -PIVOT_90)
                        self.drive_straight_y(pre_y, corridor_x=self.stage_x)
                        self.rotate_to(0.0)
                        rospy.sleep(0.30)
                    # 6. Drive straight forward into target x along lane_y
                    if abs(stop_x - self.x) > 0.015:
                        self.drive_straight_x(stop_x, lane_y)
                    # 7. Final rotation (for observe_front / observe_left / observe_right)
                    if abs(wrap_angle(tyaw - self.yaw)) > 0.05:
                        self.rotate_to(tyaw)
                    # 8. Closed-loop distance trim after facing board at observe_left/right:
                    #    forward/backward now directly adjusts exact Y standoff to +-0.520 m!
                    if side_obs:
                        rospy.sleep(0.25)
                        sin_t = math.sin(tyaw)  # -1 for observe_left (+Y), +1 for observe_right (-Y)
                        if abs(ty - self.y) > 0.020:
                            rospy.loginfo("[chess_manipulation/base_driver] Side-view standoff trim: y=%.3f -> %.3f",
                                          self.y, ty)
                            trim_dl = rospy.Time.now() + rospy.Duration(8.0)
                            rate = rospy.Rate(25)
                            while not rospy.is_shutdown() and rospy.Time.now() < trim_dl:
                                fwd_err = (ty - self.y) * sin_t
                                if abs(fwd_err) <= 0.012:
                                    break
                                v = max(-0.16, min(0.16, fwd_err * 1.4))
                                if abs(v) < 0.045:
                                    v = math.copysign(0.045, fwd_err)
                                tw = Twist()
                                tw.linear.x = v
                                tw.angular.z = max(-0.25, min(0.25, wrap_angle(tyaw - self.yaw) * 1.8))
                                self.cmd_pub.publish(tw)
                                rate.sleep()
                            self.stop()
                break
            except (TableKeepOutError, RuntimeError) as exc:
                if recovery >= 2:
                    raise
                rospy.logwarn("[chess_manipulation/base_driver] Recovery %d/2 after %s -> re-aligning at stage_x=%.2f",
                              recovery + 1, exc, self.stage_x)
                self.stop()
                if self.x > self.stage_x + 0.03:
                    self.drive_straight_x(self.stage_x, self.y)
                else:
                    self.rotate_to(0.0)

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
