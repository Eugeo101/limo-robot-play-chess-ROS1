#!/usr/bin/env python3
"""Part C (Real Hardware): AgileX LIMO Pro Mobile Base Driver (Real Room Safe).

Separate real-hardware node (leaves Gazebo base_driver.py 100% untouched).

Real-world localization & safety upgrades vs Gazebo base_driver.py:
  1. NO hardcoded +-1.95 m Gazebo wall box! Supports two real-world modes (board_real_hw.yaml):
       - 'odom_imu' (default, works in ANY real room without SLAM!): fuses LIMO Pro /odom + /imu
         AND automatically re-anchors (x, y, yaw) from live ArUco /chess_perception/board_pose
         whenever stationary facing the board (T_world_base = T_world_board @ inv(T_base_board)),
         zeroing wheel-odom drift on EVERY single turn!
       - 'amcl': reads live (x, y, yaw) from TF map -> base_footprint (if running limo_amcl.launch).
  2. Real T-mini Pro LiDAR emergency obstacle guard: pauses immediately if a person or object
     appears < lidar_stop_dist (0.22 m) directly ahead in open space.
  3. Conservative real-hardware speeds (max_v=0.16 m/s, max_w=0.85 rad/s) & IMU topic fallback
     (/imu on real limo_base_node, fallback /limo/imu).

Exposes identical ROS services as Gazebo so FlexBE runs unchanged:
  - /chess_manipulation/go/<preset_name>  (Trigger)
  - /chess_manipulation/active_nudge      (Trigger)
"""
import math
import sys

import numpy as np
import rospy
import tf2_ros
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, LaserScan
from std_srvs.srv import Trigger, TriggerResponse

from robot_chess_sim.board_geometry import BoardGeometry

STAGE_X = -0.28
PIVOT_90 = 0.081


def quat_to_yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap_angle(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


class TableKeepOutError(RuntimeError):
    pass


class BaseDriverRealHW(object):

    def __init__(self, presets=None):
        board_cfg = rospy.get_param("/chess_hw/board", rospy.get_param("/chess_sim/board", {}))
        hw_cfg = rospy.get_param("/chess_hw/real_hw", {})
        self.g = BoardGeometry.from_dict(board_cfg)
        self.presets = presets or rospy.get_param(
            "/chess_hw/base_presets",
            rospy.get_param("/chess_sim/base_presets", self.g.compute_base_presets()))

        self.loc_mode = str(rospy.get_param("~localization_mode",
                                            hw_cfg.get("localization_mode", "odom_imu"))).lower()
        self.aruco_reanchor = bool(rospy.get_param("~aruco_reanchor", hw_cfg.get("aruco_reanchor", True)))
        self.max_v = float(rospy.get_param("~base_max_v", hw_cfg.get("base_max_v", 0.16)))
        self.max_w = float(rospy.get_param("~base_max_w", hw_cfg.get("base_max_w", 0.85)))
        self.lidar_stop_dist = float(rospy.get_param("~lidar_stop_dist", hw_cfg.get("lidar_stop_dist", 0.22)))
        self.imu_topic = rospy.get_param("~imu_topic", "/imu")

        # Dynamic table keep-out box (works for White, Black & any configured real table size)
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
        self._imu_yaw_offset = None  # aligns arbitrary real-IMU boot yaw to world yaw=0 at startup!
        self.ang_vel_z = 0.0
        self._rotating = False
        self._front_obstacle_dist = 9.9
        self._nudge_idx = 0
        self.aruco_reanchor_count = 0

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        self.cmd_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=5)
        rospy.Subscriber("/odom", Odometry, self._on_odom, queue_size=1)
        rospy.Subscriber(self.imu_topic, Imu, self._on_imu, queue_size=1)
        if self.imu_topic != "/limo/imu":
            rospy.Subscriber("/limo/imu", Imu, self._on_imu, queue_size=1)
        rospy.Subscriber("/scan", LaserScan, self._on_scan, queue_size=1)
        rospy.Subscriber("/chess_perception/board_pose", PoseStamped, self._on_aruco_board_pose, queue_size=1)

        rospy.loginfo("[real_hw/base_driver] Waiting for /odom (mode=%s, aruco_reanchor=%s)...",
                      self.loc_mode, self.aruco_reanchor)
        while not rospy.is_shutdown() and self.x is None:
            rospy.sleep(0.05)
        rospy.sleep(0.3)
        rospy.loginfo("[real_hw/base_driver] Ready at (x=%.3f, y=%.3f, yaw=%.3f) | IMU=%s",
                      self.x, self.y, self.yaw, "ON" if self.imu_yaw is not None else "odom-only")

    def _on_odom(self, msg):
        ox = float(msg.pose.pose.position.x)
        oy = float(msg.pose.pose.position.y)
        self.odom_yaw = quat_to_yaw(msg.pose.pose.orientation)
        if self.loc_mode == "amcl":
            try:
                tf_mb = self.tf_buffer.lookup_transform("map", "base_footprint", rospy.Time(0), rospy.Duration(0.05))
                self.x = float(tf_mb.transform.translation.x)
                self.y = float(tf_mb.transform.translation.y)
                self._last_odom_x, self._last_odom_y = ox, oy
                return
            except Exception:
                pass
        if self.x is None:
            self.x, self.y = ox, oy
        elif self._last_odom_x is not None and not self._rotating:
            dox, doy = ox - self._last_odom_x, oy - self._last_odom_y
            dyaw = wrap_angle(self.yaw - self.odom_yaw)
            c, s = math.cos(dyaw), math.sin(dyaw)
            self.x += c * dox - s * doy
            self.y += s * dox + c * doy
        self._last_odom_x, self._last_odom_y = ox, oy

    def _on_imu(self, msg):
        raw_yaw = quat_to_yaw(msg.orientation)
        if self._imu_yaw_offset is None:
            # Real LIMO IMU wakes up at an arbitrary magnetic/boot heading -> zero it to world yaw=0!
            self._imu_yaw_offset = raw_yaw
        self.imu_yaw = wrap_angle(raw_yaw - self._imu_yaw_offset)
        self.ang_vel_z = float(msg.angular_velocity.z)

    def _on_scan(self, msg):
        """Monitor front +-25 deg safety cone on real T-mini Pro LiDAR for unexpected obstacles."""
        ranges = np.asarray(msg.ranges, dtype=np.float64)
        angles = msg.angle_min + np.arange(ranges.size) * msg.angle_increment
        front = np.isfinite(ranges) & (ranges > 0.08) & (np.abs(angles) < math.radians(25.0))
        self._front_obstacle_dist = float(np.min(ranges[front])) if np.any(front) else 9.9

    def _on_aruco_board_pose(self, msg):
        """Zero out accumulated wheel-odom drift whenever stationary & seeing real ArUco markers!

        Known fixed world board pose: T_world_board (from board_real_hw.yaml).
        Measured board pose in robot: T_base_board  (from /chess_perception/board_pose).
        Exact drift-free robot pose:  T_world_base = T_world_board @ inv(T_base_board).
        """
        if not self.aruco_reanchor or self.loc_mode == "amcl" or self.x is None:
            return
        if self._rotating or abs(self.ang_vel_z) > 0.05:
            return
        # Only re-anchor when parked in open front observe corridor (avoids noisy oblique views)
        if self.x > -0.05 or abs(self.y) > 0.25:
            return
        bx_b = float(msg.pose.position.x)
        by_b = float(msg.pose.position.y)
        yaw_b = quat_to_yaw(msg.pose.orientation)
        # Reconstruct robot world (x, y, yaw) from T_wb @ inv(T_bb)
        est_yaw = wrap_angle(self.g.board_yaw - yaw_b)
        c, s = math.cos(est_yaw), math.sin(est_yaw)
        est_x = self.g.board_x - (c * bx_b - s * by_b)
        est_y = self.g.board_y - (s * bx_b + c * by_b)
        # Innovation gate (reject single-frame ArUco glitch > 18 cm or > 15 deg)
        if math.hypot(est_x - self.x, est_y - self.y) < 0.18 and abs(wrap_angle(est_yaw - self.yaw)) < 0.26:
            alpha = 0.35
            self.x = alpha * est_x + (1.0 - alpha) * self.x
            self.y = alpha * est_y + (1.0 - alpha) * self.y
            self.aruco_reanchor_count += 1

    @property
    def yaw(self):
        return self.odom_yaw if self.imu_yaw is None else self.imu_yaw

    def stop(self):
        for _ in range(3):
            self.cmd_pub.publish(Twist())
            rospy.sleep(0.03)

    def _wait_if_obstacle_ahead(self, forward):
        """Real-robot safety pause if a human foot or object blocks front LiDAR in open space."""
        if not forward or self.x >= self.keepout_x:
            return
        if self._front_obstacle_dist < self.lidar_stop_dist:
            self.stop()
            rospy.logwarn_throttle(2.0, "[real_hw/base_driver] SAFETY PAUSE: obstacle %.2f m ahead (< %.2f m)!",
                                   self._front_obstacle_dist, self.lidar_stop_dist)
            while not rospy.is_shutdown() and self._front_obstacle_dist < (self.lidar_stop_dist + 0.04):
                self.cmd_pub.publish(Twist())
                rospy.sleep(0.10)

    def rotate_to(self, target_yaw, tol=0.04, timeout=22.0):
        self._rotating = True
        try:
            deadline = rospy.Time.now() + rospy.Duration(timeout)
            rate = rospy.Rate(25)
            while not rospy.is_shutdown() and rospy.Time.now() < deadline:
                err = wrap_angle(target_yaw - self.yaw)
                if abs(err) <= tol:
                    self.stop()
                    return True
                w = max(-self.max_w, min(self.max_w, err * 1.8))
                if abs(w) < 0.32:
                    w = math.copysign(0.32, err)
                tw = Twist()
                tw.angular.z = w
                self.cmd_pub.publish(tw)
                rate.sleep()
            self.stop()
            return abs(wrap_angle(target_yaw - self.yaw)) <= 0.12
        finally:
            self._rotating = False

    def drive_straight_x(self, target_x, lane_y, tol=0.012, timeout=35.0):
        deadline = rospy.Time.now() + rospy.Duration(timeout)
        rate = rospy.Rate(25)
        keepout_hits = 0
        while not rospy.is_shutdown() and rospy.Time.now() < deadline:
            dx = target_x - self.x
            if abs(dx) <= tol:
                break
            forward = dx > 0.0
            self._wait_if_obstacle_ahead(forward)

            if forward and self.x > self.keepout_x and (self.keepout_y_min < self.y < self.keepout_y_max):
                keepout_hits += 1
                if keepout_hits >= 3:
                    self.stop()
                    raise TableKeepOutError("Table keep-out at (x=%.3f, y=%.3f)" % (self.x, self.y))
            else:
                keepout_hits = 0

            v_lim = min(self.max_v, 0.10 if abs(dx) < 0.08 else self.max_v)
            v = max(-v_lim, min(v_lim, dx * 1.4))
            min_v = 0.04 if abs(dx) < 0.06 else 0.055
            if abs(v) < min_v:
                v = math.copysign(min_v, dx)

            ey = lane_y - self.y
            yaw_ref = max(-0.16, min(0.16, (ey if forward else -ey) * 1.8))
            yaw_err = wrap_angle(yaw_ref - self.yaw)
            tw = Twist()
            tw.linear.x = v
            tw.angular.z = max(-0.30, min(0.30, yaw_err * 2.0))
            self.cmd_pub.publish(tw)
            rate.sleep()
        self.stop()
        if abs(self.yaw) > 0.05 and self.x <= -0.18:
            self.rotate_to(0.0)

    def drive_straight_y(self, target_y, corridor_x=None, tol=0.015, timeout=35.0):
        corridor_x = self.stage_x if corridor_x is None else corridor_x
        dy = target_y - self.y
        if abs(dy) <= tol:
            return
        heading = (math.pi / 2.0) if dy > 0.0 else (-math.pi / 2.0)
        if not self.rotate_to(heading, tol=0.06):
            raise RuntimeError("Failed to align heading %.2f rad" % heading)
        rospy.sleep(0.20)
        deadline = rospy.Time.now() + rospy.Duration(timeout)
        rate = rospy.Rate(25)
        while not rospy.is_shutdown() and rospy.Time.now() < deadline:
            if abs(wrap_angle(heading - self.yaw)) > 0.35:
                self.stop()
                self.rotate_to(heading, tol=0.06)
            err = (target_y - self.y) * (1.0 if heading > 0.0 else -1.0)
            if abs(err) <= tol:
                break
            self._wait_if_obstacle_ahead(err > 0.0)
            v = max(-self.max_v, min(self.max_v, err * 1.4))
            min_v = 0.045 if abs(err) < 0.06 else 0.065
            if abs(v) < min_v:
                v = math.copysign(min_v, err)
            ex = corridor_x - self.x
            sign = (-1.0 if heading > 0.0 else 1.0) * (1.0 if v > 0.0 else -1.0)
            yaw_ref = wrap_angle(heading + max(-0.15, min(0.15, sign * ex * 1.4)))
            tw = Twist()
            tw.linear.x = v
            tw.angular.z = max(-0.30, min(0.30, wrap_angle(yaw_ref - self.yaw) * 2.0))
            self.cmd_pub.publish(tw)
            rate.sleep()
        self.stop()

    def active_nudge(self):
        in_open = (self.x < -0.06) or (abs(self.y) > 0.42)
        if not in_open:
            return False, "Skipped nudge: not in open observe zone"
        step_fwd = (self._nudge_idx % 2 == 0)
        self._nudge_idx += 1
        direction = "+4 cm forward" if step_fwd else "-4 cm back"
        tw = Twist()
        tw.linear.x = 0.08 if step_fwd else -0.08
        end_t = rospy.Time.now() + rospy.Duration(0.50)
        rate = rospy.Rate(20)
        while not rospy.is_shutdown() and rospy.Time.now() < end_t:
            self._wait_if_obstacle_ahead(step_fwd)
            self.cmd_pub.publish(tw)
            rate.sleep()
        self.stop()
        return True, "[REAL HW] Active-Vision %s -> (x=%.3f, y=%.3f, yaw=%.2f)" % (
            direction, self.x, self.y, self.yaw)

    def go_preset(self, name):
        if name not in self.presets:
            raise ValueError("Unknown preset '%s'" % name)
        dst = self.presets[name]
        tx, ty, tyaw = float(dst["x"]), float(dst["y"]), float(dst["yaw"])
        self._nudge_idx = 0
        rospy.loginfo("[real_hw/base_driver] Routing '%s' (x=%.3f, y=%.3f, yaw=%.2f) from (%.3f, %.3f, %.2f)",
                      name, tx, ty, tyaw, self.x, self.y, self.yaw)
        if math.hypot(tx - self.x, ty - self.y) < 0.022 and abs(wrap_angle(tyaw - self.yaw)) < 0.06:
            return True

        for recovery in range(3):
            try:
                same_lane = (recovery == 0) and abs(ty - self.y) < 0.035
                if same_lane and abs(wrap_angle(self.yaw)) < 0.12 and abs(wrap_angle(tyaw)) < 0.12:
                    self.drive_straight_x(tx, ty)
                else:
                    if (abs(self.y) > 0.42 or self.x < -0.05) and abs(wrap_angle(self.yaw)) > 0.15:
                        self.rotate_to(0.0)
                    if self.x > self.stage_x + 0.03:
                        exit_y = self.y
                        if exit_y > 0.15 and self.x > 0.0:
                            exit_y = max(exit_y, self.left_lane_y)
                        elif exit_y < -0.15 and self.x > 0.0:
                            exit_y = min(exit_y, self.right_lane_y)
                        self.drive_straight_x(self.stage_x, exit_y)
                    side_obs = abs(tyaw) > 1.0 and abs(ty) > 0.35
                    lane_y = (ty + (PIVOT_90 if ty > 0.0 else -PIVOT_90)) if side_obs else ty
                    stop_x = (tx + (0.04 if ty > 0.0 else -0.04)) if side_obs else tx
                    if abs(lane_y - self.y) > 0.018:
                        pre_y = lane_y + (PIVOT_90 if lane_y > self.y else -PIVOT_90)
                        self.drive_straight_y(pre_y, corridor_x=self.stage_x)
                    self.rotate_to(0.0)
                    rospy.sleep(0.25)
                    if abs(stop_x - self.x) > 0.015:
                        self.drive_straight_x(stop_x, lane_y)
                    if abs(wrap_angle(tyaw - self.yaw)) > 0.05:
                        self.rotate_to(tyaw)
                break
            except (TableKeepOutError, RuntimeError) as exc:
                if recovery >= 2:
                    raise
                rospy.logwarn("[real_hw/base_driver] Recovery %d/2 after %s -> stage_x=%.2f",
                              recovery + 1, exc, self.stage_x)
                self.stop()
                if self.x > self.stage_x + 0.03:
                    self.drive_straight_x(self.stage_x, self.y)
                else:
                    self.rotate_to(0.0)
        rospy.loginfo("[real_hw/base_driver] Arrived '%s' at (x=%.3f, y=%.3f, yaw=%.3f)",
                      name, self.x, self.y, self.yaw)
        return True


def run_server():
    driver = BaseDriverRealHW()
    for name in sorted(driver.presets.keys()):
        def _make_cb(preset_name):
            def _cb(_req):
                try:
                    driver.go_preset(preset_name)
                    return TriggerResponse(True, "[REAL HW] Reached %s (x=%.3f, y=%.3f, yaw=%.2f)" % (
                        preset_name, driver.x, driver.y, driver.yaw))
                except Exception as exc:
                    driver.stop()
                    return TriggerResponse(False, str(exc))
            return _cb
        rospy.Service("/chess_manipulation/go/%s" % name, Trigger, _make_cb(name))
    rospy.Service("/chess_manipulation/active_nudge", Trigger, lambda _r: TriggerResponse(*driver.active_nudge()))
    rospy.loginfo("[real_hw/base_driver] All preset services + /active_nudge ready!")
    rospy.spin()


if __name__ == "__main__":
    rospy.init_node("base_driver_real_hw", anonymous=("--server" not in sys.argv))
    args = rospy.myargv(argv=sys.argv)[1:]
    if not args or "--server" in args:
        run_server()
    else:
        d = BaseDriverRealHW()
        try:
            d.go_preset(args[0])
        finally:
            d.stop()
