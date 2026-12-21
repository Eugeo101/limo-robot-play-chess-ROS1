#!/usr/bin/env python3
"""Step 6: Full-Board MoveIt Pick-and-Place Node (64/64 Squares + 16/16 Graveyard).

Features:
  - Automatically picks the right fixed base preset for every square/graveyard:
      files a-e (ranks 1-8)             -> play_left_*  (x=0.345/0.430/0.515, y=+0.251, yaw=0)
      files f-h (ranks 1-8) + graveyard -> play_right_* (x=0.345/0.430/0.515, y=-0.302, yaw=0)
  - Transforms board targets and MoveIt Planning Scene obstacles (chess_table,
    human_opponent) into live base_footprint using /scan + /odom + /limo/imu.
  - Vertical Cartesian straight-line descent & lift (compute_cartesian_path).
  - Attaches a temporary held_piece collision cylinder to tcp_link while carrying.

Modes:
  One-shot CLI:  rosrun chess_manipulation pick_place_node.py e2 e4
                 rosrun chess_manipulation pick_place_node.py a7 a5
                 rosrun chess_manipulation pick_place_node.py d2 e4
  Server mode:   rosrun chess_manipulation pick_place_node.py --server
                 (listens on /chess_manipulation/move_cmd, replies on /chess_manipulation/move_result)
"""
import math
import sys

import chess
import moveit_commander
import numpy as np
import rospy
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.msg import RobotState
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger, TriggerResponse
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from robot_chess_sim.board_geometry import BoardGeometry
from robot_chess_sim.pieces import PIECE_GRIP_RADIUS, PIECE_TYPE_NAME

# Reuse our clean 2D /odom + /limo/imu base driver
from base_driver import BaseDriver

# Exact myCobot parallel-gripper 4-bar linkage geometry (from gripper_left1/right1.dae)
GRIPPER_JAW_THICKNESS_MM = 13.15  # single finger pad thickness [mm]


def gripper_gap_mm(q):
    """Exact inner jaw pad-to-pad opening [mm] as a function of gripper_controller angle q [rad]."""
    lx = -0.012 + (-0.027 * math.cos(q) - 0.016 * math.sin(q))
    return (-2.0 * lx - 0.0388) * 1000.0


def solve_gripper_angle(target_gap_mm, q_min=-0.68, q_max=0.10):
    """Invert 4-bar gripper linkage kinematics via binary search -> joint angle q [rad]."""
    lo, hi = q_min, q_max
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if gripper_gap_mm(mid) < target_gap_mm:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def compute_gripper_angles(square_size_m, waist_diameter_m, neighbor_radius_m=0.0085, squeeze_mm=0.3):
    """Compute minimax-optimal (q_open, q_close) [rad] dynamically from environment config.

    - q_open equalizes inner clearance to target piece waist and outer clearance to adjacent pieces:
          c_in == c_out  =>  G_in* = square_size - r_neighbor - t_jaw + 0.5 * d_waist
    - q_close closes snugly on the piece waist (d_waist - squeeze_mm).
    """
    d_waist = waist_diameter_m * 1000.0
    sq_mm = square_size_m * 1000.0
    r_nb = neighbor_radius_m * 1000.0
    opt_open_gap = max(d_waist + 4.0, min(40.0, sq_mm - r_nb - GRIPPER_JAW_THICKNESS_MM + 0.5 * d_waist))
    close_gap = max(6.5, d_waist - squeeze_mm)
    return solve_gripper_angle(opt_open_gap), solve_gripper_angle(close_gap)


GRIPPER_TOUCH_LINKS = [
    "gripper_base",
    "gripper_left1", "gripper_left2", "gripper_left3",
    "gripper_right1", "gripper_right2", "gripper_right3",
    "joint6_flange", "tcp_link",
]


def make_topdown_pose(x, y, z, yaw=0.0):
    """Build a Pose with tcp_link +Z pointing straight down (-Z in base_footprint)."""
    p = Pose()
    p.position.x, p.position.y, p.position.z = float(x), float(y), float(z)
    p.orientation.x = math.cos(yaw / 2.0)
    p.orientation.y = math.sin(yaw / 2.0)
    p.orientation.z = 0.0
    p.orientation.w = 0.0
    return p


def world_to_base_point(wx, wy, wz, rx, ry, ryaw):
    """Transform a 3D world point (wx, wy, wz) into robot base_footprint frame."""
    dx, dy = wx - rx, wy - ry
    c, s = math.cos(-ryaw), math.sin(-ryaw)
    return (c * dx - s * dy, s * dx + c * dy, float(wz))


def preset_for_location(label, g=None, presets=None):
    """Choose minimum-reach base preset (auto-adapts to White, 180-deg Black & custom tables)."""
    if g is not None:
        return g.preset_for_location(label, presets=presets)
    if label.startswith("graveyard-"):
        row = int(label.split("-")[1]) % 8
        return "play_right_near" if row < 3 else ("play_right" if row < 5 else "play_right_far")
    sq = chess.parse_square(label)
    f, r = chess.square_file(sq), chess.square_rank(sq)
    if f < 5:
        return "play_left_near" if r < 3 else ("play_left" if r < 5 else "play_left_far")
    return "play_right_near" if r < 3 else ("play_right" if r < 5 else "play_right_far")


class PickPlaceExecutor(object):

    def __init__(self, base_driver=None):
        board_cfg = rospy.get_param("/chess_sim/board", {})
        self.g = BoardGeometry.from_dict(board_cfg)
        self.base = base_driver or BaseDriver()

        # Dynamically compute minimax-optimal gripper open/close angles from board_sim.yaml!
        waist_d = float(board_cfg.get("piece_waist_diameter", 2.0 * PIECE_GRIP_RADIUS))
        nb_r = float(board_cfg.get("piece_neighbor_radius", 0.0085))
        self.q_open, self.q_close = compute_gripper_angles(self.g.square_size, waist_d, nb_r)
        go, gc = gripper_gap_mm(self.q_open), gripper_gap_mm(self.q_close)
        c_in = 0.5 * (go - waist_d * 1000.0)
        c_out = (self.g.square_size - nb_r) * 1000.0 - 0.5 * (go + 2.0 * GRIPPER_JAW_THICKNESS_MM)
        rospy.loginfo(
            "[chess_manipulation/pick_place] Dynamic gripper (sq=%.1fmm, waist=%.1fmm): "
            "open=%.3frad (gap=%.1fmm, c_in=%+.1fmm, c_out=%+.1fmm) | close=%.3frad (gap=%.1fmm)",
            self.g.square_size * 1000.0, waist_d * 1000.0,
            self.q_open, go, c_in, c_out, self.q_close, gc)

        self.scene = moveit_commander.PlanningSceneInterface()
        self.arm = moveit_commander.MoveGroupCommander("arm", wait_for_servers=60.0)
        self.gripper = moveit_commander.MoveGroupCommander("gripper", wait_for_servers=60.0)
        self.arm.set_pose_reference_frame("base_footprint")
        self.arm.set_end_effector_link("tcp_link")
        self.arm.set_planning_time(5.0)
        self.arm.set_num_planning_attempts(5)
        self.arm.set_goal_position_tolerance(0.003)
        self.arm.set_goal_orientation_tolerance(0.05)
        self.arm.set_max_velocity_scaling_factor(0.65)
        self.arm.set_max_acceleration_scaling_factor(0.60)
        self._last_scene_pose = None
        self._latest_js = None
        self._arm_joints = set(self.arm.get_active_joints())
        rospy.Subscriber("/joint_states", JointState, self._on_joint_states, queue_size=1)

        rospy.wait_for_service("/chess_sim/gripper/attach", timeout=15)
        self.attach_srv = rospy.ServiceProxy("/chess_sim/gripper/attach", Trigger)
        self.release_srv = rospy.ServiceProxy("/chess_sim/gripper/release", Trigger)
        self.replace_pub = rospy.Publisher("/chess_sim/replace_cmd", String, queue_size=5)
        self.castle_pub = rospy.Publisher("/chess_sim/castle_cmd", String, queue_size=5)
        self.arm_cmd_pub = rospy.Publisher("/arm_controller/command", JointTrajectory, queue_size=1)
        # Live sub-step progress topic forwarded straight into FlexBE App & Terminal logs
        self.progress_pub = rospy.Publisher("/chess_manipulation/progress", String, queue_size=20)
        rospy.loginfo("[chess_manipulation/pick_place] Ready (64/64 play_left/play_right + MoveIt Cartesian)")

    def _prog(self, text):
        """Log locally and publish live sub-step progress for FlexBE."""
        rospy.loginfo("[chess_manipulation/pick_place] %s", text)
        self.progress_pub.publish(String(data=text))

    # ------------------------------------------------------- transforms & scene
    def location_in_base(self, label, z_above_board):
        """Compute (x, y, z) of a square or graveyard slot in live base_footprint."""
        bx, by = self.g.location_board(label)
        self.g.base_offset = 0.0
        wx, wy, wz = self.g.to_robot(bx, by, z_above_board)  # world coords (robot home = origin)
        return world_to_base_point(wx, wy, wz, self.base.x, self.base.y, self.base.yaw)

    def update_planning_scene(self):
        """Place unified chess_table and human_opponent in live base_footprint (skips if base unmoved)."""
        rx, ry, ryaw = self.base.x, self.base.y, self.base.yaw
        if self._last_scene_pose is not None:
            lx, ly, lyaw = self._last_scene_pose
            if math.hypot(rx - lx, ry - ly) < 0.008 and abs(ryaw - lyaw) < 0.02:
                return
        self._last_scene_pose = (rx, ry, ryaw)
        x0, x1, y_min, y_max = self.g.table_bounds_world()
        sx = x1 - x0
        sy = y_max - y_min
        yc = 0.5 * (y_min + y_max)
        qz, qw = math.sin(-ryaw / 2.0), math.cos(-ryaw / 2.0)

        # 1. Unified chess table + integrated 2x8 graveyard (auto-mirrored on 180-deg Black table!)
        tx, ty, tz = world_to_base_point(
            self.g.board_x, yc, self.g.board_z - 0.015, rx, ry, ryaw)
        table = PoseStamped()
        table.header.frame_id = "base_footprint"
        table.pose.position.x, table.pose.position.y, table.pose.position.z = tx, ty, tz
        table.pose.orientation.z, table.pose.orientation.w = qz, qw
        self.scene.add_box("chess_table", table, size=(sx, sy, 0.016))

        # 2. Seated human opponent safety box on the black side
        hx, hy, hz = world_to_base_point(
            self.g.board_x + 4 * self.g.square_size + 0.42, self.g.board_y, 0.55, rx, ry, ryaw)
        hpose = PoseStamped()
        hpose.header.frame_id = "base_footprint"
        hpose.pose.position.x, hpose.pose.position.y, hpose.pose.position.z = hx, hy, hz
        hpose.pose.orientation.z, hpose.pose.orientation.w = qz, qw
        self.scene.add_box("human_opponent", hpose, size=(0.45, 0.55, 1.10))
        rospy.sleep(0.15)

    def _attach_held_piece(self):
        p = PoseStamped()
        p.header.frame_id = "tcp_link"
        p.pose.orientation.w = 1.0
        cyl_h = max(0.032, min(0.060, self.g.king_height * 0.78))
        cyl_r = max(0.008, self.g.piece_waist_diameter * 0.78)
        self.scene.add_cylinder("held_piece", p, height=cyl_h, radius=cyl_r)
        self.scene.attach_box("tcp_link", "held_piece", touch_links=GRIPPER_TOUCH_LINKS)

    def _detach_held_piece(self):
        self.scene.remove_attached_object("tcp_link", name="held_piece")
        self.scene.remove_world_object("held_piece")

    def _on_joint_states(self, msg):
        if msg.name and msg.position:
            self._latest_js = msg

    def _fresh_robot_state(self, timeout=5.0):
        """Build a MoveIt RobotState directly from /joint_states in pure Python.

        Never calls C++ MoveGroupInterface::getCurrentState(1.0), which segfaults (-11)
        when Gazebo RTF dips and /joint_states lags > 1 s!
        """
        js = None
        for _ in range(3):
            try:
                js = rospy.wait_for_message("/joint_states", JointState, timeout=timeout)
                if js.name and js.position:
                    self._latest_js = js
                    break
            except Exception:
                js = self._latest_js
                if js is not None:
                    break
                rospy.sleep(0.25)
        if js is None:
            return None
        rs = RobotState()
        rs.joint_state = js
        return rs

    # ------------------------------------------------------- MoveIt execution
    def _exec_plan(self, group, label, retries=4):
        """Plan and execute with automatic retry on BOTH planning failure and execution timeout."""
        for attempt in range(retries):
            rospy.sleep(0.18)
            rs = self._fresh_robot_state()
            if rs is not None:
                group.set_start_state(rs)
            else:
                group.set_start_state_to_current_state()
            res = group.plan()
            ok_p, traj = (res[0], res[1]) if isinstance(res, tuple) else (bool(res.joint_trajectory.points), res)
            if not ok_p or not traj.joint_trajectory.points:
                rospy.logwarn("[ARM] %s -> %s plan attempt %d/%d empty, retrying...",
                              group.get_name(), label, attempt + 1, retries)
                if attempt + 1 < retries:
                    rospy.sleep(0.25)
                    continue
                raise RuntimeError("%s plan failed for %s after %d attempts" % (group.get_name(), label, retries))
            ok_e = group.execute(traj, wait=True)
            group.stop()
            group.clear_pose_targets()
            rospy.sleep(0.15)
            if ok_e:
                rospy.loginfo("[ARM] %s -> %s OK", group.get_name(), label)
                return
            rospy.logwarn("[ARM] %s -> %s execute attempt %d/%d failed, re-planning from live state...",
                          group.get_name(), label, attempt + 1, retries)
            self._prog("MoveIt retry %d/%d for %s -> %s (re-planning from live state)" % (
                attempt + 1, retries, group.get_name(), label))
            rospy.sleep(0.35)
        raise RuntimeError("%s execute failed for %s after %d attempts" % (group.get_name(), label, retries))

    def _direct_arm_home(self, duration=2.5):
        """Fallback direct JointTrajectory home if MoveIt hits repeated CONTROL_FAILED on fold-home."""
        jt = JointTrajectory()
        jt.joint_names = list(self.arm.get_active_joints())
        pt = JointTrajectoryPoint(positions=[0.0] * len(jt.joint_names),
                                  time_from_start=rospy.Duration(duration))
        jt.points = [pt]
        self._prog("Arm -> home via direct trajectory fallback (%.1fs)" % duration)
        self.arm_cmd_pub.publish(jt)
        deadline = rospy.Time.now() + rospy.Duration(duration + 2.0)
        while not rospy.is_shutdown() and rospy.Time.now() < deadline:
            if self._is_arm_at_home(tol=0.10):
                break
            rospy.sleep(0.15)

    def _is_arm_at_home(self, tol=0.08):
        """Return True if all 6 arm joints are near 0 rad using pure-Python /joint_states (no C++ crash)."""
        js = self._latest_js
        if js is None:
            return False
        vals = [pos for name, pos in zip(js.name, js.position) if name in self._arm_joints]
        return len(vals) == len(self._arm_joints) and max(abs(v) for v in vals) < tol

    def move_named(self, group, name):
        if group == self.arm and name == "home" and self._is_arm_at_home():
            rospy.loginfo("[ARM] arm already at home -> skipping redundant plan")
            return
        if group == self.gripper and name in ("open", "close"):
            q_target = self.q_open if name == "open" else self.q_close
            group.set_joint_value_target([q_target])
            self._exec_plan(group, "%s (%.3f rad)" % (name, q_target), retries=4)
            return
        group.set_named_target(name)
        try:
            self._exec_plan(group, name, retries=4)
        except RuntimeError:
            if group == self.arm and name == "home":
                # Never abort a pick/place or stop FlexBE just because MoveIt failed folding home!
                self._direct_arm_home()
                return
            raise

    def move_pose(self, x, y, z, label, cartesian=False, yaw=0.0):
        """Move tcp_link to (x, y, z) pointing straight down; returns wrist yaw that succeeded."""
        r = math.hypot(x, y)
        rospy.loginfo("[ARM] Target %s in base: (%.3f, %.3f, %.3f) r=%.3f m yaw=%.2f",
                      label, x, y, z, r, yaw)
        pose = make_topdown_pose(x, y, z, yaw=yaw)
        if cartesian:
            for c_try in range(2):
                rospy.sleep(0.15)
                rs = self._fresh_robot_state()
                if rs is not None:
                    self.arm.set_start_state(rs)
                (plan, frac) = self.arm.compute_cartesian_path([pose], 0.005, True)
                if frac >= 0.90 and plan.joint_trajectory.points:
                    if rs is not None:
                        try:
                            plan = self.arm.retime_trajectory(
                                rs, plan,
                                velocity_scaling_factor=0.55, acceleration_scaling_factor=0.50)
                        except Exception as exc:
                            rospy.logwarn("[ARM] retime_trajectory skipped (%s), using native Cartesian timing", exc)
                    if self.arm.execute(plan, wait=True):
                        self.arm.stop()
                        rospy.sleep(0.15)
                        rospy.loginfo("[ARM] %s OK (cartesian %.0f%%)", label, frac * 100.0)
                        return yaw
                    self.arm.stop()
                    rospy.logwarn("[ARM] Cartesian execute %d/2 failed for %s -> retrying...", c_try + 1, label)
                else:
                    rospy.logwarn("[ARM] Cartesian %.0f%% (try %d/2) for %s", frac * 100.0, c_try + 1, label)
                    break
            rospy.logwarn("[ARM] Falling back to multi-yaw OMPL for %s", label)

        # Try requested yaw first, then +-90 deg, 180 deg, +-45 deg if IK hits a joint limit
        yaws = [yaw] + [a for a in (0.0, math.pi / 2.0, -math.pi / 2.0, math.pi,
                                    math.pi / 4.0, -math.pi / 4.0) if abs(a - yaw) > 0.1]
        last_err = None
        for cand_yaw in yaws:
            cand = make_topdown_pose(x, y, z, yaw=cand_yaw)
            self.arm.set_pose_target(cand)
            try:
                self._exec_plan(self.arm, "%s (yaw=%.2f)" % (label, cand_yaw), retries=3)
                return cand_yaw
            except RuntimeError as exc:
                last_err = exc
        raise last_err

    # ------------------------------------------------------- full pick & place
    def pick_and_place(self, from_label, to_label, promote_color=None, promote_type=None):
        """Drive to pick preset, grasp piece, optionally switch side preset, and place."""
        p_pick = preset_for_location(from_label, g=self.g, presets=self.base.presets)
        p_place = preset_for_location(to_label, g=self.g, presets=self.base.presets)
        self._prog("%s (%s) -> %s (%s)" % (from_label, p_pick, to_label, p_place))

        # Keep arm folded safely at home before driving base
        self._prog("Arm -> home (safe travel pose)")
        self.move_named(self.arm, "home")
        self._prog("Base -> driving to %s (odom + IMU + LiDAR)" % p_pick)
        self.base.go_preset(p_pick)
        rospy.sleep(0.45)  # static LiDAR snap (+-1.5 mm) before computing exact square target!
        self._prog("Base -> arrived at %s (x=%.3f, y=%.3f, yaw=%.2f)" % (
            p_pick, self.base.x, self.base.y, self.base.yaw))
        self.update_planning_scene()

        self._prog("Gripper -> open | Arm -> ready")
        self.move_named(self.gripper, "open")
        self.move_named(self.arm, "ready")

        # 1. Travel over source square -> vertical Cartesian descent (same yaw!) -> grasp -> lift
        t_from = self.location_in_base(from_label, self.g.travel_height)
        g_from = self.location_in_base(from_label, self.g.grasp_height)
        self._prog("Pick %s: arm -> travel above %s" % (from_label, from_label))
        pick_yaw = self.move_pose(*t_from, "%s travel" % from_label)
        self._prog("Pick %s: vertical Cartesian descent -> grasp" % from_label)
        pick_yaw = self.move_pose(*g_from, "%s grasp" % from_label, cartesian=True, yaw=pick_yaw)
        self._prog("Pick %s: gripper -> close" % from_label)
        self.move_named(self.gripper, "close")

        # Retry virtual grasp up to 3 times (handles 1-tick /gazebo/link_states lag or arm settling)
        att = None
        for att_try in range(3):
            rospy.sleep(0.20)
            try:
                att = self.attach_srv()
            except Exception as exc:
                rospy.logwarn("[ARM] attach_srv RPC error (%d/3): %s", att_try + 1, exc)
                att = None
                continue
            if att.success:
                break
            rospy.logwarn("[ARM] attach attempt %d/3 failed (%s) -> retrying...", att_try + 1, att.message)
            if att_try == 1:
                # Re-settle gripper on exact grasp point before final attach attempt
                self.move_pose(*g_from, "%s grasp retry" % from_label, cartesian=True, yaw=pick_yaw)
        self._prog("Pick %s: attach=%s (%s)" % (
            from_label, bool(att and att.success), att.message if att else "service error"))
        if not att or not att.success:
            self.move_named(self.gripper, "open")
            self.move_named(self.arm, "home")
            raise RuntimeError("Virtual grasp failed at %s: %s" % (
                from_label, att.message if att else "service error"))

        self._attach_held_piece()
        self._prog("Pick %s: vertical lift -> travel height" % from_label)
        self.move_pose(*t_from, "%s lift" % from_label, cartesian=True, yaw=pick_yaw)

        # Optional pawn promotion model swap while holding piece
        if promote_color and promote_type:
            self._prog("Promotion: swapping piece -> %s %s" % (promote_color, promote_type))
            self.replace_pub.publish(String(data="%s %s" % (promote_color, promote_type)))
            rospy.sleep(0.50)  # let Gazebo delete pawn & spawn promoted piece at TCP

        # 2. Always fold arm to home -> ready before placing (even on same-pose moves like h1->g2!)
        #    Resets cramped elbow / joint-limit states after pick & guarantees a clean OMPL start state.
        if p_place != p_pick:
            self._prog("Arm -> home | Base -> switching %s -> %s" % (p_pick, p_place))
            self.move_named(self.arm, "home")
            self.base.go_preset(p_place)
            rospy.sleep(0.45)  # static LiDAR snap (+-1.5 mm) before computing exact place target!
            self._prog("Base -> arrived at %s (x=%.3f, y=%.3f, yaw=%.2f)" % (
                p_place, self.base.x, self.base.y, self.base.yaw))
            self.update_planning_scene()
            self._prog("Arm -> ready")
            self.move_named(self.arm, "ready")
        else:
            self._prog("Arm -> home -> ready (resetting elbow/joint limits on same preset %s)" % p_pick)
            self.move_named(self.arm, "home")
            self.move_named(self.arm, "ready")

        # 3. Travel over destination -> vertical Cartesian descent (same yaw!) -> release -> retreat
        t_to = self.location_in_base(to_label, self.g.travel_height)
        g_to = self.location_in_base(to_label, self.g.grasp_height)
        self._prog("Place %s: arm -> travel above %s" % (to_label, to_label))
        place_yaw = self.move_pose(*t_to, "%s travel" % to_label, yaw=pick_yaw)
        self._prog("Place %s: vertical Cartesian descent -> place" % to_label)
        place_yaw = self.move_pose(*g_to, "%s place" % to_label, cartesian=True, yaw=place_yaw)
        for rel_try in range(3):
            try:
                self.release_srv()
                break
            except Exception as exc:
                rospy.logwarn("[ARM] release_srv retry %d/3: %s", rel_try + 1, exc)
                rospy.sleep(0.25)
        self._detach_held_piece()
        self._prog("Place %s: released | gripper -> open | vertical retreat" % to_label)
        self.move_named(self.gripper, "open")
        self.move_pose(*t_to, "%s retreat" % to_label, cartesian=True, yaw=place_yaw)
        self._prog("Arm -> home | Completed %s (%s) -> %s (%s)!" % (
            from_label, p_pick, to_label, p_place))
        self.move_named(self.arm, "home")


def run_server():
    executor = PickPlaceExecutor()
    res_pub = rospy.Publisher("/chess_manipulation/move_result", String, queue_size=5)

    def _on_cmd(msg):
        """Accept commands: 'e2 e4', 'e5 graveyard-0', 'e7 e8 white queen', or 'CASTLE e1 g1 h1 f1'."""
        rospy.loginfo("[PICK_PLACE] Received command: '%s'", msg.data)
        parts = msg.data.strip().split()
        if len(parts) < 2:
            res_pub.publish(String(data="FAIL: expected '<from> <to> [color piece_type]'"))
            return
        if parts[0] == "CASTLE" and len(parts) == 5:
            k_from, k_to, r_from, r_to = parts[1], parts[2], parts[3], parts[4]
            side = "O-O (Kingside)" if k_to.startswith("g") else "O-O-O (Queenside)"
            executor._prog(
                "CASTLING %s (no arm): Please move White King %s->%s and Rook %s->%s (auto-applied in sim!)" % (
                    side, k_from, k_to, r_from, r_to))
            executor.castle_pub.publish(String(data="%s %s %s %s" % (k_from, k_to, r_from, r_to)))
            rospy.sleep(0.50)
            out = "OK CASTLE->%s%s" % (k_from, k_to)
            rospy.loginfo("[PICK_PLACE] Published move_result: %s", out)
            res_pub.publish(String(data=out))
            return
        try:
            p_col = parts[2] if len(parts) >= 4 else None
            p_typ = parts[3] if len(parts) >= 4 else None
            executor.pick_and_place(parts[0], parts[1], promote_color=p_col, promote_type=p_typ)
            out = "OK %s->%s" % (parts[0], parts[1])
            rospy.loginfo("[PICK_PLACE] Published move_result: %s", out)
            res_pub.publish(String(data=out))
        except Exception as exc:
            rospy.logerr("[PICK_PLACE] Command '%s' failed: %s", msg.data, exc)
            out = "FAIL %s->%s: %s" % (parts[0], parts[1], exc)
            res_pub.publish(String(data=out))

    rospy.Subscriber("/chess_manipulation/move_cmd", String, _on_cmd, queue_size=1)
    rospy.Service("/chess_manipulation/arm_home", Trigger,
                  lambda _r: (executor.move_named(executor.arm, "home"),
                              TriggerResponse(True, "Arm at home"))[1])
    rospy.loginfo("[PICK_PLACE] Server listening on /chess_manipulation/move_cmd")
    rospy.spin()


def main():
    moveit_commander.roscpp_initialize(sys.argv)
    rospy.init_node("pick_place_node", anonymous=("--server" not in sys.argv))
    args = rospy.myargv(argv=sys.argv)[1:]
    try:
        if not args or "--server" in args:
            run_server()
        else:
            if len(args) < 2:
                print("Usage: rosrun chess_manipulation pick_place_node.py <from_sq> <to_sq>")
                return 1
            PickPlaceExecutor().pick_and_place(args[0], args[1])
    finally:
        moveit_commander.roscpp_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
