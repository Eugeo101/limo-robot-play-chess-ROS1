#!/usr/bin/env python3
"""Part C (Real Hardware): Real myCobot 280 MoveIt Pick-and-Place Node (Zero Gazebo Dependencies!).

Separate real-hardware node (leaves Gazebo pick_place_node.py 100% untouched).

Key real-hardware differences vs Gazebo pick_place_node.py:
  1. NO virtual-grasp Gazebo services (/chess_sim/gripper/attach, /release, /replace_cmd, /castle_cmd)!
     Uses pure physical parallel-gripper grasping via MoveIt -> mycobot_driver_real_hw.py.
  2. Applies fine real-world vertical trim `real_hw.z_grasp_trim` [m] from board_real_hw.yaml
     so you can tune pad contact height by +-1 mm on site without touching code.
  3. Conservative real-arm velocity/acceleration scaling (0.35 / 0.30) & 0.60 s physical grip dwell.
  4. Physical Castling & Pawn Promotion log clear on-screen/FlexBE human-assist instructions
     and pause cleanly so the human can perform the physical swap/castle!

Exposes identical ROS topics as Gazebo so FlexBE runs unchanged:
  - Sub: /chess_manipulation/move_cmd    (String)
  - Pub: /chess_manipulation/move_result (String)
  - Pub: /chess_manipulation/progress    (String)
"""
import math
import sys

import moveit_commander
import rospy
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.msg import RobotState
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from robot_chess_sim.board_geometry import BoardGeometry
from robot_chess_sim.pieces import PIECE_GRIP_RADIUS

from base_driver_real_hw import BaseDriverRealHW

GRIPPER_JAW_THICKNESS_MM = 13.15
GRIPPER_TOUCH_LINKS = [
    "gripper_base",
    "gripper_left1", "gripper_left2", "gripper_left3",
    "gripper_right1", "gripper_right2", "gripper_right3",
    "joint6_flange", "tcp_link",
]


def gripper_gap_mm(q):
    lx = -0.012 + (-0.027 * math.cos(q) - 0.016 * math.sin(q))
    return (-2.0 * lx - 0.0388) * 1000.0


def solve_gripper_angle(target_gap_mm, q_min=-0.68, q_max=0.10):
    lo, hi = q_min, q_max
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if gripper_gap_mm(mid) < target_gap_mm:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def compute_gripper_angles(square_size_m, waist_diameter_m, neighbor_radius_m=0.0085, squeeze_mm=0.8):
    """Minimax open angle + slightly firmer real-rubber squeeze (0.8 mm) so wooden/plastic pieces never slip."""
    d_waist = waist_diameter_m * 1000.0
    sq_mm = square_size_m * 1000.0
    r_nb = neighbor_radius_m * 1000.0
    opt_open_gap = max(d_waist + 4.0, min(40.0, sq_mm - r_nb - GRIPPER_JAW_THICKNESS_MM + 0.5 * d_waist))
    close_gap = max(6.5, d_waist - squeeze_mm)
    return solve_gripper_angle(opt_open_gap), solve_gripper_angle(close_gap)


def make_topdown_pose(x, y, z, yaw=0.0):
    p = Pose()
    p.position.x, p.position.y, p.position.z = float(x), float(y), float(z)
    p.orientation.x = math.cos(yaw / 2.0)
    p.orientation.y = math.sin(yaw / 2.0)
    p.orientation.z = 0.0
    p.orientation.w = 0.0
    return p


def world_to_base_point(wx, wy, wz, rx, ry, ryaw):
    dx, dy = wx - rx, wy - ry
    c, s = math.cos(-ryaw), math.sin(-ryaw)
    return (c * dx - s * dy, s * dx + c * dy, float(wz))


class PickPlaceExecutorRealHW(object):

    def __init__(self, base_driver=None):
        board_cfg = rospy.get_param("/chess_hw/board", rospy.get_param("/chess_sim/board", {}))
        hw_cfg = rospy.get_param("/chess_hw/real_hw", {})
        self.g = BoardGeometry.from_dict(board_cfg)
        self.base = base_driver or BaseDriverRealHW()
        self.z_grasp_trim = float(hw_cfg.get("z_grasp_trim", 0.0))
        self.gripper_dwell = float(hw_cfg.get("gripper_dwell_s", 0.60))
        vel_scale = float(hw_cfg.get("arm_vel_scale", 0.35))
        acc_scale = float(hw_cfg.get("arm_acc_scale", 0.30))

        waist_d = float(board_cfg.get("piece_waist_diameter", 2.0 * PIECE_GRIP_RADIUS))
        nb_r = float(board_cfg.get("piece_neighbor_radius", 0.0085))
        self.q_open, self.q_close = compute_gripper_angles(self.g.square_size, waist_d, nb_r)
        rospy.loginfo("[real_hw/pick_place] Dynamic gripper: open=%.3f rad (%.1f mm) | close=%.3f rad (%.1f mm) | z_trim=%+.1f mm",
                      self.q_open, gripper_gap_mm(self.q_open),
                      self.q_close, gripper_gap_mm(self.q_close), self.z_grasp_trim * 1000.0)

        self.scene = moveit_commander.PlanningSceneInterface()
        self.arm = moveit_commander.MoveGroupCommander("arm", wait_for_servers=60.0)
        self.gripper = moveit_commander.MoveGroupCommander("gripper", wait_for_servers=60.0)
        self.arm.set_pose_reference_frame("base_footprint")
        self.arm.set_end_effector_link("tcp_link")
        self.arm.set_planning_time(5.0)
        self.arm.set_num_planning_attempts(5)
        self.arm.set_goal_position_tolerance(0.003)
        self.arm.set_goal_orientation_tolerance(0.05)
        self.arm.set_max_velocity_scaling_factor(vel_scale)
        self.arm.set_max_acceleration_scaling_factor(acc_scale)

        self._last_scene_pose = None
        self._latest_js = None
        self._arm_joints = set(self.arm.get_active_joints())
        rospy.Subscriber("/joint_states", JointState, self._on_joint_states, queue_size=1)
        self.arm_cmd_pub = rospy.Publisher("/arm_controller/command", JointTrajectory, queue_size=1)
        self.progress_pub = rospy.Publisher("/chess_manipulation/progress", String, queue_size=20)
        rospy.loginfo("[real_hw/pick_place] Ready (vel=%.2f, acc=%.2f, zero Gazebo dependencies!)",
                      vel_scale, acc_scale)

    def _prog(self, text):
        rospy.loginfo("[real_hw/pick_place] %s", text)
        self.progress_pub.publish(String(data="[REAL HW] " + text))

    def location_in_base(self, label, z_above_board):
        bx, by = self.g.location_board(label)
        self.g.base_offset = 0.0
        wx, wy, wz = self.g.to_robot(bx, by, z_above_board)
        return world_to_base_point(wx, wy, wz, self.base.x, self.base.y, self.base.yaw)

    def update_planning_scene(self):
        rx, ry, ryaw = self.base.x, self.base.y, self.base.yaw
        if self._last_scene_pose is not None:
            lx, ly, lyaw = self._last_scene_pose
            if math.hypot(rx - lx, ry - ly) < 0.008 and abs(ryaw - lyaw) < 0.02:
                return
        self._last_scene_pose = (rx, ry, ryaw)
        x0, x1, y_min, y_max = self.g.table_bounds_world()
        qz, qw = math.sin(-ryaw / 2.0), math.cos(-ryaw / 2.0)

        tx, ty, tz = world_to_base_point(
            self.g.board_x, 0.5 * (y_min + y_max), self.g.board_z - 0.015, rx, ry, ryaw)
        table = PoseStamped()
        table.header.frame_id = "base_footprint"
        table.pose.position.x, table.pose.position.y, table.pose.position.z = tx, ty, tz
        table.pose.orientation.z, table.pose.orientation.w = qz, qw
        self.scene.add_box("chess_table", table, size=(x1 - x0, y_max - y_min, 0.016))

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

    def _exec_plan(self, group, label, retries=4):
        for attempt in range(retries):
            rospy.sleep(0.15)
            rs = self._fresh_robot_state()
            if rs is not None:
                group.set_start_state(rs)
            else:
                group.set_start_state_to_current_state()
            res = group.plan()
            ok_p, traj = (res[0], res[1]) if isinstance(res, tuple) else (bool(res.joint_trajectory.points), res)
            if not ok_p or not traj.joint_trajectory.points:
                rospy.logwarn("[real_hw/ARM] %s -> %s plan attempt %d/%d empty",
                              group.get_name(), label, attempt + 1, retries)
                if attempt + 1 < retries:
                    rospy.sleep(0.25)
                    continue
                raise RuntimeError("%s plan failed for %s" % (group.get_name(), label))
            ok_e = group.execute(traj, wait=True)
            group.stop()
            group.clear_pose_targets()
            rospy.sleep(0.15)
            if ok_e:
                return
            rospy.logwarn("[real_hw/ARM] %s -> %s execute attempt %d/%d failed, retrying...",
                          group.get_name(), label, attempt + 1, retries)
            rospy.sleep(0.35)
        raise RuntimeError("%s execute failed for %s" % (group.get_name(), label))

    def _direct_arm_home(self, duration=3.0):
        jt = JointTrajectory()
        jt.joint_names = list(self.arm.get_active_joints())
        jt.points = [JointTrajectoryPoint(positions=[0.0] * len(jt.joint_names),
                                          time_from_start=rospy.Duration(duration))]
        self._prog("Arm -> home via direct safety trajectory (%.1fs)" % duration)
        self.arm_cmd_pub.publish(jt)
        deadline = rospy.Time.now() + rospy.Duration(duration + 2.5)
        while not rospy.is_shutdown() and rospy.Time.now() < deadline:
            if self._is_arm_at_home(tol=0.10):
                break
            rospy.sleep(0.15)

    def _is_arm_at_home(self, tol=0.08):
        js = self._latest_js
        if js is None:
            return False
        vals = [pos for name, pos in zip(js.name, js.position) if name in self._arm_joints]
        return len(vals) == len(self._arm_joints) and max(abs(v) for v in vals) < tol

    def move_named(self, group, name):
        if group == self.arm and name == "home" and self._is_arm_at_home():
            return
        if group == self.gripper and name in ("open", "close"):
            q_target = self.q_open if name == "open" else self.q_close
            group.set_joint_value_target([q_target])
            self._exec_plan(group, "%s (%.3f rad)" % (name, q_target), retries=4)
            rospy.sleep(self.gripper_dwell)
            return
        group.set_named_target(name)
        try:
            self._exec_plan(group, name, retries=4)
        except RuntimeError:
            if group == self.arm and name == "home":
                self._direct_arm_home()
                return
            raise

    def move_pose(self, x, y, z, label, cartesian=False, yaw=0.0):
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
                                rs, plan, velocity_scaling_factor=0.35, acceleration_scaling_factor=0.30)
                        except Exception:
                            pass
                    if self.arm.execute(plan, wait=True):
                        self.arm.stop()
                        rospy.sleep(0.15)
                        return yaw
                    self.arm.stop()
                else:
                    break
        yaws = [yaw] + [a for a in (0.0, math.pi / 2.0, -math.pi / 2.0, math.pi,
                                    math.pi / 4.0, -math.pi / 4.0) if abs(a - yaw) > 0.1]
        last_err = None
        for cand_yaw in yaws:
            self.arm.set_pose_target(make_topdown_pose(x, y, z, yaw=cand_yaw))
            try:
                self._exec_plan(self.arm, "%s (yaw=%.2f)" % (label, cand_yaw), retries=3)
                return cand_yaw
            except RuntimeError as exc:
                last_err = exc
        raise last_err

    def pick_and_place(self, from_label, to_label, promote_color=None, promote_type=None):
        p_pick = self.g.preset_for_location(from_label, presets=self.base.presets)
        p_place = self.g.preset_for_location(to_label, presets=self.base.presets)
        self._prog("%s (%s) -> %s (%s)" % (from_label, p_pick, to_label, p_place))

        self._prog("Arm -> home (safe travel)")
        self.move_named(self.arm, "home")
        self._prog("Base -> driving to %s" % p_pick)
        self.base.go_preset(p_pick)
        rospy.sleep(0.35)
        self.update_planning_scene()

        self._prog("Gripper -> open | Arm -> ready")
        self.move_named(self.gripper, "open")
        self.move_named(self.arm, "ready")

        # 1. Pick real piece with physical parallel-gripper squeeze
        grasp_z = self.g.grasp_height + self.z_grasp_trim
        t_from = self.location_in_base(from_label, self.g.travel_height)
        g_from = self.location_in_base(from_label, grasp_z)
        self._prog("Pick %s: travel -> vertical Cartesian descent -> physical grip" % from_label)
        pick_yaw = self.move_pose(*t_from, "%s travel" % from_label)
        pick_yaw = self.move_pose(*g_from, "%s grasp" % from_label, cartesian=True, yaw=pick_yaw)
        self.move_named(self.gripper, "close")
        self._attach_held_piece()
        self._prog("Pick %s: vertical lift" % from_label)
        self.move_pose(*t_from, "%s lift" % from_label, cartesian=True, yaw=pick_yaw)

        # 2. Always fold home -> ready before placing (resets elbow/joint limits even on same preset!)
        if p_place != p_pick:
            self._prog("Arm -> home | Base -> switching %s -> %s" % (p_pick, p_place))
            self.move_named(self.arm, "home")
            self.base.go_preset(p_place)
            rospy.sleep(0.35)
            self.update_planning_scene()
            self.move_named(self.arm, "ready")
        else:
            self._prog("Arm -> home -> ready (same preset %s)" % p_pick)
            self.move_named(self.arm, "home")
            self.move_named(self.arm, "ready")

        # 3. Place real piece gently onto board (+2 mm release height lets gravity seat piece flat!)
        t_to = self.location_in_base(to_label, self.g.travel_height)
        g_to = self.location_in_base(to_label, grasp_z + 0.002)
        self._prog("Place %s: travel -> vertical descent -> release -> retreat" % to_label)
        place_yaw = self.move_pose(*t_to, "%s travel" % to_label, yaw=pick_yaw)
        place_yaw = self.move_pose(*g_to, "%s place" % to_label, cartesian=True, yaw=place_yaw)
        self._detach_held_piece()
        self.move_named(self.gripper, "open")
        self.move_pose(*t_to, "%s retreat" % to_label, cartesian=True, yaw=place_yaw)
        self.move_named(self.arm, "home")

        if promote_color and promote_type:
            self._prog("PROMOTION (HUMAN ASSIST): Please replace pawn on %s with %s %s! (5s pause)" % (
                to_label, promote_color.upper(), promote_type.upper()))
            rospy.sleep(5.0)
        self._prog("Completed %s -> %s!" % (from_label, to_label))


def run_server():
    executor = PickPlaceExecutorRealHW()
    res_pub = rospy.Publisher("/chess_manipulation/move_result", String, queue_size=5)

    def _on_cmd(msg):
        parts = msg.data.strip().split()
        if not parts:
            return
        if parts[0] == "CASTLE" and len(parts) == 5:
            k_from, k_to, r_from, r_to = parts[1:5]
            side = "O-O" if k_to[0] == "g" else "O-O-O"
            executor._prog("CASTLING %s (HUMAN ASSIST): Please move King %s->%s and Rook %s->%s (6s pause)..." % (
                side, k_from, k_to, r_from, r_to))
            rospy.sleep(6.0)
            res_pub.publish(String(data="OK CASTLE->%s%s" % (k_from, k_to)))
            return
        if len(parts) < 2:
            res_pub.publish(String(data="FAIL invalid command: %s" % msg.data))
            return
        src, dst = parts[0], parts[1]
        p_col, p_type = (parts[2], parts[3]) if len(parts) >= 4 else (None, None)
        try:
            executor.pick_and_place(src, dst, p_col, p_type)
            res_pub.publish(String(data="OK %s->%s" % (src, dst)))
        except Exception as exc:
            rospy.logerr("[real_hw/pick_place] FAILED: %s", exc)
            res_pub.publish(String(data="FAIL %s" % exc))

    rospy.Subscriber("/chess_manipulation/move_cmd", String, _on_cmd, queue_size=5)
    rospy.loginfo("[real_hw/pick_place] Server listening on /chess_manipulation/move_cmd")
    rospy.spin()


if __name__ == "__main__":
    moveit_commander.roscpp_initialize(sys.argv)
    rospy.init_node("pick_place_node_real_hw", anonymous=("--server" not in sys.argv))
    args = rospy.myargv(argv=sys.argv)[1:]
    try:
        if not args or "--server" in args:
            run_server()
        else:
            PickPlaceExecutorRealHW().pick_and_place(args[0], args[1])
    finally:
        moveit_commander.roscpp_shutdown()
