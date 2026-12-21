#!/usr/bin/env python3
"""Step 6 (NON-OPTIMIZED BASELINE): Full-Board MoveIt Pick-and-Place Node.

Compare with pick_place_node.py (optimized):
  - Uses conservative 0.40 velocity/accel (0.35 Cartesian) scaling and 0.5/0.4 s settle sleeps.
  - Always refreshes Planning Scene obstacles (no base-pose change cache).

Features:
  - Automatically picks the right fixed base preset for every square/graveyard:
      files a-d (ranks 1-8)             -> play_left  (0.335, +0.230, yaw=0)
      files e-h (ranks 1-8) + graveyard -> play_right (0.335, -0.230, yaw=0)
  - Transforms board targets and MoveIt Planning Scene obstacles (chess_table,
    graveyard_stand, human_opponent) into live base_footprint using /odom + /limo/imu.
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
from std_msgs.msg import String
from std_srvs.srv import Trigger, TriggerResponse

from robot_chess_sim.board_geometry import BoardGeometry
from robot_chess_sim.pieces import PIECE_TYPE_NAME

# Reuse our clean 2D /odom + /limo/imu base driver
from base_driver import BaseDriver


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


def preset_for_location(label):
    """Choose best fixed base preset (wheels 100% outside table, 64/64 + 16/16 reach)."""
    if label.startswith("graveyard-"):
        idx = int(label.split("-")[1])
        row = idx % 8
        return "play_right_near" if row < 3 else ("play_right" if row < 5 else "play_right_far")
    sq = chess.parse_square(label)
    f, r = chess.square_file(sq), chess.square_rank(sq)
    if r == 0 and f in (4, 5):      # e1, f1 -> shortest reach from play_front (0.24 m)
        return "play_front"
    if f < 5:                       # files a-e -> left lane (slide straight along X by rank)
        return "play_left_near" if r < 3 else ("play_left" if r < 5 else "play_left_far")
    return "play_right_near" if r < 3 else ("play_right" if r < 5 else "play_right_far")


class PickPlaceExecutor(object):

    def __init__(self, base_driver=None):
        self.g = BoardGeometry.from_dict(rospy.get_param("/chess_sim/board", {}))
        self.base = base_driver or BaseDriver()

        self.scene = moveit_commander.PlanningSceneInterface()
        self.arm = moveit_commander.MoveGroupCommander("arm", wait_for_servers=60.0)
        self.gripper = moveit_commander.MoveGroupCommander("gripper", wait_for_servers=60.0)
        self.arm.set_pose_reference_frame("base_footprint")
        self.arm.set_end_effector_link("tcp_link")
        self.arm.set_planning_time(5.0)
        self.arm.set_num_planning_attempts(5)
        self.arm.set_goal_position_tolerance(0.003)
        self.arm.set_goal_orientation_tolerance(0.05)
        self.arm.set_max_velocity_scaling_factor(0.4)
        self.arm.set_max_acceleration_scaling_factor(0.4)

        rospy.wait_for_service("/chess_sim/gripper/attach", timeout=15)
        self.attach_srv = rospy.ServiceProxy("/chess_sim/gripper/attach", Trigger)
        self.release_srv = rospy.ServiceProxy("/chess_sim/gripper/release", Trigger)
        self.replace_pub = rospy.Publisher("/chess_sim/replace_cmd", String, queue_size=5)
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
        """Place unified chess_table and human_opponent in live base_footprint."""
        rx, ry, ryaw = self.base.x, self.base.y, self.base.yaw
        half_x = 4 * self.g.square_size + 0.075
        y_left = self.g.board_y + 4 * self.g.square_size + 0.010
        y_right = self.g.board_y - (4 * self.g.square_size + 0.065)
        yc = (y_left + y_right) / 2.0
        sy = y_left - y_right
        qz, qw = math.sin(-ryaw / 2.0), math.cos(-ryaw / 2.0)

        # 1. Unified chess table + graveyard (2 cm below board_z so open fingertips clear cleanly)
        tx, ty, tz = world_to_base_point(
            self.g.board_x, yc, self.g.board_z - 0.030, rx, ry, ryaw)
        table = PoseStamped()
        table.header.frame_id = "base_footprint"
        table.pose.position.x, table.pose.position.y, table.pose.position.z = tx, ty, tz
        table.pose.orientation.z, table.pose.orientation.w = qz, qw
        self.scene.add_box("chess_table", table, size=(2 * half_x, sy, 0.02))

        # 2. Seated human opponent safety box on the black side
        hx, hy, hz = world_to_base_point(
            self.g.board_x + 4 * self.g.square_size + 0.42, self.g.board_y, 0.55, rx, ry, ryaw)
        hpose = PoseStamped()
        hpose.header.frame_id = "base_footprint"
        hpose.pose.position.x, hpose.pose.position.y, hpose.pose.position.z = hx, hy, hz
        hpose.pose.orientation.z, hpose.pose.orientation.w = qz, qw
        self.scene.add_box("human_opponent", hpose, size=(0.45, 0.55, 1.10))
        rospy.sleep(0.3)

    def _attach_held_piece(self):
        p = PoseStamped()
        p.header.frame_id = "tcp_link"
        p.pose.orientation.w = 1.0
        self.scene.add_cylinder("held_piece", p, height=0.045, radius=0.011)
        self.scene.attach_box("tcp_link", "held_piece", touch_links=GRIPPER_TOUCH_LINKS)

    def _detach_held_piece(self):
        self.scene.remove_attached_object("tcp_link", name="held_piece")
        self.scene.remove_world_object("held_piece")

    # ------------------------------------------------------- MoveIt execution
    def _exec_plan(self, group, label, retries=2):
        for attempt in range(retries):
            rospy.sleep(0.5)  # let joint_states settle under llvmpipe
            group.set_start_state_to_current_state()
            res = group.plan()
            ok_p, traj = (res[0], res[1]) if isinstance(res, tuple) else (bool(res.joint_trajectory.points), res)
            if not ok_p or not traj.joint_trajectory.points:
                if attempt + 1 < retries:
                    continue
                raise RuntimeError("%s plan failed for %s" % (group.get_name(), label))
            ok_e = group.execute(traj, wait=True)
            group.stop()
            group.clear_pose_targets()
            rospy.sleep(0.4)
            if ok_e:
                rospy.loginfo("[ARM] %s -> %s OK", group.get_name(), label)
                return
            rospy.logwarn("[ARM] %s attempt %d failed, retrying...", label, attempt + 1)
        raise RuntimeError("%s execute failed for %s" % (group.get_name(), label))

    def _is_arm_at_home(self, tol=0.08):
        """Return True if all 6 arm joints are already near 0 rad (avoids redundant MoveIt plan)."""
        try:
            vals = self.arm.get_current_joint_values()
            return bool(vals) and max(abs(v) for v in vals) < tol
        except Exception:
            return False

    def move_named(self, group, name):
        if group == self.arm and name == "home" and self._is_arm_at_home():
            rospy.loginfo("[ARM] arm already at home -> skipping redundant plan")
            return
        group.set_named_target(name)
        self._exec_plan(group, name)

    def move_pose(self, x, y, z, label, cartesian=False, yaw=0.0):
        """Move tcp_link to (x, y, z) pointing straight down; returns wrist yaw that succeeded."""
        r = math.hypot(x, y)
        rospy.loginfo("[ARM] Target %s in base: (%.3f, %.3f, %.3f) r=%.3f m yaw=%.2f",
                      label, x, y, z, r, yaw)
        pose = make_topdown_pose(x, y, z, yaw=yaw)
        if cartesian:
            rospy.sleep(0.4)
            self.arm.set_start_state_to_current_state()
            (plan, frac) = self.arm.compute_cartesian_path([pose], 0.005, True)
            if frac >= 0.90 and plan.joint_trajectory.points:
                plan = self.arm.retime_trajectory(
                    self.arm.get_current_state(), plan,
                    velocity_scaling_factor=0.35, acceleration_scaling_factor=0.35)
                if self.arm.execute(plan, wait=True):
                    self.arm.stop()
                    rospy.sleep(0.3)
                    rospy.loginfo("[ARM] %s OK (cartesian %.0f%%)", label, frac * 100.0)
                    return yaw
            rospy.logwarn("[ARM] Cartesian %.0f%% for %s -> falling back to OMPL", frac * 100.0, label)

        # Try requested yaw first, then +-90 deg & 180 deg wrist yaw if IK hits a joint limit
        yaws = [yaw] + [a for a in (0.0, math.pi / 2.0, -math.pi / 2.0, math.pi) if abs(a - yaw) > 0.1]
        last_err = None
        for cand_yaw in yaws:
            cand = make_topdown_pose(x, y, z, yaw=cand_yaw)
            self.arm.set_pose_target(cand)
            try:
                self._exec_plan(self.arm, label, retries=2)
                return cand_yaw
            except RuntimeError as exc:
                last_err = exc
        raise last_err

    # ------------------------------------------------------- full pick & place
    def pick_and_place(self, from_label, to_label, promote_color=None, promote_type=None):
        """Drive to pick preset, grasp piece, optionally switch side preset, and place."""
        p_pick = preset_for_location(from_label)
        p_place = preset_for_location(to_label)
        self._prog("%s (%s) -> %s (%s)" % (from_label, p_pick, to_label, p_place))

        # Keep arm folded safely at home before driving base
        self._prog("Arm -> home (safe travel pose)")
        self.move_named(self.arm, "home")
        self._prog("Base -> driving to %s (LiDAR + IMU)" % p_pick)
        self.base.go_preset(p_pick)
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

        att = self.attach_srv()
        self._prog("Pick %s: attach=%s (%s)" % (from_label, att.success, att.message))
        if not att.success:
            self.move_named(self.gripper, "open")
            self.move_named(self.arm, "home")
            raise RuntimeError("Virtual grasp failed at %s: %s" % (from_label, att.message))

        self._attach_held_piece()
        self._prog("Pick %s: vertical lift -> travel height" % from_label)
        self.move_pose(*t_from, "%s lift" % from_label, cartesian=True, yaw=pick_yaw)

        # Optional pawn promotion model swap while holding piece
        if promote_color and promote_type:
            self._prog("Promotion: swapping piece -> %s %s" % (promote_color, promote_type))
            self.replace_pub.publish(String(data="%s %s" % (promote_color, promote_type)))
            rospy.sleep(0.25)

        # 2. If destination is on the opposite half/stop of the board, fold arm and drive
        if p_place != p_pick:
            self._prog("Arm -> home | Base -> switching %s -> %s" % (p_pick, p_place))
            self.move_named(self.arm, "home")
            self.base.go_preset(p_place)
            self._prog("Base -> arrived at %s (x=%.3f, y=%.3f, yaw=%.2f)" % (
                p_place, self.base.x, self.base.y, self.base.yaw))
            self.update_planning_scene()
            self._prog("Arm -> ready")
            self.move_named(self.arm, "ready")

        # 3. Travel over destination -> vertical Cartesian descent (same yaw!) -> release -> retreat
        t_to = self.location_in_base(to_label, self.g.travel_height)
        g_to = self.location_in_base(to_label, self.g.grasp_height)
        self._prog("Place %s: arm -> travel above %s" % (to_label, to_label))
        place_yaw = self.move_pose(*t_to, "%s travel" % to_label, yaw=pick_yaw)
        self._prog("Place %s: vertical Cartesian descent -> place" % to_label)
        place_yaw = self.move_pose(*g_to, "%s place" % to_label, cartesian=True, yaw=place_yaw)
        self.release_srv()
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
        """Accept commands: 'e2 e4', 'a7 a5', 'e5 graveyard-0', or 'e7 e8 white queen'."""
        rospy.loginfo("[PICK_PLACE] Received command: '%s'", msg.data)
        parts = msg.data.strip().split()
        if len(parts) < 2:
            res_pub.publish(String(data="FAIL: expected '<from> <to> [color piece_type]'"))
            return
        try:
            p_col = parts[2] if len(parts) >= 4 else None
            p_typ = parts[3] if len(parts) >= 4 else None
            executor.pick_and_place(parts[0], parts[1], promote_color=p_col, promote_type=p_typ)
            res_pub.publish(String(data="OK %s->%s" % (parts[0], parts[1])))
        except Exception as exc:
            rospy.logerr("[PICK_PLACE] Command '%s' failed: %s", msg.data, exc)
            res_pub.publish(String(data="FAIL: %s" % exc))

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
