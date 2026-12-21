#!/usr/bin/env python3
"""Part C (Real Hardware): Elephant Robotics myCobot 280 + Parallel Gripper ROS Driver.

Exposes the EXACT same MoveIt/ROS interfaces as our Gazebo simulation controllers:
  - Action:  /arm_controller/follow_joint_trajectory      (6 arm revolute joints)
  - Action:  /gripper_controller/follow_joint_trajectory  (gripper_controller -> pymycobot 0..100)
  - Topic:   /arm_controller/command                      (direct JointTrajectory fallback home)
  - Topic:   /joint_states                                (arm + gripper + 5 mimic + 4 wheel joints @ 15 Hz)
  - Service: /mycobot/release_servos                      (emergency relax all 6 servos)
  - Service: /mycobot/power_on                            (re-energize servos)

Differences vs old mycobot_driver.py (fixed for real AgileX LIMO Pro + myCobot 280):
  1. Uses exact URDF joint 'gripper_controller' + 5 mimic joints + 4 passive wheel joints
     so robot_state_publisher & MoveIt have zero missing-joint warnings.
  2. Default serial port is /dev/ttyACM0 (115200 baud for myCobot 280 M5; pass /dev/ttyUSB0
     or baud:=1000000 for myCobot 280 Pi) — never collides with LIMO base on /dev/ttyTHS1!
  3. Maps revolute gripper_controller q in [-0.68, +0.10] rad -> pymycobot gripper value [0..100].
  4. Includes ~dry_run:=true mode to verify MoveIt + FlexBE without energizing physical servos.
"""
import math
import threading

import actionlib
import rospy
from control_msgs.msg import FollowJointTrajectoryAction, FollowJointTrajectoryResult
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger, TriggerResponse
from trajectory_msgs.msg import JointTrajectory

ARM_JOINTS = [
    "joint2_to_joint1",
    "joint3_to_joint2",
    "joint4_to_joint3",
    "joint5_to_joint4",
    "joint6_to_joint5",
    "joint6output_to_joint6",
]
ARM_LIMITS = [
    (-2.85, 2.85), (-2.85, 2.85), (-2.85, 2.85),
    (-2.85, 2.85), (-2.85, 2.85), (-3.00, 3.00),
]
MIMIC_JOINTS = [
    ("gripper_base_to_gripper_left2", +1.0),
    ("gripper_left3_to_gripper_left1", -1.0),
    ("gripper_base_to_gripper_right3", -1.0),
    ("gripper_base_to_gripper_right2", -1.0),
    ("gripper_right3_to_gripper_right1", +1.0),
]
WHEEL_JOINTS = [
    "front_left_wheel",
    "front_right_wheel",
    "rear_left_wheel",
    "rear_right_wheel",
]


def clamp(val, lo, hi):
    return max(lo, min(hi, float(val)))


def gripper_rad_to_mc_value(q_rad, q_closed=-0.68, q_open=0.10, val_closed=0, val_open=100):
    """Map URDF revolute gripper_controller angle [rad] -> pymycobot integer [0..100]."""
    frac = clamp((q_rad - q_closed) / max(1e-6, (q_open - q_closed)), 0.0, 1.0)
    return int(round(val_closed + frac * (val_open - val_closed)))


class MyCobotRealHWDriver(object):

    def __init__(self):
        self.port = rospy.get_param("~port", "/dev/ttyACM0")
        self.baud = int(rospy.get_param("~baud", 115200))
        self.speed = int(clamp(rospy.get_param("~speed", 30), 10, 70))
        self.gripper_speed = int(clamp(rospy.get_param("~gripper_speed", 45), 15, 80))
        self.tolerance = float(rospy.get_param("~goal_tolerance", 0.05))
        self.dry_run = bool(rospy.get_param("~dry_run", False))
        # Calibration endpoints for physical parallel gripper [0=fully closed, 100=fully open]
        self.val_closed = int(rospy.get_param("~gripper_closed_value", 0))
        self.val_open = int(rospy.get_param("~gripper_open_value", 100))

        self.lock = threading.Lock()
        self.q = [0.0] * 6
        self.gripper_q = -0.46  # default safe minimax open stance [rad]
        self.mc = None

        if not self.dry_run:
            try:
                from pymycobot import MyCobot280 as MyCobot
            except ImportError:
                from pymycobot.mycobot import MyCobot
            rospy.loginfo("[real_hw/mycobot] Connecting to real myCobot 280 on %s @ %d baud...",
                          self.port, self.baud)
            self.mc = MyCobot(self.port, self.baud)
            rospy.sleep(0.3)
            self.mc.power_on()
            rospy.sleep(0.2)
            # Fresh mode (1): newest send_radians() overrides queued point smoothly during streaming
            self.mc.set_fresh_mode(1)
            # Initialize physical parallel gripper to open stance
            val0 = gripper_rad_to_mc_value(self.gripper_q, val_closed=self.val_closed, val_open=self.val_open)
            self.mc.set_gripper_value(val0, self.gripper_speed)
            rospy.sleep(0.4)
            self.read_angles()
            rospy.loginfo("[real_hw/mycobot] Connected! Live joints (rad): %s",
                          [round(x, 3) for x in self.q])
        else:
            rospy.logwarn("[real_hw/mycobot] DRY-RUN MODE ACTIVE — no serial commands sent to servos!")

        self.js_pub = rospy.Publisher("joint_states", JointState, queue_size=5)
        rospy.Timer(rospy.Duration(1.0 / 15.0), self.publish_joints)

        rospy.Subscriber("arm_controller/command", JointTrajectory, self._on_direct_arm_cmd, queue_size=1)
        rospy.Service("/mycobot/release_servos", Trigger, self._on_release_servos)
        rospy.Service("/mycobot/power_on", Trigger, self._on_power_on)

        self.arm_server = actionlib.SimpleActionServer(
            "arm_controller/follow_joint_trajectory", FollowJointTrajectoryAction,
            execute_cb=self.execute_arm, auto_start=False)
        self.gripper_server = actionlib.SimpleActionServer(
            "gripper_controller/follow_joint_trajectory", FollowJointTrajectoryAction,
            execute_cb=self.execute_gripper, auto_start=False)
        self.arm_server.start()
        self.gripper_server.start()
        rospy.loginfo("[real_hw/mycobot] Action servers ready (speed=%d%%, dry_run=%s)",
                      self.speed, self.dry_run)

    # ------------------------------------------------------- hardware I/O
    def read_angles(self):
        if self.dry_run or self.mc is None:
            return list(self.q)
        with self.lock:
            raw = self.mc.get_radians()
        if raw and len(raw) == 6 and all(math.isfinite(v) for v in raw):
            self.q = [float(v) for v in raw]
        return list(self.q)

    def _send_arm_radians(self, target):
        safe = [clamp(v, lo, hi) for v, (lo, hi) in zip(target, ARM_LIMITS)]
        if self.dry_run or self.mc is None:
            self.q = list(safe)
            return
        with self.lock:
            self.mc.send_radians(safe, self.speed)

    def publish_joints(self, _event=None):
        q = self.read_angles()
        msg = JointState()
        msg.header.stamp = rospy.Time.now()
        names = list(ARM_JOINTS) + ["gripper_controller"]
        pos = list(q) + [self.gripper_q]
        for mname, mult in MIMIC_JOINTS:
            names.append(mname)
            pos.append(self.gripper_q * mult)
        for wname in WHEEL_JOINTS:
            names.append(wname)
            pos.append(0.0)
        msg.name = names
        msg.position = pos
        self.js_pub.publish(msg)

    # ------------------------------------------------------- safety services
    def _on_release_servos(self, _req):
        if not self.dry_run and self.mc is not None:
            with self.lock:
                self.mc.release_all_servos()
        rospy.logwarn("[real_hw/mycobot] ALL SERVOS RELEASED (hold arm physically so it does not drop!)")
        return TriggerResponse(True, "All myCobot servos released")

    def _on_power_on(self, _req):
        if not self.dry_run and self.mc is not None:
            with self.lock:
                self.mc.power_on()
        rospy.loginfo("[real_hw/mycobot] Servos powered ON")
        return TriggerResponse(True, "myCobot servos powered ON")

    def _on_direct_arm_cmd(self, msg):
        """Support direct /arm_controller/command (used by _direct_arm_home safety fallback)."""
        if not msg.points or not msg.joint_names:
            return
        try:
            idx = [msg.joint_names.index(n) for n in ARM_JOINTS]
        except ValueError:
            return
        pt = msg.points[-1]
        target = [pt.positions[i] for i in idx]
        rospy.loginfo("[real_hw/mycobot] Direct trajectory command -> %s", [round(x, 2) for x in target])
        self._send_arm_radians(target)

    # ------------------------------------------------------- action callbacks
    def execute_arm(self, goal):
        traj = goal.trajectory
        if not traj.points:
            self.arm_server.set_succeeded(FollowJointTrajectoryResult(error_code=0))
            return
        try:
            index = [traj.joint_names.index(n) for n in ARM_JOINTS]
        except ValueError as exc:
            self.arm_server.set_aborted(FollowJointTrajectoryResult(
                error_code=FollowJointTrajectoryResult.INVALID_JOINTS, error_string=str(exc)))
            return

        start = rospy.Time.now()
        for point in traj.points:
            if self.arm_server.is_preempt_requested() or rospy.is_shutdown():
                self.arm_server.set_preempted()
                return
            wait = (start + point.time_from_start - rospy.Time.now()).to_sec()
            if wait > 0.0:
                rospy.sleep(wait)
            target = [point.positions[i] for i in index]
            self._send_arm_radians(target)

        final = [traj.points[-1].positions[i] for i in index]
        deadline = rospy.Time.now() + rospy.Duration(18.0)
        while rospy.Time.now() < deadline and not rospy.is_shutdown():
            if self.arm_server.is_preempt_requested():
                self.arm_server.set_preempted()
                return
            q = self.read_angles()
            if max(abs(a - b) for a, b in zip(q, final)) <= self.tolerance:
                self.arm_server.set_succeeded(FollowJointTrajectoryResult(error_code=0))
                return
            rospy.sleep(0.10)

        err_max = max(abs(a - b) for a, b in zip(self.read_angles(), final))
        rospy.logwarn("[real_hw/mycobot] Arm goal timeout (max_err=%.3f rad > tol=%.3f rad)",
                      err_max, self.tolerance)
        self.arm_server.set_aborted(FollowJointTrajectoryResult(
            error_code=FollowJointTrajectoryResult.GOAL_TOLERANCE_VIOLATED,
            error_string="arm did not reach goal (max_err=%.3f rad)" % err_max))

    def execute_gripper(self, goal):
        if not goal.trajectory.points:
            self.gripper_server.set_succeeded(FollowJointTrajectoryResult(error_code=0))
            return
        q_target = clamp(goal.trajectory.points[-1].positions[0], -0.68, 0.10)
        mc_val = gripper_rad_to_mc_value(q_target, val_closed=self.val_closed, val_open=self.val_open)
        rospy.loginfo("[real_hw/mycobot] Gripper q=%.3f rad -> set_gripper_value(%d, speed=%d)",
                      q_target, mc_val, self.gripper_speed)
        if not self.dry_run and self.mc is not None:
            with self.lock:
                self.mc.set_gripper_value(mc_val, self.gripper_speed)
            rospy.sleep(0.85)  # allow real parallel-gripper servo to finish physical squeeze/open
        else:
            rospy.sleep(0.25)
        self.gripper_q = q_target
        self.gripper_server.set_succeeded(FollowJointTrajectoryResult(error_code=0))


if __name__ == "__main__":
    rospy.init_node("mycobot_driver_real_hw")
    MyCobotRealHWDriver()
    rospy.spin()
