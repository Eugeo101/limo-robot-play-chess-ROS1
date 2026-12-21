#!/usr/bin/env python3
"""Check the control layer: drive the arm and the gripper through a few
poses and verify with /joint_states that they got there.

Use with the simulated controllers. The real-arm gripper driver has not yet
been reconciled with the vendor model's master joint.

    rosrun robot_gripper_controller controller_check.py [_tolerance:=0.05]

Exit code 0 when every pose was reached.
"""
import sys

import actionlib
import rospy
from control_msgs.msg import FollowJointTrajectoryAction, FollowJointTrajectoryGoal
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

ARM = ["joint2_to_joint1", "joint3_to_joint2", "joint4_to_joint3",
       "joint5_to_joint4", "joint6_to_joint5", "joint6output_to_joint6"]
GRIPPER = ["gripper_controller"]

ARM_POSES = [
    ("upright", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("over the board", [0.48, 0.18, -1.0, -0.74, 0.0, 0.0]),
    ("turned left", [0.8, -0.3, -0.9, -0.4, 0.3, 0.5]),
    ("upright again", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
]
GRIPPER_POSES = [("position A", [0.0]), ("position B", [-0.3])]


class ControllerCheck(object):

    def __init__(self):
        self.tolerance = rospy.get_param("~tolerance", 0.05)
        self.duration = rospy.get_param("~duration", 3.0)
        self.positions = {}
        rospy.Subscriber("joint_states", JointState, self.on_joints, queue_size=1)
        self.arm = actionlib.SimpleActionClient("arm_controller/follow_joint_trajectory",
                                                FollowJointTrajectoryAction)
        self.gripper = actionlib.SimpleActionClient("gripper_controller/follow_joint_trajectory",
                                                    FollowJointTrajectoryAction)
        for name, client in (("arm", self.arm), ("gripper", self.gripper)):
            rospy.loginfo("waiting for the %s controller", name)
            if not client.wait_for_server(rospy.Duration(120)):
                raise RuntimeError("%s controller not available" % name)

    def on_joints(self, msg):
        self.positions.update(zip(msg.name, msg.position))

    def go(self, client, joints, target, label):
        goal = FollowJointTrajectoryGoal()
        goal.trajectory = JointTrajectory(joint_names=joints, points=[JointTrajectoryPoint(
            positions=target, time_from_start=rospy.Duration(self.duration))])
        client.send_goal(goal)
        if not client.wait_for_result(rospy.Duration(self.duration + 20)):
            raise RuntimeError("%s: no result" % label)
        rospy.sleep(0.5)
        errors = [abs(self.positions.get(j, float("nan")) - t) for j, t in zip(joints, target)]
        worst = max(errors)
        ok = worst < self.tolerance
        print("%-16s max joint error %.4f  %s" % (label, worst, "OK" if ok else "FAILED"))
        return ok

    def run(self):
        ok = True
        for label, pose in ARM_POSES:
            ok &= self.go(self.arm, ARM, pose, label)
        for label, pose in GRIPPER_POSES:
            ok &= self.go(self.gripper, GRIPPER, pose, "gripper " + label)
        return ok


if __name__ == "__main__":
    rospy.init_node("controller_check")
    try:
        passed = ControllerCheck().run()
    except RuntimeError as exc:
        print("CONTROLLER CHECK FAILED: %s" % exc)
        sys.exit(1)
    print("CONTROLLER CHECK %s" % ("PASSED" if passed else "FAILED"))
    sys.exit(0 if passed else 1)
