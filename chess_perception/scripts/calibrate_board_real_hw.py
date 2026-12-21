#!/usr/bin/env python3
"""Part C (Real Hardware): On-Site Real-Robot Board & Sensor Pre-Flight Calibration Tool.

Run this ONCE when you place the real AgileX LIMO Pro in front of your physical chessboard:
  1. Verifies live real sensors (/odom, /imu, /scan, /camera/color/image_raw, /camera/depth/image_raw, /joint_states).
  2. Samples 25 frames of /chess_perception/board_pose (from your real printed ArUco markers!).
  3. Measures exact real (board_x, board_y, board_z, board_yaw) in world frame (assuming robot sits at
     observe_front or play_front — you tell the tool your measured standoff distance!).
  4. Auto-detects side ([0,1]=Robot WHITE, [2,3]=Robot BLACK), re-computes all 10 collision-free
     base_presets & right-side graveyard, verifies 80/80 arm reach <= 275 mm, and writes board_real_hw.yaml!

Usage:
    rosrun chess_perception calibrate_board_real_hw.py
"""
import math
import os
import sys

import numpy as np
import rospy
import rospkg
import yaml
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, Imu, JointState, LaserScan
from std_msgs.msg import String

from robot_chess_sim.board_geometry import BoardGeometry, MYCOBOT_JOINT1_DX


def quat_to_yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def check_topic(topic, msg_cls, timeout=3.0):
    try:
        rospy.wait_for_message(topic, msg_cls, timeout=timeout)
        print("  [OK]   %s" % topic)
        return True
    except Exception:
        print("  [MISS] %s (not publishing yet)" % topic)
        return False


def main():
    rospy.init_node("calibrate_board_real_hw", anonymous=True)
    rp = rospkg.RosPack()
    cfg_path = os.path.join(rp.get_path("chess_gazebo"), "config", "board_real_hw.yaml")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    print("\n=====================================================================")
    print("  Real Robot Pre-Flight Check & ArUco Board Calibration Wizard")
    print("=====================================================================")
    print("\n[1/3] Checking live hardware topics...")
    check_topic("/odom", Odometry)
    if not check_topic("/imu", Imu, timeout=2.0):
        check_topic("/limo/imu", Imu, timeout=2.0)
    check_topic("/scan", LaserScan)
    check_topic("/camera/color/image_raw", Image)
    check_topic("/camera/depth/image_raw", Image)
    check_topic("/joint_states", JointState)

    print("\n[2/3] Sampling 20 live ArUco board_pose frames from DaBai camera...")
    print("  (Place robot cleanly centered facing the chessboard with front ArUco markers visible!)")
    samples = []
    side_msg = [None]

    def _on_pose(msg):
        p = msg.pose.position
        samples.append((p.x, p.y, p.z, quat_to_yaw(msg.pose.orientation)))

    def _on_side(msg):
        side_msg[0] = msg.data.strip().lower()

    sub_p = rospy.Subscriber("/chess_perception/board_pose", PoseStamped, _on_pose, queue_size=10)
    sub_s = rospy.Subscriber("/chess_perception/detected_side", String, _on_side, queue_size=1)
    deadline = rospy.Time.now() + rospy.Duration(20.0)
    while not rospy.is_shutdown() and len(samples) < 20 and rospy.Time.now() < deadline:
        rospy.sleep(0.1)
    sub_p.unregister()
    sub_s.unregister()

    if len(samples) < 5:
        print("\n[ERROR] Only got %d ArUco frames in 20 s! Check:" % len(samples))
        print("  - Is perception_real_hw.launch running?")
        print("  - Are your printed DICT_4X4_50 markers (44 mm black square) flat & visible in DaBai RGB?")
        return 1

    arr = np.asarray(samples, dtype=np.float64)
    med_x, med_y, med_z = [float(v) for v in np.median(arr[:, :3], axis=0)]
    avg_yaw = math.atan2(float(np.mean(np.sin(arr[:, 3]))), float(np.mean(np.cos(arr[:, 3]))))
    side = side_msg[0] or ("black" if math.sin(avg_yaw) > 0.0 else "white")
    snap_yaw = 1.5708 if side == "black" else -1.5708

    print("  -> Measured %d frames: board in base_footprint = (x=%.3f m, y=%.3f m, z=%.3f m, yaw=%.1f deg)" % (
        len(samples), med_x, med_y, med_z, math.degrees(avg_yaw)))
    print("  -> Auto-detected Robot side: %s (Front ArUco IDs %s)" % (
        side.upper(), "[2, 3]" if side == "black" else "[0, 1]"))

    print("\n[3/3] Converting to world frame (robot home play_front = x=0, y=0)...")
    raw_dx = input("  Where is robot parked right now? Press ENTER if at observe_front (x=-0.16 m), or enter robot x [m] (e.g. 0.0): ").strip()
    robot_x_now = -0.160 if not raw_dx else float(raw_dx)
    world_bx = round(robot_x_now + med_x, 3)
    world_by = round(med_y, 3)
    world_bz = round(med_z, 3)

    cfg["board"]["board_x"] = world_bx
    cfg["board"]["board_y"] = world_by
    cfg["board"]["board_z"] = world_bz
    cfg["board"]["board_yaw"] = snap_yaw
    cfg["board"]["human_color"] = "white" if side == "black" else "black"

    # Keep graveyard on Robot's RIGHT side for both White and Black
    sq = float(cfg["board"]["square_size"])
    gy_sign = -1.0 if side == "black" else 1.0
    cfg["board"]["graveyard_x"] = round(gy_sign * (4.0 * sq + 0.024), 4)
    cfg["board"]["graveyard_y"] = round(-gy_sign * 3.5 * sq, 4)
    cfg["board"]["graveyard_dx"] = round(gy_sign * abs(float(cfg["board"]["graveyard_dx"])), 4)
    cfg["board"]["graveyard_dy"] = round(gy_sign * sq, 4)

    g = BoardGeometry.from_dict(cfg["board"])
    presets = g.compute_base_presets()
    cfg["base_presets"] = presets

    worst_r = max(
        math.hypot(
            g.to_robot(*g.location_board(lbl), 0.0)[0] - (presets[g.preset_for_location(lbl, presets)]["x"] + MYCOBOT_JOINT1_DX),
            g.to_robot(*g.location_board(lbl), 0.0)[1] - presets[g.preset_for_location(lbl, presets)]["y"],
        )
        for lbl in g.all_labels()
    )

    with open(cfg_path, "w", newline="\n") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)

    print("\n=====================================================================")
    print("  SAVED REAL CALIBRATION -> %s" % cfg_path)
    print("  World Board Pose : x=%.3f m, y=%.3f m, z=%.3f m, yaw=%.4f rad (Robot=%s)" % (
        world_bx, world_by, world_bz, snap_yaw, side.upper()))
    print("  80/80 Arm Reach  : worst=%.1f mm (%s)" % (
        worst_r * 1000.0, "OK <= 275 mm" if worst_r <= 0.275 else "WARNING > 275 mm!"))
    print("=====================================================================\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
