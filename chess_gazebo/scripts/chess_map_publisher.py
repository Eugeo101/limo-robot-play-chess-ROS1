#!/usr/bin/env python3
"""Part B: Live 2D Room Occupancy Map (/map) + 3D Chess Scene RViz Overlay.

Dynamically generates the 2D OccupancyGrid (/map) and 3D RViz MarkerArray
(/chess_rviz/scene_markers) directly from /chess_sim/board & /chess_sim/base_presets
so RViz always matches the exact configured board size, table size, and play side
(White or 180-deg rotated Black), with zero external map_server dependency!

Publishes:
  - TF (static): map -> odom (identity)
  - /map                      (nav_msgs/OccupancyGrid, latched, 2 cm resolution)
  - /chess_rviz/scene_markers (visualization_msgs/MarkerArray, latched)
"""
import math

import chess
import numpy as np
import rospy
import tf2_ros
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import OccupancyGrid
from visualization_msgs.msg import Marker, MarkerArray

from robot_chess_sim.board_geometry import BoardGeometry


def build_room_occupancy_grid(g, resolution=0.02, room_size=4.0, wall_thick=0.10):
    """Build a 2D OccupancyGrid (4.2m x 4.2m) of room walls, dynamic chess table & human."""
    span = room_size + 2.0 * wall_thick
    width = int(round(span / resolution))
    height = int(round(span / resolution))
    ox = -0.5 * span
    oy = -0.5 * span

    grid = np.zeros((height, width), dtype=np.int8)  # 0 = free space

    def fill_rect(x0, x1, y0, y1, val=100):
        ix0 = max(0, int(math.floor((x0 - ox) / resolution)))
        ix1 = min(width, int(math.ceil((x1 - ox) / resolution)))
        iy0 = max(0, int(math.floor((y0 - oy) / resolution)))
        iy1 = min(height, int(math.ceil((y1 - oy) / resolution)))
        if ix1 > ix0 and iy1 > iy0:
            grid[iy0:iy1, ix0:ix1] = val

    # 1. Outer 4.0 m x 4.0 m room walls (inner faces at +-1.95 m -> matches T-mini Pro /scan!)
    half = room_size / 2.0
    t2 = wall_thick / 2.0
    fill_rect( half - t2,  half + t2, -half - t2,  half + t2)  # north wall (+X)
    fill_rect(-half - t2, -half + t2, -half - t2,  half + t2)  # south wall (-X)
    fill_rect(-half - t2,  half + t2, -half - t2, -half + t2)  # east wall  (-Y)
    fill_rect(-half - t2,  half + t2,  half - t2,  half + t2)  # west wall  (+Y)

    # 2. Chess table footprint (auto-mirrors on 180-deg Black table & custom board/table sizes)
    tx0, tx1, ty0, ty1 = g.table_bounds_world()
    fill_rect(tx0, tx1, ty0, ty1)

    # 3. Seated human opponent footprint on the far side of the board
    hx = g.board_x + 4.0 * g.square_size + 0.42
    hy = g.board_y
    fill_rect(hx - 0.24, hx + 0.24, hy - 0.28, hy + 0.28)

    msg = OccupancyGrid()
    msg.header.frame_id = "map"
    msg.info.resolution = float(resolution)
    msg.info.width = width
    msg.info.height = height
    msg.info.origin.position.x = ox
    msg.info.origin.position.y = oy
    msg.info.origin.position.z = 0.0
    msg.info.origin.orientation.w = 1.0
    msg.data = grid.ravel().tolist()
    return msg


def _make_box_marker(mid, ns, x, y, z, sx, sy, sz, rgba, yaw=0.0):
    m = Marker()
    m.header.frame_id = "map"
    m.ns = ns
    m.id = mid
    m.type = Marker.CUBE
    m.action = Marker.ADD
    m.pose.position.x, m.pose.position.y, m.pose.position.z = float(x), float(y), float(z)
    m.pose.orientation.z = math.sin(yaw / 2.0)
    m.pose.orientation.w = math.cos(yaw / 2.0)
    m.scale.x, m.scale.y, m.scale.z = float(sx), float(sy), float(sz)
    m.color.r, m.color.g, m.color.b, m.color.a = rgba
    return m


def build_scene_markers(g, presets, marker_size=0.044):
    """Build 3D RViz MarkerArray of table, 64 squares, graveyard, ArUco corners & base presets."""
    arr = MarkerArray()
    mid = 0

    # 1. Tabletop slab
    x0, x1, y0, y1 = g.table_bounds_world()
    arr.markers.append(_make_box_marker(
        mid, "table", 0.5 * (x0 + x1), 0.5 * (y0 + y1), g.board_z - 0.008,
        x1 - x0, y1 - y0, 0.010, (0.78, 0.78, 0.75, 0.90)))
    mid += 1

    # 2. 64 alternating light/dark chess squares
    s = g.square_size
    for sq in chess.SQUARES:
        f, r = chess.square_file(sq), chess.square_rank(sq)
        wx, wy, wz = g.to_robot(*g.square_center_board(sq), 0.0)
        rgba = (0.86, 0.75, 0.54, 0.95) if ((f + r) % 2 == 1) else (0.45, 0.30, 0.18, 0.95)
        arr.markers.append(_make_box_marker(
            mid, "squares", wx, wy, wz - 0.0005, s * 0.98, s * 0.98, 0.001, rgba, yaw=g.board_yaw))
        mid += 1

    # 3. 2x8 Graveyard pad
    xs = [g.graveyard_slot_board(i)[0] for i in range(g.graveyard_slots)]
    ys = [g.graveyard_slot_board(i)[1] for i in range(g.graveyard_slots)]
    gx, gy, gz = g.to_robot(0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), 0.0)
    arr.markers.append(_make_box_marker(
        mid, "graveyard", gx, gy, gz - 0.0008,
        max(xs) - min(xs) + 0.020, max(max(ys) - min(ys) + abs(g.graveyard_dy), 8.0 * s),
        0.001, (0.45, 0.55, 0.68, 0.90), yaw=g.board_yaw))
    mid += 1

    # 4. 4 ArUco markers color-coded by side (Cyan = White [0,1], Magenta = Black [2,3])
    for aid, (mx, my) in sorted(g.aruco_markers_board().items()):
        wx, wy, wz = g.to_robot(mx, my, 0.001)
        rgba = (0.0, 0.85, 1.0, 0.95) if aid in (0, 1) else (1.0, 0.25, 0.75, 0.95)
        arr.markers.append(_make_box_marker(
            mid, "aruco", wx, wy, wz, marker_size, marker_size, 0.002, rgba, yaw=g.board_yaw))
        mid += 1

    # 5. Floating text banner showing active Robot/Human side & front ArUco IDs
    banner = Marker()
    banner.header.frame_id = "map"
    banner.ns = "label"
    banner.id = mid
    banner.type = Marker.TEXT_VIEW_FACING
    banner.action = Marker.ADD
    banner.pose.position.x = g.board_x
    banner.pose.position.y = g.board_y
    banner.pose.position.z = g.board_z + 0.18
    banner.pose.orientation.w = 1.0
    banner.scale.z = 0.045
    banner.color.r, banner.color.g, banner.color.b, banner.color.a = (1.0, 1.0, 1.0, 0.95)
    banner.text = "Robot=%s | Front ArUco %s | sq=%.0fmm" % (
        g.robot_color.upper(), g.front_aruco_ids, g.square_size * 1000.0)
    arr.markers.append(banner)
    mid += 1

    # 6. Base preset markers on the floor (blue = observe_*, green = play_*)
    for pname, p in sorted(presets.items()):
        m = Marker()
        m.header.frame_id = "map"
        m.ns = "presets"
        m.id = mid
        m.type = Marker.ARROW
        m.action = Marker.ADD
        m.pose.position.x = float(p["x"])
        m.pose.position.y = float(p["y"])
        m.pose.position.z = 0.015
        yaw = float(p["yaw"])
        m.pose.orientation.z = math.sin(yaw / 2.0)
        m.pose.orientation.w = math.cos(yaw / 2.0)
        m.scale.x, m.scale.y, m.scale.z = 0.09, 0.025, 0.025
        if pname.startswith("observe"):
            m.color.r, m.color.g, m.color.b, m.color.a = (0.15, 0.65, 1.0, 0.85)
        else:
            m.color.r, m.color.g, m.color.b, m.color.a = (0.20, 0.90, 0.35, 0.85)
        arr.markers.append(m)
        mid += 1

    return arr


def main():
    rospy.init_node("chess_map_publisher")
    board_cfg = rospy.get_param("/chess_sim/board", rospy.get_param("~board", {}))
    aruco_cfg = rospy.get_param("/chess_sim/aruco", rospy.get_param("~aruco", {}))
    g = BoardGeometry.from_dict(board_cfg)
    presets = rospy.get_param("/chess_sim/base_presets", g.compute_base_presets())
    marker_size = float(aruco_cfg.get("marker_size", 0.044))

    # Broadcast static TF map -> odom (world origin = robot start pose)
    static_br = tf2_ros.StaticTransformBroadcaster()
    tf_msg = TransformStamped()
    tf_msg.header.stamp = rospy.Time.now()
    tf_msg.header.frame_id = "map"
    tf_msg.child_frame_id = "odom"
    tf_msg.transform.rotation.w = 1.0
    static_br.sendTransform(tf_msg)

    map_pub = rospy.Publisher("/map", OccupancyGrid, queue_size=1, latch=True)
    marker_pub = rospy.Publisher("/chess_rviz/scene_markers", MarkerArray, queue_size=1, latch=True)

    occ_msg = build_room_occupancy_grid(g)
    markers_msg = build_scene_markers(g, presets, marker_size=marker_size)

    def _publish(_event=None):
        now = rospy.Time.now()
        occ_msg.header.stamp = now
        occ_msg.info.map_load_time = now
        map_pub.publish(occ_msg)
        for m in markers_msg.markers:
            m.header.stamp = now
        marker_pub.publish(markers_msg)

    _publish()
    rospy.Timer(rospy.Duration(5.0), _publish)  # periodic refresh for late-joining RViz sessions
    rospy.loginfo("[chess_gazebo/map_publisher] Published /map (%dx%d @ %.2fm) + /chess_rviz/scene_markers (Robot=%s, ArUco=%s)",
                  occ_msg.info.width, occ_msg.info.height, occ_msg.info.resolution,
                  g.robot_color.upper(), g.front_aruco_ids)
    rospy.spin()


if __name__ == "__main__":
    main()
