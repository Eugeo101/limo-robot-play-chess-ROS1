#!/usr/bin/env python3
"""Generate the Gazebo test world from the player configuration.

    generate_world.py [--config board_sim.yaml] [--world OUT.world]

The robot stands at the world origin, so the board pose given in the
robot's base_footprint frame (config "board") is also its world pose. The
world contains a raised board on a narrow bridge stand and a capture-piece pad.
The pieces themselves are spawned at runtime by sim_piece_manager.py.
"""
import argparse
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "chess_gazebo", "src"))

from robot_chess_sim.board_geometry import BoardGeometry  # noqa: E402

LIGHT = (0.80, 0.68, 0.48)
DARK = (0.42, 0.28, 0.17)
FRAME = (0.25, 0.16, 0.10)
PAD = (0.55, 0.58, 0.62)
TABLE = (0.75, 0.75, 0.72)
WALL = (0.86, 0.85, 0.82)
SKIN = (0.85, 0.68, 0.56)
SHIRT = (0.20, 0.32, 0.52)
PANTS = (0.18, 0.20, 0.24)
CHAIR = (0.35, 0.25, 0.18)
TABLE_THICKNESS = 0.010


def material(rgb):
    r, g, b = rgb
    return ("<material><ambient>{0} {1} {2} 1</ambient><diffuse>{0} {1} {2} 1</diffuse>"
            "<specular>0.05 0.05 0.05 1</specular></material>").format(r, g, b)


def box(name, x, y, z, sx, sy, sz, rgb, collision=False):
    geom = "<geometry><box><size>%.4f %.4f %.4f</size></box></geometry>" % (sx, sy, sz)
    pose = "<pose>%.4f %.4f %.4f 0 0 0</pose>" % (x, y, z)
    out = "<visual name='%s'>%s%s%s</visual>" % (name, pose, geom, material(rgb))
    if collision:
        out += "<collision name='%s_collision'>%s%s</collision>" % (name, pose, geom)
    return out


# 4x4 ArUco (DICT_4X4_50) bit patterns (4x4 interior, 1=white, 0=black)
ARUCO_4X4_50 = {
    0: [[1, 0, 1, 1], [0, 1, 0, 1], [0, 0, 1, 1], [0, 0, 1, 0]],
    1: [[0, 0, 0, 0], [1, 1, 1, 1], [1, 0, 0, 1], [1, 0, 1, 0]],
    2: [[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 1, 0], [1, 1, 0, 1]],
    3: [[1, 0, 0, 1], [1, 0, 0, 1], [0, 1, 0, 0], [0, 1, 1, 0]],
}


def aruco_marker_visuals(marker_id, cx, cy, size=0.042):
    """Build a crisp 6x6 ArUco marker (1-bit black border + 4x4 payload) on white pad."""
    white = (0.98, 0.98, 0.98)
    black = (0.04, 0.04, 0.04)
    cell = size / 6.0
    parts = [box("aruco_%d_pad" % marker_id, cx, cy, -0.0006,
                 size + 2 * cell, size + 2 * cell, 0.0008, white)]
    bits = ARUCO_4X4_50[marker_id]
    for r in range(6):
        for c in range(6):
            is_border = (r == 0 or r == 5 or c == 0 or c == 5)
            is_black = is_border or (bits[r - 1][c - 1] == 0)
            if is_black:
                # Marker local +x -> right (col), +y -> up (row 0 at top)
                px = cx + (c - 2.5) * cell
                py = cy + (2.5 - r) * cell
                parts.append(box("aruco_%d_%d_%d" % (marker_id, r, c),
                                 px, py, -0.0001, cell * 1.02, cell * 1.02, 0.0006, black))
    return "".join(parts)


def board_model(g, marker_size=0.042):
    """Board + pads + 4 corner ArUco markers, modelled in the board frame."""
    s = g.square_size
    half = 4 * s
    parts = [box("frame", 0, 0, -0.0020, 2 * half + 0.02, 2 * half + 0.02, 0.003, FRAME)]
    for f in range(8):
        for r in range(8):
            light = (f + r) % 2 == 1
            parts.append(box("sq_%d_%d" % (f, r), (f - 3.5) * s, (r - 3.5) * s, -0.0005,
                             s, s, 0.001, LIGHT if light else DARK))
    xs = [g.graveyard_slot_board(i)[0] for i in range(g.graveyard_slots)]
    ys = [g.graveyard_slot_board(i)[1] for i in range(g.graveyard_slots)]
    # Pad spans exact 8-rank chessboard length (2 * half = 272 mm) on the robot's RIGHT side
    parts.append(box("graveyard", (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, -0.0008,
                     max(xs) - min(xs) + 0.020, max(max(ys) - min(ys) + abs(g.graveyard_dy), 2 * half), 0.001, PAD))
    # 4 corner ArUco markers outside playing squares (IDs 0..3)
    for mid, (mx, my) in sorted(g.aruco_markers_board().items()):
        parts.append(aruco_marker_visuals(mid, mx, my, size=marker_size))
    return ("<model name='chessboard'><static>true</static>"
            "<pose>%.4f %.4f %.4f 0 0 %.4f</pose><link name='link'>%s</link></model>" % (
                g.board_x, g.board_y, g.board_z, g.board_yaw, "".join(parts)))


def stand_model(g):
    """Single compact pedestal chess table holding both the board and the 2x8 graveyard pad.

    Automatically mirrors the wider graveyard margin to robot-left when the table is rotated
    180 deg (board_yaw = +pi/2, Robot = BLACK) and adapts to any configured table dimensions.
    """
    x0, x1, y_min, y_max = g.table_bounds_world()
    yc = 0.5 * (y_min + y_max)
    sx = x1 - x0
    sy = y_max - y_min
    top_z = g.board_z - 0.003 - TABLE_THICKNESS / 2
    leg_height = top_z - TABLE_THICKNESS / 2
    parts = [box("top", g.board_x, yc, top_z, sx, sy,
                 TABLE_THICKNESS, TABLE, collision=True)]
    # Inset legs cleanly inside the tabletop (graveyard is always on robot-right y_min)
    leg_y_lo = y_min + 0.075
    leg_y_hi = y_max - 0.043
    for i, (x, y) in enumerate(((x0 + 0.06, leg_y_lo),
                                (x0 + 0.06, leg_y_hi),
                                (x1 - 0.06, leg_y_lo),
                                (x1 - 0.06, leg_y_hi))):
        parts.append(box("leg_%d" % i, x, y, leg_height / 2, 0.02, 0.02,
                         leg_height, TABLE, collision=True))
    return ("<model name='chess_stand'><static>true</static>"
            "<link name='link'>%s</link></model>" % "".join(parts))


def room_walls_model(size=4.0, height=1.2, thickness=0.10):
    """Spacious walled enclosure so the T-mini Pro LiDAR has real room boundaries."""
    half = size / 2.0
    parts = [
        box("wall_north", half, 0, height / 2.0, thickness, size + thickness, height, WALL, collision=True),
        box("wall_south", -half, 0, height / 2.0, thickness, size + thickness, height, WALL, collision=True),
        box("wall_east", 0, -half, height / 2.0, size + thickness, thickness, height, WALL, collision=True),
        box("wall_west", 0, half, height / 2.0, size + thickness, thickness, height, WALL, collision=True),
    ]
    return ("<model name='room_walls'><static>true</static>"
            "<link name='link'>%s</link></model>" % "".join(parts))


def human_opponent_model(g):
    """Human-scale opponent seated on the black side of the chessboard."""
    hx = g.board_x + 4 * g.square_size + 0.42
    hy = g.board_y
    parts = [
        # Stool / seat
        box("seat", 0.06, 0, 0.22, 0.34, 0.34, 0.04, CHAIR, collision=True),
        box("seat_base", 0.06, 0, 0.10, 0.12, 0.12, 0.20, CHAIR, collision=True),
        # Legs (seated, knees toward the board)
        box("thigh_l", -0.06, 0.10, 0.29, 0.36, 0.12, 0.10, PANTS, collision=True),
        box("thigh_r", -0.06, -0.10, 0.29, 0.36, 0.12, 0.10, PANTS, collision=True),
        box("shin_l", -0.20, 0.10, 0.14, 0.10, 0.11, 0.28, PANTS, collision=True),
        box("shin_r", -0.20, -0.10, 0.14, 0.10, 0.11, 0.28, PANTS, collision=True),
        # Torso & shoulders
        box("torso", 0.06, 0, 0.56, 0.22, 0.38, 0.46, SHIRT, collision=True),
        # Arms resting forward toward the table
        box("arm_l", -0.08, 0.22, 0.48, 0.30, 0.09, 0.09, SHIRT, collision=True),
        box("arm_r", -0.08, -0.22, 0.48, 0.30, 0.09, 0.09, SHIRT, collision=True),
        # Neck & head (human scale: seated eye level ~0.95 m, top of head ~1.06 m)
        box("neck", 0.05, 0, 0.82, 0.09, 0.09, 0.07, SKIN),
        "<visual name='head'><pose>0.05 0 0.94 0 0 0</pose>"
        "<geometry><sphere><radius>0.11</radius></sphere></geometry>%s</visual>"
        "<collision name='head_collision'><pose>0.05 0 0.94 0 0 0</pose>"
        "<geometry><sphere><radius>0.11</radius></sphere></geometry></collision>" % material(SKIN),
    ]
    return ("<model name='human_opponent'><static>true</static>"
            "<pose>%.4f %.4f 0 0 0 0</pose><link name='link'>%s</link></model>" % (
                hx, hy, "".join(parts)))


def world_sdf(g, marker_size=0.042):
    return """<?xml version="1.0"?>
<!-- Generated by chess_gazebo/scripts/generate_world.py - do not edit. -->
<sdf version="1.6">
  <world name="chess_board">
    <include><uri>model://sun</uri></include>
    <include><uri>model://ground_plane</uri></include>
    <scene>
      <ambient>0.7 0.7 0.7 1</ambient>
      <background>0.75 0.8 0.85 1</background>
      <shadows>false</shadows>
    </scene>
    <physics type="ode">
      <max_step_size>0.002</max_step_size>
      <real_time_factor>1</real_time_factor>
      <real_time_update_rate>500</real_time_update_rate>
    </physics>
    <gui>
      <camera name="user_camera">
        <pose>-0.45 -0.55 0.75 0 0.6 0.75</pose>
      </camera>
    </gui>
    %s
    %s
    %s
    %s
  </world>
</sdf>
""" % (room_walls_model(), human_opponent_model(g), stand_model(g), board_model(g, marker_size=marker_size))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=os.path.join(
        REPO, "chess_gazebo", "config", "board_sim.yaml"))
    ap.add_argument("--world", default=os.path.join(
        REPO, "chess_gazebo", "worlds", "chess_board.world"))
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    g = BoardGeometry.from_dict(cfg["board"])
    marker_size = float(cfg.get("aruco", {}).get("marker_size", 0.042))
    os.makedirs(os.path.dirname(os.path.abspath(args.world)), exist_ok=True)
    with open(args.world, "w", newline="\n") as f:
        f.write(world_sdf(g, marker_size=marker_size))
    print("wrote %s" % args.world)


if __name__ == "__main__":
    main()
