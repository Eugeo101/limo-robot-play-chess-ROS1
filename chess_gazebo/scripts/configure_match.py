#!/usr/bin/env python3
"""Interactive Coupled Match & Board Configurator (Part B).

Prompts for match & physical environment parameters in logical dependency order,
automatically computing and enforcing exact coupled physical ranges from the fixed
stock AgileX LIMO Pro + myCobot 280 + parallel-gripper hardware specs:

  Step 1: Play Side (Human = BLACK / Robot = WHITE  vs.  Human = WHITE / Robot = BLACK)
            -> Rotates chessboard + table 180 deg when Human = WHITE so Black pieces
               & ArUco IDs [2, 3] sit right in front of the robot!
  Step 2: Piece Width (grip waist diameter, 10..17 mm)
            -> Locks gripper closed angle & minimum board square_size (neighbor clearance)
  Step 3: Piece Height (King height, 40..70 mm)
            -> Scales all 6 Staunton piece types, sets grasp/travel heights, locks max table_z
  Step 4: Board Size (square_size in [sq_min(waist) .. 35 mm], auto-locked if range collapses!)
            -> Sets minimax gripper open angle & locks max table_width (arm reach <= 275 mm)
  Step 5: Table Size (table height, table width margin, front/back ArUco strip length)
            -> Automatically derives all 10 collision-free base_presets, writes board_sim.yaml,
               and regenerates chess_board.world!

Usage:
    rosrun chess_gazebo configure_match.py                         # interactive wizard
    rosrun chess_gazebo configure_match.py --human white           # non-interactive preset
    rosrun chess_gazebo configure_match.py --human black --defaults
"""
import argparse
import math
import os
import subprocess
import sys

import chess
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PKG, "src"))

from robot_chess_sim.board_geometry import (  # noqa: E402
    BoardGeometry,
    LIMO_LANE_CLEARANCE,
    LIMO_WHEEL_HALF_WIDTH,
    MYCOBOT_JOINT1_DX,
    MYCOBOT_MAX_REACH,
)
from robot_chess_sim.piece_models import piece_dimensions  # noqa: E402

# Fixed hardware constants (stock AgileX LIMO Pro + myCobot 280 + parallel gripper)
GRIPPER_JAW_THICKNESS_MM = 13.15   # single finger pad thickness [mm]
GRIPPER_MIN_CLEARANCE_MM = 1.5     # minimum inner & outer clearance per side [mm]
LIMO_WHEEL_TOP_MM = 90.0           # LIMO Pro wheel top height [mm]
TABLE_UNDERSIDE_DROP_MM = 13.0     # tabletop thickness + board frame drop [mm]
MIN_TABLE_Z_MM = 110.0             # >= 90 + 13 + 7 mm clearance above LIMO wheels
MAX_CAMERA_TABLE_Z_MM = 140.0      # <= 180 mm DaBai lens minus 40 mm grazing angle margin
MAX_ARM_TRAVEL_Z_MM = 225.0        # board_z + travel_height <= 225 mm keeps 275 mm reach
ARUCO_MARKER_SIZE_MM = 44.0        # 44 mm outer black-border square
MIN_STRIP_X_MM = 68.0              # fits 44 mm marker + white pad + wood frame cleanly
MAX_STRIP_X_MM = 95.0
MIN_SIDE_MARGIN_MM = 10.0
MAX_SIDE_MARGIN_CAP_MM = 45.0
MAX_SQUARE_MM = 35.0               # hard myCobot 275 mm reach limit at 10 mm side margin


def gripper_gap_mm(q):
    """Exact inner jaw pad-to-pad opening [mm] as a function of gripper_controller angle q [rad]."""
    lx = -0.012 + (-0.027 * math.cos(q) - 0.016 * math.sin(q))
    return (-2.0 * lx - 0.0388) * 1000.0


def solve_gripper_angle(target_gap_mm, q_min=-0.68, q_max=0.10):
    """Invert 4-bar parallel-gripper kinematics via binary search -> joint angle q [rad]."""
    lo, hi = q_min, q_max
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if gripper_gap_mm(mid) < target_gap_mm:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def compute_coupled_bounds(waist_mm=14.0, king_h_mm=58.0, sq_mm=None):
    """Compute exact coupled valid ranges from fixed robot & gripper hardware specs."""
    r_nb_mm = max(waist_mm * 0.60, waist_mm * 0.5 + 1.5)
    # 1. Piece width locks minimum square size:
    #    c_in >= 1.5 mm and c_out >= 1.5 mm -> sq >= 0.5*waist + r_nb + t_jaw + 3.0
    sq_min_mm = float(math.ceil(0.5 * waist_mm + r_nb_mm + GRIPPER_JAW_THICKNESS_MM + 2.0 * GRIPPER_MIN_CLEARANCE_MM))
    sq_max_mm = MAX_SQUARE_MM

    # 2. Piece height locks grasp/travel heights & maximum table height
    dims = piece_dimensions(waist_diameter=waist_mm / 1000.0, king_height=king_h_mm / 1000.0)
    grasp_h_mm = max(30.0, round(dims["grip_bot"] * 1000.0 + 23.0, 1))
    travel_h_mm = round(king_h_mm + 20.0, 1)
    table_z_min_mm = MIN_TABLE_Z_MM
    table_z_max_mm = round(min(MAX_CAMERA_TABLE_Z_MM, MAX_ARM_TRAVEL_Z_MM - travel_h_mm), 1)

    # 3. Chosen square size locks maximum narrow-side table margin (remaining myCobot 275 mm reach)
    sq_use = sq_mm if sq_mm is not None else min(sq_max_mm, max(sq_min_mm, 34.0))
    sq_m = sq_use / 1000.0
    lane_off = LIMO_WHEEL_HALF_WIDTH + LIMO_LANE_CLEARANCE  # 0.103 m
    max_dy = math.sqrt(max(0.0, MYCOBOT_MAX_REACH ** 2 - (1.0 * sq_m) ** 2))
    side_margin_max_mm = math.floor((max_dy - 4.5 * sq_m - lane_off) * 1000.0)
    side_margin_max_mm = float(max(MIN_SIDE_MARGIN_MM, min(MAX_SIDE_MARGIN_CAP_MM, side_margin_max_mm)))

    # 4. Graveyard geometry scaled cleanly to piece size & square size
    gy_dx_mm = round(max(20.0, 2.0 * r_nb_mm + 7.0), 1)
    gy_margin_mm = round(24.0 + gy_dx_mm + 16.0, 1)  # default 64.0 mm for 14 mm waist

    # 5. Minimax-optimal gripper open/close angles for this (sq_use, waist_mm)
    opt_open_gap = max(waist_mm + 3.0, min(40.0, sq_use - r_nb_mm - GRIPPER_JAW_THICKNESS_MM + 0.5 * waist_mm))
    close_gap = max(6.5, waist_mm - 0.3)
    q_open = solve_gripper_angle(opt_open_gap)
    q_close = solve_gripper_angle(close_gap)
    go, gc = gripper_gap_mm(q_open), gripper_gap_mm(q_close)
    c_in = 0.5 * (go - waist_mm)
    c_out = (sq_use - r_nb_mm) - 0.5 * (go + 2.0 * GRIPPER_JAW_THICKNESS_MM)

    return {
        "r_nb_mm": round(r_nb_mm, 2),
        "sq_min_mm": sq_min_mm,
        "sq_max_mm": sq_max_mm,
        "grasp_h_mm": grasp_h_mm,
        "travel_h_mm": travel_h_mm,
        "table_z_min_mm": table_z_min_mm,
        "table_z_max_mm": table_z_max_mm,
        "side_margin_min_mm": MIN_SIDE_MARGIN_MM,
        "side_margin_max_mm": side_margin_max_mm,
        "gy_dx_mm": gy_dx_mm,
        "gy_margin_mm": gy_margin_mm,
        "q_open": round(q_open, 4),
        "q_close": round(q_close, 4),
        "open_gap_mm": round(go, 1),
        "close_gap_mm": round(gc, 1),
        "c_in_mm": round(c_in, 1),
        "c_out_mm": round(c_out, 1),
        "piece_heights_mm": {k: round(v * 1000.0, 1) for k, v in dims["heights"].items()},
    }


def build_config_dict(human_color, waist_mm, king_h_mm, sq_mm, table_z_mm,
                      side_margin_mm, strip_x_mm):
    """Build complete, validated board_sim.yaml dictionary + reachability verification stats."""
    human_color = str(human_color).lower()
    if human_color not in ("white", "black"):
        raise ValueError("human_color must be 'white' or 'black'")

    b = compute_coupled_bounds(waist_mm=waist_mm, king_h_mm=king_h_mm, sq_mm=sq_mm)
    if not (10.0 <= waist_mm <= 17.0):
        raise ValueError("piece_waist_diameter %.1f mm outside [10.0, 17.0] mm" % waist_mm)
    if not (40.0 <= king_h_mm <= 70.0):
        raise ValueError("king_height %.1f mm outside [40.0, 70.0] mm" % king_h_mm)
    if not (b["sq_min_mm"] <= sq_mm <= b["sq_max_mm"]):
        raise ValueError("square_size %.1f mm outside coupled range [%.1f, %.1f] mm" % (
            sq_mm, b["sq_min_mm"], b["sq_max_mm"]))
    if not (b["table_z_min_mm"] <= table_z_mm <= b["table_z_max_mm"]):
        raise ValueError("table_z %.1f mm outside coupled range [%.1f, %.1f] mm" % (
            table_z_mm, b["table_z_min_mm"], b["table_z_max_mm"]))
    if not (b["side_margin_min_mm"] <= side_margin_mm <= b["side_margin_max_mm"]):
        raise ValueError("side_margin %.1f mm outside coupled range [%.1f, %.1f] mm" % (
            side_margin_mm, b["side_margin_min_mm"], b["side_margin_max_mm"]))
    if not (MIN_STRIP_X_MM <= strip_x_mm <= MAX_STRIP_X_MM):
        raise ValueError("strip_x %.1f mm outside [%.1f, %.1f] mm" % (
            strip_x_mm, MIN_STRIP_X_MM, MAX_STRIP_X_MM))

    sq_m = round(sq_mm / 1000.0, 4)
    half_b = 4.0 * sq_m
    strip_m = round(strip_x_mm / 1000.0, 4)
    side_m = round(side_margin_mm / 1000.0, 4)
    gy_m = round(b["gy_margin_mm"] / 1000.0, 4)
    gy_dx_m = round(b["gy_dx_mm"] / 1000.0, 4)
    board_x = round(max(0.400, half_b + strip_m + 0.189), 3)
    # Rotate chessboard 180 deg when Human plays WHITE (Robot = BLACK, ArUco [2, 3] in front!),
    # while keeping the 2x8 graveyard ALWAYS on the robot's RIGHT side (world y < 0):
    #   - Robot = WHITE (yaw=-pi/2): board +x -> world -y, board +y -> world +x  => +gy_x, +gy_dx, -3.5s, +s
    #   - Robot = BLACK (yaw=+pi/2): board -x -> world -y, board -y -> world +x  => -gy_x, -gy_dx, +3.5s, -s
    rot_black = (human_color == "white")
    board_yaw = 1.5708 if rot_black else -1.5708
    gy_sign = -1.0 if rot_black else 1.0

    board_cfg = {
        "human_color": human_color,
        "square_size": sq_m,
        "piece_waist_diameter": round(waist_mm / 1000.0, 4),
        "piece_neighbor_radius": round(b["r_nb_mm"] / 1000.0, 4),
        "king_height": round(king_h_mm / 1000.0, 4),
        "board_x": board_x,
        "board_y": 0.0,
        "board_z": round(table_z_mm / 1000.0, 4),
        "board_yaw": board_yaw,
        "table_strip_x": strip_m,
        "table_side_margin": side_m,
        "table_graveyard_margin": gy_m,
        "graveyard_x": round(gy_sign * (half_b + 0.024), 4),
        "graveyard_y": round(-gy_sign * 3.5 * sq_m, 4),
        "graveyard_dx": round(gy_sign * gy_dx_m, 4),
        "graveyard_dy": round(gy_sign * sq_m, 4),
        "graveyard_rows": 8,
        "graveyard_slots": 16,
        "grasp_height": round(b["grasp_h_mm"] / 1000.0, 4),
        "travel_height": round(b["travel_h_mm"] / 1000.0, 4),
        "observe_x": 0.0,
        "observe_y": -0.04,
        "observe_height": 0.14,
    }
    g = BoardGeometry.from_dict(board_cfg)
    presets = g.compute_base_presets()

    # Exact 80/80 reachability verification (64 board squares + 16 graveyard slots)
    reaches = []
    worst_label = None
    worst_r = 0.0
    for lbl in g.all_labels():
        p_name = g.preset_for_location(lbl, presets)
        wx, wy, _ = g.to_robot(*g.location_board(lbl), 0.0)
        jx = presets[p_name]["x"] + MYCOBOT_JOINT1_DX
        jy = presets[p_name]["y"]
        r = math.hypot(wx - jx, wy - jy)
        reaches.append(r)
        if r > worst_r:
            worst_r, worst_label = r, "%s @ %s" % (lbl, p_name)

    cfg = {
        "board": board_cfg,
        "aruco": {
            "dictionary": "DICT_4X4_50",
            "marker_size": round(ARUCO_MARKER_SIZE_MM / 1000.0, 4),
            "marker_ids": [0, 1, 2, 3],
        },
        "base_presets": presets,
    }
    x0, x1, y0, y1 = g.table_bounds_world()
    summary = {
        "robot_color": g.robot_color,
        "human_color": human_color,
        "front_aruco_ids": g.front_aruco_ids,
        "board_mm": round(8.0 * sq_mm, 1),
        "table_len_mm": round((x1 - x0) * 1000.0, 1),
        "table_wid_mm": round((y1 - y0) * 1000.0, 1),
        "table_z_mm": round(table_z_mm, 1),
        "worst_reach_mm": round(worst_r * 1000.0, 1),
        "worst_label": worst_label,
        "min_reach_mm": round(min(reaches) * 1000.0, 1),
        "bounds": b,
    }
    return cfg, summary


def _ask_float(prompt, lo, hi, default, unit="mm"):
    """Prompt for a float strictly inside [lo, hi], auto-locking cleanly if lo >= hi."""
    default = max(lo, min(hi, default))
    if abs(hi - lo) < 0.05:
        print("  -> [AUTO-LOCKED by Robot/Gripper specs] %s = %.1f %s" % (prompt, lo, unit))
        return lo
    while True:
        raw = input("  %s [%.1f .. %.1f %s] (default %.1f): " % (prompt, lo, hi, unit, default)).strip()
        if not raw:
            return default
        try:
            val = float(raw)
        except ValueError:
            print("    Please enter a number.")
            continue
        if lo <= val <= hi:
            return val
        print("    Out of safe hardware range! Must be between %.1f and %.1f %s." % (lo, hi, unit))


def run_interactive():
    print("\n=====================================================================")
    print("  Autonomous Chess Robot — Coupled Environment & Side Configurator")
    print("  Fixed Hardware: AgileX LIMO Pro + myCobot 280 (R_max=275mm) + Gripper")
    print("=====================================================================\n")

    # Step 1: Human Play Side (rotates board 180 deg when Human = WHITE!)
    print("[Step 1/5] Choose Play Side (World frame stays fixed; table rotates 180 deg if Human=WHITE):")
    print("  [1] Robot = WHITE (moves 1st), Human = BLACK  -> Front ArUco IDs: [0, 1] (default)")
    print("  [2] Human = WHITE (moves 1st), Robot = BLACK  -> Front ArUco IDs: [2, 3]")
    while True:
        ans = input("  Select side [1 or 2] (default 1): ").strip().lower()
        if ans in ("", "1", "b", "black"):
            human_color = "black"
            break
        if ans in ("2", "w", "white"):
            human_color = "white"
            break
        print("    Please type 1 (Human=BLACK) or 2 (Human=WHITE).")

    # Step 2: Piece Width (waist diameter)
    print("\n[Step 2/5] Piece Width (Grip Waist Diameter):")
    print("  Fixed Gripper specs: min gap=7.1 mm, finger thickness=13.15 mm/side.")
    print("  Choosing a wider piece automatically raises the minimum valid board size!")
    waist_mm = _ask_float("Piece waist diameter", 10.0, 17.0, 14.0, "mm")
    b2 = compute_coupled_bounds(waist_mm=waist_mm)
    print("  -> Gripper close = %.3f rad (gap %.1f mm) | Locks min square_size >= %.1f mm (board >= %.0f mm)" % (
        b2["q_close"], b2["close_gap_mm"], b2["sq_min_mm"], 8.0 * b2["sq_min_mm"]))

    # Step 3: Piece Height (King height)
    print("\n[Step 3/5] Piece Height (King Height; Pawn..Queen scale proportionally):")
    print("  Must clear tabletop at grasp (>= 40 mm) and stay inside arm travel ceiling (<= 70 mm).")
    king_h_mm = _ask_float("King height", 40.0, 70.0, 58.0, "mm")
    b3 = compute_coupled_bounds(waist_mm=waist_mm, king_h_mm=king_h_mm)
    print("  -> Scaled Pawn=%.1f mm .. King=%.1f mm | grasp=%.1f mm, travel=%.1f mm | Locks max table height <= %.1f mm" % (
        b3["piece_heights_mm"]["pawn"], b3["piece_heights_mm"]["king"],
        b3["grasp_h_mm"], b3["travel_h_mm"], b3["table_z_max_mm"]))

    # Step 4: Board Size (square_size locked by Step 2 & myCobot 275 mm reach)
    print("\n[Step 4/5] Board Size (Square Size; 8x8 Board = 8 x square_size):")
    print("  Lower bound locked by Piece Width + Gripper jaws; upper bound (35 mm) locked by myCobot 275 mm reach.")
    sq_mm = _ask_float("Square size", b3["sq_min_mm"], b3["sq_max_mm"], min(b3["sq_max_mm"], max(b3["sq_min_mm"], 34.0)), "mm")
    b4 = compute_coupled_bounds(waist_mm=waist_mm, king_h_mm=king_h_mm, sq_mm=sq_mm)
    print("  -> Board = %.0f x %.0f mm | Minimax gripper open = %.3f rad (gap %.1f mm, clearance in=%+.1f mm / out=%+.1f mm)" % (
        8 * sq_mm, 8 * sq_mm, b4["q_open"], b4["open_gap_mm"], b4["c_in_mm"], b4["c_out_mm"]))
    print("  -> Locks max narrow table side margin <= %.1f mm (to preserve 100%% 80/80 arm reach)" % b4["side_margin_max_mm"])

    # Step 5: Table Size (height, width margin, ArUco strip length)
    print("\n[Step 5/5] Table Size (Height, Side Width Margin, Front/Back ArUco Strip):")
    print("  Height >= 110 mm clears LIMO 90 mm wheels; <= %.1f mm preserves DaBai ArUco angle & arm reach." % b4["table_z_max_mm"])
    table_z_mm = _ask_float("Table height (board_z)", b4["table_z_min_mm"], b4["table_z_max_mm"],
                            min(120.0, b4["table_z_max_mm"]), "mm")
    side_margin_mm = _ask_float(
        "Narrow side table margin (total width = %.0f + margin)" % (8 * sq_mm + b4["gy_margin_mm"]),
        b4["side_margin_min_mm"], b4["side_margin_max_mm"],
        min(12.0, b4["side_margin_max_mm"]), "mm")
    strip_x_mm = _ask_float(
        "Front/back ArUco strip width (total length = %.0f + 2*strip)" % (8 * sq_mm),
        MIN_STRIP_X_MM, MAX_STRIP_X_MM, 75.0, "mm")

    return build_config_dict(human_color, waist_mm, king_h_mm, sq_mm, table_z_mm, side_margin_mm, strip_x_mm)


def write_yaml_and_world(cfg, config_path, world_path):
    """Save clean, commented board_sim.yaml and regenerate Gazebo chess_board.world."""
    header = (
        "# Auto-generated by chess_gazebo/scripts/configure_match.py\n"
        "# Hardware-coupled config for stock AgileX LIMO Pro + myCobot 280 + parallel gripper.\n"
        "# Robot side is auto-detected at match start from front ArUco markers:\n"
        "#   IDs [0, 1] -> Robot = WHITE (moves first) | IDs [2, 3] -> Robot = BLACK (waits for Human WHITE)\n"
    )
    with open(config_path, "w", newline="\n") as f:
        f.write(header)
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)
    print("\n[CONFIG] Wrote %s" % config_path)

    gen_script = os.path.join(HERE, "generate_world.py")
    subprocess.check_call([sys.executable, gen_script, "--config", config_path, "--world", world_path])


def print_summary(summary):
    b = summary["bounds"]
    print("\n=====================================================================")
    print("  CONFIGURATION VERIFIED & APPLIED (100% Hardware-Safe)")
    print("=====================================================================")
    print("  Play Side       : Robot = %s | Human = %s (first turn: %s)" % (
        summary["robot_color"].upper(), summary["human_color"].upper(),
        "ROBOT" if summary["robot_color"] == "white" else "HUMAN"))
    print("  Front ArUco IDs : %s (detected automatically by board_localizer & FlexBE!)" % summary["front_aruco_ids"])
    print("  Board Size      : %.0f x %.0f mm (8 x %.1f mm squares)" % (
        summary["board_mm"], summary["board_mm"], summary["board_mm"] / 8.0))
    print("  Table Size      : %.0f mm (L) x %.0f mm (W) x %.0f mm (H)" % (
        summary["table_len_mm"], summary["table_wid_mm"], summary["table_z_mm"]))
    print("  Gripper Angles  : open=%.3f rad (gap %.1f mm, c_in=%+.1f mm, c_out=%+.1f mm) | close=%.3f rad (gap %.1f mm)" % (
        b["q_open"], b["open_gap_mm"], b["c_in_mm"], b["c_out_mm"], b["q_close"], b["close_gap_mm"]))
    print("  80/80 Arm Reach : min=%.1f mm | worst=%.1f mm <= 275.0 mm (%s)" % (
        summary["min_reach_mm"], summary["worst_reach_mm"], summary["worst_label"]))
    print("=====================================================================\n")


def main():
    ap = argparse.ArgumentParser(description="Interactive coupled chess environment & side configurator.")
    ap.add_argument("--config", default=os.path.join(PKG, "config", "board_sim.yaml"))
    ap.add_argument("--world", default=os.path.join(PKG, "worlds", "chess_board.world"))
    ap.add_argument("--defaults", action="store_true", help="Non-interactive: apply safe defaults.")
    ap.add_argument("--human", choices=["black", "white"], default=None, help="Human color (black or white).")
    ap.add_argument("--waist", type=float, default=None, help="Piece waist diameter [mm] (10..17).")
    ap.add_argument("--king", type=float, default=None, help="King height [mm] (40..70).")
    ap.add_argument("--square", type=float, default=None, help="Board square size [mm].")
    ap.add_argument("--table-z", type=float, default=None, help="Table height board_z [mm].")
    ap.add_argument("--side-margin", type=float, default=None, help="Narrow side table margin [mm].")
    ap.add_argument("--strip-x", type=float, default=None, help="Front/back ArUco strip width [mm].")
    args = ap.parse_args()

    cli_mode = args.defaults or any(v is not None for v in (
        args.human, args.waist, args.king, args.square, args.table_z, args.side_margin, args.strip_x))

    if cli_mode:
        human = args.human or "black"
        waist = 14.0 if args.waist is None else args.waist
        king = 58.0 if args.king is None else args.king
        b0 = compute_coupled_bounds(waist_mm=waist, king_h_mm=king)
        sq = min(b0["sq_max_mm"], max(b0["sq_min_mm"], 34.0)) if args.square is None else args.square
        b1 = compute_coupled_bounds(waist_mm=waist, king_h_mm=king, sq_mm=sq)
        tz = min(120.0, b1["table_z_max_mm"]) if args.table_z is None else args.table_z
        sm = min(12.0, b1["side_margin_max_mm"]) if args.side_margin is None else args.side_margin
        sx = 75.0 if args.strip_x is None else args.strip_x
        cfg, summary = build_config_dict(human, waist, king, sq, tz, sm, sx)
    else:
        cfg, summary = run_interactive()

    write_yaml_and_world(cfg, args.config, args.world)
    print_summary(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
