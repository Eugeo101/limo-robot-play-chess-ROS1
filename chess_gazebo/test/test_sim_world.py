import math
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

import chess
import pytest
import yaml

from robot_chess_sim.board_geometry import BoardGeometry
from robot_chess_sim.piece_models import piece_sdf
from robot_chess_sim.pieces import TYPES, initial_square_models

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sim_geometry():
    with open(os.path.join(PKG, "config", "board_sim.yaml")) as f:
        return BoardGeometry.from_dict(yaml.safe_load(f)["board"])


def test_board_frame_matches_configured_side():
    g = sim_geometry()
    a1 = g.to_robot(*g.square_center_board("a1"))
    h8 = g.to_robot(*g.square_center_board("h8"))
    if g.is_rotated_black:
        assert h8[0] < a1[0]      # rank 8 (Black) nearest to the robot
        assert h8[1] > a1[1]      # a-file & graveyard on the robot's right
    else:
        assert a1[0] < h8[0]      # rank 1 (White) nearest to the robot
        assert a1[1] > h8[1]      # h-file & graveyard on the robot's right
    assert a1[2] == pytest.approx(g.board_z)
    assert g.square_at_board(*g.square_center_board("e4")) == chess.E4


def test_squares_centres_round_trip():
    g = sim_geometry()
    for sq in chess.SQUARES:
        assert g.square_at_board(*g.square_center_board(sq)) == sq


def test_graveyard_slots_distinct_and_off_board():
    g = sim_geometry()
    slots = [g.graveyard_slot_board(i) for i in range(g.graveyard_slots)]
    assert len(set(slots)) == g.graveyard_slots
    assert all(g.square_at_board(x, y) is None for x, y in slots)


def test_raised_board_within_arm_reach():
    """All 64 squares & 16 graveyard slots sit inside 0.275 m reach from joint1 (x=-0.030 m)."""
    with open(os.path.join(PKG, "config", "board_sim.yaml")) as f:
        cfg = yaml.safe_load(f)
    g = BoardGeometry.from_dict(cfg["board"])
    presets = cfg["base_presets"]
    j1_dx = -0.030  # myCobot joint1 mounted flush on LIMO aluminum deck at x=-0.030 m
    reaches = []
    for label in g.all_labels():
        bx, by = g.location_board(label)
        wx, wy, _ = g.to_robot(bx, by, 0.0)
        p_name = g.preset_for_location(label, presets)
        rx, ry = presets[p_name]["x"], presets[p_name]["y"]
        reaches.append(math.hypot(wx - (rx + j1_dx), wy - ry))
    assert min(reaches) >= 0.095
    assert max(reaches) <= 0.275


def test_board_fits_stock_camera_rgb_and_depth_at_observe_standoff():
    """Check all four board corners against stock front DaBai FOV & 0.3 m depth min
    at straight observe_front (-0.160, 0.0, 0 deg)."""
    with open(os.path.join(PKG, "config", "board_sim.yaml")) as f:
        cfg = yaml.safe_load(f)
    g = BoardGeometry.from_dict(cfg["board"])
    obs = cfg["base_presets"]["observe_front"]
    rx, ry, ryaw = obs["x"], obs["y"], obs["yaw"]
    cam_x = rx + 0.084 * math.cos(ryaw)
    cam_y = ry + 0.084 * math.sin(ryaw)
    cam_z = 0.18
    c, s = math.cos(ryaw), math.sin(ryaw)
    half_board = 4 * g.square_size + 0.01
    half_hfov = math.radians(71.0 / 2)
    half_vfov = math.radians(43.7 / 2)
    for bx in (-half_board, half_board):
        for by in (-half_board, half_board):
            point = g.to_robot(bx, by)
            dx, dy, dz = point[0] - cam_x, point[1] - cam_y, point[2] - cam_z
            zc = c * dx + s * dy
            xc = s * dx - c * dy
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            depression = math.atan2(-dz, zc)
            assert 0.30 < dist < 3.0
            assert abs(math.atan2(xc, zc)) < half_hfov
            assert abs(depression) < half_vfov


def test_stand_feet_clear_limo_wheel_envelopes(tmp_path):
    g = sim_geometry()
    out = tmp_path / "world.world"
    subprocess.check_call([sys.executable, os.path.join(PKG, "scripts", "generate_world.py"),
                           "--world", str(out)])
    root = ET.parse(str(out)).getroot()
    stand = root.find(".//model[@name='chess_stand']/link")
    legs = [c for c in stand.findall("collision") if c.attrib["name"].startswith("leg_")]
    assert len(legs) == 4
    wheel_centres = [(x, y) for x in (-0.1, 0.1) for y in (-0.065, 0.065)]
    for leg in legs:
        x, y, _ = map(float, leg.find("pose").text.split()[:3])
        sx, sy, _ = map(float, leg.find("geometry/box/size").text.split())
        for wx, wy in wheel_centres:
            dx = max(abs(x - wx) - sx / 2, 0)
            dy = max(abs(y - wy) - sy / 2, 0)
            assert math.hypot(dx, dy) > 0.045


def test_start_position_models():
    models = initial_square_models()
    assert len(models) == 32 and len(set(models.values())) == 32
    assert models["g1"] == "white_knight_g"


@pytest.mark.parametrize("ptype", TYPES)
def test_piece_sdf_is_valid(ptype):
    root = ET.fromstring(piece_sdf("white_%s_x" % ptype, "white", ptype))
    model = root.find("model")
    assert model.find("static").text == "true"
    assert model.find("link/collision") is not None
    waist = model.find("link/collision[@name='grip_waist']/geometry/cylinder")
    assert float(waist.find("radius").text) == pytest.approx(0.0070)
    assert float(waist.find("length").text) == pytest.approx(0.015)


def test_world_file_up_to_date(tmp_path):
    out = tmp_path / "world.world"
    subprocess.check_call([sys.executable, os.path.join(PKG, "scripts", "generate_world.py"),
                           "--world", str(out)])
    with open(os.path.join(PKG, "worlds", "chess_board.world")) as f:
        generated = out.read_text()
        assert generated == f.read()
        assert "<model name='chess_stand'>" in generated
        assert "<collision name='top_collision'>" in generated


def test_rotated_black_robot_configuration_and_reachability():
    """When Human chooses WHITE, board rotates 180 deg: Black pieces & ArUco [2,3] face robot,
    graveyard stays on robot-RIGHT (world y < 0), table & presets stay identical, and 80/80 reach <= 275 mm."""
    sys.path.insert(0, os.path.join(PKG, "scripts"))
    import configure_match as cm

    cfg_w, _ = cm.build_config_dict("black", 14.0, 58.0, 34.0, 120.0, 12.0, 75.0)
    cfg_b, summary = cm.build_config_dict("white", 14.0, 58.0, 34.0, 120.0, 12.0, 75.0)
    g_w = BoardGeometry.from_dict(cfg_w["board"])
    g_b = BoardGeometry.from_dict(cfg_b["board"])
    assert g_b.robot_color == "black"
    assert g_b.front_aruco_ids == [2, 3]
    # Table bounds & all 10 base presets stay 100% identical between White and Black!
    assert g_b.table_bounds_world() == g_w.table_bounds_world()
    assert cfg_b["base_presets"] == cfg_w["base_presets"]
    # Black rank 8 (h8, a8) is nearest the robot; White rank 1 (a1, h1) is farthest!
    a1 = g_b.to_robot(*g_b.square_center_board("a1"))
    h8 = g_b.to_robot(*g_b.square_center_board("h8"))
    assert h8[0] < a1[0]
    assert h8[1] > a1[1]  # h-file on robot's left, a-file on robot's right
    # Front ArUco IDs 2 & 3 sit nearest the robot (smaller world x than IDs 0 & 1)
    m = g_b.aruco_markers_board()
    assert g_b.to_robot(*m[2])[0] < g_b.to_robot(*m[0])[0]
    assert g_b.to_robot(*m[3])[0] < g_b.to_robot(*m[1])[0]
    # All 16 graveyard slots stay on robot's RIGHT (world y < -0.15) and route to play_right_*!
    for i in range(g_b.graveyard_slots):
        gw = g_b.to_robot(*g_b.graveyard_slot_board(i), 0.0)
        assert gw[1] < -0.15
        assert g_b.preset_for_location("graveyard-%d" % i, cfg_b["base_presets"]).startswith("play_right")
    assert summary["worst_reach_mm"] <= 275.0


def test_coupled_hardware_constraints_lock_ranges():
    """Verify physical coupling: piece width locks min square_size; piece height locks max table_z."""
    sys.path.insert(0, os.path.join(PKG, "scripts"))
    import configure_match as cm

    # 17 mm waist locks square_size strictly to 35 mm (280 mm board)
    b_wide = cm.compute_coupled_bounds(waist_mm=17.0, king_h_mm=58.0)
    assert b_wide["sq_min_mm"] == b_wide["sq_max_mm"] == 35.0

    # Tall 70 mm king clamps max table height to 135 mm (225 - 90 travel)
    b_tall = cm.compute_coupled_bounds(waist_mm=14.0, king_h_mm=70.0)
    assert b_tall["table_z_max_mm"] == 135.0

    # Invalid combo (wide 16 mm waist on cramped 30 mm square) must be rejected
    with pytest.raises(ValueError):
        cm.build_config_dict("black", 16.0, 58.0, 30.0, 120.0, 12.0, 75.0)

    # Dynamic piece_sdf scaling reflects custom waist & king height
    root = ET.fromstring(piece_sdf("black_king_test", "black", "king",
                                   waist_diameter=0.016, king_height=0.068, rotated_black=True))
    waist = root.find("model/link/collision[@name='grip_waist']/geometry/cylinder")
    assert float(waist.find("radius").text) == pytest.approx(0.0080)
