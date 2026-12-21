"""SDF of the chess pieces spawned in Gazebo (supports dynamic piece width & height scaling).

A piece is a static model (it only moves when an arm carries it): a wide base,
a cylindrical grip waist for the parallel gripper, and a distinct Staunton-style
silhouette per piece type (pawn, rook, knight, bishop, queen, king).
The model origin is at the bottom centre.
"""
import math

from robot_chess_sim.pieces import (BODY_RGB, PIECE_BODY_RADIUS, PIECE_GRIP_BOTTOM,
                                    PIECE_GRIP_RADIUS, PIECE_GRIP_TOP, PIECE_HEIGHT,
                                    PIECE_RADIUS)


def piece_dimensions(waist_diameter=None, king_height=None):
    """Compute scaled piece radii, grip-waist band, and type heights [m] from user config."""
    grip_r = PIECE_GRIP_RADIUS if waist_diameter is None else (0.5 * float(waist_diameter))
    r_scale = grip_r / PIECE_GRIP_RADIUS
    body_r = PIECE_BODY_RADIUS * r_scale
    base_r = PIECE_RADIUS * r_scale

    h_scale = 1.0 if king_height is None else (float(king_height) / PIECE_HEIGHT["king"])
    heights = {k: round(v * h_scale, 4) for k, v in PIECE_HEIGHT.items()}
    # Keep grip waist cleanly above tabletop (>= 12 mm) and below pawn head
    grip_bot = round(max(0.012, PIECE_GRIP_BOTTOM * h_scale), 4)
    grip_top = round(min(heights["pawn"] - 0.008, PIECE_GRIP_TOP * h_scale), 4)
    if grip_top <= grip_bot + 0.008:
        grip_top = round(grip_bot + 0.010, 4)
    return {
        "base_r": base_r,
        "body_r": body_r,
        "grip_r": grip_r,
        "r_scale": r_scale,
        "grip_bot": grip_bot,
        "grip_top": grip_top,
        "heights": heights,
    }


def _material(rgb):
    r, g, b = rgb
    return ("<material><ambient>{r} {g} {b} 1</ambient><diffuse>{r} {g} {b} 1</diffuse>"
            "<specular>0.15 0.15 0.15 1</specular></material>").format(r=r, g=g, b=b)


def _cyl(name, x, y, z, r, length, mat, roll=0.0, pitch=0.0, yaw=0.0):
    return (
        "<visual name='{name}'><pose>{x:.4f} {y:.4f} {z:.4f} {ro:.4f} {pi:.4f} {ya:.4f}</pose>"
        "<geometry><cylinder><radius>{r:.4f}</radius><length>{l:.4f}</length></cylinder></geometry>"
        "{m}</visual>"
    ).format(name=name, x=x, y=y, z=z, ro=roll, pi=pitch, ya=yaw, r=r, l=length, m=mat)


def _sphere(name, x, y, z, r, mat):
    return (
        "<visual name='{name}'><pose>{x:.4f} {y:.4f} {z:.4f} 0 0 0</pose>"
        "<geometry><sphere><radius>{r:.4f}</radius></sphere></geometry>"
        "{m}</visual>"
    ).format(name=name, x=x, y=y, z=z, r=r, m=mat)


def _box(name, x, y, z, sx, sy, sz, mat, roll=0.0, pitch=0.0, yaw=0.0):
    return (
        "<visual name='{name}'><pose>{x:.4f} {y:.4f} {z:.4f} {ro:.4f} {pi:.4f} {ya:.4f}</pose>"
        "<geometry><box><size>{sx:.4f} {sy:.4f} {sz:.4f}</size></box></geometry>"
        "{m}</visual>"
    ).format(name=name, x=x, y=y, z=z, ro=roll, pi=pitch, ya=yaw, sx=sx, sy=sy, sz=sz, m=mat)


def _top_visuals(piece_type, h, mat, dims, color="white", facing_sign=1.0):
    """Build recognizable Staunton-style tops above grip_top."""
    top_base = dims["grip_top"]
    rem = max(0.008, h - top_base)
    grip_r = dims["grip_r"]
    body_r = dims["body_r"]
    rs = dims["r_scale"]
    parts = []

    if piece_type == "pawn":
        neck_h = max(0.002, rem * 0.25)
        parts.append(_cyl("neck", 0, 0, top_base + neck_h / 2 - 0.0005, grip_r * 0.72, neck_h + 0.001, mat))
        collar_z = top_base + neck_h
        parts.append(_cyl("collar", 0, 0, collar_z, grip_r * 0.96, 0.0022, mat))
        head_r = max(0.0038, min(body_r * 0.85, (h - collar_z) * 0.54))
        parts.append(_sphere("head", 0, 0, h - head_r, head_r, mat))

    elif piece_type == "rook":
        turret_h = rem * 0.65
        parts.append(_cyl("turret", 0, 0, top_base + turret_h / 2, body_r * 0.95, turret_h, mat))
        crenel_h = rem * 0.35
        crenel_z = top_base + turret_h + crenel_h / 2
        r_off = body_r * 0.68
        for i in range(4):
            ang = i * math.pi / 2
            parts.append(_box("crenel_%d" % i, r_off * math.cos(ang), r_off * math.sin(ang),
                              crenel_z, 0.0042 * rs, 0.0042 * rs, crenel_h, mat))

    elif piece_type == "knight":
        # White faces +X (toward Black) in normal setup, flipped when table is rotated 180 deg
        f = (1.0 if color == "white" else -1.0) * facing_sign
        neck_h = rem * 0.65
        parts.append(_box("neck", -0.001 * f * rs, 0, top_base + neck_h / 2,
                          0.0085 * rs, 0.0075 * rs, neck_h, mat, pitch=0.22 * f))
        parts.append(_box("snout", 0.0045 * f * rs, 0, h - 0.0045,
                          0.010 * rs, 0.0065 * rs, 0.0055, mat, pitch=0.35 * f))
        parts.append(_box("ear_l", -0.0025 * f * rs, 0.0024 * rs, h - 0.0015, 0.0025 * rs, 0.0020 * rs, 0.0040, mat))
        parts.append(_box("ear_r", -0.0025 * f * rs, -0.0024 * rs, h - 0.0015, 0.0025 * rs, 0.0020 * rs, 0.0040, mat))

    elif piece_type == "bishop":
        parts.append(_cyl("collar", 0, 0, top_base + 0.0015, body_r * 0.92, 0.0025, mat))
        mitre_r = grip_r * 0.78
        parts.append(_cyl("mitre_stem", 0, 0, top_base + rem * 0.35, mitre_r * 0.85, rem * 0.45, mat))
        parts.append(_sphere("mitre_dome", 0, 0, top_base + rem * 0.68, mitre_r, mat))
        parts.append(_sphere("finial", 0, 0, h - 0.002, 0.0022 * rs, mat))

    elif piece_type == "queen":
        parts.append(_cyl("collar", 0, 0, top_base + 0.0015, body_r * 0.95, 0.0030, mat))
        stem_h = rem * 0.50
        parts.append(_cyl("upper_stem", 0, 0, top_base + 0.0015 + stem_h / 2,
                          grip_r * 0.82, stem_h + 0.002, mat))
        crown_z = top_base + 0.0015 + stem_h + 0.0020
        parts.append(_cyl("coronet", 0, 0, crown_z, body_r * 0.98, 0.0050, mat))
        for i in range(6):
            ang = i * math.pi / 3
            parts.append(_sphere("pearl_%d" % i,
                                 body_r * 0.82 * math.cos(ang),
                                 body_r * 0.82 * math.sin(ang),
                                 crown_z + 0.0030, 0.0018 * rs, mat))
        parts.append(_sphere("crown_dome", 0, 0, min(h - 0.0030, crown_z + 0.0032), 0.0032 * rs, mat))

    elif piece_type == "king":
        parts.append(_cyl("collar", 0, 0, top_base + 0.0015, body_r * 0.98, 0.0030, mat))
        stem_h = rem * 0.44
        parts.append(_cyl("upper_stem", 0, 0, top_base + 0.0015 + stem_h / 2,
                          grip_r * 0.85, stem_h + 0.002, mat))
        crown_z = top_base + 0.0015 + stem_h + 0.0020
        parts.append(_cyl("crown", 0, 0, crown_z, body_r * 1.0, 0.0055, mat))
        cross_base = crown_z + 0.0020
        cross_h = max(0.005, h - cross_base)
        parts.append(_box("cross_v", 0, 0, cross_base + cross_h / 2, 0.0024 * rs, 0.0024 * rs, cross_h + 0.001, mat))
        parts.append(_box("cross_h", 0, 0, cross_base + cross_h * 0.65, 0.0075 * rs, 0.0024 * rs, 0.0024, mat))

    return "".join(parts)


def piece_sdf(model_name, color, piece_type, waist_diameter=None, king_height=None, rotated_black=False):
    """Generate complete Gazebo 1.6 SDF XML for a Staunton piece (optionally scaled)."""
    dims = piece_dimensions(waist_diameter=waist_diameter, king_height=king_height)
    h = dims["heights"][piece_type]
    grip_bot, grip_top = dims["grip_bot"], dims["grip_top"]
    upper_h = max(0.005, h - grip_top)
    m = _material(BODY_RGB[color])
    grip_z = (grip_bot + grip_top) / 2.0
    grip_h = grip_top - grip_bot
    base_r, body_r, grip_r = dims["base_r"], dims["body_r"], dims["grip_r"]

    lower_top = grip_bot + 0.0005
    lower_bot = 0.0065
    lower_h = max(0.003, lower_top - lower_bot)
    visuals = (
        _cyl("base_foot", 0, 0, 0.0020, base_r, 0.0040, m)
        + _cyl("base_rim", 0, 0, 0.0055, body_r, 0.0036, m)
        + _cyl("lower_taper", 0, 0, (lower_bot + lower_top) / 2.0,
               (body_r + grip_r) / 2.0, lower_h, m)
        + _cyl("grip_waist", 0, 0, grip_z, grip_r, grip_h + 0.001, m)
        + _top_visuals(piece_type, h, m, dims, color=color, facing_sign=(-1.0 if rotated_black else 1.0))
    )
    # Virtual grasp holds static pieces kinematically; collide_without_contact keeps
    # collision geometry intact while preventing immovable pieces from deflecting the arm.
    nocontact = "<surface><contact><collide_without_contact>true</collide_without_contact></contact></surface>"
    collision = (
        "<collision name='base_collision'><pose>0 0 0.002 0 0 0</pose><geometry><cylinder>"
        "<radius>{base_r:.4f}</radius><length>0.004</length></cylinder></geometry>{nc}</collision>"
        "<collision name='lower_collision'><pose>0 0 0.008 0 0 0</pose><geometry><cylinder>"
        "<radius>{body_r:.4f}</radius><length>0.008</length></cylinder></geometry>{nc}</collision>"
        "<collision name='grip_waist'><pose>0 0 {grip_z:.4f} 0 0 0</pose><geometry><cylinder>"
        "<radius>{grip_r:.4f}</radius><length>{grip_h:.4f}</length></cylinder></geometry>{nc}</collision>"
        "<collision name='upper_collision'><pose>0 0 {upper_z:.4f} 0 0 0</pose><geometry><cylinder>"
        "<radius>{body_r:.4f}</radius><length>{upper_h:.4f}</length></cylinder></geometry>{nc}</collision>"
    ).format(base_r=base_r, body_r=body_r,
             grip_z=grip_z, grip_r=grip_r, grip_h=grip_h,
             upper_z=grip_top + upper_h / 2.0, upper_h=upper_h, nc=nocontact)
    return ("<?xml version='1.0'?><sdf version='1.6'><model name='{name}'>"
            "<static>true</static><link name='link'>{c}{v}</link></model></sdf>").format(
                name=model_name, c=collision, v=visuals)
