"""Where the chessboard is, seen from the robot (supports White & 180-deg rotated Black setups).

Board frame: origin at the centre of the board, on the playing surface;
+x from the a-file to the h-file, +y from rank 1 to rank 8, +z up.

The board pose is given in the robot's world / home base_footprint frame
(board_x, board_y, board_z, board_yaw):
  - Robot plays WHITE (Human = BLACK): board_yaw = -pi/2 -> board +y (rank 1->8) = world +x,
    front ArUco markers facing robot are IDs [0, 1], graveyard (+x in board) sits on world -y (right).
  - Robot plays BLACK (Human = WHITE): board_yaw = +pi/2 (table rotated 180 deg!) -> board -y
    (rank 8->1) = world +x, Black pieces sit right in front of robot, front ArUco markers facing
    robot are IDs [2, 3], and graveyard (+x in board) rotates to world +y (left).

All table bounds, base presets, keep-out guards, and MoveIt planning-scene boxes derive
directly from this geometry so changing board/table/piece dimensions or flipping play side
updates the entire pipeline consistently.
"""
import math

import chess
import numpy as np

# Fixed stock AgileX LIMO Pro + myCobot 280 hardware constants [m]
LIMO_WHEEL_HALF_WIDTH = 0.095     # outer wheel edge from robot center [m]
LIMO_LANE_CLEARANCE = 0.008       # wheel-to-table lateral safety clearance [m]
MYCOBOT_JOINT1_DX = -0.030        # myCobot joint1 X offset in base_footprint [m]
MYCOBOT_MAX_REACH = 0.275         # reliable top-down Cartesian reach from joint1 [m]


class BoardGeometry(object):

    PARAM_KEYS = (
        "square_size", "board_x", "board_y", "board_z", "board_yaw",
        "graveyard_x", "graveyard_y", "graveyard_dx", "graveyard_dy",
        "graveyard_rows", "graveyard_slots", "grasp_height",
        "travel_height", "observe_x", "observe_y", "observe_height",
        "piece_waist_diameter", "piece_neighbor_radius", "king_height",
        "table_strip_x", "table_side_margin", "table_graveyard_margin",
        "human_color",
    )

    def __init__(self, square_size=0.034, board_x=0.400, board_y=0.0, board_z=0.120,
                 board_yaw=-math.pi / 2, graveyard_x=0.160, graveyard_y=-0.119,
                 graveyard_dx=0.024, graveyard_dy=0.034, graveyard_rows=8,
                 graveyard_slots=16, grasp_height=0.038, travel_height=0.078,
                 observe_x=0.0, observe_y=-0.04, observe_height=0.14,
                 piece_waist_diameter=0.014, piece_neighbor_radius=0.0085,
                 king_height=0.058, table_strip_x=0.075,
                 table_side_margin=0.012, table_graveyard_margin=0.064,
                 human_color=None):
        self.square_size = float(square_size)
        self.board_x = float(board_x)
        self.board_y = float(board_y)
        self.board_z = float(board_z)
        self.board_yaw = float(board_yaw)
        self.graveyard_x = float(graveyard_x)
        self.graveyard_y = float(graveyard_y)
        self.graveyard_dx = float(graveyard_dx)
        self.graveyard_dy = float(graveyard_dy)
        self.graveyard_rows = int(graveyard_rows)
        self.graveyard_slots = int(graveyard_slots)
        self.grasp_height = float(grasp_height)
        self.travel_height = float(travel_height)
        self.observe_x = float(observe_x)
        self.observe_y = float(observe_y)
        self.observe_height = float(observe_height)
        self.piece_waist_diameter = float(piece_waist_diameter)
        self.piece_neighbor_radius = float(piece_neighbor_radius)
        self.king_height = float(king_height)
        self.table_strip_x = float(table_strip_x)
        self.table_side_margin = float(table_side_margin)
        self.table_graveyard_margin = float(table_graveyard_margin)
        if human_color is None:
            self.human_color = "white" if math.sin(self.board_yaw) > 0.0 else "black"
        else:
            self.human_color = str(human_color).lower()
        self.base_offset = 0.0

    @classmethod
    def from_dict(cls, params):
        return cls(**{k: params[k] for k in cls.PARAM_KEYS if k in params})

    @property
    def robot_color(self):
        """'black' when table is rotated 180 deg (board_yaw ~ +pi/2), else 'white'."""
        return "black" if math.sin(self.board_yaw) > 0.0 else "white"

    @property
    def is_rotated_black(self):
        """True when table is rotated 180 deg so Black pieces & ArUco [2, 3] face the robot."""
        return math.sin(self.board_yaw) > 0.0

    @property
    def front_aruco_ids(self):
        """Front ArUco IDs facing the robot at observe_front ([0, 1] White, [2, 3] Black)."""
        return [2, 3] if self.is_rotated_black else [0, 1]

    # ----------------------------------------------------------- transforms
    def board_to_robot_matrix(self):
        """4x4 transform board frame -> base_footprint (world frame when base_offset=0)."""
        c, s = math.cos(self.board_yaw), math.sin(self.board_yaw)
        m = np.eye(4)
        m[:2, :2] = [[c, -s], [s, c]]
        m[:3, 3] = [self.board_x - self.base_offset, self.board_y, self.board_z]
        return m

    def to_robot(self, bx, by, bz=0.0):
        p = self.board_to_robot_matrix() @ np.array([bx, by, bz, 1.0])
        return p[:3]

    # ----------------------------------------------------------- table & presets
    def table_bounds_world(self):
        """Return (x_min, x_max, y_min, y_max) of the tabletop in world frame [m].

        The physical table & 2x8 graveyard ALWAYS remain on the robot's RIGHT (world -y)
        for both White (board_yaw=-pi/2) and Black (board_yaw=+pi/2) setups, so all 10
        base_presets, keep-out guards, and /map remain identical regardless of play side!
        """
        half = 4.0 * self.square_size
        half_x = half + self.table_strip_x
        x_min = self.board_x - half_x
        x_max = self.board_x + half_x
        y_max = self.board_y + half + self.table_side_margin
        y_min = self.board_y - (half + self.table_graveyard_margin)
        return (x_min, x_max, y_min, y_max)

    def compute_base_presets(self):
        """Compute all 10 collision-free LIMO Pro base presets [x, y, yaw] in world frame."""
        x_min, _x_max, y_min, y_max = self.table_bounds_world()
        lane_off = LIMO_WHEEL_HALF_WIDTH + LIMO_LANE_CLEARANCE  # 0.103 m outside table edge
        y_left = round(y_max + lane_off, 3)
        y_right = round(y_min - lane_off, 3)

        # Center joint1 (at x = base_x - 0.030) over near (rank 2/7), mid (4.5), far (7/2)
        dx_span = 2.5 * self.square_size
        x_near = round(self.board_x - dx_span - MYCOBOT_JOINT1_DX, 3)
        x_mid = round(self.board_x - MYCOBOT_JOINT1_DX, 3)
        x_far = round(self.board_x + dx_span - MYCOBOT_JOINT1_DX, 3)

        # Keep exact 34.9 cm front standoff from table front edge so front ArUco IDs are crisp
        obs_front_x = round(x_min - 0.349, 3)
        obs_side_y = round(max(abs(y_max), abs(y_min)) + 0.320, 3)

        return {
            "observe_front":   {"x": obs_front_x, "y":  0.000,       "yaw":  0.0},
            "observe_left":    {"x": round(self.board_x, 3), "y":  obs_side_y, "yaw": -1.5708},
            "observe_right":   {"x": round(self.board_x, 3), "y": -obs_side_y, "yaw":  1.5708},
            "play_front":      {"x": 0.000,       "y":  0.000,       "yaw":  0.0},
            "play_left_near":  {"x": x_near,      "y":  y_left,      "yaw":  0.0},
            "play_left":       {"x": x_mid,       "y":  y_left,      "yaw":  0.0},
            "play_left_far":   {"x": x_far,       "y":  y_left,      "yaw":  0.0},
            "play_right_near": {"x": x_near,      "y":  y_right,     "yaw":  0.0},
            "play_right":      {"x": x_mid,       "y":  y_right,     "yaw":  0.0},
            "play_right_far":  {"x": x_far,       "y":  y_right,     "yaw":  0.0},
        }

    def preset_for_location(self, label, presets=None):
        """Select the minimum-reach play preset for any square or graveyard slot.

        Works automatically for BOTH White (board_yaw=-pi/2) and 180-deg rotated Black
        (board_yaw=+pi/2) boards and any configured square/table size by minimizing actual
        Euclidean horizontal distance from myCobot joint1 (x_preset - 0.030, y_preset).
        """
        presets = presets or self.compute_base_presets()
        saved_off = self.base_offset
        self.base_offset = 0.0
        wx, wy, _ = self.to_robot(*self.location_board(label), 0.0)
        self.base_offset = saved_off

        if label.startswith("graveyard-"):
            # Graveyard always belongs to its own table side (right when White, left when Black)
            cand_names = (
                ["play_left_near", "play_left", "play_left_far"]
                if wy >= self.board_y else
                ["play_right_near", "play_right", "play_right_far"]
            )
        else:
            cand_names = [
                "play_left_near", "play_left", "play_left_far",
                "play_right_near", "play_right", "play_right_far",
            ]

        best_name, best_dist = None, 1e9
        for name in cand_names:
            if name not in presets:
                continue
            px = float(presets[name]["x"]) + MYCOBOT_JOINT1_DX
            py = float(presets[name]["y"])
            dist = math.hypot(wx - px, wy - py)
            if dist < best_dist:
                best_dist = dist
                best_name = name
        return best_name

    # --------------------------------------------------------------- squares
    def square_center_board(self, square):
        if isinstance(square, str):
            square = chess.parse_square(square)
        f, r = chess.square_file(square), chess.square_rank(square)
        return ((f - 3.5) * self.square_size, (r - 3.5) * self.square_size)

    def square_at_board(self, bx, by):
        f = int(math.floor(bx / self.square_size + 4.0))
        r = int(math.floor(by / self.square_size + 4.0))
        if 0 <= f < 8 and 0 <= r < 8:
            return chess.square(f, r)
        return None

    def graveyard_slot_board(self, index):
        index = max(0, min(int(index), self.graveyard_slots - 1))
        col, row = divmod(index, self.graveyard_rows)
        return (self.graveyard_x + col * self.graveyard_dx,
                self.graveyard_y + row * self.graveyard_dy)

    def location_board(self, label):
        """Board-frame (x, y) of a square name or "graveyard-<n>"."""
        if label.startswith("graveyard-"):
            return self.graveyard_slot_board(int(label.split("-")[1]))
        return self.square_center_board(label)

    # ------------------------------------------------------- arm targets
    def grasp_point(self, label):
        """TCP target (base_footprint) for grasping/releasing at a location."""
        bx, by = self.location_board(label)
        return self.to_robot(bx, by, self.grasp_height)

    def travel_point(self, label):
        bx, by = self.location_board(label)
        return self.to_robot(bx, by, self.travel_height)

    def observe_point(self):
        """TCP observation target, slightly on the robot's side of the board."""
        return self.to_robot(self.observe_x, self.observe_y, self.observe_height)

    def all_labels(self):
        return ([chess.square_name(s) for s in chess.SQUARES] +
                ["graveyard-%d" % i for i in range(self.graveyard_slots)])

    def aruco_markers_board(self):
        """Return {id: (bx, by)} for the 4 DICT_4X4_50 markers (clear of board frame & graveyard).

        IDs 0, 1 sit along White's side (my < 0); IDs 2, 3 sit along Black's side (my > 0).
        """
        half = 4.0 * self.square_size
        # Keep markers cleanly inside the board X span & centered in the front/back strips
        mx_off = max(0.045, half - 0.045)
        my_off = half + max(0.040, min(0.048, self.table_strip_x * 0.58))
        return {
            0: (-mx_off, -my_off),
            1: ( mx_off, -my_off),
            2: ( mx_off,  my_off),
            3: (-mx_off,  my_off),
        }
