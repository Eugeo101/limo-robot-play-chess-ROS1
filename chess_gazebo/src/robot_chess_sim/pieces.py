"""Piece names, colours, dimensions and the occupancy code of a square."""
import chess

COLORS = ("white", "black")

# Occupancy of a square, as published on /chess_sim/occupancy (64 chars, a1..h8)
EMPTY, WHITE, BLACK = ".", "w", "b"
TYPES = ("pawn", "knight", "bishop", "rook", "queen", "king")

PIECE_TYPE_NAME = {
    chess.PAWN: "pawn",
    chess.KNIGHT: "knight",
    chess.BISHOP: "bishop",
    chess.ROOK: "rook",
    chess.QUEEN: "queen",
    chess.KING: "king",
}
PIECE_TYPE_FROM_NAME = {v: k for k, v in PIECE_TYPE_NAME.items()}

BODY_RGB = {
    "white": (0.93, 0.92, 0.86),
    "black": (0.12, 0.10, 0.10),
}

# Realistic slim Staunton pieces sized for myCobot 280 parallel gripper on 34 mm squares [m]:
#   - 14 mm grip waist (r=7 mm) + 42 mm outer open jaw (-0.44 rad) -> +6.0 mm air clearance per side!
#   - 36-56 mm heights keep grasp waist (15-30 mm) well above the tabletop (zero table digging!).
PIECE_RADIUS = 0.0090
PIECE_BODY_RADIUS = 0.0080
PIECE_GRIP_RADIUS = 0.0070
PIECE_GRIP_BOTTOM = 0.015
PIECE_GRIP_TOP = 0.030
PIECE_HEIGHT = {
    "pawn": 0.040,
    "rook": 0.043,
    "knight": 0.046,
    "bishop": 0.049,
    "queen": 0.053,
    "king": 0.058,
}


def color_name(chess_color):
    """chess.WHITE / chess.BLACK -> "white" / "black"."""
    return "white" if chess_color == chess.WHITE else "black"


def chess_color(name):
    return chess.WHITE if name == "white" else chess.BLACK


def opposite(color):
    return "black" if color == "white" else "white"


def initial_model_name(color, piece_type, square_name):
    """Stable Gazebo name of a piece of the start position, e.g. white_knight_g."""
    return "%s_%s_%s" % (color, piece_type, square_name[0])


def initial_square_models(board=None):
    """Map square name -> model name for the standard start position."""
    board = board or chess.Board()
    result = {}
    for square, piece in board.piece_map().items():
        name = chess.square_name(square)
        result[name] = initial_model_name(
            color_name(piece.color), PIECE_TYPE_NAME[piece.piece_type], name)
    return result
