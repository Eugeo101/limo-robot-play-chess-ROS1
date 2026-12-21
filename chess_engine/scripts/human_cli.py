#!/usr/bin/env python3
"""Step 7: Human Move CLI (executes legal Black moves directly in Gazebo).

- Validates every move strictly via python-chess (2-square pawn opening, 1-square after,
  captures, en passant, castling, check/checkmate, promotion).
- Locks input automatically while the robot is still moving (/chess_match/human_turn_ready).
- Illegal moves are rejected in the CLI without modifying Gazebo.
- Legal moves respawn the piece directly in Gazebo (and remove human-captured pieces
  off-board into the human's hand, keeping our graveyard & robot lanes clear).
- Never notifies the robot: the robot's DaBai RGB-D camera detects the move on its own!

Usage:
  rosrun chess_engine human_cli.py            # interactive prompt (auto-locks during robot turn)
  rosrun chess_engine human_cli.py e7e5       # single move
  rosrun chess_engine human_cli.py "e7 to e5"
"""
import os
import sys

SCRIPTS_DIR = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "..", "chess_gazebo", "scripts"))
sys.path.insert(0, SCRIPTS_DIR)

import human_move  # noqa: E402

if __name__ == "__main__":
    sys.exit(human_move.main())
