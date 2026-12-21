#!/usr/bin/env python3
"""Instant Demo Video Scenario Loader (7 Chess Scenarios in 3 Seconds!).

Prepares Gazebo pieces, Stockfish engine FEN, Human CLI FEN, and drives the robot back
to play_front (home) so you can record all 7 scenarios without restarting Gazebo/MoveIt!

Usage:
    rosrun chess_gazebo setup_scenario.py 1     # Human captures Robot piece
    rosrun chess_gazebo setup_scenario.py 2     # Robot Castling (auto + FlexBE msg)
    rosrun chess_gazebo setup_scenario.py 3     # Human Castling (e8g8)
    rosrun chess_gazebo setup_scenario.py 4     # Robot Promotion (e7e8q)
    rosrun chess_gazebo setup_scenario.py 5     # Human Promotion (e2e1 -> choose q/r/b/n)
    rosrun chess_gazebo setup_scenario.py 6     # Robot Wins (Checkmate a1a8#, 1-0)
    rosrun chess_gazebo setup_scenario.py 7     # Human Wins (Checkmate d8d1#, 0-1)
    rosrun chess_gazebo setup_scenario.py reset # Full 32-piece starting game
"""
import sys

import chess
import rospy
from std_msgs.msg import String
from std_srvs.srv import Trigger


SCENARIOS = {
    "1": {
        "name": "Human kills Robot piece (Black Knight captures White Pawn)",
        "fen": "7k/8/8/2n1p3/4P3/8/P7/7K w - - 0 1",
        "forced": None,
        "instructions": (
            "1) Click 'Start Execution' in FlexBE.\n"
            "2) Robot (WHITE) plays 1 quick move, drives to observe_front, and unlocks Human CLI.\n"
            "3) In Terminal 5 (human_cli.py), type:  c5e4\n"
            "   -> Black Knight kills White Pawn on e4 (White disappears, Black replaces it),\n"
            "      camera confirms c5e4, and Robot plays its reply!"
        ),
    },
    "2": {
        "name": "Robot Castling (White O-O, auto without arm + FlexBE message)",
        "fen": "4k3/ppp2ppp/8/8/8/8/5PPP/4K2R w K - 0 1",
        "forced": "e1g1",
        "instructions": (
            "1) Click 'Start Execution' in FlexBE.\n"
            "2) Stockfish outputs e1g1 -> FlexBE logs:\n"
            "   'CASTLING O-O (no arm): Please move White King e1->g1 and Rook h1->f1'\n"
            "3) White King & Rook castle automatically in Gazebo (no arm motion), then robot goes to observe_front!"
        ),
    },
    "3": {
        "name": "Human Castling (Black O-O: e8g8)",
        "fen": "4k2r/5ppp/8/8/8/8/P7/7K w k - 0 1",
        "forced": None,
        "instructions": (
            "1) Click 'Start Execution' in FlexBE.\n"
            "2) Robot plays 1 quick move, drives to observe_front, and unlocks Human CLI.\n"
            "3) In Terminal 5 (human_cli.py), type:  e8g8\n"
            "   -> Black King (e8->g8) + Rook (h8->f8) castle automatically in Gazebo, camera confirms e8g8!"
        ),
    },
    "4": {
        "name": "Robot Promotion (White Pawn e7->e8 promoted to Queen)",
        "fen": "7k/4P3/8/8/8/8/8/4K3 w - - 0 1",
        "forced": "e7e8q",
        "instructions": (
            "1) Click 'Start Execution' in FlexBE.\n"
            "2) Robot immediately drives to play_left_far, picks White Pawn from e7,\n"
            "   swaps it mid-air into a White Queen, and places the Queen on e8!"
        ),
    },
    "5": {
        "name": "Human Promotion (Black Pawn e2->e1, Human chooses q/r/b/n)",
        "fen": "7k/8/8/8/8/8/P3p3/7K w - - 0 1",
        "forced": None,
        "instructions": (
            "1) Click 'Start Execution' in FlexBE.\n"
            "2) Robot plays 1 quick move, drives to observe_front, and unlocks Human CLI.\n"
            "3) In Terminal 5 (human_cli.py), type:  e2e1   (CLI asks q/r/b/n — e.g. type 'n' or 'q')\n"
            "   (Or directly type 'e2e1n' for Knight / 'e2e1q' for Queen!)\n"
            "   -> Black Pawn disappears, chosen piece spawns on e1, camera confirms & Robot replies!"
        ),
    },
    "6": {
        "name": "Robot Wins by Checkmate (White Rook a1->a8#, 1-0)",
        "fen": "6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1",
        "forced": None,
        "instructions": (
            "1) Click 'Start Execution' in FlexBE.\n"
            "2) Stockfish immediately finds Mate-in-1: a1a8#!\n"
            "3) Robot moves White Rook a1->a8, drives to observe_front -> FlexBE logs:\n"
            "   'GAME_OVER:1-0 (CHECKMATE - WHITE (Robot) wins!)' and finishes cleanly!"
        ),
    },
    "7": {
        "name": "Human Wins by Checkmate (Black Rook d8->d1#, 0-1)",
        "fen": "3r3k/8/8/8/8/6p1/P4q2/7K w - - 0 1",
        "forced": None,
        "instructions": (
            "1) Click 'Start Execution' in FlexBE.\n"
            "2) Robot's only legal moves are a2a3 / a2a4 -> moves pawn, drives to observe_front, unlocks Human CLI.\n"
            "3) In Terminal 5 (human_cli.py), type:  d8d1\n"
            "   -> Camera confirms Checkmate (0-1) -> FlexBE logs:\n"
            "   'GAME_OVER:0-1 (CHECKMATE - BLACK (Human) wins!)' and finishes cleanly!"
        ),
    },
}


def main():
    rospy.init_node("setup_scenario", anonymous=True)
    args = rospy.myargv(argv=sys.argv)[1:]
    if not args or args[0] not in list(SCENARIOS.keys()) + ["reset"]:
        print("Usage: rosrun chess_gazebo setup_scenario.py <1..7 | reset>\n")
        for k, sc in sorted(SCENARIOS.items()):
            print("  %s : %s" % (k, sc["name"]))
        print("  reset : Full 32-piece starting game")
        return 1

    key = args[0]
    sim_pub = rospy.Publisher("/chess_sim/set_fen", String, queue_size=1, latch=True)
    eng_pub = rospy.Publisher("/chess_engine/set_fen", String, queue_size=1, latch=True)
    rospy.sleep(0.5)  # allow subscribers to connect

    # 1. Return robot base cleanly to play_front (0, 0, 0) & reset perception fusion buffer
    try:
        rospy.wait_for_service("/chess_perception/reset_fusion", timeout=3.0)
        rospy.ServiceProxy("/chess_perception/reset_fusion", Trigger)()
    except Exception:
        pass
    try:
        print("[SCENARIO] Driving robot to play_front (home)...")
        rospy.wait_for_service("/chess_manipulation/go/play_front", timeout=5.0)
        resp = rospy.ServiceProxy("/chess_manipulation/go/play_front", Trigger)()
        print("[SCENARIO] Base: %s" % resp.message)
    except Exception as exc:
        print("[SCENARIO] Note: base_driver not reached (%s), continuing with board setup..." % exc)

    if key == "reset":
        fen = chess.STARTING_FEN
        rospy.set_param("/chess_cli/fen", fen)
        rospy.set_param("/chess_cli/captured_count", 0)
        sim_pub.publish(String(data=fen))
        eng_pub.publish(String(data=fen))
        rospy.sleep(2.5)
        print("[SCENARIO] Full 32-piece starting board restored!")
        return 0

    sc = SCENARIOS[key]
    fen = sc["fen"]
    eng_payload = ("%s|%s" % (fen, sc["forced"])) if sc["forced"] else fen

    rospy.set_param("/chess_cli/fen", fen)
    rospy.set_param("/chess_cli/captured_count", 0)
    rospy.set_param("/chess_cli/last_promotion", "q")
    sim_pub.publish(String(data=fen))
    eng_pub.publish(String(data=eng_payload))
    rospy.sleep(1.5)

    print("\n============================================================")
    print("SCENARIO %s READY: %s" % (key, sc["name"]))
    print("FEN: %s" % fen)
    print("------------------------------------------------------------")
    print(sc["instructions"])
    print("============================================================\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
