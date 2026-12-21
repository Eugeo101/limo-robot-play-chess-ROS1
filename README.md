# Autonomous Chess-Playing Mobile Manipulator (ROS 1 Noetic)

[![ROS 1 Noetic](https://img.shields.io/badge/ROS-Noetic-22314E?logo=ros)](http://wiki.ros.org/noetic)
[![Gazebo 11](https://img.shields.io/badge/Simulator-Gazebo%2011-orange)](https://classic.gazebosim.org/)
[![MoveIt 1](https://img.shields.io/badge/Motion%20Planning-MoveIt%201-blue)](https://moveit.ros.org/)
[![FlexBE](https://img.shields.io/badge/Autonomy-FlexBE%20Behavior%20Engine-green)](http://philserver.bplaced.net/fbe/)
[![Stockfish 11](https://img.shields.io/badge/Chess%20Engine-Stockfish%2011%20UCI-black)](https://stockfishchess.org/)

A complete, end-to-end **autonomous chess-playing mobile manipulator** built on a **100% stock AgileX LIMO Pro** mobile base paired with an **Elephant Robotics myCobot 280** 6-DOF arm and parallel gripper in **ROS 1 Noetic** — engineered with **zero hardware modifications** (no wrist camera, no custom camera tilt mount, stock `0°` horizontal Orbbec DaBai RGB-D camera, stock front-bay YDLIDAR T-mini Pro).

> **Repository:** <https://github.com/Eugeo101/limo-robot-play-chess-ROS1>  
> **Real-Hardware Deployment Manual:** [`setup_real_hw.md`](setup_real_hw.md)  
> **Recorded Gazebo Simulation Demos:** [`videos/`](videos/README.md)

![RViz Simulation Overview](videos/rviz_simulation.png)

---

## Key Engineering Innovations

1. **100% Stock Hardware Constraint Engineering:**
   - Solves shallow grazing-angle tabletop perception from the stock `0°`-mounted Orbbec DaBai (`z = 180 mm`) using a **lower-ROI `3.5×` vertical perspective stretch**, **IPPE planar `solvePnP`** with mirror-flip rejection (`z_up > 0.70`), **gravity-plane leveling** (zeroing roll/pitch jitter), and **wrap-safe median XYZ + circular-mean yaw smoothing**.
   - Achieves **100% (80/80) workspace reachability** (all 64 squares + 16 graveyard slots, `worst r = 270.1 mm <= 275 mm`) using 6 collision-free side-docking base presets (`play_left_{near,mid,far}` & `play_right_{near,mid,far}`) with flush deck-mounted `joint1`.
2. **ArUco Front-Marker Side Auto-Detection (Play as WHITE or BLACK):**
   - World frame, physical table, and right-side 2×8 graveyard stay fixed. Rotating the chessboard 180° brings Black pieces and front ArUco IDs **`[2, 3]`** in front of the robot (vs. **`[0, 1]`** for White).
   - At startup, FlexBE drives to `observe_front`, reads the front ArUco markers + 3D board yaw, and automatically decides whether the robot plays **WHITE** (moves first) or **BLACK** (waits for the human's White opening move).
3. **Hardware-Coupled Interactive Match Configurator (`configure_match.py`):**
   - Prompts in physical dependency order (**Play Side → Piece Width → Piece Height → Board Size → Table Size**), automatically computing and locking safe ranges from fixed LIMO Pro, myCobot 280, and parallel-gripper geometry (e.g., choosing a wider piece automatically tightens minimum `square_size`; choosing a taller king clamps maximum `table_height`).
4. **Minimax Parallel-Gripper Kinematics:**
   - Inverts the exact 4-bar Collada finger linkage (`13.15 mm`/jaw thickness) dynamically at runtime to equalize inner piece-waist clearance and outer neighbor clearance (`q_open = -0.461 rad → +2.7 mm` per side both inside and outside; `q_close = -0.565 rad → 13.7 mm` on `14.0 mm` waist).
5. **3D RGB-D Voxel Classification + Active Vision + Probabilistic Multi-View Fusion:**
   - Projects 3D depth points into per-square 3D volumes (`12 mm .. king_height+8 mm` = piece, `-8..+8 mm` = empty floor) to eliminate 2D perspective bleed.
   - Detects occluded squares (`conf < 0.50`) and autonomously executes **Active-Vision `+4/-4 cm` micro-sweeps** and **3-view probabilistic evidence fusion** (`observe_front` + `observe_left` + `observe_right`) gated strictly on fresh ArUco re-localization.
6. **Drift-Free Multi-Sensor Base Navigation (`±1.5 mm`):**
   - Fuses `/scan` room-wall matching (in Gazebo) or **live ArUco `observe_front` drift re-anchoring / AMCL** (on real hardware) with `/limo/imu` and `/odom`, pre-compensated `PIVOT_90` skid-steer turns, and automatic closed-loop table keep-out recovery.
7. **Complete Chess Rules + Real-Hardware Transfer Layer:**
   - Supports normal moves, 2-step captures to a 2×8 right-side graveyard, en passant, castling (human-assist with FlexBE prompt + auto Gazebo sync), interactive pawn promotion (`q/r/b/n` for human, Stockfish promotion for robot), checkmate/draw detection, and turn-locked 1–2 move human CLI queueing — plus dedicated `*_real_hw.py` / `*_real_hw.launch` hardware drivers with a **real human-hand safety guard**.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Sensors["Sensors (Gazebo / Real LIMO Pro)"]
        RGB["Orbbec DaBai RGB\n/camera/color/image_raw"]
        DEPTH["Orbbec DaBai Depth\n/camera/depth/image_raw"]
        LIDAR["YDLIDAR T-mini Pro\n/scan"]
        IMU["IMU + Wheel Odom\n/imu & /odom"]
    end

    subgraph Perception["Steps 4–5: chess_perception"]
        LOC["board_localizer\nArUco + IPPE solvePnP\nSide Auto-Detect [0,1] vs [2,3]"]
        CLF["board_classifier\n3D RGB-D Voxel Grid\nProbabilistic Multi-View Fusion"]
    end

    subgraph Brain["Steps 7–8: chess_engine & FlexBE"]
        ENG["chess_engine_node\nStockfish 11 UCI + python-chess\nSteady-State Move Detector"]
        FBE["FlexBE PlayChessMatchSM\nSide Detect -> Play -> Observe\n-> Active Vision -> Multi-View"]
    end

    subgraph Action["Step 6: chess_manipulation & MoveIt"]
        BASE["base_driver\nLiDAR + IMU + Odom Fusion\nTable Keep-Out Recovery"]
        ARM["pick_place_node\nMoveIt 1 OMPL + Cartesian\nDynamic Minimax Gripper"]
    end

    RGB --> LOC
    LOC -->|"TF chessboard_detected\n/detected_side"| CLF
    LOC -->|"/detected_side"| FBE
    LOC -->|"/board_pose (re-anchor)"| BASE
    RGB --> CLF
    DEPTH --> CLF
    CLF -->|"/occupancy /confidence\n/pose_fresh"| ENG
    ENG <-->|"/compute_robot_move\n/check_human_move"| FBE
    FBE -->|"/go/<preset> & /active_nudge"| BASE
    FBE -->|"/move_cmd & /move_result"| ARM
    LIDAR --> BASE
    IMU --> BASE
    BASE --> ARM
```

---

## 9-Milestone Modular Package Structure

Each checkpoint in this repository's Git history corresponds cleanly to one architectural milestone:

| Checkpoint | Package(s) | Responsibility |
|---|---|---|
| **1. Robot & Control** | `robot_description`, `robot_gripper_controller`, `limo_cobot_sim_ref` | Unified URDF/XACRO (stock LIMO Pro + flush-mounted myCobot 280 + parallel gripper `tcp_link` + widened `±0.7` mimic limits + isotropic rubber wheels + unobstructed LiDAR bay) & `ros_control` PID / trajectory controllers |
| **2. Simulation World & Configurator** | `chess_gazebo` | Procedural Gazebo world (`generate_world.py`), slim Staunton pieces (`piece_models.py`), virtual grasp + real kinematic $z(t) = z_0 - \frac{1}{2}gt^2$ gravity drop (`sim_piece_manager.py`), coupled wizard (`configure_match.py`), 7 instant demo scenarios (`setup_scenario.py`), and 16 unit tests (`pytest`) |
| **3. MoveIt 1 Setup** | `limo_mycobot_moveit_config` | `arm` (`joint1 → tcp_link`) & `gripper` (`gripper_controller`) planning groups, SRDF named poses (`home`, `ready`, `open`, `close`), OMPL RRTConnect + KDL IK, tuned execution tolerances (`goal_time=5.0`, `allowed_start_tolerance=0.10`) |
| **4. ArUco Localization** | `chess_perception` (`board_localizer.py`) | Lower-ROI `3.5×` stretch, `DICT_4X4_50` corner detection, IPPE `solvePnP` + LM refinement, gravity leveling, wrap-safe circular-mean yaw + median XYZ, front-marker side detection (`[0,1]` White vs `[2,3]` Black) |
| **5. 3D RGB-D Classification** | `chess_perception` (`board_classifier.py`) | 3D board-frame voxel binning (`piece_z` scaled by `king_height`), RGB luminance color classification, `< 0.31 m` lazy HSV fallback, pose-gated probabilistic multi-view evidence accumulation (`reset_fusion`, `fuse_view`) |
| **6. Navigation & Manipulation** | `chess_manipulation` | `base_driver.py` (LiDAR wall lock + IMU + odom, `PIVOT_90` turn compensation, dynamic table keep-out guard + auto-recovery, Active-Vision `+4/-4 cm` micro-sweep) & `pick_place_node.py` (80/80 geometric preset selection, Cartesian descent/lift, home-reset on tight same-preset corners, `_direct_arm_home` fallback) |
| **7. Chess Intelligence & Human CLI** | `chess_engine`, `chess_gazebo/scripts/human_move.py` | Stockfish 11 UCI subprocess wrapper + depth-3 alpha-beta fallback, zero-copy in-place legal move matching with promotion deduplication, steady-state change debouncing, turn-locked 1–2 move queue `human_cli.py` (supports White or Black automatically) |
| **8. FlexBE Autonomy & RViz Map** | `chess_robot_behaviors`, `chess_map_publisher.py`, `limo_chess.rviz` | `DetectRobotSideState`, `ComputeRobotMoveState`, `ExecuteChessMoveState` (activity-based watchdog + exact result-tag validation), `DrivePresetState`, `ObserveAndFuseState`, `WaitHumanMoveState`, `PlayChessMatchSM`, plus dynamic `/map` (`OccupancyGrid`) & 3D `/chess_rviz/scene_markers` |
| **9. Real Hardware Transfer** | `*_real_hw.py`, `*_real_hw.launch`, `board_real_hw.yaml`, `setup_real_hw.md` | Separate production real-hardware stack (`mycobot_driver_real_hw.py`, `board_localizer_real_hw.py`, `board_classifier_real_hw.py` with stereo `T_rgb_depth`, `calibrate_board_real_hw.py`, `base_driver_real_hw.py` with ArUco drift re-anchoring & LiDAR E-stop, `pick_place_node_real_hw.py`, `chess_engine_node_real_hw.py` with real human-hand guard) |

> **Benchmarking Note:** Side-by-side pre-optimization baseline files (`*_non_optimized.py`) are preserved in `chess_perception`, `chess_manipulation`, and `chess_engine` for engineering comparison.

---

## Hardware-Coupled Engineering Specifications

| Parameter | Default Value | Valid Coupled Range | Engineering Basis |
|---|---|---|---|
| **Board Square Size** | `34.0 mm` (`272 × 272 mm`) | `[sq_min(waist) .. 35.0 mm]` | Lower bound set by gripper jaw clearance (`>= +1.5 mm`/side); upper bound set by myCobot `275 mm` reach |
| **Piece Waist Diameter** | `14.0 mm` (`r = 7.0 mm`) | `10.0 .. 17.0 mm` | `>= 10 mm` clears min jaw gap (`7.1 mm`); `17 mm` locks `square_size = 35 mm` |
| **Piece Height (King)** | `58.0 mm` (Pawn `40 mm`) | `40.0 .. 70.0 mm` | Scales all 6 piece types; `travel_height = king_height + 20 mm`; clamps max `board_z` |
| **Table Height (`board_z`)** | `120.0 mm` | `[110 .. min(140, 225 - travel)] mm` | Clears `90 mm` LIMO wheels below; preserves `180 mm` DaBai ArUco angle & arm reach above |
| **Table Footprint** | `422 mm (L) × 348 mm (W)` | Dynamic via `strip_x` & `side_margin` | Right-side 2×8 graveyard fixed at `y ∈ [-0.160, -0.184] m` for both White & Black |
| **Minimax Gripper Angles** | `open = -0.461 rad` / `close = -0.565 rad` | Computed dynamically at startup | `19.3 mm` inner / `45.6 mm` outer open → exact **`+2.7 mm` inner & `+2.7 mm` outer clearance**; `13.7 mm` closed |
| **80/80 Arm Reach** | `119.0 .. 270.1 mm` | `<= 275.0 mm` | 100% coverage of all 64 squares + 16 graveyard slots from 6 side presets |
| **ArUco Markers** | 4 × `44 mm` `DICT_4X4_50` | IDs `[0,1]` White / `[2,3]` Black | Placed on `75 mm` front/back strips; auto-detects robot color at `observe_front` |
| **RViz Grid Confidence** | Green `>= 0.80` / Yellow `0.55–0.80` / Red `< 0.55` | 3D RGB-D / `< 0.31 m` HSV / Occluded | Triggers Active-Vision nudge & 3-view fusion whenever occluded squares hide a move |

---

## Dependencies & Workspace Build

```bash
# 1. ROS 1 Noetic + system packages
sudo apt-get update && sudo apt-get install -y \
  stockfish ros-noetic-moveit ros-noetic-ros-control ros-noetic-ros-controllers \
  ros-noetic-gazebo-ros-pkgs ros-noetic-cv-bridge ros-noetic-tf2-ros
python3 -m pip install python-chess pyyaml

# 2. Clone this repo + upstream LIMO & FlexBE packages into your catkin workspace
mkdir -p ~/chess_ws && cd ~/chess_ws
git clone https://github.com/Eugeo101/limo-robot-play-chess-ROS1.git src
cd src
git clone https://github.com/agilexrobotics/limo_ros.git
git clone https://github.com/team-vigir/flexbe_behavior_engine.git
git clone https://github.com/FlexBE/flexbe_app.git

# 3. Build & run unit tests (16/16 geometry, reachability, FOV & coupling tests)
cd ~/chess_ws
catkin_make && source devel/setup.bash
PYTHONPATH=src/chess_gazebo/src python3 -m pytest -v src/chess_gazebo/test
```

---

## Running a Full Autonomous Match (Gazebo Simulation)

Source `/opt/ros/noetic/setup.bash && source devel/setup.bash` in every terminal.

### Step 0 — Configure Side & Physical Dimensions *(optional — runs for either White or Black!)*
```bash
rosrun chess_gazebo configure_match.py           # interactive wizard (choose Human=BLACK or Human=WHITE!)
# Quick non-interactive presets:
rosrun chess_gazebo configure_match.py --defaults      # Robot = WHITE, Human = BLACK (ArUco [0,1] front)
rosrun chess_gazebo configure_match.py --human white   # Robot = BLACK, Human = WHITE (ArUco [2,3] front)
```

### Terminals 1–5 — Launch the Full Stack
1. **Terminal 1 — Gazebo Simulation (+ live `/map` & 3D RViz scene publisher):**
   ```bash
   roslaunch chess_gazebo sim_world.launch rviz:=false
   ```
   *(Wait until Terminal 1 prints `32 pieces in the start position`.)*
   - **Optional RViz Terminal** *(run on software OpenGL in Docker/WSL so Gazebo stays on GPU)*:
     ```bash
     GALLIUM_DRIVER=llvmpipe rosrun rviz rviz -d $(rospack find robot_description)/rviz/limo_chess.rviz
     ```
2. **Terminal 2 — MoveIt 1:**
   ```bash
   roslaunch limo_mycobot_moveit_config sim_moveit.launch rviz:=false
   ```
3. **Terminal 3 — Perception, Manipulation & Stockfish Engine:**
   ```bash
   roslaunch chess_engine full_match_nodes.launch
   ```
4. **Terminal 4 — FlexBE App:**
   ```bash
   export DISPLAY=$(ip route | awk '/default/ {print $3}'):0.0   # Docker/WSL only
   roslaunch flexbe_app flexbe_full.launch
   ```
   In FlexBE App: **Behavior Dashboard → Load Behavior → `Play Chess Match` → Runtime Control → Start Execution**.
5. **Terminal 5 — Human Move CLI** *(auto-detects WHITE or BLACK; supports 1 or 2 queued moves)*:
   ```bash
   rosrun chess_engine human_cli.py
   ```
   Example input: `e7e5` or `e7e5, d7d5` (or `e2e4` when playing as White).

### Instant 7-Scenario Demo Loader (No Gazebo Restart Needed!)
Test captures, castling, promotion, and checkmate in 3 seconds:
```bash
rosrun chess_gazebo setup_scenario.py 1     # Human captures Robot piece
rosrun chess_gazebo setup_scenario.py 2     # Robot Castling (O-O auto + FlexBE prompt)
rosrun chess_gazebo setup_scenario.py 3     # Human Castling (e8g8)
rosrun chess_gazebo setup_scenario.py 4     # Robot Promotion (e7e8q mid-air swap)
rosrun chess_gazebo setup_scenario.py 5     # Human Promotion (e2e1 -> choose q/r/b/n)
rosrun chess_gazebo setup_scenario.py 6     # Robot Wins by Checkmate (a1a8#, 1-0)
rosrun chess_gazebo setup_scenario.py 7     # Human Wins by Checkmate (d8d1#, 0-1)
rosrun chess_gazebo setup_scenario.py reset # Restore full 32-piece game
```

> **Running on Physical Hardware?** See the complete beginner-to-deployment guide in [`setup_real_hw.md`](setup_real_hw.md).

---

## Key ROS Topics & Services

| Interface | Type | Purpose |
|---|---|---|
| `/chess_perception/board_pose`, `/marker_count` | `PoseStamped`, `Int32` | 3D ArUco board pose in `base_footprint` & visible marker count |
| `/chess_perception/detected_side` | `std_msgs/String` | Auto-detected robot play side (`white` from `[0,1]` or `black` from `[2,3]`) |
| `/chess_perception/occupancy`, `/confidence`, `/pose_fresh` | `String`, `Float32MultiArray`, `Bool` | Live / multi-view fused 64-square occupancy & confidence |
| `/chess_perception/aruco_debug`, `/grid_debug` | `sensor_msgs/Image` | RViz visual overlays (3D axes + Green/Yellow/Red confidence grid) |
| `/chess_perception/reset_fusion`, `/fuse_view` | `std_srvs/Trigger` | Clear or accumulate probabilistic 3D RGB-D evidence across views |
| `/chess_manipulation/go/<preset>`, `/active_nudge` | `std_srvs/Trigger` | Drift-free base navigation to 10 presets & Active-Vision `+4/-4 cm` peek |
| `/chess_manipulation/move_cmd`, `/move_result`, `/progress` | `std_msgs/String` | MoveIt Cartesian pick-and-place commands, exact-tagged results & FlexBE logs |
| `/chess_engine/compute_robot_move`, `/check_human_move`, `/reset_game` | `std_srvs/Trigger` | Stockfish UCI move solver & pure-vision steady-state move detector |
| `/chess_engine/board_fen`, `/status`, `/robot_color` | `std_msgs/String` | Latched FEN, turn / `GAME_OVER` summary, and active robot side |
| `/chess_match/human_turn_ready` | `std_msgs/Bool` | Locks `human_cli.py` whenever the robot is thinking or moving |
| `/map`, `/chess_rviz/scene_markers` | `OccupancyGrid`, `MarkerArray` | Live 2 cm room map + 3D chessboard, ArUco pads & preset arrows in RViz |

---

## Gazebo Simulation Demo Videos (`videos/`)

All recorded Gazebo & RViz simulation demonstrations live in the [`videos/`](videos/README.md) directory (large `.mp4` files are kept locally / hosted via GitHub Releases to respect GitHub's 100 MB file limit):

| # | File | Demonstrated Capability |
|---|---|---|
| 1 | `1_RH_normal_move.mp4` | Autonomous Robot + Human normal opening exchange (`play_left` + `observe_front` pure RGB-D detection) |
| 2 | `2_R_diagonal_2steps_graveyard.mp4` | 2-step Robot capture (`piece → graveyard-0` on `play_right`, then `attacker → target` on `play_left`) |
| 3 | `3_H_2step_graveyard.mp4` | Human captures Robot piece (victim removed, attacker takes square, camera confirms & Robot replies) |
| 4 | `4_R_castling.mp4` | Robot kingside castling (`O-O`) via FlexBE prompt + automatic board execution |
| 5 | `5_H_castling.mp4` | Human kingside castling (`e8g8`) moving both King & Rook cleanly with camera confirmation |
| 6 | `6_R_promotion.mp4` | Robot pawn promotion (`e7 → e8` Queen swap & placement) |
| 7 | `7_H_promotion.mp4` | Human interactive pawn promotion (`e2 → e1` choosing `q/r/b/n`, camera disambiguation, Robot `h1→g2` reply) |
| 8 | `8_R_win.mp4` | Robot delivers Checkmate (`a1a8#`, `1-0`) and FlexBE terminates cleanly with winner announcement |
| 9 | `9_H_win.mp4` | Human delivers Checkmate (`d8d1#`, `0-1`), camera confirms & unlocks/exits Human CLI cleanly |
| 10 | `10_R_diagonal_2steps_graveyard.mp4` | Extended multi-turn capture + multi-view occlusion resolution & graveyard placement |
| 11 | `still_playing.mp4` | Continuous autonomous gameplay loop (FlexBE + Gazebo + RViz) |
| 12 | `rviz_simulation.png` | Live RViz dashboard (`/map`, `/scan`, `RobotModel`, 3D Chess Scene, `ArUco Debug`, `8×8 Grid Debug`) |
