# Real Hardware Deployment Guide — Stock AgileX LIMO Pro + myCobot 280 (ROS 1 Noetic)

Step-by-step field manual for running the autonomous chess-playing mobile manipulator on the **physical AgileX LIMO Pro + Elephant Robotics myCobot 280 + Parallel Gripper + Orbbec DaBai RGB-D + YDLIDAR T-mini Pro**.

> **Zero Risk to Simulation:** Every real-hardware script and launch file is cleanly separated with the `*_real_hw` suffix and uses its own config (`chess_gazebo/config/board_real_hw.yaml`). All Gazebo simulation files and commands remain 100% untouched.

---

## 1. Hardware Inventory & Key Differences vs. Gazebo

| Subsystem | Gazebo Simulation | Physical Robot (`*_real_hw`) |
|---|---|---|
| Mobile Base | `libgazebo_ros_skid_steer_drive.so` (`/limo/imu`, `/odom`, `/cmd_vel`) | `limo_base_node` on `/dev/ttyTHS1` (`/imu`, `/odom`, `/cmd_vel`) |
| 6-DOF Arm & Gripper | `ros_control` (`sim_controllers.launch`) | `mycobot_driver_real_hw.py` via `pymycobot` on `/dev/ttyACM0` (or `/dev/ttyUSB0`) |
| LiDAR | Gazebo ray sensor (`/scan`, `±120°`) | YDLIDAR T-mini Pro (`ydlidar_ros` / `ydlidar_ros_driver`) |
| RGB-D Camera | Gazebo RGB + Depth plugin (zero baseline) | Orbbec DaBai (`astra_camera` / `orbbec_camera`, `16UC1` mm depth, ~25 mm IR–RGB baseline) |
| Piece Grasping | Virtual `/chess_sim/gripper/attach` + kinematic gravity drop | Pure physical rubber-pad parallel gripper squeeze (`0.60 s` dwell) + real gravity |
| Localization | Exact `±1.95 m` Gazebo room walls | `odom + /imu` + **automatic ArUco drift re-anchoring** at `observe_front` (works in ANY room!) or `amcl` |
| Human Moves | `human_cli.py` | Physical human hand directly on the board (**Human-Hand Guard** pauses robot while hand blocks `> 6` squares) |

---

## 2. Phase 0 — Physical Safety & Board Preparation (Before Power-On)

1. **Clear Workspace:** Keep at least `1.5 m × 1.5 m` flat floor around the chess table free of chairs, cables, backpacks, or floor-level mirrors.
2. **Locate Emergency Stops:**
   - Know the position of the **LIMO Pro red hardware power/stop switch**.
   - Keep this terminal command ready at all times to relax all 6 myCobot servos immediately:
     ```bash
     rosservice call /mycobot/release_servos
     ```
     > **Warning:** Support the myCobot arm with one hand before calling `release_servos` so the arm does not drop onto the chessboard.
3. **Set LIMO Pro to 4WD Differential (Skid-Steer) Mode:**
   - Engage the mechanical 4WD latch pin (do **not** use Ackermann steering mode).
   - Confirm the rear LIMO OLED screen reads **4WD** and switch command mode to **ROS** (not RC remote control).
4. **Measure Real Board & Pieces:**
   - Measure with a ruler/caliper and update `chess_gazebo/config/board_real_hw.yaml`:
     - `square_size`: 8-square total playing width ÷ 8 (valid range `0.028 – 0.035 m`, default `0.034 m`).
     - `piece_waist_diameter`: diameter at the piece grip waist (`0.010 – 0.017 m`, default `0.014 m`).
     - `king_height`: height of the tallest piece (`0.040 – 0.070 m`, default `0.058 m`).
     - `board_z`: height of the chessboard playing surface above the floor (`0.110 – 0.140 m`, clears `90 mm` LIMO wheels & preserves `180 mm` DaBai camera depression angle).
5. **Print & Tape the 4 ArUco Markers:**
   - Print **`DICT_4X4_50`** marker IDs **`0, 1, 2, 3`** on **matte white paper** (avoid glossy lamination to prevent ceiling-light glare) with an **exact `44 mm × 44 mm`** outer black square border and at least `8 mm` white quiet border around each marker.
   - Tape flat on the front and back table strips:
     - **ID `0` (front-left) & ID `1` (front-right)** along the **WHITE (rank 1)** edge.
     - **ID `2` & ID `3`** along the **BLACK (rank 8)** edge.
   - **Automatic Side Detection:** Place White near the robot (`[0, 1]` in front) for **Robot = WHITE**; rotate the chessboard 180° (`[2, 3]` in front, keeping the 2×8 graveyard pad on the robot's right!) for **Robot = BLACK**.

---

## 3. Phase 1 — Jetson Software Setup & Serial Port Identification

Connect a monitor/keyboard to the LIMO Pro's onboard Jetson (or SSH via `ssh agilex@<LIMO_IP>`):

```bash
# 1. Install Stockfish UCI and Python packages
sudo apt-get update && sudo apt-get install -y stockfish
python3 -m pip install pymycobot python-chess pyyaml

# 2. Clone workspace & make all scripts executable
mkdir -p ~/chess_ws && cd ~/chess_ws
git clone https://github.com/Eugeo101/limo-robot-play-chess-ROS1.git src
cd src
# Clone upstream vendor/FlexBE packages if not already installed on the Jetson:
git clone https://github.com/agilexrobotics/limo_ros.git
git clone https://github.com/team-vigir/flexbe_behavior_engine.git
git clone https://github.com/FlexBE/flexbe_app.git

chmod +x */scripts/*.py
cd ~/chess_ws
catkin_make && source devel/setup.bash
```

### Find the Exact myCobot USB Port & Baud Rate
Never connect `mycobot_driver_real_hw.py` to `/dev/ttyTHS1` — that hardware UART belongs to `limo_base_node`.

1. Unplug the myCobot USB cable and run: `ls /dev/ttyACM* /dev/ttyUSB*`
2. Plug the myCobot USB cable back in and re-run: `ls /dev/ttyACM* /dev/ttyUSB*`
3. The newly appeared port is your `port_arm` (typically `/dev/ttyACM0` or `/dev/ttyUSB0`).
4. Grant serial port permissions once (log out and back in after):
   ```bash
   sudo usermod -aG dialout $USER
   ```
5. Pick the matching baud rate:
   - **myCobot 280 M5Stack** (small screen on base): `baud_arm:=115200`
   - **myCobot 280 Pi / direct servo bus**: `baud_arm:=1000000`
6. **5-Second Hardware Sanity Test (before launching ROS):**
   ```bash
   python3 -c "from pymycobot import MyCobot280; mc = MyCobot280('/dev/ttyACM0', 115200); print('Live joint angles (deg):', mc.get_angles())"
   ```
   Confirm it prints 6 real floating-point angles (not `None` or `-1`).

---

## 4. Phase 2 — Individual Sensor & Dry-Run Checks (Zero Motion!)

Always source `~/chess_ws/devel/setup.bash` in every terminal.

1. **Test T-mini Pro LiDAR:**
   ```bash
   roslaunch ydlidar_ros X2L.launch   # or ydlidar_ros_driver lidar.launch on newer images
   ```
   Verify in another terminal: `rostopic hz /scan` (should publish ~6–10 Hz).

2. **Test Orbbec DaBai RGB-D Camera (with hardware depth registration ON):**
   ```bash
   roslaunch astra_camera dabai.launch depth_registration:=true
   ```
   *(Use `orbbec_camera` if your Jetson uses the newer Orbbec SDK.)*
   Verify: `rostopic hz /camera/color/image_raw /camera/depth/image_raw`.

3. **Dry-Run Software Test (Motors OFF):**
   ```bash
   roslaunch chess_gazebo real_robot_bringup_real_hw.launch start_base:=false dry_run:=true
   ```
   Verify `/joint_states` publishes all 6 arm joints + `gripper_controller` + 5 mimic joints + 4 wheel joints via `rostopic echo /joint_states -n1`. Press `Ctrl+C` when confirmed.

---

## 5. Phase 3 — On-Site ArUco Board Calibration & First Single-Piece Grasp

1. Park the LIMO Pro **centered facing the chessboard** at roughly `observe_front` (`~16 cm` behind `play_front`, where both front ArUco markers are clearly visible in the RGB image).
2. Launch hardware bringup at **slow initial speed (`arm_speed:=20`)**:
   - **Terminal 1 (Base + Arm):**
     ```bash
     roslaunch chess_gazebo real_robot_bringup_real_hw.launch port_arm:=/dev/ttyACM0 baud_arm:=115200 arm_speed:=20
     ```
   - **Terminal 2 (Real MoveIt):**
     ```bash
     roslaunch limo_mycobot_moveit_config real_moveit_real_hw.launch rviz:=false
     ```
   - **Terminal 3 (Real Perception):**
     ```bash
     roslaunch chess_perception perception_real_hw.launch
     ```
3. Open RViz (`rosrun rviz rviz -d $(rospack find robot_description)/rviz/limo_chess.rviz`) and confirm:
   - **ArUco Debug** draws 3D RGB axes flat on the chessboard and shows `Robot=WHITE` (`[0,1]`) or `Robot=BLACK` (`[2,3]`).
   - **8×8 Grid Debug** distinguishes White (`W`), Black (`B`), and Empty (`.`) squares cleanly. If White and Black invert under your room lights, tune `real_hw.white_black_v_thresh` (default `115.0`) in `board_real_hw.yaml`.
4. **Run the 1-Command Real Board Calibration Wizard:**
   ```bash
   rosrun chess_perception calibrate_board_real_hw.py
   ```
   This verifies all live hardware topics, averages 20 real ArUco frames, measures exact world `(board_x, board_y, board_z, board_yaw)`, auto-computes all 10 `base_presets` with right-side graveyard, verifies `80/80` arm reach `<= 275 mm`, and saves `board_real_hw.yaml`.
5. **Single-Piece Grasp Height Trim (Keep one hand near the power switch!):**
   - Place **1 single pawn** on `e2` (or `e7` if playing Black).
   - Set `real_hw.z_grasp_trim: 0.010` (`+10 mm` high, safely above the table!) in `board_real_hw.yaml` and restart Terminal 3 (`manipulation_real_hw.launch`).
   - Run one controlled test move:
     ```bash
     rosrun chess_manipulation pick_place_node_real_hw.py e2 e4
     ```
   - Observe the finger pad alignment on the pawn waist, then step `z_grasp_trim` down in `2 mm` increments (`0.006 → 0.002 → 0.000`) until the rubber pads grip cleanly on the waist without scraping the board surface.

---

## 6. Phase 4 — Running a Full Autonomous Real-Robot Match

Once calibrated, launch the complete real-hardware stack (**no `human_cli.py` needed** — you move real pieces with your hand!):

1. **Sensor Terminal 1 (LiDAR):**
   ```bash
   roslaunch ydlidar_ros X2L.launch
   ```
2. **Sensor Terminal 2 (Orbbec DaBai RGB-D):**
   ```bash
   roslaunch astra_camera dabai.launch depth_registration:=true
   ```
3. **Terminal 1 (Real LIMO Base + Real myCobot 280 + RViz Map):**
   ```bash
   roslaunch chess_gazebo real_robot_bringup_real_hw.launch port_arm:=/dev/ttyACM0 baud_arm:=115200 arm_speed:=30
   ```
4. **Terminal 2 (Real MoveIt 1):**
   ```bash
   roslaunch limo_mycobot_moveit_config real_moveit_real_hw.launch rviz:=false
   ```
5. **Terminal 3 (Real Perception + Manipulation + Hand-Safe Stockfish Engine):**
   ```bash
   roslaunch chess_engine full_match_real_hw.launch
   ```
6. **Terminal 4 (FlexBE State Machine App):**
   ```bash
   roslaunch flexbe_app flexbe_full.launch
   ```
   Load **`Play Chess Match`** → click **Start Execution**.
   - Robot drives to `observe_front`, reads the front ArUco markers (`[0, 1]` = Robot WHITE moves first; `[2, 3]` = Robot BLACK waits for your White opening move), plays autonomously, pauses safely while your hand is over the board, and confirms your move `2.0 s` after your hand leaves.
   - *(Optional: if you under-promote a pawn to a Knight/Rook/Bishop on the real board, notify the engine via `rostopic pub -1 /chess_hw/human_promotion std_msgs/String "data: 'n'"`.)*

---

## 7. Real-Hardware Troubleshooting Matrix

| Symptom | Likely Cause | Fix |
|---|---|---|
| `SerialException` on myCobot startup | Wrong port or missing `dialout` group | Re-check `ls /dev/ttyACM* /dev/ttyUSB*`, run `sudo usermod -aG dialout $USER`, verify `baud_arm` (`115200` M5 vs `1000000` Pi) |
| LIMO base ignores `/cmd_vel` | LIMO still in RC mode or Ackermann mode | Press mode button on LIMO until OLED shows `ROS` + `4WD`; verify `rostopic echo /odom -n1` |
| ArUco not detected in real room | Glare on glossy markers or wrong `marker_size` | Print matte paper, measure black border with ruler, update `aruco.marker_size` in `board_real_hw.yaml` |
| White/Black colors misclassified | Overhead warm/cool lighting | Open RViz `8x8 Grid Debug`, tune `real_hw.white_black_v_thresh` (`95..140`) in `board_real_hw.yaml` |
| Depth points shifted from RGB pieces | `depth_registration` OFF & missing TF | Launch DaBai with `depth_registration:=true` (or verify `camera_color_optical_frame → camera_depth_optical_frame` TF) |
| Gripper misses piece vertically by a few mm | Slight real table/pad tolerance | Adjust `real_hw.z_grasp_trim` in `±0.002 m` (`±2 mm`) steps in `board_real_hw.yaml` |
| Pieces slip when lifted | Gripper closing value too loose | Tighten `gripper_closed_value` / `squeeze_mm` slightly or add thin silicone grip tape on finger pads |
| Base drifts laterally after many turns | High floor friction / carpet slip | Verify `real_hw.aruco_reanchor: true` (resets drift at `observe_front`), or run `limo_amcl.launch` with `localization_mode: amcl` |
