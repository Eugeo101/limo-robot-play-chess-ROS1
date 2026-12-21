#!/usr/bin/env python3
"""Chess pieces in Gazebo: spawning, "virtual grasp" and ground truth.

Grasping small static objects with simulated fingers is unreliable in ODE,
so a closed gripper holds a piece kinematically: on ~gripper/attach the
piece at the tool centre point (within 1.5 cm sideways, with the TCP at
most 4 cm above the piece's base, i.e. the fingers around it) is attached and then
follows the TCP until ~gripper/release puts it down, upright, on the
surface below.  The arm still has to bring the gripper exactly to the piece:
nothing is attached if it is not there.

Services
    ~gripper/attach    std_srvs/Trigger    grasp the piece at the TCP
    ~gripper/release   std_srvs/Trigger    put the held piece down
    ~reset             std_srvs/Trigger    all 32 pieces back to the start position
Topics
    /chess_sim/occupancy    std_msgs/String  ground-truth occupancy (a1..h8)
    /chess_sim/replace_cmd  std_msgs/String  promotion: '<color> <piece_type>' at TCP

Parameters: ~board (geometry, board pose = world pose since the robot is at
the origin), ~robot_model, ~tcp_offset, ~rate
"""
import math
import threading
import time

import chess
import numpy as np
import rospy
from control_msgs.msg import JointTrajectoryControllerState
from gazebo_msgs.msg import LinkStates, ModelState, ModelStates
from gazebo_msgs.srv import DeleteModel, SetModelState, SpawnModel
from geometry_msgs.msg import Pose
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger, TriggerResponse
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from robot_chess_sim.board_geometry import BoardGeometry
from robot_chess_sim.piece_models import piece_sdf
from robot_chess_sim.pieces import BLACK, EMPTY, WHITE, initial_square_models


def quat_matrix(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class SimPieceManager(object):

    def __init__(self):
        self.g = BoardGeometry.from_dict(rospy.get_param("~board", {}))
        self.robot = rospy.get_param("~robot_model", "limo")
        self.tcp_offset = rospy.get_param("~tcp_offset", 0.06)
        self.grasp_radius = rospy.get_param("~grasp_radius", 0.022)
        self.lock = threading.Lock()
        self.models = {}            # model name -> Pose (all models)
        self.flange = None          # Pose of the robot's flange link
        self.held = None            # (model, offset below TCP)
        self.promotions = 0

        for srv in ("/gazebo/spawn_sdf_model", "/gazebo/delete_model",
                    "/gazebo/set_model_state"):
            rospy.wait_for_service(srv)
        self.spawn = rospy.ServiceProxy("/gazebo/spawn_sdf_model", SpawnModel)
        self.delete = rospy.ServiceProxy("/gazebo/delete_model", DeleteModel)
        self.set_state = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)
        self.state_pub = rospy.Publisher("/gazebo/set_model_state", ModelState, queue_size=10)
        self.occ_pub = rospy.Publisher("/chess_sim/occupancy", String, queue_size=1, latch=True)
        # Rigidly mirror gripper_controller's smooth desired command (zero feedback jitter!)
        self._mimic_joints = [
            "gripper_base_to_gripper_left2",
            "gripper_left3_to_gripper_left1",
            "gripper_base_to_gripper_right3",
            "gripper_base_to_gripper_right2",
            "gripper_right3_to_gripper_right1",
        ]
        self._last_mimic_q = None
        self.mimic_pub = rospy.Publisher("/gripper_mimic_controller/command", JointTrajectory, queue_size=1)
        self.grip_pub = rospy.Publisher("/gripper_controller/command", JointTrajectory, queue_size=1)
        rospy.Subscriber("/gripper_controller/state", JointTrajectoryControllerState,
                         self._on_gripper_state, queue_size=1)
        rospy.Subscriber("/gazebo/model_states", ModelStates, self.on_models, queue_size=1)
        rospy.Subscriber("/gazebo/link_states", LinkStates, self.on_links, queue_size=1)

        # Wait until limo, ros_control (/joint_states), AND Gazebo's OGRE camera thread
        # (/camera/color/image_raw) are 100% up before spawning 32 piece models (prevents
        # Gazebo 11 + Mesa D3D12 OGRE Scene::AddVisual segfault exit code 139 at startup!).
        rospy.loginfo("Waiting for robot '%s' + /joint_states + /camera/color/image_raw...", self.robot)
        deadline = time.time() + 45.0
        arm_ready = False
        while not rospy.is_shutdown() and time.time() < deadline:
            if self.robot in self.models:
                try:
                    js = rospy.wait_for_message("/joint_states", JointState, timeout=1.0)
                    if "joint2_to_joint1" in js.name:
                        arm_ready = True
                        break
                except Exception:
                    pass
            time.sleep(0.2)
        if not arm_ready:
            rospy.logwarn("Proceeding after timeout waiting for /joint_states")
        try:
            rospy.wait_for_message("/camera/color/image_raw", Image, timeout=15.0)
        except Exception:
            rospy.logwarn("Proceeding after timeout waiting for first camera frame")
        # Wall-clock settle so gzclient finishes loading chessboard & human visuals first
        time.sleep(2.5)
        # Initialize parallel gripper cleanly to dynamic minimax 'open' for configured board/pieces
        q_init = self._compute_initial_open_angle()
        self._send_gripper_init(q_init)

        self.reset_board()
        rospy.Service("~gripper/attach", Trigger, self.on_attach)
        rospy.Service("~gripper/release", Trigger, self.on_release)
        rospy.Subscriber("~replace_cmd", String, self.on_replace_cmd, queue_size=5)
        rospy.Subscriber("~castle_cmd", String, self.on_castle_cmd, queue_size=5)
        rospy.Subscriber("~set_fen", String, self.on_set_fen, queue_size=5)
        rospy.Service("~reset", Trigger, lambda _r: (self.reset_board(),
                                                     TriggerResponse(True, "reset"))[1])
        rospy.Timer(rospy.Duration(1.0 / rospy.get_param("~rate", 30.0)), self.update_held)
        rospy.Timer(rospy.Duration(0.5), self.publish_occupancy)
        rospy.loginfo("sim piece manager ready")

    # ------------------------------------------------------------ state
    def _compute_initial_open_angle(self):
        """Compute minimax-optimal open gripper angle [rad] directly from configured board/pieces."""
        d_w = self.g.piece_waist_diameter * 1000.0
        sq = self.g.square_size * 1000.0
        r_nb = self.g.piece_neighbor_radius * 1000.0
        target_gap = max(d_w + 4.0, min(40.0, sq - r_nb - 13.15 + 0.5 * d_w))
        lo, hi = -0.68, 0.10
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            lx = -0.012 + (-0.027 * math.cos(mid) - 0.016 * math.sin(mid))
            gap = (-2.0 * lx - 0.0388) * 1000.0
            if gap < target_gap:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def _send_gripper_init(self, q):
        """Move both master and mimic gripper joints cleanly to initial open stance."""
        jt_m = JointTrajectory()
        jt_m.joint_names = ["gripper_controller"]
        pt_m = JointTrajectoryPoint(positions=[q], time_from_start=rospy.Duration(0.3))
        jt_m.points = [pt_m]
        self.grip_pub.publish(jt_m)
        self._publish_mimic(q, duration=0.3)

    def _publish_mimic(self, q, duration=0.10):
        jt = JointTrajectory()
        jt.joint_names = self._mimic_joints
        pt = JointTrajectoryPoint(positions=[q, -q, -q, -q, q], time_from_start=rospy.Duration(duration))
        jt.points = [pt]
        self.mimic_pub.publish(jt)

    def _on_gripper_state(self, msg):
        """Mirror gripper_controller's smooth desired position onto all 5 mimic joints."""
        if not msg.desired.positions:
            return
        q = float(msg.desired.positions[0])
        if self._last_mimic_q is not None and abs(q - self._last_mimic_q) < 0.01:
            return
        self._last_mimic_q = q
        self._publish_mimic(q, duration=0.10)

    def on_models(self, msg):
        with self.lock:
            self.models = dict(zip(msg.name, msg.pose))

    def on_links(self, msg):
        name = "%s::joint6_flange" % self.robot
        if name in msg.name:
            self.flange = msg.pose[msg.name.index(name)]

    def tcp_world(self):
        f = self.flange
        if f is None:
            return None
        axis = quat_matrix(f.orientation)[:, 2]
        p = np.array([f.position.x, f.position.y, f.position.z])
        return p + self.tcp_offset * axis

    def pieces(self):
        with self.lock:
            return {n: p for n, p in self.models.items() if n.startswith(("white_", "black_"))}

    def board_xy(self, pose):
        """Board-frame (x, y) of a world pose (robot at the world origin)."""
        dx, dy = pose.position.x - self.g.board_x, pose.position.y - self.g.board_y
        c, s = math.cos(self.g.board_yaw), math.sin(self.g.board_yaw)
        return c * dx + s * dy, -s * dx + c * dy

    def publish_occupancy(self, _event=None):
        occ = [EMPTY] * 64
        for name, pose in self.pieces().items():
            if self.held and self.held[0] == name:
                continue
            if abs(pose.position.z - self.g.board_z) > 0.005:
                continue
            sq = self.g.square_at_board(*self.board_xy(pose))
            if sq is not None:
                occ[sq] = WHITE if name.startswith("white_") else BLACK
        self.occ_pub.publish(String("".join(occ)))

    # ---------------------------------------------------------- spawning
    def _spawn(self, name, color, ptype, x, y, z):
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = x, y, z
        pose.orientation.w = 1.0
        xml = piece_sdf(
            name, color, ptype,
            waist_diameter=self.g.piece_waist_diameter,
            king_height=self.g.king_height,
            rotated_black=self.g.is_rotated_black,
        )
        resp = self.spawn(model_name=name, model_xml=xml,
                          robot_namespace="", initial_pose=pose, reference_frame="world")
        if not resp.success:
            rospy.logerr("spawning %s failed: %s", name, resp.status_message)
        return resp.success

    def reset_board(self):
        self.held = None
        rospy.sleep(0.5)
        for name in list(self.pieces()):
            self.delete(model_name=name)
        for square, name in sorted(initial_square_models().items()):
            color, ptype, _ = name.split("_", 2)
            p = self.g.to_robot(*self.g.square_center_board(square))
            self._spawn(name, color, ptype, p[0], p[1], p[2])
            time.sleep(0.05)  # pace OGRE visual insertions to prevent gzserver D3D12 race
        rospy.loginfo("32 pieces in the start position")

    # ----------------------------------------------------------- grasping
    def nearest_piece(self, point, max_height=None):
        """Piece closest (sideways) to the TCP among those the fingers are
        around: TCP near the piece's base up to `max_height` above it."""
        if max_height is None:
            max_height = max(0.055, self.g.grasp_height + 0.020)
        best = None
        for name, pose in self.pieces().items():
            if not -0.012 <= point[2] - pose.position.z <= max_height:
                continue
            d = math.hypot(pose.position.x - point[0], pose.position.y - point[1])
            if best is None or d < best[0]:
                best = (d, name, pose)
        return best

    def update_held(self, _event):
        held = self.held
        tcp = self.tcp_world()
        if held is None or tcp is None:
            return
        st = ModelState()
        st.model_name = held[0]
        st.reference_frame = "world"
        st.pose.position.x, st.pose.position.y = tcp[0], tcp[1]
        st.pose.position.z = tcp[2] - held[1]
        st.pose.orientation.w = 1.0
        self.state_pub.publish(st)

    def on_attach(self, _req):
        tcp = self.tcp_world()
        if tcp is None:
            return TriggerResponse(False, "gripper pose unknown")
        best = self.nearest_piece(tcp)
        if best is None or best[0] > self.grasp_radius:
            return TriggerResponse(False, "no piece between the fingers (nearest %.3f m, tcp=(%.3f,%.3f,%.3f))"
                                   % (best[0] if best else -1, tcp[0], tcp[1], tcp[2]))
        d, name, pose = best
        self.held = (name, tcp[2] - pose.position.z)
        rospy.loginfo("gripper holds %s (%.1f mm off centre)", name, d * 1000)
        return TriggerResponse(True, name)

    def _surface_z_at(self, wx, wy):
        """Return supporting surface height (board_z on table/graveyard, 0.0 floor outside table)."""
        x0, x1, y_min, y_max = self.g.table_bounds_world()
        on_table = (x0 <= wx <= x1) and (y_min <= wy <= y_max)
        return self.g.board_z if on_table else 0.0

    def on_release(self, _req):
        held, self.held = self.held, None
        if held is None:
            return TriggerResponse(True, "nothing held")
        name, z_off = held
        tcp = self.tcp_world()
        if tcp is None:
            return TriggerResponse(False, "gripper pose unknown")

        wx, wy = float(tcp[0]), float(tcp[1])
        target_z = self._surface_z_at(wx, wy)
        z0 = max(target_z, float(tcp[2] - z_off))

        # Real gravity free-fall (z(t) = z0 - 0.5*g*t^2, g=9.81 m/s^2) onto board/floor
        # without adding 32 dynamic ODE rigid bodies that hurt RTF or tip pieces over!
        g_acc = 9.81
        if z0 > target_z + 0.001:
            t_fall = math.sqrt(2.0 * (z0 - target_z) / g_acc)
            t0 = rospy.Time.now().to_sec()
            rate = rospy.Rate(50)
            while not rospy.is_shutdown():
                dt = max(0.0, rospy.Time.now().to_sec() - t0)
                if dt >= t_fall:
                    break
                st = ModelState()
                st.model_name = name
                st.reference_frame = "world"
                st.pose.position.x, st.pose.position.y = wx, wy
                st.pose.position.z = max(target_z, z0 - 0.5 * g_acc * dt * dt)
                st.pose.orientation.w = 1.0
                self.state_pub.publish(st)
                rate.sleep()

        st = ModelState()
        st.model_name = name
        st.reference_frame = "world"
        st.pose.position.x, st.pose.position.y = wx, wy
        st.pose.position.z = target_z
        st.pose.orientation.w = 1.0
        resp = self.set_state(model_state=st)
        rospy.loginfo("released %s (dropped %.1f mm under gravity onto z=%.3f m)",
                      name, (z0 - target_z) * 1000.0, target_z)
        return TriggerResponse(resp.success, name)

    def on_replace_cmd(self, msg):
        """Swap held pawn at TCP for promoted piece (expects '<color> <piece_type>')."""
        parts = msg.data.strip().split()
        if len(parts) != 2:
            rospy.logwarn("replace_cmd expects '<color> <piece_type>', got '%s'", msg.data)
            return
        color, piece_type = parts
        tcp = self.tcp_world()
        if tcp is None:
            rospy.logwarn("replace_cmd: gripper pose unknown")
            return
        if self.held is not None:
            name, z_off = self.held
            sx, sy, sz = float(tcp[0]), float(tcp[1]), float(tcp[2] - z_off)
            self.held = None  # pause update_held while swapping model
        else:
            best = self.nearest_piece(tcp)
            if best is None or best[0] > self.grasp_radius:
                rospy.logwarn("replace_cmd: no piece at the gripper")
                return
            _, name, pose = best
            z_off = float(tcp[2] - pose.position.z)
            sx, sy, sz = float(pose.position.x), float(pose.position.y), float(pose.position.z)

        self.delete(model_name=name)
        rospy.sleep(0.08)
        self.promotions += 1
        new = "%s_%s_promoted_%d" % (color, piece_type, self.promotions)
        if self._spawn(new, color, piece_type, sx, sy, sz):
            self.held = (new, z_off)
            rospy.loginfo("promoted %s -> %s", name, new)

    def _piece_at_square(self, sq):
        """Return Gazebo model name currently standing on chess.Square `sq`."""
        for name, pose in self.pieces().items():
            if abs(pose.position.z - self.g.board_z) > 0.02:
                continue
            if self.g.square_at_board(*self.board_xy(pose)) == sq:
                return name
        return None

    def _move_static_piece(self, model_name, dst_sq):
        """Delete + respawn a static piece cleanly onto dst_sq (updates GUI, RGB, and depth)."""
        parts = model_name.split("_")
        color, ptype = parts[0], parts[1]
        self.promotions += 1
        new_name = "%s_%s_castle_%d" % (color, ptype, self.promotions)
        p = self.g.to_robot(*self.g.square_center_board(dst_sq))
        self.delete(model_name=model_name)
        rospy.sleep(0.08)
        self._spawn(new_name, color, ptype, p[0], p[1], p[2])

    def on_castle_cmd(self, msg):
        """Automatically castle King + Rook in Gazebo without arm (expects '<k_from> <k_to> <r_from> <r_to>')."""
        parts = msg.data.strip().split()
        if len(parts) != 4:
            rospy.logwarn("castle_cmd expects 4 squares, got '%s'", msg.data)
            return
        k_from, k_to, r_from, r_to = [chess.parse_square(s) for s in parts]
        king_name = self._piece_at_square(k_from)
        rook_name = self._piece_at_square(r_from)
        if king_name:
            self._move_static_piece(king_name, k_to)
        if rook_name:
            self._move_static_piece(rook_name, r_to)
        rospy.loginfo("Auto-castled %s (%s->%s) & %s (%s->%s) in Gazebo",
                      king_name, parts[0], parts[1], rook_name, parts[2], parts[3])

    def on_set_fen(self, msg):
        """Replace all Gazebo chess pieces with the exact layout specified by a FEN string."""
        fen = msg.data.strip().split("|")[0].strip()
        try:
            board = chess.Board(fen)
        except Exception as exc:
            rospy.logerr("set_fen invalid FEN '%s': %s", fen, exc)
            return
        self.held = None
        for name in list(self.pieces()):
            self.delete(model_name=name)
        time.sleep(0.25)
        seq = 0
        for sq, pc in sorted(board.piece_map().items()):
            seq += 1
            col = "white" if pc.color == chess.WHITE else "black"
            pt = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop",
                  chess.ROOK: "rook", chess.QUEEN: "queen", chess.KING: "king"}[pc.piece_type]
            sq_name = chess.square_name(sq)
            self.promotions += 1
            mname = "%s_%s_sc%d_%s" % (col, pt, self.promotions, sq_name)
            p = self.g.to_robot(*self.g.square_center_board(sq_name))
            self._spawn(mname, col, pt, p[0], p[1], p[2])
            time.sleep(0.05)
        rospy.loginfo("Loaded scenario FEN (%d pieces): %s", seq, fen)


if __name__ == "__main__":
    rospy.init_node("chess_sim")
    SimPieceManager()
    rospy.spin()
