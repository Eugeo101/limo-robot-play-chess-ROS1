#!/usr/bin/env python3
"""Step 5: 8x8 Chessboard Occupancy & Piece Color Classifier (3D RGB-D Voxel Fusion).

Uses the 3D board pose from Step 4 (TF: camera_color_optical_frame -> chessboard_detected):
  1. Back-projects the DaBai depth image into 3D points in the board frame (bx, by, bz).
  2. Bins 3D points into each of the 64 squares' 3D volume (0.010 m < bz < 0.055 m):
       - Eliminates 2D perspective bleed from tall pieces onto squares behind them.
       - Automatically rejects the tabletop (bz ~ 0) and human opponent (outside board).
  3. Colors occupied squares by projecting their 3D piece points into the RGB image (HSV).
  4. Distinguishes visible empty squares (floor points at |bz| < 0.008 m -> high conf)
     from occluded squares (0 piece & 0 floor points -> low conf for multi-view scan).

Publishes:
  - /chess_perception/occupancy   (std_msgs/String, 64 chars a1..h8: 'w', 'b', '.')
  - /chess_perception/confidence  (std_msgs/Float32MultiArray, 64 floats in [0, 1])
  - /chess_perception/grid_debug  (sensor_msgs/Image, 2D top-down 8x8 grid + labels)

Services (for multi-view occlusion resolution from observe_front / left / right):
  - /chess_perception/reset_fusion  (std_srvs/Trigger)
  - /chess_perception/fuse_view     (std_srvs/Trigger)
"""
import threading

import chess
import cv2
import numpy as np
import rospy
import tf2_ros
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool, Float32MultiArray, Int32, String
from std_srvs.srv import Trigger, TriggerResponse

from robot_chess_sim.board_geometry import BoardGeometry


def quat_to_mat(q):
    """Convert geometry_msgs/Quaternion -> 3x3 rotation matrix."""
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def depth_to_board_points(depth_img, K_d, T_board_cam, stride=2):
    """Vectorized back-projection of depth image -> (N, 3) board-frame & (N, 3) cam-frame points.

    stride=2 subsamples 640x400 -> 320x200 for fast real-time processing (~1 ms in NumPy).
    Returns (pts_board, pts_cam) for all valid depth pixels in [0.28 m, 2.2 m].
    """
    d = depth_img[::stride, ::stride].astype(np.float64)
    if depth_img.dtype == np.uint16:
        d = d * 0.001  # real Orbbec DaBai 16UC1 is in millimeters -> meters

    h, w = d.shape
    uu, vv = np.meshgrid(np.arange(w) * stride, np.arange(h) * stride)
    valid = np.isfinite(d)
    valid[valid] &= (d[valid] > 0.28) & (d[valid] < 2.2)
    z = d[valid]
    if z.size == 0:
        return np.empty((0, 3)), np.empty((0, 3))

    fx, fy = K_d[0, 0], K_d[1, 1]
    cx, cy = K_d[0, 2], K_d[1, 2]
    x = (uu[valid] - cx) * z / fx
    y = (vv[valid] - cy) * z / fy
    pts_cam = np.column_stack([x, y, z])  # (N, 3) in camera optical frame [m]

    # Rigid transform: P_board = R_bc @ P_cam + t_bc
    pts_board = pts_cam @ T_board_cam[:3, :3].T + T_board_cam[:3, 3]
    return pts_board, pts_cam


def classify_piece_color(pts_cam_sq, rgb, K_rgb):
    """Determine white ('w') vs black ('b') from the RGB pixels of a square's 3D piece points."""
    # Project 3D camera points onto RGB image plane: u = fx * X/Z + cx, v = fy * Y/Z + cy
    u = np.round(K_rgb[0, 0] * pts_cam_sq[:, 0] / pts_cam_sq[:, 2] + K_rgb[0, 2]).astype(int)
    v = np.round(K_rgb[1, 1] * pts_cam_sq[:, 1] / pts_cam_sq[:, 2] + K_rgb[1, 2]).astype(int)
    h, w = rgb.shape[:2]
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    if not np.any(ok):
        return "w", 0.50

    bgr = rgb[v[ok], u[ok]]
    # Brightness (max channel / Value in HSV): white pieces ~220, black pieces ~35
    val = np.median(np.max(bgr, axis=1))
    return ("b", 0.95) if val < 115.0 else ("w", 0.95)


def classify_rgb_fallback(hsv_patch):
    """Fallback when a square is closer than DaBai's 0.3 m depth cutoff -> (label, conf)."""
    if hsv_patch.size == 0:
        return ".", 0.20
    med_s = float(np.median(hsv_patch[:, :, 1]))
    med_v = float(np.median(hsv_patch[:, :, 2]))
    if med_v < 72.0:
        return "b", 0.70
    if med_s < 52.0 and med_v > 165.0:
        return "w", 0.70
    return ".", 0.65


def warp_topdown_board(rgb, K, D, rvec, tvec, half_board, out_px=320):
    """Flatten the perspective camera view of the 8x8 board into a square 2D top-down image."""
    corners_3d = np.array([
        [-half_board,  half_board, 0.0],
        [ half_board,  half_board, 0.0],
        [ half_board, -half_board, 0.0],
        [-half_board, -half_board, 0.0],
    ], dtype=np.float64)
    img_pts, _ = cv2.projectPoints(corners_3d, rvec, tvec, K, D)
    src = img_pts.reshape(4, 2).astype(np.float32)
    dst = np.array([[0, 0], [out_px - 1, 0], [out_px - 1, out_px - 1], [0, out_px - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(rgb, H, (out_px, out_px))


class BoardClassifier(object):

    def __init__(self):
        board_cfg = rospy.get_param("/chess_sim/board", rospy.get_param("~board", {}))
        self.g = BoardGeometry.from_dict(board_cfg)
        self.piece_z_max = max(0.050, self.g.king_height + 0.008)  # scales with configured piece height!
        self.board_frame = rospy.get_param("~board_frame", "chessboard_detected")
        self.min_piece_pts = int(rospy.get_param("~min_piece_pts", 6))  # min 3D pts in piece voxel
        self.min_floor_pts = int(rospy.get_param("~min_floor_pts", 3))  # min 3D pts on empty floor
        rate_hz = float(rospy.get_param("~rate_hz", 2.0))

        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.K_rgb = None
        self.D_rgb = None
        self.K_depth = None
        self.cam_frame = "camera_color_optical_frame"
        self.latest_rgb = None
        self.latest_depth = None
        self.frame_seq = 0
        self._last_proc_seq = -1

        # Live board pose tracking: prefer FRESH ArUco TF (< 5.0 s) at current pose (zero odom drift!)
        self.T_odom_board = None
        self.last_fresh_stamp = 0.0
        self.last_marker_count = 0
        self.last_board_xyz = None
        self.pose_is_fresh = False
        self.last_labels = ["."] * 64
        self.last_confs = [0.0] * 64
        self.fused_labels = ["."] * 64
        self.fused_confs = [0.0] * 64
        # Probabilistic multi-view evidence accumulator per square: {'w': score, 'b': score, '.': score}
        self.fused_evidence = [{"w": 0.0, "b": 0.0, ".": 0.0} for _ in range(64)]
        self.fusion_active = False  # True after fuse_view() until reset_fusion()

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        self.occ_pub = rospy.Publisher("/chess_perception/occupancy", String, queue_size=1, latch=True)
        self.conf_pub = rospy.Publisher("/chess_perception/confidence", Float32MultiArray, queue_size=1, latch=True)
        self.fresh_pub = rospy.Publisher("/chess_perception/pose_fresh", Bool, queue_size=1, latch=True)
        self.debug_pub = rospy.Publisher("/chess_perception/grid_debug", Image, queue_size=1)

        rospy.Subscriber("/camera/color/camera_info", CameraInfo, self._on_rgb_info, queue_size=1)
        rospy.Subscriber("/camera/color/image_raw", Image, self._on_rgb, queue_size=1)
        rospy.Subscriber("/camera/depth/camera_info", CameraInfo, self._on_depth_info, queue_size=1)
        rospy.Subscriber("/camera/depth/image_raw", Image, self._on_depth, queue_size=1)
        rospy.Subscriber("/chess_perception/marker_count", Int32, self._on_marker_count, queue_size=1)
        rospy.Subscriber("/chess_perception/board_pose", PoseStamped, self._on_board_pose, queue_size=1)

        rospy.Service("/chess_perception/reset_fusion", Trigger, self._on_reset_fusion)
        rospy.Service("/chess_perception/fuse_view", Trigger, self._on_fuse_view)

        rospy.Timer(rospy.Duration(1.0 / rate_hz), self._tick)
        rospy.loginfo("Step 5 BoardClassifier (3D RGB-D Voxel) ready (square_size=%.3f m)",
                      self.g.square_size)

    def _on_rgb_info(self, msg):
        if self.K_rgb is None and msg.K[0] > 0:
            self.K_rgb = np.array(msg.K, dtype=np.float64).reshape(3, 3)
            self.D_rgb = np.array(msg.D if len(msg.D) >= 4 else [0, 0, 0, 0, 0], dtype=np.float64)
            self.cam_frame = msg.header.frame_id or self.cam_frame

    def _on_depth_info(self, msg):
        if self.K_depth is None and msg.K[0] > 0:
            self.K_depth = np.array(msg.K, dtype=np.float64).reshape(3, 3)

    def _on_rgb(self, msg):
        try:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            with self.lock:
                self.latest_rgb = img
                self.frame_seq += 1
        except Exception as exc:
            rospy.logwarn_throttle(5.0, "RGB decode error: %s", exc)

    def _on_depth(self, msg):
        try:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            with self.lock:
                self.latest_depth = img
                self.frame_seq += 1
        except Exception as exc:
            rospy.logwarn_throttle(5.0, "Depth decode error: %s", exc)

    def _on_marker_count(self, msg):
        self.last_marker_count = int(msg.data)

    def _on_board_pose(self, msg):
        p = msg.pose.position
        self.last_board_xyz = (float(p.x), float(p.y), float(p.z))

    def _tf_to_mat(self, target, source):
        tf_msg = self.tf_buffer.lookup_transform(target, source, rospy.Time(0), rospy.Duration(0.1))
        T = np.eye(4)
        T[:3, :3] = quat_to_mat(tf_msg.transform.rotation)
        T[:3, 3] = [tf_msg.transform.translation.x,
                    tf_msg.transform.translation.y,
                    tf_msg.transform.translation.z]
        return T, tf_msg.header.stamp.to_sec()

    def _lookup_board_pose(self):
        """Return live T_cam_board (4x4). Uses FRESH ArUco TF (<5.0 s) directly in camera frame
        to eliminate skid-steer odom drift across observe_front / observe_left / observe_right."""
        now_s = rospy.Time.now().to_sec()
        self.pose_is_fresh = False
        try:
            T_cb, stamp_s = self._tf_to_mat(self.cam_frame, self.board_frame)
            if (now_s - stamp_s) <= 5.0:
                # Fresh ArUco detection at the CURRENT robot pose (zero odom drift!)
                self.pose_is_fresh = True
                self.last_fresh_stamp = stamp_s
                try:
                    self.T_odom_board, _ = self._tf_to_mat("odom", self.board_frame)
                except Exception:
                    pass
                return T_cb
        except Exception:
            pass

        # Fallback while driving or between ArUco frames: project latched odom pose
        if self.T_odom_board is None:
            return None
        try:
            T_cam_odom, _ = self._tf_to_mat(self.cam_frame, "odom")
            return T_cam_odom @ self.T_odom_board
        except Exception:
            return None

    def _on_reset_fusion(self, _req):
        with self.lock:
            self.fused_labels = ["."] * 64
            self.fused_confs = [0.0] * 64
            self.fused_evidence = [{"w": 0.0, "b": 0.0, ".": 0.0} for _ in range(64)]
            self.fusion_active = False
        rospy.loginfo("[chess_perception/board_classifier] Multi-view evidence buffer cleared (live mode)")
        return TriggerResponse(True, "Multi-view evidence buffer cleared")

    def _on_fuse_view(self, _req):
        """Wait briefly for a FRESH ArUco board pose at this viewpoint, then accumulate
        confidence-weighted evidence across views (Probabilistic Multi-View Occupancy Fusion)."""
        deadline = rospy.Time.now() + rospy.Duration(3.0)
        while not rospy.is_shutdown() and not self.pose_is_fresh and rospy.Time.now() < deadline:
            rospy.sleep(0.15)

        with self.lock:
            fresh = self.pose_is_fresh
            markers = self.last_marker_count
            updated = 0
            # Only fuse if ArUco re-localized cleanly at this pose (rejects drifted odom views!)
            if fresh:
                # Views with >= 2 ArUco markers have tighter PnP pose -> higher evidence weight
                view_w = 1.25 if markers >= 2 else 1.0
                for i in range(64):
                    c = float(self.last_confs[i])
                    if c >= 0.50:
                        lbl = self.last_labels[i]
                        self.fused_evidence[i][lbl] += c * view_w
                        ev = self.fused_evidence[i]
                        best_lbl = max(ev, key=ev.get)
                        total = ev["w"] + ev["b"] + ev["."]
                        posterior = ev[best_lbl] / max(total, 1e-6)
                        # Scale fused confidence up toward 0.98 as consistent views reinforce each other
                        new_conf = min(0.98, posterior * (0.85 + 0.13 * min(1.0, ev[best_lbl] / 1.5)))
                        if best_lbl != self.fused_labels[i] or abs(new_conf - self.fused_confs[i]) > 0.01:
                            updated += 1
                        self.fused_labels[i] = best_lbl
                        self.fused_confs[i] = new_conf
                    elif self.fused_confs[i] == 0.0:
                        self.fused_labels[i] = "."
                        self.fused_confs[i] = 0.35

            # Never lock onto an all-zero buffer if no fresh view has fused yet!
            has_data = any(c >= 0.5 for c in self.fused_confs)
            self.fusion_active = has_data
            occ = "".join(self.fused_labels if has_data else self.last_labels)
            confs = list(self.fused_confs if has_data else self.last_confs)

        self.occ_pub.publish(String(data=occ))
        self.conf_pub.publish(Float32MultiArray(data=confs))
        self.fresh_pub.publish(Bool(data=(fresh or has_data)))
        low_cnt = sum(1 for c in confs if c < 0.5)
        mean_c = float(np.mean(confs))
        w_cnt, b_cnt, e_cnt = occ.count("w"), occ.count("b"), occ.count(".")
        b_txt = ("(%.2f,%.2f,%.2f)" % self.last_board_xyz) if self.last_board_xyz else "none"
        rospy.loginfo("[chess_perception/board_classifier] Fused view: fresh=%s markers=%d board=%s updated=%d/64 w=%d b=%d empty=%d low(<0.5)=%d mean=%.2f",
                      fresh, markers, b_txt, updated, w_cnt, b_cnt, e_cnt, low_cnt, mean_c)
        return TriggerResponse(True, "fresh=%s markers=%d board=%s updated=%d w=%d b=%d empty=%d low=%d mean=%.2f" % (
            fresh, markers, b_txt, updated, w_cnt, b_cnt, e_cnt, low_cnt, mean_c))

    def _tick(self, _event=None):
        with self.lock:
            if self.latest_rgb is None or self.frame_seq == self._last_proc_seq:
                return
            rgb = self.latest_rgb.copy()
            depth = None if self.latest_depth is None else self.latest_depth.copy()
            self._last_proc_seq = self.frame_seq
        if self.K_rgb is None:
            return

        T_cb = self._lookup_board_pose()
        if T_cb is None:
            rospy.loginfo_throttle(5.0, "Waiting for Step 4 TF %s -> %s ...",
                                   self.cam_frame, self.board_frame)
            return

        rvec, _ = cv2.Rodrigues(T_cb[:3, :3])
        tvec = T_cb[:3, 3].reshape(3, 1)
        T_bc = np.linalg.inv(T_cb)  # board <- camera transform
        sq_s = self.g.square_size
        half_b = 4.0 * sq_s

        # 1. Back-project depth image into 3D board-frame points (bx, by, bz)
        piece_pts_by_sq = [[] for _ in range(64)]
        floor_cnt = [0] * 64
        if depth is not None and self.K_depth is not None:
            pts_b, pts_c = depth_to_board_points(depth, self.K_depth, T_bc, stride=2)
            # Keep only 3D points strictly inside the 8x8 board footprint
            in_b = ((pts_b[:, 0] > -half_b) & (pts_b[:, 0] < half_b) &
                    (pts_b[:, 1] > -half_b) & (pts_b[:, 1] < half_b))
            pb, pc = pts_b[in_b], pts_c[in_b]

            # Compute exact (file, rank) index in 0..7 and distance from square center
            fi = np.floor(pb[:, 0] / sq_s + 4.0).astype(int)
            ri = np.floor(pb[:, 1] / sq_s + 4.0).astype(int)
            sq_idx = ri * 8 + fi  # matches chess.SQUARES ordering (a1=0 .. h8=63)
            # Inner 75% of each square avoids boundary bleed between adjacent pieces
            cx_sq = (fi - 3.5) * sq_s
            cy_sq = (ri - 3.5) * sq_s
            inner = (np.abs(pb[:, 0] - cx_sq) < 0.38 * sq_s) & (np.abs(pb[:, 1] - cy_sq) < 0.38 * sq_s)

            # Separate piece volume (12 mm .. king_height+8 mm above board) from empty floor (-8..+8 mm)
            is_piece = inner & (pb[:, 2] >= 0.012) & (pb[:, 2] <= self.piece_z_max)
            is_floor = inner & (pb[:, 2] >= -0.008) & (pb[:, 2] <= 0.008)

            for idx, p_cam in zip(sq_idx[is_piece], pc[is_piece]):
                piece_pts_by_sq[int(idx)].append(p_cam)
            for idx in sq_idx[is_floor]:
                floor_cnt[int(idx)] += 1

        # 2. Classify each square using 3D voxel counts + RGB color (lazy HSV fallback if < 0.31 m)
        hsv = None
        h_img, w_img = rgb.shape[:2]
        pts_base_3d = np.array([(*self.g.square_center_board(sq), 0.008) for sq in chess.SQUARES],
                               dtype=np.float64)
        uv_base, _ = cv2.projectPoints(pts_base_3d, rvec, tvec, self.K_rgb, self.D_rgb)
        uv_base = uv_base.reshape(64, 2)

        labels, confs = [], []
        for sq in chess.SQUARES:
            # Check square distance from camera to know if DaBai depth (> 0.30 m) covers it
            p_cam_sq = T_cb[:3, :3] @ pts_base_3d[sq] + T_cb[:3, 3]
            in_depth_range = (p_cam_sq[2] >= 0.31)

            if len(piece_pts_by_sq[sq]) >= self.min_piece_pts:
                # 3D piece physically detected in this square's voxel!
                lbl, conf = classify_piece_color(np.array(piece_pts_by_sq[sq]), rgb, self.K_rgb)
            elif floor_cnt[sq] >= self.min_floor_pts:
                # Depth camera clearly sees flat wood board surface -> empty!
                lbl, conf = ".", 0.95
            elif not in_depth_range:
                # Closer than 0.30 m DaBai depth cutoff -> lazy BGR->HSV only when actually needed
                if hsv is None:
                    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
                ui, vi = int(round(uv_base[sq][0])), int(round(uv_base[sq][1]))
                patch = hsv[max(0, vi - 3):min(h_img, vi + 4), max(0, ui - 3):min(w_img, ui + 4)]
                lbl, conf = classify_rgb_fallback(patch)
            else:
                # In depth range, but neither piece nor floor seen -> occluded by a nearer piece!
                lbl, conf = ".", 0.35

            labels.append(lbl)
            confs.append(conf)

        with self.lock:
            self.last_labels = labels
            self.last_confs = confs
            pub_labels = list(self.fused_labels) if self.fusion_active else labels
            pub_confs = list(self.fused_confs) if self.fusion_active else confs

        occ_str = "".join(pub_labels)
        self.occ_pub.publish(String(data=occ_str))
        self.conf_pub.publish(Float32MultiArray(data=pub_confs))
        self.fresh_pub.publish(Bool(data=(self.pose_is_fresh or self.fusion_active)))

        # 3. Publish flattened 2D top-down 8x8 debug image ONLY when a viewer subscribes (saves CPU!)
        if self.debug_pub.get_num_connections() > 0:
            topdown = warp_topdown_board(rgb, self.K_rgb, self.D_rgb, rvec, tvec, half_b, out_px=320)
            cell = 40
            for sq in chess.SQUARES:
                f, r = chess.square_file(sq), chess.square_rank(sq)
                cx_px = f * cell + cell // 2
                cy_px = (7 - r) * cell + cell // 2
                lbl, conf = pub_labels[sq], pub_confs[sq]
                color = (0, 220, 0) if conf >= 0.80 else ((0, 220, 255) if conf >= 0.55 else (0, 0, 255))
                cv2.rectangle(topdown, (f * cell, (7 - r) * cell),
                              ((f + 1) * cell - 1, (8 - r) * cell - 1), (90, 90, 90), 1)
                tag = lbl.upper() if lbl != "." else "."
                cv2.putText(topdown, tag, (cx_px - 7, cy_px + 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            self.debug_pub.publish(self.bridge.cv2_to_imgmsg(topdown, encoding="bgr8"))
        rospy.loginfo_throttle(4.0, "[chess_perception/board_classifier] Board occ: w=%d b=%d empty=%d | mean_conf=%.2f min_conf=%.2f fresh=%s",
                               occ_str.count("w"), occ_str.count("b"), occ_str.count("."),
                               float(np.mean(confs)), float(np.min(confs)), self.pose_is_fresh)


if __name__ == "__main__":
    rospy.init_node("board_classifier")
    BoardClassifier()
    rospy.spin()
