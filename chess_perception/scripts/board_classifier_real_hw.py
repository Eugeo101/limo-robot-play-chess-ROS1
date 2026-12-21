#!/usr/bin/env python3
"""Part C (Real Hardware): Real Orbbec DaBai 3D RGB-D Chessboard Classifier & Multi-View Fusion.

Separate real-hardware node (leaves Gazebo board_classifier.py 100% untouched).
Real-camera enhancements:
  1. Looks up real stereo extrinsic TF (rgb_frame <- depth_frame) when projecting 3D depth points
     onto RGB pixels — fixes the physical ~25 mm IR-to-RGB baseline on real Orbbec DaBai cameras
     even if depth_registration is OFF!
  2. Handles real Orbbec 16UC1 depth [mm -> m] and ignores IR dropout zeros cleanly.
  3. Configurable ~white_black_v_thresh (from board_real_hw.yaml) for real room lighting.
  4. Exposes identical /chess_perception/* topics & services so FlexBE runs unchanged.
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
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def depth_to_board_and_rgb_points(depth_img, K_d, T_board_depth, T_rgb_depth, stride=2):
    """Back-project real DaBai depth (16UC1 mm or 32FC1 m) -> (pts_board, pts_rgb_cam)."""
    d = depth_img[::stride, ::stride].astype(np.float64)
    if depth_img.dtype == np.uint16:
        d = d * 0.001  # real Orbbec DaBai 16UC1 is in millimeters -> meters

    h, w = d.shape
    uu, vv = np.meshgrid(np.arange(w) * stride, np.arange(h) * stride)
    valid = np.isfinite(d) & (d > 0.28) & (d < 2.2)
    z = d[valid]
    if z.size == 0:
        return np.empty((0, 3)), np.empty((0, 3))

    fx, fy = K_d[0, 0], K_d[1, 1]
    cx, cy = K_d[0, 2], K_d[1, 2]
    pts_depth = np.column_stack([(uu[valid] - cx) * z / fx, (vv[valid] - cy) * z / fy, z])
    pts_board = pts_depth @ T_board_depth[:3, :3].T + T_board_depth[:3, 3]
    # Transform depth 3D points into RGB optical frame using real DaBai stereo baseline TF
    pts_rgb = pts_depth @ T_rgb_depth[:3, :3].T + T_rgb_depth[:3, 3]
    return pts_board, pts_rgb


def classify_piece_color(pts_rgb_sq, rgb, K_rgb, v_thresh=115.0):
    """Determine white ('w') vs black ('b') from RGB pixels of a square's 3D piece points."""
    z_ok = pts_rgb_sq[:, 2] > 0.10
    pts = pts_rgb_sq[z_ok]
    if pts.size == 0:
        return "w", 0.50
    u = np.round(K_rgb[0, 0] * pts[:, 0] / pts[:, 2] + K_rgb[0, 2]).astype(int)
    v = np.round(K_rgb[1, 1] * pts[:, 1] / pts[:, 2] + K_rgb[1, 2]).astype(int)
    h, w = rgb.shape[:2]
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    if not np.any(ok):
        return "w", 0.50
    bgr = rgb[v[ok], u[ok]]
    val = float(np.median(np.max(bgr, axis=1)))
    return ("b", 0.95) if val < v_thresh else ("w", 0.95)


def classify_rgb_fallback(hsv_patch, v_thresh=115.0):
    if hsv_patch.size == 0:
        return ".", 0.20
    med_s = float(np.median(hsv_patch[:, :, 1]))
    med_v = float(np.median(hsv_patch[:, :, 2]))
    if med_v < max(55.0, v_thresh - 40.0):
        return "b", 0.70
    if med_s < 55.0 and med_v > min(200.0, v_thresh + 45.0):
        return "w", 0.70
    return ".", 0.65


def warp_topdown_board(rgb, K, D, rvec, tvec, half_board, out_px=320):
    corners_3d = np.array([
        [-half_board,  half_board, 0.0],
        [ half_board,  half_board, 0.0],
        [ half_board, -half_board, 0.0],
        [-half_board, -half_board, 0.0],
    ], dtype=np.float64)
    img_pts, _ = cv2.projectPoints(corners_3d, rvec, tvec, K, D)
    src = img_pts.reshape(4, 2).astype(np.float32)
    dst = np.array([[0, 0], [out_px - 1, 0], [out_px - 1, out_px - 1], [0, out_px - 1]], dtype=np.float32)
    return cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(src, dst), (out_px, out_px))


class BoardClassifierRealHW(object):

    def __init__(self):
        board_cfg = rospy.get_param("/chess_hw/board",
                                    rospy.get_param("/chess_sim/board", rospy.get_param("~board", {})))
        hw_cfg = rospy.get_param("/chess_hw/real_hw", {})
        self.g = BoardGeometry.from_dict(board_cfg)
        self.piece_z_max = max(0.050, self.g.king_height + 0.008)
        self.v_thresh = float(rospy.get_param("~white_black_v_thresh",
                                              hw_cfg.get("white_black_v_thresh", 115.0)))
        self.board_frame = rospy.get_param("~board_frame", "chessboard_detected")
        self.min_piece_pts = int(rospy.get_param("~min_piece_pts", 6))
        self.min_floor_pts = int(rospy.get_param("~min_floor_pts", 3))
        self.rgb_topic = rospy.get_param("~rgb_topic", "/camera/color/image_raw")
        self.rgb_info_topic = rospy.get_param("~rgb_info_topic", "/camera/color/camera_info")
        self.depth_topic = rospy.get_param("~depth_topic", "/camera/depth/image_raw")
        self.depth_info_topic = rospy.get_param("~depth_info_topic", "/camera/depth/camera_info")
        rate_hz = float(rospy.get_param("~rate_hz", 3.0))

        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.K_rgb = None
        self.D_rgb = None
        self.K_depth = None
        self.rgb_frame = "camera_color_optical_frame"
        self.depth_frame = "camera_depth_optical_frame"
        self.latest_rgb = None
        self.latest_depth = None
        self.frame_seq = 0
        self._last_proc_seq = -1

        self.T_odom_board = None
        self.last_fresh_stamp = 0.0
        self.last_marker_count = 0
        self.last_board_xyz = None
        self.pose_is_fresh = False
        self.last_labels = ["."] * 64
        self.last_confs = [0.0] * 64
        self.fused_labels = ["."] * 64
        self.fused_confs = [0.0] * 64
        self.fused_evidence = [{"w": 0.0, "b": 0.0, ".": 0.0} for _ in range(64)]
        self.fusion_active = False

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        self.occ_pub = rospy.Publisher("/chess_perception/occupancy", String, queue_size=1, latch=True)
        self.conf_pub = rospy.Publisher("/chess_perception/confidence", Float32MultiArray, queue_size=1, latch=True)
        self.fresh_pub = rospy.Publisher("/chess_perception/pose_fresh", Bool, queue_size=1, latch=True)
        self.debug_pub = rospy.Publisher("/chess_perception/grid_debug", Image, queue_size=1)

        rospy.Subscriber(self.rgb_info_topic, CameraInfo, self._on_rgb_info, queue_size=1)
        rospy.Subscriber(self.rgb_topic, Image, self._on_rgb, queue_size=1)
        rospy.Subscriber(self.depth_info_topic, CameraInfo, self._on_depth_info, queue_size=1)
        rospy.Subscriber(self.depth_topic, Image, self._on_depth, queue_size=1)
        rospy.Subscriber("/chess_perception/marker_count", Int32, self._on_marker_count, queue_size=1)
        rospy.Subscriber("/chess_perception/board_pose", PoseStamped, self._on_board_pose, queue_size=1)

        rospy.Service("/chess_perception/reset_fusion", Trigger, self._on_reset_fusion)
        rospy.Service("/chess_perception/fuse_view", Trigger, self._on_fuse_view)

        rospy.Timer(rospy.Duration(1.0 / rate_hz), self._tick)
        rospy.loginfo("[real_hw/board_classifier] Ready (sq=%.3f m, piece_z<=%.3f m, v_thresh=%.0f)",
                      self.g.square_size, self.piece_z_max, self.v_thresh)

    def _on_rgb_info(self, msg):
        if self.K_rgb is None and msg.K[0] > 0:
            self.K_rgb = np.array(msg.K, dtype=np.float64).reshape(3, 3)
            self.D_rgb = np.array(msg.D if len(msg.D) >= 4 else [0, 0, 0, 0, 0], dtype=np.float64)
            self.rgb_frame = msg.header.frame_id or self.rgb_frame

    def _on_depth_info(self, msg):
        if self.K_depth is None and msg.K[0] > 0:
            self.K_depth = np.array(msg.K, dtype=np.float64).reshape(3, 3)
            self.depth_frame = msg.header.frame_id or self.depth_frame

    def _on_rgb(self, msg):
        try:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            with self.lock:
                self.latest_rgb = img
                self.frame_seq += 1
        except Exception as exc:
            rospy.logwarn_throttle(5.0, "[real_hw/board_classifier] RGB decode error: %s", exc)

    def _on_depth(self, msg):
        try:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            with self.lock:
                self.latest_depth = img
                self.frame_seq += 1
        except Exception as exc:
            rospy.logwarn_throttle(5.0, "[real_hw/board_classifier] Depth decode error: %s", exc)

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
        now_s = rospy.Time.now().to_sec()
        self.pose_is_fresh = False
        try:
            T_cb, stamp_s = self._tf_to_mat(self.rgb_frame, self.board_frame)
            if (now_s - stamp_s) <= 5.0:
                self.pose_is_fresh = True
                self.last_fresh_stamp = stamp_s
                try:
                    self.T_odom_board, _ = self._tf_to_mat("odom", self.board_frame)
                except Exception:
                    pass
                return T_cb
        except Exception:
            pass
        if self.T_odom_board is None:
            return None
        try:
            T_cam_odom, _ = self._tf_to_mat(self.rgb_frame, "odom")
            return T_cam_odom @ self.T_odom_board
        except Exception:
            return None

    def _on_reset_fusion(self, _req):
        with self.lock:
            self.fused_labels = ["."] * 64
            self.fused_confs = [0.0] * 64
            self.fused_evidence = [{"w": 0.0, "b": 0.0, ".": 0.0} for _ in range(64)]
            self.fusion_active = False
        return TriggerResponse(True, "Multi-view evidence buffer cleared")

    def _on_fuse_view(self, _req):
        deadline = rospy.Time.now() + rospy.Duration(3.0)
        while not rospy.is_shutdown() and not self.pose_is_fresh and rospy.Time.now() < deadline:
            rospy.sleep(0.15)
        with self.lock:
            fresh = self.pose_is_fresh
            markers = self.last_marker_count
            updated = 0
            if fresh:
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
                        new_conf = min(0.98, posterior * (0.85 + 0.13 * min(1.0, ev[best_lbl] / 1.5)))
                        if best_lbl != self.fused_labels[i] or abs(new_conf - self.fused_confs[i]) > 0.01:
                            updated += 1
                        self.fused_labels[i] = best_lbl
                        self.fused_confs[i] = new_conf
                    elif self.fused_confs[i] == 0.0:
                        self.fused_labels[i] = "."
                        self.fused_confs[i] = 0.35
            has_data = any(c >= 0.5 for c in self.fused_confs)
            self.fusion_active = has_data
            occ = "".join(self.fused_labels if has_data else self.last_labels)
            confs = list(self.fused_confs if has_data else self.last_confs)

        self.occ_pub.publish(String(data=occ))
        self.conf_pub.publish(Float32MultiArray(data=confs))
        self.fresh_pub.publish(Bool(data=(fresh or has_data)))
        low_cnt = sum(1 for c in confs if c < 0.5)
        mean_c = float(np.mean(confs))
        b_txt = ("(%.2f,%.2f,%.2f)" % self.last_board_xyz) if self.last_board_xyz else "none"
        return TriggerResponse(True, "fresh=%s markers=%d board=%s updated=%d w=%d b=%d empty=%d low=%d mean=%.2f" % (
            fresh, markers, b_txt, updated, occ.count("w"), occ.count("b"), occ.count("."), low_cnt, mean_c))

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
            rospy.loginfo_throttle(5.0, "[real_hw/board_classifier] Waiting for TF %s -> %s ...",
                                   self.rgb_frame, self.board_frame)
            return

        rvec, _ = cv2.Rodrigues(T_cb[:3, :3])
        tvec = T_cb[:3, 3].reshape(3, 1)
        T_board_rgb = np.linalg.inv(T_cb)

        # Look up real stereo extrinsic T_rgb_depth (identity if depth_registration:=true)
        if self.depth_frame == self.rgb_frame:
            T_rgb_depth = np.eye(4)
        else:
            try:
                T_rgb_depth, _ = self._tf_to_mat(self.rgb_frame, self.depth_frame)
            except Exception:
                T_rgb_depth = np.eye(4)
        T_board_depth = T_board_rgb @ T_rgb_depth

        sq_s = self.g.square_size
        half_b = 4.0 * sq_s
        piece_pts_by_sq = [[] for _ in range(64)]
        floor_cnt = [0] * 64
        if depth is not None and self.K_depth is not None:
            pts_b, pts_rgb = depth_to_board_and_rgb_points(depth, self.K_depth, T_board_depth, T_rgb_depth, stride=2)
            in_b = ((pts_b[:, 0] > -half_b) & (pts_b[:, 0] < half_b) &
                    (pts_b[:, 1] > -half_b) & (pts_b[:, 1] < half_b))
            pb, pr = pts_b[in_b], pts_rgb[in_b]
            fi = np.floor(pb[:, 0] / sq_s + 4.0).astype(int)
            ri = np.floor(pb[:, 1] / sq_s + 4.0).astype(int)
            sq_idx = ri * 8 + fi
            cx_sq = (fi - 3.5) * sq_s
            cy_sq = (ri - 3.5) * sq_s
            inner = (np.abs(pb[:, 0] - cx_sq) < 0.38 * sq_s) & (np.abs(pb[:, 1] - cy_sq) < 0.38 * sq_s)
            is_piece = inner & (pb[:, 2] >= 0.012) & (pb[:, 2] <= self.piece_z_max)
            is_floor = inner & (pb[:, 2] >= -0.008) & (pb[:, 2] <= 0.008)
            for idx, p_cam in zip(sq_idx[is_piece], pr[is_piece]):
                piece_pts_by_sq[int(idx)].append(p_cam)
            for idx in sq_idx[is_floor]:
                floor_cnt[int(idx)] += 1

        hsv = None
        h_img, w_img = rgb.shape[:2]
        pts_base_3d = np.array([(*self.g.square_center_board(sq), 0.008) for sq in chess.SQUARES], dtype=np.float64)
        uv_base, _ = cv2.projectPoints(pts_base_3d, rvec, tvec, self.K_rgb, self.D_rgb)
        uv_base = uv_base.reshape(64, 2)

        labels, confs = [], []
        for sq in chess.SQUARES:
            p_cam_sq = T_cb[:3, :3] @ pts_base_3d[sq] + T_cb[:3, 3]
            in_depth_range = (p_cam_sq[2] >= 0.31)
            if len(piece_pts_by_sq[sq]) >= self.min_piece_pts:
                lbl, conf = classify_piece_color(np.array(piece_pts_by_sq[sq]), rgb, self.K_rgb, self.v_thresh)
            elif floor_cnt[sq] >= self.min_floor_pts:
                lbl, conf = ".", 0.95
            elif not in_depth_range:
                if hsv is None:
                    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
                ui, vi = int(round(uv_base[sq][0])), int(round(uv_base[sq][1]))
                patch = hsv[max(0, vi - 3):min(h_img, vi + 4), max(0, ui - 3):min(w_img, ui + 4)]
                lbl, conf = classify_rgb_fallback(patch, self.v_thresh)
            else:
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

        if self.debug_pub.get_num_connections() > 0:
            topdown = warp_topdown_board(rgb, self.K_rgb, self.D_rgb, rvec, tvec, half_b, out_px=320)
            cell = 40
            for sq in chess.SQUARES:
                f, r = chess.square_file(sq), chess.square_rank(sq)
                cx_px, cy_px = f * cell + cell // 2, (7 - r) * cell + cell // 2
                lbl, conf = pub_labels[sq], pub_confs[sq]
                color = (0, 220, 0) if conf >= 0.80 else ((0, 220, 255) if conf >= 0.55 else (0, 0, 255))
                cv2.rectangle(topdown, (f * cell, (7 - r) * cell),
                              ((f + 1) * cell - 1, (8 - r) * cell - 1), (90, 90, 90), 1)
                cv2.putText(topdown, lbl.upper() if lbl != "." else ".", (cx_px - 7, cy_px + 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            self.debug_pub.publish(self.bridge.cv2_to_imgmsg(topdown, encoding="bgr8"))


if __name__ == "__main__":
    rospy.init_node("board_classifier_real_hw")
    BoardClassifierRealHW()
    rospy.spin()
