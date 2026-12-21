#!/usr/bin/env python3
"""Step 4: ArUco Board Localization & 3D Pose Recovery (OpenCV solvePnP + TF).

Data flow:
  /camera/color/camera_info  -> intrinsics K (3x3) & distortion D
  /camera/color/image_raw    -> RGB image -> ArUco 4x4 corners (2D pixels)
  cv2.solvePnP               -> T_cam_board (board pose in camera optical frame)
  TF base_footprint->camera  -> T_base_cam  (extrinsics from URDF)
  T_base_board = T_base_cam @ T_cam_board

Publishes:
  - TF: camera_color_optical_frame -> chessboard_detected
  - /chess_perception/board_pose   (PoseStamped in base_footprint, meters)
  - /chess_perception/aruco_debug  (RGB image with markers + 3D board axes)
"""
from collections import deque
import math
import threading

import cv2
import numpy as np
import rospy
import tf2_ros
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, TransformStamped
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Int32, String

from robot_chess_sim.board_geometry import BoardGeometry


def rot_to_quat(R):
    """Convert 3x3 rotation matrix R -> unit quaternion (x, y, z, w)."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = 2.0 * math.sqrt(tr + 1.0)
        return ((R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s,
                (R[1, 0] - R[0, 1]) / s, 0.25 * s)
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        return (0.25 * s, (R[0, 1] + R[1, 0]) / s,
                (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s)
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        return ((R[0, 1] + R[1, 0]) / s, 0.25 * s,
                (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s)
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        return ((R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s,
                0.25 * s, (R[1, 0] - R[0, 1]) / s)


def quat_to_mat(q):
    """Convert geometry_msgs/Quaternion -> 3x3 rotation matrix."""
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


class BoardLocalizer(object):

    def __init__(self):
        # Load board geometry & ArUco marker size (meters) from board_sim.yaml params
        board_cfg = rospy.get_param("/chess_sim/board", rospy.get_param("~board", {}))
        aruco_cfg = rospy.get_param("/chess_sim/aruco", rospy.get_param("~aruco", {}))
        self.g = BoardGeometry.from_dict(board_cfg)
        self.marker_size = float(aruco_cfg.get("marker_size", 0.048))  # 48 mm outer square
        self.markers_3d = self.g.aruco_markers_board()  # {id: (bx, by)} in board frame [m]

        self.board_frame = rospy.get_param("~board_frame", "chessboard_detected")
        self.base_frame = rospy.get_param("~base_frame", "base_footprint")
        win = int(rospy.get_param("~pose_average_window", 5))  # frames to smooth PnP jitter
        rate_hz = float(rospy.get_param("~rate_hz", 3.0))

        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.K = None        # 3x3 camera intrinsic matrix [fx, 0, cx; 0, fy, cy; 0, 0, 1]
        self.D = None        # distortion coefficients [k1, k2, p1, p2, k3]
        self.cam_frame = "camera_color_optical_frame"
        self.latest_rgb = None
        self.rgb_seq = 0
        self._last_proc_seq = -1
        # Stores recent gravity-leveled board poses in base_footprint: (tx, ty, tz, cos_yaw, sin_yaw)
        self.pose_hist = deque(maxlen=win)

        # OpenCV ArUco 4x4 dictionary (matches IDs 0..3 generated in chess_board.world)
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.aruco_params = cv2.aruco.DetectorParameters_create()
        # Tune for shallow grazing-angle tabletop viewing from stock 0-deg front DaBai camera
        self.aruco_params.minMarkerPerimeterRate = 0.012
        self.aruco_params.adaptiveThreshWinSizeMin = 7  # skip noisy 3x3 kernel on ~35 px stretched markers
        self.aruco_params.adaptiveThreshWinSizeMax = 15
        self.aruco_params.adaptiveThreshWinSizeStep = 4
        self.aruco_params.polygonalApproxAccuracyRate = 0.05
        self.aruco_params.minCornerDistanceRate = 0.02
        self.aruco_params.perspectiveRemovePixelPerCell = 8
        self.aruco_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster()

        self.pose_pub = rospy.Publisher("/chess_perception/board_pose", PoseStamped, queue_size=1)
        self.count_pub = rospy.Publisher("/chess_perception/marker_count", Int32, queue_size=1, latch=True)
        self.side_pub = rospy.Publisher("/chess_perception/detected_side", String, queue_size=1, latch=True)
        self.debug_pub = rospy.Publisher("/chess_perception/aruco_debug", Image, queue_size=1)
        self.best_n_markers = 0       # tracks highest marker count seen at current robot pose
        self.last_detect_time = 0.0   # resets best_n_markers if robot moves to a new viewpoint
        self.detected_side = None     # auto-detected from front ArUco IDs ([0,1]=white, [2,3]=black)

        rospy.Subscriber("/camera/color/camera_info", CameraInfo, self._on_info, queue_size=1)
        rospy.Subscriber("/camera/color/image_raw", Image, self._on_rgb, queue_size=1)
        rospy.Timer(rospy.Duration(1.0 / rate_hz), self._tick)
        rospy.loginfo("Step 4 BoardLocalizer ready (marker_size=%.3f m, markers=%s)",
                      self.marker_size, list(self.markers_3d.keys()))

    def _on_info(self, msg):
        """Latch camera intrinsics (K, D) once from /camera/color/camera_info."""
        if self.K is None and msg.K[0] > 0:
            self.K = np.array(msg.K, dtype=np.float64).reshape(3, 3)
            self.D = np.array(msg.D if len(msg.D) >= 4 else [0, 0, 0, 0, 0], dtype=np.float64)
            self.cam_frame = msg.header.frame_id or self.cam_frame
            rospy.loginfo("Loaded camera intrinsics (fx=%.1f, fy=%.1f, frame=%s)",
                          self.K[0, 0], self.K[1, 1], self.cam_frame)

    def _on_rgb(self, msg):
        """Store latest BGR image (640x480) from DaBai RGB stream."""
        try:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            with self.lock:
                self.latest_rgb = img
                self.rgb_seq += 1
        except Exception as exc:
            rospy.logwarn_throttle(5.0, "Image decode error: %s", exc)

    def _detect_board_markers(self, gray):
        """Detect known board ArUco IDs (0..3), with a fast lower-ROI 3.5x vertical stretch
        to undo shallow-angle perspective foreshortening (~9 px tall -> ~32 px square!)."""
        def _valid_count(ids_arr):
            if ids_arr is None:
                return 0
            return sum(1 for a in ids_arr if int(a[0]) in self.markers_3d)

        # Fast path: tabletop & markers always lie in the lower half of the 640x480 image (v >= 200)
        y0 = 200
        fy_scale = 3.5
        roi = gray[y0:, :]
        roi_up = cv2.resize(roi, None, fx=1.0, fy=fy_scale, interpolation=cv2.INTER_LINEAR)
        c_up, ids_up, _ = cv2.aruco.detectMarkers(roi_up, self.aruco_dict, parameters=self.aruco_params)
        if _valid_count(ids_up) > 0:
            rescaled = []
            for c in c_up:
                c2 = c.copy()
                c2[:, :, 1] = c2[:, :, 1] / fy_scale + y0
                rescaled.append(c2)
            return rescaled, ids_up

        # Fallback: full-frame raw detection (in case robot/camera is tilted or very close)
        corners, ids, _ = cv2.aruco.detectMarkers(gray, self.aruco_dict, parameters=self.aruco_params)
        return corners, ids

    def _tick(self, _event=None):
        with self.lock:
            if self.latest_rgb is None or self.rgb_seq == self._last_proc_seq:
                return
            rgb = self.latest_rgb.copy()
            self._last_proc_seq = self.rgb_seq
        if self.K is None:
            return

        pub_debug = self.debug_pub.get_num_connections() > 0
        now = rospy.Time.now()
        now_s = now.to_sec()

        # 1. Detect ArUco markers (raw + 2.5x vertical stretch for shallow tabletop angles)
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        corners, ids = self._detect_board_markers(gray)
        debug = rgb.copy() if pub_debug else None

        if ids is None:
            self.count_pub.publish(Int32(data=0))
            if (now_s - self.last_detect_time) > 1.5:
                self.pose_hist.clear()
                self.best_n_markers = 0
            if pub_debug:
                cv2.putText(debug, "No ArUco markers visible",
                            (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 255), 2)
                self.debug_pub.publish(self.bridge.cv2_to_imgmsg(debug, encoding="bgr8"))
            return

        if pub_debug:
            cv2.aruco.drawDetectedMarkers(debug, corners, ids)

        # 2. Build 3D-to-2D correspondences (4 corners per detected board marker)
        half_m = self.marker_size / 2.0
        obj_pts, img_pts, seen_ids = [], [], []
        for c, mid_arr in zip(corners, ids):
            mid = int(mid_arr[0])
            if mid not in self.markers_3d:
                continue
            seen_ids.append(mid)
            cx, cy = self.markers_3d[mid]
            # Order matches OpenCV ArUco corner order: TL, TR, BR, BL on board plane (z=0)
            for pt3, pt2 in zip([
                (cx - half_m, cy + half_m, 0.0),
                (cx + half_m, cy + half_m, 0.0),
                (cx + half_m, cy - half_m, 0.0),
                (cx - half_m, cy - half_m, 0.0),
            ], c[0]):
                obj_pts.append(pt3)
                img_pts.append(pt2)

        if len(obj_pts) < 4:  # solvePnP requires at least 4 point pairs (1 full marker)
            self.count_pub.publish(Int32(data=0))
            if pub_debug:
                self.debug_pub.publish(self.bridge.cv2_to_imgmsg(debug, encoding="bgr8"))
            return

        # 3. Lookup fixed extrinsics T_base_cam FIRST so we can reject planar PnP flips
        try:
            tf_bc = self.tf_buffer.lookup_transform(
                self.base_frame, self.cam_frame, rospy.Time(0), rospy.Duration(0.2))
            T_bc = np.eye(4)
            T_bc[:3, :3] = quat_to_mat(tf_bc.transform.rotation)
            T_bc[:3, 3] = [tf_bc.transform.translation.x,
                           tf_bc.transform.translation.y,
                           tf_bc.transform.translation.z]
        except Exception as exc:
            rospy.logwarn_throttle(3.0, "TF lookup %s -> %s failed: %s",
                                   self.base_frame, self.cam_frame, exc)
            return

        # 4. Solve planar Perspective-n-Point (IPPE returns both mirror solutions; pick upright one)
        #    OpenCV 4.2.0 requires a pre-allocated float64 reprojectionError array
        obj_arr = np.array(obj_pts, dtype=np.float64)
        img_arr = np.array(img_pts, dtype=np.float64)
        reproj_buf = np.zeros((2, 1), dtype=np.float64)
        try:
            _, rvecs, tvecs, reproj = cv2.solvePnPGeneric(
                obj_arr, img_arr, self.K, self.D,
                flags=cv2.SOLVEPNP_IPPE, reprojectionError=reproj_buf)
        except cv2.error as exc:
            rospy.logwarn_throttle(3.0, "[chess_perception/board_localizer] solvePnP skipped degenerate frame: %s", exc)
            return

        rvec, tvec, best_err = None, None, 1e9
        for rv, tv, err_arr in zip(rvecs, tvecs, reproj):
            R_cand, _ = cv2.Rodrigues(rv)
            T_cand = np.eye(4)
            T_cand[:3, :3] = R_cand
            T_cand[:3, 3] = tv.flatten()
            T_bb_cand = T_bc @ T_cand
            # Chessboard is flat horizontal -> reject mirror-flipped IPPE (z_up < 0.70)
            z_up = float(T_bb_cand[2, 2])
            bz = float(T_bb_cand[2, 3])
            err_val = float(err_arr[0])
            if z_up > 0.70 and -0.05 < bz < 0.28 and err_val < best_err:
                rvec, tvec, best_err = rv, tv, err_val

        if rvec is None:
            self.count_pub.publish(Int32(data=0))
            if pub_debug:
                cv2.putText(debug, "Rejected flipped PnP pose (waiting for clean view)",
                            (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 165, 255), 2)
                self.debug_pub.publish(self.bridge.cv2_to_imgmsg(debug, encoding="bgr8"))
            return

        # Refine the upright IPPE solution with iterative Levenberg-Marquardt
        ok_ref, rvec_ref, tvec_ref = cv2.solvePnP(
            obj_arr, img_arr, self.K, self.D, rvec.copy(), tvec.copy(),
            useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        if ok_ref:
            R_ref, _ = cv2.Rodrigues(rvec_ref)
            if (T_bc[:3, :3] @ R_ref)[2, 2] > 0.70:
                rvec, tvec = rvec_ref, tvec_ref

        # Gravity-level the board plane in base_footprint (board is flat horizontal: roll=0, pitch=0).
        # Eliminates shallow grazing-angle pitch noise that would otherwise tilt far ranks by +-4 cm!
        R_cb_raw, _ = cv2.Rodrigues(rvec)
        T_cb_raw = np.eye(4)
        T_cb_raw[:3, :3] = R_cb_raw
        T_cb_raw[:3, 3] = tvec.flatten()
        T_bb_raw = T_bc @ T_cb_raw
        yaw_b = math.atan2(float(T_bb_raw[1, 0]), float(T_bb_raw[0, 0]))
        bx_b, by_b, bz_b = float(T_bb_raw[0, 3]), float(T_bb_raw[1, 3]), float(T_bb_raw[2, 3])
        if len(seen_ids) == 1:
            # Clamp single-marker grazing height noise within +-1.5 cm of known tabletop board_z
            bz_b = max(self.g.board_z - 0.015, min(self.g.board_z + 0.015, bz_b))

        # Clear smoothing buffer if robot moved > 4 cm or markers dropped out > 1.5 s
        n_markers = len(seen_ids)
        if (now_s - self.last_detect_time) > 1.5 or (
                self.pose_hist and math.hypot(bx_b - self.pose_hist[-1][0], by_b - self.pose_hist[-1][1]) > 0.04):
            self.pose_hist.clear()
            self.best_n_markers = 0
        self.last_detect_time = now_s

        # Prefer higher ArUco marker counts at the same stationary viewpoint
        if n_markers > self.best_n_markers:
            self.pose_hist.clear()
            self.best_n_markers = n_markers

        if n_markers >= self.best_n_markers:
            self.pose_hist.append((bx_b, by_b, bz_b, math.cos(yaw_b), math.sin(yaw_b)))

        # Outlier-resistant median translation + wrap-safe circular-mean yaw in base_footprint!
        hist_arr = np.asarray(self.pose_hist, dtype=np.float64)
        med_xyz = np.median(hist_arr[:, :3], axis=0)
        avg_yaw = math.atan2(float(np.mean(hist_arr[:, 4])), float(np.mean(hist_arr[:, 3])))
        c_y, s_y = math.cos(avg_yaw), math.sin(avg_yaw)
        T_bb = np.eye(4)
        T_bb[:3, :3] = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]])
        T_bb[:3, 3] = med_xyz

        # Convert smoothed leveled board pose back to camera optical frame for TF & debug axes
        T_cb = np.linalg.inv(T_bc) @ T_bb
        R_cb = T_cb[:3, :3]
        avg_rvec, _ = cv2.Rodrigues(R_cb)
        avg_tvec = T_cb[:3, 3].reshape(3, 1)
        self.count_pub.publish(Int32(data=n_markers))

        # 5. Broadcast TF: camera_color_optical_frame -> chessboard_detected
        qx, qy, qz, qw = rot_to_quat(R_cb)
        tf_msg = TransformStamped()
        tf_msg.header.stamp = now
        tf_msg.header.frame_id = self.cam_frame
        tf_msg.child_frame_id = self.board_frame
        tf_msg.transform.translation.x = float(avg_tvec[0])
        tf_msg.transform.translation.y = float(avg_tvec[1])
        tf_msg.transform.translation.z = float(avg_tvec[2])
        tf_msg.transform.rotation.x = qx
        tf_msg.transform.rotation.y = qy
        tf_msg.transform.rotation.z = qz
        tf_msg.transform.rotation.w = qw
        self.tf_broadcaster.sendTransform(tf_msg)

        # 6. Publish T_base_board on /chess_perception/board_pose
        bq = rot_to_quat(T_bb[:3, :3])
        ps = PoseStamped()
        ps.header.stamp = now
        ps.header.frame_id = self.base_frame
        ps.pose.position.x = float(T_bb[0, 3])
        ps.pose.position.y = float(T_bb[1, 3])
        ps.pose.position.z = float(T_bb[2, 3])
        ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = bq
        self.pose_pub.publish(ps)

        # 7. Auto-detect robot play side from front ArUco markers + 3D board yaw:
        #    - Front markers {0, 1} & yaw ~ -90 deg -> Robot faces White side -> Robot plays WHITE (moves 1st)
        #    - Front markers {2, 3} & yaw ~ +90 deg -> Table rotated 180 deg  -> Robot plays BLACK (waits for Human)
        #    Ignored during side scans (observe_left/right where yaw ~ 0 or +-180 deg) so side never flips!
        new_side = None
        if any(m in (0, 1) for m in seen_ids) and abs(avg_yaw + math.pi / 2.0) < 0.45:
            new_side = "white"
        elif any(m in (2, 3) for m in seen_ids) and abs(avg_yaw - math.pi / 2.0) < 0.45:
            new_side = "black"
        if new_side is not None:
            if new_side != self.detected_side:
                self.detected_side = new_side
                rospy.loginfo(
                    "[chess_perception/board_localizer] Detected front ArUco IDs %s (yaw=%.1f deg) "
                    "-> Robot plays %s (%s moves first!)",
                    sorted(seen_ids), math.degrees(avg_yaw), new_side.upper(),
                    "ROBOT" if new_side == "white" else "HUMAN")
            self.side_pub.publish(String(data=new_side))

        side_tag = self.detected_side.upper() if self.detected_side else "?"
        txt = "[chess_perception/board_localizer] IDs %s (%d markers, side=%s) | board in base: x=%.3f y=%.3f z=%.3f m" % (
            sorted(seen_ids), n_markers, side_tag, T_bb[0, 3], T_bb[1, 3], T_bb[2, 3])
        rospy.loginfo_throttle(3.0, "%s", txt)

        if pub_debug:
            cv2.aruco.drawAxis(debug, self.K, self.D, avg_rvec, avg_tvec, 0.08)
            cv2.putText(debug, "IDs %s | Robot=%s | x=%.3f y=%.3f z=%.3f" % (
                sorted(seen_ids), side_tag, T_bb[0, 3], T_bb[1, 3], T_bb[2, 3]),
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 0), 2)
            self.debug_pub.publish(self.bridge.cv2_to_imgmsg(debug, encoding="bgr8"))


if __name__ == "__main__":
    rospy.init_node("board_localizer")
    BoardLocalizer()
    rospy.spin()
