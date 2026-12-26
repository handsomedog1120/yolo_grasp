#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
grasp_angle_node.py
-------------------
Runs GraspNet on the live depth stream, keeps only grasps that fall inside a
YOLO detection box, computes the gripper grasp angle, and overlays the result
on the color image.

This node runs in the centernet_4060 conda env (torch 2.0 + graspnetAPI),
while yolo_detect_node.py runs in yolov8-gpu. They are bridged by the JSON
detection topic /yolo_grasp/detections.

稳定性处理（GraspNet 单帧结果本身会抖动）：
    1. 点云用确定性体素网格采样，消除逐帧随机采样带来的候选跳变。
    2. 每个检测框维护一条跨帧 track，抓取位姿做 EMA 平滑；新位姿必须连续
       N 帧自洽才允许替换当前显示，否则沿用上一帧结果。
    3. 深度坏帧（工作区有效点过少）直接跳过推理，保留上次结果。
    4. 角度改用 3D 方向角（yaw/pitch），图像面内角仅在几何不退化时绘制；
       显示线程按彩色帧率重绘缓存结果，推理仍在后台线程按固定频率运行。

Display:
    * ROS image topic  /yolo_grasp/result_image  (rosrun image_view image_view)
    * HTTP MJPEG stream http://127.0.0.1:8900  (works without a desktop GUI)

Run:
    /home/zf/anaconda3/envs/centernet_4060/bin/python grasp_angle_node.py
"""

import argparse
import json
import math
import os
import sys
import threading
import time
import traceback
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import rospy
import torch
from geometry_msgs.msg import Pose, PoseArray
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(ROOT_DIR, "models"))
sys.path.append(os.path.join(ROOT_DIR, "utils"))

from collision_detector import ModelFreeCollisionDetector  # noqa: E402
from data_utils import CameraInfo as GraspCameraInfo  # noqa: E402
from data_utils import create_point_cloud_from_depth_image  # noqa: E402
from graspnet import GraspNet, pred_decode  # noqa: E402
from graspnetAPI import GraspGroup  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

# Global latest JPEG frame for the HTTP stream
_stream = {"jpeg": b"", "lock": threading.Lock()}


def parse_args():
    parser = argparse.ArgumentParser(description="YOLO-guided GraspNet grasp angle display")
    parser.add_argument("--checkpoint-path", default=os.path.join(ROOT_DIR, "checkpoints", "checkpoint-rs.tar"))
    parser.add_argument("--color-topic", default="/camera/color/image_raw")
    parser.add_argument("--depth-topic", default="/camera/depth/image_raw")
    parser.add_argument("--camera-info-topic", default="/camera/depth/camera_info")
    parser.add_argument("--color-camera-info-topic", default="/camera/color/camera_info",
                        help="Color intrinsics used to project grasps onto the RGB image")
    parser.add_argument("--detections-topic", default="/yolo_grasp/detections")
    parser.add_argument("--result-topic", default="/yolo_grasp/result_image")
    parser.add_argument("--poses-topic", default="/yolo_grasp/grasp_poses")
    parser.add_argument("--num-point", type=int, default=20000)
    parser.add_argument("--num-view", type=int, default=300)
    parser.add_argument("--collision-thresh", type=float, default=0.01)
    parser.add_argument("--voxel-size", type=float, default=0.01)
    parser.add_argument("--depth-scale", type=float, default=0.001)
    parser.add_argument("--min-depth", type=float, default=0.2)
    parser.add_argument("--max-depth", type=float, default=1.5)
    parser.add_argument("--max-grasps", type=int, default=20)
    parser.add_argument("--infer-hz", type=float, default=4.0)
    # Class ids that are graspable. blood(0) is excluded by default.
    parser.add_argument("--grasp-classes", default="1,2",
                        help="Comma separated YOLO class ids to grasp, e.g. 1,2")
    parser.add_argument("--box-pad", type=float, default=0.10,
                        help="Expand detection box by this fraction when matching grasps")
    parser.add_argument("--stream-port", type=int, default=8900,
                        help="HTTP MJPEG port, 0 disables the stream")
    parser.add_argument("--no-display", action="store_true")
    # 稳定性参数
    parser.add_argument("--sample-voxel", type=float, default=0.008,
                        help="体素边长（米），用于确定性点云采样")
    parser.add_argument("--min-points", type=int, default=2000,
                        help="工作区有效点少于此值视为深度坏帧，跳过推理")
    parser.add_argument("--hold-time", type=float, default=1.0,
                        help="目标丢失后保留上一帧抓取结果的时长（秒）")
    parser.add_argument("--smooth-alpha", type=float, default=0.6,
                        help="位姿 EMA 的历史权重，越大越稳但跟随越慢")
    parser.add_argument("--switch-frames", type=int, default=3,
                        help="新抓取需连续自洽多少帧才替换当前显示")
    parser.add_argument("--switch-rot-deg", type=float, default=25.0,
                        help="判定为同一抓取的旋转阈值（度）")
    parser.add_argument("--switch-pos-m", type=float, default=0.03,
                        help="判定为同一抓取的平移阈值（米）")
    parser.add_argument("--backend", choices=("obb", "graspnet"), default="obb",
                        help="obb: 检测框 + 深度最小外接矩形直接估角（默认，稳定）；graspnet: 6D 抓取网络")
    parser.add_argument("--obb-min-points", type=int, default=40,
                        help="OBB 后端单个目标所需的最少有效深度点")
    parser.add_argument("--obb-aspect-min", type=float, default=1.15,
                        help="长短轴比低于此值视为方向简并(方/圆形), 锁定上帧角度不更新")
    parser.add_argument("--obb-angle-beta", type=float, default=0.3,
                        help="OBB 角度 EMA 新值权重(0~1), 越小越稳但跟随越慢")
    parser.add_argument("--no-j6", action="store_true",
                        help="不显示 J6 建议角（默认显示，桌面上只需转 J6 对齐开口方向）")
    parser.add_argument("--j6-sign", type=int, default=-1, choices=(-1, 1),
                        help="J6 正方向与图像角度正方向的关系，标定一次：J6 加 0.2rad 看 theta 变化方向")
    parser.add_argument("--j6-ref-deg", type=float, default=0.0,
                        help="夹爪开口与物体对齐时的 J6 角度（度），作为标定参考点")
    parser.add_argument("--j6-theta-ref-deg", type=float, default=0.0,
                        help="上述对齐时刻画面上的 theta（度）")
    return parser.parse_args(rospy.myargv()[1:])


# ---------------------------------------------------------------------------
# ROS <-> numpy helpers (no cv_bridge needed)
# ---------------------------------------------------------------------------
def image_msg_to_bgr(msg):
    height, width = int(msg.height), int(msg.width)
    data = np.frombuffer(msg.data, dtype=np.uint8)
    encoding = (msg.encoding or "").lower()
    if encoding in ("rgb8",):
        return cv2.cvtColor(data.reshape(height, width, 3), cv2.COLOR_RGB2BGR)
    if encoding in ("bgr8",):
        return data.reshape(height, width, 3).copy()
    if encoding in ("mono8", "8uc1"):
        return cv2.cvtColor(data.reshape(height, width), cv2.COLOR_GRAY2BGR)
    channels = int(msg.step) // width if width else 0
    if channels == 1:
        return cv2.cvtColor(data.reshape(height, width), cv2.COLOR_GRAY2BGR)
    if channels == 3:
        arr = data.reshape(height, width, 3)
        return arr if encoding.startswith("bgr") else cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    raise ValueError("unsupported image encoding: %s" % msg.encoding)


def bgr_to_image_msg(bgr, header=None):
    bgr = np.ascontiguousarray(bgr, dtype=np.uint8)
    height, width = bgr.shape[:2]
    channels = 1 if bgr.ndim == 2 else bgr.shape[2]
    msg = Image()
    msg.height = height
    msg.width = width
    msg.encoding = "mono8" if channels == 1 else "bgr8"
    msg.is_bigendian = 0
    msg.step = width * channels
    msg.data = bgr.tobytes()
    if header is not None:
        msg.header = header
    return msg


def decode_depth(msg, scale):
    if msg.encoding in ("16UC1", "mono16"):
        dtype = np.dtype(">u2" if msg.is_bigendian else "<u2")
        rows = np.frombuffer(msg.data, dtype=dtype).reshape(msg.height, msg.step // 2)
        return rows[:, :msg.width].astype(np.float32) * scale
    if msg.encoding in ("32FC1",):
        dtype = np.dtype(">f4" if msg.is_bigendian else "<f4")
        rows = np.frombuffer(msg.data, dtype=dtype).reshape(msg.height, msg.step // 4)
        return rows[:, :msg.width].astype(np.float32)
    raise ValueError("unsupported depth encoding: %s" % msg.encoding)


# ---------------------------------------------------------------------------
# 单个目标跨帧保持的抓取参考
# ---------------------------------------------------------------------------
class GraspTrack(object):
    """一条 track 对应一个 YOLO 检测目标，保存平滑后的抓取位姿。"""

    def __init__(self, cls_id, box, rotation, translation, width, score, now):
        self.cls_id = cls_id
        self.box = [float(v) for v in box]
        self.rotation = rotation
        self.translation = translation
        self.width = width
        self.score = score
        self.last_seen = now
        # 待确认的新抓取：连续多帧自洽后才替换当前显示，避免角度来回跳
        self.pending = None
        self.pending_count = 0

    def snapshot(self):
        return {
            "cls": self.cls_id,
            "rotation": self.rotation.copy(),
            "translation": self.translation.copy(),
            "width": self.width,
            "score": self.score,
        }


# ---------------------------------------------------------------------------
# HTTP MJPEG stream (for headless conda OpenCV)
# ---------------------------------------------------------------------------
class StreamHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            html = (
                "<!DOCTYPE html><html><head><meta charset='utf-8'>"
                "<title>YOLO + GraspNet angle</title>"
                "<style>body{margin:0;background:#111;color:#eee;font-family:sans-serif;"
                "text-align:center}img{max-width:100vw;max-height:88vh}"
                "h3{font-weight:500;margin:8px;font-size:16px}"
                "a{color:#7cf;font-size:13px}</style></head>"
                "<body><h3>YOLO detections + GraspNet grasp angle</h3>"
                "<img id='view' src='/snapshot.jpg'>"
                "<p><a href='/stream'>open MJPEG stream (alternative)</a></p>"
                "<script>"
                "var img=document.getElementById('view');"
                "setInterval(function(){img.src='/snapshot.jpg?t='+Date.now();},300);"
                "</script></body></html>"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        if self.path == "/snapshot.jpg":
            with _stream["lock"]:
                jpeg = _stream["jpeg"]
            if not jpeg:
                self.send_error(503, "waiting for first frame")
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpeg)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(jpeg)
            return
        if self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                last_jpeg = None
                while True:
                    with _stream["lock"]:
                        jpeg = _stream["jpeg"]
                    # Only push when there is a genuinely new frame, and cap the rate.
                    if jpeg and jpeg is not last_jpeg:
                        self.wfile.write(b"--FRAME\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(("Content-Length: %d\r\n\r\n" % len(jpeg)).encode())
                        self.wfile.write(jpeg)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                        last_jpeg = jpeg
                    time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        self.send_error(404)


class GraspAngleNode(object):
    def __init__(self, args):
        self.args = args
        self.color_msg = None
        self.depth_msg = None
        self.info_msg = None
        self.color_info_msg = None
        self.detections = []
        self.det_size = (0, 0)
        self.det_stamp = 0.0
        self.infer_times = deque(maxlen=20)
        self.grasp_classes = set()
        for token in args.grasp_classes.split(","):
            token = token.strip()
            if token:
                try:
                    self.grasp_classes.add(int(token))
                except ValueError:
                    rospy.logwarn("invalid class id in --grasp-classes: %s", token)
        rospy.loginfo("Graspable YOLO class ids: %s", sorted(self.grasp_classes))

        self.alpha = float(np.clip(args.smooth_alpha, 0.0, 0.95))
        self.backend = args.backend
        self.tracks = []
        self.track_lock = threading.Lock()
        # ★ OBB 角度状态: 按"同类+检测框中心最近邻"关联上帧, 做 mod-180 EMA + 简并锁定
        self._obb_tracks = []   # [{cls, cx, cy, theta, stamp}]
        self.color_bgr = None
        self.last_elapsed = 0.0
        self.last_stream_time = 0.0
        self._stop = threading.Event()

        self.net = None
        if args.backend == "graspnet":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable; real-time GraspNet requires a CUDA GPU")
            self.device = torch.device("cuda:0")
            self.net = GraspNet(
                input_feature_dim=0,
                num_view=args.num_view,
                num_angle=12,
                num_depth=4,
                cylinder_radius=0.05,
                hmin=-0.02,
                hmax_list=[0.01, 0.02, 0.03, 0.04],
                is_training=False,
            ).to(self.device)
            checkpoint = torch.load(args.checkpoint_path, map_location="cpu")
            self.net.load_state_dict(checkpoint["model_state_dict"])
            self.net.eval()
            rospy.loginfo("Loaded GraspNet checkpoint %s (epoch %s)",
                          args.checkpoint_path, checkpoint.get("epoch"))
        else:
            rospy.loginfo("Backend=obb: 使用检测框 + 深度最小外接矩形估计夹取角度，不加载 GraspNet")

        self.pose_pub = rospy.Publisher(args.poses_topic, PoseArray, queue_size=1)
        self.image_pub = rospy.Publisher(args.result_topic, Image, queue_size=1)
        rospy.Subscriber(args.color_topic, Image, self.on_color, queue_size=1, buff_size=2 ** 24)
        rospy.Subscriber(args.depth_topic, Image, self.on_depth, queue_size=1, buff_size=2 ** 24)
        rospy.Subscriber(args.camera_info_topic, CameraInfo, self.on_info, queue_size=1)
        rospy.Subscriber(args.color_camera_info_topic, CameraInfo, self.on_color_info,
                         queue_size=1)
        rospy.Subscriber(args.detections_topic, String, self.on_detections, queue_size=1)

        self.display = not args.no_display
        if self.display:
            try:
                cv2.namedWindow("YOLO + GraspNet angle", cv2.WINDOW_NORMAL)
            except cv2.error:
                self.display = False
                rospy.logwarn("OpenCV GUI unavailable; use the ROS image topic or HTTP stream")

        if args.stream_port > 0:
            server = ThreadingHTTPServer(("0.0.0.0", args.stream_port), StreamHandler)
            server.daemon_threads = True
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            rospy.loginfo("HTTP stream: http://127.0.0.1:%d", args.stream_port)

        # 推理放到后台线程：画面显示不再被 80~120ms 的推理阻塞
        self.infer_thread = threading.Thread(target=self._infer_loop, daemon=True)
        self.infer_thread.start()

    # ---------------- callbacks ----------------
    def on_color(self, msg):
        self.color_msg = msg

    def on_depth(self, msg):
        self.depth_msg = msg

    def on_info(self, msg):
        self.info_msg = msg

    def on_color_info(self, msg):
        self.color_info_msg = msg

    def on_detections(self, msg):
        try:
            payload = json.loads(msg.data)
            self.detections = payload.get("detections", [])
            self.det_stamp = float(payload.get("stamp", 0.0))
            width = int(payload.get("width", 0))
            height = int(payload.get("height", 0))
            if width > 0 and height > 0:
                self.det_size = (width, height)
        except Exception as exc:
            rospy.logwarn_throttle(2.0, "bad detection JSON: %s", exc)

    # ---------------- inference ----------------
    @staticmethod
    def raw_intrinsics(info):
        """Use K as published: the driver already matches K to its own image size."""
        return info.K[0], info.K[4], info.K[2], info.K[5]

    def sample_points(self, points):
        """确定性体素采样：同一场景每帧取到同一批点，消除输入抖动。"""
        num_point = self.args.num_point
        voxel = max(float(self.args.sample_voxel), 0.001)
        quant = np.floor(points / voxel).astype(np.int64) + 2048
        key = (quant[:, 0] << 42) ^ (quant[:, 1] << 21) ^ quant[:, 2]
        _, first = np.unique(key, return_index=True)
        sampled = points[np.sort(first)]
        if len(sampled) >= num_point:
            step = len(sampled) / float(num_point)
            idx = np.clip((np.arange(num_point) * step).astype(np.int64),
                          0, len(sampled) - 1)
            sampled = sampled[idx]
        elif len(sampled) > 0:
            reps = int(np.ceil(num_point / float(len(sampled))))
            sampled = np.tile(sampled, (reps, 1))[:num_point]
        return np.ascontiguousarray(sampled, dtype=np.float32)

    def predict(self, depth):
        """返回 GraspGroup；返回 None 表示深度坏帧/点太少，应跳过本次推理。"""
        height, width = depth.shape
        fx, fy, cx, cy = self.raw_intrinsics(self.info_msg)
        camera = GraspCameraInfo(width, height, fx, fy, cx, cy, 1.0)
        cloud = create_point_cloud_from_depth_image(depth, camera, organized=True)
        mask = (depth >= self.args.min_depth) & (depth <= self.args.max_depth)
        cloud_masked = cloud[mask].astype(np.float32)
        if len(cloud_masked) < self.args.min_points:
            rospy.logwarn_throttle(2.0, "工作区有效点仅 %d 个（深度坏帧或超出范围），跳过本次推理",
                                   len(cloud_masked))
            return None

        sampled = self.sample_points(cloud_masked)
        end_points = {
            "point_clouds": torch.from_numpy(sampled[np.newaxis]).to(self.device),
            "cloud_colors": np.zeros((self.args.num_point, 3), dtype=np.float32),
        }
        with torch.no_grad():
            output = self.net(end_points)
            grasp_preds = pred_decode(output)
        gg = GraspGroup(grasp_preds[0].detach().cpu().numpy())

        if self.args.collision_thresh > 0 and len(gg) > 0:
            detector = ModelFreeCollisionDetector(cloud_masked, voxel_size=self.args.voxel_size)
            collision_mask = detector.detect(
                gg, approach_dist=0.05, collision_thresh=self.args.collision_thresh)
            gg = gg[~collision_mask]
        if len(gg) > 0:
            gg = gg.nms()
            gg.sort_by_score()
            gg = gg[:self.args.max_grasps]
        return gg

    # ---------------- grasp <-> detection matching ----------------
    def project(self, point, fx, fy, cx, cy):
        if point[2] <= 1e-4:
            return None
        return np.array([fx * point[0] / point[2] + cx,
                         fy * point[1] / point[2] + cy], dtype=np.float64)

    def match_grasps(self, gg, detections, fx, fy, cx, cy, color_size):
        """Return {detection_index: grasp_index} keeping the best grasp per object."""
        color_h, color_w = color_size
        candidates = []
        for gi, translation in enumerate(gg.translations):
            uv = self.project(translation, fx, fy, cx, cy)
            if uv is None:
                continue
            u, v = uv[0], uv[1]
            if not (0 <= u < color_w and 0 <= v < color_h):
                continue
            for di, det in enumerate(detections):
                try:
                    cls_id = int(det["cls"])
                except Exception:
                    continue
                if cls_id not in self.grasp_classes:
                    continue
                x1, y1, x2, y2 = [float(x) for x in det["bbox"]]
                pad_x = (x2 - x1) * self.args.box_pad
                pad_y = (y2 - y1) * self.args.box_pad
                if x1 - pad_x <= u <= x2 + pad_x and y1 - pad_y <= v <= y2 + pad_y:
                    distance = np.hypot(u - (x1 + x2) / 2.0, v - (y1 + y2) / 2.0)
                    candidates.append((gi, di, float(distance)))
                    break

        # For each detection, prefer the closest grasp center, then the higher score.
        picked = {}
        for gi, di, distance in candidates:
            score = float(gg.scores[gi])
            current = picked.get(di)
            if current is None or score > current[0] or (
                    score == current[0] and distance < current[2]):
                picked[di] = (score, gi, distance)
        return {di: item[1] for di, item in picked.items()}

    # ---------------- track management ----------------
    @staticmethod
    def _orthonormalize(matrix):
        u, _, vt = np.linalg.svd(matrix)
        rot = u @ vt
        if np.linalg.det(rot) < 0:
            u[:, -1] *= -1.0
            rot = u @ vt
        return rot

    @staticmethod
    def _rotation_diff_deg(r1, r2):
        cos = (np.trace(r1.T @ r2) - 1.0) * 0.5
        return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))

    def _smooth_obb_angle(self, cls_id, cx, cy, box_diag, theta_raw, aspect, now):
        """OBB 角度稳定化: 与上帧同目标角度做 mod-180 EMA, 方/圆形(长短轴比≈1)锁定上帧角.

        开口方向 mod 180 等价, 因此把差值 wrap 到 [-90,90) 再插值, 避免 0/180 边界跳变;
        简并帧不更新角度(方向本就无意义), 只更新关联中心, 从根上消除 90° 跳变。
        返回平滑后的角度(度, [0,180))。"""
        limit = max(60.0, 0.7 * box_diag)
        best = None
        for rec in self._obb_tracks:
            if rec["cls"] != cls_id:
                continue
            d = math.hypot(cx - rec["cx"], cy - rec["cy"])
            if d <= limit and (best is None or d < best[0]):
                best = (d, rec)
        if best is None:
            rec = {"cls": cls_id, "cx": cx, "cy": cy, "theta": theta_raw, "stamp": now}
            self._obb_tracks.append(rec)
            return theta_raw
        rec = best[1]
        rec["cx"], rec["cy"], rec["stamp"] = cx, cy, now
        if aspect < self.args.obb_aspect_min:
            # 简并: 方向不可靠, 锁定上帧角, 不更新
            return rec["theta"]
        diff = (theta_raw - rec["theta"] + 90.0) % 180.0 - 90.0
        # 单帧跳变 >75° 视为长短轴交换/检测异常, 锁定不更新(桌面目标帧间不可能转这么多)。
        # 90° 交换恰在 mod-180 wrap 边界, 仅靠 EMA 压不住, 必须显式丢弃。
        if abs(diff) > 75.0:
            return rec["theta"]
        beta = float(np.clip(self.args.obb_angle_beta, 0.0, 1.0))
        rec["theta"] = float((rec["theta"] + beta * diff) % 180.0)
        return rec["theta"]

    def _prune_obb_tracks(self, now):
        self._obb_tracks = [r for r in self._obb_tracks
                            if now - r["stamp"] <= self.args.hold_time]

    def _smooth_into(self, track, rotation, translation, width, score):
        a = self.alpha
        track.rotation = self._orthonormalize(a * track.rotation + (1.0 - a) * rotation)
        track.translation = a * track.translation + (1.0 - a) * translation
        track.width = a * track.width + (1.0 - a) * width
        track.score = a * track.score + (1.0 - a) * score

    def _associate(self, detections):
        """把当前检测框关联到已有 track，返回 [(det_index, track_index)]。"""
        pairs = []
        used = set()
        for di, det in enumerate(detections):
            try:
                cls_id = int(det["cls"])
                x1, y1, x2, y2 = [float(v) for v in det["bbox"]]
            except Exception:
                continue
            if cls_id not in self.grasp_classes:
                continue
            dcx, dcy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            limit = max(60.0, 0.7 * max(x2 - x1, y2 - y1))
            best = None
            for ti, track in enumerate(self.tracks):
                if ti in used or track.cls_id != cls_id:
                    continue
                bx1, by1, bx2, by2 = track.box
                tcx, tcy = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
                dist = math.hypot(dcx - tcx, dcy - tcy)
                if dist <= limit and (best is None or dist < best[0]):
                    best = (dist, ti)
            if best is not None:
                used.add(best[1])
                pairs.append((di, best[1]))
        return pairs

    def _consume_grasp(self, track, rotation, translation, width, score, now):
        """把一帧新抓取并入 track：一致则 EMA 平滑，不一致则先挂起等连续确认。"""
        # ★ 开口轴 mod-180 对齐: 开口方向无正反, 若新方向与 track 当前方向点积为负,
        #   翻转新 rotation 的 finger/normal 列(等价表示), 保证帧间方向连续。
        #   否则 minAreaRect 的 180° 翻转会让 _rotation_diff_deg=180° 而误判为"不同抓取",
        #   反复进 pending 造成角度抖动; EMA 对 180° 翻转矩阵插值也会趋于奇异。
        if float(np.dot(track.rotation[:, 1], rotation[:, 1])) < 0.0:
            rotation = rotation.copy()
            rotation[:, 1] *= -1.0
            rotation[:, 2] *= -1.0
        rot_diff = self._rotation_diff_deg(track.rotation, rotation)
        pos_diff = float(np.linalg.norm(translation - track.translation))
        if rot_diff <= self.args.switch_rot_deg and pos_diff <= self.args.switch_pos_m:
            self._smooth_into(track, rotation, translation, width, score)
            track.pending = None
            track.pending_count = 0
            track.last_seen = now
            return

        # 与当前显示差异过大：不立刻切换，先看新位姿能否连续多帧自洽
        pending = track.pending
        if pending is not None:
            p_rot_diff = self._rotation_diff_deg(pending[0], rotation)
            p_pos_diff = float(np.linalg.norm(translation - pending[1]))
        else:
            p_rot_diff = p_pos_diff = float("inf")
        if (pending is not None
                and p_rot_diff <= self.args.switch_rot_deg * 0.6
                and p_pos_diff <= self.args.switch_pos_m * 0.7):
            a = self.alpha
            track.pending = (
                self._orthonormalize(a * pending[0] + (1.0 - a) * rotation),
                a * pending[1] + (1.0 - a) * translation,
                a * pending[2] + (1.0 - a) * width,
                a * pending[3] + (1.0 - a) * score,
            )
            track.pending_count += 1
        else:
            track.pending = (rotation.copy(), translation.copy(), width, score)
            track.pending_count = 1

        if track.pending_count >= self.args.switch_frames:
            prot, ptrans, pwidth, pscore = track.pending
            track.rotation = prot
            track.translation = ptrans
            track.width = pwidth
            track.score = pscore
            track.pending = None
            track.pending_count = 0
            track.last_seen = now

    def update_tracks(self, detections, detection_grasps, now):
        """用本帧每个检测框的抓取结果更新 track；无抓取的帧沿用旧角度（hold）。

        detection_grasps: {det_index: (rotation, translation, width, score)}
        """
        pairs = self._associate(detections)
        paired_det = set(di for di, _ in pairs)

        for di, ti in pairs:
            det = detections[di]
            track = self.tracks[ti]
            track.box = [float(v) for v in det["bbox"]]
            track.last_seen = now
            if di not in detection_grasps:
                continue
            rotation, translation, width, score = detection_grasps[di]
            self._consume_grasp(track, rotation, translation, width, score, now)

        # 新出现且已有抓取的检测框，直接建立 track
        for di, grasp in detection_grasps.items():
            if di in paired_det or di >= len(detections):
                continue
            det = detections[di]
            try:
                cls_id = int(det["cls"])
            except Exception:
                continue
            if cls_id not in self.grasp_classes:
                continue
            rotation, translation, width, score = grasp
            self.tracks.append(GraspTrack(cls_id, det["bbox"], rotation, translation,
                                          width, score, now))

        # 目标消失超过 hold-time 后丢弃
        self.tracks = [t for t in self.tracks if now - t.last_seen <= self.args.hold_time]

    # ---------------- angles ----------------
    def grasp_angles(self, rotation, translation, fx, fy, cx, cy):
        """3D 夹取方向角 + （几何不退化时的）图像面内角，单位度。"""
        approach = rotation[:, 0]   # local +x: gripper approach direction
        finger = rotation[:, 1]     # local +y: jaw opening direction
        tilt = float(np.degrees(np.arccos(np.clip(approach[2], -1.0, 1.0))))
        # 3D 方向角：yaw 为开口方向在相机水平面内的方位，pitch 为相对像平面的俯仰
        yaw = float(np.degrees(np.arctan2(finger[1], finger[0])) % 180.0)
        pitch = float(np.degrees(np.arcsin(np.clip(finger[2], -1.0, 1.0))))
        # 开口方向接近光轴时，投影到图像的线段会退化，此时不显示面内角
        inplane = None
        if abs(finger[2]) < 0.9:
            p0 = translation - 0.04 * finger
            p1 = translation + 0.04 * finger
            if p0[2] > 1e-4 and p1[2] > 1e-4:
                u0 = fx * p0[0] / p0[2] + cx
                v0 = fy * p0[1] / p0[2] + cy
                u1 = fx * p1[0] / p1[2] + cx
                v1 = fy * p1[1] / p1[2] + cy
                inplane = float(np.degrees(np.arctan2(v1 - v0, u1 - u0)) % 180.0)
        return inplane, tilt, yaw, pitch, approach, finger

    def j6_suggestion(self, theta_deg):
        """桌面抓取建议的 J6 角（度）：平行夹爪只需绕工具轴转，开口方向按 mod 180° 对齐。"""
        if self.args.no_j6:
            return None
        diff = (theta_deg - self.args.j6_theta_ref_deg + 90.0) % 180.0 - 90.0
        return float(self.args.j6_ref_deg + self.args.j6_sign * diff)

    # ---------------- drawing ----------------
    def draw_gripper(self, image, translation, rotation, width, color,
                     fx, fy, cx, cy):
        approach = rotation[:, 0]
        finger = rotation[:, 1]
        half_width = float(np.clip(width, 0.01, 0.09)) / 2.0

        def project_point(point):
            if point[2] <= 0.02:
                return None
            u = fx * point[0] / point[2] + cx
            v = fy * point[1] / point[2] + cy
            return (int(round(u)), int(round(v)))

        tip_l = project_point(translation + 0.02 * approach + half_width * finger)
        tip_r = project_point(translation + 0.02 * approach - half_width * finger)
        base_l = project_point(translation - 0.01 * approach + half_width * finger)
        base_r = project_point(translation - 0.01 * approach - half_width * finger)
        tail = project_point(translation - 0.05 * approach)

        for start, end in ((base_l, tip_l), (base_r, tip_r),
                           (tip_l, tip_r), (base_l, base_r)):
            if start is not None and end is not None:
                cv2.line(image, start, end, color, 1, cv2.LINE_AA)
        if base_l is not None and base_r is not None and tail is not None:
            mid = ((base_l[0] + base_r[0]) // 2, (base_l[1] + base_r[1]) // 2)
            cv2.line(image, mid, tail, color, 1, cv2.LINE_AA)

    def draw_overlay(self, vis, detections, tracks, fx, fy, cx, cy, elapsed):
        color_h, color_w = vis.shape[:2]
        class_colors = {0: (0, 0, 255), 1: (0, 255, 0), 2: (255, 165, 0)}

        # YOLO boxes first
        for det in detections:
            try:
                cls_id = int(det["cls"])
            except Exception:
                continue
            bbox = [int(round(float(x))) for x in det["bbox"]]
            if len(bbox) != 4:
                continue
            color = class_colors.get(cls_id, (255, 255, 0))
            x1, y1, x2, y2 = bbox
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            label = "%s %.2f" % (det.get("name", cls_id), float(det.get("score", 0.0)))
            cv2.putText(vis, label, (x1, max(y1 - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        # Grasp reference per tracked object
        info = []
        if fx > 0 and fy > 0:
            for track in tracks:
                cls_id = track["cls"]
                color = class_colors.get(cls_id, (0, 255, 255))
                rotation = track["rotation"]
                translation = track["translation"]
                score = track["score"]
                inplane, tilt, yaw, pitch, approach, finger = self.grasp_angles(
                    rotation, translation, fx, fy, cx, cy)

                self.draw_gripper(vis, translation, rotation, track["width"], color,
                                  fx, fy, cx, cy)

                center = self.project(translation, fx, fy, cx, cy)
                width_m = float(track.get("width", 0.0))
                # 开口线按实际需要夹住的跨度绘制，长度即两指闭合距离
                if inplane is not None:
                    half_open = max(width_m, 0.01) / 2.0
                    p0 = self.project(translation - half_open * finger, fx, fy, cx, cy)
                    p1 = self.project(translation + half_open * finger, fx, fy, cx, cy)
                    if p0 is not None and p1 is not None:
                        p0 = (int(p0[0]), int(p0[1]))
                        p1 = (int(p1[0]), int(p1[1]))
                        cv2.line(vis, p0, p1, color, 2, cv2.LINE_AA)
                        # 两端画垂直短刻度，让这段线读起来像一把量开口的尺
                        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                        seg = max(math.hypot(dx, dy), 1e-6)
                        tx = int(round(-dy / seg * 5))
                        ty = int(round(dx / seg * 5))
                        for point in (p0, p1):
                            cv2.line(vis, (point[0] - tx, point[1] - ty),
                                     (point[0] + tx, point[1] + ty), color, 2, cv2.LINE_AA)
                        cv2.circle(vis, p0, 3, color, -1)
                        cv2.circle(vis, p1, 3, color, -1)
                if center is not None:
                    cx_img = int(center[0])
                    cy_img = int(center[1])
                    cv2.circle(vis, (cx_img, cy_img), 4, (255, 255, 255), -1)
                    text = "yaw=%.0f pitch=%.0f tilt=%.0f w=%.0fmm s=%.2f" % (
                        yaw, pitch, tilt, width_m * 1000.0, score)
                    if self.backend == "obb":
                        text = "theta=%.0f  d=%.2fm  w=%.0fmm  s=%.2f" % (
                            yaw, translation[2], width_m * 1000.0, score)
                    elif inplane is None:
                        text += " 3D"
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    scale = 0.5
                    (text_w, text_h), _ = cv2.getTextSize(text, font, scale, 2)
                    if text_w > color_w - 12:
                        scale *= (color_w - 12) / float(text_w)
                        (text_w, text_h), _ = cv2.getTextSize(text, font, scale, 2)
                    text_x = int(min(cx_img + 8, color_w - text_w - 6))
                    text_y = int(max(cy_img - 12, 30 + text_h))
                    cv2.putText(vis, text, (text_x, text_y),
                                font, scale, color, 2, cv2.LINE_AA)
                    j6_deg = self.j6_suggestion(yaw) if inplane is not None else None
                    if j6_deg is not None:
                        j6_text = "J6=%.1fdeg" % j6_deg
                        (j6_w, j6_h), _ = cv2.getTextSize(j6_text, font, scale, 2)
                        j6_x = int(min(cx_img + 8, color_w - j6_w - 6))
                        j6_y = text_y - text_h - 6
                        if j6_y < 30 + j6_h:
                            j6_y = min(text_y + text_h + 6, color_h - 6)
                        cv2.putText(vis, j6_text, (j6_x, j6_y),
                                    font, scale, color, 2, cv2.LINE_AA)
                info.append((cls_id, yaw, pitch, tilt, score, translation, rotation))

        # Header
        cv2.rectangle(vis, (0, 0), (color_w, 30), (25, 25, 25), -1)
        cv2.putText(vis, "YOLO+%s  targets:%d  infer:%.0fms" % (
                        self.backend.upper(), len(info), elapsed * 1000),
                    (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 255), 1, cv2.LINE_AA)
        return info

    def publish_poses(self, tracks, header, info_msg):
        msg = PoseArray()
        if header is not None:
            msg.header.stamp = header.stamp
            msg.header.frame_id = header.frame_id or info_msg.header.frame_id
        else:
            msg.header.stamp = rospy.Time.now()
            msg.header.frame_id = info_msg.header.frame_id
        for track in tracks:
            translation = track["translation"]
            rotation = track["rotation"]
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = translation.tolist()
            quaternion = Rotation.from_matrix(rotation).as_quat()
            pose.orientation.x, pose.orientation.y = quaternion[0], quaternion[1]
            pose.orientation.z, pose.orientation.w = quaternion[2], quaternion[3]
            msg.poses.append(pose)
        self.pose_pub.publish(msg)

    # ---------------- main loops ----------------
    def present(self, vis, header):
        self.image_pub.publish(bgr_to_image_msg(vis, header))
        now = time.monotonic()
        if now - self.last_stream_time >= 1.0 / 15.0:
            self.last_stream_time = now
            ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                with _stream["lock"]:
                    _stream["jpeg"] = buf.tobytes()
        if self.display:
            cv2.imshow("YOLO + GraspNet angle", vis)
            cv2.waitKey(1)

    @staticmethod
    def _refine_grasp_line(points_2d, center, short_dir, long_len_px):
        """在矩形中线窄带内用 5%~95% 分位修正抓取中心与开口跨度。

        与 Seeed reBot 的 ordinary_grasp 相同的做法：把轮廓点投影到短轴，
        取带内分位跨度，避免把外接矩形四角的空白算成夹爪宽度。
        """
        if points_2d is None or len(points_2d) < 32:
            return None
        center = np.asarray(center, dtype=np.float64)
        short_dir = np.asarray(short_dir, dtype=np.float64)
        grip_dir = np.array([-short_dir[1], short_dir[0]])
        rel = points_2d - center
        grip_coord = rel @ grip_dir
        open_coord = rel @ short_dir
        grip_center = float(np.median(grip_coord))
        for ratio, lo, hi in ((0.04, 2.0, 12.0), (0.08, 4.0, 18.0)):
            half = float(np.clip(long_len_px * ratio, lo, hi))
            band = np.abs(grip_coord - grip_center) <= half
            if int(band.sum()) < 24:
                continue
            open_min, open_max = np.percentile(open_coord[band], [5.0, 95.0])
            span = float(open_max - open_min)
            if span < 2.0:
                continue
            refined = center + grip_center * grip_dir + 0.5 * (open_min + open_max) * short_dir
            return refined.astype(np.float32), span
        return None

    def compute_obb_grasps(self, depth, detections, color_info):
        """OBB 后端：掩码/框内深度点求最小外接矩形，短轴即夹爪开合方向。

        检测结果带实例轮廓（YOLO-seg 的 poly）时优先用掩码，只保留物体像素并
        用掩码分位精修开口宽度；否则回退到框内深度点 + 最前表面过滤。
        接近方向沿视线指向物体（-position），与 Seeed ROS2 版一致。
        """
        height, width = depth.shape
        fx_d, fy_d, cx_d, cy_d = self.raw_intrinsics(self.info_msg)
        camera = GraspCameraInfo(width, height, fx_d, fy_d, cx_d, cy_d, 1.0)
        cloud = create_point_cloud_from_depth_image(depth, camera, organized=True)
        fx, fy, cx, cy = self.raw_intrinsics(color_info)

        if self.det_size[0] > 0 and self.det_size[1] > 0:
            color_w, color_h = int(self.det_size[0]), int(self.det_size[1])
        else:
            color_w, color_h = width, height

        z = cloud[..., 2]
        valid = (z >= self.args.min_depth) & (z <= self.args.max_depth)
        u = np.zeros_like(z)
        v = np.zeros_like(z)
        u[valid] = fx * cloud[..., 0][valid] / z[valid] + cx
        v[valid] = fy * cloud[..., 1][valid] / z[valid] + cy

        grasps = {}
        for di, det in enumerate(detections):
            try:
                cls_id = int(det["cls"])
                x1, y1, x2, y2 = [float(val) for val in det["bbox"]]
            except Exception:
                continue
            if cls_id not in self.grasp_classes:
                continue

            poly_mask = None
            polygon = det.get("poly")
            if isinstance(polygon, list) and len(polygon) >= 3:
                try:
                    poly = np.asarray(polygon, dtype=np.float32)
                    if poly.ndim == 2 and poly.shape[1] == 2:
                        poly_mask = np.zeros((color_h, color_w), dtype=np.uint8)
                        cv2.fillPoly(poly_mask, [np.round(poly).astype(np.int32)], 1)
                except Exception:
                    poly_mask = None

            if poly_mask is not None:
                # 掩码路线：只保留目标实例内的深度点，深度取掩码内中位数
                ui = np.clip(u.astype(np.int32), 0, color_w - 1)
                vi = np.clip(v.astype(np.int32), 0, color_h - 1)
                inside = np.zeros_like(valid)
                inside[valid] = poly_mask[vi[valid], ui[valid]] > 0
                if int(inside.sum()) < self.args.obb_min_points:
                    continue
                pts = np.stack((cloud[..., 0][inside], cloud[..., 1][inside], z[inside]), axis=1)
                ys, xs = np.nonzero(poly_mask)
                pixels_2d = np.column_stack((xs, ys)).astype(np.float32)
                rect = cv2.minAreaRect(pixels_2d)
                z_grasp = float(np.median(pts[:, 2]))
            else:
                # 回退路线：框内深度点，只保留最靠近相机的一层表面（物体顶面）
                pad_x = (x2 - x1) * self.args.box_pad
                pad_y = (y2 - y1) * self.args.box_pad
                mask = (valid
                        & (u >= x1 - pad_x) & (u <= x2 + pad_x)
                        & (v >= y1 - pad_y) & (v <= y2 + pad_y))
                if int(mask.sum()) < self.args.obb_min_points:
                    continue
                pts = np.stack((cloud[..., 0][mask], cloud[..., 1][mask], z[mask]), axis=1)
                z_front = float(np.percentile(pts[:, 2], 15))
                near = pts[(pts[:, 2] >= z_front - 0.02) & (pts[:, 2] <= z_front + 0.06)]
                if len(near) >= self.args.obb_min_points:
                    pts = near
                pixels_2d = np.stack((fx * pts[:, 0] / pts[:, 2] + cx,
                                      fy * pts[:, 1] / pts[:, 2] + cy), axis=1).astype(np.float32)
                rect = cv2.minAreaRect(pixels_2d)
                z_grasp = float(np.median(pts[:, 2]))

            corners = cv2.boxPoints(rect)
            lengths = [float(np.linalg.norm(corners[i] - corners[(i + 1) % 4]))
                       for i in range(4)]
            short_i = int(np.argmin(lengths))
            short_px = max(lengths[short_i], 1.0)
            edge = corners[(short_i + 1) % 4] - corners[short_i]
            short_dir = edge / max(float(np.linalg.norm(edge)), 1e-6)
            long_px = max(lengths)

            # ★ 角度稳定化: 原始短轴角 → mod-180 EMA; 方/圆形(长短轴比≈1)锁定上帧角。
            #   开口方向 mod 180 等价, 在标量角空间平滑可避免 minAreaRect 的 90°/180° 跳变。
            theta_raw = float(np.degrees(math.atan2(short_dir[1], short_dir[0])) % 180.0)
            aspect = long_px / max(short_px, 1e-6)
            det_cx, det_cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            box_diag = math.hypot(x2 - x1, y2 - y1)
            theta = self._smooth_obb_angle(cls_id, det_cx, det_cy, box_diag,
                                           theta_raw, aspect, time.monotonic())
            short_dir = np.array([math.cos(math.radians(theta)),
                                  math.sin(math.radians(theta))], dtype=np.float64)

            center_uv = np.asarray(rect[0], dtype=np.float64)
            span_px = short_px
            refined = self._refine_grasp_line(pixels_2d, center_uv, short_dir, long_px)
            if refined is not None:
                center_uv, span_px = refined

            translation = np.array([
                (center_uv[0] - cx) * z_grasp / fx,
                (center_uv[1] - cy) * z_grasp / fy,
                z_grasp,
            ], dtype=np.float64)

            # 接近方向沿视线（从相机指向物体），开口方向为 OBB 短轴投到 3D 后正交化
            dist = float(np.linalg.norm(translation))
            approach = (-translation / dist) if dist > 1e-6 else np.array([0.0, 0.0, -1.0])
            open_axis = np.array([short_dir[0] * z_grasp / fx,
                                  short_dir[1] * z_grasp / fy,
                                  0.0])
            open_axis -= float(open_axis @ approach) * approach
            open_norm = float(np.linalg.norm(open_axis))
            if open_norm < 1e-6:
                continue
            finger = open_axis / open_norm
            if finger[0] < 0:
                finger = -finger
            normal = np.cross(approach, finger)
            rotation = np.column_stack((approach, finger, normal))
            if np.linalg.det(rotation) < 0:
                rotation[:, 2] *= -1.0

            jaw_vec = np.array([short_dir[0] * span_px * z_grasp / fx,
                                short_dir[1] * span_px * z_grasp / fy,
                                0.0])
            # 只保留下限；上限放宽到 20cm，便于在画面上显示真实需要夹住的跨度
            grasp_width = float(np.clip(np.linalg.norm(jaw_vec), 0.01, 0.20))
            grasps[di] = (rotation, translation, grasp_width,
                          float(det.get("score", 0.0)))
        return grasps

    def run_inference(self):
        depth_msg = self.depth_msg
        info_msg = self.info_msg
        if depth_msg is None or info_msg is None:
            return
        color_info = self.color_info_msg or info_msg
        detections = list(self.detections)
        graspable = False
        for det in detections:
            try:
                if int(det["cls"]) in self.grasp_classes:
                    graspable = True
                    break
            except Exception:
                continue
        if not graspable:
            return

        try:
            depth = decode_depth(depth_msg, self.args.depth_scale)
        except Exception:
            rospy.logerr_throttle(5.0, "depth decode failed:\n%s", traceback.format_exc())
            return

        started = time.monotonic()
        detection_grasps = {}
        if self.backend == "obb":
            detection_grasps = self.compute_obb_grasps(depth, detections, color_info)
            n_candidates = len(detection_grasps)
        else:
            gg = self.predict(depth)
            if gg is None:
                return   # 深度坏帧：保留上一帧结果，等下一帧
            fx, fy, cx, cy = self.raw_intrinsics(color_info)
            if self.det_size[0] > 0:
                color_w, color_h = self.det_size
            elif self.color_bgr is not None:
                color_h, color_w = self.color_bgr.shape[:2]
            else:
                color_w, color_h = 640, 480
            matches = self.match_grasps(gg, detections, fx, fy, cx, cy, (color_h, color_w))
            widths = getattr(gg, "widths", None)
            for di, gi in matches.items():
                detection_grasps[di] = (
                    gg.rotation_matrices[gi].reshape(3, 3),
                    np.asarray(gg.translations[gi], dtype=np.float64),
                    float(widths[gi]) if widths is not None else 0.04,
                    float(gg.scores[gi]),
                )
            n_candidates = len(gg)
        elapsed = time.monotonic() - started

        now = time.monotonic()
        with self.track_lock:
            self.update_tracks(detections, detection_grasps, now)
            self._prune_obb_tracks(now)
            snapshot = [t.snapshot() for t in self.tracks]
        self.last_elapsed = elapsed
        header = self.color_msg.header if self.color_msg is not None else None
        self.publish_poses(snapshot, header, info_msg)
        rospy.loginfo("backend=%s targets=%d candidates=%d %.0fms",
                      self.backend, len(snapshot), n_candidates, elapsed * 1000)

    def _infer_loop(self):
        min_interval = 1.0 / max(self.args.infer_hz, 0.1)
        while not rospy.is_shutdown() and not self._stop.is_set():
            started = time.monotonic()
            try:
                self.run_inference()
            except Exception:
                rospy.logerr_throttle(5.0, "inference failed:\n%s", traceback.format_exc())
            remain = min_interval - (time.monotonic() - started)
            if remain > 0:
                time.sleep(remain)

    def spin(self):
        """显示循环：每个新彩色帧都用缓存结果重绘，推理在后台线程跑。"""
        rate = rospy.Rate(60)
        last_color = None
        rospy.loginfo("Waiting for color, depth, camera_info and YOLO detections...")
        while not rospy.is_shutdown():
            color_msg = self.color_msg
            if color_msg is None:
                rate.sleep()
                continue
            if color_msg is last_color:
                rate.sleep()
                continue
            last_color = color_msg
            try:
                color = image_msg_to_bgr(color_msg)
            except Exception:
                rospy.logerr_throttle(5.0, "color decode failed:\n%s", traceback.format_exc())
                continue
            self.color_bgr = color

            color_info = self.color_info_msg or self.info_msg
            if color_info is not None:
                fx, fy, cx, cy = self.raw_intrinsics(color_info)
            else:
                fx = fy = cx = cy = 0.0

            with self.track_lock:
                tracks = [t.snapshot() for t in self.tracks]
            vis = color.copy()
            self.draw_overlay(vis, self.detections, tracks, fx, fy, cx, cy,
                              self.last_elapsed)
            self.present(vis, color_msg.header)
            rate.sleep()


def main():
    args = parse_args()
    rospy.init_node("grasp_angle_node")
    node = GraspAngleNode(args)
    try:
        node.spin()
    finally:
        node._stop.set()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
