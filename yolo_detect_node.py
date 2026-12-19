#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolo_detect_node.py
-------------------
YOLO real-time detector. Subscribes to an RGB image topic, runs the trained
blood/cube/cylinder model, and publishes detections as a JSON String so that
the GraspNet node (which lives in a different conda env) can consume them.

Run with the yolov8-gpu conda env:
    /home/zf/anaconda3/envs/yolov8-gpu/bin/python yolo_detect_node.py

Topics:
    ~image_topic  (in)   sensor_msgs/Image     default /camera/color/image_raw
    ~det_topic    (out)  std_msgs/String       default /yolo_grasp/detections
    ~vis_topic    (out)  sensor_msgs/Image     default /yolo_grasp/yolo_image

Detection JSON:
    {
      "stamp": 1712345678.123,
      "frame_id": "camera_color_optical_frame",
      "width": 640, "height": 480,
      "detections": [
        {"cls": 1, "name": "cube", "score": 0.92, "bbox": [x1, y1, x2, y2],
         "poly": [[x, y], ...]}   # 仅分割模型提供：实例掩码最大轮廓
      ]
    }
"""

import json
import time

import cv2
import numpy as np
import rospy
from sensor_msgs.msg import Image
from std_msgs.msg import String
from ultralytics import YOLO

DEFAULT_WEIGHTS = (
    "/home/zf/blood_hair_dataset/runs/detect/runs/train/"
    "blood_cube_cylinder/weights/best.pt"
)

# BGR colors used in the optional visualization topic
CLASS_COLOR = {0: (0, 0, 255), 1: (0, 255, 0), 2: (255, 165, 0)}


def image_msg_to_bgr(msg):
    """Convert a sensor_msgs/Image to a BGR numpy array without cv_bridge."""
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


class YOLODetectNode(object):
    def __init__(self):
        self.image_topic = rospy.get_param("~image_topic", "/camera/color/image_raw")
        self.det_topic = rospy.get_param("~det_topic", "/yolo_grasp/detections")
        self.vis_topic = rospy.get_param("~vis_topic", "/yolo_grasp/yolo_image")
        self.weights = rospy.get_param("~weights", DEFAULT_WEIGHTS)
        self.conf = float(rospy.get_param("~conf", 0.25))
        self.iou = float(rospy.get_param("~iou", 0.45))
        self.device = rospy.get_param("~device", 0)
        self.detect_hz = float(rospy.get_param("~detect_hz", 10.0))
        self.publish_vis = bool(rospy.get_param("~publish_vis", True))
        # Only these class ids are published. Empty list means publish all.
        self.classes = [int(x) for x in rospy.get_param("~classes", [])]

        rospy.loginfo("Loading YOLO weights: %s", self.weights)
        self.model = YOLO(self.weights)
        rospy.loginfo("YOLO classes: %s", self.model.names)

        self.det_pub = rospy.Publisher(self.det_topic, String, queue_size=1)
        self.vis_pub = rospy.Publisher(self.vis_topic, Image, queue_size=1) if self.publish_vis else None
        self.latest = None
        self.sub = rospy.Subscriber(self.image_topic, Image, self.on_image,
                                    queue_size=1, buff_size=2 ** 24)
        rospy.loginfo("Subscribed to %s, publishing detections to %s",
                      self.image_topic, self.det_topic)

    def on_image(self, msg):
        self.latest = msg

    @staticmethod
    def mask_to_polygon(mask_tensor, width, height):
        """把 ultralytics 实例掩码转成原图坐标下的最大外轮廓（像素点列表）。"""
        try:
            mask = mask_tensor.cpu().numpy()
            if mask.shape[:2] != (height, width):
                mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
            binary = (mask > 0.5).astype(np.uint8)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return None
            contour = max(contours, key=cv2.contourArea)
            approx = cv2.approxPolyDP(contour, 1.5, True).reshape(-1, 2)
            if len(approx) < 3:
                return None
            return approx.astype(int).tolist()
        except Exception:
            return None

    def publish(self, event):
        if self.latest is None:
            return
        msg = self.latest
        try:
            image = image_msg_to_bgr(msg)
        except Exception as exc:
            rospy.logerr_throttle(2.0, "image conversion failed: %s", exc)
            return

        started = time.time()
        results = self.model(image, device=self.device, conf=self.conf,
                             iou=self.iou, verbose=False)[0]
        elapsed = time.time() - started

        detections = []
        masks = getattr(results, "masks", None)
        if results.boxes is not None:
            names = results.names if hasattr(results, "names") else self.model.names
            for index, box in enumerate(results.boxes):
                cls_id = int(box.cls.item())
                if self.classes and cls_id not in self.classes:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                det = {
                    "cls": cls_id,
                    "name": str(names.get(cls_id, cls_id)),
                    "score": float(box.conf.item()),
                    "bbox": [x1, y1, x2, y2],
                }
                # 分割模型额外给出实例轮廓，供抓取节点做掩码 OBB（detect 模型没有 masks）
                if masks is not None and index < len(masks.data):
                    det["poly"] = self.mask_to_polygon(masks.data[index], msg.width, msg.height)
                detections.append(det)

        payload = {
            "stamp": msg.header.stamp.to_sec(),
            "frame_id": msg.header.frame_id,
            "width": int(msg.width),
            "height": int(msg.height),
            "detections": detections,
        }
        self.det_pub.publish(json.dumps(payload))

        if self.vis_pub is not None:
            vis = results.plot()
            cv2.putText(vis, "YOLO %d det  %.0f ms" % (len(detections), elapsed * 1000),
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 255), 2, cv2.LINE_AA)
            self.vis_pub.publish(bgr_to_image_msg(vis, msg.header))

        rospy.loginfo("detections=%d inference=%.0fms", len(detections), elapsed * 1000)


def main():
    rospy.init_node("yolo_detect_node")
    node = YOLODetectNode()
    rospy.Timer(rospy.Duration(1.0 / max(node.detect_hz, 0.1)), node.publish)
    rospy.spin()


if __name__ == "__main__":
    main()
