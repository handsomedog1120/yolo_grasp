#!/usr/bin/env python3
import argparse
import os
import sys
import time
import traceback
from collections import deque

import cv2
import numpy as np
import rospy
import torch
from geometry_msgs.msg import Pose, PoseArray
from graspnetAPI import GraspGroup
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(ROOT_DIR, 'models'))
sys.path.append(os.path.join(ROOT_DIR, 'utils'))

from collision_detector import ModelFreeCollisionDetector
from data_utils import CameraInfo as GraspCameraInfo
from data_utils import create_point_cloud_from_depth_image
from graspnet import GraspNet, pred_decode


def parse_args():
    parser = argparse.ArgumentParser(description='GraspNet real-time ROS depth inference')
    parser.add_argument('--checkpoint-path', default=os.path.join(ROOT_DIR, 'checkpoints', 'checkpoint-rs.tar'))
    parser.add_argument('--depth-topic', default='/camera/depth/image_raw')
    parser.add_argument('--camera-info-topic', default='/camera/depth/camera_info')
    parser.add_argument('--grasps-topic', default='/graspnet/poses')
    parser.add_argument('--result-image-topic', default='/graspnet/result_image')
    parser.add_argument('--num-point', type=int, default=20000)
    parser.add_argument('--num-view', type=int, default=300)
    parser.add_argument('--collision-thresh', type=float, default=0.01)
    parser.add_argument('--voxel-size', type=float, default=0.01)
    parser.add_argument('--depth-scale', type=float, default=0.001, help='Multiply raw depth to meters')
    parser.add_argument('--min-depth', type=float, default=0.2)
    parser.add_argument('--max-depth', type=float, default=1.5)
    parser.add_argument('--max-grasps', type=int, default=20)
    parser.add_argument('--infer-hz', type=float, default=5.0)
    parser.add_argument('--no-display', action='store_true')
    return parser.parse_args(rospy.myargv()[1:])


class RealtimeGraspNet:
    def __init__(self, args):
        self.args = args
        self.depth_msg = None
        self.camera_info_msg = None
        self.last_depth_msg = None
        self.infer_times = deque(maxlen=20)

        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable; real-time GraspNet requires a CUDA GPU')
        self.device = torch.device('cuda:0')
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
        checkpoint = torch.load(args.checkpoint_path, map_location='cpu')
        self.net.load_state_dict(checkpoint['model_state_dict'])
        self.net.eval()
        rospy.loginfo('Loaded checkpoint %s (epoch %s)', args.checkpoint_path, checkpoint.get('epoch'))

        self.pose_pub = rospy.Publisher(args.grasps_topic, PoseArray, queue_size=1)
        self.image_pub = rospy.Publisher(args.result_image_topic, Image, queue_size=1)
        rospy.Subscriber(args.camera_info_topic, CameraInfo, self.on_camera_info, queue_size=1)
        rospy.Subscriber(args.depth_topic, Image, self.on_depth, queue_size=1, buff_size=2 ** 24)

        self.display = not args.no_display
        if self.display:
            try:
                cv2.namedWindow('GraspNet Real-Time', cv2.WINDOW_NORMAL)
            except cv2.error:
                self.display = False
                rospy.logwarn('OpenCV GUI is unavailable; use /graspnet/result_image with an external viewer')

    def on_camera_info(self, msg):
        self.camera_info_msg = msg

    def on_depth(self, msg):
        self.depth_msg = msg

    def decode_depth(self, msg):
        if msg.encoding not in ('16UC1', 'mono16'):
            raise ValueError('Expected 16UC1 depth, got %s' % msg.encoding)
        dtype = np.dtype('>u2' if msg.is_bigendian else '<u2')
        rows = np.frombuffer(msg.data, dtype=dtype).reshape(msg.height, msg.step // 2)
        return rows[:, :msg.width].astype(np.float32) * self.args.depth_scale

    def intrinsics(self, info, width, height):
        fx, fy, cx, cy = info.K[0], info.K[4], info.K[2], info.K[5]
        if info.width and info.height and (info.width != width or info.height != height):
            sx, sy = width / info.width, height / info.height
            fx, cx, fy, cy = fx * sx, cx * sx, fy * sy, cy * sy
        return fx, fy, cx, cy

    def predict(self, depth):
        height, width = depth.shape
        fx, fy, cx, cy = self.intrinsics(self.camera_info_msg, width, height)
        camera = GraspCameraInfo(width, height, fx, fy, cx, cy, 1.0)
        cloud = create_point_cloud_from_depth_image(depth, camera, organized=True)
        mask = (depth >= self.args.min_depth) & (depth <= self.args.max_depth)
        cloud_masked = cloud[mask].astype(np.float32)
        if len(cloud_masked) < min(1000, self.args.num_point):
            rospy.logwarn_throttle(2.0, 'Only %d points in depth workspace; waiting for a valid scene', len(cloud_masked))
            return None, None

        if len(cloud_masked) >= self.args.num_point:
            indices = np.random.choice(len(cloud_masked), self.args.num_point, replace=False)
        else:
            indices1 = np.arange(len(cloud_masked))
            indices2 = np.random.choice(
                len(cloud_masked), self.args.num_point - len(cloud_masked), replace=True)
            indices = np.concatenate([indices1, indices2])
        sampled = cloud_masked[indices]
        end_points = {
            'point_clouds': torch.from_numpy(sampled[np.newaxis]).to(self.device),
            'cloud_colors': np.zeros((self.args.num_point, 3), dtype=np.float32),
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
        return gg, cloud_masked

    def publish_poses(self, gg, header):
        msg = PoseArray()
        msg.header.stamp = header.stamp
        msg.header.frame_id = header.frame_id or self.camera_info_msg.header.frame_id
        if len(gg) > 0:
            quaternions = Rotation.from_matrix(gg.rotation_matrices).as_quat()
            for translation, quaternion in zip(gg.translations, quaternions):
                pose = Pose()
                pose.position.x, pose.position.y, pose.position.z = translation.tolist()
                pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = quaternion.tolist()
                msg.poses.append(pose)
        self.pose_pub.publish(msg)

    def draw_grasps(self, image, gg):
        if len(gg) == 0:
            return
        height, width = image.shape[:2]
        fx, fy, cx, cy = self.intrinsics(self.camera_info_msg, width, height)
        grippers = gg.to_open3d_geometry_list()
        triangles = np.asarray(grippers[0].triangles)
        edges = np.unique(np.sort(np.vstack([
            triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]],
        ]), axis=1), axis=0)

        for gripper, score in zip(grippers, gg.scores):
            vertices = np.asarray(gripper.vertices)
            z = vertices[:, 2]
            projected = np.full((len(vertices), 2), np.nan)
            valid_z = z > 0.05
            projected[valid_z, 0] = fx * vertices[valid_z, 0] / z[valid_z] + cx
            projected[valid_z, 1] = fy * vertices[valid_z, 1] / z[valid_z] + cy
            score = float(np.clip(score, 0.0, 1.0))
            color = (int(255 * (1.0 - score)), 0, int(255 * score))
            for start, end in edges:
                uv = projected[[start, end]]
                if not np.isfinite(uv).all() or (np.abs(uv) > 10000).any():
                    continue
                cv2.line(image, tuple(uv[0].astype(int)), tuple(uv[1].astype(int)), color, 1, cv2.LINE_AA)

    def publish_result(self, depth, gg, header, elapsed):
        normalized = np.clip(
            (depth - self.args.min_depth) / (self.args.max_depth - self.args.min_depth), 0, 1)
        normalized[depth <= 0] = 0
        image = cv2.applyColorMap((normalized * 255).astype(np.uint8), cv2.COLORMAP_JET)
        self.draw_grasps(image, gg)

        self.infer_times.append(elapsed)
        average_time = float(np.mean(self.infer_times))
        top_score = float(gg.scores[0]) if len(gg) > 0 else 0.0
        lines = [
            'Grasps: %d  Top score: %.3f' % (len(gg), top_score),
            'Inference: %.0f ms  Average: %.2f Hz' % (elapsed * 1000, 1.0 / average_time),
        ]
        for index, text in enumerate(lines):
            origin = (10, 26 + index * 25)
            cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)

        result = Image()
        result.header.stamp = header.stamp
        result.header.frame_id = header.frame_id
        result.height, result.width = image.shape[:2]
        result.encoding = 'bgr8'
        result.step = result.width * 3
        result.data = image.tobytes()
        self.image_pub.publish(result)

        if self.display:
            cv2.imshow('GraspNet Real-Time', image)
            cv2.waitKey(1)
        rospy.loginfo('grasps=%d top=%.3f inference=%.0fms', len(gg), top_score, elapsed * 1000)

    def spin(self):
        loop_rate = rospy.Rate(100)
        min_interval = 1.0 / self.args.infer_hz
        next_inference = 0.0
        rospy.loginfo('Waiting for %s and %s', self.args.depth_topic, self.args.camera_info_topic)
        while not rospy.is_shutdown():
            depth_msg = self.depth_msg
            info_msg = self.camera_info_msg
            now = time.monotonic()
            if (depth_msg is None or info_msg is None or depth_msg is self.last_depth_msg
                    or now < next_inference):
                loop_rate.sleep()
                continue
            self.last_depth_msg = depth_msg
            next_inference = now + min_interval
            try:
                depth = self.decode_depth(depth_msg)
                started = time.monotonic()
                gg, _ = self.predict(depth)
                if gg is None:
                    loop_rate.sleep()
                    continue
                elapsed = time.monotonic() - started
                self.publish_poses(gg, depth_msg.header)
                self.publish_result(depth, gg, depth_msg.header, elapsed)
            except Exception:
                rospy.logerr_throttle(5.0, 'Inference failed:\n%s', traceback.format_exc())
            loop_rate.sleep()


def main():
    args = parse_args()
    rospy.init_node('graspnet_realtime')
    node = RealtimeGraspNet(args)
    try:
        node.spin()
    finally:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
