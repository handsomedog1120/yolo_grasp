# YOLO 实时检测 + GraspNet 夹取角度显示

把 `blood_hair_dataset` 里训练好的 YOLO 模型和 `graspnet-baseline` 的夹爪抓取位姿接起来：
YOLO 负责在彩色图上框出物证，GraspNet 在深度图上算抓取位姿，只保留落在检测框内的抓取，
并把夹取角度参考叠加到彩色画面上。

## 两种夹取角度后端

| 后端 | 原理 | 特点 |
|------|------|------|
| `--backend obb`（默认） | 检测掩码（YOLO-seg）或框内有效深度点做最小外接矩形，短轴即夹爪开合方向 | 与 Seeed reBot-DevArm-Grasp 默认路线一致；只要检出目标且有深度就一定能出角度，稳定、快 |
| `--backend graspnet` | GraspNet 6D 位姿 + 框内筛选 | 候选依赖深度质量和模型本身，召回明显低于 OBB，适合需要 6D 姿态时用 |

OBB 后端的两条与 Seeed ROS2 版对齐的细节：

- **优先用实例掩码**：YOLO 节点加载分割权重（`*-seg.pt`）时会在检测 JSON 中附带 `poly`（实例轮廓）。抓取节点用它构造掩码，只保留物体像素，并在中线窄带内按 5%~95% 分位精修抓取中心与夹爪开口跨度；没有 `poly` 时自动回退到“框内深度点 + 最前表面过滤”。
- **接近方向沿视线**：`approach = -position`（从相机指向物体），而不是固定光轴；开口轴由 OBB 短轴投到 3D 后对 `approach` 正交化，`grip = approach × open`。

两种后端共用同一套跨帧跟踪、EMA 平滑和显示逻辑，叠加文字分别显示 `OBB theta` 或 `yaw/pitch/tilt`。

## 为什么是两个节点

两个模型装在不同的 conda 环境，torch 版本不兼容：

| 模型 | 环境 | 关键包 |
|------|------|--------|
| YOLOv8 | `yolov8-gpu` | torch 2.4.1+cu121, ultralytics |
| GraspNet | `centernet_4060` | torch 2.0.0+cu118, graspnetAPI, open3d |

所以拆成两个 ROS 节点，用 `/yolo_grasp/detections`（JSON String）传递检测结果。
两个 conda python 都通过 `PYTHONPATH=/opt/ros/noetic/lib/python3/dist-packages` 使用 rospy，
不需要 cv_bridge。

## 运行

先启动 `roscore` 和奥比中光相机（需要同时开 color + depth + camera_info）。
当前连接的相机是 SL1000S_U3（PID 0x060b，USB2.0），实测可用的启动参数是：

```bash
source /opt/ros/noetic/setup.bash
source /home/zf/forensic_ws/devel/setup.bash
roscore &
roslaunch orbbec_camera gemini_330_series.launch \
  camera_name:=camera device_preset:= enable_frame_sync:=false \
  enable_sync_host_time:=false enable_color:=true \
  color_width:=640 color_height:=480 color_fps:=30 \
  enable_depth:=true depth_width:=640 depth_height:=400 depth_fps:=30 \
  depth_format:=Y11 depth_registration:=true
```

要点：`device_preset:=` 和 `enable_frame_sync:=false` 必须设置，否则该相机会启动失败；
深度是 640x400、彩色是 640x480，节点分别用深度/彩色各自的 `camera_info` 内参，不要混用。

然后：

```bash
cd /home/zf/forensic_ws/src/graspnet-baseline
chmod +x run_yolo_grasp.sh
./run_yolo_grasp.sh
```

查看结果，二选一：

```bash
# 浏览器（推荐，conda 的 OpenCV 通常没有 GUI）
xdg-open http://127.0.0.1:8900

# 或 ROS image_view
rosrun image_view image_view image:=/yolo_grasp/result_image
```

单独启动节点也可以：

```bash
source /opt/ros/noetic/setup.bash
export PYTHONPATH=/opt/ros/noetic/lib/python3/dist-packages:$PYTHONPATH

/home/zf/anaconda3/envs/yolov8-gpu/bin/python \
  yolo_detect_node.py _image_topic:=/camera/color/image_raw _conf:=0.25

/home/zf/anaconda3/envs/centernet_4060/bin/python \
  grasp_angle_node.py --backend obb --grasp-classes 1,2 --infer-hz 6 --stream-port 8900
```

## 话题

| 方向 | 话题 | 类型 | 说明 |
|------|------|------|------|
| in | `/camera/color/image_raw` | Image | YOLO 输入 + 显示底图 |
| in | `/camera/depth/image_raw` | Image | GraspNet 输入（16UC1 或 32FC1） |
| in | `/camera/depth/camera_info` | CameraInfo | 深度内参 |
| out | `/yolo_grasp/detections` | String | YOLO 检测框（JSON） |
| out | `/yolo_grasp/yolo_image` | Image | 仅 YOLO 可视化 |
| out | `/yolo_grasp/result_image` | Image | 检测框 + 夹取角度叠加图 |
| out | `/yolo_grasp/grasp_poses` | PoseArray | 每个物体最优抓取的完整位姿（相机系，米 + 四元数） |

## 显示的角度含义

对每个检测到的物体取分数最高的抓取位姿，在图上画：

- **夹爪线框**：按 GraspNet 的抓取位姿投影出的夹爪形状。
- **开口线**：沿开口方向、长度等于实际夹取跨度的线段，两端带垂直刻度和端点圆点，长度就是夹爪需要张开/闭合的距离；文字里的 `w`（毫米）是同一数值。
- **yaw**：夹爪开口方向（旋转矩阵第 1 列）的 3D 方位角，0~180°，不再依赖图像投影，避免开口方向接近光轴时的角度乱跳。
- **pitch**：开口方向相对像平面的俯仰角，-90~+90°，与 yaw 一起构成完整的 3D 夹取方向。
- **tilt**：接近方向（旋转矩阵第 0 列）与相机光轴的夹角，0° 表示正对相机垂直下夹。
- **白点**：抓取中心；文字里的 `s` 是 GraspNet 置信度。开口方向与光轴接近平行（`|pitch|>64°`）时不画开口线，文字追加 `3D`。
- **J6**：桌面抓取时机械臂第 6 关节需要转到的角度，按标定常数换算，见下节；`--no-j6` 可关闭。

稳定性处理：点云按固定体素网格确定性采样；每个检测框维护一条跨帧 track，位姿做 EMA 平滑，新抓取需连续 3 帧自洽才替换显示；深度坏帧直接跳过推理并保留上一帧结果；显示按彩色帧率（约 30Hz）重绘缓存结果，推理仍在后台按 `--infer-hz` 运行。

默认只对 `cube(1)` 和 `cylinder(2)` 算抓取，`blood(0)` 只显示检测框。
可用 `--grasp-classes 1,2` 修改。

## 常用参数

YOLO 节点（ROS 参数，用 `_参数名:=值`）：

- `_conf:=0.25` 置信度阈值
- `_weights:=...` 模型路径
- `_detect_hz:=10` 检测频率
- `_classes:=[1,2]` 只发布指定类别

GraspNet 节点（命令行参数）：

- `--grasp-classes 1,2` 参与抓取匹配的类别
- `--box-pad 0.10` 检测框外扩比例，用于匹配抓取中心
- `--infer-hz 4` 抓取推理频率（GraspNet 比较慢，4 Hz 左右合适）
- `--min-depth 0.2 --max-depth 1.5` 深度工作范围（米）
- `--depth-scale 0.001` 16 位深度转米的比例
- `--collision-thresh 0.01` 碰撞检测阈值，设 0 关闭
- `--num-point 20000 --num-view 300` 点云采样数和 view 数
- `--stream-port 8900` HTTP 推流端口，0 关闭
- `--no-display` 关闭本地 cv2 窗口
- `--sample-voxel 0.008` 确定性采样体素边长（米），越大越稳定、细节越少
- `--min-points 2000` 工作区有效点少于此值视为深度坏帧，跳过推理保留上一帧结果
- `--hold-time 1.0` 目标消失后保留角度参考的时长（秒）
- `--smooth-alpha 0.6` 位姿 EMA 历史权重，越大越稳但跟随越慢
- `--switch-frames 3` 新抓取需连续自洽多少帧才替换当前显示
- `--switch-rot-deg 25 --switch-pos-m 0.03` 判定“同一抓取”的旋转/平移阈值
- `--no-j6` 不显示 J6 建议角
- `--j6-sign -1` J6 正方向与图像角度正方向的关系（标定一次：J6 加 0.2 rad 看 `theta` 变化量）
- `--j6-ref-deg 0 --j6-theta-ref-deg 0` 对齐参考点：夹爪两指正好夹住物体短边时的 J6 角与当时的 `theta`

## 桌面抓取的 J6 建议角

J6 旋转轴就是夹爪接近轴，绕它转不改变 TCP 位置。桌面上夹爪保持竖直、J4/J5 不动时，只需要转 J6 让开口方向对上物体短轴：

```text
J6 = j6_ref_deg + j6_sign · wrap180(theta - j6_theta_ref_deg)
```

`wrap180` 把差角折到 ±90°，因为平行夹爪转 180° 是同一个抓法。画面文字里的 `J6=xx.xdeg` 就是该建议角，`theta` 不可靠（开口方向接近光轴）时不显示。

标定两个常数：桌面上放一个长条物证，J6 步进 +0.2 rad 看 `theta` 变化量得到 `j6_sign`；再转到两指正好夹住短边，记下当时的 J6（填 `--j6-ref-deg`）和 `theta`（填 `--j6-theta-ref-deg`）。

## 注意事项

- 彩色图和深度图需要已经对齐（registered）。节点用 `--camera-info-topic`（深度）建点云，
  用 `--color-camera-info-topic`（彩色）把抓取投影到画面，两者互不缩放；
  如果相机没有做 depth-to-color 配准，夹爪线框会和物体错位。
- 深度图保持原始尺寸（本机 640x400），彩色图保持原始尺寸（640x480）。
- 如果检测框里一直没有抓取，先确认深度工作范围（`--min-depth/--max-depth`）和
  `--box-pad`，再看 `rostopic echo /yolo_grasp/detections` 是否正常输出。
