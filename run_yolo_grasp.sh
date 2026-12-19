#!/bin/bash
# Launch YOLO detection + GraspNet grasp-angle display together.
#
# Prerequisites:
#   1. roscore is running
#   2. Orbbec camera node is publishing color/depth/camera_info
#
# Usage:
#   chmod +x run_yolo_grasp.sh
#   ./run_yolo_grasp.sh
#
# Open the result in a browser: http://127.0.0.1:8900
# Or: rosrun image_view image_view image:=/yolo_grasp/result_image

set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PYTHON_YOLO="${YOLO_PY:-$HOME/anaconda3/envs/yolov8-gpu/bin/python}"
PYTHON_GRASP="${GRASP_PY:-$HOME/anaconda3/envs/centernet_4060/bin/python}"

source /opt/ros/noetic/setup.bash
export PYTHONPATH="/opt/ros/noetic/lib/python3/dist-packages${PYTHONPATH:+:$PYTHONPATH}"

if [[ ! -f "$PYTHON_YOLO" ]]; then
  echo "[run_yolo_grasp] YOLO python not found: $PYTHON_YOLO" >&2
  exit 1
fi
if [[ ! -f "$PYTHON_GRASP" ]]; then
  echo "[run_yolo_grasp] GraspNet python not found: $PYTHON_GRASP" >&2
  exit 1
fi

echo "[run_yolo_grasp] starting YOLO detector..."
"$PYTHON_YOLO" "$DIR/yolo_detect_node.py" "$@" &
YOLO_PID=$!

echo "[run_yolo_grasp] starting GraspNet angle node..."
"$PYTHON_GRASP" "$DIR/grasp_angle_node.py" "$@" &
GRASP_PID=$!

cleanup() {
  echo "[run_yolo_grasp] stopping nodes..."
  kill "$YOLO_PID" "$GRASP_PID" 2>/dev/null || true
  wait "$YOLO_PID" "$GRASP_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "[run_yolo_grasp] running. Result: http://127.0.0.1:8900  (Ctrl+C to stop)"
wait
