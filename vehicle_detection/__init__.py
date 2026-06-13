"""
Vehicle Detection - 车辆目标检测系统

基于 YOLOv8 的车辆检测系统，支持：
- 图片/视频/摄像头实时检测
- Web 界面操作
- 命令行推理
"""

__version__ = "2.0.0"

from .yolo_model import YOLOVehicleDetector, YOLOModelManager
