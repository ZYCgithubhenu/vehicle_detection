"""
YOLOv8 车辆检测模型

基于 Ultralytics YOLOv8 的预训练模型，支持：
- 预训练权重自动下载
- 车辆类别检测（car, truck, bus, motorcycle, bicycle）
- 推理与可视化
- 模型微调
"""

import os
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

import cv2
import numpy as np
from PIL import Image

# YOLOv8 依赖
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


# COCO 数据集中的车辆类别
VEHICLE_CLASSES = {
    1: 'bicycle',
    2: 'car',
    3: 'motorcycle',
    5: 'bus',
    7: 'truck',
}

# 类别名称到 ID 的映射
CLASS_NAME_TO_ID = {v: k for k, v in VEHICLE_CLASSES.items()}

# 可视化颜色
CLASS_COLORS = {
    'car': (0, 255, 0),        # 绿色
    'truck': (0, 0, 255),      # 红色
    'bus': (255, 0, 0),        # 蓝色
    'motorcycle': (255, 255, 0),  # 青色
    'bicycle': (255, 0, 255),  # 品红
}


class YOLOVehicleDetector:
    """
    YOLOv8 车辆检测器

    Parameters
    ----------
    model_size : str
        模型大小，可选 'n', 's', 'm', 'l', 'x'
    confidence : float
        置信度阈值
    iou_threshold : float
        NMS IoU 阈值
    device : str
        推理设备 ('cpu', 'cuda', '0', '1', 等)
    logger : Optional[logging.Logger]
        日志记录器

    Example
    -------
    >>> detector = YOLOVehicleDetector(model_size='s')
    >>> results = detector.detect('image.jpg')
    >>> detector.visualize('image.jpg', results, 'output.jpg')
    """

    # 预训练模型 URL
    MODEL_URLS = {
        'n': 'https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt',
        's': 'https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8s.pt',
        'm': 'https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8m.pt',
        'l': 'https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8l.pt',
        'x': 'https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8x.pt',
    }

    # 模型性能参考
    MODEL_INFO = {
        'n': {'size': '6.2 MB', 'mAP': 37.3, 'speed': '极快'},
        's': {'size': '21.5 MB', 'mAP': 44.9, 'speed': '快'},
        'm': {'size': '49.7 MB', 'mAP': 50.2, 'speed': '中等'},
        'l': {'size': '83.7 MB', 'mAP': 52.9, 'speed': '较慢'},
        'x': {'size': '130.5 MB', 'mAP': 53.9, 'speed': '慢'},
    }

    def __init__(
        self,
        model_size: str = 's',
        confidence: float = 0.5,
        iou_threshold: float = 0.45,
        device: str = '',
        logger: Optional[logging.Logger] = None,
    ):
        self.logger = logger or logging.getLogger(__name__)

        # 检查依赖
        if not YOLO_AVAILABLE:
            raise ImportError(
                "请安装 ultralytics 包: pip install ultralytics"
            )

        # 验证模型大小
        if model_size not in self.MODEL_URLS:
            raise ValueError(
                f"不支持的模型大小: {model_size}，"
                f"可选: {list(self.MODEL_URLS.keys())}"
            )

        self.model_size = model_size
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.device = device

        # 加载模型
        self._load_model()

    def _load_model(self) -> None:
        """加载 YOLOv8 模型"""
        self.logger.info(f"加载 YOLOv8{self.model_size} 模型...")

        # 首次使用会自动下载预训练权重
        model_name = f"yolov8{self.model_size}.pt"
        self.model = YOLO(model_name)

        # 设置设备
        if self.device:
            self.model.to(self.device)

        # 获取模型信息
        info = self.MODEL_INFO.get(self.model_size, {})
        self.logger.info(
            f"模型加载完成 - "
            f"大小: {info.get('size', 'N/A')}, "
            f"mAP: {info.get('mAP', 'N/A')}, "
            f"速度: {info.get('speed', 'N/A')}"
        )

    def detect(
        self,
        source: Any,
        vehicle_only: bool = True,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        执行目标检测

        Parameters
        ----------
        source : Any
            输入源，支持：
            - 图像路径 (str)
            - PIL Image
            - numpy 数组 (H, W, 3)
            - 图像路径列表
            - 视频路径
            - 摄像头索引 (int)
        vehicle_only : bool
            是否只返回车辆类别
        **kwargs
            传递给 model() 的其他参数

        Returns
        -------
        List[Dict[str, Any]]
            检测结果列表，每个字典包含：
            - boxes: 边界框 [[x1, y1, x2, y2], ...]
            - scores: 置信度分数
            - classes: 类别 ID
            - class_names: 类别名称
            - num_detections: 检测数量
        """
        # 执行推理
        results = self.model(
            source,
            conf=self.confidence,
            iou=self.iou_threshold,
            verbose=False,
            **kwargs
        )

        # 解析结果
        all_detections = []

        for result in results:
            boxes = result.boxes

            if boxes is None or len(boxes) == 0:
                all_detections.append({
                    'boxes': [],
                    'scores': [],
                    'classes': [],
                    'class_names': [],
                    'num_detections': 0,
                })
                continue

            # 提取检测结果
            det_boxes = boxes.xyxy.cpu().numpy().tolist()
            det_scores = boxes.conf.cpu().numpy().tolist()
            det_classes = boxes.cls.cpu().numpy().astype(int).tolist()
            det_names = [result.names[c] for c in det_classes]

            # 过滤车辆类别
            if vehicle_only:
                vehicle_mask = [c in VEHICLE_CLASSES for c in det_classes]
                det_boxes = [b for b, m in zip(det_boxes, vehicle_mask) if m]
                det_scores = [s for s, m in zip(det_scores, vehicle_mask) if m]
                det_classes = [c for c, m in zip(det_classes, vehicle_mask) if m]
                det_names = [n for n, m in zip(det_names, vehicle_mask) if m]

            all_detections.append({
                'boxes': det_boxes,
                'scores': det_scores,
                'classes': det_classes,
                'class_names': det_names,
                'num_detections': len(det_boxes),
            })

        return all_detections

    def detect_image(
        self,
        image_path: str,
        vehicle_only: bool = True,
    ) -> Dict[str, Any]:
        """
        检测单张图像

        Parameters
        ----------
        image_path : str
            图像文件路径
        vehicle_only : bool
            是否只返回车辆类别

        Returns
        -------
        Dict[str, Any]
            检测结果
        """
        results = self.detect(image_path, vehicle_only=vehicle_only)
        return results[0] if results else {}

    def detect_video(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        vehicle_only: bool = True,
        show: bool = False,
    ) -> None:
        """
        检测视频

        Parameters
        ----------
        video_path : str
            视频文件路径
        output_path : Optional[str]
            输出视频路径
        vehicle_only : bool
            是否只返回车辆类别
        show : bool
            是否显示实时预览
        """
        self.logger.info(f"处理视频: {video_path}")

        # 使用 YOLO 的内置视频处理
        results = self.model(
            video_path,
            conf=self.confidence,
            iou=self.iou_threshold,
            stream=True,
            verbose=False,
        )

        # 获取视频信息
        cap = cv2.VideoCapture(video_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        # 创建视频写入器 - 使用 H.264 编码确保浏览器兼容
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'avc1')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            if not writer.isOpened():
                # fallback to mp4v if avc1 not available
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        # 处理每一帧
        frame_count = 0
        for result in results:
            frame_count += 1

            # 获取绘制了检测框的图像
            annotated_frame = result.plot()

            # 过滤车辆类别
            if vehicle_only and result.boxes is not None:
                # 重新绘制只包含车辆的框
                annotated_frame = result.orig_img.copy()
                for box in result.boxes:
                    cls_id = int(box.cls[0])
                    if cls_id in VEHICLE_CLASSES:
                        # 绘制边界框
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf = float(box.conf[0])
                        cls_name = result.names[cls_id]
                        color = CLASS_COLORS.get(cls_name, (0, 255, 0))

                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                        label = f"{cls_name}: {conf:.2f}"
                        cv2.putText(
                            annotated_frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
                        )

            # 保存帧
            if writer:
                writer.write(annotated_frame)

            # 显示预览
            if show:
                cv2.imshow('YOLOv8 Detection', annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            if frame_count % 100 == 0:
                self.logger.info(f"已处理 {frame_count} 帧")

        # 释放资源
        if writer:
            writer.release()
        if show:
            cv2.destroyAllWindows()

        self.logger.info(f"视频处理完成，共 {frame_count} 帧")

    def visualize(
        self,
        image_path: str,
        detection: Optional[Dict[str, Any]] = None,
        output_path: Optional[str] = None,
        show: bool = False,
    ) -> np.ndarray:
        """
        可视化检测结果

        Parameters
        ----------
        image_path : str
            图像文件路径
        detection : Optional[Dict[str, Any]]
            检测结果（如果为 None 则重新检测）
        output_path : Optional[str]
            输出图像路径
        show : bool
            是否显示图像

        Returns
        -------
        np.ndarray
            绘制了检测框的图像
        """
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"无法读取图像: {image_path}")

        # 如果没有检测结果，执行检测
        if detection is None:
            detection = self.detect_image(image_path)

        # 绘制检测框
        vis_image = image.copy()

        for i in range(detection.get('num_detections', 0)):
            box = detection['boxes'][i]
            score = detection['scores'][i]
            class_name = detection['class_names'][i]

            x1, y1, x2, y2 = map(int, box)
            color = CLASS_COLORS.get(class_name, (0, 255, 0))

            # 绘制边界框
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)

            # 绘制标签背景
            label = f"{class_name}: {score:.2f}"
            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            cv2.rectangle(
                vis_image,
                (x1, y1 - text_h - baseline - 5),
                (x1 + text_w, y1),
                color,
                -1
            )

            # 绘制标签文字
            cv2.putText(
                vis_image,
                label,
                (x1, y1 - baseline - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

        # 保存图像
        if output_path:
            os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
            cv2.imwrite(output_path, vis_image)

        # 显示图像
        if show:
            cv2.imshow('Detection', vis_image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        return vis_image

    def export_model(
        self,
        format: str = 'onnx',
        **kwargs
    ) -> str:
        """
        导出模型到其他格式

        Parameters
        ----------
        format : str
            导出格式，支持: 'onnx', 'torchscript', 'tflite', 'pb', 'coreml', 等
        **kwargs
            传递给 model.export() 的其他参数

        Returns
        -------
        str
            导出文件路径
        """
        self.logger.info(f"导出模型到 {format} 格式...")
        path = self.model.export(format=format, **kwargs)
        self.logger.info(f"模型已导出: {path}")
        return path

    @staticmethod
    def list_models() -> None:
        """打印可用的模型信息"""
        print("\n可用的 YOLOv8 预训练模型:")
        print("-" * 60)
        print(f"{'模型':10s} {'大小':12s} {'mAP':8s} {'速度':10s}")
        print("-" * 60)

        for size, info in YOLOVehicleDetector.MODEL_INFO.items():
            print(
                f"yolov8{size:5s} "
                f"{info['size']:12s} "
                f"{info['mAP']:8.1f} "
                f"{info['speed']:10s}"
            )

        print("-" * 60)
        print("\n使用方法:")
        print("  detector = YOLOVehicleDetector(model_size='s')")
        print("\n推荐:")
        print("  - 实时检测/边缘设备: yolov8n (最快)")
        print("  - 平衡性能: yolov8s 或 yolov8m (推荐)")
        print("  - 最高精度: yolov8x (最慢)")


class YOLOModelManager:
    """
    YOLO 模型管理器

    提供模型下载、缓存管理等功能。

    Parameters
    ----------
    cache_dir : str
        模型缓存目录
    logger : Optional[logging.Logger]
        日志记录器
    """

    def __init__(
        self,
        cache_dir: str = 'models/yolo',
        logger: Optional[logging.Logger] = None,
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger or logging.getLogger(__name__)

    def download_model(
        self,
        model_size: str = 's',
        force: bool = False,
    ) -> str:
        """
        下载预训练模型

        Parameters
        ----------
        model_size : str
            模型大小
        force : bool
            是否强制重新下载

        Returns
        -------
        str
            模型文件路径
        """
        model_name = f"yolov8{model_size}.pt"
        model_path = self.cache_dir / model_name

        if model_path.exists() and not force:
            self.logger.info(f"模型已存在: {model_path}")
            return str(model_path)

        self.logger.info(f"下载模型: {model_name}...")

        # 使用 ultralytics 下载
        from ultralytics import YOLO
        model = YOLO(model_name)
        # 模型会被自动下载到当前目录

        # 移动到缓存目录
        if Path(model_name).exists():
            import shutil
            shutil.move(model_name, model_path)

        self.logger.info(f"模型下载完成: {model_path}")
        return str(model_path)

    def list_cached_models(self) -> List[str]:
        """列出已缓存的模型"""
        models = list(self.cache_dir.glob('*.pt'))
        return [str(m) for m in models]

    def clear_cache(self) -> None:
        """清除模型缓存"""
        import shutil
        if self.cache_dir.exists():
            shutil.rmtree(self.cache_dir)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self.logger.info("模型缓存已清除")
