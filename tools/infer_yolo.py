"""
YOLOv8 推理脚本

使用预训练 YOLOv8 模型进行车辆检测。
无需训练，直接使用预训练权重。
"""

import os
import sys
import argparse
import logging
import json
from pathlib import Path
from datetime import datetime

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from vehicle_detection.yolo_model import YOLOVehicleDetector, YOLOModelManager


def setup_logging() -> logging.Logger:
    """设置日志系统"""
    logger = logging.getLogger("YOLOVehicleDetection")
    logger.setLevel(logging.INFO)

    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    # 日志格式
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(formatter)

    logger.addHandler(console_handler)

    return logger


def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="YOLOv8 车辆检测推理",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 对单张图像推理
  python tools/infer_yolo.py --image test.jpg

  # 对目录中所有图像推理
  python tools/infer_yolo.py --dir images/

  # 使用更大的模型（更精确但更慢）
  python tools/infer_yolo.py --image test.jpg --model-size m

  # 调整置信度阈值
  python tools/infer_yolo.py --image test.jpg --threshold 0.3

  # 处理视频
  python tools/infer_yolo.py --video input.mp4 --output output.mp4

  # 查看可用模型
  python tools/infer_yolo.py --list-models
        """
    )

    # 输入源
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument(
        '--image',
        type=str,
        help='输入图像路径'
    )
    input_group.add_argument(
        '--dir',
        type=str,
        help='输入图像目录'
    )
    input_group.add_argument(
        '--video',
        type=str,
        help='输入视频路径'
    )
    input_group.add_argument(
        '--camera',
        action='store_true',
        help='使用摄像头实时检测'
    )
    input_group.add_argument(
        '--list-models',
        action='store_true',
        help='列出可用的预训练模型'
    )

    # 模型参数
    parser.add_argument(
        '--model-size',
        type=str,
        default='s',
        choices=['n', 's', 'm', 'l', 'x'],
        help='模型大小 (默认: s)'
    )
    parser.add_argument(
        '--threshold',
        type=float,
        default=0.5,
        help='置信度阈值 (默认: 0.5)'
    )
    parser.add_argument(
        '--iou-threshold',
        type=float,
        default=0.45,
        help='NMS IoU 阈值 (默认: 0.45)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='',
        help='推理设备 (默认: 自动选择)'
    )

    # 输出参数
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='输出路径'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='runs/yolo_inference',
        help='输出目录 (默认: runs/yolo_inference)'
    )
    parser.add_argument(
        '--no-vis',
        action='store_true',
        help='不保存可视化结果'
    )
    parser.add_argument(
        '--no-json',
        action='store_true',
        help='不保存 JSON 结果'
    )
    parser.add_argument(
        '--all-classes',
        action='store_true',
        help='检测所有类别（不只是车辆）'
    )

    return parser.parse_args()


def process_single_image(
    detector: YOLOVehicleDetector,
    image_path: str,
    output_dir: str,
    save_vis: bool = True,
    save_json: bool = True,
    vehicle_only: bool = True,
) -> dict:
    """
    处理单张图像

    Parameters
    ----------
    detector : YOLOVehicleDetector
        检测器
    image_path : str
        图像路径
    output_dir : str
        输出目录
    save_vis : bool
        是否保存可视化
    save_json : bool
        是否保存 JSON
    vehicle_only : bool
        是否只检测车辆

    Returns
    -------
    dict
        检测结果
    """
    # 执行检测
    result = detector.detect_image(image_path, vehicle_only=vehicle_only)

    # 保存可视化
    if save_vis:
        vis_dir = os.path.join(output_dir, 'vis')
        os.makedirs(vis_dir, exist_ok=True)
        image_name = Path(image_path).stem
        vis_path = os.path.join(vis_dir, f"{image_name}_det.jpg")
        detector.visualize(image_path, result, vis_path)

    # 保存 JSON
    if save_json:
        json_dir = os.path.join(output_dir, 'json')
        os.makedirs(json_dir, exist_ok=True)
        image_name = Path(image_path).stem
        json_path = os.path.join(json_dir, f"{image_name}.json")

        # 转换为可序列化格式
        save_result = {
            'image_path': str(image_path),
            'model_size': detector.model_size,
            'confidence_threshold': detector.confidence,
            **result,
        }

        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(save_result, f, indent=2, ensure_ascii=False)

    return result


def process_directory(
    detector: YOLOVehicleDetector,
    input_dir: str,
    output_dir: str,
    save_vis: bool = True,
    save_json: bool = True,
    vehicle_only: bool = True,
) -> list:
    """
    处理目录中的所有图像

    Parameters
    ----------
    detector : YOLOVehicleDetector
        检测器
    input_dir : str
        输入目录
    output_dir : str
        输出目录
    save_vis : bool
        是否保存可视化
    save_json : bool
        是否保存 JSON
    vehicle_only : bool
        是否只检测车辆

    Returns
    -------
    list
        所有检测结果
    """
    # 支持的图像格式
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

    # 查找所有图像
    input_path = Path(input_dir)
    image_files = [
        str(f) for f in input_path.rglob('*')
        if f.suffix.lower() in image_extensions
    ]

    print(f"找到 {len(image_files)} 张图像")

    # 处理每张图像
    all_results = []
    for i, image_path in enumerate(image_files, 1):
        try:
            result = process_single_image(
                detector,
                image_path,
                output_dir,
                save_vis,
                save_json,
                vehicle_only,
            )
            all_results.append(result)

            print(f"[{i}/{len(image_files)}] {Path(image_path).name}: "
                  f"{result['num_detections']} 个目标")

        except Exception as e:
            print(f"[{i}/{len(image_files)}] {Path(image_path).name}: 错误 - {e}")
            all_results.append({
                'image_path': image_path,
                'error': str(e),
            })

    return all_results


def create_summary(results: list) -> dict:
    """
    创建检测摘要

    Parameters
    ----------
    results : list
        检测结果列表

    Returns
    -------
    dict
        摘要信息
    """
    total_images = len(results)
    successful = [r for r in results if 'error' not in r]
    total_detections = sum(r.get('num_detections', 0) for r in successful)

    # 统计各类别
    class_counts = {}
    for result in successful:
        for class_name in result.get('class_names', []):
            class_counts[class_name] = class_counts.get(class_name, 0) + 1

    # 平均置信度
    all_scores = []
    for result in successful:
        all_scores.extend(result.get('scores', []))
    avg_score = sum(all_scores) / len(all_scores) if all_scores else 0

    return {
        'total_images': total_images,
        'successful_images': len(successful),
        'failed_images': total_images - len(successful),
        'total_detections': total_detections,
        'average_detections': total_detections / len(successful) if successful else 0,
        'class_distribution': class_counts,
        'average_confidence': avg_score,
    }


def main():
    """主函数"""
    # 解析参数
    args = parse_args()

    # 列出模型
    if args.list_models:
        YOLOVehicleDetector.list_models()
        return

    # 设置日志
    logger = setup_logging()

    print("=" * 60)
    print("  YOLOv8 车辆检测")
    print("=" * 60)

    try:
        # 创建检测器
        logger.info(f"初始化 YOLOv8{args.model_size} 模型...")
        detector = YOLOVehicleDetector(
            model_size=args.model_size,
            confidence=args.threshold,
            iou_threshold=args.iou_threshold,
            device=args.device,
            logger=logger,
        )

        # 创建输出目录
        output_dir = args.output_dir
        os.makedirs(output_dir, exist_ok=True)

        vehicle_only = not args.all_classes

        # 处理输入
        if args.image:
            # 单张图像
            print(f"\n处理图像: {args.image}")
            result = process_single_image(
                detector,
                args.image,
                output_dir,
                save_vis=not args.no_vis,
                save_json=not args.no_json,
                vehicle_only=vehicle_only,
            )

            print(f"\n检测结果: {result['num_detections']} 个目标")
            for i in range(result['num_detections']):
                print(
                    f"  - {result['class_names'][i]}: "
                    f"置信度 {result['scores'][i]:.3f}, "
                    f"位置 [{', '.join(f'{x:.0f}' for x in result['boxes'][i])}]"
                )

        elif args.dir:
            # 目录
            print(f"\n处理目录: {args.dir}")
            results = process_directory(
                detector,
                args.dir,
                output_dir,
                save_vis=not args.no_vis,
                save_json=not args.no_json,
                vehicle_only=vehicle_only,
            )

            # 创建摘要
            summary = create_summary(results)

            print("\n" + "=" * 40)
            print("检测摘要:")
            print(f"  总图像数: {summary['total_images']}")
            print(f"  成功处理: {summary['successful_images']}")
            print(f"  总检测数: {summary['total_detections']}")
            print(f"  平均每图: {summary['average_detections']:.1f}")
            print(f"  平均置信度: {summary['average_confidence']:.3f}")
            print("\n类别分布:")
            for cls, count in sorted(summary['class_distribution'].items()):
                print(f"    {cls}: {count}")

            # 保存摘要
            summary_path = os.path.join(output_dir, 'summary.json')
            with open(summary_path, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            print(f"\n摘要已保存: {summary_path}")

        elif args.video:
            # 视频
            print(f"\n处理视频: {args.video}")
            output_path = args.output or os.path.join(output_dir, 'output.mp4')
            detector.detect_video(
                args.video,
                output_path=output_path,
                vehicle_only=vehicle_only,
            )
            print(f"\n输出视频: {output_path}")

        elif args.camera:
            # 摄像头
            print("\n启动摄像头实时检测 (按 'q' 退出)")
            detector.detect_video(
                0,  # 摄像头索引
                vehicle_only=vehicle_only,
                show=True,
            )

        else:
            print("请指定输入源: --image, --dir, --video, 或 --camera")
            print("使用 --help 查看帮助")
            return 1

        print("\n处理完成！")
        print(f"输出目录: {output_dir}")

        return 0

    except ImportError as e:
        print(f"\n错误: {e}")
        print("\n请安装 ultralytics:")
        print("  pip install ultralytics")
        return 1

    except Exception as e:
        logger.error(f"处理失败: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
