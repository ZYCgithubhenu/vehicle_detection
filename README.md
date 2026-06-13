# 车辆检测系统

基于 YOLOv8 的车辆目标检测系统，提供 Web 界面和命令行工具。

## 功能特性

- 图片检测：上传图片，返回检测结果和可视化图
- 视频检测：上传视频，生成带检测框的输出视频
- 摄像头检测：实时摄像头画面检测
- 多模型支持：YOLOv8n/s/m/l/x 五种模型可选
- 车辆过滤：只检测车辆类别（car, truck, bus, motorcycle, bicycle）

## 环境要求

- Python 3.8+
- CUDA（可选，用于 GPU 加速）

## 快速开始

### 1. 安装依赖

```bash
# 创建虚拟环境
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# 安装依赖
pip install -r requirements.txt
```

### 2. 启动 Web 服务

**方式一：双击启动**
```
双击 启动.bat
```

**方式二：命令行启动**
```bash
python -m web.launch
```

启动后浏览器会自动打开 http://localhost:8000

### 3. 命令行使用

```bash
# 图片检测
python run_yolo.py --image test.jpg

# 目录批量检测
python run_yolo.py --dir images/

# 视频检测
python run_yolo.py --video input.mp4

# 摄像头检测
python run_yolo.py --camera

# 查看可用模型
python run_yolo.py --list-models
```

## 项目结构

```
vehicle_detection/
├── vehicle_detection/       # 核心代码
│   ├── __init__.py
│   └── yolo_model.py        # YOLO 检测器
├── web/                     # Web 服务
│   ├── api/server.py        # FastAPI 后端
│   ├── frontend/            # Vue 前端
│   └── launch.py            # 启动脚本
├── tools/
│   └── infer_yolo.py        # 命令行推理工具
├── run_yolo.py              # 命令行入口
├── 启动.bat                  # 一键启动
├── requirements.txt         # 依赖列表
└── README.md
```

## 模型说明

| 模型 | 大小 | mAP | 速度 | 适用场景 |
|------|------|-----|------|----------|
| YOLOv8n | 6.2 MB | 37.3 | 极快 | 边缘设备/实时 |
| YOLOv8s | 21.5 MB | 44.9 | 快 | 推荐默认 |
| YOLOv8m | 49.7 MB | 50.2 | 中等 | 平衡选择 |
| YOLOv8l | 83.7 MB | 52.9 | 较慢 | 高精度 |
| YOLOv8x | 130.5 MB | 53.9 | 慢 | 最高精度 |

首次使用会自动下载预训练权重。

## API 接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/status` | GET | 系统状态 |
| `/api/models` | GET | 可用模型列表 |
| `/api/detect/image` | POST | 图片检测 |
| `/api/detect/video` | POST | 视频检测 |
| `/api/video/{path}` | GET | 获取视频文件 |
| `/api/video/download/{path}` | GET | 下载视频文件 |

## 常见问题

**Q: 如何切换模型？**
在 Web 界面选择模型，或命令行使用 `--model-size` 参数。

**Q: GPU 不可用？**
安装 CUDA 版本的 PyTorch：
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

**Q: 视频检测很慢？**
使用较小的模型（n 或 s），或使用 GPU 加速。

## 许可证

本项目仅供学习和研究使用。
