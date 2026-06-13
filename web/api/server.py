"""
FastAPI 后端服务 - YOLO 车辆检测

核心功能：
- 图片检测
- 视频检测
- 摄像头实时检测（WebSocket）
"""

import os
import sys
import uuid
import json
import asyncio
import logging
import base64
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
from collections import deque

from fastapi import FastAPI, UploadFile, File, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

import cv2
import numpy as np

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ==================== 配置 ====================

app = FastAPI(title="YOLO 车辆检测系统", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("YOLODetection")

# ==================== 全局状态 ====================

detector = None
detector_lock = asyncio.Lock()

# 摄像头管理
camera_sessions: Dict[str, dict] = {}


class DetectRequest(BaseModel):
    threshold: float = 0.5
    model_size: str = "s"
    vehicle_only: bool = True


def get_detector(model_size: str = "s", confidence: float = 0.5):
    """获取或创建检测器"""
    global detector
    from vehicle_detection.yolo_model import YOLOVehicleDetector

    if detector is None or detector.model_size != model_size or detector.confidence != confidence:
        detector = YOLOVehicleDetector(
            model_size=model_size,
            confidence=confidence,
        )
    return detector


# ==================== API 接口 ====================

@app.get("/api/status")
async def get_status():
    """获取系统状态"""
    return {
        "status": "running",
        "device": "cuda" if __import__('torch').cuda.is_available() else "cpu",
        "model_loaded": detector is not None,
    }


@app.get("/api/models")
async def list_models():
    """列出可用模型"""
    return {
        "models": [
            {"name": "YOLOv8n", "size": "n", "mAP": 37.3, "speed": "极快"},
            {"name": "YOLOv8s", "size": "s", "mAP": 44.9, "speed": "快"},
            {"name": "YOLOv8m", "size": "m", "mAP": 50.2, "speed": "中等"},
            {"name": "YOLOv8l", "size": "l", "mAP": 52.9, "speed": "较慢"},
            {"name": "YOLOv8x", "size": "x", "mAP": 53.9, "speed": "慢"},
        ]
    }


@app.post("/api/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    threshold: float = 0.5,
    model_size: str = "s",
    vehicle_only: bool = True,
):
    """上传图片进行检测"""
    # 保存上传的图片
    upload_dir = PROJECT_ROOT / "runs" / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    file_path = upload_dir / file.filename
    content = await file.read()
    with open(file_path, "wb") as f:
        f.write(content)

    try:
        det = get_detector(model_size, threshold)
        result = det.detect_image(str(file_path), vehicle_only=vehicle_only)

        # 生成可视化结果
        vis_dir = PROJECT_ROOT / "runs" / "detection"
        vis_dir.mkdir(parents=True, exist_ok=True)
        vis_path = vis_dir / f"{Path(file.filename).stem}_det.jpg"
        det.visualize(str(file_path), result, str(vis_path))

        return {
            "success": True,
            "result": result,
            "vis_url": f"/api/image/runs/detection/{vis_path.name}",
            "original_url": f"/api/image/runs/uploads/{file.filename}",
        }
    except Exception as e:
        logger.error(f"检测失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/detect/video")
async def detect_video(
    file: UploadFile = File(...),
    threshold: float = 0.5,
    model_size: str = "s",
    vehicle_only: bool = True,
):
    """上传视频进行检测"""
    upload_dir = PROJECT_ROOT / "runs" / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    file_path = upload_dir / file.filename
    content = await file.read()
    with open(file_path, "wb") as f:
        f.write(content)

    output_dir = PROJECT_ROOT / "runs" / "detection"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{Path(file.filename).stem}_det.mp4"

    try:
        det = get_detector(model_size, threshold)
        det.detect_video(
            str(file_path),
            output_path=str(output_path),
            vehicle_only=vehicle_only,
            show=False,
        )

        return {
            "success": True,
            "video_url": f"/api/video/runs/detection/{output_path.name}",
            "original_url": f"/api/video/runs/uploads/{file.filename}",
        }
    except Exception as e:
        logger.error(f"视频检测失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/image/{path:path}")
async def get_image(path: str):
    """获取图片文件"""
    file_path = PROJECT_ROOT / path
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="文件不存在")
    return FileResponse(file_path)


@app.get("/api/video/{path:path}")
async def get_video(path: str):
    """获取视频文件"""
    file_path = PROJECT_ROOT / path
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="文件不存在")
    return FileResponse(file_path, media_type="video/mp4")


@app.get("/api/video/download/{path:path}")
async def download_video(path: str):
    """下载视频文件"""
    file_path = PROJECT_ROOT / path
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="文件不存在")
    filename = Path(path).name
    return FileResponse(
        file_path,
        media_type="video/mp4",
        filename=filename,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.websocket("/ws/camera/{session_id}")
async def camera_ws(websocket: WebSocket, session_id: str):
    """摄像头实时检测 WebSocket"""
    await websocket.accept()

    # 创建摄像头会话
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        await websocket.send_json({"error": "无法打开摄像头"})
        await websocket.close()
        return

    camera_sessions[session_id] = {"cap": cap, "running": True}

    try:
        # 接收配置
        config_msg = await websocket.receive_json()
        model_size = config_msg.get("model_size", "s")
        threshold = config_msg.get("threshold", 0.5)
        vehicle_only = config_msg.get("vehicle_only", True)

        det = get_detector(model_size, threshold)

        while camera_sessions[session_id]["running"]:
            ret, frame = cap.read()
            if not ret:
                break

            # YOLO 检测
            results = det.model(frame, conf=threshold, verbose=False)

            # 绘制检测框
            annotated = frame.copy()
            detections = []

            for result in results:
                if result.boxes is not None:
                    for box in result.boxes:
                        cls_id = int(box.cls[0])
                        if vehicle_only and cls_id not in {1, 2, 3, 5, 7}:
                            continue

                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf = float(box.conf[0])
                        cls_name = result.names[cls_id]

                        from vehicle_detection.yolo_model import CLASS_COLORS
                        color = CLASS_COLORS.get(cls_name, (0, 255, 0))
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                        label = f"{cls_name}: {conf:.2f}"
                        cv2.putText(annotated, label, (x1, y1 - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                        detections.append({
                            "class": cls_name,
                            "confidence": round(conf, 3),
                            "box": [x1, y1, x2, y2],
                        })

            # 编码为 JPEG
            _, buffer = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
            frame_base64 = base64.b64encode(buffer).decode('utf-8')

            # 发送帧和检测结果
            await websocket.send_json({
                "frame": frame_base64,
                "detections": detections,
                "count": len(detections),
            })

            await asyncio.sleep(0.03)  # ~30fps

    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"摄像头错误: {e}")
    finally:
        cap.release()
        if session_id in camera_sessions:
            del camera_sessions[session_id]


@app.post("/api/camera/stop/{session_id}")
async def stop_camera(session_id: str):
    """停止摄像头会话"""
    if session_id in camera_sessions:
        camera_sessions[session_id]["running"] = False
        return {"success": True}
    return {"success": False, "message": "会话不存在"}


# ==================== 静态文件服务 ====================

frontend_dist = PROJECT_ROOT / "web" / "frontend" / "dist"
if frontend_dist.exists():
    app.mount("/assets", StaticFiles(directory=str(frontend_dist / "assets")), name="assets")

    @app.get("/{full_path:path}")
    async def serve_frontend(full_path: str):
        """前端路由兜底"""
        file_path = frontend_dist / full_path
        if file_path.exists() and file_path.is_file():
            return FileResponse(file_path)
        return FileResponse(frontend_dist / "index.html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
