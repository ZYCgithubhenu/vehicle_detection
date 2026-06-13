"""
一键启动脚本

启动 FastAPI 后端服务并自动打开浏览器
"""

import os
import sys
import webbrowser
import threading
import time
from pathlib import Path

# 确保在项目根目录运行
PROJECT_ROOT = Path(__file__).parent.parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))


def open_browser(port: int = 8000):
    """延迟打开浏览器"""
    time.sleep(2)
    url = f"http://localhost:{port}"
    print(f"\n{'='*60}")
    print(f"  车辆检测系统已启动")
    print(f"  访问地址: {url}")
    print(f"  按 Ctrl+C 停止服务")
    print(f"{'='*60}\n")
    webbrowser.open(url)


def main():
    """主函数"""
    import uvicorn

    port = int(os.environ.get("PORT", 8000))

    # 在后台线程中打开浏览器
    browser_thread = threading.Thread(target=open_browser, args=(port,), daemon=True)
    browser_thread.start()

    # 启动服务器
    uvicorn.run(
        "web.api.server:app",
        host="0.0.0.0",
        port=port,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
