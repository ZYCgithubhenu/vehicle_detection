#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
YOLOv8 车辆检测 - 命令行入口
"""

import subprocess
import sys
import os


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)

    cmd = [sys.executable, "tools/infer_yolo.py"] + sys.argv[1:]

    try:
        result = subprocess.run(cmd, check=True)
        return result.returncode
    except subprocess.CalledProcessError as e:
        return e.returncode
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
