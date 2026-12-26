import sys
from pathlib import Path

import cv2

cv2.setNumThreads(1)  # 几个测试一起跑的时候，不要互相抢

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
