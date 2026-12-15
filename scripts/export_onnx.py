"""Export your YOLO weights to ONNX for small servers (no PyTorch needed there).

    python scripts/export_onnx.py models/bestfootball.pt          # 736 x 1280 input
    python scripts/export_onnx.py models/bestfootball.pt 960      # 544 x 960 input

writes models/bestfootball-<width>.onnx for a 16:9 frame at that width. The repo ships the
960 one for Render's free plan: it needs about 60 MB less memory and is 2.4 times faster than
1280, at the cost of the smallest, farthest players. Needs the vision extra (Ultralytics).
"""

import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

src = Path(sys.argv[1] if len(sys.argv) > 1 else "models/bestfootball.pt")
width = int(sys.argv[2]) if len(sys.argv) > 2 else 1280
height = round(width * 9 / 16 / 32 + 0.49) * 32  # 16:9, rounded up to the model's stride of 32
out = Path(YOLO(str(src)).export(format="onnx", imgsz=(height, width), opset=12, simplify=True, dynamic=False))
dest = src.with_name(f"{src.stem}-{width}.onnx")
shutil.move(out, dest)
print(dest, f"{height} x {width}", f"{dest.stat().st_size / 1e6:.1f} MB")
