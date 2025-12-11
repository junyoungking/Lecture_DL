import os
import sys
from pathlib import Path
import time
# ✅ yolov5 경로를 sys.path에 추가
FILE = Path(__file__).resolve()
ROOT = FILE.parents[1] / 'yolov5'  # Homework5/yolov5
sys.path.insert(0, str(ROOT))

from detect import run as yolo_detect  # yolov5/detect.py 사용

def main():
    # ✅ timestamp만 바꾸면 됩니다
    timestamp = "1746526957"
    weights_path = os.path.join("runs", timestamp, "checkpoints", "best.pt")

    # ✅ 추론할 이미지 또는 디렉토리
    source_path = r"C:\Users\kojy1\PycharmProjects\PythonProject\Homework5\KakaoTalk_20250506_192506850.jpg"


    print(f"📂 Inference using weights: {weights_path}")
    start_time = time.time()
    yolo_detect(
        weights=weights_path,
        source=source_path,
        imgsz=(416,416),
        conf_thres=0.25,
        iou_thres=0.45,
        max_det=1000,
        device='0' if os.environ.get('CUDA_VISIBLE_DEVICES') else 'cpu',
        save_txt=False,
        save_conf=False,
        save_crop=False,
        nosave=False,
        project='runs/infer',
        name=timestamp,
        exist_ok=True,
        line_thickness=2,
        hide_labels=False,
        hide_conf=False
    )
    print((time.time() - start_time) / 60 )
    print(f"✅ Inference results saved to: runs/infer/{timestamp}")

if __name__ == "__main__":
    main()
