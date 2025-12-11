import os
import sys
from pathlib import Path

# 현재 파일 위치: Homework5/scripts/eval_yolov5.py
FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]  # Homework5/
YOLOV5_PATH = ROOT / 'yolov5'

# yolov5 폴더를 sys.path에 추가
sys.path.insert(0, str(YOLOV5_PATH))

# yolov5/val.py 임포트
from val import run as val_yolo

def main():
    print("YOLOv5 evaluation 시작")

    timestamp = "1746508531"
    weight_path = ROOT /"scripts"/ "runs" / timestamp / "checkpoints" / "best.pt"
    config_path = ROOT / "config" / "yolo.yaml"

    if not weight_path.exists():
        raise FileNotFoundError(f"best.pt not found at {weight_path}")

    print(f"📂 Evaluating best model from: {weight_path}")

    result = val_yolo(
        data=str(config_path),
        weights=str(weight_path),
        imgsz=416,
        save_json=False,
        save_hybrid=False,
        save_txt=False,
        save_conf=False,
        save_dir=ROOT / "eval_temp"
    )

    if isinstance(result, tuple) and len(result) == 3:
        metrics, _, _ = result
        if isinstance(metrics, tuple) and len(metrics) == 4:
            mp, mr, map50, map = metrics
            print(f"\n📊 Precision: {mp:.4f}, Recall: {mr:.4f}")
            print(f"📈 mAP@0.5: {map50:.4f}, mAP@0.5:0.95: {map:.4f}")
        else:
            print("❌ metrics 구조가 예상과 다릅니다.")
    else:
        print("❌ val_yolo() 반환 구조가 예상과 다릅니다.")

if __name__ == "__main__":
    main()
