import os
import sys
import yaml
from ultralytics import YOLO
from tqdm import tqdm

def main():
    # YAML 설정 불러오기
    if len(sys.argv) >= 2:
        params_filename = sys.argv[1]
    else:
        params_filename = "../config/yolo.yaml"

    with open(params_filename, 'r', encoding="UTF-8") as f:
        params = yaml.safe_load(f)

    # 경로 설정
    timestamp = "1745999857"  # 수정 필요
    out_dir = os.path.abspath(os.path.join("runs", timestamp))
    model_path = os.path.join(out_dir, "checkpoints", "best.pt")

    # YOLO 모델 로드
    model = YOLO(model_path)

    # 평가 수행
    print("📊 모델 평가 시작...")
    results = model.val(
        data=params_filename,  # 이게 yolo.yaml 경로
        split='test',          # test split 평가
        save_json=True         # COCO format metric 저장 가능
    )

    # 결과 출력
    print("\n📌 YOLO 평가 결과:")
    print(f"mAP@0.5: {results.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {results.box.map:.4f}")
    print(f"Precision: {results.box.mp:.4f}")
    print(f"Recall: {results.box.mr:.4f}")

if __name__ == "__main__":
    main()
