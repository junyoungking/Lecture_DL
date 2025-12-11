import os
import sys
import yaml
import time
from ultralytics import YOLO
from PIL import Image
import matplotlib.pyplot as plt

def plot_prediction(image_path, results, conf_thresh=0.5):
    image = Image.open(image_path).convert("RGB")
    plt.figure(figsize=(8, 6))
    plt.imshow(image)
    ax = plt.gca()

    names = results.names
    for result in results:
        boxes = result.boxes
        for box in boxes:
            if box.conf < conf_thresh:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls = int(box.cls[0])
            label = f"{names[cls]}: {box.conf[0]:.2f}"
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                       edgecolor='red', facecolor='none', linewidth=2))
            ax.text(x1, y1 - 5, label, color='white', fontsize=10,
                    bbox=dict(facecolor='red', alpha=0.5))
    plt.axis("off")
    plt.tight_layout()
    plt.show()

def main():
    if len(sys.argv) >= 2:
        yaml_path = sys.argv[1]
    else:
        yaml_path = './config/yolo.yaml'

    with open(yaml_path, 'r', encoding='utf-8') as f:
        params = yaml.safe_load(f)

    timestamp = "1745999501"  # 수정
    out_dir = os.path.abspath(os.path.join("runs", timestamp))
    model_path = os.path.join(out_dir, "checkpoints", "best.pt")
    test_image_dir = params['test']

    # 모델 로드
    model = YOLO(model_path)

    image_list = sorted(os.listdir(test_image_dir))
    print("📸 추론 대상 이미지 수:", len(image_list))

    start = time.time()
    for idx, image_file in enumerate(image_list):
        if not image_file.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        image_path = os.path.join(test_image_dir, image_file)
        print(f"\n[{idx+1}/{len(image_list)}] 이미지: {image_file}")
        results = model(image_path)
        plot_prediction(image_path, results)

    print(f"\n✅ 추론 완료. 총 시간: {(time.time() - start)/60:.2f} 분")

if __name__ == "__main__":
    main()
