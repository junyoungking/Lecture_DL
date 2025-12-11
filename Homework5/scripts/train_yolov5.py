import os
import sys
import yaml
import time
import random
import shutil
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter

# ✅ YOLOv5 경로 추가
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'yolov5')))
from train import run as train_yolo
from val import run as val_yolo



def load_config(yaml_path):
    with open(yaml_path, 'r') as f:
        return yaml.safe_load(f)

def set_seed(seed):
    import torch
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

def main():
    config_path = '../config/yolo.yaml'

    params = load_config(config_path)

    seed = params.get('random_seed', 42)
    set_seed(seed)

    batch = params.get('batch_size', 32)
    lr = params.get('lr', 0.01)
    weight_decay = params.get('l2_reg_lambda', 5e-4)
    epochs = params.get('max_epochs', 50)
    imgsz = params.get('imgsz', 416)

    timestamp = str(int(time.time()))
    run_dir = os.path.abspath(os.path.join("runs", timestamp))
    weights_dir = os.path.join(run_dir, "checkpoints")
    summaries_dir = os.path.join(run_dir, "summaries")

    os.makedirs(weights_dir, exist_ok=True)
    os.makedirs(summaries_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=summaries_dir)

    print("📦 YOLOv5 Training 시작")
    start = time.time()

    # 훈련
    train_yolo(
        data=config_path,
        epochs=epochs,
        batch_size=batch,
        imgsz=imgsz,
        lr0=lr,
        weight_decay=weight_decay,
        weights='yolov5s.pt',
        project='runs',
        name=timestamp,
        exist_ok=True,
        save_dir=run_dir,
        cache=True,
        val=True,  # ✅ validation 다시 활성화
        mosaic=0.0,
        copy_paste=0.0,
        auto_augment=None,
        erasing=0.0,
        save_period=-1,
        save=True
    )

    # ✅ best.pt를 checkpoints 디렉토리에 복사
    best_src = os.path.join(run_dir, 'weights', 'best.pt')
    best_dst = os.path.join(weights_dir, 'best.pt')
    if os.path.exists(best_src):
        shutil.copy(best_src, best_dst)
        print(f"✅ best.pt 복사 완료 → {best_dst}")
    else:
        print("❌ best.pt가 저장되지 않았습니다. 훈련이 실패했거나 early stopping이 작동하지 않았을 수 있습니다.")

    # ✅ TensorBoard 로그 복사
    for fname in os.listdir(run_dir):
        if fname.startswith("events.out.tfevents"):
            src_event = os.path.join(run_dir, fname)
            dst_event = os.path.join(summaries_dir, fname)
            shutil.copy(src_event, dst_event)
            print(f"✅ TensorBoard 로그 복사 완료 → {dst_event}")

    # ✅ 추가: 평가용 경로 지정
    weights_path = os.path.join(weights_dir, 'best.pt')

    print("✅ 훈련 완료. Validation 평가 시작...")

    metrics = val_yolo(
        data=config_path,
        weights=weights_path,
        imgsz=imgsz,
        save_json=True,
        conf_thres=0.001
    )
    # metrics에서 mAP@0.5 추출
    map50 = metrics.box.map50 if hasattr(metrics, "box") else None
    if map50 is not None:
        writer.add_scalar("Val/mAP@0.5", map50, 0)
        print(f"📈 Validation mAP@0.5: {map50:.4f}")

    writer.close()


    # 필요 없는 파일 정리 (summaries, weights, checkpoints만 남김)
    for item in os.listdir(run_dir):
        if item not in ["checkpoints", "summaries"]:
            item_path = os.path.join(run_dir, item)
            try:
                if os.path.isfile(item_path):
                    os.remove(item_path)
                elif os.path.isdir(item_path):
                    shutil.rmtree(item_path)
            except Exception as e:
                print(f"❗ {item_path} 삭제 실패: {e}")

    print(f"🕒 전체 소요 시간: {(time.time() - start)/60:.2f}분")
    print(f"📁 최종 저장 위치: {run_dir}")

if __name__ == "__main__":
    main()
