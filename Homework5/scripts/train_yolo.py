import os
import yaml
import time
import random
from ultralytics import YOLO
from torch.utils.tensorboard import SummaryWriter

def load_config(yaml_path):
    with open(yaml_path, 'r') as f:
        params = yaml.safe_load(f)
    return params

def set_seed(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    import torch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def print_dataset_info(image_dir):
    img_files = [f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png'))]
    print(f"{image_dir} 이미지 개수: {len(img_files)}")

def main():
    config_path = '../config/yolo.yaml'
    params = load_config(config_path)

    train_dir = params['train']
    val_dir = params['val']
    test_dir = params.get('test', None)

    set_seed(params.get('random_seed', 42))

    batch_size = params.get('batch_size', 16)
    lr = params.get('lr', 0.01)
    momentum = params.get('momentum', 0.9)
    weight_decay = params.get('l2_reg_lambda', 5e-4)
    max_epochs = params.get('max_epochs', 50)

    print_dataset_info(train_dir)
    print_dataset_info(val_dir)

    timestamp = str(int(time.time()))
    out_dir = os.path.abspath(os.path.join("runs", timestamp))
    checkpoints_dir = os.path.join(out_dir, 'checkpoints')
    summaries_dir = os.path.join(out_dir, 'summaries')
    os.makedirs(checkpoints_dir, exist_ok=True)
    os.makedirs(summaries_dir, exist_ok=True)

    writer = SummaryWriter(log_dir=summaries_dir)

    model = YOLO('yolov5s.pt')  # yolov5s.pt 도 가능
    best_val_map = 0.0

    print("========================================")
    print("Start training...")
    start_time = time.time()

    for epoch in range(max_epochs):
        print(f"\n[EPOCH {epoch + 1}/{max_epochs}] 시작")
        model.train(
            data=config_path,
            epochs=1,
            batch=batch_size,
            imgsz=640,
            lr0=lr,
            weight_decay=weight_decay,
            project='runs',
            name=timestamp,
            exist_ok=True,
            verbose=False,
            plots=False,
            val=True,
        )

        val_metrics = model.val()
        val_map = val_metrics.box.map50

        print(f"[EPOCH {epoch + 1}] validation mAP@0.5: {val_map:.4f}")
        writer.add_scalar("Val/mAP@0.5", val_map, epoch)

        if val_map > best_val_map:
            best_val_map = val_map
            best_path = os.path.join(checkpoints_dir, "best.pt")
            model.save(best_path)
            print(f"✅ Best model saved at {best_path}")

        total_minutes = (time.time() - start_time) / 60
        print(f"\nTraining complete in {total_minutes:.2f} minutes")

    for f in os.listdir(out_dir):
        if f not in ["summaries", "checkpoints"]:
            path = os.path.join(out_dir, f)
            if os.path.isfile(path):
                os.remove(path)
            elif os.path.isdir(path):
                import shutil
                shutil.rmtree(path)

if __name__ == "__main__":
    main()
