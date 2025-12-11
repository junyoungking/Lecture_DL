import torch
import time
import os
import random
import sys
import yaml

import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

from DL_Lecture.models.mlp import MNIST_model

def main():

    if len(sys.argv) >= 2:
        params_filename = sys.argv[1]
        print(sys.argv)
    else:
        params_filename = '../config/mnist_mlp.yaml'

    with open(params_filename, 'r', encoding="UTF8") as f:
        params = yaml.safe_load(f)

    # 랜덤 시드 세팅
    if 'random_seed' in params:
        seed = params['random_seed']
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(device)
    torch.backends.cudnn.benchmark = True

    # 데이터 로드
    if params['task'] == "MNIST":
        # 파이토치에서 제공하는 MNIST dataset
        # transforms.ToTensor() img의 픽셀 값들을 tensor형태로 전처리
        mnist_train_val_dataset = torchvision.datasets.MNIST(root='./data', train=True, transform=transforms.ToTensor(),
                                                   download=True)

        # data 개수 확인
        print('The number of training data : ', len(mnist_train_val_dataset))
        train_dataset, val_dataset = torch.utils.data.random_split(mnist_train_val_dataset,
                                                                   [50000, 10000])  # 5만개의 데이터를 40000, 10000개로 나눈다.

        print('The number of training data : ', len(train_dataset))
        print('The number of validation data : ', len(val_dataset))

    elif params['task'] == "CIFAR10":
        pass

    # 배치 단위로 네트워크에 데이터를 넘겨주는 Data loader
    train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=params['batch_size'], shuffle=True)
    dev_loader = torch.utils.data.DataLoader(dataset=val_dataset, batch_size=params['batch_size'], shuffle=False)

    # 학습 모델 생성
    model = MNIST_model(params['dropout_rate']).to(device)  # 모델을 지정한 device로 올려줌

    criterion = nn.CrossEntropyLoss()
    # 모델의 파라미터들을 optimization
    optimizer = torch.optim.Adam(model.parameters(), lr=params['lr'], weight_decay=params['l2_reg_lambda'])  # model.parameters -> 가중치 w들을 의미

    timestamp = str(int(time.time()))
    out_dir = os.path.abspath((os.path.join(os.path.curdir, "runs", timestamp)))
    checkpoint_dir = os.path.abspath(os.path.join(out_dir, "checkpoints"))
    summary_dir = os.path.join(out_dir, "summaries")

    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)

    writer = SummaryWriter(summary_dir) # TensorBoard를 위한 초기화
     # training 시작
    start_time = time.time()
    highest_val_acc = 0
    global_steps = 0
    print('========================================')
    print("Start training...")
    # epoch 시작
    for epoch in range(params['max_epochs']):
        train_loss = 0
        train_correct_cnt = 0
        train_batch_cnt = 0
        # 정의 해논 model.train(0
        model.train()
        # train_loder 배치사이즈로 잘라노은 train data
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)


            optimizer.zero_grad()# iteration 마다 gradient를 0으로 초기화
            # 이미지의 최초 사이즈 (batch_size = 64,28,28)
            # view 차원 조정 mlp 모델에서는 784 길이의 벡터로 변형해서 입력 > (64,784)
            outputs = model.forward(x.view(-1, 28 * 28)) # 28 * 28 이미지를 784 features로 reshape 후 forward
            # outputs = activation적용 전 확률값 변경전 실수 값
            loss = criterion(outputs, y)# cross entropy loss 계산
            loss.backward()# 가중치 w에 대해 loss를 미분
            optimizer.step()# 가중치들을 업데이트

            train_loss += loss
            train_batch_cnt += 1

            _, top_pred = torch.topk(outputs, k=1, dim=-1)
            top_pred = top_pred.squeeze(dim=1)
            train_correct_cnt += int(torch.sum(top_pred == y))  # 맞춘 개수 카운트

            batch_total = y.size(0)
            batch_correct = int(torch.sum(top_pred == y))
            batch_acc = batch_correct / batch_total

            writer.add_scalar("Batch/Loss", loss.item(), global_steps)
            writer.add_scalar("Batch/Acc", batch_acc, global_steps)

            global_steps += 1
            if (global_steps) % 100 == 0:
                print('Epoch [{}], Step [{}], Loss: {:.4f}'.format(epoch+1, global_steps, loss.item()))

            #validation(for early stopping)
            val_interval = 100

            if global_steps % val_interval == 0:
                val_correct_cnt = 0
                val_loss = 0
                val_batch_cnt = 0
                with torch.no_grad():
                    for x, y in dev_loader:
                        x = x.to(device)
                        y = y.to(device)
                        outputs = model.forward(x.view(-1, 28 * 28))
                        loss = criterion(outputs, y)
                        val_loss += loss.item()
                        val_batch_cnt += 1
                        _, top_pred = torch.topk(outputs, k=1, dim=-1)
                        top_pred = top_pred.squeeze(dim=1)
                        val_correct_cnt += int(torch.sum(top_pred == y))
                val_acc = val_correct_cnt / len(val_dataset) * 100
                val_ave_loss = val_loss / val_batch_cnt
                writer.add_scalar("Val/Loss_iter", val_ave_loss, global_steps)
                writer.add_scalar("Val/Acc_iter", val_acc, global_steps)
                print("validation dataset accuracy: %.2f" % val_acc)

                if val_acc > highest_val_acc:
                    highest_val_acc = val_acc
                    print(f"[Validation@Iter {global_steps}] acc: {val_acc:.2f}% loss: {val_ave_loss:.4f}")

                    save_path = checkpoint_dir + f'/best_iter_{global_steps}.pth'
                    torch.save({'step': global_steps, 'model_state_dict': model.state_dict()}, save_path)

                    save_path = checkpoint_dir + '/best.pth'
                    torch.save({'step': global_steps, 'model_state_dict': model.state_dict()}, save_path)

        train_acc = train_correct_cnt / len(train_dataset) * 100
        train_ave_loss = train_loss / train_batch_cnt # 학습 데이터의 평균 loss
        training_time = (time.time() - start_time) / 60
        writer.add_scalar("Train/Loss", train_ave_loss, epoch)
        writer.add_scalar("Train/Acc", train_acc, epoch)
        print('========================================')
        print("epoch:", epoch + 1, "/ global_steps:", global_steps)
        print("training dataset average loss: %.3f" % train_ave_loss)
        print("training_time: %.2f minutes" % training_time)

        #validation(for early stopping)



        # validation (for early stopping)

        epoch += 1
    writer.close()
if __name__ == '__main__':
    main()