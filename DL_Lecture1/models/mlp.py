import torch
from torch import nn
import torch.nn.functional as F

# nn.module 상속
class MNIST_model(nn.Module):
    def __init__(self, drop_prob=0):
        super().__init__()

        # nn.Linear(input_size, output_size)
        self.fc1 = nn.Linear(28 * 28, 600)
        self.fc2 = nn.Linear(600, 500)
        self.fc4 = nn.Linear( 500, 600)
        self.fc5 = nn.Linear(600, 500)
        self.fc6 = nn.Linear(500,600)
        self.fc7 = nn.Linear(600, 20)



        # 출력 층은 output 클래스의 개수가 되야함
        self.fc3 = nn.Linear(20, 10)

        self.dropout = nn.Dropout(drop_prob)  # dropout
        self._init_he()

    def _init_xavier(self):  # xavier weight initalization
        for m in self.modules():
            if isinstance(m, nn.Linear):
                torch.nn.init.xavier_normal_(m.weight)
                torch.nn.init.zeros_(m.bias)

    def _init_he(self):  # He weight initialization (ReLU 전용)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                torch.nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                torch.nn.init.zeros_(m.bias)

    def forward(self, x):
        # 첫번째 층 (입력 :x), activation=relu
        out = F.relu(self.fc1(x))
        out = self.dropout(out)
        out = F.relu(self.fc2(out))
        out = self.dropout(out)
        out = F.relu(self.fc4(out))
        out = self.dropout(out)
        out = F.relu(self.fc5(out))
        out = self.dropout(out)
        out = F.relu(self.fc6(out))
        out = self.dropout(out)
        out = F.relu(self.fc7(out))
        out = self.dropout(out)


        # softmax는 밖에 서 시킴, softmax하기전에 실수 값  logits
        out = self.fc3(out)
        return out