import torch
import torch.nn as nn

# Networks G & D
class conditional_G(nn.Module):
    def __init__(self, z_dim, img_size):
        super().__init__()
        self.img_size = img_size
        # input(200) x 1_layer(256) x 2_layer(512) x 3_layer(1024) x 4_layer(img_size**2 | 784)
        self.G = nn.Sequential(
            nn.Linear(in_features=z_dim * 2, out_features=256),  # input size is z_dim + condition size
            nn.ReLU(),
            nn.Linear(in_features=256, out_features=512),
            nn.ReLU(),
            nn.Linear(in_features=512, out_features=1024),
            nn.ReLU(),
            nn.Linear(in_features=1024, out_features=self.img_size * self.img_size),
            nn.Tanh()   # (-1,1)
        )

    def forward(self, x, c):
        batch_size = x.shape[0]     # x (batch, z_dim)
        c = c.unsqueeze(1).expand(x.size())  # condition을 배치 사이즈 만큼 확장하여 x와 크기를 맞춰준다. c(batch) > c(batch,1) > (batch,z_dim)
        x = torch.cat((x, c), dim=1)  # noise와 condition을 합쳐서 G의 입력으로 사용한다. x = (batch, z_dim * 2)
        out = self.G(x) # out = (batch,784)
        out = out.view(batch_size, 1, self.img_size, self.img_size) #out (batch,1,28,28)
        return out


class conditional_D(nn.Module):
    def __init__(self, img_size):
        super().__init__()
        self.img_size = img_size
        #input(784) x 1_layer(1024) x 2_layer(512) x 3_layer(256) x 4_layer(128) x 5_layer(1)
        self.D = nn.Sequential(
            nn.Linear(in_features=self.img_size * self.img_size * 2, out_features=1024),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(in_features=1024, out_features=512),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(in_features=512, out_features=256),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(in_features=256, out_features=128),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(in_features=128, out_features=1),
            nn.Sigmoid(), # (0,1)
        )

    def forward(self, x, c):
        batch_size = x.shape[0] # x = (batch, 1, 28, 28)
        out = x.view(batch_size, -1)  # out = (batch, 784)
        c = c.unsqueeze(1).expand(out.size()) # c = (batch) > (batch,1) > (batch,784)
        out = torch.cat((out, c), dim=1) # out(batch,784 *2)
        out = self.D(out)  # [batch, 1]
        return out