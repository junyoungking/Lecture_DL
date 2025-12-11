import torch
import torch.nn as nn

# generator
class vanilla_G(nn.Module):
    def __init__(self, z_dim, img_size):
        super().__init__()
        self.img_size = img_size

        # input(z_dim | 100) x 1_layer(256) x 2_layer(512) x 3_layer(1024) x 4_layer(img_size**2 | 784 )
        self.G = nn.Sequential(
            nn.Linear(in_features=z_dim, out_features=256),
            nn.ReLU(),
            nn.Linear(in_features=256, out_features=512),
            nn.ReLU(),
            nn.Linear(in_features=512, out_features=1024),
            nn.ReLU(),
            nn.Linear(in_features=1024, out_features=self.img_size * self.img_size),
            nn.Tanh()
            # Tanh() -> range [-1,1]
            # normalize(real_img) -> range [-1,1]
        )
    def forward(self, x): # [batch, z_dim]
        batch_size = x.shape[0]
        out = self.G(x)
        #out = (batch, img_size ** 2) >
        out = out.view(batch_size, 1, self.img_size, self.img_size)
        #view() : image_resize >  out = (batch,1(channel),img_size, img_size)
        return out

#discriminator
class vanilla_D(nn.Module):
    def __init__(self, img_size):
        super().__init__()
        self.img_size = img_size

        # input(img_size**2 | 784) x 1_layer(1024) x 2_layer(512) x 3_layer(256) x 4_layer(128) x 5_layer(1)
        self.D = nn.Sequential(
            nn.Linear(in_features=self.img_size * self.img_size, out_features=1024),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(in_features=1024, out_features=512),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(in_features=512, out_features=256),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(in_features=256, out_features=128),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(in_features=128, out_features=1),
            nn.Sigmoid(),
            #sigmoid -> range [0,1] (probability 1=real, 0=fake)
        )

    def forward(self, x): # [batch, 1, img_size, img_size]
        batch_size = x.shape[0]
        out = x.view(batch_size, -1)
        out = self.D(out) # [batch, 1]
        return out

# generator loss : BCE(D(G(Z)),1)
class G_Loss(nn.Module):
    def __init__(self, device):
        super(G_Loss, self).__init__()
        self.device = device
        self.criterion = nn.BCELoss()

    def forward(self, fake):
        ones = torch.ones_like(fake).to(self.device)  # Discriminator가 생성된 이미지를 실제 이미지로 판별하도록 1로 채워진 레이블 생성
        g_loss = self.criterion(fake, ones)  # 생성된 이미지가 실제 이미지로 판별되도록 Binary Cross-Entropy Loss 계산
        # G(z): fake_img , D(G(z)): probability that fake_img is real, BCE(D(G(Z)),1) = BCE(pred,target), target=1(real)
        return g_loss




class D_Loss(nn.Module):
    def __init__(self, device):
        super(D_Loss, self).__init__()
        self.device = device
        self.criterion = nn.BCELoss()

    def forward(self, D_real, D_fake):
        ones = torch.ones_like(D_real).to(self.device)  # Discriminator가 실제 이미지를 실제 이미지로 판별하도록 1로 채워진 레이블 생성
        zeros = torch.zeros_like(D_fake).to(self.device)  # Discriminator가 생성된 이미지를 가짜 이미지로 판별하도록 0으로 채워진 레이블 생성

        d_real_loss = self.criterion(D_real, ones)  # 실제 이미지가 실제 이미지로 판별되도록 Binary Cross-Entropy Loss 계산
        # d_real_loss = BCE(D(real),1)
        # D(real) : probability that real_img is real , BCE(D(real),1) = (pred,target), target=1(real)
        d_fake_loss = self.criterion(D_fake, zeros)  # 생성된 이미지가 가짜 이미지로 판별되도록 Binary Cross-Entropy Loss 계산
        # d_fake_loss = BCE(D(G(Z),0)
        # G(z): fake_img , D(G(z)): probability that fake_img is real, BCE(D(G(Z)),1) = BCE(pred,target), target=0(fake)
        d_loss = d_real_loss + d_fake_loss  # 두 Loss를 합하여 Discriminator 전체 Loss 계산
        # discrimnator loss: d_real_loss + d_fake_loss

        return d_loss, d_real_loss, d_fake_loss
