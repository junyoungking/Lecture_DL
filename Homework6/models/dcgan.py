import torch.nn as nn

# Networks G & D
# input[batch, 100] > output[batch,1,28,28]
class dcgan_G(nn.Module):
    def __init__(self, z_dim, img_size):
        super().__init__()
        self.img_size = img_size

        # input[batch_size,z_dim(100),1,1] x 1_convTranspose2d[batch,64,7,7] x 2_convTranspose2d[batch,32, 14, 14] x 3_convTranspose2d[batch,1,28,28]
        # [batch_size, feature_map/channel, img_size, img_size] [N,C,H,W]
        self.G = nn.Sequential(
            nn.ConvTranspose2d(in_channels=z_dim, out_channels=64, kernel_size=7,
                               stride=1, padding=0, bias=False), # [64, 7, 7]
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=64, out_channels=32, kernel_size=4,
                               stride=2, padding=1, bias=False), # [32, 14, 14]
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=32, out_channels=1, kernel_size=4,
                               stride=2, padding=1, bias=False), # [1, 28, 28]
            nn.Tanh()
            # Tanh -> range [-1,1]
        )

        # layer initialization
        for m in self.modules() :
            if isinstance(m, nn.ConvTranspose2d):
                nn.init.normal_(m.weight.data, mean=0.0, std=0.02)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight.data, 1.0, 0.02)
                nn.init.constant_(m.bias.data, 0)

    def forward(self, x):
        batch_size = x.shape[0] # x [batch, 100 ]
        x = x.view(batch_size, -1, 1, 1) #[batch, 100, 1,1]
        out = self.G(x) # out [batch, 1, 28,28]
        return out

# input [batch_size,1,28,28] > ouput [batch]
class dcgan_D(nn.Module):
    def __init__(self, img_size):
        super().__init__()
        self.img_size = img_size
        # input[batch_size,1,28,28] x conv2d[batch_size,32,14,14] x conv2d[batch_size,64,7,7] x conv2d[batch_size,1,1,1]
        # [batch_size, feature_map/channel , img_size, img_size] [N,C,H,W]
        self.D = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=4,
                      stride=2, padding=1, bias=False), # [32, 14, 14]
            nn.BatchNorm2d(num_features=32),
            nn.LeakyReLU(negative_slope=0.2),

            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4,
                      stride=2, padding=1, bias=False), # [64, 7, 7]
            nn.BatchNorm2d(num_features=64),
            nn.LeakyReLU(negative_slope=0.2),

            nn.Conv2d(in_channels=64, out_channels=1, kernel_size=7,
                      stride=1, padding=0, bias=False), # [1, 1, 1]
            nn.Sigmoid(),
            # sigmoid() -> range [0,1] ,1 =real , 0 = fake
        )

        # layer initialization
        for m in self.modules() :
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight.data, mean=0.0, std=0.02)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight.data, 1.0, 0.02)
                nn.init.constant_(m.bias.data, 0)

    def forward(self, x):
        batch_size = x.shape[0] # [b, 1, 28, 28]
        out = self.D(x) # [batch, 1, 1, 1]
        out = out.squeeze() # [batch]
        return out