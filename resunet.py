import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F


class DecoderBlock(nn.Module):
    """Upscaling then double conv"""

    def __init__(self, conv_in_channels, conv_out_channels, up_in_channels=None, up_out_channels=None):
        super().__init__()
        """
        eg:
        decoder1:
        up_in_channels      : 1024,     up_out_channels     : 512
        conv_in_channels    : 1024,     conv_out_channels   : 512

        decoder5:
        up_in_channels      : 64,       up_out_channels     : 64
        conv_in_channels    : 128,      conv_out_channels   : 64
        """
        if up_in_channels == None:
            up_in_channels = conv_in_channels
        if up_out_channels == None:
            up_out_channels = conv_out_channels

        self.up = nn.ConvTranspose2d(up_in_channels, up_out_channels, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(conv_in_channels, conv_out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(conv_out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(conv_out_channels, conv_out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(conv_out_channels),
            nn.ReLU(inplace=True)
        )

    # x1-upconv , x2-downconv
    def forward(self, x1, x2):
        x1 = self.up(x1)
        x = torch.cat([x1, x2], dim=1)
        return self.conv(x)


class UnetResnet34(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        resnet34 = torchvision.models.resnet34(pretrained=True)
        filters = [64, 128, 256, 512]
        self.firstlayer = nn.Sequential(*list(resnet34.children())[:3])
        self.maxpool = list(resnet34.children())[3]
        self.encoder1 = resnet34.layer1
        self.encoder2 = resnet34.layer2
        self.encoder3 = resnet34.layer3
        self.encoder4 = resnet34.layer4
        self.bridge = nn.Sequential(
            nn.Conv2d(filters[2], filters[2] * 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(filters[2] * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)

        )
        self.decoder1 = DecoderBlock(conv_in_channels=filters[2] * 2, conv_out_channels=filters[2])
        self.decoder2 = DecoderBlock(conv_in_channels=filters[2], conv_out_channels=filters[1])
        self.decoder3 = DecoderBlock(conv_in_channels=filters[1], conv_out_channels=filters[0])
        self.decoder4 = DecoderBlock(conv_in_channels=filters[0]*2, conv_out_channels=filters[0], up_in_channels=filters[0],
            up_out_channels=filters[0])
        self.decoder5 = DecoderBlock(
            conv_in_channels=filters[1], conv_out_channels=filters[0], up_in_channels=filters[0],
            up_out_channels=filters[0]
        )

        self.lastlayer = nn.Sequential(
            nn.ConvTranspose2d(in_channels=filters[0], out_channels=filters[0], kernel_size=2, stride=2),
            nn.Conv2d(filters[0], 1, kernel_size=3, padding=1, bias=False)
        )

    def forward(self, x):
        e1 = self.firstlayer(x)#64 240 320
        maxe1 = self.maxpool(e1)#64 120 160
        e2 = self.encoder1(maxe1)#64 120 160
        e3 = self.encoder2(e2)#128 60 80
        e4 = self.encoder3(e3)#256 30 40
        # e5 = self.encoder4(e4)#512 15 20

        c = self.bridge(e4)#512 15 20

        d1 = self.decoder1(c, e4)#256 30 40
        d2 = self.decoder2(d1, e3)#128 60 40
        d3 = self.decoder3(d2, e2)#64 120 160
        d4 = self.decoder4(d3, e1)#64 240 320
        # d5 = self.decoder5(d4, e1)

        out = self.lastlayer(d4)
        out = torch.sigmoid(out)

        return out

if __name__ == '__main__':
    model=UnetResnet34()
    x=torch.randn(1,3,480,640)
    out=model(x)
    print(out.shape)