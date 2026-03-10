import math

import torch
import torch.nn.functional as F
from torch import nn
import itertools
from collections import OrderedDict
from torchvision.models import vgg16
import numpy as np
import cv2 as cv

class Model(nn.Module):
    def __init__(self, args):
        super(Model, self).__init__()
        # weights of losses
        self.weights = {'X_L2': 1.0, 'Y_L2': 1.0, 'Z_L2': 1.0,
                        'X_L1': 1.0, 'Y_L1': 1.0, 'Z_L1': 1.0,
                        'Y_VGG':0.0, 'Z_VGG': 0.0, 'Z_Adv': 0.2}
        params_G = []
        self.warp_net=Generator()
        params_G=itertools.chain(params_G,self.warp_net.parameters())
        self.optimizer_G = torch.optim.Adam(params_G, lr=2e-4, betas=(.5, 0.999))
        self.recon_criterion = nn.L1Loss()
        self.L2loss = nn.MSELoss()
        self.discriminator = Discriminator(dim=args.dim)
        self.optimizer_D = torch.optim.Adam(self.discriminator.parameters(), lr=2e-4, betas=(.5, 0.999))
    def forward(self, w, cc=True):
        z=self.warp_net(w)
        return z  # 颜色矫正网络输出 ，反转后的输出 ，颜色网络的输出
    def compute_loss_G(self,z, target):
        losses = OrderedDict()
        losses['Z_L1'] = self.recon_criterion(z, target)
        losses['Z_L2'] = self.L2loss(z, target)
        # Perceptual loss
        losses['Z_Adv'] = self.discriminator.calc_gen_loss(z)
        return losses

    def optimize_parameters(self, input, target):
        z= self.forward(input)
        # update discriminator

        self.optimizer_D.zero_grad()
        loss_d = self.discriminator.calc_dis_loss(z, target)
        loss_d.backward()
        self.optimizer_D.step()
        # update generators
        self.optimizer_G.zero_grad()
        losses = self.compute_loss_G(z, target)
        loss = sum([losses[key] * self.weights[key] for key in losses.keys()])
        loss.backward()
        self.optimizer_G.step()
        if self.weights['Z_Adv'] > 0:
            losses['Dis'] = loss_d
        return losses

    def print_losses(self, losses):
        return ' '.join(['Loss %s: %.4f' % (key, val.item()) for key, val in losses.items()])

class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()

        # 编码器部分
        self.encoder1 = nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1)  # 输入通道数为6（3个图像通道 + 3个条件通道）
        self.encoder2 = nn.Sequential(
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128)
        )
        self.encoder3 = nn.Sequential(
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256)
        )
        self.encoder4 = nn.Sequential(
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512)
        )
        self.encoder5 = nn.Sequential(
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(512, 1024, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(1024)
        )

        # 解码器部分，包含跳跃连接
        self.decoder1 = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(1024, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512)
        )
        self.decoder2 = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(1024, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256)
        )
        self.decoder3 = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(512, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128)
        )
        self.decoder4 = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64)
        )
        self.decoder5 = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()
        )
    def forward(self, x):
        # 将条件信息与输入图像拼接

        # 编码器部分
        e1 = self.encoder1(x)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)
        e5 = self.encoder5(e4)

        # 解码器部分，包含跳跃连接
        d1 = self.decoder1(e5)
        d1 = torch.cat([d1, e4], dim=1)  # 跳跃连接

        d2 = self.decoder2(d1)
        d2 = torch.cat([d2, e3], dim=1)  # 跳跃连接

        d3 = self.decoder3(d2)
        d3 = torch.cat([d3, e2], dim=1)  # 跳跃连接

        d4 = self.decoder4(d3)
        d4 = torch.cat([d4,e1],  dim=1)

        d5=self.decoder5(d4)

        return d5

class Discriminator(nn.Module):
    def __init__(self, gan_type='lsgan', input_dim=3, dim=64, n_layers=4, norm='bn', activ='lrelu', pad_type='reflect'):
        super(Discriminator, self).__init__()
        self.gan_type = gan_type
        self.model = []
        self.model += [Conv2dBlock(input_dim, dim, 4, 2, 1, norm='none', activation=activ, pad_type=pad_type)]
        for i in range(n_layers - 1):
            self.model += [Conv2dBlock(dim, dim * 2, 4, 2, 1, norm=norm, activation=activ, pad_type=pad_type)]
            dim *= 2
        self.model += [nn.Conv2d(dim, 1, 1, 1, 0)]
        self.model = nn.Sequential(*self.model)
        # self.apply(weights_init('gaussian'))

    def forward(self, input):
        return self.model(input).mean(3).mean(2).squeeze()

    def calc_dis_loss(self, input_fake, input_real):
        input_fake = input_fake.detach()
        input_real = input_real.detach()
        out0 = self.forward(input_fake)
        out1 = self.forward(input_real)
        if self.gan_type == 'lsgan':
            loss = torch.mean((out0 - 0) ** 2) + torch.mean((out1 - 1) ** 2)
        elif self.gan_type == 'nsgan':
            all0 = torch.zeros_like(out0, requires_grad=False).cuda()
            all1 = torch.ones_like(out1, requires_grad=False).cuda()
            loss = torch.mean(F.binary_cross_entropy(F.sigmoid(out0), all0) +
                              F.binary_cross_entropy(F.sigmoid(out1), all1))
        elif self.gan_type == 'wgan':
            loss = out0.mean() - out1.mean()
            # grad penalty
            BatchSize = input_fake.size(0)
            alpha = torch.rand(BatchSize, 1, 1, 1, requires_grad=False).cuda()
            interpolates = (alpha * input_real) + ((1 - alpha) * input_fake)
            interpolates.requires_grad = True
            outi = self.forward(interpolates)
            all1 = torch.ones_like(out1, requires_grad=False).cuda()
            gradients = torch.autograd.grad(outi, interpolates, grad_outputs=all1, create_graph=True)[0]
            # gradient_penalty = ((gradients.view(BatchSize,-1).norm(2, dim=1) - 1) ** 2).mean()
            gradient_penalty = ((gradients.view(BatchSize, -1).norm(1, dim=1) - 1).clamp(0) ** 2).mean()
            loss += 10 * gradient_penalty
        else:
            assert 0, "Unsupported GAN type: {}".format(self.gan_type)
        return loss

    def calc_gen_loss(self, input_fake):
        out0 = self.forward(input_fake)
        if self.gan_type == 'lsgan':
            loss = torch.mean((out0 - 1) ** 2)
        elif self.gan_type == 'nsgan':
            all1 = torch.ones_like(out0.data, requires_grad=False).cuda()
            loss = torch.mean(F.binary_cross_entropy(F.sigmoid(out0), all1))
        elif self.gan_type == 'wgan':
            loss = -out0.mean()
        else:
            assert 0, "Unsupported GAN type: {}".format(self.gan_type)
        return loss
##################################################################################
# Basic Blocks
##################################################################################
class Conv2dBlock(nn.Module):
    def __init__(self, input_dim, output_dim, kernel_size, stride,
                 padding=0, norm='none', activation='relu', pad_type='zero', transposed=False):
        super(Conv2dBlock, self).__init__()
        self.use_bias = True
        # initialize padding
        if pad_type == 'reflect':
            self.pad = nn.ReflectionPad2d(padding)
        elif pad_type == 'zero':
            self.pad = nn.ZeroPad2d(padding)
        else:
            assert 0, "Unsupported padding type: {}".format(pad_type)

        # initialize normalization
        norm_dim = output_dim
        if norm == 'bn':
            self.norm = nn.BatchNorm2d(norm_dim)
        elif norm == 'in':
            self.norm = nn.InstanceNorm2d(norm_dim)
        elif norm == 'gn':
            self.norm = nn.GroupNorm(int(norm_dim/8), norm_dim)
        elif norm == 'none':
            self.norm = None
        else:
            assert 0, "Unsupported normalization: {}".format(norm)

        # initialize activation
        if activation == 'relu':
            self.activation = nn.ReLU(inplace=True)
        elif activation == 'lrelu':
            self.activation = nn.LeakyReLU(0.2, inplace=True)
        elif activation == 'prelu':
            self.activation = nn.PReLU()
        elif activation == 'selu':
            self.activation = nn.SELU(inplace=True)
        elif activation == 'elu':
            self.activation = nn.ELU(inplace=True)
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        elif activation == 'none':
            self.activation = None
        elif activation == 'sigmoid':
            self.activation =nn.Sigmoid()
        else:
            assert 0, "Unsupported activation: {}".format(activation)

        # initialize convolution
        if transposed:
            self.conv = nn.ConvTranspose2d(input_dim, output_dim, kernel_size, stride, bias=self.use_bias)
        else:
            self.conv = nn.Conv2d(input_dim, output_dim, kernel_size, stride, bias=self.use_bias)

    def forward(self, x):
        x = self.conv(self.pad(x))
        if self.norm:
            x = self.norm(x)
        if self.activation:
            x = self.activation(x)
        return x
##################################################################################
# weight initialization
##################################################################################
def weights_init(init_type='gaussian'):
    def init_fun(m):
        classname = m.__class__.__name__
        if (classname.find('Conv') == 0 or classname.find('Linear') == 0) and hasattr(m, 'weight'):
            # print m.__class__.__name__
            if init_type == 'gaussian':
                nn.init.normal(m.weight.data, 0.0, 0.02)
            elif init_type == 'xavier':
                nn.init.xavier_normal(m.weight.data, gain=math.sqrt(2))
            elif init_type == 'kaiming':
                nn.init.kaiming_normal(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                nn.init.orthogonal(m.weight.data, gain=math.sqrt(2))
            elif init_type == 'default':
                pass
            else:
                assert 0, "Unsupported initialization: {}".format(init_type)
            if hasattr(m, 'bias') and m.bias is not None:
                nn.init.constant(m.bias.data, 0.0)

    return init_fun



