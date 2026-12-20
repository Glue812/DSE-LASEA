import torch
import torch.nn as nn
from torch.nn import functional as F
import numpy as np
from einops import rearrange

def autopad(k, p=None, d=1):  # kernel, padding, dilation
    # Pad to 'same' shape outputs
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p

class Conv(nn.Module):
    # Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)
    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        return self.act(self.conv(x))

class att(nn.Module):
    def __init__(self,inchannle):
        super(att, self).__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv1d(inchannle, inchannle // 4, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(inchannle // 4, inchannle, 1, 1),
            nn.Sigmoid()
        )
    def forward(self,x):
        b,c, _, _=x.size()
        y=self.avgpool(x).view(b,c,-1)
        y = self.fc(y).view(b,c,1,1)
        x = x * y.expand_as(x)
        return x

class shuattmELAN(nn.Module):
    def __init__(self,inchannle,outcchannel,stride=1):
        super(shuattmELAN,self).__init__()
        self.ReLU =nn.ReLU(inplace=True)
        miudinchannle= 2 * inchannle + inchannle//2

        self.att1 = att(inchannle)
        self.conv1 = Conv(inchannle,inchannle//2,k=1,s=1)

        self.conv2 = Conv(inchannle//2,inchannle//2,k=3,s=1,p=1)
        self.att2 = att(inchannle//2)

        self.conv3 = Conv(inchannle//2,inchannle//2,k=5,s=1,p=2)
        self.att3 = att(inchannle//2)

        self.conv4 = Conv(inchannle//2,inchannle//2,k=7,s=1,p=3)
        self.att4 = att(inchannle//2)

        self.res = Conv(miudinchannle,outcchannel,1,1)
        self.res1 = Conv(inchannle,outcchannel,1,1)

    @staticmethod
    def channel_shuffle(x,groups):
        b,c,h,w=x.shape
        x = x.reshape(b,groups,-1,h,w)
        x = x.permute(0,2,1,3,4)
        x = x.reshape(b,-1,h,w)
        return x

    def forward(self,x):
        conv1 = self.conv1(x)
        att1 = self.ReLU(self.att1(x))

        conv2 = self.conv2(conv1)
        att2 = self.ReLU(self.att2(conv2))

        conv3 = self.conv3(conv2)
        att3 = self.ReLU(self.att3(conv2))

        conv4 = self.conv4(conv3)
        cat = torch.cat([att1,att2,att3,conv4],dim=1)

        shuffle_cat = self.ReLU(self.channel_shuffle(cat,2))
        out = self.res(shuffle_cat) + self.res1(x)

        return out

class CoorditConv(nn.Module):
    def __init__(self, inp, oup, reduction=16):
        super(CoorditConv, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // reduction)

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()

        self.conv_h = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x

        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()

        out = identity * a_w * a_h

        return out

class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6

class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)

from ultralytics.nn.comon21 import RepVGG
class RepShuffle(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        c1_ = int(c1 // 2)
        c2_ = int(c2 // 2)
        self.repconv = RepVGG(c1_, c2_)

    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        out = torch.cat((x1, self.repconv(x2)), dim=1)
        out = self.channel_shuffle(out, 2)
        return out

    def channel_shuffle(self, x, groups):
        batchsize, num_channels, height, width = x.data.size()
        channels_per_group = num_channels // groups
        x = x.view(batchsize, groups, channels_per_group, height, width)
        x = torch.transpose(x, 1, 2).contiguous()
        x = x.view(batchsize, -1, height, width)
        return x

class shuattmELAN1(nn.Module):
    def __init__(self,inchannle,outcchannel,stride=1):
        super(shuattmELAN1,self).__init__()
        self.ReLU =nn.ReLU(inplace=True)
        miudinchannle= 2 * inchannle

        self.att1 = CoorditConv(inchannle,inchannle)
        self.conv1 = Conv(inchannle,inchannle//2,k=1,s=1)

        self.conv2 = RepShuffle(inchannle//2,inchannle//2)
        self.att2 = CoorditConv(inchannle//2,inchannle//2)

        self.conv3 = RepShuffle(inchannle//2,inchannle//2)
        self.att3 = CoorditConv(inchannle//2,inchannle//2)

        self.conv4 = RepShuffle(inchannle//2,inchannle//2,)
        # self.att4 = CoorditConv(inchannle//2,inchannle//2)

        self.res = Conv(miudinchannle,outcchannel,1,1)
        self.res1 = Conv(inchannle,outcchannel,1,1)

    @staticmethod
    def channel_shuffle(x,groups):
        b,c,h,w=x.shape
        x = x.reshape(b,groups,-1,h,w)
        x = x.permute(0,2,1,3,4)
        x = x.reshape(b,-1,h,w)
        return x

    def forward(self,x):
        conv1 = self.conv1(x)
        att1 = self.att2(conv1)

        conv2 = self.conv2(conv1)
        att2 = self.att2(conv2)

        conv3 = self.conv3(conv1)
        att3 = self.att3(conv2)

        conv4 = self.conv4(conv1)
        cat = torch.cat([conv1,conv2,conv3,conv4],dim=1)

        shuffle_cat = self.ReLU(self.channel_shuffle(cat,2))
        out = self.res(cat) + self.res1(x)

        return out

class se_block(nn.Module):
    def __init__(self, channels, ratio=16):
        super(se_block, self).__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // ratio, False),
            nn.ReLU(),
            nn.Linear(channels // ratio, channels, False),
            nn.Sigmoid()
        )
    def forward(self, x):
        b, c, _, _ = x.size()  # 取出batch size和通道数
        avg = self.avgpool(x).view(b, c)
        y = self.fc(avg).view(b, c, 1, 1)
        return x * y.expand_as(x)
class Convmu(nn.Module):
    def __init__(self,inchannle,outcchannel,stride=1):
        super(Convmu,self).__init__()
        c_ = int(outcchannel * 0.5)
        self.conv3x3 = Conv(inchannle,3*c_ ,k=3,s=1)

        self.conv1x1 = Conv(inchannle,c_ ,k=1,s=1)
        self.att1 = se_block(c_)

        self.conv1x3 = Conv(c_,c_ ,k=(1,3),s=1,p=(0,1))
        self.att2 = se_block(c_)

        self.conv3x1 = Conv(c_,c_ ,k=(3,1),s=1,p=(1,0))
        self.att3 = se_block(c_)

        self.conv4 = Conv(3*c_,outcchannel,k=1,s=1)

    def forward(self,x):
        conv1x1 = self.conv1x1(x)
        att1 = self.att1(conv1x1)

        conv1x3 = self.conv1x3(conv1x1)
        att2 = self.att2(conv1x3)

        conv3x1 = self.conv3x1(conv1x3)
        att3 = self.att3(conv3x1)
        cat = torch.cat([att1,att2,att3],dim=1)
        out = self.conv4(cat + self.conv3x3(x))
        return out

class Convmu1(nn.Module):
    def __init__(self,inchannle,outcchannel,stride=1):
        super(Convmu1,self).__init__()
        c_ = int(outcchannel * 0.5)
        self.conv3x3 = Conv(inchannle,3*c_ ,k=3,s=1)

        self.conv1x3_1 = Conv(inchannle, inchannle, k=(1,3), p=(0,1),s=1)
        self.conv3x1_2 = Conv(inchannle, 3 * c_, k=(3,1),p=(1,0), s=1)

        self.conv1x1 = Conv(inchannle,c_ ,k=1,s=1)
        self.att1 = se_block(c_)

        self.conv1x3 = Conv(c_,c_ ,k=(1,3),s=1,p=(0,1))
        self.att2 = se_block(c_)

        self.conv3x1 = Conv(c_,c_ ,k=(3,1),s=1,p=(1,0))
        self.att3 = se_block(c_)

        self.conv4 = Conv(3*c_,outcchannel,k=1,s=1)

    def forward(self,x):
        conv1x1 = self.conv1x1(x)
        att1 = self.att1(conv1x1)

        conv1x3 = self.conv1x3(conv1x1)
        att2 = self.att2(conv1x3)

        conv3x1 = self.conv3x1(conv1x3)
        att3 = self.att3(conv3x1)
        cat = torch.cat([att1,att2,att3],dim=1)
        out = self.conv4(cat + self.conv3x1_2(self.conv1x3_1(x)))
        return out


class MPCA(nn.Module):
    # MultiPath Coordinate Attention
    def __init__(self, channels) -> None:
        super().__init__()

        self.gap = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            Conv(channels, channels)
        )
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.conv_hw = Conv(channels, channels, (3, 1))
        self.conv_pool_hw = Conv(channels, channels, 1)

    def forward(self, x):
        _, _, h, w = x.size()
        x_pool_h, x_pool_w, x_pool_ch = self.pool_h(x), self.pool_w(x).permute(0, 1, 3, 2), self.gap(x)
        x_pool_hw = torch.cat([x_pool_h, x_pool_w], dim=2)
        x_pool_hw = self.conv_hw(x_pool_hw)
        x_pool_h, x_pool_w = torch.split(x_pool_hw, [h, w], dim=2)
        x_pool_hw_weight = self.conv_pool_hw(x_pool_hw).sigmoid()
        x_pool_h_weight, x_pool_w_weight = torch.split(x_pool_hw_weight, [h, w], dim=2)
        x_pool_h, x_pool_w = x_pool_h * x_pool_h_weight, x_pool_w * x_pool_w_weight
        x_pool_ch = x_pool_ch * torch.mean(x_pool_hw_weight, dim=2, keepdim=True)
        return x * x_pool_h.sigmoid() * x_pool_w.permute(0, 1, 3, 2).sigmoid() * x_pool_ch.sigmoid()

if __name__== "__main__":
    innput = torch.randn(1,8,40,40)
    model = shuattmELAN1(8,8)
    output = model(innput)
    print(output.shape)