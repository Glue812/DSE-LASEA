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

class CoorditConv(nn.Module):
    def __init__(self, inp, oup, kernel_size, stride,groups=1, reduction=16):
        super(CoorditConv, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // reduction)

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()

        self.conv_h = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)
        self.conv = nn.Sequential(nn.Conv2d(inp, oup, kernel_size, padding=kernel_size // 2, stride=stride,groups=groups),
                                  nn.BatchNorm2d(oup),
                                  nn.ReLU())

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

        return self.conv(out)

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

class CaScaleConv(nn.Module):

    def __init__(self, in_planes, out_planes,stiode=1):
        super(CaScaleConv, self).__init__()
        self.scale = 0.7
        self.out_channels = out_planes
        inter_planes = in_planes

        self.branch0 = nn.Sequential(
            CoorditConv(inter_planes, 2 * inter_planes, kernel_size=1, stride=1,groups=8),
        )
        self.branch1 = nn.Sequential(
            CoorditConv(inter_planes, 2 * inter_planes, kernel_size=3, stride=1, groups=8),
        )
        self.branch2 = nn.Sequential(
            CoorditConv(inter_planes, (inter_planes // 2) * 3, kernel_size=5, stride=1, groups=8),
            CoorditConv((inter_planes // 2) * 3, 2 * inter_planes, kernel_size=3, stride=1,
                      groups=8),
        )
        self.ConvLinear = CoorditConv(6 * inter_planes, out_planes, kernel_size=1, stride=stiode)
        self.shortcut = CoorditConv(in_planes, out_planes, kernel_size=1, stride=stiode)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        # print(x.size())
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)

        out = torch.cat((x0, x1, x2), 1)
        # print("11111111111",out.size())
        out = self.ConvLinear(out)
        short = self.shortcut(x)
        out = out * self.scale + short*0.3
        out = self.relu(out)

        # print(out.size())
        return out


from ultralytics.nn.mamba import VSSBlock
class C2VSS(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initialize CSP bottleneck layer with two convolutions with arguments ch_in, ch_out, number, shortcut, groups,
        expansion.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(VSSBlock(self.c) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))

        for m in self.m:
            out = y[-1]
            out = out.permute(0, 2, 3, 1).contiguous()
            out = m(out)
            out = out.permute(0, 3, 1, 2).contiguous()
            y.extend([out])
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        for m in self.m:
            out = y[-1]
            out = out.permute(0, 2, 3, 1).contiguous()
            out = m(out)
            out = out.permute(0, 3, 1, 2).contiguous()
            y.extend([out])
        return self.cv2(torch.cat(y, 1))


if __name__ == '__main__':
    img = torch.randn(1, 64, 224, 224)
    net = C2VSS(64,64)
    x = net(img)
    print(x.shape)
    # print(net)

    from thop import profile

    flops, params = profile(net, inputs=(img,))
    print('flops', flops)  ## 打印计算量
    print('params', params)  ## 打印参数量
    print('flops: %.2fG , params: %.2fM ' % (flops / 1000000000.0, params / 1000000.0))