import torch
import torch.nn as nn

def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""
    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Perform transposed convolution of 2D data."""
        return self.act(self.conv(x))



import torch
import torch.nn as nn
class BiFFATT(nn.Module):
    def __init__(self, channel, reduction=4, spatial_kernel=7):
        super(BiFFATT, self).__init__()

        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, bias=False)
        )
        self.conv = nn.Conv2d(2, 1, kernel_size=spatial_kernel,
                              padding=spatial_kernel // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

        self.conv2d1 = nn.Conv2d(channel,channel // reduction,1,bias=False)
        self.bn = nn.BatchNorm2d(channel // reduction)
        self.relu = nn.ReLU()
        self.conv2d2 = nn.Conv2d(channel // reduction,channel,1,bias=False)

        self.w = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
        self.epsilon = 0.0001

    def forward(self, x):
        xres1 = x[0] + x[1]
        max_out = self.mlp(self.max_pool(xres1))
        avg_out = self.mlp(self.avg_pool(xres1))
        channel_out = self.sigmoid(max_out + avg_out)
        xres1 = channel_out * xres1
        max_out, _ = torch.max(xres1, dim=1, keepdim=True)
        avg_out = torch.mean(xres1, dim=1, keepdim=True)
        spatial_out = self.sigmoid(self.conv(torch.cat([max_out, avg_out], dim=1)))
        xres1 = spatial_out * x[0] + (1-spatial_out)*x[1]

        xres2 = self.conv2d1(xres1)
        xres2 = self.relu(self.bn(xres2))
        spatial_out2 = self.sigmoid((self.conv2d2(xres2)))
        xres2 = spatial_out2 * x[0] + (1 - spatial_out2) * x[1]
        res = torch.cat([xres1,xres2],1)
        return res


# class MPCAFF(nn.Module):
#     # MultiPath Coordinate Attention
#     def __init__(self, channels,reduction=4, spatial_kernel=7) -> None:
#         super().__init__()
#         self.gap = nn.Sequential(
#             # nn.AdaptiveAvgPool2d((1, 1)),
#             Conv(channels, channels,(1, 3)),
#             Conv(channels, channels, (3, 1)),
#         )
#         self.max_pool = nn.AdaptiveMaxPool2d(1)
#         self.avg_pool = nn.AdaptiveAvgPool2d(1)
#         self.mlp = nn.Sequential(
#             nn.Conv2d(channels, channels // reduction, 1, bias=False),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(channels // reduction, channels, 1, bias=False)
#         )
#         self.conv = nn.Conv2d(2, 1, kernel_size=spatial_kernel,
#                               padding=spatial_kernel // 2, bias=False)
#         self.sigmoid = nn.Sigmoid()
#
#
#         self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
#         self.pool_w = nn.AdaptiveAvgPool2d((1, None))
#         self.conv_hw = Conv(channels, channels, (3, 1))
#         self.conv_pool_hw = Conv(channels, channels, (1, 3))
#
#         self.conv2d1 = nn.Conv2d(channels,channels // reduction,(1,3),padding=(0,1),bias=False)
#         self.bn = nn.BatchNorm2d(channels // reduction)
#         self.relu = nn.ReLU()
#         self.sigmoid = nn.Sigmoid()
#         self.conv2d2 = nn.Conv2d(channels // reduction,channels,(3,1),padding=(1,0),bias=False)
#
#         self.gap_local = nn.AdaptiveAvgPool2d((1, 1))
#         self.fc = nn.Sequential(
#             nn.Linear(channels, channels // reduction, bias=False),  # 从 c -> c/r
#             nn.ReLU(),
#             nn.Linear(channels // reduction, channels, bias=False),  # 从 c/r -> c
#             nn.Sigmoid())
#
#     def forward(self, x):
#         #Global feature
#         # print(x[0].shape)
#         # print(x[1].shape)
#         xres1 = x[0] + x[1]
#         b, c, h, w = xres1.size()
#         # print(xres1.shape)
#         max_out = self.mlp(self.max_pool(xres1))
#         avg_out = self.mlp(self.avg_pool(xres1))
#         channel_out = self.sigmoid(max_out + avg_out)
#         xres1 = channel_out * xres1
#         max_out, _ = torch.max(xres1, dim=1, keepdim=True)
#         avg_out = torch.mean(xres1, dim=1, keepdim=True)
#         spatial_out = self.sigmoid(self.conv(torch.cat([max_out, avg_out], dim=1)))
#         x_global = spatial_out * x[0] + (1-spatial_out)*x[1]
#         #local feature
#         y = self.gap_local(xres1).view(b, c)
#         y = self.fc(y).view(b, c, 1, 1)
#         xres2 = self.conv2d1(x[1])
#         xres2 = self.relu(self.bn(xres2))
#         x_local = (self.sigmoid((self.conv2d2(xres2))))*y
#         return torch.cat([x_global,x_local],dim=1)

class MPCAFF(nn.Module):
    # MultiPath Coordinate Attention
    def __init__(self, channels,reduction=4, spatial_kernel=7) -> None:
        super().__init__()
        self.gap = nn.Sequential(
            # nn.AdaptiveAvgPool2d((1, 1)),
            Conv(channels, channels,(1, 3)),
            Conv(channels, channels, (3, 1)),
        )
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.conv = nn.Conv2d(2, 1, kernel_size=spatial_kernel,
                              padding=spatial_kernel // 2, bias=False)
        self.sigmoid = nn.Sigmoid()


        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.conv_hw = Conv(channels, channels, (3, 1))
        self.conv_pool_hw = Conv(channels, channels, (1, 3))

        self.conv2d1 = nn.Conv2d(channels,channels // reduction,(1,3),padding=(0,1),bias=False)
        self.bn = nn.BatchNorm2d(channels // reduction)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.conv2d2 = nn.Conv2d(channels // reduction,channels,(3,1),padding=(1,0),bias=False)

        self.gap_local = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),  # 从 c -> c/r
            nn.ReLU(),
            nn.Linear(channels // reduction, channels, bias=False),  # 从 c/r -> c
            nn.Sigmoid())

    def forward(self, x):
        #Global feature
        # print(x[0].shape)
        # print(x[1].shape)
        xres1 = x[0] + x[1]
        b, c, h, w = xres1.size()
        # print(xres1.shape)
        max_out = self.mlp(self.max_pool(xres1))
        avg_out = self.mlp(self.avg_pool(xres1))
        channel_out = self.sigmoid(max_out + avg_out)
        xres1 = channel_out * xres1
        max_out, _ = torch.max(xres1, dim=1, keepdim=True)
        avg_out = torch.mean(xres1, dim=1, keepdim=True)
        spatial_out = self.sigmoid(self.conv(torch.cat([max_out, avg_out], dim=1)))
        x_global = spatial_out * x[0] + (1-spatial_out)*x[1]
        #local feature
        y = self.gap_local(xres1).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        xres2 = self.conv2d1(x[1])
        xres2 = self.relu(self.bn(xres2))
        x_local = (self.sigmoid((self.conv2d2(xres2))))*y
        return torch.cat([x_global,x_local],dim=1)


class MPCAFFend(nn.Module):
    # MultiPath Coordinate Attention
    def __init__(self, channels,reduction=4, spatial_kernel=7) -> None:
        super().__init__()
        self.gap = nn.Sequential(
            # nn.AdaptiveAvgPool2d((1, 1)),
            Conv(channels, channels,(1, 3)),
            Conv(channels, channels, (3, 1)),
        )
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.conv = nn.Conv2d(2, 1, kernel_size=spatial_kernel,
                              padding=spatial_kernel // 2, bias=False)
        self.sigmoid = nn.Sigmoid()


        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.conv_hw = Conv(channels, channels, (3, 1))
        self.conv_pool_hw = Conv(channels, channels, (1, 3))

        self.conv2d1 = nn.Conv2d(channels,channels // reduction,(1,3),padding=(0,1),bias=False)
        self.bn = nn.BatchNorm2d(channels // reduction)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.conv2d2 = nn.Conv2d(channels // reduction,channels,(3,1),padding=(1,0),bias=False)

        self.gap_local = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),  # 从 c -> c/r
            nn.ReLU(),
            nn.Linear(channels // reduction, channels, bias=False),  # 从 c/r -> c
            nn.Sigmoid())

    def forward(self, x):
        #Global feature
        # print(x[0].shape)
        # print(x[1].shape)
        xres_add = x[0] + x[1]
        b, c, h, w = xres_add.size()
        # print(xres1.shape)
        max_out = self.mlp(self.max_pool(xres_add))
        avg_out = self.mlp(self.avg_pool(xres_add))
        channel_out = self.sigmoid(max_out + avg_out)
        xres1 = channel_out * xres_add
        max_out, _ = torch.max(xres1, dim=1, keepdim=True)
        avg_out = torch.mean(xres1, dim=1, keepdim=True)
        spatial_out = self.sigmoid(self.conv(torch.cat([max_out, avg_out], dim=1)))
        x_global = spatial_out * x[0] + (1-spatial_out)*x[1]


        #local feature
        y = self.gap_local(xres_add).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        xres2 = self.conv2d1(x[1])
        xres2 = self.relu(self.bn(xres2))
        x_local = (self.sigmoid((self.conv2d2(xres2))))*y
        return torch.cat([x_global,x_local],dim=1)

class MPGFF(nn.Module):
    # MultiPath Coordinate Attention
    def __init__(self, channels,reduction=4, spatial_kernel=7) -> None:
        super().__init__()
        self.gap = nn.Sequential(
            # nn.AdaptiveAvgPool2d((1, 1)),
            Conv(channels, channels,(1, 3)),
            Conv(channels, channels, (3, 1)),
        )
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.conv = nn.Conv2d(2, 1, kernel_size=spatial_kernel,
                              padding=spatial_kernel // 2, bias=False)
        self.sigmoid = nn.Sigmoid()


        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.conv_hw = Conv(channels, channels, (3, 1))
        self.conv_pool_hw = Conv(channels, channels, (1, 3))

        self.conv2d1 = nn.Conv2d(channels,channels // reduction,(1,3),padding=(0,1),bias=False)
        self.bn = nn.BatchNorm2d(channels // reduction)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.conv2d2 = nn.Conv2d(channels // reduction,channels,(3,1),padding=(1,0),bias=False)

        self.gap_local = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),  # 从 c -> c/r
            nn.ReLU(),
            nn.Linear(channels // reduction, channels, bias=False),  # 从 c/r -> c
            nn.Sigmoid())
        self.conv1 = nn.Conv2d(channels, channels * 2, 1, 1, bias=False)

    def forward(self, x):
        #Global feature
        # print(x[0].shape)
        # print(x[1].shape)
        xres1 = x[0] + x[1]
        b, c, h, w = xres1.size()
        # print(xres1.shape)
        max_out = self.mlp(self.max_pool(xres1))
        avg_out = self.mlp(self.avg_pool(xres1))
        channel_out = self.sigmoid(max_out + avg_out)
        xres1 = channel_out * xres1
        max_out, _ = torch.max(xres1, dim=1, keepdim=True)
        avg_out = torch.mean(xres1, dim=1, keepdim=True)
        spatial_out = self.sigmoid(self.conv(torch.cat([max_out, avg_out], dim=1)))
        x_global = spatial_out * x[0] + (1-spatial_out)*x[1]
        #local feature
        # y = self.gap_local(xres1).view(b, c)
        # y = self.fc(y).view(b, c, 1, 1)
        # xres2 = self.conv2d1(x[1])
        # xres2 = self.relu(self.bn(xres2))
        # x_local = (self.sigmoid((self.conv2d2(xres2))))*y
        # return torch.cat([x_global,x_local],dim=1)

        return self.conv1(x_global)


class MPLFF(nn.Module):
    # MultiPath Coordinate Attention
    def __init__(self, channels,reduction=4, spatial_kernel=7) -> None:
        super().__init__()
        self.gap = nn.Sequential(
            # nn.AdaptiveAvgPool2d((1, 1)),
            Conv(channels, channels,(1, 3)),
            Conv(channels, channels, (3, 1)),
        )
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.conv = nn.Conv2d(2, 1, kernel_size=spatial_kernel,
                              padding=spatial_kernel // 2, bias=False)
        self.sigmoid = nn.Sigmoid()


        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.conv_hw = Conv(channels, channels, (3, 1))
        self.conv_pool_hw = Conv(channels, channels, (1, 3))

        self.conv2d1 = nn.Conv2d(channels,channels // reduction,(1,3),padding=(0,1),bias=False)
        self.bn = nn.BatchNorm2d(channels // reduction)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.conv2d2 = nn.Conv2d(channels // reduction,channels,(3,1),padding=(1,0),bias=False)

        self.gap_local = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),  # 从 c -> c/r
            nn.ReLU(),
            nn.Linear(channels // reduction, channels, bias=False),  # 从 c/r -> c
            nn.Sigmoid())

        self.conv = nn.Conv2d(channels, channels*2, 1, 1, bias=False)

    def forward(self, x):
        #Global feature
        # print(x[0].shape)
        # print(x[1].shape)
        xres1 = x[0] + x[1]
        b, c, h, w = xres1.size()
        # print(xres1.shape)
        # max_out = self.mlp(self.max_pool(xres1))
        # avg_out = self.mlp(self.avg_pool(xres1))
        # channel_out = self.sigmoid(max_out + avg_out)
        # xres1 = channel_out * xres1
        # max_out, _ = torch.max(xres1, dim=1, keepdim=True)
        # avg_out = torch.mean(xres1, dim=1, keepdim=True)
        # spatial_out = self.sigmoid(self.conv(torch.cat([max_out, avg_out], dim=1)))
        # x_global = spatial_out * x[0] + (1-spatial_out)*x[1]
        #local feature
        y = self.gap_local(xres1).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        xres2 = self.conv2d1(x[1])
        xres2 = self.relu(self.bn(xres2))
        x_local = (self.sigmoid((self.conv2d2(xres2))))*y

        # return torch.cat([x_global,x_local],dim=1)
        return self.conv(x_local)

class MPGLFF(nn.Module):
    # MultiPath Coordinate Attention
    def __init__(self, channels,reduction=4, spatial_kernel=7) -> None:
        super().__init__()
        self.gap = nn.Sequential(
            # nn.AdaptiveAvgPool2d((1, 1)),
            Conv(channels, channels,(1, 3)),
            Conv(channels, channels, (3, 1)),
        )
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.conv = nn.Conv2d(2, 1, kernel_size=spatial_kernel,
                              padding=spatial_kernel // 2, bias=False)
        self.sigmoid = nn.Sigmoid()


        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.conv_hw = Conv(channels, channels, (3, 1))
        self.conv_pool_hw = Conv(channels, channels, (1, 3))

        self.conv2d1 = nn.Conv2d(channels,channels // reduction,(1,3),padding=(0,1),bias=False)
        self.bn = nn.BatchNorm2d(channels // reduction)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.conv2d2 = nn.Conv2d(channels // reduction,channels,(3,1),padding=(1,0),bias=False)

        self.gap_local = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),  # 从 c -> c/r
            nn.ReLU(),
            nn.Linear(channels // reduction, channels, bias=False),  # 从 c/r -> c
            nn.Sigmoid())

        self.conv1 = nn.Conv2d(channels, channels * 2, 1, 1, bias=False)

    def forward(self, x):
        #Global feature
        # print(x[0].shape)
        # print(x[1].shape)
        xres1 = x[0] + x[1]
        b, c, h, w = xres1.size()
        # print(xres1.shape)
        max_out = self.mlp(self.max_pool(xres1))
        avg_out = self.mlp(self.avg_pool(xres1))
        channel_out = self.sigmoid(max_out + avg_out)
        xres1 = channel_out * xres1
        max_out, _ = torch.max(xres1, dim=1, keepdim=True)
        avg_out = torch.mean(xres1, dim=1, keepdim=True)
        spatial_out = self.sigmoid(self.conv(torch.cat([max_out, avg_out], dim=1)))
        x_global = spatial_out * x[0] + (1-spatial_out)*x[1]
        #local feature
        y = self.gap_local(x_global).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        xres2 = self.conv2d1(x[1])
        xres2 = self.relu(self.bn(xres2))
        x_local = (self.sigmoid((self.conv2d2(xres2))))*y
        # return torch.cat([x_global,x_local],dim=1)
        return self.conv1(x_local)


class MPLGFF(nn.Module):
    # MultiPath Coordinate Attention
    def __init__(self, channels,reduction=4, spatial_kernel=7) -> None:
        super().__init__()
        self.gap = nn.Sequential(
            # nn.AdaptiveAvgPool2d((1, 1)),
            Conv(channels, channels,(1, 3)),
            Conv(channels, channels, (3, 1)),
        )
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.conv = nn.Conv2d(2, 1, kernel_size=spatial_kernel,
                              padding=spatial_kernel // 2, bias=False)
        self.sigmoid = nn.Sigmoid()


        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.conv_hw = Conv(channels, channels, (3, 1))
        self.conv_pool_hw = Conv(channels, channels, (1, 3))

        self.conv2d1 = nn.Conv2d(channels,channels // reduction,(1,3),padding=(0,1),bias=False)
        self.bn = nn.BatchNorm2d(channels // reduction)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.conv2d2 = nn.Conv2d(channels // reduction,channels,(3,1),padding=(1,0),bias=False)

        self.gap_local = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),  # 从 c -> c/r
            nn.ReLU(),
            nn.Linear(channels // reduction, channels, bias=False),  # 从 c/r -> c
            nn.Sigmoid())

        self.conv1 = nn.Conv2d(channels, channels * 2, 1, 1, bias=False)

    def forward(self, x):
        #Global feature
        # print(x[0].shape)
        # print(x[1].shape)
        xres1 = x[0] + x[1]
        b, c, h, w = xres1.size()
        # print(xres1.shape)

        #local feature
        y = self.gap_local(xres1).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        xres2 = self.conv2d1(x[1])
        xres2 = self.relu(self.bn(xres2))
        x_local = (self.sigmoid((self.conv2d2(xres2))))*y

        max_out = self.mlp(self.max_pool(x_local))
        avg_out = self.mlp(self.avg_pool(x_local))
        channel_out = self.sigmoid(max_out + avg_out)
        xres1 = channel_out * xres1
        max_out, _ = torch.max(xres1, dim=1, keepdim=True)
        avg_out = torch.mean(xres1, dim=1, keepdim=True)
        spatial_out = self.sigmoid(self.conv(torch.cat([max_out, avg_out], dim=1)))
        x_global = spatial_out * x[0] + (1-spatial_out)*x[1]
        # return torch.cat([x_global,x_local],dim=1)
        return self.conv1(x_global)

class MPCAFF1(nn.Module):
    # MultiPath Coordinate Attention
    def __init__(self, channels,reduction=4, spatial_kernel=7) -> None:
        super().__init__()
        self.gap = nn.Sequential(
            # nn.AdaptiveAvgPool2d((1, 1)),
            Conv(channels, channels,(1, 3)),
            Conv(channels, channels, (3, 1)),
        )
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.conv = nn.Conv2d(2, 1, kernel_size=spatial_kernel,
                              padding=spatial_kernel // 2, bias=False)
        self.sigmoid = nn.Sigmoid()


        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.conv_hw = Conv(channels, channels, (3, 1))
        self.conv_pool_hw = Conv(channels, channels, (1, 3))

        self.conv2d1 = nn.Conv2d(channels,channels // reduction,(1,3),padding=(0,1),bias=False)
        self.bn = nn.BatchNorm2d(channels // reduction)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.conv2d2 = nn.Conv2d(channels // reduction,channels,(3,1),padding=(1,0),bias=False)

        self.gap_local = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),  # 从 c -> c/r
            nn.ReLU(),
            nn.Linear(channels // reduction, channels, bias=False),  # 从 c/r -> c
            nn.Sigmoid())
        self.convlast = nn.Conv2d(2*channels,2*channels,1,bias=True)

    def forward(self, x):
        # print(111111111111111111111111)
        #Global feature
        x1,x2 = x[0],x[1]
        xadd = torch.add(x1,x2,alpha=0.5)
        b, c, h, w = xadd.size()
        # print(xres1.shape)
        max_out = self.mlp(self.max_pool(xadd))
        avg_out = self.mlp(self.avg_pool(xadd))
        channel_out = self.sigmoid(max_out + avg_out)
        xres1 = (channel_out * x[0] + (1 - channel_out) * x[1])

        max_out, _ = torch.max(xres1, dim=1, keepdim=True)
        avg_out = torch.mean(xres1, dim=1, keepdim=True)
        spatial_out = self.sigmoid(self.conv(torch.cat([max_out, avg_out], dim=1)))
        x_global = (spatial_out * x[0] + (1-spatial_out)*x[1])

        #local feature
        y = self.gap_local(xadd).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        xres2 = self.conv2d1(x[1])
        xres2 = self.relu(self.bn(xres2))

        xres3 = self.conv2d1(x[0])
        xres3 = self.relu(self.bn(xres3))

        x_local = (self.sigmoid((self.conv2d2(xres2))))*y + (self.sigmoid((self.conv2d2(xres3))))*y

        local_global=torch.cat([x_global, x_local], dim=1)
        # b1,c1,h1,w1=local_global.size()
        # local_global = local_global.view(b1,2,c1//2,h1,w1)
        # local_global = torch.transpose(local_global,1,2).contiguous()
        # local_global = local_global.view(b1,-1,h1,w1)
        # local_global = self.convlast(self.sigmoid(local_global))
        return local_global

if __name__ == '__main__':
    input = torch.randn(2,8,80,80)
    input1 = torch.randn(2, 8, 80, 80)
    model = MPCAFF(8)
    output = model(input,input1)
    print(output.shape)
