import torch

import torch.nn as nn
import torch.nn.functional as F









class LN2d(nn.Module):
    """A LayerNorm variant, popularized by Transformers, that performs
    pointwise mean and variance normalization over the channel dimension for
    inputs that have shape (batch_size, channels, height, width)."""

    def __init__(self, normalized_shape, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.normalized_shape = (normalized_shape, )

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x

class _BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

        self.down = None
        if stride != 1 or in_ch != out_ch:
            self.down = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        identity = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.down is not None:
            identity = self.down(x)
        return self.act(out + identity)


class ResNetBEV(nn.Module):
    """
    Returns C2..C5 like a standard ResNet backbone (no maxpool stem).
    Input/Output spatial order is whatever you use; just be consistent.
    """
    def __init__(self, cin, base=64, depth=10, norm='bn'):
        super().__init__()
        if depth == 10:
            layers = [1, 1, 1, 1]
        elif depth == 18:
            layers = [2, 2, 2, 2]
        else:
            raise ValueError("depth must be 10 or 18")
        
        self.cin = cin

        # Stem: keep resolution
        self.stem = nn.Sequential(
            nn.Conv2d(cin, base, 3, padding=1, bias=False),
            nn.BatchNorm2d(base),
            nn.ReLU(inplace=True),
        )

        # Standard stage widths for BasicBlock ResNet
        c2, c3, c4, c5 = base, base * 2, base * 4, base * 8
        self.layer1 = self._make_stage(base,  c2, layers[0], stride=1)  # C2
        self.layer2 = self._make_stage(c2,    c3, layers[1], stride=2)  # C3
        self.layer3 = self._make_stage(c3,    c4, layers[2], stride=2)  # C4
        self.layer4 = self._make_stage(c4,    c5, layers[3], stride=2)  # C5

        self.out_channels = (c2, c3, c4, c5)
        
        assert norm in ('bn', 'gn', 'ln'), "norm must be 'bn', 'gn', or 'ln'"
        if norm == 'gn':
            gn = 32  # default group number
            for parent in self.modules():
                for name, child in parent.named_children():
                    if isinstance(child, nn.BatchNorm2d):
                        setattr(parent, name, nn.GroupNorm(gn, child.num_features))

        elif norm == 'ln':
            for parent in self.modules():
                for name, child in parent.named_children():
                    if isinstance(child, nn.BatchNorm2d):
                        setattr(parent, name, LN2d(child.num_features))

    @staticmethod
    def _make_stage(in_ch, out_ch, blocks, stride):
        layers = [_BasicBlock(in_ch, out_ch, stride=stride)]
        for _ in range(1, blocks):
            layers.append(_BasicBlock(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return x, c2, c3, c4, c5


class FPNBEV(nn.Module):
    """
    Standard top-down FPN producing P2..P5, all with fpn_dim channels.
    """
    def __init__(self, in_channels_list, fpn_dim=256):
        super().__init__()
        c2, c3, c4, c5 = in_channels_list
        self.lat2 = nn.Conv2d(c2, fpn_dim, 1)
        self.lat3 = nn.Conv2d(c3, fpn_dim, 1)
        self.lat4 = nn.Conv2d(c4, fpn_dim, 1)
        self.lat5 = nn.Conv2d(c5, fpn_dim, 1)

        self.out2 = nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1)
        self.out3 = nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1)
        self.out4 = nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1)
        self.out5 = nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1)

    def forward(self, c2, c3, c4, c5):
        p5 = self.lat5(c5)
        p4 = self.lat4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="nearest")
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="nearest")

        p5 = self.out5(p5)
        p4 = self.out4(p4)
        p3 = self.out3(p3)
        p2 = self.out2(p2)
        return p2, p3, p4, p5




class LN3d(nn.Module):
    """
    LayerNorm over channel dimension for 5D tensors shaped (B, C, D, H, W).
    Matches the LN2d behavior just extended to 3D volumes.
    """
    def __init__(self, normalized_shape: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None, None] * x + self.bias[:, None, None, None]
        return x

class BasicBlock3D(nn.Module):
    """ResNet BasicBlock using Conv3d + LN3d + ReLU, preserving shape."""
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm1 = LN3d(channels, eps=eps)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = LN3d(channels, eps=eps)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act(out + identity)


class MiniSECONDEncoderDense(nn.Module):
    """
    Input:  (B, C_in, H, W, Z) with H=W=128, Z=16 by your convention
    Output: (B, 256, H, W) via Z:16->8->4 and C:3->16->32->64 then flatten (64*4)
    """
    def __init__(self, in_channels: int = 3, eps: float = 1e-6):
        super().__init__()

        # stem: 3 -> 16
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, 16, kernel_size=3, stride=1, padding=1, bias=False),
            LN3d(16, eps=eps),
            nn.ReLU(inplace=True),
        )

        # stage1 refine @16 then Z-downsample -> 32 (Z:16->8)
        self.s1 = nn.Sequential(BasicBlock3D(16, eps=eps), BasicBlock3D(16, eps=eps))
        self.zdown1 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size=3, stride=(2, 1, 1), padding=1, bias=False),
            LN3d(32, eps=eps),
            nn.ReLU(inplace=True),
        )

        # stage2 refine @32 then Z-downsample -> 64 (Z:8->4)
        self.s2 = nn.Sequential(BasicBlock3D(32, eps=eps), BasicBlock3D(32, eps=eps))
        self.zdown2 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=3, stride=(2, 1, 1), padding=1, bias=False),
            LN3d(64, eps=eps),
            nn.ReLU(inplace=True),
        )

        # stage3 refine @64 (no downsample)
        self.s3 = nn.Sequential(BasicBlock3D(64, eps=eps), BasicBlock3D(64, eps=eps))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B,C,H,W,Z) -> (B,C,Z,H,W) for Conv3d
        x = x.permute(0, 1, 4, 2, 3).contiguous()

        x = self.stem(x)     # (B,16,16,H,W)
        x = self.s1(x)
        x = self.zdown1(x)   # (B,32, 8,H,W)
        x = self.s2(x)
        x = self.zdown2(x)   # (B,64, 4,H,W)
        x = self.s3(x)

        # flatten Z into channels: (B,64,4,H,W) -> (B,256,H,W)
        b, c, z, h, w = x.shape
        return x.permute(0, 1, 3, 4, 2).contiguous().view(b, c * z, h, w)