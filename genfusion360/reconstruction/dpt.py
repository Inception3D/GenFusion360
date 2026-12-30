# Modified for GenFusion360. See licenses/.
# inspired by https://github.com/DepthAnything/Depth-Anything-V2
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class DPTHead(nn.Module):
    """Reassemble and fuse four feature maps, with an RGB skip connection."""

    def __init__(self, dim_in, features, out_channels):
        super().__init__()
        self.norm = nn.LayerNorm(dim_in)
        # Projection layers for each output channel from tokens.
        self.projects = nn.ModuleList(
            [
                nn.Conv2d(in_channels=dim_in, out_channels=oc, kernel_size=1, stride=1, padding=0)
                for oc in out_channels
            ]
        )
        # Resize layers for upsampling feature maps.
        self.resize_layers = nn.ModuleList(
            [
                nn.ConvTranspose2d(
                    in_channels=out_channels[0],
                    out_channels=out_channels[0],
                    kernel_size=4,
                    stride=4,
                    padding=0,
                ),
                nn.ConvTranspose2d(
                    in_channels=out_channels[1],
                    out_channels=out_channels[1],
                    kernel_size=2,
                    stride=2,
                    padding=0,
                ),
                nn.Identity(),
                nn.Conv2d(
                    in_channels=out_channels[3],
                    out_channels=out_channels[3],
                    kernel_size=3,
                    stride=2,
                    padding=1,
                ),
            ]
        )
        # The layer names match the trained DPT checkpoint.
        self.scratch = nn.Module()
        for i, dim in enumerate(out_channels, 1):
            setattr(self.scratch, f"layer{i}_rn", nn.Conv2d(dim, features, 3, padding=1, bias=False))
        for i in range(1, 5):
            setattr(self.scratch, f"refinenet{i}", FeatureFusionBlock(features, has_residual=i < 4))
        self.scratch.output_conv1 = nn.Conv2d(features, features // 2, 3, 1, 1)
        self.input_merger = nn.Sequential(nn.Conv2d(3, features // 2, 7, 1, 3), nn.ReLU())

    def scratch_forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        """Fuse coarse-to-fine features and project them to the dense query width."""
        layer_1, layer_2, layer_3, layer_4 = features

        layer_1_rn = self.scratch.layer1_rn(layer_1)
        layer_2_rn = self.scratch.layer2_rn(layer_2)
        layer_3_rn = self.scratch.layer3_rn(layer_3)
        layer_4_rn = self.scratch.layer4_rn(layer_4)

        out = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])
        del layer_4_rn, layer_4

        out = self.scratch.refinenet3(out, layer_3_rn, size=layer_2_rn.shape[2:])
        del layer_3_rn, layer_3

        out = self.scratch.refinenet2(out, layer_2_rn, size=layer_1_rn.shape[2:])
        del layer_2_rn, layer_2

        out = self.scratch.refinenet1(out, layer_1_rn)
        del layer_1_rn, layer_1

        out = self.scratch.output_conv1(out)
        return out


class ResidualConvUnit(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.conv1 = nn.Conv2d(features, features, 3, padding=1)
        self.conv2 = nn.Conv2d(features, features, 3, padding=1)

    def forward(self, x):
        # In the trained DPT the skip also sees the initial in-place ReLU.
        x = F.relu(x, inplace=True)
        return self.conv2(F.relu(self.conv1(x), inplace=True)) + x


class FeatureFusionBlock(nn.Module):
    def __init__(self, features, has_residual):
        super().__init__()
        self.out_conv = nn.Conv2d(features, features, 1)
        self.resConfUnit1 = ResidualConvUnit(features) if has_residual else None
        self.resConfUnit2 = ResidualConvUnit(features)

    def forward(self, x, skip=None, size=None):
        if self.resConfUnit1 is not None:
            x = x + self.resConfUnit1(skip)
        x = self.resConfUnit2(x)
        return self.out_conv(custom_interpolate(x, size))


def custom_interpolate(x, size=None):
    """Split large view batches to keep interpolation within CUDA's index limit."""
    if size is None:
        size = (x.shape[-2] * 2, x.shape[-1] * 2)
    count = size[0] * size[1] * x.shape[0] * x.shape[1]
    chunks = 1 + count // 1610612736
    if chunks == 1:
        return F.interpolate(x, size=size, mode="bilinear", align_corners=True)
    return torch.cat(
        [F.interpolate(part, size=size, mode="bilinear", align_corners=True) for part in x.chunk(chunks)],
        dim=0,
    ).contiguous()


class _ViewAwareConv(nn.Module):
    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        self.conv = conv
        self.pad = conv.padding
        self.equirect = True
        conv.padding = (0, 0)

    def forward(self, x):
        ph, pw = self.pad
        if self.equirect:
            if pw:
                x = F.pad(x, (pw, pw, 0, 0), mode="circular")
            if ph:
                x = F.pad(x, (0, 0, ph, ph), mode="replicate")
        elif ph or pw:
            x = F.pad(x, (pw, pw, ph, ph))
        return self.conv(x)


def _make_view_aware(module, wrapped):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv2d) and any(child.padding):
            new_child = _ViewAwareConv(child)
            setattr(module, name, new_child)
            wrapped.append(new_child)
        else:
            _make_view_aware(child, wrapped)


class DVLTQueryDPT(nn.Module):
    """Returns a full-resolution [S,channels,H,W] map for projective anchor query.

    The four maps remain separate until DPT reassembles and fuses them. RGB is
    injected at output resolution through a learned convolution. All
    spatial convolutions wrap horizontally for ERP; DPT's planar UV position
    embedding is disabled because it makes the panorama seam discontinuous.
    The same convolutions use ordinary zero padding for pinhole views.
    """

    def __init__(self, token_dim=768, channels=128):
        super().__init__()
        self.token_dim = token_dim
        self.head = DPTHead(token_dim, channels * 2, [64, 96, 128, 128])
        self._view_aware_convs = []
        _make_view_aware(self.head, self._view_aware_convs)

    def forward(self, maps, images, equirect):
        n, c, gh, gw = maps.shape
        if c != 4 * self.token_dim or images.shape[-2:] != (gh * 14, gw * 14):
            raise ValueError("Expected four aligned DINO feature maps and RGB")
        mixed = torch.is_tensor(equirect) and equirect.numel() > 1
        if mixed or torch.is_grad_enabled():
            views = []
            for i in range(n):
                args = (maps[i : i + 1], images[i : i + 1], bool(equirect[i]) if mixed else bool(equirect))
                views.append(
                    checkpoint(self._projected, *args, use_reentrant=False)
                    if torch.is_grad_enabled()
                    else self._projected(*args)
                )
            return torch.cat(views)
        return self._projected(maps, images, bool(equirect))

    def _projected(self, maps, images, equirect):
        # Set the padding mode here as checkpoint recomputation can change view order.
        for conv in self._view_aware_convs:
            conv.equirect = equirect
        s, _, gh, gw = maps.shape
        features = []
        for m, project, resize in zip(
            maps.split(self.token_dim, dim=1), self.head.projects, self.head.resize_layers
        ):
            m = self.head.norm(m.flatten(2).transpose(1, 2))
            m = m.transpose(1, 2).reshape(s, self.token_dim, gh, gw)
            features.append(resize(project(m)))
        fused = self.head.scratch_forward(features)
        fused = custom_interpolate(fused, size=images.shape[-2:])
        fused = fused + self.head.input_merger(images)

        return fused
