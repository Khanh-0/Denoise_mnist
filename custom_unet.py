"""
Custom UNet2D cho DDPM (thuần PyTorch, không dùng diffusers.UNet2DModel).

Kiến trúc match đúng config gốc của bạn:
    in_channels=1, out_channels=1
    layers_per_block=2
    block_out_channels=(128, 128, 256, 512)
    down_block_types=(DownBlock2D, DownBlock2D, AttnDownBlock2D, DownBlock2D)
    up_block_types=(UpBlock2D, AttnUpBlock2D, UpBlock2D, UpBlock2D)

Dùng làm drop-in thay thế cho diffusers.UNet2DModel:
    output = unet(sample, timestep)
    model_output = output.sample   # hoặc output["sample"]
"""

from logging import config
import math
from dataclasses import dataclass
from typing import Sequence
from config import config

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------
# 1. Timestep embedding (sinusoidal, giống diffusers.get_timestep_embedding)
# ----------------------------------------------------------------------


class GaussianFourierProjection(nn.Module):
    def __init__(self, embedding_size = 128 , scale = 30.0):
        super().__init__()
        
        self.W = nn.Parameter(
            torch.randn(embedding_size) * scale ,
            requires_grad=False,
        )
    
    def forward(self , timestep):
        timestep = timestep.float()
        x = timestep[:,None] * self.W[None] * 2* math.pi
        
        return torch.cat(
            [
                torch.sin(x),
                torch.cos(x),
            ], dim = -1
        )


class TimestepEmbedding(nn.Module):
    def __init__(self, in_dim: int, time_embed_dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_dim, time_embed_dim)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim)

    def forward(self, x):
        x = self.linear_1(x)
        x = self.act(x)
        x = self.linear_2(x)
        return x


# ----------------------------------------------------------------------
# 2. ResBlock (Conv + GroupNorm + SiLU + time embedding injection)
# ----------------------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_embed_dim: int, num_groups: int = 32):
        super().__init__()
        groups1 = min(num_groups, in_ch) if in_ch % min(num_groups, in_ch) == 0 else 1
        groups2 = min(num_groups, out_ch) if out_ch % min(num_groups, out_ch) == 0 else 1

        self.norm1 = nn.GroupNorm(groups1, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)

        self.time_proj = nn.Linear(time_embed_dim, out_ch)

        self.norm2 = nn.GroupNorm(groups2, out_ch)
        self.dropout = nn.Dropout(0.0)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)

        self.act = nn.SiLU()

        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.act(self.norm1(x))
        h = self.conv1(h)

        h = h + self.time_proj(self.act(t_emb))[:, :, None, None]

        h = self.act(self.norm2(h))
        h = self.dropout(h)
        h = self.conv2(h)

        return (h + self.skip(x))/ math.sqrt(2.0)


# ----------------------------------------------------------------------
# 3. Self-Attention block (dùng ở resolution thấp)
# ----------------------------------------------------------------------
class AttentionBlock(nn.Module):
    def __init__(self, channels: int, num_groups: int = 32):
        super().__init__()
        groups = min(num_groups, channels) if channels % min(num_groups, channels) == 0 else 1
        self.norm = nn.GroupNorm(groups, channels)
        self.q = nn.Conv2d(channels, channels, 1)
        self.k = nn.Conv2d(channels, channels, 1)
        self.v = nn.Conv2d(channels, channels, 1)
        self.proj_out = nn.Conv2d(channels, channels, 1)
        self.scale = channels ** -0.5

    def forward(self, x):
        b, c, h, w = x.shape
        residual = x
        x = self.norm(x)

        q = self.q(x).reshape(b, c, h * w).permute(0, 2, 1)   # (B, HW, C)
        k = self.k(x).reshape(b, c, h * w)                    # (B, C, HW)
        v = self.v(x).reshape(b, c, h * w).permute(0, 2, 1)   # (B, HW, C)

        attn = torch.softmax(torch.bmm(q, k) * self.scale, dim=-1)  # (B, HW, HW)
        out = torch.bmm(attn, v)                                    # (B, HW, C)
        out = out.permute(0, 2, 1).reshape(b, c, h, w)
        out = self.proj_out(out)

        return residual + out


# ----------------------------------------------------------------------
# 4. Down / Up sample
# ----------------------------------------------------------------------
class Downsample2D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample2D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


# ----------------------------------------------------------------------
# 5. Down / Up blocks (mỗi block gồm layers_per_block ResBlock (+Attention))
# ----------------------------------------------------------------------
class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_embed_dim, num_layers, add_attn, add_downsample):
        super().__init__()
        resnets, attns = [], []
        for i in range(num_layers):
            resnets.append(ResBlock(in_ch if i == 0 else out_ch, out_ch, time_embed_dim))
            attns.append(AttentionBlock(out_ch) if add_attn else None)
        self.resnets = nn.ModuleList(resnets)
        self.attns = nn.ModuleList(attns)
        self.downsample = Downsample2D(out_ch) if add_downsample else None

    def forward(self, x, t_emb):
        skips = []
        for resnet, attn in zip(self.resnets, self.attns):
            x = resnet(x, t_emb)
            if attn is not None:
                x = attn(x)
            skips.append(x)
        if self.downsample is not None:
            x = self.downsample(x)
            skips.append(x)
        return x, skips


class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch, prev_out_ch, time_embed_dim, num_layers, add_attn, add_upsample):
        super().__init__()
        resnets, attns = [], []
        for i in range(num_layers):
            # channel của skip connection tương ứng
            skip_ch = in_ch if (i == num_layers - 1) else out_ch
            res_in = prev_out_ch + skip_ch if i == 0 else out_ch + skip_ch
            resnets.append(ResBlock(res_in, out_ch, time_embed_dim))
            attns.append(AttentionBlock(out_ch) if add_attn else None)
        self.resnets = nn.ModuleList(resnets)
        self.attns = nn.ModuleList(attns)
        self.upsample = Upsample2D(out_ch) if add_upsample else None

    def forward(self, x, skips, t_emb):
        for resnet, attn in zip(self.resnets, self.attns):
            skip = skips.pop()
            x = torch.cat([x, skip], dim=1)
            x = resnet(x, t_emb)
            if attn is not None:
                x = attn(x)
        if self.upsample is not None:
            x = self.upsample(x)
        return x


class MidBlock(nn.Module):
    def __init__(self, channels, time_embed_dim):
        super().__init__()
        self.resnet1 = ResBlock(channels, channels, time_embed_dim)
        self.attn = AttentionBlock(channels)
        self.resnet2 = ResBlock(channels, channels, time_embed_dim)

    def forward(self, x, t_emb):
        x = self.resnet1(x, t_emb)
        x = self.attn(x)
        x = self.resnet2(x, t_emb)
        return x


# ----------------------------------------------------------------------
# 6. UNet chính - drop-in thay thế diffusers.UNet2DModel
# ----------------------------------------------------------------------
@dataclass
class UNetOutput:
    sample: torch.Tensor

    def __getitem__(self, key):
        # cho phép dùng cả output['sample'] lẫn output.sample
        return getattr(self, key)


class CustomUNet2D(nn.Module):
    def __init__(
        self,
        sample_size: int,
        in_channels: int = 1,
        out_channels: int = 1,
        layers_per_block: int = 2,
        block_out_channels: Sequence[int] = (128, 128, 256, 512),
        down_attn: Sequence[bool] = (False, False, True, False),
        up_attn: Sequence[bool] = (False, True, False, False),
    ):
        super().__init__()
        self.sample_size = sample_size
        time_embed_dim = block_out_channels[0] * 4

        self.time_proj = GaussianFourierProjection(block_out_channels[0]//2,config.fourier_scale)
        
        self.time_embedding = TimestepEmbedding(in_dim= block_out_channels[0] , time_embed_dim= time_embed_dim)
        self.class_embedding = nn.Embedding(config.num_classes, time_embed_dim)

        self.conv_in = nn.Conv2d(in_channels, block_out_channels[0], 3, padding=1)

        # ---- Down path ----
        self.down_blocks = nn.ModuleList()
        in_ch = block_out_channels[0]
        for i, out_ch in enumerate(block_out_channels):
            is_last = i == len(block_out_channels) - 1
            self.down_blocks.append(
                DownBlock(
                    in_ch=in_ch,
                    out_ch=out_ch,
                    time_embed_dim=time_embed_dim,
                    num_layers=layers_per_block,
                    add_attn=down_attn[i],
                    add_downsample=not is_last,
                )
            )
            in_ch = out_ch

        # ---- Mid ----
        self.mid_block = MidBlock(block_out_channels[-1], time_embed_dim)

        # ---- Up path ----
        self.up_blocks = nn.ModuleList()
        reversed_channels = list(reversed(block_out_channels))
        prev_out_ch = reversed_channels[0]
        for i, out_ch in enumerate(reversed_channels):
            is_last = i == len(reversed_channels) - 1
            in_ch_for_skip = reversed_channels[min(i + 1, len(reversed_channels) - 1)]
            self.up_blocks.append(
                UpBlock(
                    in_ch=in_ch_for_skip,
                    out_ch=out_ch,
                    prev_out_ch=prev_out_ch,
                    time_embed_dim=time_embed_dim,
                    num_layers=layers_per_block + 1,
                    add_attn=up_attn[i],
                    add_upsample=not is_last,
                )
            )
            prev_out_ch = out_ch

        # ---- Out ----
        out_groups = min(32, block_out_channels[0])
        self.conv_norm_out = nn.GroupNorm(out_groups, block_out_channels[0])
        self.conv_act = nn.SiLU()
        self.conv_out = nn.Conv2d(block_out_channels[0], out_channels, 3, padding=1)

    @property
    def device(self):
        # diffusers.UNet2DModel có sẵn .device, nn.Module thuần thì không -> tự thêm vào
        return next(self.parameters()).device

    def forward(self, sample: torch.Tensor, timestep, class_labels = None) -> UNetOutput:
        if not torch.is_tensor(timestep):
            timestep = torch.tensor([timestep], device=sample.device)
        if timestep.dim() == 0:
            timestep = timestep[None]
        timestep = timestep.expand(sample.shape[0]).to(sample.device)

        t_emb = self.time_proj(timestep)
        t_emb = self.time_embedding(t_emb)
        if class_labels is not None:
            class_emb = self.class_embedding(class_labels)
            t_emb = t_emb + class_emb
        t_emb = t_emb.to(sample.dtype)  # match dtype of input sample
        
        x = self.conv_in(sample)

        all_skips = [x]
        for down_block in self.down_blocks:
            x, skips = down_block(x, t_emb)
            all_skips.extend(skips)

        x = self.mid_block(x, t_emb)

        for up_block in self.up_blocks:
            x = up_block(x, all_skips, t_emb)

        x = self.conv_norm_out(x)
        x = self.conv_act(x)
        x = self.conv_out(x)

        return UNetOutput(sample=x)


# ----------------------------------------------------------------------
# 7. Cách dùng - thay thế trực tiếp cho model của bạn
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # ví dụ giữ nguyên config gốc của bạn
    model = CustomUNet2D(
        sample_size=config.image_size,
        in_channels= config.in_channels,
        out_channels= config.out_channels,
        layers_per_block=config.layers_per_block,
        block_out_channels=config.model_channels,
        down_attn=config.down_attn,
        up_attn=config.up_attn,
    )

    x = torch.randn(2, config.in_channels, config.image_size, config.image_size)
    t = torch.randint(0, config.num_train_timesteps, (2,))
    out = model(x, t)
    print("Output shape:", out.sample.shape)
# torch.Size([2, config.out_channels, config.image_size, config.image_size])