"""GS-FPN neck for MMDetection 2.28.2.

GS-FPN combines dynamic geometric alignment (DGA) for adjacent pyramid levels
and contextual semantic retrieval (CSR) for long-range information transfer in
a four-level feature pyramid.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmcv.runner import BaseModule, auto_fp16
from mmdet.models.builder import NECKS


class DGA(nn.Module):
    """Dynamic Geometric Alignment for two adjacent feature levels.

    Args:
        channels (int): Channel count shared by both inputs.
        flow_groups (int): Preferred group count for the difference
            convolution. The greatest common divisor with ``channels`` is
            used, so the convolution always has a valid group count.
        norm_cfg (dict): Normalization configuration for ``ConvModule``.
        act_cfg (dict): Activation configuration for ``ConvModule``.
    """

    def __init__(self,
                 channels,
                 flow_groups=32,
                 norm_cfg=dict(
                     type='GN', num_groups=32, requires_grad=True),
                 act_cfg=dict(type='Swish')):
        super().__init__()
        self.channels = channels
        self.flow_groups = math.gcd(channels, flow_groups) or 1

        self.alpha = nn.Parameter(torch.tensor(0.0))
        self.beta = nn.Parameter(torch.tensor(0.0))

        self.diff_conv = ConvModule(
            in_channels=channels * 2,
            out_channels=channels,
            kernel_size=3,
            padding=1,
            groups=self.flow_groups,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            inplace=False)
        self.pred_conv = nn.Conv2d(channels + 1, 2, kernel_size=1)

    def reset_special_parameters(self):
        """Use small initial offsets after the generic Xavier init."""
        nn.init.normal_(self.pred_conv.weight, mean=0.0, std=1e-3)
        if self.pred_conv.bias is not None:
            nn.init.constant_(self.pred_conv.bias, 0.0)

    @staticmethod
    def _get_semantic_energy(x):
        batch_size = x.shape[0]
        energy = torch.norm(x, p=2, dim=1, keepdim=True)
        max_energy = energy.detach().flatten(1).max(dim=1)[0]
        max_energy = max_energy.view(batch_size, 1, 1, 1)
        return energy / (max_energy + 1e-6)

    @staticmethod
    def _get_base_grid(batch_size, height, width, device, dtype):
        y_coords = torch.arange(height, device=device, dtype=dtype)
        x_coords = torch.arange(width, device=device, dtype=dtype)
        # ``indexing`` was added after early PyTorch versions supported by
        # MMDetection 2.x, so retain a compatibility fallback.
        try:
            grid_y, grid_x = torch.meshgrid(
                y_coords, x_coords, indexing='ij')
        except TypeError:
            grid_y, grid_x = torch.meshgrid(y_coords, x_coords)

        grid_x = 2.0 * (grid_x + 0.5) / max(width, 1) - 1.0
        grid_y = 2.0 * (grid_y + 0.5) / max(height, 1) - 1.0
        base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
        return base_grid.expand(batch_size, -1, -1, -1)

    def forward(self, low_feat, high_feat, max_offset_px=3.0):
        """Fuse ``high_feat`` into ``low_feat`` at the latter's resolution."""
        if low_feat.ndim != 4 or high_feat.ndim != 4:
            raise ValueError('DGA inputs must be 4D NCHW tensors')
        if low_feat.shape[:2] != high_feat.shape[:2]:
            raise ValueError('DGA inputs must share batch and channel sizes')

        batch_size, _, height, width = low_feat.shape
        if high_feat.shape[-2:] != (height, width):
            high_feat_up = F.interpolate(
                high_feat, size=(height, width), mode='nearest')
        else:
            high_feat_up = high_feat

        interleaved = torch.stack([low_feat, high_feat_up], dim=2)
        interleaved = interleaved.reshape(
            batch_size, self.channels * 2, height, width)
        diff_feat = self.diff_conv(interleaved)

        energy_prior = self._get_semantic_energy(high_feat_up)
        preds = self.pred_conv(torch.cat([diff_feat, energy_prior], dim=1))
        raw_dx, raw_dy = preds[:, 0], preds[:, 1]

        max_offset_x = 2.0 * max_offset_px / max(width, 1)
        max_offset_y = 2.0 * max_offset_px / max(height, 1)
        scale = 1.0 + torch.tanh(self.beta) * energy_prior.squeeze(1)
        dx = torch.tanh(raw_dx * scale) * max_offset_x
        dy = torch.tanh(raw_dy * scale) * max_offset_y

        offset = torch.stack([dx, dy], dim=-1)
        base_grid = self._get_base_grid(
            batch_size,
            height,
            width,
            low_feat.device,
            offset.dtype)
        deform_grid = base_grid + offset

        # Grid and input must share a dtype under AMP on CUDA.
        deform_grid = deform_grid.to(dtype=high_feat_up.dtype)
        warped_high = F.grid_sample(
            high_feat_up,
            deform_grid,
            mode='bilinear',
            padding_mode='border',
            align_corners=False)
        modulation = 1.0 + torch.tanh(self.alpha) * energy_prior
        return low_feat + warped_high * modulation


class CSR(nn.Module):
    """Contextual Semantic Retrieval for cross-level communication."""

    def __init__(self,
                 channels,
                 proto_channels=64,
                 pool_size=4,
                 norm_cfg=dict(
                     type='GN', num_groups=32, requires_grad=True),
                 act_cfg=dict(type='Swish'),
                 init_relay_logit=-1.5):
        super().__init__()
        if proto_channels <= 0 or pool_size <= 0:
            raise ValueError('proto_channels and pool_size must be positive')

        self.channels = channels
        self.proto_channels = proto_channels
        self.pool_size = pool_size

        self.source_proj = ConvModule(
            channels,
            proto_channels,
            kernel_size=1,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            inplace=False)
        self.source_smooth = ConvModule(
            proto_channels,
            proto_channels,
            kernel_size=3,
            padding=1,
            groups=proto_channels,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            inplace=False)
        self.target_proj = ConvModule(
            channels,
            proto_channels,
            kernel_size=1,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            inplace=False)

        self.q_proj = nn.Conv2d(proto_channels, proto_channels, kernel_size=1)
        self.k_proj = nn.Linear(proto_channels, proto_channels)
        self.v_proj = nn.Linear(proto_channels, proto_channels)
        self.context_refine = ConvModule(
            proto_channels,
            proto_channels,
            kernel_size=3,
            padding=1,
            groups=proto_channels,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            inplace=False)
        self.out_proj = nn.Conv2d(proto_channels, channels, kernel_size=1)

        self.energy_beta = nn.Parameter(torch.tensor(0.0))
        self.attn_scale = nn.Parameter(torch.tensor(4.0))
        self.relay_logit = nn.Parameter(torch.tensor(init_relay_logit))

    @staticmethod
    def _get_semantic_energy(x):
        batch_size = x.shape[0]
        energy = torch.norm(x, p=2, dim=1, keepdim=True)
        max_energy = energy.detach().flatten(1).max(dim=1)[0]
        max_energy = max_energy.view(batch_size, 1, 1, 1)
        return energy / (max_energy + 1e-6)

    def _build_tokens(self, source_proto):
        local_tokens = F.adaptive_avg_pool2d(
            source_proto, (self.pool_size, self.pool_size))
        global_token = F.adaptive_avg_pool2d(source_proto, 1)
        local_tokens = local_tokens.flatten(2).transpose(1, 2)
        global_token = global_token.flatten(2).transpose(1, 2)
        return torch.cat([local_tokens, global_token], dim=1)

    def forward(self, target_feat, source_feat):
        if target_feat.ndim != 4 or source_feat.ndim != 4:
            raise ValueError('CSR inputs must be 4D NCHW tensors')
        if target_feat.shape[:2] != source_feat.shape[:2]:
            raise ValueError('CSR inputs must share batch and channel sizes')

        batch_size, _, height, width = target_feat.shape
        source_proto = self.source_smooth(self.source_proj(source_feat))
        energy_prior = self._get_semantic_energy(source_proto)
        source_proto = source_proto * (
            1.0 + 0.25 * torch.tanh(self.energy_beta) * energy_prior)

        tokens = self._build_tokens(source_proto)
        target_proto = self.target_proj(target_feat)
        query = self.q_proj(target_proto).flatten(2).transpose(1, 2)
        key = self.k_proj(tokens)
        value = self.v_proj(tokens)

        query = F.normalize(query, p=2, dim=-1)
        key = F.normalize(key, p=2, dim=-1)
        attention = torch.matmul(query, key.transpose(1, 2))
        attention = attention * self.attn_scale.clamp(1.0, 16.0)
        attention = F.softmax(attention, dim=-1)

        context = torch.matmul(attention, value)
        context = context.transpose(1, 2).reshape(
            batch_size, self.proto_channels, height, width)
        delta = self.out_proj(self.context_refine(context))
        relay_strength = 0.1 * torch.sigmoid(self.relay_logit)
        return target_feat + relay_strength * delta


@NECKS.register_module()
class GS_FPN(BaseModule):
    """Geometry-aware and semantic-relay feature pyramid network.

    Args:
        in_channels (list[int]): Backbone channel count for each input level,
            ordered from high to low spatial resolution.
        out_channels (int): Output channel count for every pyramid level.
        num_outs (int): Number of output levels. It must be no smaller than
            the number of input levels.
        norm_cfg (dict): Normalization configuration.
        act_cfg (dict): Activation configuration used inside DGA and CSR.
        flow_groups (int): Preferred DGA group count.
        max_offset_list (sequence[float]): Maximum DGA offset in pixels for
            each adjacent fusion, ordered from the shallowest pair upward.
        proto_channels (int): CSR prototype channel count.
        relay_pool_size (int): Spatial pooling size used to build CSR tokens.
        use_long_p5_p3 (bool): Enable P5-to-P3 CSR for four input levels.
        use_long_p4_p2 (bool): Enable P4-to-P2 CSR for four input levels.
        init_cfg (dict, optional): MMCV initialization configuration.
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 num_outs=5,
                 norm_cfg=dict(
                     type='GN', num_groups=32, requires_grad=True),
                 act_cfg=dict(type='Swish'),
                 flow_groups=32,
                 max_offset_list=(2.0, 3.0, 4.0),
                 proto_channels=64,
                 relay_pool_size=4,
                 use_long_p5_p3=True,
                 use_long_p4_p2=True,
                 init_cfg=dict(
                     type='Xavier',
                     layer=['Conv2d', 'Linear'],
                     distribution='uniform')):
        super().__init__(init_cfg)
        if not isinstance(in_channels, list) or len(in_channels) < 2:
            raise ValueError('in_channels must be a list with at least 2 items')
        if num_outs < len(in_channels):
            raise ValueError('num_outs must be >= the number of input levels')
        if len(max_offset_list) != len(in_channels) - 1:
            raise ValueError(
                'max_offset_list must match the number of adjacent fusions')

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_ins = len(in_channels)
        self.num_outs = num_outs
        self.max_offset_list = tuple(float(x) for x in max_offset_list)
        self.use_long_p5_p3 = use_long_p5_p3
        self.use_long_p4_p2 = use_long_p4_p2
        self.fp16_enabled = False

        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()
        self.fusion_blocks = nn.ModuleList()
        for index, in_channel in enumerate(in_channels):
            self.lateral_convs.append(
                ConvModule(
                    in_channel,
                    out_channels,
                    kernel_size=1,
                    norm_cfg=norm_cfg,
                    act_cfg=None,
                    inplace=False))
            self.fpn_convs.append(
                ConvModule(
                    out_channels,
                    out_channels,
                    kernel_size=3,
                    padding=1,
                    norm_cfg=norm_cfg,
                    act_cfg=None,
                    inplace=False))
            if index < self.num_ins - 1:
                self.fusion_blocks.append(
                    DGA(
                        channels=out_channels,
                        flow_groups=flow_groups,
                        norm_cfg=norm_cfg,
                        act_cfg=act_cfg))

        self.long_relay_53 = None
        self.long_relay_42 = None
        if self.num_ins == 4 and use_long_p5_p3:
            self.long_relay_53 = CSR(
                channels=out_channels,
                proto_channels=proto_channels,
                pool_size=relay_pool_size,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
                init_relay_logit=-1.5)
        if self.num_ins == 4 and use_long_p4_p2:
            self.long_relay_42 = CSR(
                channels=out_channels,
                proto_channels=proto_channels,
                pool_size=relay_pool_size,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
                init_relay_logit=-2.2)

    def init_weights(self):
        """Apply generic Xavier init, then restore small DGA offsets."""
        super().init_weights()
        for fusion_block in self.fusion_blocks:
            fusion_block.reset_special_parameters()

    @auto_fp16()
    def forward(self, inputs):
        """Build a feature pyramid from backbone outputs."""
        if not isinstance(inputs, (list, tuple)):
            raise TypeError('inputs must be a list or tuple of tensors')
        if len(inputs) != self.num_ins:
            raise ValueError(
                f'expected {self.num_ins} inputs, but received {len(inputs)}')

        laterals = [
            lateral_conv(inputs[index])
            for index, lateral_conv in enumerate(self.lateral_convs)
        ]

        if self.num_ins == 4:
            p2_lat, p3_lat, p4_lat, p5_lat = laterals
            p5 = p5_lat
            p4 = self.fusion_blocks[2](
                p4_lat, p5, self.max_offset_list[2])
            p3 = self.fusion_blocks[1](
                p3_lat, p4, self.max_offset_list[1])
            if self.long_relay_53 is not None:
                p3 = self.long_relay_53(p3, p5)
            p2 = self.fusion_blocks[0](
                p2_lat, p3, self.max_offset_list[0])
            if self.long_relay_42 is not None:
                p2 = self.long_relay_42(p2, p4)
            laterals = [p2, p3, p4, p5]
        else:
            for index in range(self.num_ins - 1, 0, -1):
                fusion_index = index - 1
                laterals[fusion_index] = self.fusion_blocks[fusion_index](
                    laterals[fusion_index],
                    laterals[index],
                    self.max_offset_list[fusion_index])

        outs = [
            self.fpn_convs[index](laterals[index])
            for index in range(self.num_ins)
        ]
        while len(outs) < self.num_outs:
            outs.append(F.max_pool2d(outs[-1], kernel_size=1, stride=2))
        return tuple(outs)
