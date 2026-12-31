# -*- coding: utf-8 -*-
"""SMB-FGB with variable-specific AdaLN and residual gates.

Updated from the supplied 20261111-095013 code (formatting restored).
SMB conditioning is retained per variable, matching the TMB granularity.

Replace denoise_models/PatchDN.py inside the existing project.
Requires the project's dm_layers, PyTorch, timm and einops.
Both branch stacks and separate output heads follow this uploaded version.
This is not the other version with fusion after every layer/diagnostic kwargs.
Retrain the denoising stage for results under this conditioning rule.
Parameter names/shapes match the supplied version, but behavior differs.
"""
import torch
import torch.nn as nn
import numpy as np
import math
from timm.models.vision_transformer import Attention, Mlp
import torch.nn.functional as F
import argparse
from einops import repeat
from .dm_layers.embedders import Time_series_PatchEmbed
from .dm_layers.PatchTST_layers import positional_encoding
def modulate(x, shift, scale):
    """Broadcast modulation across patch positions.

    TMB: x [B*D, N, F], shift/scale [B*D, F].
    SMB: x [B, D, N, F], shift/scale [B, D, F].
    Also accepts the original shared SMB parameters [B, F].
    """
    if shift.shape != scale.shape:
        raise ValueError('shift and scale must have identical shapes')
    if x.ndim not in (3, 4) or shift.ndim not in (2, 3):
        raise ValueError('Expected 3D/4D features and 2D/3D modulation')
    if shift.ndim >= x.ndim:
        raise ValueError('Modulation must omit at least the patch dimension')
    if shift.shape[-1] != x.shape[-1]:
        raise ValueError('Modulation feature dimension mismatch')
    if tuple(shift.shape[:-1]) != tuple(x.shape[:shift.ndim - 1]):
        raise ValueError('Modulation batch/variable dimensions mismatch')
    shape = (*shift.shape[:-1], *((1,) * (x.ndim - shift.ndim)), shift.shape[-1])
    return x * (1 + scale.reshape(shape)) + shift.reshape(shape)
#################################################################################
#                         多尺度分解+MLP-Mixer核心模块                          #
#################################################################################
class FrequencyGateBlock(nn.Module):
    """Frequency-band gating along patches. Input/output: [B, D, N, F].

    Parameters are local to each SMB block; no CEM parameters are shared.
    Positive band widths give S nondegenerate ordered intervals on [0, 1].
    The returned tensor already includes residual fusion.
    """
    def __init__(self, hidden_size, num_bands=6, temperature=10.0,
                 reduction_ratio=4, alpha_init=0.1):
        super().__init__()
        if num_bands is None:
            num_bands = 6
        if isinstance(num_bands, bool) or not isinstance(num_bands, int):
            raise ValueError('num_bands must be a positive integer')
        if num_bands < 1 or not 0 < alpha_init < 1:
            raise ValueError('Require num_bands >= 1 and 0 < alpha_init < 1')
        self.hidden_size = hidden_size
        self.num_bands = num_bands
        self.band_width_logits = nn.Parameter(torch.zeros(num_bands))
        self.temperature_raw = nn.Parameter(torch.tensor(
            math.log(math.expm1(temperature))))
        gate_hidden = max(2 * num_bands // reduction_ratio, 8)
        self.gate_generator = nn.Sequential(
            nn.Linear(2 * num_bands, gate_hidden), nn.ReLU(),
            nn.Dropout(0.1), nn.Linear(gate_hidden, num_bands), nn.Sigmoid())
        self.alpha_logit = nn.Parameter(torch.tensor(
            math.log(alpha_init / (1.0 - alpha_init))))

    def get_split_points(self):
        return torch.softmax(self.band_width_logits, dim=0).cumsum(0)[:-1]

    def forward(self, x, return_details=False):
        if x.ndim != 4 or x.shape[-1] != self.hidden_size:
            raise ValueError('FGB requires [B, D, N, hidden_size]')
        original_dtype = x.dtype
        # FFT in FP32 also supports non-power-of-two patch counts under AMP.
        with torch.autocast(device_type=x.device.type, enabled=False):
            work = x.float()
            mean = work.mean(dim=2, keepdim=True)
            std = work.std(dim=2, keepdim=True, unbiased=False).clamp_min(1e-5)
            spectrum = torch.fft.rfft((work - mean) / std, dim=2, norm='ortho')
            split = self.get_split_points()
            positions = torch.fft.rfftfreq(
                work.shape[2], d=1.0, device=x.device) * 2.0
            temperature = F.softplus(self.temperature_raw) + 1e-4
            if self.num_bands == 1:
                masks = torch.ones(1, spectrum.shape[2], device=x.device)
            else:
                transitions = torch.sigmoid(temperature * (
                    positions.unsqueeze(0) - split.unsqueeze(1)))
                masks = torch.cat((1 - transitions[:1],
                                   transitions[:-1] - transitions[1:],
                                   transitions[-1:]), dim=0)
            # Masks are nonnegative and sum to one at each FFT bin.
            # Avoid materializing [B, D, S, frequency, F] complex tensors.
            # All masks are nonnegative, so |spectrum * mask| = |spectrum| * mask.
            magnitude = spectrum.abs()
            band_stats = []
            for mask in masks.unbind(dim=0):
                band_magnitude = magnitude * mask[None, None, :, None]
                band_stats.append(torch.stack((
                    band_magnitude.mean(dim=(-2, -1)),
                    band_magnitude.std(dim=(-2, -1), unbiased=False)), dim=-1))
                del band_magnitude
            stats = torch.stack(band_stats, dim=2)
            stats = stats.flatten(start_dim=2)
            stats = stats / stats.amax(dim=-1, keepdim=True).clamp_min(1e-8)
            del magnitude, band_stats
        gates = self.gate_generator(stats.to(dtype=x.dtype))
        with torch.autocast(device_type=x.device.type, enabled=False):
            # Distribute the weighted sum before multiplying by the spectrum.
            effective_mask = torch.einsum('bds,sk->bdk', gates.float(), masks)
            weighted = spectrum * effective_mask.unsqueeze(-1)
            filtered = torch.fft.irfft(
                weighted, n=work.shape[2], dim=2, norm='ortho') * std + mean
            alpha = torch.sigmoid(self.alpha_logit)
            out = work + alpha * (filtered - work)
        out = out.to(dtype=original_dtype)
        if return_details:
            return out, {'gates': gates, 'masks': masks,
                         'split_points': split, 'alpha': alpha}
        return out


class ChannelMLP(nn.Module):
    """通道级MLP：专门建模变量间的交互（替代跨变量注意力）"""
    def __init__(self, nvars, hidden_size, mlp_ratio=1):
        super().__init__()
        self.fc1 = nn.Linear(nvars, int(nvars * mlp_ratio))
        self.fc2 = nn.Linear(int(nvars * mlp_ratio), nvars)
        self.act = nn.GELU()
        self.drop = nn.Dropout(0.01)
    def forward(self, x):
        # x: (bs, nvars, patch_num, hidden_size) -> (bs, patch_num, hidden_size, nvars)
        x_perm = x.permute(0, 2, 3, 1)
        x_out = self.drop(self.act(self.fc1(x_perm)))
        x_out = self.drop(self.fc2(x_out))
        # 还原维度：(bs, patch_num, hidden_size, nvars) -> (bs, nvars, patch_num, hidden_size)
        return x_out.permute(0, 3, 1, 2)
class PatchMLP(nn.Module):
    """补丁级MLP：专门建模单变量内的时序交互"""
    def __init__(self, patch_num, hidden_size, mlp_ratio=1):
        super().__init__()
        self.fc1 = nn.Linear(patch_num, int(patch_num * mlp_ratio))
        self.fc2 = nn.Linear(int(patch_num * mlp_ratio), patch_num)
        self.act = nn.GELU()
        self.drop = nn.Dropout(0.01)
    def forward(self, x):
        # x: (bs, nvars, patch_num, hidden_size) -> (bs, nvars, hidden_size, patch_num)
        x_perm = x.permute(0, 1, 3, 2)
        x_out = self.drop(self.act(self.fc1(x_perm)))
        x_out = self.drop(self.fc2(x_out))
        # 还原维度：(bs, nvars, hidden_size, patch_num) -> (bs, nvars, patch_num, hidden_size)
        return x_out.permute(0, 1, 3, 2)
class TrendSeasonDecomposition(nn.Module):
    """轻量化趋势分解：减少池化窗口，保留原始特征"""
    def __init__(self, trend_window=3):
        super().__init__()
        self.trend_window = trend_window
        self.alpha = nn.Parameter(torch.tensor(0.1))  # 趋势分量权重（可学习）
    def forward(self, x):
        # 用滑动平均替代池化，减少维度变化
        B, P, D = x.shape
        trend = torch.zeros_like(x)
        for i in range(P):
            start = max(0, i - self.trend_window//2)
            end = min(P, i + self.trend_window//2 + 1)
            trend[:, i, :] = x[:, start:end, :].mean(dim=1)
        season = x - self.alpha * trend
        return self.alpha * trend, season
#################################################################################
#                          优化后的确定性子网络模块                            #
#################################################################################
class StructuredBlock(nn.Module):
    """SMB: frequency-band gating followed by channel and patch MLPs"""
    def __init__(self, hidden_size, num_heads, nvars, patch_num, mlp_ratio=1, num_freq_bands=6, trend_window=12):
        super().__init__()
        # 多尺度+时序分解
        self.fgb = FrequencyGateBlock(hidden_size, num_bands=num_freq_bands)
        self.ts_decomp = TrendSeasonDecomposition(trend_window=trend_window)  # 无需patch_num
        # 通道/补丁MLP（动态初始化，适配不同nvars/patch_num）
        self.norm_channel = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.norm_patch = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.channel_mlp = ChannelMLP(nvars, hidden_size, mlp_ratio)
        self.patch_mlp = PatchMLP(patch_num, hidden_size, mlp_ratio)
        # 条件调制（复用原结构）
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size)
        )
        self.hidden_size = hidden_size
        self.mlp_ratio = mlp_ratio
    def forward(self, x, c):
        bs, nvars, patch_num, hidden_size = x.shape
        if nvars != self.channel_mlp.fc1.in_features:
            raise ValueError('SMB variable count differs from enc_in')
        if patch_num != self.patch_mlp.fc1.in_features:
            raise ValueError('SMB patch count differs from patch embedder')
        if c.shape != (bs, nvars, hidden_size):
            raise ValueError('SMB conditioning must have shape [B, D, F]')
        # 2. 条件调制参数拆分
        shift_ch, scale_ch, gate_ch, shift_pa, scale_pa, gate_pa = self.adaLN_modulation(c).chunk(6, dim=-1)
        # 3. 多尺度特征融合
        x = self.fgb(x)  # FGB already includes residual fusion
        # 4. 趋势-季节分解（修正维度+返回值处理）
        # 适配ts_decomp输入维度：[bs*nvars, patch_num, hidden_size]
        x_flat = x.reshape(bs * nvars, patch_num, hidden_size)
        trend, season = self.ts_decomp(x_flat)  # 正确接收两个返回值
        x = trend.reshape(bs, nvars, patch_num, hidden_size) + season.reshape(bs, nvars, patch_num, hidden_size)
        # 5. 通道级交互（变量间关联）
        ch_input = modulate(self.norm_channel(x), shift_ch, scale_ch)
        ch_out = self.channel_mlp(ch_input)
        x = x + gate_ch.unsqueeze(2) * ch_out
        # 6. 补丁级交互（时序内关联）
        pa_input = modulate(self.norm_patch(x), shift_pa, scale_pa)
        pa_out = self.patch_mlp(pa_input)
        x = x + gate_pa.unsqueeze(2) * pa_out
        return x
#################################################################################
#                     原有模块（TimestepEmbedder/LabelEmbedder等）              #
#################################################################################
class TimestepEmbedder(nn.Module):
    """时间步嵌入（复用原代码）"""
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding
    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb
class LabelEmbedder(nn.Module):
    """标签嵌入（复用原代码）"""
    def __init__(self, d_model, hidden_size):
        super().__init__()
        self.embedding_table = nn.Linear(d_model, hidden_size, bias=True)
    def forward(self, y):
        embeddings = self.embedding_table(y)
        return embeddings
class PatchDNBlock(nn.Module):
    """不确定性子网络（复用原代码）"""
    def __init__(self, hidden_size, num_heads, mlp_ratio=1, **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )
    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x
class FinalLayer(nn.Module):
    """最终输出层（复用原代码）"""
    def __init__(self, hidden_size, patch_num, context_window):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(hidden_size * patch_num, context_window, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )
    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.flatten(x)
        x = self.linear(x)
        return x
class PatchDN(nn.Module):
    """PatchDN with independent branch stacks and output-level fusion"""
    def __init__(self, MTS_args, depth=2, mlp_ratio=1, learn_sigma=False):
        super().__init__()
        self.learn_sigma = learn_sigma
        self.branch_mode = getattr(MTS_args, 'branch_mode', 'dual')
        if self.branch_mode != 'dual':
            raise ValueError('This output-fusion FGB version supports branch_mode=dual only.')
        if depth < 1:
            raise ValueError('depth must be at least 1')
        self.in_channels = MTS_args.enc_in
        self.out_channels = self.in_channels * 2 if learn_sigma else self.in_channels
        self.num_heads = MTS_args.n_heads_d
        self.context_window = MTS_args.pred_len
        self.condition_hidden_size = MTS_args.d_model_c
        self.hidden_size = MTS_args.d_model_d
        self.use_pretraining_condition = MTS_args.use_pretraining_condition
        # 共享Patch嵌入
        self.x_embedder = Time_series_PatchEmbed(
            self.context_window, MTS_args.patch_size, MTS_args.stride,
            MTS_args.padding_patch, self.hidden_size
        )
        self.patch_num = self.x_embedder.patch_num
        # 条件嵌入
        self.t_embedder = TimestepEmbedder(self.hidden_size)
        if self.use_pretraining_condition:
            self.y_embedder = LabelEmbedder(self.context_window, self.hidden_size)
        else:
            condition_patch_num = getattr(MTS_args, 'condition_patch_num', None)
            if condition_patch_num is None:
                condition_patch_num = getattr(MTS_args, 'target_patch_num', 6)
            self.y_embedder = LabelEmbedder(
                condition_patch_num * self.condition_hidden_size, self.hidden_size)
        # 不确定性子网络（原PatchDNBlock）
        self.uncertain_blocks = nn.ModuleList([
            PatchDNBlock(self.hidden_size, self.num_heads, mlp_ratio=mlp_ratio)
            for _ in range(depth)
        ])
        self.uncertain_final = FinalLayer(self.hidden_size, self.patch_num, self.context_window)
        # 确定性子网络（优化后的多尺度MLP-Mixer）
        smb_num_freq_bands = getattr(MTS_args, 'smb_num_freq_bands', None)
        if smb_num_freq_bands is None:
            smb_num_freq_bands = getattr(MTS_args, 'num_freq_bands', None)
        if smb_num_freq_bands is None:
            smb_num_freq_bands = 6
        self.smb_num_freq_bands = smb_num_freq_bands
        self.structured_blocks = nn.ModuleList([
            StructuredBlock(
                self.hidden_size, self.num_heads, self.in_channels, self.patch_num,
                mlp_ratio=mlp_ratio,
                num_freq_bands=self.smb_num_freq_bands)
            for _ in range(depth)
        ])
        self.structured_norm_final = nn.LayerNorm(self.hidden_size, elementwise_affine=False)
        self.structured_flatten = nn.Flatten(start_dim=-2)
        self.structured_linear = nn.Linear(self.hidden_size * self.patch_num, self.context_window)
        self.structured_adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self.hidden_size, 2 * self.hidden_size)
        )
        # 融合权重
        self.fusion_alpha = nn.Parameter(torch.tensor(0.7))
        self.initialize_weights()
    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)
        for block in self.structured_blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.structured_adaLN[-1].weight, 0)
        nn.init.constant_(self.structured_adaLN[-1].bias, 0)
        nn.init.constant_(self.structured_linear.weight, 0)
        nn.init.constant_(self.structured_linear.bias, 0)
    def forward(self, x, t, y, mode="test", return_details=False,
                detach_details=True, return_branches=False):
        bs, pred_len, nvars = x.shape
        # 1. 共享输入处理
        x_embed = x.permute(0, 2, 1)  # (bs, nvars, pred_len)
        x_embed = self.x_embedder(x_embed)  # (bs*nvars, patch_num, hidden_size)
        # 2. 条件嵌入
        t_expand = repeat(t, "b -> b d", d=nvars).reshape(-1)
        t_emb = self.t_embedder(t_expand)
        if self.use_pretraining_condition:
            if y.shape != (bs, pred_len, nvars):
                raise ValueError('Point condition must have shape [B, H, D]')
            y_reshaped = y.permute(0, 2, 1).reshape(bs * nvars, pred_len)
        else:
            y_reshaped = y.reshape(bs * nvars, -1)
        if y_reshaped.shape[-1] != self.y_embedder.embedding_table.in_features:
            raise ValueError(
                'Condition feature size mismatch: set condition_patch_num to the '
                'actual number of CEM output patches; expected '
                f'{self.y_embedder.embedding_table.in_features}, got {y_reshaped.shape[-1]}')
        y_emb = self.y_embedder(y_reshaped)
        c = t_emb + y_emb
        # 3. 不确定性子网络
        uncertain_x = x_embed
        temporal_snapshots = []
        for block in self.uncertain_blocks:
            uncertain_x = block(uncertain_x, c)
            if return_details:
                temporal_snapshots.append(uncertain_x)
        uncertain_out = self.uncertain_final(uncertain_x, c)
        uncertain_out = uncertain_out.reshape(bs, nvars, pred_len).permute(0, 2, 1)
        # 4. 确定性子网络（多尺度MLP-Mixer）
        struct_x = x_embed.reshape(bs, nvars, self.patch_num, self.hidden_size)
        struct_c = c.reshape(bs, nvars, self.hidden_size)  # [B, D, F]: variable-specific conditioning
        structural_snapshots = []
        for block in self.structured_blocks:
            struct_x = block(struct_x, struct_c)
            if return_details:
                structural_snapshots.append(struct_x)
        # 结构化分支输出层
        shift, scale = self.structured_adaLN(struct_c).chunk(2, dim=-1)
        struct_x = modulate(self.structured_norm_final(struct_x), shift, scale)
        struct_x = self.structured_flatten(struct_x)
        structured_out = self.structured_linear(struct_x)
        structured_out = structured_out.permute(0, 2, 1)
        # 5. 融合输出
        final_out = self.fusion_alpha * structured_out + (1 - self.fusion_alpha) * uncertain_out
        if return_details:
            def snapshot(tensor):
                return tensor.detach().clone() if detach_details else tensor

            def structural_projection(latent):
                shift, scale = self.structured_adaLN(struct_c).chunk(2, dim=-1)
                latent = modulate(self.structured_norm_final(latent), shift, scale)
                return self.structured_linear(self.structured_flatten(latent)).permute(0, 2, 1)

            first_smb = structural_projection(structural_snapshots[0])
            first_tmb = self.uncertain_final(temporal_snapshots[0], c)
            first_tmb = first_tmb.reshape(bs, nvars, pred_len).permute(0, 2, 1)
            first_combination = (self.fusion_alpha * first_smb
                                 + (1 - self.fusion_alpha) * first_tmb)
            details = {
                'layers': [
                    {'layer': i, 'smb_latent': snapshot(smb),
                     'pmb_latent': snapshot(tmb.reshape(bs, nvars, self.patch_num, self.hidden_size)),
                     'fused_latent': None, 'alpha': snapshot(self.fusion_alpha)}
                    for i, (smb, tmb) in enumerate(zip(structural_snapshots, temporal_snapshots))
                ],
                'first_smb_head_projection': snapshot(first_smb),
                'first_tmb_head_projection': snapshot(first_tmb),
                'first_fused_head_projection': snapshot(first_combination),
                'fused_prediction': snapshot(final_out),
                'diffusion_step': snapshot(t),
                'projection_head_type': 'separate_branch_heads',
                'fusion_location': 'output',
                'first_combination_is_final_output': len(structural_snapshots) == 1,
            }
            return final_out, details
        if return_branches:
            return final_out, structured_out, uncertain_out
        return final_out