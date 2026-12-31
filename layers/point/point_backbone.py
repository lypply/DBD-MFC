from typing import Optional, Tuple
import torch
from torch import nn
from torch import Tensor
import torch.nn.functional as F
import numpy as np
from layers.point.point_layers import *
from layers.RevIN import RevIN
from layers.point.point_block import VectorQuantize
from layers.sparselinear import SparseLinear
import warnings


# -------------------------- 周期感知固定补丁增强模块 --------------------------
def estimate_dominant_periods_fft(
    x: Tensor,
    top_k: int = 3,
    min_period: int = 2,
    max_period: int = 64,
) -> Tuple[Tensor, Tensor]:
    """
    使用 FFT 估计每个 batch 的候选周期和对应幅值。

    与之前的版本不同，这里不再用周期直接改变 patch_len。
    周期只作为先验信息，用于调制固定 patch 表示，从而避免破坏
    TSTiEncoder 中固定 W_P 和位置编码的稳定性。

    Args:
        x: [bs, nvars, seq_len]
    Returns:
        periods_norm: [bs, top_k], 归一化周期，范围约为 [0, 1]
        amps_norm:    [bs, top_k], 归一化幅值
    """
    bs, nvars, seq_len = x.shape
    device = x.device

    if seq_len <= 1:
        periods_norm = torch.full((bs, top_k), 1.0, device=device)
        amps_norm = torch.zeros(bs, top_k, device=device)
        return periods_norm, amps_norm

    x_centered = x - x.mean(dim=-1, keepdim=True)
    spectrum = torch.fft.rfft(x_centered, dim=-1)
    amp = spectrum.abs().mean(dim=1)  # [bs, freq_bins]

    if amp.shape[-1] > 0:
        amp[:, 0] = 0.0

    valid_bins = max(1, amp.shape[-1] - 1)
    k = min(top_k, valid_bins)

    if k <= 0:
        periods_norm = torch.full((bs, top_k), 1.0 / 4.0, device=device)
        amps_norm = torch.zeros(bs, top_k, device=device)
        return periods_norm, amps_norm

    vals, idx = torch.topk(amp, k=k, dim=-1)
    idx = idx.clamp_min(1).float()

    periods = seq_len / idx
    periods = periods.clamp(min=min_period, max=max_period)
    periods_norm = periods / float(max(seq_len, 1))

    denom = vals.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    amps_norm = vals / denom

    # 如果 top_k 大于可用频点数，则用最后一个候选补齐，保证 MLP 输入维度稳定。
    if k < top_k:
        pad_p = periods_norm[:, -1:].repeat(1, top_k - k)
        pad_a = amps_norm[:, -1:].repeat(1, top_k - k)
        periods_norm = torch.cat([periods_norm, pad_p], dim=-1)
        amps_norm = torch.cat([amps_norm, pad_a], dim=-1)

    return periods_norm, amps_norm


class PeriodicPatchPositionEncoding(nn.Module):
    def __init__(
        self,
        patch_num: int,
        d_model: int,
        top_k: int =2,
        min_period: int = 2,
        max_period: int = 64,
    ):
        super().__init__()
        self.patch_num = patch_num
        self.d_model = d_model
        self.top_k = top_k
        self.min_period = min_period
        self.max_period = max_period

        self.phase_proj = nn.Sequential(
            nn.Linear(top_k * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        nn.init.xavier_uniform_(self.phase_proj[-1].weight, gain=0.1)
        nn.init.zeros_(self.phase_proj[-1].bias)

        self.norm = nn.LayerNorm(d_model)
        self.gamma = nn.Parameter(torch.tensor(0.01))

    def forward(self, x_raw: Tensor) -> Tensor:
        bs, _, seq_len = x_raw.shape
        device = x_raw.device

        periods_norm, amps_norm = estimate_dominant_periods_fft(
            x_raw,
            top_k=self.top_k,
            min_period=self.min_period,
            max_period=self.max_period,
        )

        periods = (periods_norm * float(max(seq_len, 1))).clamp_min(1.0)

        patch_centers = torch.arange(self.patch_num, device=device).float() + 0.5
        patch_centers = patch_centers * (float(seq_len) / float(max(self.patch_num, 1)))

        theta = 2.0 * torch.pi * patch_centers[None, :, None] / periods[:, None, :]

        amp = amps_norm[:, None, :]
        sin_feat = torch.sin(theta) * amp
        cos_feat = torch.cos(theta) * amp

        phase_feat = torch.cat([sin_feat, cos_feat], dim=-1)
        period_pos = self.phase_proj(phase_feat)
        period_pos = self.norm(period_pos)

        return torch.tanh(self.gamma) * period_pos

# Cell
class point_backbone(nn.Module):
    def __init__(self, codebook_size, length, point, wFFN, c_in: int, context_window: int, target_window: int,
                 patch_len: int, stride: int, max_seq_len: Optional[int] = 1024,
                 n_layers: int = 3, d_model=128, n_heads=16, d_k: Optional[int] = None, d_v: Optional[int] = None,
                 d_ff: int = 256, num_codebook=4,
                 norm: str = 'BatchNorm', attn_dropout: float = 0., dropout: float = 0., act: str = "gelu",
                 key_padding_mask: bool = 'auto',
                 padding_var: Optional[int] = None, attn_mask: Optional[Tensor] = None, res_attention: bool = True,
                 pre_norm: bool = False, store_attn: bool = False,
                 pe: str = 'zeros', learn_pe: bool = True, fc_dropout: float = 0., head_dropout=0, padding_patch=None,
                 pretrain_head: bool = False, head_type='flatten', individual=False, sout=1, revin=True, affine=True,
                 subtract_last=False,
                 verbose: bool = False,
                 dynamic_patch: bool = True,
                 target_patch_num: int = None,
                 multi_scale_patch: bool = False,
                 period_top_k: int = 3,
                 min_period_patch_len: int = 2,
                 max_period_patch_len: int = 64,
                 **kwargs):

        super().__init__()

        # RevIN
        self.revin = revin
        if self.revin:
            self.revin_layer = RevIN(length, c_in, affine=affine, subtract_last=subtract_last)
        self.sl = SparseLinear(target_window, target_window, sparsity=0.9)

        # Patch configuration
        # 注意：这里不再改变 patch_len/stride。dynamic_patch=True 时，表示启用周期感知 patch 增强，
        # 而不是动态改变 patch 形状。这样可以保持 TSTiEncoder 的 W_P 和位置编码稳定。
        self.dynamic_patch = dynamic_patch
        self.multi_scale_patch = multi_scale_patch  # 为兼容旧配置保留，但不再使用动态多尺度 unfold
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch = padding_patch

        # If target_patch_num is provided externally, strictly use it.
        # Do NOT add 1 again for padding_patch='end', otherwise the condition encoder
        # output patch number will mismatch PatchDN's expected condition_patch_num.
        if target_patch_num is not None:
            self.target_patch_num = target_patch_num
        else:
            self.target_patch_num = int((context_window - patch_len) / stride + 1)
            if padding_patch == 'end':
                self.target_patch_num += 1

        if padding_patch == 'end':
            self.padding_patch_layer = nn.ReplicationPad1d((0, stride))

        if self.dynamic_patch:
            self.period_pos_encoding = PeriodicPatchPositionEncoding(
                patch_num=self.target_patch_num,
                d_model=d_model,
                top_k=period_top_k,
                min_period=min_period_patch_len,
                max_period=max_period_patch_len,
            )

        self.backbone = TSTiEncoder(codebook_size, point, wFFN, c_in, patch_num=self.target_patch_num,
                                    patch_len=patch_len,
                                    max_seq_len=max_seq_len,
                                    n_layers=n_layers, d_model=d_model, n_heads=n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff,
                                    num_codebook=num_codebook,
                                    attn_dropout=attn_dropout, dropout=dropout, act=act,
                                    key_padding_mask=key_padding_mask, padding_var=padding_var,
                                    attn_mask=attn_mask, res_attention=res_attention, pre_norm=pre_norm,
                                    store_attn=store_attn,
                                    pe=pe, learn_pe=learn_pe, verbose=verbose, **kwargs)

        self.head_nf = d_model * self.target_patch_num
        self.pretrain_head = pretrain_head
        self.head_type = head_type
        self.individual = individual
        self.sout = sout

        if self.pretrain_head:
            self.head = self.create_pretrain_head(self.head_nf, c_in, fc_dropout)
        elif head_type == 'flatten':
            self.head = Flatten_Head(self.head_nf, target_window, head_dropout)

    def forward(self, z, vq_details=False):  # z: [bs x nvars x seq_len]
        # norm
        if self.revin:
            z = z.permute(0, 2, 1)
            z = self.revin_layer(z, 'norm')
            z = z.permute(0, 2, 1)

        # -------------------------- 固定 patch + 周期感知增强 --------------------------
        z_raw = z
        if self.padding_patch == 'end':
            z = self.padding_patch_layer(z)

        z_patch = z.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        # [bs x nvars x patch_num x patch_len]

        # 如果 target_patch_num 因外部传入而与实际 unfold 数不同，则补齐/截断，保证 head 维度稳定。
        cur_patch_num = z_patch.shape[2]
        if cur_patch_num < self.target_patch_num:
            pad_patch = z_patch[:, :, -1:, :].repeat(1, 1, self.target_patch_num - cur_patch_num, 1)
            z_patch = torch.cat([z_patch, pad_patch], dim=2)
        elif cur_patch_num > self.target_patch_num:
            z_patch = z_patch[:, :, :self.target_patch_num, :]

        z_patch = z_patch.permute(0, 1, 3, 2)
        # [bs x nvars x patch_len x patch_num]

        period_pos = None
        if self.dynamic_patch:
            period_pos = self.period_pos_encoding(z_raw)  # [bs, patch_num, d_model]
            if self.training and torch.rand(1, device=z.device) < 0.01:
                print(
                    f"gamma={torch.tanh(self.period_pos_encoding.gamma).item():.4f}, "
                    f"period_pos_mean={period_pos.abs().mean().item():.6f}"
                )
        # model
        enc_out, loss, vq_details_lst = self.backbone(z_patch, vq_details, period_pos=period_pos)
        z = self.head(enc_out)

        # denorm
        if self.revin:
            z = z.permute(0, 2, 1)
            z = self.revin_layer(z, 'denorm')
            z = z.permute(0, 2, 1)
        if self.sout:
            z = self.sl(z)

        return z, loss, enc_out, vq_details_lst

    def create_pretrain_head(self, head_nf, vars, dropout):
        return nn.Sequential(nn.Dropout(dropout),
                             nn.Conv1d(head_nf, vars, 1)
                             )


class Flatten_Head(nn.Module):
    def __init__(self, nf, target_window, head_dropout=0):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [bs x nvars x d_model x patch_num]
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x


class TSTiEncoder(nn.Module):  # i means channel-independent
    def __init__(self, codebook_size, point, wFFN, c_in, patch_num, patch_len, max_seq_len=1024,
                 n_layers=3, d_model=128, n_heads=16, d_k=None, d_v=None,
                 d_ff=256, norm='BatchNorm', attn_dropout=0., dropout=0., act="gelu", store_attn=False,
                 num_codebook=4,
                 key_padding_mask='auto', padding_var=None, attn_mask=None, res_attention=True, pre_norm=False,
                 pe='zeros', learn_pe=True, verbose=False, **kwargs):
        super().__init__()
        self.patch_num = patch_num
        self.patch_len = patch_len

        # Input encoding
        q_len = patch_num
        self.W_P = nn.Linear(patch_len, d_model)  # Eq 1: projection of feature vectors onto a d-dim vector space
        self.seq_len = q_len

        # Positional encoding
        self.W_pos = positional_encoding(pe, learn_pe, q_len, d_model)

        # Residual dropout
        self.dropout = nn.Dropout(dropout)

        # Encoder
        self.encoder = TSTEncoder(codebook_size, point, wFFN, c_in, patch_num, patch_len, q_len, d_model, n_heads,
                                  d_k=d_k, d_v=d_v, d_ff=d_ff,
                                  norm=norm, attn_dropout=attn_dropout, dropout=dropout, pre_norm=pre_norm,
                                  num_codebook=num_codebook,
                                  activation=act, res_attention=res_attention, n_layers=n_layers, store_attn=store_attn)

    def forward(self, x, vq_details=False, period_pos=None) -> Tensor:  # x: [bs x nvars x patch_len x patch_num]
        n_vars = x.shape[1]
        # Input encoding
        x = x.permute(0, 1, 3, 2)  # x: [bs x nvars x patch_num x patch_len]
        x = self.W_P(x)  # x: [bs x nvars x patch_num x d_model]

        # Patch周期位置编码加法注入。对变量和patch位置共享，作为全局周期先验。
        if period_pos is not None:
            # 支持两种形式：
            # 1) [bs, d_model]：全局周期嵌入；
            # 2) [bs, patch_num, d_model]：patch-level 周期相位位置编码。
            if period_pos.dim() == 2:
                x = x + period_pos[:, None, None, :]
            elif period_pos.dim() == 3:
                x = x + period_pos[:, None, :, :]
            else:
                raise ValueError(f"period_pos should be 2D or 3D, but got shape {period_pos.shape}")

        u = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))  # u: [bs * nvars x patch_num x d_model]
        u = self.dropout(u + self.W_pos)  # u: [bs * nvars x patch_num x d_model]

        # Encoder
        z, loss, vq_details_lst = self.encoder(u, vq_details)  # z: [bs * nvars x patch_num x d_model]
        z = torch.reshape(z, (-1, n_vars, z.shape[-2], z.shape[-1]))  # z: [bs x nvars x patch_num x d_model]
        z = z.permute(0, 1, 3, 2)  # z: [bs x nvars x d_model x patch_num]

        return z, loss, vq_details_lst


# Cell
class TSTEncoder(nn.Module):
    def __init__(self, codebook_size, point, wFFN, c_in, patch_num, patch_len, q_len, d_model, n_heads, d_k=None,
                 d_v=None, d_ff=None,
                 norm='BatchNorm', attn_dropout=0., dropout=0., activation='gelu',
                 res_attention=False, n_layers=1, num_codebook=4, pre_norm=False, store_attn=False):
        super().__init__()
        self.layers = nn.ModuleList([TSTEncoderLayer(codebook_size, point, wFFN, c_in, patch_num, patch_len, q_len,
                                                     d_model, n_heads=n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff, norm=norm,
                                                     attn_dropout=attn_dropout, dropout=dropout,
                                                     num_codebook=num_codebook,
                                                     activation=activation, res_attention=res_attention,
                                                     pre_norm=pre_norm, store_attn=store_attn) for i in
                                     range(n_layers)])
        self.res_attention = res_attention

    def forward(self, src: Tensor, key_padding_mask: Optional[Tensor] = None, attn_mask: Optional[Tensor] = None,
                vq_details=False):
        output = src
        scores = None
        if self.res_attention:
            for mod in self.layers:
                output, scores, loss, vq_details_lst = mod(output, prev=scores, key_padding_mask=key_padding_mask,
                                                           attn_mask=attn_mask, vq_details=vq_details)
            return output, loss, vq_details_lst
        else:
            for mod in self.layers:
                output, loss, vq_details_lst = mod(output, key_padding_mask=key_padding_mask,
                                                   attn_mask=attn_mask, vq_details=vq_details)
            return output, loss, vq_details_lst


class TSTEncoderLayer(nn.Module):
    def __init__(self, codebook_size, point, wFFN, c_in, patch_num, patch_len, q_len, d_model, n_heads, d_k=None,
                 d_v=None, d_ff=256, store_attn=False,
                 norm='BatchNorm', attn_dropout=0, dropout=0., bias=True, activation="gelu", res_attention=False,
                 pre_norm=False,
                 num_codebook=4):
        super().__init__()
        assert not d_model % n_heads, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        d_k = d_model // n_heads if d_k is None else d_k
        d_v = d_model // n_heads if d_v is None else d_v

        # Multi-Head attention
        self.res_attention = res_attention
        self.self_attn = _MultiheadAttention(d_model, n_heads, d_k, d_v, attn_dropout=attn_dropout,
                                             proj_dropout=dropout, res_attention=res_attention)
        self.residual_attn = _MultiheadAttention(d_model, n_heads, d_k, d_v, attn_dropout=attn_dropout,
                                                 proj_dropout=dropout, res_attention=res_attention)

        self.wFFN = wFFN
        self.point = point
        self.patch_num = patch_num

        # Add & Norm
        self.dropout_attn = nn.Dropout(dropout)
        if "batch" in norm.lower():
            self.norm_attn = nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(d_model), Transpose(1, 2))
        else:
            self.norm_attn = nn.LayerNorm(d_model)

        # Position-wise Feed-Forward
        if self.wFFN:
            self.ff = nn.Sequential(nn.Linear(d_model, d_ff, bias=bias),
                                    get_activation_fn(activation),
                                    nn.Dropout(dropout),
                                    nn.Linear(d_ff, d_model, bias=bias))

        # Add & Norm
        self.dropout_ffn = nn.Dropout(dropout)
        if "batch" in norm.lower():
            self.norm_ffn = nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(d_model), Transpose(1, 2))
        else:
            self.norm_ffn = nn.LayerNorm(d_model)

        self.pre_norm = pre_norm
        self.store_attn = store_attn

        if self.point:
            self.vq = VectorQuantize(dim=d_model, codebook_size=codebook_size, decay=0.8,
                                     commitment_weight=1., orthogonal_reg_weight=0.8, heads=num_codebook,
                                     separate_codebook_per_head=True, ema_update=False, learnable_codebook=True)

    def forward(self, src: Tensor, prev: Optional[Tensor] = None,
                key_padding_mask: Optional[Tensor] = None,
                attn_mask: Optional[Tensor] = None,
                vq_details=False) -> Tensor:
        # Multi-Head attention sublayer
        if self.pre_norm:
            src = self.norm_attn(src)

        if self.point:
            quantized, indices, commit_loss1, distances = self.vq(src)
            src_vq, attn, scores = self.self_attn(quantized, quantized, quantized, prev,
                                                  key_padding_mask=key_padding_mask, attn_mask=attn_mask)
            src = self.dropout_attn(src_vq) + src
            scores = 0
            commit_loss2 = 0
        else:
            ## Multi-Head attention
            if self.res_attention:
                src2, attn, scores = self.self_attn(src, src, src, prev, key_padding_mask=key_padding_mask,
                                                    attn_mask=attn_mask)
            else:
                src2, attn = self.self_attn(src, src, src, key_padding_mask=key_padding_mask, attn_mask=attn_mask)
            if self.store_attn:
                self.attn = attn

            ## Add & Norm
            src = src + self.dropout_attn(src2)  # Add: residual connection with residual dropout
            if not self.pre_norm:
                src = self.norm_attn(src)
            commit_loss1 = commit_loss2 = 0

        if self.wFFN:
            # Feed-forward sublayer
            if self.pre_norm:
                src = self.norm_ffn(src)
            ## Position-wise Feed-Forward
            src2 = self.ff(src)
            ## Add & Norm
            src = src + self.dropout_ffn(src2)  # Add: residual connection with residual dropout
            if not self.pre_norm:
                src = self.norm_ffn(src)

        if vq_details:
            vq_details_lst = [indices, distances] if self.point else None
        else:
            vq_details_lst = None

        if self.res_attention:
            return src, scores, commit_loss1 + commit_loss2, vq_details_lst
        else:
            return src, commit_loss1 + commit_loss2, vq_details_lst


class _MultiheadAttention(nn.Module):
    def __init__(self, d_model, n_heads, d_k=None, d_v=None, res_attention=False, attn_dropout=0., proj_dropout=0.,
                 qkv_bias=True, lsa=False):
        """Multi Head Attention Layer
        Input shape:
            Q:       [batch_size (bs) x max_q_len x d_model]
            K, V:    [batch_size (bs) x q_len x d_model]
            mask:    [q_len x q_len]
        """
        super().__init__()
        d_k = d_model // n_heads if d_k is None else d_k
        d_v = d_model // n_heads if d_v is None else d_v

        self.n_heads, self.d_k, self.d_v = n_heads, d_k, d_v

        self.W_Q = nn.Linear(d_model, d_k * n_heads, bias=qkv_bias)
        self.W_K = nn.Linear(d_model, d_k * n_heads, bias=qkv_bias)
        self.W_V = nn.Linear(d_model, d_v * n_heads, bias=qkv_bias)

        # Scaled Dot-Product Attention (multiple heads)
        self.res_attention = res_attention
        self.sdp_attn = _ScaledDotProductAttention(d_model, n_heads, attn_dropout=attn_dropout,
                                                   res_attention=self.res_attention, lsa=lsa)

        # Poject output
        self.to_out = nn.Sequential(nn.Linear(n_heads * d_v, d_model), nn.Dropout(proj_dropout))

    def forward(self, Q: Tensor, K: Optional[Tensor] = None, V: Optional[Tensor] = None, prev: Optional[Tensor] = None,
                key_padding_mask: Optional[Tensor] = None, attn_mask: Optional[Tensor] = None):
        bs = Q.size(0)
        if K is None: K = Q
        if V is None: V = Q

        # Linear (+ split in multiple heads)
        q_s = self.W_Q(Q).view(bs, -1, self.n_heads, self.d_k).transpose(1, 2)  # q_s: [bs x n_heads x max_q_len x d_k]
        k_s = self.W_K(K).view(bs, -1, self.n_heads, self.d_k).permute(0, 2, 3, 1)  # k_s: [bs x n_heads x d_k x q_len]
        v_s = self.W_V(V).view(bs, -1, self.n_heads, self.d_v).transpose(1, 2)  # v_s: [bs x n_heads x q_len x d_v]

        # Apply Scaled Dot-Product Attention (multiple heads)
        if self.res_attention:
            output, attn_weights, attn_scores = self.sdp_attn(q_s, k_s, v_s, prev=prev,
                                                              key_padding_mask=key_padding_mask, attn_mask=attn_mask)
        else:
            output, attn_weights = self.sdp_attn(q_s, k_s, v_s, key_padding_mask=key_padding_mask, attn_mask=attn_mask)

        # back to the original inputs dimensions
        output = output.transpose(1, 2).contiguous().view(bs, -1, self.n_heads * self.d_v)
        output = self.to_out(output)

        if self.res_attention:
            return output, attn_weights, attn_scores
        else:
            return output, attn_weights, 0


class _ScaledDotProductAttention(nn.Module):
    r"""Scaled Dot-Product Attention module with optional residual attention"""

    def __init__(self, d_model, n_heads, attn_dropout=0., res_attention=False, lsa=False):
        super().__init__()
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.res_attention = res_attention
        head_dim = d_model // n_heads
        self.scale = nn.Parameter(torch.tensor(head_dim ** -0.5), requires_grad=lsa)
        self.lsa = lsa

    def forward(self, q: Tensor, k: Tensor, v: Tensor, prev: Optional[Tensor] = None,
                key_padding_mask: Optional[Tensor] = None, attn_mask: Optional[Tensor] = None):
        '''
        Input shape:
            q               : [bs x n_heads x max_q_len x d_k]
            k               : [bs x n_heads x d_k x seq_len]
            v               : [bs x n_heads x seq_len x d_v]
            prev            : [bs x n_heads x q_len x seq_len]
            key_padding_mask: [bs x seq_len]
            attn_mask       : [1 x seq_len x seq_len]
        Output shape:
            output:  [bs x n_heads x q_len x d_v]
            attn   : [bs x n_heads x q_len x seq_len]
            scores : [bs x n_heads x q_len x seq_len]
        '''
        # Scaled MatMul (q, k) - similarity scores
        attn_scores = torch.matmul(q, k) * self.scale  # [bs x n_heads x max_q_len x q_len]

        # Add pre-softmax attention scores from previous layer
        if prev is not None:
            attn_scores = attn_scores + prev

        # Attention mask
        if attn_mask is not None:
            if isinstance(attn_mask, torch.Tensor):
                if attn_mask.dtype == torch.bool:
                    attn_scores.masked_fill_(attn_mask, -np.inf)
                else:
                    attn_scores += attn_mask
            else:
                warnings.warn(f"attn_mask必须是torch.Tensor，当前类型：{type(attn_mask)}，跳过mask")

        # Key padding mask
        if key_padding_mask is not None:
            if isinstance(key_padding_mask, torch.Tensor):
                if key_padding_mask.ndim == 2:  # 确保形状是 [bs, seq_len]
                    attn_scores.masked_fill_(key_padding_mask.unsqueeze(1).unsqueeze(2), -np.inf)
                else:
                    warnings.warn(f"key_padding_mask维度错误（预期2D，实际{key_padding_mask.ndim}D），跳过mask")
            else:
                warnings.warn(f"key_padding_mask必须是torch.Tensor，当前类型：{type(key_padding_mask)}，跳过mask")

        # Normalize attention weights
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # Compute output
        output = torch.matmul(attn_weights, v)

        if self.res_attention:
            return output, attn_weights, attn_scores
        else:
            return output, attn_weights