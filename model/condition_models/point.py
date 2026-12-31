from typing import Optional
from torch import nn
from torch import Tensor
from layers.point.point_backbone import point_backbone
from layers.Decompose import series_decomp, FourierLayer
import torch
import numpy as np
import matplotlib.pyplot as plt
import os


class SoftFreqDomainDecomp(nn.Module):
    """
    软掩码频域分解（完全可导）
    在频域（patch维度）上进行可学习的频带划分
    """

    def __init__(self, num_scales=4, max_freq_ratio=0.5, temperature=10.0):
        super().__init__()
        self.num_scales = num_scales
        self.max_freq_ratio = max_freq_ratio
        self.temperature = nn.Parameter(torch.tensor(temperature))
        self.split_logits = nn.Parameter(torch.randn(num_scales - 1))

    def get_split_points(self):
        """计算有序的频率分割点"""
        split_weights = torch.softmax(self.split_logits, dim=0)
        split_ratios = torch.cumsum(split_weights, dim=0)
        return split_ratios * self.max_freq_ratio

    def forward(self, x_freq):
        """
        x_freq: [B, N, F, D, 2]，其中 F 是频率维度
        返回: freq_components: list of [B, N, F, D, 2]
        """
        F = x_freq.shape[2]
        split_points = self.get_split_points()

        freq_pos = torch.linspace(0, 1, F, device=x_freq.device)
        freq_pos = freq_pos.view(1, 1, F, 1, 1)

        freq_components = []
        prev_mask = None

        temp = torch.abs(self.temperature) + 1e-4

        for i, point in enumerate(split_points):
            sigmoid_input = temp * (freq_pos - point)
            sigmoid_input = torch.clamp(sigmoid_input, min=-10, max=10)
            mask = torch.sigmoid(sigmoid_input)

            if i == 0:
                band_mask = 1 - mask
            else:
                band_mask = prev_mask - mask

            prev_mask = mask
            freq_components.append(x_freq * band_mask)

        last_mask = prev_mask
        freq_components.append(x_freq * last_mask)

        while len(freq_components) < self.num_scales:
            freq_components.append(x_freq * 0)

        return freq_components


class DynamicFreqGating(nn.Module):
    """
    动态频域门控
    根据每个频带的平均幅度和标准差生成频带权重
    """

    def __init__(self, num_freq_bands: int, d_model: int, reduction_ratio: int = 4):
        super().__init__()
        self.num_freq_bands = num_freq_bands
        self.d_model = d_model

        input_dim = num_freq_bands * 2
        hidden_dim = max(input_dim // reduction_ratio, 8)

        self.gate_generator = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_freq_bands),
            nn.Sigmoid()
        )

        self.gate_scale = nn.Parameter(torch.tensor(0.8))
        self.gate_shift = nn.Parameter(torch.tensor(0.1))

        self._init_weights()

    def _init_weights(self):
        for m in self.gate_generator.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=1.5)
                nn.init.normal_(m.bias, mean=0.0, std=0.3)

    def forward(self, freq_components):
        """
        freq_components: list of [B, N, F, D, 2]
        return: gates [B, N, S]
        """
        bsz, nvars = freq_components[0].shape[0], freq_components[0].shape[1]

        all_features = []

        for comp in freq_components:
            magnitude = torch.sqrt(comp[..., 0] ** 2 + comp[..., 1] ** 2 + 1e-8)

            mean_val = magnitude.mean(dim=(2, 3))
            std_val = magnitude.std(dim=(2, 3))

            feat = torch.stack([mean_val, std_val], dim=-1)
            all_features.append(feat)

        all_features = torch.stack(all_features, dim=2)      # [B, N, S, 2]
        all_features = all_features.view(bsz * nvars, -1)    # [B*N, S*2]

        all_features = all_features / (all_features.max(dim=1, keepdim=True)[0] + 1e-8)

        gates = self.gate_generator(all_features)

        scale = torch.sigmoid(self.gate_scale) * 0.8 + 0.1
        shift = torch.sigmoid(self.gate_shift) * 0.4
        gates = gates * scale + shift

        gates = gates.view(bsz, nvars, -1)
        return gates


class Model(nn.Module):
    def __init__(
        self,
        configs,
        max_seq_len: Optional[int] = 1024,
        d_k: Optional[int] = None,
        d_v: Optional[int] = None,
        norm: str = 'BatchNorm',
        attn_dropout: float = 0.,
        act: str = "gelu",
        key_padding_mask: bool = 'auto',
        padding_var: Optional[int] = None,
        attn_mask: Optional[Tensor] = None,
        res_attention: bool = True,
        pre_norm: bool = False,
        store_attn: bool = False,
        pe: str = 'zeros',
        learn_pe: bool = True,
        pretrain_head: bool = False,
        head_type='flatten',
        verbose: bool = False,
        **kwargs
    ):
        super().__init__()

        c_in = configs.enc_in
        self.enc_in = configs.enc_in
        context_window = configs.seq_len
        target_window = configs.pred_len
        n_layers = configs.e_layers_c
        n_heads = configs.n_heads_c
        d_model = configs.d_model_c
        d_ff = configs.d_ff
        dropout = configs.dropout
        fc_dropout = configs.fc_dropout
        head_dropout = configs.head_dropout
        individual = configs.individual
        sout = configs.sout

        patch_len = configs.patch_size
        stride = configs.stride
        padding_patch = configs.padding_patch

        revin = configs.revin
        affine = configs.affine
        subtract_last = configs.subtract_last

        kernel_size = configs.kernel_size

        num_codebook = configs.num_codebook
        codebook_size = configs.codebook_size
        wFFN = configs.wFFN
        point = configs.point
        length = configs.length

        self.model = point_backbone(
            codebook_size,
            length,
            num_codebook=num_codebook,
            point=point,
            wFFN=wFFN,
            c_in=c_in,
            context_window=context_window,
            target_window=target_window,
            patch_len=patch_len,
            stride=stride,
            max_seq_len=max_seq_len,
            n_layers=n_layers,
            d_model=d_model,
            n_heads=n_heads,
            d_k=d_k,
            d_v=d_v,
            d_ff=d_ff,
            norm=norm,
            attn_dropout=attn_dropout,
            dropout=dropout,
            act=act,
            key_padding_mask=key_padding_mask,
            padding_var=padding_var,
            attn_mask=attn_mask,
            res_attention=res_attention,
            pre_norm=pre_norm,
            store_attn=store_attn,
            pe=pe,
            learn_pe=learn_pe,
            fc_dropout=fc_dropout,
            head_dropout=head_dropout,
            padding_patch=padding_patch,
            pretrain_head=pretrain_head,
            head_type=head_type,
            individual=individual,
            sout=sout,
            revin=revin,
            affine=affine,
            subtract_last=subtract_last,
            verbose=verbose,
            dynamic_patch=configs.dynamic_patch == 1,
            target_patch_num=getattr(configs, 'condition_patch_num', None) or configs.target_patch_num,
            multi_scale_patch=configs.multi_scale_patch == 1,
            period_top_k=getattr(configs, "period_top_k", 2),
            min_period_patch_len=getattr(configs, "min_period_patch_len", 2),
            max_period_patch_len=getattr(configs, "max_period_patch_len", 64),
            **kwargs
        )

        self.decomposition = configs.decomposition
        self.decomp = series_decomp(kernel_size=kernel_size) if self.decomposition else None
        self.seasonal = FourierLayer(
            d_model=configs.d_model_c,
            factor=configs.fourier_factor
        ) if self.decomposition else None

        if hasattr(configs, 'num_freq_bands') and configs.num_freq_bands is not None:
            self.num_freq_bands = configs.num_freq_bands
            print(f"[INFO] Using user-specified num_freq_bands = {self.num_freq_bands}")
        else:
            seq_len = configs.seq_len
            if seq_len <= 48:
                self.num_freq_bands = 5
            elif seq_len <= 96:
                self.num_freq_bands = 6
            elif seq_len <= 192:
                self.num_freq_bands = 6
            elif seq_len <= 336:
                self.num_freq_bands = 8
            else:
                self.num_freq_bands = 10
            print(f"[INFO] Auto-determined num_freq_bands = {self.num_freq_bands} (seq_len={seq_len})")

        d_model = configs.d_model_c

        self.freq_decomposer = SoftFreqDomainDecomp(
            num_scales=self.num_freq_bands,
            max_freq_ratio=0.5,
            temperature=10.0
        )

        self.freq_gating = DynamicFreqGating(
            num_freq_bands=self.num_freq_bands,
            d_model=d_model,
            reduction_ratio=4
        )

        self.freq_alpha = nn.Parameter(torch.tensor(0.0))

        with torch.no_grad():
            init_points = self.freq_decomposer.get_split_points()
            print(f"[INIT] Split points: {init_points.cpu().numpy()}")

    def _match_patch_dim(self, src: Tensor, ref: Tensor) -> Tensor:
        """
        安全对齐 patch 维度，防止 FFT/irFFT 或动态 patch 导致长度不一致。
        src/ref: [B, N, patch_num, D]
        """
        if src.shape[2] == ref.shape[2]:
            return src

        target_len = ref.shape[2]
        bsz, nvars, cur_len, d_model = src.shape
        src = src.permute(0, 1, 3, 2).reshape(bsz * nvars * d_model, 1, cur_len)
        src = torch.nn.functional.interpolate(src, size=target_len, mode="linear", align_corners=False)
        src = src.reshape(bsz, nvars, d_model, target_len).permute(0, 1, 3, 2)
        return src

    def forward(
        self,
        x,
        batch_x_mark,
        dec_inp,
        batch_y_mark,
        vq_details=True,
        return_gates=False,
        return_bands=False
    ):
        batch_x_mark = None
        dec_inp = None
        batch_y_mark = None

        if self.decomposition:
            res, trend = self.decomp(x)
            seasonal = self.seasonal(res)
            x = trend + seasonal

        x = x.permute(0, 2, 1)
        x, loss, enc_out, vq_details_lst = self.model(x, vq_details=vq_details)
        x = x.permute(0, 2, 1)

        enc_out = enc_out.permute(0, 1, 3, 2)  # [B, N, patch_num, d_model]
        enc_out_original = enc_out.clone()
        bsz, nvars, patch_num, d_model = enc_out.shape

        freq_contrib = enc_out_original.clone()
        gates = None
        freq_bands = None

        try:
            mean_enc = enc_out.mean(dim=2, keepdim=True)
            std_enc = enc_out.std(dim=2, keepdim=True) + 1e-5
            enc_out_normalized = (enc_out - mean_enc) / std_enc

            enc_out_freq = torch.fft.rfft(enc_out_normalized, dim=2, norm='ortho')
            enc_out_freq_real = torch.view_as_real(enc_out_freq)

            freq_bands = self.freq_decomposer(enc_out_freq_real)

            gates = self.freq_gating(freq_bands)

            weighted_bands = []
            for i, band in enumerate(freq_bands):
                gate = gates[:, :, i].view(bsz, nvars, 1, 1, 1)
                weighted_bands.append(band * gate)

            enc_out_freq_weighted = torch.zeros_like(enc_out_freq_real)
            for band in weighted_bands:
                enc_out_freq_weighted = enc_out_freq_weighted + band

            enc_out_freq_complex = torch.view_as_complex(enc_out_freq_weighted.contiguous())

            # 关键修复：
            # 当 patch_num 是奇数时，irfft 如果不指定 n，会默认还原为 2*(F-1)，
            # 例如原 patch_num=7 时，rfft 后 F=4，irfft 默认输出长度为6。
            # 因此必须显式指定 n=patch_num，保证还原后的 patch 维度与 enc_out_original 一致。
            enc_out_weighted = torch.fft.irfft(
                enc_out_freq_complex,
                n=patch_num,
                dim=2,
                norm='ortho'
            )

            enc_out_weighted = enc_out_weighted * std_enc + mean_enc
            freq_contrib = self._match_patch_dim(enc_out_weighted, enc_out_original)

        except Exception as e:
            print(f"Freq processing error: {e}")
            freq_contrib = enc_out_original

        alpha = torch.clamp(self.freq_alpha, 0.0, 0.5)
        enc_out_final = enc_out_original + alpha * (freq_contrib - enc_out_original)

        if self.training and torch.rand(1, device=enc_out_final.device) < 0.01:
            diff = (freq_contrib - enc_out_original).abs().mean()
            print(f"[DEBUG] alpha: {alpha.item():.4f}, freq_diff: {diff.item():.6f}")
            if gates is not None:
                print(f"[DEBUG] Gates per band: {gates.mean(dim=(0, 1)).detach().cpu().numpy()}")

        if return_gates and return_bands:
            return x, loss, enc_out_final, gates, freq_bands
        elif return_gates:
            return x, loss, enc_out_final, gates
        elif return_bands:
            return x, loss, enc_out_final, freq_bands
        else:
            return x, loss, enc_out_final