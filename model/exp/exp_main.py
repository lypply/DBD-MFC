# -*- coding: utf-8 -*-
from data_provider.data_factory import data_provider
from utils.tools import EarlyStopping
from utils.metrics import metric
import gc
from model.denoise_models.PatchDN import PatchDN
from model.exp.exp_basic import Exp_Basic
from model.diffusion_models import diffuMTS
from model.diffusion_models.diffusion_utils import *
import torch.distributed as dist
import numpy as np
import torch
import torch.nn as nn
from torch import optim
from model.samplers.dpm_sampler import DPMSolverSampler
import os
import time
from utils.metrics import calc_quantile_CRPS_sum, calc_qice
from multiprocessing import Pool
import CRPS.CRPS as pscore
from layers.Decompose import moving_avg
import warnings
from layers.Decompose import series_decomp, FourierLayer
import matplotlib.pyplot as plt
import math
import sys
import io
from einops import repeat
warnings.filterwarnings('ignore')


def ccc(id, pred, true):
    res_box = np.zeros(len(true))
    for i in range(len(true)):
        res = pscore(pred[i], true[i]).compute()
        res_box[i] = res[0]
    return res_box


def log_normal(x, mu, var):
    eps = 1e-08
    if eps > 0.0:
        var = var + eps
    return 0.5 * torch.mean(np.log(2.0 * np.pi) + torch.log(var) + torch.pow(x - mu, 2) / var)


def calculate_crps_sum_worker(args):
    pred, true = args
    p_in = np.sum(pred, axis=-1).T
    t_in = np.sum(true, axis=-1).reshape(-1)
    crps = ccc(8, p_in, t_in)
    return crps.mean()


def calculate_crps_worker(args):
    pred, true = args
    p_in = pred.transpose(1, 0, 2)
    t_in = true
    all_res = []
    for i in range(pred.shape[-1]):
        crps = ccc(8, p_in[:, :, i], t_in[:, i])
        all_res.append(crps)
    all_res = np.array(all_res)
    if isinstance(all_res, np.ndarray):
        return np.mean(all_res, axis=0).mean()
    else:
        return all_res


def _summarize_inference_records(records, warmup_batches=1):
    """Wall-clock costs after warm-up; throughput counts forecast windows."""
    import statistics
    if not records:
        raise RuntimeError('No inference timing records')
    skipped = min(warmup_batches, max(0, len(records) - 1))
    measured = records[skipped:]
    windows = sum((row['batch_size'] for row in measured))
    total_s = sum((row['total_seconds'] for row in measured))
    condition_s = sum((row['condition_seconds'] for row in measured))
    sampling_s = sum((row['sampling_seconds'] for row in measured))
    batch_ms = [1000 * row['total_seconds'] for row in measured]
    result = {'warmup_batches_excluded': skipped, 'measured_batches': len(measured), 'measured_forecast_windows': windows, 'total_timed_seconds': total_s, 'mean_batch_latency_ms': statistics.mean(batch_ms), 'std_batch_latency_ms': statistics.stdev(batch_ms) if len(batch_ms) > 1 else 0.0, 'amortized_ms_per_window': 1000 * total_s / windows, 'forecast_windows_per_second': windows / total_s, 'condition_amortized_ms_per_window': 1000 * condition_s / windows, 'sampling_amortized_ms_per_window': 1000 * sampling_s / windows}
    peaks = [r['peak_allocated_mib'] for r in measured if r['peak_allocated_mib'] is not None]
    extra = [r['extra_peak_allocated_mib'] for r in measured if r['extra_peak_allocated_mib'] is not None]
    result['peak_allocated_mib'] = max(peaks) if peaks else None
    result['extra_peak_allocated_mib'] = max(extra) if extra else None
    return result


def _parameter_counts_for_modules(*modules):
    """Count unique Parameter objects, including frozen parameters in total."""
    parameters = {}
    for module in modules:
        if module is not None:
            for parameter in module.parameters():
                parameters[id(parameter)] = parameter
    total = sum((p.numel() for p in parameters.values()))
    trainable = sum((p.numel() for p in parameters.values() if p.requires_grad))
    return {'total': total, 'trainable': trainable, 'frozen': total - trainable, 'total_M': total / 1000000.0, 'trainable_M': trainable / 1000000.0, 'frozen_M': (total - trainable) / 1000000.0}


class IntervalEvaluator:
    """Central marginal prediction intervals, pooled over B/H/D.
    No RNG calls and no retention of forecast ensembles between batches.
    MPIW uses exactly the same scale as the existing predictions and targets.
    """

    def __init__(self, levels=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)):
        self.levels = tuple((float(level) for level in levels))
        if not self.levels or any((not 0 < v < 1 for v in self.levels)):
            raise ValueError('Interval levels must lie strictly between 0 and 1')
        if len(set(self.levels)) != len(self.levels):
            raise ValueError('Duplicate interval levels')
        self.count = 0
        self.windows = 0
        self.sample_count = None
        self.covered = {v: 0 for v in self.levels}
        self.width_sum = {v: 0.0 for v in self.levels}

    def update(self, samples, targets):
        samples, targets = (np.asarray(samples), np.asarray(targets))
        if samples.ndim != 4 or targets.ndim != 3:
            raise ValueError(f'Expected [B,S,H,D], [B,H,D], got {samples.shape}, {targets.shape}')
        if targets.shape != (samples.shape[0], *samples.shape[2:]):
            raise ValueError('Forecast and target dimensions do not match')
        if targets.size == 0 or samples.shape[1] < 2:
            raise ValueError('Need nonempty targets and at least two forecast samples')
        if not np.isfinite(samples).all() or not np.isfinite(targets).all():
            raise ValueError('Forecasts or targets contain NaN/Inf')
        if self.sample_count is not None and self.sample_count != samples.shape[1]:
            raise ValueError('Number of samples differs across test batches')
        self.sample_count = int(samples.shape[1])
        tails = [(1 - v) / 2 for v in self.levels]
        quantiles = [q for tail in tails for q in (tail, 1 - tail)]
        bounds = np.quantile(samples, quantiles, axis=1)
        for i, level in enumerate(self.levels):
            lower, upper = (bounds[2 * i], bounds[2 * i + 1])
            self.covered[level] += int(((targets >= lower) & (targets <= upper)).sum())
            self.width_sum[level] += float(np.sum(upper - lower, dtype=np.float64))
        self.count += int(targets.size)
        self.windows += int(targets.shape[0])

    def results(self):
        if self.count == 0:
            raise RuntimeError('No interval observations accumulated')
        return {f'{level:.2f}': {'nominal_coverage': level, 'PICP': self.covered[level] / self.count, 'MPIW': self.width_sum[level] / self.count, 'absolute_coverage_error': abs(self.covered[level] / self.count - level), 'evaluated_points': self.count} for level in self.levels}

    def save(self, folder_path, setting):
        import json
        import csv
        results = self.results()
        os.makedirs(folder_path, exist_ok=True)
        payload = {'setting': setting, 'aggregation': 'Pooled over test windows, forecast steps and evaluated variables', 'interval_type': 'Central marginal empirical-quantile intervals, inclusive endpoints', 'quantile_interpolation': 'NumPy default linear interpolation', 'scale': 'Same as pred/true in the existing metric path; no inverse transform added', 'sample_count': self.sample_count, 'test_windows': self.windows, 'note': 'Not simultaneous joint coverage. Coverage need not be maximized; compare with nominal level.', 'mean_absolute_coverage_error': float(np.mean([v['absolute_coverage_error'] for v in results.values()])), 'intervals': results}
        json_path = os.path.join(folder_path, 'interval_metrics.json')
        with open(json_path, 'w', encoding='utf-8') as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
        fields = ['nominal_coverage', 'PICP', 'MPIW', 'absolute_coverage_error', 'evaluated_points']
        with open(os.path.join(folder_path, 'interval_metrics.csv'), 'w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(results.values())
        text_lines = ['Prediction interval evaluation (same scale as existing metrics):']
        for value in results.values():
            text_lines.append(f"Nominal={value['nominal_coverage']:.0%} | PICP={value['PICP']:.6f} | MPIW={value['MPIW']:.6f} | Coverage error={value['absolute_coverage_error']:.6f}")
        summary = '\n'.join(text_lines)
        with open(os.path.join(folder_path, 'interval_metrics.txt'), 'w', encoding='utf-8') as handle:
            handle.write(summary + '\n')
        print('\n' + summary)
        print('Interval metrics saved to:', json_path)
        try:
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            fig = Figure(figsize=(5.2, 4.6))
            FigureCanvasAgg(fig)
            ax = fig.add_subplot(111)
            ax.plot([0, 1], [0, 1], '--', color='gray', label='Ideal coverage')
            ax.plot([v['nominal_coverage'] for v in results.values()], [v['PICP'] for v in results.values()], 'o-', label='Empirical coverage')
            ax.set(xlabel='Nominal coverage', ylabel='Empirical coverage', xlim=(0, 1), ylim=(0, 1))
            ax.grid(alpha=0.25)
            ax.legend()
            fig.tight_layout()
            fig.savefig(os.path.join(folder_path, 'calibration_curve.png'), dpi=200)
            fig.savefig(os.path.join(folder_path, 'calibration_curve.pdf'))
            fig.clear()
        except Exception as error:
            print('Interval metrics were saved, but calibration plotting failed:', error)
        return results


class Exp_Main(Exp_Basic):

    def __init__(self, args):
        super(Exp_Main, self).__init__(args)
        self.moving_avg = moving_avg(7, stride=1)
        self.decomp = series_decomp(kernel_size=15)
        self.seasonal = FourierLayer(d_model=128, factor=1)

    def _build_model(self):
        model = diffuMTS.Model(self.args).float()
        cond_pred_model = self.cond_model_dict[self.args.model].Model(self.args).float()
        condition_path = os.path.join(self.args.pretrain_checkpoints, self.args.model)
        if self.args.decomposition:
            best_condition_model_path = condition_path + '/' + str('decomposition') + '/' + self.args.data_name + '/' + str(self.args.pred_len) + '/' + 'checkpoint.pth'
        else:
            best_condition_model_path = condition_path + '/' + str('all') + '/' + self.args.data_name + '/' + str(self.args.pred_len) + '/' + 'checkpoint.pth'
        print(best_condition_model_path)
        if self.args.use_pretraining_condition and (not self.args.from_scrach):
            cond_pred_model.load_state_dict(torch.load(best_condition_model_path, map_location=self.device))
            if self.args.cond_pred_model_requires_grad:
                for param in cond_pred_model.parameters():
                    param.requires_grad = True
            else:
                for param in cond_pred_model.parameters():
                    param.requires_grad = False
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
            cond_pred_model = nn.DataParallel(cond_pred_model, device_ids=self.args.device_ids)
        return (model, cond_pred_model)

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return (data_set, data_loader)

    def report_parameter_counts(self, output_dir=None, stage='current'):
        """Report the actual requires_grad flags without changing freezing."""
        import json
        model_root = self.model.module if hasattr(self.model, 'module') else self.model
        condition_root = self.cond_pred_model.module if hasattr(self.cond_pred_model, 'module') else self.cond_pred_model
        denoiser = getattr(model_root, 'diffussion_model', None)
        if denoiser is not None and hasattr(denoiser, 'module'):
            denoiser = denoiser.module
        report = {'stage': stage, 'branch_mode': getattr(self.args, 'branch_mode', 'dual'), 'condition_model': _parameter_counts_for_modules(condition_root), 'diffusion_model': _parameter_counts_for_modules(model_root), 'overall': _parameter_counts_for_modules(condition_root, model_root), 'notes': ['Total includes frozen parameters. Trainable follows current requires_grad flags.', 'Trainable counts indicate eligibility for optimization, not proof of a nonzero gradient.', 'Overall deduplicates shared Parameter objects across both models.', 'Denoiser/branch entries are subsets of diffusion_model; do not sum all rows.', 'Parameter counts do not constitute a capacity-matched ablation.']}
        if denoiser is not None:
            report['denoiser'] = _parameter_counts_for_modules(denoiser)
            if hasattr(denoiser, 'structured_blocks'):
                report['smb_blocks'] = _parameter_counts_for_modules(denoiser.structured_blocks)
            if hasattr(denoiser, 'uncertain_blocks'):
                report['pmb_blocks'] = _parameter_counts_for_modules(denoiser.uncertain_blocks)
        lines = [f"Parameter counts | stage={stage} | branch_mode={report['branch_mode']}", f"{'Module':<22} {'Total (M)':>12} {'Trainable (M)':>15} {'Frozen (M)':>12}"]
        for key, value in report.items():
            if isinstance(value, dict) and 'total' in value:
                lines.append(f"{key:<22} {value['total_M']:>12.6f} {value['trainable_M']:>15.6f} {value['frozen_M']:>12.6f}")
        text = '\n'.join(lines)
        print(text)
        if output_dir is not None:
            os.makedirs(output_dir, exist_ok=True)
            stem = 'parameter_counts' if stage == 'test' else f'parameter_counts_{stage}'
            with open(os.path.join(output_dir, stem + '.json'), 'w', encoding='utf-8') as handle:
                json.dump(report, handle, ensure_ascii=False, indent=2)
            with open(os.path.join(output_dir, stem + '.txt'), 'w', encoding='utf-8') as handle:
                handle.write(text + '\n')
                handle.write('Branch/denoiser rows are subsets, not additional models.\n')
                handle.write('Trainable counts follow current requires_grad flags.\n')
        return report

    def _select_optimizer(self, mode='Model'):
        if mode == 'Model':
            model_optim = optim.Adam([{'params': self.model.parameters()}, {'params': self.cond_pred_model.parameters()}], lr=self.args.learning_rate)
        else:
            model_optim = None
        return model_optim

    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        self.cond_pred_model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                n = batch_x.size(0)
                t = torch.randint(low=0, high=self.model.num_timesteps, size=(n // 2 + 1,)).to(self.device)
                t = torch.cat([t, self.model.num_timesteps - 1 - t], dim=0)[:n]
                y_T_mean, _, enc_out = self.cond_pred_model(batch_x, None, dec_inp, None)
                if self.args.use_pretraining_condition:
                    enc_out = y_T_mean
                batch_y = batch_y[:, -self.args.pred_len:, :]
                if self.args.bias:
                    y_0 = batch_y - y_T_mean
                    if self.args.bias_y_0:
                        res, trend = self.decomp(batch_y)
                        seasonal = self.seasonal(res)
                        y_0 = res - seasonal
                else:
                    y_0 = batch_y
                e = torch.randn_like(y_0).to(self.device)
                y_t = self.model.q_sample(y_0, t, noise=e)
                output = self.model(y_t, t, enc_out, mode='val')
                f_dim = -1 if self.args.features == 'MS' else 0
                output = output[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:]
                if self.args.parameterization == 'noise':
                    target = e
                elif self.args.parameterization == 'x_start':
                    target = y_0
                loss = criterion(output, target)
                loss = loss.detach().cpu()
                total_loss.append(loss)
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')
        path = os.path.join(self.args.checkpoints, setting)
        cond_save_path = os.path.join(self.args.pretrain_checkpoints, self.args.model, 'decomposition' if self.args.decomposition else 'all', self.args.data_name, str(self.args.pred_len))
        if not os.path.exists(cond_save_path):
            os.makedirs(cond_save_path, exist_ok=True)
        cond_checkpoint_path = os.path.join(cond_save_path, 'checkpoint.pth')
        condition_path = os.path.join(self.args.pretrain_checkpoints, self.args.data)
        if not os.path.exists(path):
            os.makedirs(path)
        if not os.path.exists(condition_path):
            os.makedirs(condition_path)
        time_now = time.time()
        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        self.report_parameter_counts(path, stage='train_start')
        model_optim = self._select_optimizer()
        criterion = self._select_criterion()
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(model_optim, mode='min', factor=0.1, patience=3, threshold=0.0001, verbose=True)
        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()
        for epoch in range(self.args.train_epochs):
            if self.args.scrach_10_stop and epoch == 10:
                for param in self.cond_pred_model.parameters():
                    param.requires_grad = False
                self.report_parameter_counts(path, stage='after_condition_freeze')
            epoch_time = time.time()
            iter_count = 0
            train_loss = []
            self.model.train()
            self.cond_pred_model.train()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                n = batch_x.size(0)
                t = torch.randint(low=0, high=self.model.num_timesteps, size=(n // 2 + 1,)).to(self.device)
                t = torch.cat([t, self.model.num_timesteps - 1 - t], dim=0)[:n].to(self.device)
                y_T_mean, _, enc_out = self.cond_pred_model(batch_x, None, dec_inp, None)
                if self.args.use_pretraining_condition:
                    enc_out = y_T_mean
                batch_y = batch_y[:, -self.args.pred_len:, :]
                if self.args.bias:
                    y_0 = batch_y - y_T_mean
                    if self.args.bias_y_0:
                        res, trend = self.decomp(batch_y)
                        seasonal = self.seasonal(res)
                        y_0 = res - seasonal
                else:
                    y_0 = batch_y
                e = torch.randn_like(y_0).to(self.device)
                y_t = self.model.q_sample(y_0, t, noise=e)
                output = self.model(y_t, t, enc_out)
                f_dim = -1 if self.args.features == 'MS' else 0
                output = output[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:]
                if self.args.parameterization == 'noise':
                    target = e
                elif self.args.parameterization == 'x_start':
                    target = y_0
                loss = (target - output).square().mean()
                train_loss.append(loss.item())
                if (i + 1) % 100 == 0:
                    print('\titers: {0}, epoch: {1} | loss: {2:.7f}'.format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()
                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()
            print('Epoch: {} cost time: {}'.format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = float('inf')
            test_loss = float('inf')
            try:
                vali_loss = self.vali(vali_data, vali_loader, criterion)
                test_loss = self.vali(test_data, test_loader, criterion)
            except Exception as e:
                print(f'验证/测试损失计算失败: {e}，使用默认损失值')
            print('Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}'.format(epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            scheduler.step(vali_loss)
            current_lr = model_optim.param_groups[0]['lr']
            print(f'Epoch {epoch + 1} 验证损失: {vali_loss:.7f}, 当前学习率: {current_lr:.6f}')
            early_stopping(vali_loss, self.model, path)
            print(f'保存到：{cond_checkpoint_path}')
            torch.save(self.cond_pred_model.state_dict(), cond_checkpoint_path)
            if math.isnan(train_loss):
                break
            if early_stopping.early_stop:
                print('Early stopping')
                break
        return self.model

    def calculate_batch_crps(self, pred, true):
        pool = Pool(processes=32)
        crps_values = pool.map(calculate_crps_worker, zip(pred, true))
        pool.close()
        pool.join()
        batch_crps = np.sum(crps_values)
        return batch_crps

    def decompose_crps_pool(self, pred, true, crps_values):
        pred_mean = np.mean(pred, axis=1)
        me = np.mean(np.abs(pred_mean - true))
        ds = np.mean(crps_values) - me
        return {'ME': me, 'DS': ds, 'CRPS_total': np.mean(crps_values)}

    def test(self, setting, test=0):
        global np
        pool = Pool(processes=min(32, os.cpu_count()))
        config = self.args
        config_diff = self.model.diffusion_config

        def exact_y_0(config, config_diff, y_tile_seq):
            y_0 = y_tile_seq.reshape(-1, int(config_diff.testing.n_z_samples / config_diff.testing.n_z_samples_depart), config.pred_len, config.c_out)
            return y_0

        def store_gen_y_at_step_t(config, config_diff, y_tile_seq, y_true, x_true, fast_sample):
            if fast_sample:
                gen_y_by_batch_list = [[] for _ in range(self.model.sampling_timesteps + 1)]
                y_true_by_batch_list = [[] for _ in range(self.model.sampling_timesteps + 1)]
                x_true_by_batch_list = [[] for _ in range(self.model.sampling_timesteps + 1)]
                for current_t in range(self.model.sampling_timesteps + 1):
                    gen_y = y_tile_seq[current_t].reshape(-1, int(config_diff.testing.n_z_samples / config_diff.testing.n_z_samples_depart), config.pred_len, config.c_out).cpu().numpy()
                    true_y = y_true.cpu().numpy()
                    true_x = x_true.cpu().numpy()
                    if len(gen_y_by_batch_list[current_t]) == 0:
                        gen_y_by_batch_list[current_t] = gen_y
                        y_true_by_batch_list[current_t] = true_y
                        x_true_by_batch_list[current_t] = true_x
                    else:
                        gen_y_by_batch_list[current_t] = np.concatenate([gen_y_by_batch_list[current_t], gen_y], axis=0)
                        y_true_by_batch_list[current_t] = np.concatenate([y_true_by_batch_list[current_t], true_y], axis=0)
                        x_true_by_batch_list[current_t] = np.concatenate([x_true_by_batch_list[current_t], true_x], axis=0)
            else:
                gen_y_by_batch_list = [[] for _ in range(self.model.num_timesteps + 1)]
                y_true_by_batch_list = [[] for _ in range(self.model.num_timesteps + 1)]
                x_true_by_batch_list = [[] for _ in range(self.model.num_timesteps + 1)]
                for current_t in range(self.model.num_timesteps + 1):
                    gen_y = y_tile_seq[current_t].reshape(-1, int(config_diff.testing.n_z_samples / config_diff.testing.n_z_samples_depart), config.pred_len, config.c_out).cpu().numpy()
                    true_y = y_true.cpu().numpy()
                    true_x = x_true.cpu().numpy()
                    if len(gen_y_by_batch_list[current_t]) == 0:
                        gen_y_by_batch_list[current_t] = gen_y
                        y_true_by_batch_list[current_t] = true_y
                        x_true_by_batch_list[current_t] = true_x
                    else:
                        gen_y_by_batch_list[current_t] = np.concatenate([gen_y_by_batch_list[current_t], gen_y], axis=0)
                        y_true_by_batch_list[current_t] = np.concatenate([y_true_by_batch_list[current_t], true_y], axis=0)
                        x_true_by_batch_list[current_t] = np.concatenate([x_true_by_batch_list[current_t], true_x], axis=0)
            return (gen_y_by_batch_list, y_true_by_batch_list, x_true_by_batch_list)

        test_data, test_loader = self._get_data(flag='test')
        condition_path = os.path.join(self.args.pretrain_checkpoints, self.args.model)
        condition_kind = 'decomposition' if self.args.decomposition else 'all'
        best_condition_model_path = os.path.join(condition_path, condition_kind, self.args.data_name, str(self.args.pred_len), 'checkpoint.pth')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join(self.args.checkpoints, setting, 'checkpoint.pth'), map_location=self.device))
            condition_path = os.path.join(self.args.pretrain_checkpoints, self.args.model)
            if self.args.decomposition:
                best_condition_model_path = condition_path + '/' + str('decomposition') + '/' + self.args.data_name + '/' + str(self.args.pred_len) + '/' + 'checkpoint.pth'
            else:
                best_condition_model_path = condition_path + '/' + str('all') + '/' + self.args.data_name + '/' + str(self.args.pred_len) + '/' + 'checkpoint.pth'
            print(best_condition_model_path)
        if self.args.use_pretraining_condition:
            self.cond_pred_model.load_state_dict(torch.load(best_condition_model_path, map_location=self.device))
            self.cond_pred_model = self.cond_pred_model.to(self.device)
        preds = []
        trues = []
        interval_evaluator = IntervalEvaluator()
        point_predictions = []
        point_targets = []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        parameter_report = self.report_parameter_counts(folder_path, stage='test')
        minibatch_sample_start = time.time()
        self.model.eval()
        self.cond_pred_model.eval()
        self.sampler = DPMSolverSampler(self.model, self.device, self.args.parameterization)
        total_mse = 0.0
        total_mae = 0.0
        total_samples = 0.0
        sum_crps_decompose_total = 0.0
        sum_crps_pool_total = 0.0
        sum_me = 0.0
        sum_ds = 0.0
        sum_crps_sum = 0.0
        total_qice = 0.0
        total_bin_counts = np.zeros(10)
        inference_records = []
        timing_cuda = self.device.type == 'cuda'

        def inference_sync():
            if timing_cuda:
                torch.cuda.synchronize(self.device)

        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                inference_sync()
                if timing_cuda:
                    torch.cuda.reset_peak_memory_stats(self.device)
                    inference_baseline_bytes = torch.cuda.memory_allocated(self.device)
                inference_start = time.perf_counter()
                y_T_mean, _, enc_out = self.cond_pred_model(batch_x, None, dec_inp, None)
                inference_sync()
                condition_finished = time.perf_counter()
                y_true_bias = batch_y[:, -self.args.pred_len:, :] - y_T_mean
                gen_y_box = []
                gen_y_bias_box = []
                for _ in range(self.model.diffusion_config.testing.n_z_samples_depart):
                    repeat_n = int(self.model.diffusion_config.testing.n_z_samples / self.model.diffusion_config.testing.n_z_samples_depart)
                    x_tile = batch_x.repeat(repeat_n, 1, 1, 1)
                    x_tile = x_tile.transpose(0, 1).flatten(0, 1).to(self.device)
                    enc_out_tile = enc_out.repeat(repeat_n, 1, 1, 1, 1)
                    enc_out_tile = enc_out_tile.transpose(0, 1).flatten(0, 1).to(self.device)
                    y_T_mean_tile = y_T_mean.repeat(repeat_n, 1, 1, 1)
                    y_T_mean_tile = y_T_mean_tile.transpose(0, 1).flatten(0, 1).to(self.device)
                    y_shape = (x_tile.shape[0], self.args.pred_len, x_tile.shape[-1])
                    if self.args.use_pretraining_condition:
                        enc_out_tile = y_T_mean_tile
                    if self.args.type_sampler == 'None':
                        y_tile_seq = self.model.p_sample_loop(y_T_mean_tile, enc_out_tile, y_shape)
                    elif self.args.type_sampler == 'DDIM':
                        y_tile_seq = self.model.fast_sample(y_T_mean_tile, enc_out_tile, y_shape, self.args.eta)
                    elif self.args.type_sampler == 'DPM_solver':
                        y_tile_seq = self.sampler.sample(S=self.args.DPMsolver_step, conditioning=enc_out_tile, shape=y_shape, verbose=False, unconditional_guidance_scale=1.0, unconditional_conditioning=None, eta=0.0, x_T=None, mode='test')
                    y_tile_bias = y_tile_seq
                    if self.args.bias:
                        y_tile_seq = y_tile_seq + y_T_mean_tile
                    gen_y_bias = exact_y_0(config=self.model.args, config_diff=self.model.diffusion_config, y_tile_seq=y_tile_bias)
                    gen_y = exact_y_0(config=self.model.args, config_diff=self.model.diffusion_config, y_tile_seq=y_tile_seq)
                    gen_y_bias_box.append(gen_y_bias.cpu().numpy())
                    gen_y_box.append(gen_y.cpu().numpy())
                outputs = np.concatenate(gen_y_box, axis=1)
                outputs_bias = np.concatenate(gen_y_bias_box, axis=1)
                inference_sync()
                inference_finished = time.perf_counter()
                peak_bytes = torch.cuda.max_memory_allocated(self.device) if timing_cuda else None
                inference_records.append({'batch_index': i, 'batch_size': int(batch_x.shape[0]), 'condition_seconds': condition_finished - inference_start, 'sampling_seconds': inference_finished - condition_finished, 'total_seconds': inference_finished - inference_start, 'peak_allocated_mib': peak_bytes / 1024 ** 2 if timing_cuda else None, 'extra_peak_allocated_mib': max(0, peak_bytes - inference_baseline_bytes) / 1024 ** 2 if timing_cuda else None})
                point_predictions.append(y_T_mean[:, -self.args.pred_len:, :].detach().float().cpu().numpy().copy())
                point_targets.append(batch_y[:, -self.args.pred_len:, :].detach().float().cpu().numpy().copy())
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, :, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y.detach().cpu().numpy()
                pred = outputs
                true = batch_y
                interval_evaluator.update(pred, true)
                batch_crps = pool.map(calculate_crps_worker, zip(pred, true))
                sum_crps_pool = np.sum(batch_crps)
                sum_crps_pool_total += sum_crps_pool
                crps_pool_decompose = self.decompose_crps_pool(pred, true, batch_crps)
                sum_me += crps_pool_decompose['ME'] * pred.shape[0]
                sum_ds += crps_pool_decompose['DS'] * pred.shape[0]
                torch.cuda.empty_cache()
                pred_ns = np.mean(pred, axis=1)
                print('test2 shape:', pred_ns.shape, true.shape)
                mae, mse, rmse, mape, mspe = metric(pred_ns, true)
                print('mae_mse', mae, mse)
                qice, bin_counts = calc_qice(pred, true, n_bins=10)
                total_bin_counts += bin_counts
                total_samples_batch = bin_counts.sum()
                coverage_ratios = bin_counts / total_samples_batch if total_samples_batch != 0 else np.zeros_like(bin_counts)
                theoretical_coverage = 1.0 / 10
                print(f'当前批次{i + 1} QICE: {qice:.4f}')
                print(f'各区间覆盖率（理论值: {theoretical_coverage:.4f}）:')
                for idx, (count, ratio) in enumerate(zip(bin_counts, coverage_ratios)):
                    print(f' 区间{idx + 1}: 数量={int(count)}, 覆盖率={ratio:.4f}, 误差={np.abs(ratio - theoretical_coverage):.4f}')
                total_qice += qice * pred_ns.shape[0]
                total_mse += mse * pred_ns.shape[0]
                total_mae += mae * pred_ns.shape[0]
                total_samples += pred_ns.shape[0]
                preds.append(pred.sum(-1))
                trues.append(true.sum(-1))
                del outputs
                gc.collect()
                if i % 1 == 0 and i != 0:
                    print('Testing: %d/%d cost time: %f min' % (i, len(test_loader), (time.time() - minibatch_sample_start) / 60))
                    minibatch_sample_start = time.time()
            avg_crps_decompose = sum_crps_pool_total / total_samples if total_samples != 0 else 0
            avg_crps_pool = sum_crps_pool_total / total_samples if total_samples != 0 else 0
            avg_me = sum_me / total_samples if total_samples != 0 else 0
            avg_ds = sum_ds / total_samples if total_samples != 0 else 0
            avg_crps = sum_crps_pool_total / total_samples if total_samples != 0 else 0
            avg_qice = total_qice / total_samples if total_samples != 0 else 0
            interval_evaluator.save(folder_path, setting)
            metrics_txt_path = os.path.join(folder_path, 'metrics.txt')
            with open(metrics_txt_path, 'a', encoding='utf-8') as f:
                f.write(f'测试总样本数: {total_samples}\n')
                f.write(f'NT metrc: CRPS: {avg_crps:.4f}\n')
                f.write(f'NT metrc: mse: {total_mse / total_samples:.4f}, mae: {total_mae / total_samples:.4f}\n')
                f.write(f'CRPS两种计算方式对比:\n')
                f.write(f' decompose方式: {avg_crps_decompose:.4f}\n')
                f.write(f' pool.map方式: {avg_crps_pool:.4f}\n')
                f.write(f'CRPS分解项:\n')
                f.write(f' 均值误差(ME): {avg_me:.4f}\n')
                f.write(f' 分布分散项(DS): {avg_ds:.4f}\n')
                if avg_crps != 0:
                    f.write(f' ME占比: {avg_me / avg_crps:.2%}\n')
                    f.write(f' DS占比: {avg_ds / avg_crps:.2%}\n')
                f.write(f'\nQICE指标（与NsDiff逻辑一致）:\n')
                f.write(f' 整体QICE: {avg_qice:.4f}\n')
                f.write(f' 区间数量: 10\n')
                f.write(f' 理论覆盖率: {1.0 / 10:.4f}\n')
                global_total = total_bin_counts.sum()
                global_coverage = total_bin_counts / global_total if global_total != 0 else np.zeros_like(total_bin_counts)
                f.write(f' 全局各区间实际覆盖率及误差:\n')
                for idx, (count, ratio) in enumerate(zip(total_bin_counts, global_coverage)):
                    error = np.abs(ratio - 1.0 / 10)
                    f.write(f' 区间{idx + 1}: 数量={int(count)}, 覆盖率={ratio:.4f}, 误差={error:.4f}\n')
        import json
        import csv
        inference_report = _summarize_inference_records(inference_records)
        model_root = self.model.module if hasattr(self.model, 'module') else self.model
        denoiser = getattr(model_root, 'diffussion_model', None)
        inference_report.update({'parameters': parameter_report, 'setting': setting, 'device': str(self.device), 'gpu_name': torch.cuda.get_device_name(self.device) if timing_cuda else None, 'pytorch_version': str(torch.__version__), 'cuda_version': torch.version.cuda, 'seq_len': self.args.seq_len, 'pred_len': self.args.pred_len, 'branch_mode': getattr(self.args, 'branch_mode', 'dual'), 'configured_test_batch_size': self.args.test_batch_size, 'actual_batch_sizes': sorted(set((r['batch_size'] for r in inference_records))), 'samples_per_input': int(config_diff.testing.n_z_samples), 'sample_groups': int(config_diff.testing.n_z_samples_depart), 'sampler': self.args.type_sampler, 'dpm_solver_steps': self.args.DPMsolver_step if self.args.type_sampler == 'DPM_solver' else None, 'diffusion_parameters': sum((p.numel() for p in model_root.parameters())), 'condition_parameters': sum((p.numel() for p in self.cond_pred_model.parameters())), 'precision_setting': 'float32 inputs/models in supplied test path', 'scope': 'condition forward + ensemble preparation/sampling + generated-output CPU assembly; excludes data loading, H2D, metrics, archival and plots', 'latency_note': 'ms/window is amortized at the configured batch size, not batch-size-one latency', 'std_note': 'standard deviation across measured batch latencies, not independent training seeds', 'memory_note': 'CUDA tensor allocation peak during timed intervals, not nvidia-smi device usage'})
        with open(os.path.join(folder_path, 'inference_costs.json'), 'w', encoding='utf-8') as cost_file:
            json.dump(inference_report, cost_file, ensure_ascii=False, indent=2)
        with open(os.path.join(folder_path, 'inference_batches.csv'), 'w', newline='', encoding='utf-8') as cost_file:
            cost_writer = csv.DictWriter(cost_file, fieldnames=list(inference_records[0]))
            cost_writer.writeheader()
            cost_writer.writerows(inference_records)
        print(f"Inference cost: {inference_report['mean_batch_latency_ms']:.3f} ms/batch, {inference_report['amortized_ms_per_window']:.3f} ms/window, {inference_report['forecast_windows_per_second']:.3f} windows/s")
        print(f"Inference costs saved to: {os.path.join(folder_path, 'inference_costs.json')}")
        if not point_predictions:
            raise RuntimeError('No test batches were available for saving point forecasts')
        point_pred_all = np.concatenate(point_predictions, axis=0)
        point_true_all = np.concatenate(point_targets, axis=0)
        if point_pred_all.shape != point_true_all.shape:
            raise ValueError(f'Point forecast/target shape mismatch: {point_pred_all.shape} vs {point_true_all.shape}')
        np.save(os.path.join(folder_path, 'point_pred.npy'), point_pred_all)
        np.save(os.path.join(folder_path, 'point_true.npy'), point_true_all)
        point_f_dim = -1 if self.args.features == 'MS' else 0
        point_error = point_pred_all[:, :, point_f_dim:].astype(np.float64) - point_true_all[:, :, point_f_dim:].astype(np.float64)
        point_mse = float(np.mean(point_error ** 2))
        point_mae = float(np.mean(np.abs(point_error)))
        with open(os.path.join(folder_path, 'point_metrics.txt'), 'w', encoding='utf-8') as point_file:
            point_file.write(f'shape: {point_pred_all.shape}\n')
            point_file.write(f'features: {self.args.features}\n')
            point_file.write('scale: model/data-loader scale, no inverse transform\n')
            point_file.write(f'MSE: {point_mse:.10f}\n')
            point_file.write(f'MAE: {point_mae:.10f}\n')
        print(f'Point predictor only: MSE={point_mse:.6f}, MAE={point_mae:.6f}')
        print(f"Point forecasts saved to: {os.path.join(folder_path, 'point_pred.npy')}")
        del point_predictions, point_targets, point_pred_all, point_true_all, point_error
        print('total_samples', total_samples)
        avg_crps = sum_crps_pool_total / total_samples
        mse_total = total_mse / total_samples
        mae_total = total_mae / total_samples
        print('NT metrc: CRPS:{:.4f}'.format(avg_crps))
        print('NT metrc: mse:{:.4f}, mae:{:.4f} '.format(mse_total, mae_total))
        print(f'NT metrc: QICE:{avg_qice:.4f}')
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        preds_save = np.array(preds)
        trues_save = np.array(trues)
        crps_sum = calc_quantile_CRPS_sum(preds, trues)
        print('NT metrc: CRPS_sum:{:.4f}'.format(crps_sum))
        np.save(folder_path + 'pred.npy', preds_save)
        np.save(folder_path + 'true.npy', trues_save)
        with open(metrics_txt_path, 'a', encoding='utf-8') as f:
            f.write(f'NT metrc: CRPS_sum: {crps_sum:.4f}\n')
        print(f'测试指标已保存到: {metrics_txt_path}')
        pool.close()
        pool.join()