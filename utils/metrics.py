import numpy as np


def RSE(pred, true):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


def CORR(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    return (u / d).mean(-1)


def MAE(pred, true):
    return np.mean(np.abs(pred - true))


def MSE(pred, true):
    return np.mean((pred - true) ** 2)


def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true):
    return np.mean(np.abs((pred - true) / true))


def MSPE(pred, true):
    return np.mean(np.square((pred - true) / true))


def metric(pred, true):
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)

    return mae, mse, rmse, mape, mspe


def quantile_loss(target, forecast, q: float) -> float:
    return 2 * np.sum(
        np.abs((forecast - target) * ((target <= forecast) * 1.0 - q))
    )


def calc_quantile_CRPS(all_preds, true):
    target = true
    forecast = all_preds

    quantiles = np.arange(0.05, 1.0, 0.05)
    denom = np.sum(np.abs(target))
    CRPS = 0
    for i in range(len(quantiles)):
        q_pred = []
        for j in range(len(forecast)):
            q_pred.append(np.quantile(forecast[j: j + 1], quantiles[i], axis=1))
        q_pred = np.concatenate(q_pred, axis=0)
        q_loss = quantile_loss(target, q_pred, quantiles[i])
        CRPS += q_loss / denom
    return CRPS / len(quantiles)


def calc_quantile_CRPS_sum(all_preds, true):
    """Normalized quantile-loss CRPS_sum over the variable dimension D.

    Supports both:
      - un-summed inputs: all_preds [N, S, H, D], true [N, H, D]
      - pre-summed over D: all_preds [N, S, H], true [N, H]
    Never sums a second time over the forecast horizon H.
    """
    all_preds = np.asarray(all_preds)
    true = np.asarray(true)

    if true.ndim == 3:
        if all_preds.ndim != 4:
            raise ValueError(f"Expected 4D all_preds [N, S, H, D] for 3D true, got {all_preds.shape}")
        target = true.sum(-1)          # [N, H, D] -> [N, H]
        forecast = all_preds.sum(-1)   # [N, S, H, D] -> [N, S, H]
    elif true.ndim == 2:
        if all_preds.ndim != 3:
            raise ValueError(f"Expected 3D all_preds [N, S, H] for 2D true, got {all_preds.shape}")
        target = true                  # already [N, H] (summed over D)
        forecast = all_preds           # already [N, S, H] (summed over D)
    else:
        raise ValueError(f"Expected true with ndim 2 or 3, got shape {true.shape}")

    if target.shape != (forecast.shape[0], forecast.shape[2]):
        raise ValueError(f"Shape mismatch: forecast {forecast.shape} vs target {target.shape}")

    quantiles = np.arange(0.05, 1.0, 0.05)
    denom = np.sum(np.abs(target))
    if denom == 0:
        raise ValueError("Denominator sum(|target|) is zero in calc_quantile_CRPS_sum")

    CRPS = 0.0
    for q in quantiles:
        q_pred = np.quantile(forecast, q, axis=1)  # [N, H]
        q_loss = quantile_loss(target, q_pred, q)
        CRPS += q_loss / denom
    return CRPS / len(quantiles)


def calc_qice(pred, true, n_bins: int = 10):
    """
    计算分位数区间校准误差QICE（与NsDiff逻辑一致）
    Args:
        pred: np.array, 形状 [batch_size, n_samples, pred_len, n_vars]
        true: np.array, 形状 [batch_size, pred_len, n_vars]
        n_bins: int, 分位数区间数量（等间隔划分）
    Returns:
        qice: float, 整体QICE值
        bin_counts: np.array, 各区间的真实值数量
    """
    # 重塑输入形状以匹配NsDiff处理逻辑 (B*O*N, S)
    batch_size, n_samples, pred_len, n_vars = pred.shape
    pred_reshaped = pred.transpose(0, 2, 3, 1).reshape(-1, n_samples)  # (B*pred_len*n_vars, n_samples)
    true_reshaped = true.reshape(-1)  # (B*pred_len*n_vars,)

    # 生成等间隔分位数（0到100%）
    quantile_list = np.arange(n_bins + 1) * (100 / n_bins)

    # 计算预测值的分位数
    pred_quantiles = np.percentile(pred_reshaped, q=quantile_list, axis=1)  # (n_bins+1, B*pred_len*n_vars)

    # 确定真实值属于哪个分位数区间
    quantile_membership = ((true_reshaped - pred_quantiles) > 0).astype(int).sum(axis=0)  # (B*pred_len*n_vars,)

    # 统计每个区间的真实值数量
    bin_counts = np.array([(quantile_membership == v).sum() for v in range(n_bins + 2)])

    # 处理离群值（合并到首尾区间）
    bin_counts[1] += bin_counts[0]
    bin_counts[-2] += bin_counts[-1]
    valid_bin_counts = bin_counts[1:-1]  # 有效区间计数

    # 计算实际覆盖率与理论覆盖率（1/n_bins）的误差
    total_samples = valid_bin_counts.sum()
    coverage_ratios = valid_bin_counts / total_samples
    theoretical_coverage = 1.0 / n_bins
    qice = np.mean(np.abs(coverage_ratios - theoretical_coverage))

    return qice, valid_bin_counts