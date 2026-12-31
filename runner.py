import argparse
import torch
from model.exp.exp_main import Exp_Main
import random
import numpy as np
import setproctitle
import os

if __name__ == '__main__':
    setproctitle.setproctitle('D3U_thread')

    parser = argparse.ArgumentParser(description='D3U-Framework-for-Probabilistic-MTS-Forecastingg')

    # basic config
    parser.add_argument('--is_training', action='store_true', help='status')
    parser.add_argument('--model_id', type=str, default='ETTh2_96_192', help='model id')
    parser.add_argument('--model', type=str, default='point', choices=['point'],
                        help='conditioning model name (point)')

    # data loader
    parser.add_argument('--data', type=str, default='custom', help='dataset type')
    parser.add_argument('--data_name', type=str, default='custom', help='ETTh2')
    parser.add_argument('--root_path', type=str, default='./dataset/ETT-small/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh2.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')

    ##Model save path: checkpoints, pre-trained conditional network model save path: pretrain_checkpoints
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')
    parser.add_argument('--pretrain_checkpoints', type=str, default='./pretrain_checkpoints/',
                        help='location of condition model checkpoints')
    # CART related args
    parser.add_argument('--diffusion_config_dir', type=str, default='./model/configs/toy_8gauss.yml',
                        help='')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=192, help='prediction sequence length')

    # model define
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')

    ###Point Prediction Model
    # PatchTST
    parser.add_argument('--fc_dropout', type=float, default=0.05, help='fully connected dropout')
    parser.add_argument('--head_dropout', type=float, default=0.0, help='head dropout')

    # NSformer
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[64, 64],
                        help='hidden layer dimensions of projector (List)')
    parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')

    # Sparse-VQ
    parser.add_argument('--wFFN', type=int, default=1, help='use FFN layer')
    parser.add_argument('--point', type=int, default=1, help='use sparse vector quantized')
    parser.add_argument('--codebook_size', type=int, default=128, help='codebook_size in sparse vector quantized')
    parser.add_argument('--sout', type=int, default=0, help='sparse linear for output')
    parser.add_argument('--individual', type=int, default=0, help='individual head; True 1 False 0')
    parser.add_argument('--revin', type=int, default=1, help='RevIN; True 1 False 0')
    parser.add_argument('--affine', type=int, default=0, help='RevIN-affine; True 1 False 0')
    parser.add_argument('--subtract_last', type=int, default=0, help='0: subtract mean; 1: subtract last')
    parser.add_argument('--length', type=int, default=96)
    parser.add_argument('--num_codebook', type=int, default=4, help='number of codebooks in sparse vector quantized')
    # 在 parser 中添加（与其他参数一起）
    parser.add_argument('--num_freq_bands', type=int, default=None,
                        help='number of frequency bands (auto if not set)')
    ###Condition Network Model Parameter
    parser.add_argument('--d_model_c', type=int, default=512, help='dimension of condition_model')
    parser.add_argument('--n_heads_c', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers_c', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers_c', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor_c', type=int, default=3, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.2, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in encoder')
    parser.add_argument('--do_predict', action='store_true', help='whether to predict unseen future data')

    parser.add_argument('--denoise_model', type=str, default='PatchDN', help='denoise_model')

    #####PatchDN
    parser.add_argument('--patch_size', type=int, default=16, help='patch length')
    parser.add_argument('--stride', type=int, default=8, help='stride')
    parser.add_argument('--padding_patch', default='end', help='None: None; end: padding on the end')
    parser.add_argument('--depth', type=int, default=1, help='depth')
    parser.add_argument('--d_model_d', type=int, default=512, help='dimension of denoise model')
    parser.add_argument('--n_heads_d', type=int, default=8, help='num of heads')
    parser.add_argument('--init_patch_len', type=int, default=48, help='Initial patch length for PatchDN model')
    parser.add_argument('--condition_patch_num', type=int, default=16,
                        help='Number of condition patches for PatchDN model (default: 16)')
    parser.add_argument('--dynamic_patch', type=int, default=1, help='是否启用动态补丁：1启用，0禁用（固定补丁）')
    parser.add_argument('--target_patch_num', type=int, default=6, help='动态补丁的目标数量（seq_len=96时建议8-12）')
    parser.add_argument('--multi_scale_patch', type=int, default=0, help='是否启用多尺度动态补丁：1启用，0禁用')

    ####Unet
    parser.add_argument('--ddpm_inp_embed', type=int, default=256)
    parser.add_argument('--ddpm_dim_diff_steps', type=int, default=256)
    parser.add_argument('--ddpm_channels_conv', type=int, default=256)
    parser.add_argument('--ddpm_channels_fusion_I', type=int, default=256)
    parser.add_argument('--ddpm_layers_inp', type=int, default=5)
    parser.add_argument('--ddpm_layers_I', type=int, default=5)
    parser.add_argument('--ddpm_layers_II', type=int, default=5)
    parser.add_argument('--cond_ddpm_num_layers', type=int, default=5)
    parser.add_argument('--cond_ddpm_channels_conv', type=int, default=64)

    # decomposition
    parser.add_argument('--decomposition', action='store_true', help='decomposition')
    parser.add_argument('--kernel_size', type=int, default=15, help='kernel_size length')
    parser.add_argument('--fourier_factor', type=float, default=1.0, help='factor in computing `top_k`')

    # optimization
    parser.add_argument('--num_workers', type=int, default=4, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=200, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=8, help='batch size of train input data')
    parser.add_argument('--test_batch_size', type=int, default=8, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=5, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001,
                        help='optimizer learning rate for diffusion model')
    parser.add_argument('--des', type=str, default='Exp', help='exp description')
    parser.add_argument('--loss', type=str, default='mse', help='loss function')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--use_multi_gpu', type=bool, default=False, help='use multiple gpus')
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')
    parser.add_argument('--seed', type=int, default=2021, help='random seed')

    # Some args for Ax (all about diffusion part)
    parser.add_argument('--timesteps', type=int, default=1000, help='')
    parser.add_argument('--sampling_timesteps', type=int, default=50, help='')
    parser.add_argument('--fastsample', action='store_true', help='')
    parser.add_argument('--num_samples', type=int, default=100,
                        help='Number of samples generated by diffusion model during inference')
    parser.add_argument('--type_sampler', type=str, default='None', help='loss function')
    parser.add_argument('--DPMsolver_step', type=int, default=20, help='')
    parser.add_argument('--eta', type=float, default=1, help='')
    parser.add_argument('--parameterization', type=str, default="noise", help='')
    parser.add_argument('--bias', action='store_true', help='')
    parser.add_argument('--use_pretraining_condition', action='store_true', help='')

    # rebuttal study
    parser.add_argument('--cond_pred_model_requires_grad', action='store_true', help='')
    parser.add_argument('--from_scrach', action='store_true', help='')
    parser.add_argument('--scrach_10_stop', action='store_true', help='')
    parser.add_argument('--bias_y_0', action='store_true', help='')
    parser.add_argument(
        '--branch_mode',
        type=str,
        default='dual',
        choices=['dual'],
        help='dual-branch PatchDN mode'
    )

    args = parser.parse_args()

    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    if args.seed == -1:
        fix_seed = np.random.randint(2147483647)
    else:
        fix_seed = args.seed

    print('Using seed:', fix_seed)

    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)

    if args.use_gpu:
        if args.use_multi_gpu:
            args.devices = args.devices.replace(' ', '')
            device_ids = args.devices.split(',')
            args.device_ids = [int(id_) for id_ in device_ids]
            args.gpu = args.device_ids[0]
        else:
            torch.cuda.set_device(args.gpu)

    print('Args in experiment:')
    print(args)

    Exp = Exp_Main

    if args.is_training:
        for ii in range(args.itr):
            setting = '{}_ts{}_{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}'.format(
                args.decomposition,
                args.timesteps,
                args.denoise_model,
                args.model_id,
                args.model,
                args.data_name,
                args.features,
                args.seq_len,
                args.label_len,
                args.pred_len,
                args.d_model_c,
                args.n_heads_c,
                args.e_layers_c,
                args.d_layers_c,
                args.d_ff,
                args.factor_c,
                args.embed,
                args.distil,
                args.des, ii)

            exp = Exp(args)
            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)

            # 测速代码（保持不变）
            print('\n' + '=' * 30 + ' PERFORMANCE ANALYSIS ' + '=' * 30)
            point_model = exp.cond_pred_model.module if hasattr(exp.cond_pred_model, 'module') else exp.cond_pred_model
            diff_model = exp.model.module if hasattr(exp.model, 'module') else exp.model
            point_model.eval()
            diff_model.eval()
            device = exp.device
            dummy_x = torch.randn(1, args.seq_len, args.enc_in).to(device)
            params_point = sum(p.numel() for p in point_model.parameters())
            params_diff = sum(p.numel() for p in diff_model.parameters())
            total_params = (params_point + params_diff) / 1e6
            starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            timings = []
            with torch.no_grad():
                for _ in range(10):
                    y_T_mean, _, enc_out = point_model(dummy_x, None, None, None)
                    cond = y_T_mean if args.use_pretraining_condition else enc_out
                for _ in range(50):
                    torch.cuda.synchronize()
                    starter.record()
                    y_T_mean, _, enc_out = point_model(dummy_x, None, None, None)
                    cond = y_T_mean if args.use_pretraining_condition else enc_out
                    x = torch.randn(1, args.pred_len, args.enc_in).to(device)
                    for step in range(args.DPMsolver_step):
                        t = torch.tensor([step], device=device).long()
                        x = diff_model(x, t, cond)
                    ender.record()
                    torch.cuda.synchronize()
                    timings.append(starter.elapsed_time(ender))
            avg_latency_s = np.mean(timings) / 1000.0
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                y_T_mean, _, enc_out = point_model(dummy_x, None, None, None)
                cond = y_T_mean if args.use_pretraining_condition else enc_out
                x = torch.randn(1, args.pred_len, args.enc_in).to(device)
                for step in range(args.DPMsolver_step):
                    t = torch.tensor([step], device=device).long()
                    x = diff_model(x, t, cond)
            peak_mem = torch.cuda.max_memory_allocated() / 1e9
            total_flops = (params_point + params_diff * args.DPMsolver_step) * args.seq_len * 2 / 1e9
            print(f"\n" + "-" * 10 + " FINAL METRICS FOR PLOTTING " + "-" * 10)
            print(f"📊 [横轴] Inference Time: {avg_latency_s:.4f} sec/sample")
            print(f"📊 [纵轴] CRPS: (Wait for test results...)")
            print(f"📊 [气泡] Max GPU Memory: {peak_mem:.4f} GB")
            print(f"📊 [计算] Total FLOPs: {total_flops:.3f} G")
            print(f"📊 [参数] Total Params: {total_params:.2f} M")
            print("-" * 45)
            print('=' * 80 + '\n')

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting)

            if args.do_predict:
                print('>>>>>>>predicting : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
                exp.predict(setting, True)

            torch.cuda.empty_cache()
    else:
        ii = 0
        setting = '{}_ts{}_{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}'.format(
            args.decomposition,
            args.timesteps,
            args.denoise_model,
            args.model_id,
            args.model,
            args.data_name,
            args.features,
            args.seq_len,
            args.label_len,
            args.pred_len,
            args.d_model_c,
            args.n_heads_c,
            args.e_layers_c,
            args.d_layers_c,
            args.d_ff,
            args.factor_c,
            args.embed,
            args.distil,
            args.des, ii)

        exp = Exp(args)
        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)

        torch.cuda.empty_cache()
