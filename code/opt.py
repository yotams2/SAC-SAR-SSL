import argparse
import time
import os
import numpy as np

class opt_pretrain():
    def __init__(self):
        time_stamp = time.time()
        local_time = time.localtime(time_stamp)
        self.time = time.strftime('%m%d%H%M', local_time)
        code_dir = os.path.dirname(os.path.abspath(__file__))
        self.work_dir = code_dir + '/../..'
        self.work_dir = os.path.abspath(os.path.expanduser(self.work_dir))
        self.work_dir_local = os.path.abspath(os.path.expanduser(self.work_dir))

        # Acoustic setting
        self.acoustic_setting = {
            'sound_speed': 343.0, 
            'fs': 16000, 
            'T': 4.112,
            'nmic': 2,
            'mic_dist_range':[0.03, 0.20]}

    def parse(self):
        """ Function: Define optional arguments
        """
        parser = argparse.ArgumentParser(description='Self-supervised learing for multi-channel audio processing')

        # for training and test stages
        parser.add_argument('--gpu-id', type=str, default='7', metavar='GPU', help='GPU ID (default: 7)')
        parser.add_argument('--workers', type=int, default=8, metavar='Worker', help='number of workers (default: 8)')
        parser.add_argument('--bs', type=int, nargs='+', default=[128, 128, 128], metavar='TrainValTestBatch', help='batch size for training, validation and test (default: [128, 128, 128])')
        parser.add_argument('--no-cuda', action='store_true', default=False, help='disables CUDA training (default: False)')
        parser.add_argument('--use-amp', action='store_true', default=False, help='Use automatic mixed precision training (default: False)')
        parser.add_argument('--seed', type=int, default=1, metavar='Seed', help='random seed (default: 1)')
        
        parser.add_argument('--checkpoint-start', action='store_true', default=False, help='train model from saved latest checkpoints (default: False)')
        parser.add_argument('--checkpoint-from-best-epoch', action='store_true', default=False, help='train model from saved best checkpoints (default: False)')
        parser.add_argument('--time', type=str, default=self.time, metavar='Time', help='time flag')
        parser.add_argument('--work-dir', type=str, default=self.work_dir, metavar='WorkDir', help='work directory')

        parser.add_argument('--sources', type=int, nargs='+', default=[1], metavar='Sources', help='number of sources (default: 1)')
        parser.add_argument('--source-state', type=str, default='static', metavar='SourceState', help='state of sources (default: Static)') # ['static', 'mobile']
        parser.add_argument('--simu-exp', action='store_true', default=False, help='Experiments on simulated data (default: False)')

        parser.add_argument('--pretrain', action='store_true', default=False, help='change to pretrain stage (default: False)')
        parser.add_argument('--pretrain-frozen-encoder', action='store_true', default=False, help='change to pretrain stage (default: False)')
        parser.add_argument('--pretrain-mode', type=str, default='masked', help='Pretraining mode: masked or autoenc (default: masked)')
        parser.add_argument('--nepoch', type=int, default=30, metavar='Epoch', help='number of epochs to train (default: 30)')
        parser.add_argument('--lr', type=float, default=0.001, metavar='LR', help='learning rate (default:0.001)')
        
        parser.add_argument('--test', action='store_true', default=False, help='change to test stage of downstream tasks (default: False)')
        parser.add_argument('--test-mode', type=str, default='all', metavar='TestMode', help='test mode (default: all)')

        parser.add_argument('--obt', action='store_true', default=False, help='Use Orthogonal Barlow Twins (OBT) loss between spatial and spectral encoders')
        parser.add_argument('--hsic', action='store_true', default=False, help='Use HSIC instead of cross-covariance for OBT loss')

        parser.add_argument('--contrastive-learning', '--cl', action='store_true', default=False, help='Use contrastive learning batch sampling')
        parser.add_argument('--contrastive-learning-data-aug', '--clda', action='store_true', default=False, help='Use data augmentation in contrastive learning batch sampling')
        parser.add_argument('--contrastive-learning-data-aug-stronger', '--clda_s', action='store_true', default=False, help='Use strong data augmentation in contrastive learning batch sampling')
        parser.add_argument('--no-wandb', action='store_true', default=False, help='Disable Weights & Biases logging (default: False)')
        parser.add_argument('--debug', action='store_true', default=False, help='Enable debug mode with extensive logging (default: False)')
        parser.add_argument('--data-aug', '--da', action='store_true', default=False, help='Use data augmentation without contrastive learning batch sampling')
        parser.add_argument('--num-rooms-cl', type=int, default=300, help='Total number of rooms for CL')
        parser.add_argument('--num-utterances-cl', type=int, default=300, help='Total number of utterances per room for CL')
        parser.add_argument('--cl-n-distinct', type=int, default=0, help='Number of distinct samples per batch for CL with DA. If 0, uses all augmentations (BS/8).')
        parser.add_argument('--spec-dembed', type=int, default=512, metavar='SpecDembed', help='spectral embedding dimension (default: 512)')
        parser.add_argument('--spat-dembed', type=int, default=256, metavar='SpatDembed', help='spatial embedding dimension (default: 256)')
        parser.add_argument('--spectral-enc-input', type=str, default='all', metavar='SpecEncInput', help="input to spectral encoder: 'all' or 'mono' (default: all)")
        parser.add_argument('--description', '--d', type=str, default=None, help='Description of the experiment to be saved in description.txt')
        parser.add_argument('--num-train-samples', type=int, default=None, help='Number of training samples to override directory counting')
        parser.add_argument('--feature-sim-loss', action='store_true', default=False, help='Enable Feature Similarity Loss')
        parser.add_argument('--factorized_sac', action='store_true', default=False, help='Enable factorized SAC loss')
        parser.add_argument('--oracle_supcon', action='store_true', default=False, help='If True, replaces analytical spatial features with ground-truth simulator values for the SAC loss to establish an upper bound.')
        parser.add_argument('--use_pcgrad', action='store_true', default=False, help='Use PCGrad to combine losses safely')
        parser.add_argument('--diff-feat-selection', action='store_true', default=False, help='Enable Differentiable Feature Selection for Feature Similarity Loss')
        parser.add_argument('--diff-feat-selection-lambda', type=float, default=0.01, help='L1 sparsity penalty lambda for Differentiable Feature Selection')
        parser.add_argument('--feature-sim-loss-weight', type=float, default=1.0, help='Weight for Feature Similarity Loss (default: 1.0)')
        parser.add_argument('--gen-metrics', action='store_true', default=False, help='Generate metrics histograms (default: False)')
        parser.add_argument('--hierarchical', action='store_true', default=False, help='Enable hierarchical spatial encoder (split embedding) (default: False)')
        parser.add_argument('--hierarchical-w-stop-grad', action='store_true', default=False, help='Enable hierarchical spatial encoder with stop-gradient on the room branch (default: False)')
        parser.add_argument('--hierarchical-stop-grad-branch', type=str, default='room', choices=['doa', 'room'], help='Which branch to apply stop-gradient to: doa or room (default: room)')
        parser.add_argument('--hierarchical-w-ch-att', action='store_true', default=False, help='Enable hierarchical spatial encoder with channel attention gates (default: False)')
        parser.add_argument('--split-spatial-encoder', action='store_true', default=False, help='Enable split spatial encoder (2 completely separate encoders)')
        parser.add_argument('--feature-sim-sigma', type=float, default=1.0, help='Sigma for Feature Similarity Loss (default: 1.0)')
        parser.add_argument('--feature-sim-temperature', type=float, default=0.3, help='Temperature for Feature Similarity Loss (default: 0.3)')
        parser.add_argument('--hierarchical-feature-sim-room-temperature', type=float, default=0.2, help='Room Temperature for Hierarchical Feature Similarity Loss (default: 0.2)')
        parser.add_argument('--hierarchical-feature-sim-room-sigma', type=float, default=1.0, help='Room Sigma for Hierarchical Feature Similarity Loss (default: 1.0)')
        parser.add_argument('--hierarchical-feature-sim-doa-temperature', type=float, default=0.4, help='DOA Temperature for Hierarchical Feature Similarity Loss (default: 0.4)')
        parser.add_argument('--hierarchical-feature-sim-doa-sigma', type=float, default=0.5, help='DOA Sigma for Hierarchical Feature Similarity Loss (default: 0.4)')
        parser.add_argument('--hierarchical-adv', action='store_true', default=False, help='Enable adversarial unlearning of TDOA for hierarchical separated embeddings')
        parser.add_argument('--adv-weight', type=float, default=0.1, help='Weight for adversarial unlearning of TDOA (default: 0.1)')
        parser.add_argument('--spectral-feature-sim-loss', action='store_true', default=False, help='Enable Spectral Feature Similarity Loss')
        parser.add_argument('--spectral-feature-sim-weight', type=float, default=1.0, help='Weight for Spectral Feature Similarity Loss (default: 1.0)')
        parser.add_argument('--spectral-feature-sim-sigma', type=float, default=1.0, help='Sigma for Spectral Feature Similarity Loss (default: 1.0)')
        parser.add_argument('--spectral-feature-sim-temperature', type=float, default=0.3, help='Temperature for Spectral Feature Similarity Loss (default: 0.3)')
        parser.add_argument('--fixed-feature-weights-path', type=str, default=None, help='Path to features_importance.json to fix feature weights during training')
        parser.add_argument('--normalization-mode', type=str, default='z_norm', choices=['z_norm', 'cdf'], help='Feature normalization mode for spatial features (default: z_norm)')
        parser.add_argument('--use-cross-attention', action='store_true', default=False, help='Use cross attention and offline global median for SAC loss')
        parser.add_argument('--family-specific-bn', action='store_true', default=False, help='Use family-specific BatchNorm1d for cross attention projection head')
        parser.add_argument('--use-pfa-features', action='store_true', default=False, help='Use the 11 PFA-selected spatial features for SAC loss')
        parser.add_argument('--use-pfa-features-w-hueristic', '--use-pfa-features-w-heuristic', action='store_true', default=False, dest='use_pfa_features_w_hueristic', help='Use the 11 PFA-selected spatial features plus tdoa and gcc_phat_max for SAC loss')
        parser.add_argument('--use-pfa-features-k7', action='store_true', default=False, help='Use the 7 hybrid PFA-selected spatial features for SAC loss')
        parser.add_argument('--exp-dir', type=str, default='exp', help='Experiment directory name (default: exp)')

        parser.add_argument('--no-rec-loss', action='store_true', default=False, help='Disable reconstruction loss (default: False)')
        
        args = parser.parse_args()
        args.wandb = not args.no_wandb
        args.rec_loss = not args.no_rec_loss
        assert (args.pretrain + args.pretrain_frozen_encoder + args.test)==1, 'Pretraining stage (pretrain or test) is undefined'
        assert args.test_mode in ['all', 'ins'], 'Test mode is undefined'
        assert args.pretrain_mode in ['masked', 'autoenc'], 'Pretraining mode is undefined'
        assert args.spectral_enc_input in ['all', 'mono'], 'Spectral encoder input is undefined'
        assert not (args.diff_feat_selection and args.fixed_feature_weights_path), '--diff-feat-selection and --fixed-feature-weights-path cannot be used together'
        if args.hierarchical_w_stop_grad or args.hierarchical_w_ch_att:
            args.hierarchical = True
        assert not args.hierarchical_adv or (args.hierarchical or args.split_spatial_encoder), '--hierarchical-adv requires --hierarchical or --split-spatial-encoder'
        if args.split_spatial_encoder:
            assert args.feature_sim_loss, '--split-spatial-encoder requires --feature-sim-loss'

        self.time = args.time
        self.work_dir = args.work_dir
        self.exp_dir = args.exp_dir
        self.cl = args.contrastive_learning
        self.clda = args.contrastive_learning_data_aug
        self.da = args.data_aug
        self.clda_s = args.contrastive_learning_data_aug_stronger
        self.diff_feat_selection = args.diff_feat_selection
        self.diff_feat_selection_lambda = args.diff_feat_selection_lambda
        self.factorized_sac = args.factorized_sac
        self.oracle_supcon = args.oracle_supcon
        self.use_pfa_features = args.use_pfa_features
        self.use_pfa_features_w_hueristic = args.use_pfa_features_w_hueristic
        self.use_pfa_features_k7 = args.use_pfa_features_k7
        self.use_pcgrad = args.use_pcgrad
        self.fixed_feature_weights_path = args.fixed_feature_weights_path
        self.split_spatial_encoder = args.split_spatial_encoder
        self.normalization_mode = args.normalization_mode
        self.use_cross_attention = args.use_cross_attention
        self.family_specific_bn = args.family_specific_bn

        args.acoustic_setting = self.acoustic_setting
        
        data = 'sim' if args.simu_exp else 'real'
        print('\ntime='+self.time, 'data='+data)
        
        return args

    def dir(self):
        """ Function: Get directories of code, data and experimental results
        """ 
        work_dir = self.work_dir
        dirs = {}

        dirs['code'] = work_dir + '/SAR-SSL/code'
        dirs['data'] = self.work_dir_local + '/data'
        if self.cl:
            dirs['gerdata'] = self.work_dir_local + '/SAR-SSL/data_cl'
        elif self.clda or self.da:
            if self.clda_s:
                dirs['gerdata'] = self.work_dir_local + '/SAR-SSL/data_cl_da_stronger'
            else:
                dirs['gerdata'] = self.work_dir_local + '/SAR-SSL/data_cl_da'
        else:
            dirs['gerdata'] = self.work_dir_local + '/SAR-SSL/data'
        dirs['exp'] = work_dir + '/SAR-SSL/' + self.exp_dir

        dirs['micsig_simu_pretrain'] = dirs['gerdata'] + '/MicSig/simu/pretrain'
        dirs['micsig_simu_preval'] = dirs['gerdata'] + '/MicSig/simu/preval'
        dirs['micsig_simu_pretest'] = dirs['gerdata'] + '/MicSig/simu/pretest'
        dirs['micsig_simu_pretest_vis'] = dirs['gerdata'] + '/MicSig/simu/pretest_vis'
        dirs['micsig_simu_pretest_ins'] = [dirs['gerdata'] + '/MicSig/simu/pretest_ins_T1000']
        dirs['micsig_real_pretrain'] = {
            'DCASE': dirs['gerdata'] + '/MicSig/real/pretrain/DCASE',
            'MIR': dirs['gerdata'] + '/MicSig/real/pretrain/MIR',
            'Mesh': dirs['gerdata'] + '/MicSig/real/pretrain/Mesh',
            'BUTReverb': dirs['gerdata'] + '/MicSig/real/pretrain/BUTReverb',
            'dEchorate': dirs['gerdata'] + '/MicSig/real/pretrain/dEchorate',
            'ACE': dirs['gerdata'] + '/MicSig/real/pretrain/ACE',
            'LOCATA': dirs['data'] + '/MicSig/LOCATA',
            'MCWSJ': dirs['data'] + '/MicSig/MC_WSJ_AV',
            'LibriCSS': dirs['data'] + '/MicSig/LibriCSS',
            'AMI': dirs['data'] + '/MicSig/AMI',
            'AISHELL4': dirs['data'] + '/MicSig/AISHELL-4',
            'M2MeT': dirs['data'] + '/MicSig/M2MeT',
            'RealMAN': dirs['data'] + '/MicSig/RealMAN', 
            'RealMANOri': dirs['data'] + '/MicSig/aligned_static_high_精细对齐_correctDPRIR_filtered3'
            }
        dirs['micsig_real_preval'] = {
            'DCASE': dirs['gerdata'] + '/MicSig/real/preval/DCASE',
            'BUTReverb': dirs['gerdata'] + '/MicSig/real/preval/BUTReverb',
            'AISHELL4': dirs['data'] + '/MicSig/AISHELL-4',
            'M2MeT': dirs['data'] + '/MicSig/M2MeT',
            'RealMAN': dirs['data'] + '/MicSig/RealMAN',
            'RealMANOri': dirs['data'] + '/MicSig/aligned_static_high_精细对齐_correctDPRIR_filtered3'
            }
        dirs['micsig_real_pretest'] = {
            'ACE': dirs['gerdata'] + '/MicSig/real/pretrain/ACE',
            'LOCATA': dirs['data'] + '/MicSig/LOCATA',
            }

        # Experimental data
        dirs['log_pretrain'] = dirs['exp'] + '/pretrain/' + self.time
        dirs['log_pretrain_frozen_encoder'] = dirs['exp'] + '/pretrain_frozen_encoder/' + self.time

        return dirs


class opt_downstream():
    def __init__(self):
        time_stamp = time.time()
        local_time = time.localtime(time_stamp)
        self.time = time.strftime('%m%d%H%M', local_time)
        code_dir = os.path.dirname(os.path.abspath(__file__))
        self.work_dir = code_dir + '/../..'
        self.work_dir = os.path.abspath(os.path.expanduser(self.work_dir))
        self.work_dir_local = os.path.abspath(os.path.expanduser(self.work_dir))

        # Acoustic setting
        self.acoustic_setting = {
            'sound_speed': 343.0, 
            'fs': 16000, 
            'snr_range': [15, 30],
            'nmic': 2,
            'mic_dist_range': [0.03, 0.20]}

        self.extra_info = '' 
        self.ds_token = ''
        self.ds_head = ''
        self.ds_embed = ''
        self.ds_nsimroom = 0

    def parse(self):
        """ Function: Define optional arguments
        """
        parser = argparse.ArgumentParser(description='Self-supervised learing for multi-channel audio processing')

        # for training and test stages
        parser.add_argument('--gpu-id', type=str, default='6,', metavar='GPU', help='GPU ID (default: 1)')
        parser.add_argument('--workers', type=int, default=4, metavar='Worker', help='number of workers (default: 8)')
        # parser.add_argument('--bs', type=int, nargs='+', default=[128, 128, 128], metavar='TrainValTestBatch', help='batch size for training, validation and test (default: [128, 128, 128])')
        parser.add_argument('--no-cuda', action='store_true', default=False, help='disables CUDA training (default: False)')
        parser.add_argument('--use-amp', action='store_true', default=False, help='Use automatic mixed precision training (default: False)')
        parser.add_argument('--seed', type=int, default=1, metavar='Seed', help='random seed (default: 1)')
        
        parser.add_argument('--checkpoint-start', action='store_true', default=False, help='train model from saved checkpoints (default: False)')
        parser.add_argument('--time', type=str, default=self.time, metavar='Time', help='time flag')
        parser.add_argument('--work-dir', type=str, default=self.work_dir, metavar='WorkDir', help='work directory')

        parser.add_argument('--sources', type=int, nargs='+', default=[1], metavar='Sources', help='number of sources (default: 1)')
        parser.add_argument('--source-state', type=str, default='static', metavar='SourceState', help='state of sources (default: Static)') # ['static', 'mobile']
        parser.add_argument('--simu-exp', action='store_true', default=False, help='experiments on simulated data (default: False)')

        parser.add_argument('--ds-train', action='store_true', default=False, help='change to train stage of downstream tasks (default: False)')
        parser.add_argument('--ds-trainmode', type=str, default='finetune', metavar='DSTrainMode', help='how to train downstream models (default: finetune)') # ['scratchLOW', 'finetune', 'lineareval']
        parser.add_argument('--ds-task', type=str, nargs='+', default=['TDOA'], metavar='DSTask', help='downstream task (default: TDOA estimation)')
        parser.add_argument('--ds-token', type=str, default='all', metavar='DSToken', help='downstream token (default: all)') # ['all', 'cls']
        parser.add_argument('--ds-head', type=str, default='mlp', metavar='DSHead', help='downstream head (default: mlp)')  
        parser.add_argument('--ds-embed', type=str, default='spat', metavar='DSEmbed', help='downstream embed (default: spat)') # ['spec_spat', 'spec', 'spat']
        parser.add_argument('--ds-nsimroom', type=int, default=0, metavar='DSSimRoom', help='number of simulated room used for downstream training (default: 0)') 
        parser.add_argument('--ds-real-sim-ratio', type=int, nargs='+', default=[1, 1], metavar='DSRealSimRatio', help='downstream number ratio between real data and simulated data (default: [1, 1])')
        parser.add_argument('--spec-dembed', type=int, default=512, metavar='SpecDembed', help='spectral embedding dimension (default: 512)')
        parser.add_argument('--spat-dembed', type=int, default=256, metavar='SpatDembed', help='spatial embedding dimension (default: 256)')
        parser.add_argument('--split-spatial-encoder', action='store_true', default=False, help='Enable split spatial encoder (2 completely separate encoders)')
        parser.add_argument('--spectral-enc-input', type=str, default='all', metavar='SpecEncInput', help="input to spectral encoder: 'all' or 'mono' (default: all)")
        parser.add_argument('--pretrain-mode', type=str, default='masked', help='Pretraining mode: masked or autoenc (default: masked)')

        parser.add_argument('--ds-test', action='store_true', default=False, help='change to test stage of downstream tasks (default: False)')
        parser.add_argument('--test-mode', type=str, default='cal_metric_wo_info', metavar='TestMode', help='test mode (default: cal_metric_wo_info)')

        parser.add_argument('--my-tmp', action='store_true', default=False, help='run tmp script only for GPU testing')
        parser.add_argument('--ds-lr', type=float, nargs='+', default=None, help='downstream learning rates; overrides the lr grid (also with --my-tmp)')
        parser.add_argument('--ds-nepoch', type=int, default=None, help='downstream max epochs; overrides the default (also with --my-tmp)')

        parser.add_argument('--exp-dir', type=str, default='exp', help='Experiment directory name (default: exp)')
        parser.add_argument('--exp-root', type=str, default='', help='Absolute experiment directory; overrides <work-dir>/SAR-SSL/<exp-dir>')
        parser.add_argument('--data-dir', type=str, default='', help='Absolute generated-data directory (holds MicSig/simu_ds); overrides <code>/../../SAR-SSL/data')

        # upstream encoder (default: this repo's SARSSL model, pretrained under <exp>/pretrain/<time>)
        parser.add_argument('--upstream', type=str, default='sarssl', choices=['sarssl', 'ssamba_spatial', 'gramt', 'joint', 'stage2spec', 'wavlm'], help='downstream encoder (default: sarssl)')
        parser.add_argument('--joint-mode', type=str, default='concat', choices=['concat', 'fusion', 'spec'], help='joint (code/joint_spatial.py): spec = spectral encoder alone (leakage probe), concat = two separately trained encoders (Pilot A-concat), fusion = joint_pretrain.py --fusion model run with fusion on (Pilot B)')
        parser.add_argument('--joint-head-norm', type=str, default='joint', choices=['joint', 'per_stream'], help='joint concat head: one LayerNorm over both halves (default, all rows before 2026-11-23) or one per encoder half')
        parser.add_argument('--joint-ckpt', type=str, default='', help="joint: concat '<spec_encoder.pth>,<spat_encoder.pth>'; fusion <joint_final.pth>")
        parser.add_argument('--gramt-model', type=str, default='labhamlet/gramt-binaural-frame', help='gramt: HF model id or local dir (code/gramt_spatial.py)')
        parser.add_argument('--ssamba-ckpt', type=str, default='', help='ssamba_spatial: BinauralSSAMBASACModel checkpoint (sac-ssamba audio_model.final.pth); not needed for scratchLOW')
        parser.add_argument('--ssamba-fill', type=str, default='tile', choices=['tile', 'zero', 'none'], help='ssamba_spatial: fill the 10-s input by repeating the clip (tile), with zeros, or not at all (none: sequence = the clip; random init only)')
        parser.add_argument('--ssamba-input', type=str, default='wave', choices=['wave', 'reim', 'ipd', 'ipd3'], help='ssamba_spatial: wave = pretraining STFT made in the model; reim / ipd = SAR-SSL STFT as Re/Im or (log|L|, ILD, cos/sin IPD); random init only')
        parser.add_argument('--ssamba-patch', type=str, default='16x16', choices=['16x16', 'frame'], help='ssamba_spatial: 16x16 patches or full-band single-frame tokens; random init only')
        parser.add_argument('--ssamba-stem', action='store_true', default=False, help='ssamba_spatial: SAR-SSL CNN stem before the patch embedding; random init only')
        parser.add_argument('--ssamba-nframes', type=int, default=None, help='ssamba_spatial ipd/reim: zero-pad the STFT to this many frames (an ssamba_spatial_pretrain.py checkpoint sets it from its meta: 256); use 256 for the random-init control of such a checkpoint')

        args = parser.parse_args()
        assert (args.ds_train + args.ds_test)==1, 'Downstream stage (train or test) is not defined'
        assert args.ds_trainmode in ['scratchLOW', 'finetune', 'lineareval'], 'Downstream train mode in not defined' # 'sratchUP'   
        assert args.test_mode in ['cal_metric', 'cal_metric_wo_info', 'vis_embed'], 'Test mode is undefined'
        assert args.pretrain_mode in ['masked', 'autoenc'], 'Pretraining mode is undefined'
        assert args.spectral_enc_input in ['all', 'mono'], 'Spectral encoder input is undefined'
        self.simu_exp = args.simu_exp
        self.time = args.time
        self.work_dir = args.work_dir
        self.exp_dir = args.exp_dir
        self.exp_root = args.exp_root
        self.data_dir = args.data_dir
        if args.upstream == 'joint':
            assert args.ds_trainmode == 'lineareval' and args.joint_ckpt, '--upstream joint: lineareval only, needs --joint-ckpt'
        if args.upstream == 'wavlm':
            assert args.ds_trainmode == 'lineareval' and args.joint_ckpt, '--upstream wavlm: lineareval only, needs --joint-ckpt [random:]L<k>[:resid=<npz>]'
        if args.upstream == 'stage2spec':
            assert args.ds_trainmode == 'lineareval' and args.joint_ckpt, '--upstream stage2spec: lineareval only, needs --joint-ckpt <spec_encoder.pth | random:<spec_encoder.pth>>'
        if args.upstream == 'ssamba_spatial':
            assert args.ds_trainmode == 'scratchLOW' or args.ssamba_ckpt, '--upstream ssamba_spatial needs --ssamba-ckpt'
        self.ds_token = args.ds_token
        self.ds_head = args.ds_head
        self.ds_embed = args.ds_embed
        self.ds_nsimroom = args.ds_nsimroom
        self.split_spatial_encoder = args.split_spatial_encoder

        self.ds_specifics = {'task': args.ds_task}
        if self.simu_exp:
            print('\nSimulated experiments:', 'time='+self.time, 'task='+str(args.ds_task), 'ds-embed='+self.ds_embed)
        else:
            if ('TDOA' in args.ds_task) & (len(args.ds_task)==1):
                ds_data = 'real_locata'
            else:
                ds_data = 'real_ace'
            self.ds_specifics['data'] = ds_data
            self.ds_specifics['real_sim_ratio'] = args.ds_real_sim_ratio
            print('\nReal-world experiments:', 'time='+self.time, 'task='+str(args.ds_task), 'ds-embed='+self.ds_embed, 'data='+self.ds_specifics['data'], 'real_sim_ratio='+str(self.ds_specifics['real_sim_ratio']))

        args.ds_specifics = self.ds_specifics
        args.acoustic_setting = self.acoustic_setting
        
        if self.simu_exp: ## Simulate data
            bs_set = [8] # simulated
            lr_set = [0.001, 0.0005, 0.0001, 0.00005] # simulated
            nepoch = 200
            num = args.ds_nsimroom * 100
            ntrial = np.maximum(1, round(32/(args.ds_nsimroom+10e-4)))
            self.ntrail = ntrial

            if args.my_tmp:
                lr_set = [0.0001]
                nepoch = 20
                ntrial = 1
                self.ntrail = 1
            if args.ds_lr: lr_set = list(args.ds_lr)
            if args.ds_nepoch: nepoch = args.ds_nepoch

            args.ds_setting = {}
            args.ds_setting['TDOA'] = {'nepoch': nepoch, 'num': num, 'lr_set': lr_set, 'bs_set': bs_set, 'ntrial': ntrial}
            args.ds_setting['DRR'] = {'nepoch': nepoch, 'num': num, 'lr_set': lr_set, 'bs_set': bs_set, 'ntrial': ntrial}
            args.ds_setting['C50'] = {'nepoch': nepoch, 'num': num, 'lr_set': lr_set, 'bs_set': bs_set, 'ntrial': ntrial}
            args.ds_setting['T60'] = {'nepoch': nepoch, 'num': num, 'lr_set': lr_set, 'bs_set': bs_set, 'ntrial': ntrial}
            args.ds_setting['ABS'] = {'nepoch': nepoch, 'num': num, 'lr_set': lr_set, 'bs_set': bs_set, 'ntrial': ntrial}
            self.extra_info = 'R'+str(args.ds_nsimroom)

        else: ## Real-world data
            bs_set = [16] # real-world
            lr_set = [0.001, 0.0001] # real-world 
            nepoch = 200
            num_TDOA = 80000
            if (args.ds_trainmode == 'finetune'):
                if self.ds_specifics['real_sim_ratio'] == [1,0]:
                    num = 1600
                elif self.ds_specifics['real_sim_ratio'] == [1,1]:
                    num = 3200
                elif self.ds_specifics['real_sim_ratio'] == [0,1]:
                    num = 32000
            elif (args.ds_trainmode == 'scratchLOW'):
                if self.ds_specifics['real_sim_ratio'] == [1,0]:
                    num = 1600
                elif self.ds_specifics['real_sim_ratio'] == [1,1]:
                    num = 16000
                elif self.ds_specifics['real_sim_ratio'] == [0,1]:
                    num = 32000
            else:
                raise Exception('Undefined trainmode for the number of real-world training data')
            ntrial = 1
                
            ## Inff plot: set to infinite training epochs for plotting training curves 
            # lr_set = [0.0001] # for TDOA estimation on real-world data 
            # nepoch = 60 # TDOA 
            # num_TDOA = 80000
            # # lr_set = [0.001, 0.0001]
            # # num = 3200
            # # # nepoch = 50 # T60
            # # # nepoch = 300 # DRR
            # # # # nepoch = 150 # C50
            # # # nepoch = 50 # ABS
            # # # nepoch = 200 # TDOA
            
            args.ds_setting = {}
            args.ds_setting['TDOA'] = {'nepoch': nepoch, 'num': num_TDOA, 'lr_set': lr_set, 'bs_set': bs_set, 'ntrial': ntrial}
            args.ds_setting['DRR'] = {'nepoch': nepoch, 'num': num, 'lr_set': lr_set, 'bs_set': bs_set, 'ntrial': ntrial}
            args.ds_setting['C50'] = {'nepoch': nepoch, 'num': num, 'lr_set': lr_set, 'bs_set': bs_set, 'ntrial': ntrial}
            args.ds_setting['T60'] = {'nepoch': nepoch, 'num': num, 'lr_set': lr_set, 'bs_set': bs_set, 'ntrial': ntrial}
            args.ds_setting['ABS'] = {'nepoch': nepoch, 'num': num, 'lr_set': lr_set, 'bs_set': bs_set, 'ntrial': ntrial}

        return args

    def dir(self):
        """ Function: Get directories of code, data and experimental results
        """ 
        work_dir = self.work_dir
        dirs = {}

        dirs['code'] = work_dir + '/SAR-SSL/code'
        # dirs['data'] = work_dir + '/data'
        # dirs['gerdata'] = work_dir + '/SAR-SSL/data'
        dirs['data'] = self.work_dir_local + '/data'
        dirs['gerdata'] = self.work_dir_local + '/SAR-SSL/data'
        dirs['exp'] = work_dir + '/SAR-SSL/' + self.exp_dir
        if self.data_dir:
            dirs['gerdata'] = self.data_dir
        if self.exp_root:
            dirs['exp'] = self.exp_root

        dirs['srcsig_train'] = dirs['data'] + '/SrcSig/wsj0/tr'
        dirs['srcsig_val'] = dirs['data'] + '/SrcSig/wsj0/dt'
        dirs['srcsig_test'] = dirs['data'] + '/SrcSig/wsj0/et'
        
        dirs['noisig_train'] = dirs['data'] + '/NoiSig/NOISEX-92'
        dirs['noisig_val'] = dirs['data'] + '/NoiSig/NOISEX-92'
        dirs['noisig_test'] = dirs['data'] + '/NoiSig/NOISEX-92'

        # simualted experiments
        if self.simu_exp:
            dirs['micsig_train_simu'] = []
            micsig_train_simu_dir = dirs['gerdata'] + '/MicSig/simu_ds/train'
            for trail_idx in range(self.ntrail):
                room_dirs = []
                for room_idx in range(self.ds_nsimroom):
                    idx = trail_idx * self.ds_nsimroom + room_idx + 1
                    room_dirs += [os.path.join(micsig_train_simu_dir , 'R'+str(idx))]
                dirs['micsig_train_simu'] += [room_dirs]

            dirs['micsig_val_simu'] = dirs['gerdata'] + '/MicSig/simu_ds/val'
            dirs['micsig_test_simu'] = dirs['gerdata'] + '/MicSig/simu_ds/test'

            data_model_flag = 'sim_'

        # real-world experiments
        else:
            # ACE-DRR, T60, C50, ABS estimation
            dirs['rir_real'] = dirs['gerdata'] + '/RIR/real/ACE'
            dirs['rir_train_simu'] = dirs['gerdata'] + '/RIR/simu/train'

            # LOCATA-TDOA estimation
            dirs['micsig_real'] = dirs['data'] + '/MicSig/LOCATA'
            dirs['micsig_real'] = dirs['gerdata'] + '/MicSig/real_ds_locata'
            dirs['micsig_train_simu'] = dirs['gerdata'] + '/MicSig/simu_ds/train'

            data_model_flag = 'real_' + 'train' + str(self.ds_specifics['real_sim_ratio'][0]) + 'real'+ str(self.ds_specifics['real_sim_ratio'][1]) + 'sim_valreal'

        # Experimental data
        dirs['log_pretrain'] = dirs['exp'] + '/pretrain/' + self.time
        
        dirs['log_task'] = dirs['exp'] + '/' + 'TASK' + '/' + self.time

        dirs['log_task_scratchLOW'] = dirs['log_task'] + '/scratchlow-' + self.ds_token + '-' + self.ds_head + '-' + 'NUM' + '-' + 'LR-BAS-TRI' + '-' + self.ds_embed + '-' + data_model_flag + self.extra_info

        dirs['log_task_finetune'] = dirs['log_task'] + '/finetune-' + self.ds_token + '-' + self.ds_head + '-' + 'NUM' + '-' + 'LR-BAS-TRI' + '-' + self.ds_embed + '-' + data_model_flag  + self.extra_info
        dirs['log_task_lineareval'] = dirs['log_task'] + '/lineareval-' + self.ds_token + '-' + self.ds_head + '-' + 'NUM' + '-' + 'LR-BAS-TRI' + '-' + self.ds_embed + '-' + data_model_flag + self.extra_info
        
        return dirs

if __name__ == '__main__':

    args = opt_pretrain().parse()
    dirs = opt_pretrain().dir()
    print('gpu-id: ' + str(args.gpu_id))
    print('code path:' + dirs['code']) 
