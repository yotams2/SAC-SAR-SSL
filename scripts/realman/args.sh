# RealMAN pilot Step 1 (Yotam 12-09 ~08:05; results decisions 2026-12-09 08:08): one source of truth for the 3 arms.
# Reference = ipd16_sac_2x (--sac-lambda 0.02 --extra-tar simu_ls2x --nepoch 15 --lr-patience 1 = 11,715 steps).
# Arms are 1x-sized (50,000 RealMAN clips, 30 ep = 11,700 steps, trainer default lr_patience 2 = 780 steps, = 2x's 1 ep x 780).
RM_TAR=/scratch200/yotams2/SAC-SAR-SSL/data/MicSig/realman_pretrain.tar
SAC2X=/scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain/ipd16_sac_2x/encoder_final.pth
ARGS_NOSAC_RM=()
ARGS_NOSAC_RM_R2=(--loss-guard 3)  # rerun after nosac_rm diverged (Yotam 12-11)
ARGS_SAC_RM=(--sac-lambda 0.02)
ARGS_SAC_SIM2RM=(--sac-lambda 0.02 --init-encoder "$SAC2X")
# Clipped pair (Yotam 12-12; decisions 12-12 pre-registration): original arm args + these (C appended by clip_launch.sbatch)
CLIP_EXTRA=(--loss-guard 3 --log-grad-norm --snapshot-epochs 10)
