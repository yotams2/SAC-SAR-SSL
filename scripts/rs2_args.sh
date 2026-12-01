# Reverse stage 2 (b) fine-tune launch args (sourced by rs2_dryrun.sbatch and launch_rs2.sh): ipd16_sac's recipe
# (lr 4e-4, its final lr; bs 128; MPG x10 + MPC x1 + SAC 0.02), 10 ep, from ipd16_sac's encoder_final; + the CKA term.
RS2_ARGS=(--sac-lambda 0.02 --nepoch 10 --init-encoder /scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain/ipd16_sac/encoder_final.pth
	--hsic-targets /scratch200/yotams2/SAC-SAR-SSL/exp/wavlm_targets
	--warmup-head-steps 300 --snapshot-epochs 1 2 5)  # head-only warm-up (Yotam 12-01 23:35); epoch 1 = first post-warm-up snapshot
