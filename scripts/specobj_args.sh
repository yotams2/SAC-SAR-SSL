# Launch args of the RQ3 objective arms (sourced by launch_specobj.sh and specobj_dryrun.sbatch: one source of truth).
# Recipe = specmono10 (spec_objective_pretrain.py defaults: lr 4e-4, bs 128, warm-up 5 % + cosine, clip x3 median, 10 ep).
ARGS_C1=(--objective mae --mask-ratio 0.8 --dec-depth 8 --dec-dim 512 --nepoch 10 --seed 1 --snapshot-epochs 2 5)
ARGS_C2=(--objective hubert --labels-dir /scratch200/yotams2/SAC-SAR-SSL/exp/hubert_labels --mask-cols 13 --nepoch 10 --seed 1 --snapshot-epochs 2 5)
# 12-02 (Yotam): C2-it2 = HuBERT iteration 2 (k-means 500 on C2 s1's layer-12 column features; labels from
# code/hubert_it2_labels.py), otherwise C2 it1. C3 = soft HuBERT (frame-level SAC on it1's MFCC frames; code/dump_mfcc.py).
ARGS_C2IT2=(--objective hubert --labels-dir /scratch200/yotams2/SAC-SAR-SSL/exp/hubert_it2_labels --k 500 --mask-cols 13 --nepoch 10 --seed 1 --snapshot-epochs 2 5)
ARGS_C3=(--objective softhubert --mfcc-dir /scratch200/yotams2/SAC-SAR-SSL/exp/mfcc_frames --c3-frames 8 --c3-dim 256 --c3-tau 0.3 --mask-cols 13 --nepoch 10 --seed 1 --snapshot-epochs 2 5)
# keys allowed to differ from specobj_c2's args.json in the dry-run config diff (k / mfcc_dir / c3_* are new trainer
# options that specobj_c2's args.json predates; their values are the arm's own)
ALLOW_C2IT2=labels_dir,k,mfcc_dir,c3_frames,c3_dim,c3_tau
ALLOW_C3=objective,labels_dir,k,mfcc_dir,c3_frames,c3_dim,c3_tau
# 12-02 09:45 (Yotam): C3 with SAC perplexity targets (fixed perplexity 30). Variant (a) = it1 MFCC standardised with global
# train stats; (b) = no c0 (36 dims) + per-clip CMVN; (bm) = (b) with same-clip pairs masked out. Choice rule in RUNS.md.
C3P=(--objective softhubert --mfcc-dir /scratch200/yotams2/SAC-SAR-SSL/exp/mfcc_frames --c3-frames 8 --c3-dim 256 --c3-tau 0.3 --c3-target perplexity --c3-perplexity 30 --mask-cols 13 --nepoch 10 --seed 1 --snapshot-epochs 2 5)
ARGS_C3A=("${C3P[@]}" --c3-feats std)
ARGS_C3B=("${C3P[@]}" --c3-feats nc0cmvn)
ARGS_C3BM=("${C3P[@]}" --c3-feats nc0cmvn --c3-mask-same-clip)
ALLOW_C3P=objective,labels_dir,k,mfcc_dir,c3_frames,c3_dim,c3_tau,c3_target,c3_perplexity,c3_feats,c3_mask_same_clip,c3_std_clips
ALLOW_C3A=$ALLOW_C3P; ALLOW_C3B=$ALLOW_C3P; ALLOW_C3BM=$ALLOW_C3P
ALLOW_C2IT2=$ALLOW_C2IT2,c3_target,c3_perplexity,c3_feats,c3_mask_same_clip,c3_std_clips
# 12-02 09:45 (Yotam): C4 = C2 it1 + lambda_c x clip-level SAC on eGeMAPS-18 (code/dump_egemaps.py cues); lambda_c from the
# gradient-share rule (dry run -> exp/_c4_clip_sac_rule.json), appended at launch as --clip-sac-lambda.
ARGS_C4=(--objective hubert --labels-dir /scratch200/yotams2/SAC-SAR-SSL/exp/hubert_labels --mask-cols 13 --clip-cues-dir /scratch200/yotams2/SAC-SAR-SSL/exp/eg18_cues --clip-tau 0.12 --nepoch 10 --seed 1 --snapshot-epochs 2 5)
ALLOW_C4=k,mfcc_dir,c3_frames,c3_dim,c3_tau,c3_target,c3_perplexity,c3_feats,c3_mask_same_clip,c3_std_clips,clip_sac_lambda,clip_cues_dir,clip_tau,clip_sac_rule_batches
# 12-02 09:59: clip_* (C4 options, default off) are newer than specobj_c2's args.json too.
ALLOW_C3P=$ALLOW_C3P,clip_sac_lambda,clip_cues_dir,clip_tau,clip_sac_rule_batches
ALLOW_C3A=$ALLOW_C3P; ALLOW_C3B=$ALLOW_C3P; ALLOW_C3BM=$ALLOW_C3P
ALLOW_C2IT2=$ALLOW_C2IT2,clip_sac_lambda,clip_cues_dir,clip_tau,clip_sac_rule_batches
# 12-02 10:20 (Yotam): C4p = C4 with per-group perplexity-10 clip targets; lambda_c recomputed (exp/_c4p_clip_sac_rule.json).
ARGS_C4P=("${ARGS_C4[@]}" --clip-target perplexity --clip-perplexity 10)
ALLOW_C4P_VS_C4=clip_target,clip_perplexity,clip_sac_lambda
# 12-03 12:45 (Yotam): spectral 2x = C2 / C4 seed 1 exactly, except data = 1x + the LibriSpeech 2x half (multi-tar),
# 5 epochs (= the 10-ep 1x runs' optimiser steps), and targets / cues + their normalisation recomputed on the 2x data with
# the 1x procedure (exp/hubert_labels_2x, exp/eg18_cues_2x). C4's lambda_c stays the fixed 0.08741255380096725 (NOT recomputed).
LS2X=/scratch200/yotams2/SAC-SAR-SSL/data/MicSig/simu_ls2x_pretrain.tar
ARGS_C2_2X=(--objective hubert --labels-dir /scratch200/yotams2/SAC-SAR-SSL/exp/hubert_labels_2x --mask-cols 13 --nepoch 5 --seed 1 --snapshot-epochs 2 5 --extra-tar $LS2X)
ARGS_C4_2X=(--objective hubert --labels-dir /scratch200/yotams2/SAC-SAR-SSL/exp/hubert_labels_2x --mask-cols 13 --clip-cues-dir /scratch200/yotams2/SAC-SAR-SSL/exp/eg18_cues_2x --clip-tau 0.12 --nepoch 5 --seed 1 --snapshot-epochs 2 5 --extra-tar $LS2X --clip-sac-lambda 0.08741255380096725)
# dry-run diff vs specobj_c2 / specobj_c4 args.json: only these may differ; keys newer than the reference count as the trainer default
ALLOW_C2_2X=extra_tar,nepoch,labels_dir
ALLOW_C4_2X=extra_tar,nepoch,labels_dir,clip_cues_dir
ABSENT_C2_2X='k=100,mfcc_dir=null,c3_frames=8,c3_dim=256,c3_tau=0.3,c3_target="median",c3_perplexity=30.0,c3_feats="raw",c3_mask_same_clip=false,c3_std_clips=2000,clip_sac_lambda=0.0,clip_cues_dir=null,clip_tau=0.12,clip_sac_rule_batches=0,clip_target="median",clip_perplexity=10.0'
ABSENT_C4_2X='clip_target="median",clip_perplexity=10.0'
# 12-07 11:15 (Yotam; results decisions c248295): segSAC = C2 it1 + lambda x segment-level SAC (DTW-MFCC cue,
# code/dump_segcues.py cues). lambda = r / median(|grad segSAC| / |grad CE|) from the dry run's rule (exp/segsac/seg_sac_rule.json);
# r = 1 primary, 0.25 / 2.5 sensitivity. --seg-sac-lambda is appended by the launcher.
ARGS_SEGSAC=(--objective hubert --labels-dir /scratch200/yotams2/SAC-SAR-SSL/exp/hubert_labels --mask-cols 13 --nepoch 10 --seed 1 --snapshot-epochs 2 5 --seg-cues-dir /scratch200/yotams2/SAC-SAR-SSL/exp/segsac/cues_wsj0)
ALLOW_SEGSAC=seg_cues_dir,seg_sac_lambda,seg_S,seg_tau,seg_perplexity,seg_proj,seg_vad_db,seg_keep,seg_dist,seg_sac_rule_batches
ABSENT_SEGSAC=$ABSENT_C2_2X,extra_tar=[],real_frames=null,sched_steps=null
# 12-07 (Yotam 11:15 / 12:08) segSAC Phase 2B: pretraining on UNLABELLED SC2 train audio (sc2_simu_pretrain.tar, 84,843
# 2.0-s clips = 198 real fbank frames = 13 real columns), exactly 3,900 steps (cosine over 3,900, warm-up 195; 6 epochs
# of 662 steps capped by --max-steps), mask 7 of the 13 real columns (50 %, rounded up; C2: 13 of 26), labels = k-means
# refit on SC2 audio (exp/hubert_labels_sc2). PAIRED_TAR = the SC2 tar.
SC2TAR=/scratch200/yotams2/SAC-SAR-SSL/data/MicSig/sc2_simu_pretrain.tar
ARGS_C2SC2=(--objective hubert --labels-dir /scratch200/yotams2/SAC-SAR-SSL/exp/hubert_labels_sc2 --mask-cols 7 --nepoch 6 --sched-steps 3900 --max-steps 3900 --seed 1 --snapshot-epochs 2 5 --num-train 84843 --real-frames 198)
ARGS_SEGSC2=("${ARGS_C2SC2[@]}" --seg-cues-dir /scratch200/yotams2/SAC-SAR-SSL/exp/segsac/cues_sc2)
ARGS_CLIPSC2=("${ARGS_C2SC2[@]}" --clip-cues-dir /scratch200/yotams2/SAC-SAR-SSL/exp/eg18_cues_sc2 --clip-tau 0.12 --clip-target perplexity --clip-perplexity 10)
ALLOW_SC2DATA=tar,labels_dir,mask_cols,nepoch,sched_steps,num_train,real_frames
ABSENT_SC2=$ABSENT_C2_2X,extra_tar=[],seg_cues_dir=null,seg_sac_lambda=0.0,seg_S=256,seg_tau=0.3,seg_perplexity=10.0,seg_proj=128,seg_vad_db=30.0,seg_keep=0.5,seg_dist="dtw",seg_sac_rule_batches=0,real_frames=null,sched_steps=null
# 12-08 23:25 (Yotam; results decisions b005523): c4sc2 = specobj_clipsc2 exactly except clip targets from C4's near-uniform
# median rule (clip_target median) instead of perplexity 10; lambda_c = clipsc2's 0.11797370865446653, NOT recomputed.
ARGS_C4SC2=("${ARGS_C2SC2[@]}" --clip-cues-dir /scratch200/yotams2/SAC-SAR-SSL/exp/eg18_cues_sc2 --clip-tau 0.12 --clip-target median --clip-perplexity 10 --clip-sac-lambda 0.11797370865446653)
# 12-09 08:25 (Yotam; results decisions 012b9b0): seed 2 of clipsc2 and c4sc2 = the seed-1 configs except --seed 2
# (lambda_c 0.11797370865446653 for both, not recomputed). Config diff vs the seed-1 args.json: only seed.
ARGS_CLIPSC2_S2=("${ARGS_CLIPSC2[@]}" --clip-sac-lambda 0.11797370865446653 --seed 2)
ARGS_C4SC2_S2=("${ARGS_C4SC2[@]}" --seed 2)
EXCL_S2='compute-0-[18,53,58,282,284,291,300,376,419,420]'
