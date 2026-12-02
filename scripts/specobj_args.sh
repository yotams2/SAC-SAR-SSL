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
