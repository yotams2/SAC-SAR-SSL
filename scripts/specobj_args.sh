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
