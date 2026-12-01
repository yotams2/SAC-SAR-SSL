# Launch args of the RQ3 objective arms (sourced by launch_specobj.sh and specobj_dryrun.sbatch: one source of truth).
# Recipe = specmono10 (spec_objective_pretrain.py defaults: lr 4e-4, bs 128, warm-up 5 % + cosine, clip x3 median, 10 ep).
ARGS_C1=(--objective mae --mask-ratio 0.8 --dec-depth 8 --dec-dim 512 --nepoch 10 --seed 1 --snapshot-epochs 2 5)
ARGS_C2=(--objective hubert --labels-dir /scratch200/yotams2/SAC-SAR-SSL/exp/hubert_labels --mask-cols 13 --nepoch 10 --seed 1 --snapshot-epochs 2 5)
