# Data-scaling curve (Yotam 12-08 23:25; results decisions b005523): one source of truth for the 4 arms' launch args.
# = ipd16_sac (--sac-lambda 0.02) / ipd16_nosac (trainer defaults) except train_subset, nepoch, lr_patience (patience scaled
# so the LR schedule is matched in steps: 1x 2 ep x 390 = 780 steps; 1/2 4 x 195 = 780; 1/4 8 x 97 = 776).
SUBSETS=/scratch200/yotams2/SAC-SAR-SSL/data/MicSig/subsets_1x
D25=(--train-subset $SUBSETS/1x_d25.txt --nepoch 120 --lr-patience 8)
D50=(--train-subset $SUBSETS/1x_d50.txt --nepoch 60 --lr-patience 4)
ARGS_SAC_D25=(--sac-lambda 0.02 "${D25[@]}"); ARGS_NOSAC_D25=("${D25[@]}")
ARGS_SAC_D50=(--sac-lambda 0.02 "${D50[@]}"); ARGS_NOSAC_D50=("${D50[@]}")
