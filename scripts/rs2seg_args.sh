# rs2seg (Yotam 2026-12-02 12:45) launch args: rs2ft_raw's exactly (rs2_args.sh + --hsic-layers 5,13 + its lambda_clip)
# + the within-clip segment CKA term on WavLM L13. SEG_LAMBDA from the rs2seg dry run's rule json.
source "$(dirname "${BASH_SOURCE[0]}")/rs2_args.sh"
RS2SEG_RULE=/scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain/_rs2seg_rule.json
LAM_CLIP=$(python3 -c "import json;print(json.load(open('/scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain/_rs2_rule_raw.json'))['lambda'])")
RS2SEG_ARGS=("${RS2_ARGS[@]}" --hsic-layers 5,13 --hsic-lambda "$LAM_CLIP" --seg-targets /scratch200/yotams2/SAC-SAR-SSL/exp/wavlm_targets --seg-layer 13)
# rs2segW (Yotam 12-02 13:55): same, segment term = split-batch ridge R² (scale-invariant α = 0.1 tr(XᵀX)/d)
RS2SEGW_RULE=/scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain/_rs2segW_rule.json
RS2SEGW_ARGS=("${RS2SEG_ARGS[@]}" --seg-penalty ridge --seg-ridge-c 0.1)
RS2SEG_BRANCH=/scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain/_rs2seg_branch.txt  # rs2seg | rs2segW (swap rule, 13:55)
RS2SEGW_PASS=/scratch200/yotams2/SAC-SAR-SSL/exp/ssamba_pretrain/_rs2segW_dryrun.PASS
