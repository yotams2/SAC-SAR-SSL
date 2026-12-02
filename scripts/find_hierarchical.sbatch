#!/bin/bash
#SBATCH --job-name=find_hier
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --constraint=ib_dj
#SBATCH --exclude=compute-0-351
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# 2026-12-02 (Yotam item 4): find SAR-SSL hierarchical spatial-encoder pretrain runs + checkpoints on the /moshe-data backup.
set -uo pipefail
M=/moshe-data/blaufer-data/yotams2/SAC-SAR-SSL/exp
echo "$(date) $(hostname)"; ls -d $M/pretrain 2>&1; echo "pretrain dirs: $(ls $M/pretrain 2>/dev/null | wc -l)"
ls $M/pretrain/*/ 2>/dev/null | grep -v "^/" | sort | uniq -c | sort -rn | head -20
echo "===== text files mentioning hierarchical (true)"
for d in $M/pretrain/*/; do
	hit=$(find "$d" -maxdepth 2 -type f \( -name '*.json' -o -name '*.txt' -o -name '*.yaml' -o -name '*.log' -o -name '*.md' \) -size -2M -print0 2>/dev/null \
		| xargs -0 grep -l -i -E "hierarchical[\"' :=]+(true|True|1)\b|--hierarchical" 2>/dev/null | head -3)
	if [ -n "$hit" ]; then echo "== $d"; echo "$hit"; find "$d" -maxdepth 3 \( -name '*.tar' -o -name '*.pth' -o -name '*.pt' -o -name '*.ckpt' \) -printf '%TY-%Tm-%Td %s %p\n' 2>/dev/null | head -8; fi
done
echo "$(date) done"
