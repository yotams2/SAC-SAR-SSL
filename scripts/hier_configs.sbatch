#!/bin/bash
#SBATCH --job-name=hier_cfg
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --constraint=ib_dj
#SBATCH --exclude=compute-0-351
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# 2026-12-02: describe the hierarchical SAR-SSL pretrain runs on /moshe-data (flags + description), for the RunAI copy.
M=/moshe-data/blaufer-data/yotams2/SAC-SAR-SSL/exp/pretrain
for t in 03041251 03051222 03081455 03101553 03251936 03301114 03301429 04271542 04291449 05061023 05111531; do
	echo "== $t"; head -c 400 $M/$t/description.txt; echo
	python3 - "$M/$t/config.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); d = d[0] if isinstance(d, list) else d
keys = ['hierarchical', 'hierarchical_w_stop_grad', 'hierarchical_stop_grad_branch', 'hierarchical_w_ch_att', 'hierarchical_adv',
        'split_spatial_encoder', 'feature_sim_loss', 'obt', 'spat_dembed', 'nepoch', 'hierarchical_feature_sim_room_temperature',
        'hierarchical_feature_sim_doa_temperature', 'hierarchical_feature_sim_room_sigma', 'hierarchical_feature_sim_doa_sigma', 'work_dir', 'exp_dir']
print({k: d.get(k) for k in keys if k in d})
PY
done
