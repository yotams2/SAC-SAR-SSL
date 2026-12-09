#!/bin/bash
#SBATCH --job-name=rm_render
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --constraint=ib_dj
#SBATCH --exclude=compute-0-284
#SBATCH --cpus-per-task=2
#SBATCH --mem=40G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# RealMAN pilot gate (decisions 2026-12-09 08:08): only if all 51 archives staged AND pair 9-13 >= 90 % within one sample in
# EVERY scene (geometry_check.json fail_9_13 empty): render the pretraining tar (render_pretrain.py; training-scene noise
# only, Yotam ~08:25), then submit the GPU dry run (scripts/realman/dryrun.sbatch). Training is launched by hand after the dry run.
set -euo pipefail
REPO_ROOT=$HOME/SAC-SAR-SSL
source "$HOME/sac-ssamba/env.sh"
R=/scratch200/yotams2/realman
OUT=/scratch200/yotams2/SAC-SAR-SSL/data/MicSig/realman_pretrain.tar
n=$(ls $R/logs/*.done | wc -l); echo "$(date) staged archives: $n / 51"
[ "$n" -eq 51 ] || { echo "GATE FAIL: staging incomplete"; exit 1; }
# Yotam 12-09 ~15:15 (decisions): the 4 scenes failing 9-13 (geometry 24004703) are ACCEPTED as label problems (labels-only
# exclusion); any OTHER failing scene still stops the chain.
ACCEPT="Car-Electric Car-Gasoline Gym LivingRoom4"
"$PYTHON" -c "import json,sys; f=json.load(open('$R/geometry_check.json'))['fail_9_13']; new=sorted(set(f)-set('$ACCEPT'.split())); print('fail_9_13', f, 'not accepted', new); sys.exit(1 if new else 0)" || { echo "GATE FAIL: 9-13 < 90 % in a scene not accepted: STOP, ask Yotam"; exit 1; }
source "$REPO_ROOT/scripts/space_guard.sh"; space_guard 60
[ -f "$OUT" ] || nice -n 19 "$PYTHON" -u "$REPO_ROOT/scripts/realman/render_pretrain.py" $R/shards $R/noise "$OUT"
cd "$REPO_ROOT" && sbatch --parsable scripts/realman/dryrun.sbatch
echo "$(date) done"
