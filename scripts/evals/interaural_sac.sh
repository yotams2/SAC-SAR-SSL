#!/bin/bash
# A1 ipd3_sac: its evals + the random-init interaural-only speech floor.
IA_RUN=ipd3_sac IA_LABEL=ia_sac_final IA_RANDOM=1 exec bash scripts/evals/interaural.sh
