#!/bin/bash
# S2a (stage2_s2a, no HSIC): its evals + the random-init rows of the new front end.
S2_RUN=stage2_s2a S2_LABEL=stage2s2a S2_RANDOM=1 exec bash scripts/evals/stage2.sh
