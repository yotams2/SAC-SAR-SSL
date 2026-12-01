#!/bin/bash
# specmono10 (12-01, RQ3): spectral-only encoder with the mono-matching front end, 10 ep. Same evals as stage 2's
# spectral encoder (speech probes SC2 / SID / ER + leakage on TDOA / T60 / DRR) + the random-init rows of this front end.
S2_RUN=specmono10 S2_LABEL=specmono10 S2_RANDOM=1 exec bash scripts/evals/stage2.sh
