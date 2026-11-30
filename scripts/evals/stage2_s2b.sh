#!/bin/bash
# S2b (stage2_s2b, + HSIC): its evals + the held-out CKA / decoder-shuffle job over both arms.
S2_RUN=stage2_s2b S2_LABEL=stage2s2b S2_HELDOUT=1 exec bash scripts/evals/stage2.sh
