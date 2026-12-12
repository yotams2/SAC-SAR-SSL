#!/bin/bash
# commit + push from a node that has git (the Jupyter node and the reimaged CPU nodes have none, 12-12). Explicit paths only.
G=$(command -v git || ls /usr/bin/git /bin/git 2>/dev/null | head -1); echo "$(hostname -s) $(uname -r) git=$G"; [ -z "$G" ] && exit 2
exec 9>$HOME/.gitpush.lock; flock 9
cd ~/SAC-SAR-SSL-results && $G add results/decisions.md results/analysis/realman_feasibility
$G diff --cached --quiet || $G commit -qm "${MSG:-results sync}

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
$G pull -q --rebase && $G push -q; echo "results: $($G log --oneline -1) | $($G status -sb | head -1)"
cd ~/SAC-SAR-SSL && $G add code/ssamba_spatial_pretrain.py code/diag_hooks.py code/replay_guard.py scripts/realman/ 
$G diff --cached --quiet || $G commit -qm "${CMSG:-RealMAN divergence diagnostic: --diag-log hooks, guard-batch replay, noise-free finder; ep10 report EXTRA hook; gitpush}

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
$G pull -q --rebase && $G push -q; echo "code: $($G log --oneline -1) | $($G status -sb | head -1)"
