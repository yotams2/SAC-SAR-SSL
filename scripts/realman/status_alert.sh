# status_alert "text": put a line at the top of ~/STATUS.md (night plan 12-12: every alert goes there)
status_alert() { sed -i "1a **!! $(date '+%m-%d %H:%M') $*" "$HOME/STATUS.md" || true; }
