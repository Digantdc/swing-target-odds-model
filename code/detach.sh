#!/bin/zsh
# detach.sh <logfile> <command...> : run a command in its OWN SESSION (os.setsid) so it survives the parent
# process group being torn down (the 2026-09-07 19:3x incident: nohup jobs died with the orchestrator).
LOG="$1"; shift
python3 -c 'import os,sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' "$@" > "$LOG" 2>&1 < /dev/null &
echo "detached pid $! -> $LOG"
