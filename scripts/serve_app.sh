#!/bin/bash
# Start the ISL prototype on a compute node (MediaPipe needs libGL, which the login node lacks).
#   bash scripts/serve_app.sh [PORT] [HOURS]
# Then, in VS Code (connected to the login node): Ports panel -> "Forward a Port" -> <node>:<PORT>
# (the node name is printed below). If VS Code cannot forward to another host, run on the
# login node:  python scripts/port_relay.py <PORT> <node> <PORT>   and forward localhost:<PORT>.
PORT=${1:-8000}
HOURS=${2:-2}
cd "$(dirname "$0")/.." || exit 1
exec srun -p rtx --cpus-per-task=4 --mem=8G --time="$(printf '%02d:00:00' "$HOURS")" -J isl_app \
  bash -c "echo \"ISL app on node \$(hostname), port $PORT\"; \
           exec ~/envs/isl_dl/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port $PORT"
