#!/usr/bin/env bash
# Emulate a cluster on one machine: one worker process per variant, each pinned to one core.
# Usage: scripts/local_cluster.sh MANIFEST SAMPLES.npz [extra `vp requester` options]
set -euo pipefail
manifest=$1 samples=$2
shift 2
port=${VP_BASE_PORT:-7710}
tmp=$(mktemp -d)
pids=()
trap 'kill "${pids[@]}" 2>/dev/null || true; rm -rf "$tmp"' EXIT

names=$(python3 -c "import json,sys; print(*[v['name'] for v in json.load(open(sys.argv[1]))['variants']])" "$manifest")
{ echo "k: 2"; echo "deadline_ms: 500"; echo "nodes:"; } > "$tmp/cluster.yaml"
i=0
for name in $names; do
  pin=()
  command -v taskset > /dev/null && pin=(taskset -c "$((i % $(nproc)))")
  "${pin[@]}" vp worker --host 127.0.0.1 --port $((port + i)) --name "$name" 2> "$tmp/$name.log" &
  pids+=($!)
  echo "  - {host: 127.0.0.1, port: $((port + i)), variant: $name}" >> "$tmp/cluster.yaml"
  i=$((i + 1))
done
vp requester "$tmp/cluster.yaml" --manifest "$manifest" --images "$samples" "$@"
