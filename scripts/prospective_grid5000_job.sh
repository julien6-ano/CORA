#!/usr/bin/env bash
# Compute-node entry point for one immutable, non-confirmatory pilot.
set -euo pipefail
if [[ $# != 8 ]]; then
  echo "usage: $0 SNAPSHOT_ROOT OUTPUT_DIR CONTROL_DIR CONFIG_REL PILOT_MANIFEST_REL_OR_NONE SHARD_INDEX_OR_NONE SHARD_COUNT_OR_NONE PILOT_NODE_REL_OR_NONE" >&2
  exit 2
fi
root=$1
output=$2
control=$3
config=$4
pilot_manifest=$5
shard_index=$6
shard_count=$7
pilot_node=$8
envroot=/home/jsoule/cora-grid5000/releases/g5k-pilot-20261014-v3-2a1532a4ff83
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH="$root/src:$root/third_party/JaxMARL:$root/third_party/brasier/src"
export PYTHONDONTWRITEBYTECODE=1
cd "$root"
if ! grep -m 1 '^flags' /proc/cpuinfo | grep -qw avx; then
  echo 'This compute node does not expose AVX, required by the pinned jaxlib wheel.' >&2
  exit 1
fi
node_file=none
if [[ "$pilot_node" != none ]]; then node_file="$root/$pilot_node"; fi
"$envroot/CORA/.venv/bin/python" scripts/check_prospective_node.py "$control/node.json" "$node_file"
extra=()
if [[ "$pilot_manifest" != none ]]; then extra=(--pilot-manifest "$root/$pilot_manifest"); fi
if [[ "$shard_index" != none ]]; then extra+=(--shard-index "$shard_index" --shard-count "$shard_count"); fi
exec "$envroot/CORA/.venv/bin/python" -u scripts/run_prospective_campaign.py \
  --config "$root/$config" --output "$output" "${extra[@]}"
