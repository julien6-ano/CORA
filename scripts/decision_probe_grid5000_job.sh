#!/usr/bin/env bash
# One OAR allocation processes a pre-frozen shard; individual unit directories
# are append-only and retained on failure. No automatic retry or cleanup.
set -euo pipefail
if [[ $# != 4 ]]; then
  printf '%s\n' 'usage: decision_probe_grid5000_job.sh SNAPSHOT SEAL SHARD OUTPUT' >&2
  exit 2
fi
root=$1
seal=$2
shard=$3
output=$4
envroot=/home/jsoule/cora-grid5000/releases/g5k-pilot-20261014-v3-2a1532a4ff83/CORA/.venv
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/src:$root/third_party/JaxMARL:$root/third_party/brasier/src"
if ! grep -m 1 '^flags' /proc/cpuinfo | grep -qw avx; then
  printf '%s\n' 'Node lacks AVX required by the pinned jaxlib wheel.' >&2
  exit 1
fi
mkdir -p "$output/control" "$output/units"
cd "$root"
hostname > "$output/control/hostname.txt"
"$envroot/bin/python" -c 'import json,platform,sys,jax,numpy,scipy; print(json.dumps({"python":sys.version,"platform":platform.platform(),"jax":jax.__version__,"numpy":numpy.__version__,"scipy":scipy.__version__,"devices":[str(x) for x in jax.devices()]},indent=2))' > "$output/control/runtime.json"
"$envroot/bin/python" -c 'import importlib.metadata,json; print(json.dumps(sorted((d.metadata.get("Name") or "",d.version) for d in importlib.metadata.distributions()),indent=2))' > "$output/control/distributions.json"
while read -r domain seed; do
  [[ "$domain" == jaxnav || "$domain" == brasier ]] || { printf 'Invalid domain %s\n' "$domain" >&2; exit 1; }
  [[ "$seed" =~ ^[0-9]+$ ]] || { printf 'Invalid seed %s\n' "$seed" >&2; exit 1; }
  name="${domain}-${seed}"
  printf 'Starting %s\n' "$name"
  /usr/bin/time -v -o "$output/control/${name}.resources.txt" \
    "$envroot/bin/python" -u scripts/run_decision_probe_campaign.py \
    --seal "$seal" --stage assessment --domain "$domain" --seed "$seed" \
    --output "$output/units/$name" > "$output/control/${name}.stdout" 2> "$output/control/${name}.stderr"
  printf 'Completed %s\n' "$name"
done < "$shard"
printf '%s\n' complete > "$output/control/shard.complete"
