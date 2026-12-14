#!/usr/bin/env bash
set -uo pipefail
root=$1
protocol=$2
shard=$3
out=$4
python=/home/jsoule/cora-grid5000/releases/g5k-pilot-20261014-v3-2a1532a4ff83/CORA/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1
export XLA_FLAGS='--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'
export PYTHONPATH="$root/src:$root/third_party/JaxMARL:$root/third_party/brasier/src"
mkdir -p "$out/control" "$out/units"
cd "$root" || exit 1
hostname > "$out/control/hostname.txt"
"$python" -c 'import json,platform,sys,jax,numpy,scipy,os; print(json.dumps({"python":sys.version,"platform":platform.platform(),"jax":jax.__version__,"numpy":numpy.__version__,"scipy":scipy.__version__,"cpus":sorted(os.sched_getaffinity(0))},indent=2))' > "$out/control/runtime.json" || exit 1
mapfile -t cpus < <("$python" -c 'import os;print(*sorted(os.sched_getaffinity(0)),sep="\n")')
if (( ${#cpus[@]} < 8 )); then echo 'Fewer than 8 available cores' >&2; exit 1; fi
pids=(); i=0
while read -r context seed; do
  if [[ ! "$context" =~ ^(forecast_day|open_season)$ || ! "$seed" =~ ^[0-9]+$ || $i -ge 8 ]]; then echo 'Invalid shard' >&2; exit 1; fi
  /usr/bin/time -v -o "$out/control/$seed.time" taskset -c "${cpus[$i]}" "$python" -u scripts/run_brasier_external_cohort.py --protocol "$protocol" --context "$context" --seed "$seed" --output "$out/units/$seed" > "$out/control/$seed.stdout" 2> "$out/control/$seed.stderr" &
  pids+=("$!"); i=$((i+1))
done < "$shard"
if (( i != 8 )); then echo 'Expected 8 units' >&2; exit 1; fi
failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
if (( failed )); then echo 'One or more workers failed; partial outputs retained' >&2; exit 1; fi
printf 'complete\n' > "$out/control/complete"
