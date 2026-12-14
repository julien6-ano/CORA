#!/usr/bin/env bash
set -uo pipefail
root=$1
out=$2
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
pids=()
for i in {0..7}; do
  if (( i < 4 )); then context=forecast_day; else context=open_season; fi
  seed=$((68751000+i))
  printf 'Starting %s %s on CPU %s\n' "$context" "$seed" "${cpus[$i]}"
  /usr/bin/time -v -o "$out/control/$seed.time" taskset -c "${cpus[$i]}" "$python" -u scripts/run_brasier_precision_prefix_pilot.py --context "$context" --seed "$seed" --output "$out/units/$seed" > "$out/control/$seed.stdout" 2> "$out/control/$seed.stderr" &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
if (( failed )); then echo 'One or more worker failures; partial prefixes retained' >&2; exit 1; fi
printf 'complete\n' > "$out/control/complete"
