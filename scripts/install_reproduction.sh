#!/usr/bin/env bash
# Install CORA and its pinned simulator dependencies.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
python_executable=${CORA_PYTHON:-python3}
venv=${CORA_VENV:-"$root/.venv"}
brasier_dir=${CORA_BRASIER_DIR:-"$root/dependencies/BRASIER"}

"$python_executable" -c 'import sys; assert (3, 11) <= sys.version_info[:2] < (3, 13), "CORA requires Python 3.11 or 3.12; set CORA_PYTHON"'

if [ ! -d "$brasier_dir/src/brasier" ]; then
    printf 'BRASIER source directory not found: %s\n' "$brasier_dir" >&2
    exit 1
fi

# An initialized submodule must already be clean and at its recorded commit.
if [ -e third_party/JaxMARL/.git ]; then
    expected=$(git ls-tree HEAD third_party/JaxMARL | awk '{print $3}')
    actual=$(git -C third_party/JaxMARL rev-parse HEAD)
    if [ "$expected" != "$actual" ] || [ -n "$(git -C third_party/JaxMARL status --porcelain)" ]; then
        printf '%s\n' 'JaxMARL is modified or at a different commit; refusing to change it.' >&2
        exit 1
    fi
else
    git submodule update --init --recursive -- third_party/JaxMARL
fi

if [ ! -e "$venv" ]; then
    "$python_executable" -m venv "$venv"
elif [ ! -x "$venv/bin/python" ]; then
    printf 'Not a Python virtual environment: %s\n' "$venv" >&2
    exit 1
fi
"$venv/bin/python" -c 'import sys; assert sys.prefix != sys.base_prefix and (3, 11) <= sys.version_info[:2] < (3, 13), "The virtual environment must use Python 3.11 or 3.12"'
"$venv/bin/python" -m pip --version >/dev/null 2>&1 || "$venv/bin/python" -m ensurepip --upgrade
"$venv/bin/python" -m pip install -c requirements-lock.txt -e '.[test]' -e ./third_party/JaxMARL -e "$brasier_dir"

# This validates the BRASIER engine and the CORA bridge without running a simulation.
CORA_BRASIER_DIR="$brasier_dir" "$venv/bin/python" -c 'from cora.reconfiguration.physical import load_brasier; load_brasier()'
printf '\nInstallation complete. BRASIER source: %s\n' "$brasier_dir"
printf '%s\n' 'The automated pilot selects this source by default. To use it with scripts that load BRASIER directly, set CORA_BRASIER_DIR to this path.'
