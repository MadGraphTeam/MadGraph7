# source this before the scripts (bash)
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../../tools/tirust_env.sh"
export MAKEFLAGS="SHELL=$(command -v bash)" PYTHONDONTWRITEBYTECODE=1
export BCW=${BCW:-${TMPDIR:-/tmp}/bc_octet_decay}   # scratch: models and MadGraph outputs
export PY=${PY:-python3}
