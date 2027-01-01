source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
exec nice -n 10 $PY "$@"
