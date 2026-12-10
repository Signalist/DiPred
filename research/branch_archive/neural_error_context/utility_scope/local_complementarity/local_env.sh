local_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$local_root/../native_joint_reliability/joint_env.sh" || return 1
export PYTHONPATH="$local_root:$PYTHONPATH"
