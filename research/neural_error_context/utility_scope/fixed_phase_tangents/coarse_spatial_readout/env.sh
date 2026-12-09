coarse_readout_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$coarse_readout_dir/../../material_innovation/vorticity_balance/forecast/env.sh" || return 1
source "$coarse_readout_dir/../rank_six_state/env.sh" || return 1

_coarse_deduplicate_pythonpath() {
    local entry out=""
    local -a entries
    local -A seen
    IFS=: read -r -a entries <<< "$PYTHONPATH"
    for entry in "${entries[@]}"; do
        if [[ -n "$entry" && ! -v 'seen[$entry]' ]]; then
            seen["$entry"]=1
            out+="${out:+:}$entry"
        fi
    done
    export PYTHONPATH="$out"
}
_coarse_deduplicate_pythonpath
unset -f _coarse_deduplicate_pythonpath
