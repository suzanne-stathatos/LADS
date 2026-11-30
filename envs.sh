# Machine-specific locations for the shell launchers. Source this file (the launchers do it themselves),
# after exporting any value you want to override. paths.py reads the same names for Python.
# See paths.py for what each one is.
_lads_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Your own values go in envs.local.sh (next to this file, not tracked by git); it is read first.
[ -f "$_lads_here/envs.local.sh" ] && source "$_lads_here/envs.local.sh"
export LADS_REPO="${LADS_REPO:-$_lads_here}"
export LADS_DATA="${LADS_DATA:-$LADS_REPO/data/lads}"
export CFC26_DATA="${CFC26_DATA:-$LADS_REPO/data/cfc26}"
export LADS_PAPER="${LADS_PAPER:-$LADS_REPO}"
export LADS_WORK="${LADS_WORK:-$LADS_REPO/work}"
export LADS_SCRATCH="${LADS_SCRATCH:-$LADS_REPO/work/scratch}"
export LADS_AUX="${LADS_AUX:-$LADS_REPO/results/aux}"
export LADS_HOME="${LADS_HOME:-$HOME}"
export LADS_CONDA_ENVS="${LADS_CONDA_ENVS:-$HOME/miniconda3/envs}"
export LADS_HPC_USER="${LADS_HPC_USER:-$USER}"
export LADS_HPC_HOST="${LADS_HPC_HOST:-$LADS_HPC_USER@hpc.example.edu}"
export LADS_HPC_ROOT="${LADS_HPC_ROOT:-/path/to/hpc/project/$LADS_HPC_USER}"
export LADS_HPC_HOME="${LADS_HPC_HOME:-/home/$LADS_HPC_USER}"
export LADS_HPC_SCRATCH="${LADS_HPC_SCRATCH:-/path/to/hpc/scratch}"
unset _lads_here
