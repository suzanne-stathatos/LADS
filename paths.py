"""Every machine-specific location used by this repository, in one place.

Each name below is read from an environment variable of the same name; the default is used when the
variable is unset. Set them in your shell, or edit and `source envs.sh`, which exports the same
names for the shell launchers (and therefore for every Python process they start).

    LADS_REPO         this checkout (found automatically)
    LADS_DATA         the LADS dataset root: kymographs/, annotations/, aris_jsons/, mp4/, splits/
    CFC26_DATA        the CFC26 (2018 season) dataset root: frames/, kymographs/, metadata_jsons/, crossings.csv
    LADS_PAPER        where the exporters write figures/tikz/data/ and tables/ (default: this checkout, whose
                      figures/tikz/ holds the paper's TikZ figures; point it at a paper checkout to write there)
    LADS_WORK         working directory for staged test data and YOLO datasets
    LADS_SCRATCH      scratch space for baseline intermediates (CountVid, SAM3, ...)
    LADS_AUX          secondary storage for mirrored run directories
    LADS_CONDA_ENVS   directory holding the conda environments named in the launchers
    LADS_HOME         home directory holding sibling checkouts used by a few baselines
    LADS_HPC_*        the Slurm cluster the launchers submit to: HOST (ssh target), USER, ROOT (project dir),
                      HOME, SCRATCH
"""
import os
from pathlib import Path

_REPO = Path(__file__).resolve().parent


def _env(name: str, default) -> str:
    return os.environ.get(name) or str(default)


LADS_REPO = _env("LADS_REPO", _REPO)
LADS_DATA = _env("LADS_DATA", _REPO / "data" / "lads")
CFC26_DATA = _env("CFC26_DATA", _REPO / "data" / "cfc26")
LADS_PAPER = _env("LADS_PAPER", _REPO)
LADS_WORK = _env("LADS_WORK", _REPO / "work")
LADS_SCRATCH = _env("LADS_SCRATCH", _REPO / "work" / "scratch")
LADS_AUX = _env("LADS_AUX", _REPO / "results" / "aux")
LADS_HOME = _env("LADS_HOME", Path.home())
LADS_CONDA_ENVS = _env("LADS_CONDA_ENVS", Path.home() / "miniconda3" / "envs")
LADS_HPC_USER = _env("LADS_HPC_USER", os.environ.get("USER", "user"))
LADS_HPC_HOST = _env("LADS_HPC_HOST", f"{LADS_HPC_USER}@hpc.example.edu")
LADS_HPC_ROOT = _env("LADS_HPC_ROOT", f"/path/to/hpc/project/{LADS_HPC_USER}")
LADS_HPC_HOME = _env("LADS_HPC_HOME", f"/home/{LADS_HPC_USER}")
LADS_HPC_SCRATCH = _env("LADS_HPC_SCRATCH", "/path/to/hpc/scratch")
