# Run modes and folders, shared by all scripts.
#
#   (no flag)  full run: results go to results/ (open data) and results_private/ (bank data)
#   --quick    short run on the real data, only to see that everything works on this computer
#   --smoke    tiny run on an invented table, only to catch crashes before a long run
#
# Quick and smoke runs write to their own folders (results_quick/, results_smoke/),
# so they can never overwrite the results of a full run.

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARGS = sys.argv[1:]
MODE = "smoke" if "--smoke" in ARGS else "quick" if "--quick" in ARGS else "full"

if MODE == "full":
    PUBLIC, PRIVATE = ROOT / "results", ROOT / "results_private" / "historical_v2"
else:
    PUBLIC, PRIVATE = ROOT / f"results_{MODE}" / "public", ROOT / f"results_{MODE}" / "private" / "historical_v2"
LOGS = ROOT / "logs" / MODE


def option(name, default=None):
    """Value written after a command-line option, e.g. option("--jobs") for "--jobs 4"."""
    if name in ARGS and ARGS.index(name) + 1 < len(ARGS):
        return ARGS[ARGS.index(name) + 1]
    return default


def pick(full, quick, smoke):
    """Choose a parameter value by run mode."""
    return {"full": full, "quick": quick, "smoke": smoke}[MODE]


# number of processor cores used in parallel; all of them unless --jobs N is given
N_JOBS = int(option("--jobs", os.cpu_count() or 1))
