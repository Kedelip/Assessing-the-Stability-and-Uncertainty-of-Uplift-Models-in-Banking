# Part 2: the simulation on the bank data (or on an invented table with --smoke).
# Run:  python scripts/run_bank_sim.py --part A        (parts: A, B, C, N; see src/design.py)
#       add --quick or --smoke for a short run, --jobs N to limit the number of cores.
#       python scripts/run_bank_sim.py --estimate      measure one repetition and print how long
#                                                      every part is expected to take
#
# The work is cut into small pieces (a few repetitions of one configuration). Every piece is
# saved to its own file as soon as it is ready, so a run that was stopped or crashed continues
# from where it stopped: pieces that are already on disk are not computed again.
# The files hold metrics of simulated campaigns only, never rows with customers.

import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import design                                                     # noqa: E402
from src.bank import find_client_month, load_client_month, make_fake_client_month, prepare  # noqa: E402
from src.runconfig import ARGS, MODE, N_JOBS, PRIVATE, option                # noqa: E402
from src.simulation import one_repetition, pool_arrays, run_chunk, run_nb_chunk   # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)


def estimate(cm):
    """Time one repetition of a main configuration and scale it to every part of the plan."""
    cfg = design.make("segment")
    pools = pool_arrays(prepare(cm, cfg["date"]), cfg)
    one_repetition(pools, dict(cfg, n_retrain=0, test_sizes=cfg["test_sizes"][:1]), rep=0)   # warm-up
    t0 = time.time()
    one_repetition(pools, cfg, rep=1)
    one_rep = time.time() - t0
    rounds_per_rep = 1 + cfg["n_retrain"]
    print(f"One repetition ({rounds_per_rep} training rounds, test sizes {cfg['test_sizes']}): {one_rep:.1f} s on one core")
    print(f"Expected time of a {MODE} run on {N_JOBS} cores (rough, +-30%):")
    total = 0.0
    for part in design.PARTS:
        hours = design.cost(part) / rounds_per_rep * one_rep / N_JOBS / 3600
        total += hours
        print(f"  part {part}: {len(design.configs(part)):>3} configurations, about {hours:5.1f} h")
    print(f"  all parts: about {total:.1f} h. Parts can be run one by one: "
          f"python scripts/run_all.py --only sim_A,summarize,figures,reports")


def main():
    if "--estimate" in ARGS:
        estimate(make_fake_client_month() if MODE == "smoke" else load_client_month(find_client_month()))
        return
    part = option("--part", "A")
    sim = PRIVATE / "sim"
    t0 = time.time()

    cm = make_fake_client_month() if MODE == "smoke" else load_client_month(find_client_month())
    # Refuse to mix checkpoints from different panel builds or the old global cap.
    if MODE != "smoke":
        sim.mkdir(parents=True, exist_ok=True)
        fingerprint = {}
        for date, path in sorted(cm.items()):
            with path.open("rb") as stream:
                fingerprint[date] = hashlib.file_digest(stream, "sha256").hexdigest()
        marker = sim/"panel_fingerprints.json"
        if marker.exists():
            if json.loads(marker.read_text()) != fingerprint:
                raise ValueError("Panel inputs changed. Use a fresh simulation directory.")
        elif any(sim.glob("*/reps_*.npz")):
            raise ValueError("Unversioned checkpoints. Use a fresh simulation directory.")
        else:
            marker.write_text(json.dumps(fingerprint, indent=2))
    data = {}                                           # prepared customers, one entry per campaign date
    tasks = []
    for cfg in design.configs(part):
        if cfg["date"] not in data:
            data[cfg["date"]] = prepare(cm, cfg["date"])
        folder = sim / ("nb_" + cfg["id"] if part == "N" else cfg["id"])
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "config.json").write_text(json.dumps(cfg, indent=2))
        for start in range(0, cfg["n_reps"], design.CHUNK):
            path = folder / f"reps_{start:05d}.npz"
            if not path.exists():                       # already computed pieces are skipped
                reps = range(start, min(start + design.CHUNK, cfg["n_reps"]))
                function = run_nb_chunk if part == "N" else run_chunk
                tasks.append(delayed(function)(data[cfg["date"]], cfg, reps, path))
    del cm

    print(f"Part {part} ({MODE}): {len(tasks)} pieces to compute, {N_JOBS} cores", flush=True)
    done = 0
    for _ in Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(tasks):
        done += 1
        if done % max(1, len(tasks) // 20) == 0 or done == len(tasks):
            spent = time.time() - t0
            left = spent / done * (len(tasks) - done)
            print(f"  {done}/{len(tasks)} pieces | {spent / 60:.1f} min spent | "
                  f"about {left / 60:.1f} min left", flush=True)

    # how long the work took: used by run_all.py to estimate the time of a full run
    info = {"part": part, "mode": MODE, "pieces": len(tasks), "seconds": round(time.time() - t0, 1),
            "jobs": N_JOBS, "cost": design.cost(part) if tasks else 0.0}
    (sim / f"timing_{part}.json").write_text(json.dumps(info, indent=2))
    print(f"Part {part} finished in {info['seconds'] / 60:.1f} min")


if __name__ == "__main__":          # required for parallel runs on Windows
    main()
