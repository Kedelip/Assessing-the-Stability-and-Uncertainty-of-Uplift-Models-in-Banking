# Runs the whole project in the right order, one stage after another.
#
#   python scripts/run_all.py --smoke      tiny run on an invented table, 1-2 minutes: catches crashes
#   python scripts/run_all.py --quick      short run on the real data, 5-10 minutes
#   python scripts/run_all.py              full run (hours; see --estimate)
#   python scripts/run_all.py --estimate   only measure one repetition and print the expected time
#
# Useful options:
#   --only sim_A,summarize   run only these stages        --skip sim_B,sim_C   leave these out
#   --jobs 4                 use 4 processor cores (default: all)
#   --data <path>            directory of date-specific panels
#   --redo                   recompute the Hillstrom stages even if their tables already exist
#
# A stopped or crashed run is simply started again with the same command: Hillstrom stages whose
# tables exist are skipped, and the simulation continues from the pieces that are already on disk.
# Everything printed by the stages goes to logs/<mode>/run_all.log, failures also to
# logs/<mode>/errors.log. The last stage collects all summary tables into one text file,
# ALL_REPORTS.txt (aggregates only, no rows with customers).

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.runconfig import ARGS, LOGS, MODE, N_JOBS, PRIVATE, PUBLIC, option   # noqa: E402

# name, script, extra arguments, file that shows the stage is already done (download and Hillstrom stages only).
# --redo recomputes the Hillstrom stages; the data file is downloaded only when it is missing.
STAGES = [
    ("download",    "download_hillstrom.py",        [], ROOT / "data" / "hillstrom.csv"),
    ("hillstrom",   "run_hillstrom.py",             [], PUBLIC / "hillstrom" / "run_info.json"),
    ("robustness",  "run_hillstrom_robustness.py",  [], PUBLIC / "hillstrom" / "robustness_run_info.json"),
    ("diagnostics", "run_hillstrom_diagnostics.py", [], PUBLIC / "hillstrom" / "diagnostics_trend.csv"),
    ("intervals",   "run_hillstrom_intervals.py",   [], PUBLIC / "hillstrom" / "intervals.csv"),
    ("prepare",     "run_bank_prepare.py",          [], None),
    ("sim_A",       "run_bank_sim.py",              ["--part", "A"], None),
    ("sim_N",       "run_bank_sim.py",              ["--part", "N"], None),
    ("sim_B",       "run_bank_sim.py",              ["--part", "B"], None),
    ("sim_C",       "run_bank_sim.py",              ["--part", "C"], None),
    ("summarize",   "summarize_bank.py",            [], None),
    ("figures",     "make_figures.py",              [], None),
    ("summary",     "make_summary.py",              [], None),
    ("reports",     "collect_reports.py",           [], None),
]
NEEDS_DATA = {"prepare", "sim_A", "sim_N", "sim_B", "sim_C"}      # stages that read the bank table


def names(option_name):
    value = option(option_name)
    return set(value.split(",")) if value else set()


def run_stage(name, script, extra, log):
    """Run one stage as a separate program; copy its output to the screen and to the log."""
    command = [sys.executable, str(ROOT / "scripts" / script), *extra]
    command += [flag for flag in ["--smoke", "--quick"] if flag in ARGS]
    for key in ["--jobs", "--data"]:
        if option(key):
            command += [key, option(key)]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    log.write(f"\n===== {name}: {' '.join(command[1:])} =====\n")
    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace")
    tail = []
    for line in process.stdout:
        if "duecredit" in line:                       # harmless message of causalml
            continue
        print("   " + line, end="", flush=True)
        log.write(line)
        log.flush()
        tail = (tail + [line])[-60:]
    return process.wait(), "".join(tail)


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    only, skip = names("--only"), names("--skip")
    unknown = (only | skip) - {s[0] for s in STAGES}
    if unknown:
        sys.exit(f"Unknown stage(s): {', '.join(sorted(unknown))}. Stages: {', '.join(s[0] for s in STAGES)}")

    if "--estimate" in ARGS:                          # only measure and print the expected time
        with open(LOGS / "run_all.log", "a", encoding="utf-8") as log:
            code, _ = run_stage("estimate", "run_bank_sim.py", ["--estimate"], log)
        sys.exit(code)

    status, data_failed, t_start = [], False, time.time()
    print(f"Mode: {MODE} | cores: {N_JOBS} | results: {PUBLIC.relative_to(ROOT)}, {PRIVATE.relative_to(ROOT)} "
          f"| log: {(LOGS / 'run_all.log').relative_to(ROOT)}")
    with open(LOGS / "run_all.log", "a", encoding="utf-8") as log, \
         open(LOGS / "errors.log", "a", encoding="utf-8") as errors:
        log.write(f"\n\n########## run_all {time.strftime('%Y-%m-%d %H:%M:%S')} mode={MODE} args={ARGS} ##########\n")
        for name, script, extra, marker in STAGES:
            if (only and name not in only) or name in skip:
                state, seconds = "not requested", 0.0
            elif marker is not None and marker.exists() and ("--redo" not in ARGS or name == "download"):
                state, seconds = "skipped (tables exist)", 0.0
            elif data_failed and name in NEEDS_DATA:
                state, seconds = "skipped (prepare failed)", 0.0
            else:
                print(f"\n[{time.strftime('%H:%M:%S')}] stage {name} ...", flush=True)
                t0 = time.time()
                try:
                    code, tail = run_stage(name, script, extra, log)
                except KeyboardInterrupt:
                    print("\nStopped by the user. Start the same command again to continue.")
                    raise
                seconds = time.time() - t0
                state = "ok" if code == 0 else f"FAILED (code {code})"
                if code != 0:
                    data_failed = data_failed or name == "prepare"
                    errors.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} mode={MODE} stage={name} "
                                 f"code={code} =====\n{tail}")
                    errors.flush()
                    print(f"   !!! stage {name} failed; the last lines are in {(LOGS / 'errors.log').relative_to(ROOT)}")
            status.append({"stage": name, "state": state, "minutes": round(seconds / 60, 2)})
            # the report stage reads this file, so it is updated after every stage
            (LOGS / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")

    print(f"\nFinished in {(time.time() - t_start) / 60:.1f} min")
    for row in status:
        print(f"  {row['stage']:<12} {row['state']:<28} {row['minutes']:>7.2f} min")
    report = PRIVATE / "reports" / "ALL_REPORTS.txt"
    if report.exists():
        print(f"\nPrivate report: {report}")
    failed = [row["stage"] for row in status if row["state"].startswith("FAILED")]
    if failed:
        print(f"Failed stages: {', '.join(failed)}. Send also: {LOGS / 'errors.log'}")
        sys.exit(1)


if __name__ == "__main__":
    main()
