# Builds all figures of the project from the saved result tables.
# Run from the repository root:  python scripts/make_figures.py   (add --quick or --smoke to draw a short run)
#
# Every figure is saved twice: PNG at 300 dpi with a large font (for slides)
# and PDF (for the paper). Figures based on open data go to results/figures/,
# figures based on the bank data go to results_private/figures/ (this folder is not in git).
# If a table needed for a figure does not exist yet, the figure is skipped.

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                 # draw straight to a file, do not open a window
import matplotlib.pyplot as plt       # noqa: E402
import pandas as pd                   # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import plots                 # noqa: E402
from src.runconfig import MODE, PRIVATE, PUBLIC   # noqa: E402
# PUBLIC: tables and figures based on open data; PRIVATE: everything computed from the bank data

# List of figures: file name, function from src/plots.py, required tables.
# A new figure is added here with one line, plus its description in results/figures/README.md.
FIGURES = [
    dict(name="fig1_qini_curves", func=plots.fig_qini_curves,
         tables=["hillstrom/qini_curves.csv"], private=False),
    dict(name="fig2_cv_spread", func=plots.fig_cv_spread,
         tables=["hillstrom/cv_metrics.csv"], private=False),
    dict(name="fig3_spread_sources", func=plots.fig_spread_sources,
         tables=["hillstrom/spread_sources.csv"], private=False),
    dict(name="figS1_cv_spread_mens", func=plots.fig_cv_spread_mens,
         tables=["hillstrom/robustness_cv_metrics.csv"], private=False),
    dict(name="figS2_subgroup_effects", func=plots.fig_subgroup_effects,
         tables=["hillstrom/diagnostics_subgroups.csv", "hillstrom/diagnostics_effect.csv"], private=False),
    dict(name="fig5_pair_intervals", func=plots.fig_pair_intervals,
         tables=["hillstrom/intervals_pairs.csv"], private=False),
    # part 2, bank data
    dict(name="fig4_interval_width", func=plots.fig_interval_width,
         tables=["reports/bank_coverage.csv"], private=True),
    dict(name="fig7_coverage", func=plots.fig_coverage,
         tables=["reports/bank_coverage.csv"], private=True),
    dict(name="fig8_true_effect_by_score", func=plots.fig_deciles,
         tables=["reports/bank_deciles.csv"], private=True),
    dict(name="fig9_decisions", func=plots.fig_decisions,
         tables=["reports/bank_pairs.csv"], private=True),
    dict(name="figS3_true_quality", func=plots.fig_true_quality,
         tables=["reports/bank_truth.csv"], private=True),
    dict(name="figS4_coverage_by_date", func=plots.fig_coverage_by_date,
         tables=["reports/bank_coverage.csv"], private=True),
    dict(name="figS5_decisions_uplift_pair", func=plots.fig_decisions_uplift_pair,
         tables=["reports/bank_pairs.csv"], private=True),
]

failed = []
for spec in FIGURES:
    base = PRIVATE if spec["private"] else PUBLIC
    paths = [base / name for name in spec["tables"]]
    missing = [p for p in paths if not p.exists() or p.stat().st_size < 10]     # absent or empty table
    if missing:
        print(f"[skipped] {spec['name']}: table {missing[0].relative_to(ROOT)} not found")
        continue

    out_dir = base / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        tables = [pd.read_csv(p) for p in paths]
        for mode, settings in plots.MODES.items():
            with plt.rc_context(plots.style(mode)):
                fig = spec["func"](*tables)
                fig.savefig(out_dir / f"{spec['name']}.{settings['ext']}")
                plt.close(fig)
        print(f"[done]    {spec['name']}: {out_dir.relative_to(ROOT)}")
    except Exception as error:            # one broken figure must not stop the others
        failed.append(spec["name"])
        print(f"[failed]  {spec['name']}: {type(error).__name__}: {error}")

# Reminder: every figure must have a description
readme = ROOT / "results" / "figures" / "README.md"
text = readme.read_text(encoding="utf-8") if readme.exists() else ""
for spec in FIGURES:
    if MODE == "full" and spec["name"] not in text:
        print(f"[warning] {spec['name']} is not described in results/figures/README.md")
if failed:
    sys.exit("Figures that failed: " + ", ".join(failed))
