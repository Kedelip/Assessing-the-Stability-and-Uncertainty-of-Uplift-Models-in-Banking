# uplift-stability-bank

Code for the research project "Assessing the Stability and Uncertainty of Uplift Models in Banking" (ITMO University, Master's programme "Big Data and Machine Learning", 2026/27).

Author: Alexandr Turkia. Supervisor: V. N. Leonenko.

## Problem

An uplift model estimates how much a treatment (an e-mail, a call, an offer) changes the behaviour of a customer. Such models are usually compared by the Qini coefficient and uplift@k. These metrics are noisy: the conclusion "model A is better than model B" may depend on which customers ended up in the test set and on which sample the model was trained.

The project checks how far such a comparison can be trusted:

1. The open-data experiment compares baseline methods inspired by Devriendt et al. (2018). The protocol is an adaptation.
2. A semi-synthetic experiment is built on bank transactions: customer features are real, the treatment and its effect are set by us, so the true effect is known.
3. Several ways of building a confidence interval for the metrics are compared, and we check whether they cover the true value.

## Data

- **Hillstrom** (open): an e-mail campaign of an online shop, 64,000 customers, treatment assigned at random (Hillstrom, 2008). Downloaded by a script, see below.
- **Bank transactions** (not public): not included in the repository and cannot be shared. The data format is described in Guleva et al. (2023). Preparation and simulation artifacts stay local. The public files describe the design and contain no bank result tables.

## Installation

Python 3.12 is required.

Windows (PowerShell):

```
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts\check_env.py
```

Linux and macOS:

```
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/check_env.py
```

`check_env.py` must end with the line `RESULT: everything works`. The message about `duecredit` and the note that `sklift.viz` cannot be imported are expected.

## Running

### Hillstrom experiment

Run these commands from the repository root in the activated environment. The first command downloads Hillstrom if needed. The second recomputes all public tables, figures and the summary. Without `--redo`, the runner can reuse the tables included in this repository.

```
python scripts/download_hillstrom.py
python scripts/run_all.py --only hillstrom,robustness,diagnostics,intervals,figures,summary --redo
```

Check `logs/full/status.json` for six `ok` stages. Skips for missing private figures are expected. The full public run uses 50 splits. Small differences in the uplift forest can occur across platforms. The reference run used Python 3.12 on Windows. The full environment snapshot is in `requirements-lock.txt`.

For a short check, `python scripts/run_all.py --smoke` uses the public Hillstrom data and a simulated customer table for the bank stages. It writes to a separate directory.

### Local runs with authorized data

Run locally with authorized data. Each panel uses a spending cap estimated only from earlier transactions. Full coverage under this procedure remains unconfirmed.

```
python scripts/prepare_data.py --transactions "PATH_TO_PRIVATE_CSV"
python scripts/run_all.py --only prepare,sim_A,sim_N,sim_B,sim_C,summarize --quick --jobs 4
python scripts/run_all.py --only prepare,sim_A,sim_N,sim_B,sim_C,summarize --jobs 4
```

`run_all.py` goes through the stages below. Each stage is also a script that can be run on its own, and each accepts `--smoke` and `--quick`. Short runs write to `results_smoke/` and `results_quick/` and never overwrite the results of a full run.

| Stage | Script | What it does | Full run |
|---|---|---|---|
| `hillstrom` | `run_hillstrom.py` | main experiment on Hillstrom (women's e-mail versus no e-mail): randomization check, Qini curves, metrics on 50 splits, two sources of spread | 5-15 min |
| `robustness` | `run_hillstrom_robustness.py` | the same five-fold evaluation for the men's e-mail and without the feature `history_segment` | 5-10 min |
| `diagnostics` | `run_hillstrom_diagnostics.py` | why the two e-mails differ: effect in subgroups, trends | 1 min |
| `intervals` | `run_hillstrom_intervals.py` | three intervals for the own metrics and for differences of two methods; Nadeau-Bengio correction for the five-fold evaluation | 5-10 min |
| `prepare` | `run_bank_prepare.py` | part 2: describes the customers and the scenarios (summary tables only) | 1 min |
| `sim_A`, `sim_N`, `sim_B`, `sim_C` | `run_bank_sim.py --part A` ... | part 2: the simulation, see `src/design.py` for the plan | hours |
| `summarize` | `summarize_bank.py` | part 2: coverage, widths, decisions | 1 min |
| `figures` | `make_figures.py` | all figures (PNG for slides, PDF for the paper) | 1 min |
| `summary` | `make_summary.py` | `results/SUMMARY.md` | seconds |
| `reports` | `collect_reports.py` | one text file with the main slices of all summary tables | seconds |

Useful options of `run_all.py`: `--only sim_A,summarize,figures,reports` (run some stages), `--skip sim_B,sim_C`, `--jobs 4` (number of processor cores, default: all), `--data <path>` (directory of date-specific panels), `--estimate` (measure one repetition and print the expected time of every part), `--redo` (recompute Hillstrom stages whose tables already exist).

A stopped or crashed run is started again with the same command. Hillstrom stages whose tables exist are skipped; the simulation saves small pieces of work as it goes and continues from the pieces that are on disk. Logs are in `logs/<mode>/run_all.log`, failures in `logs/<mode>/errors.log`.

The stages of part 2 need the bank data, so without access to them only `--smoke` (invented table) and the Hillstrom stages can be run. The bank simulations save intermediate files and aggregates in `results_private/`, which Git ignores.

Tests: `python tests/test_checks.py`, `python tests/test_metrics.py`, `python tests/test_semisynth.py`.

Run parameters are saved next to the results (`results/hillstrom/run_info.json`, `config.json` of every simulated configuration).

## Original methods

| Name | What it is |
|---|---|
| `Random` | baseline: customers in random order |
| `Response-LR` | baseline: ordinary response model (logistic regression), ignores the treatment |
| `T-LR` | two models (treated and control), logistic regression |
| `T-GB` | two models, gradient boosting |
| `S-GB` | single model with the treatment flag as a feature, gradient boosting |
| `CT-LR` | class transformation, logistic regression |
| `URF` | uplift random forest (causalml) |

The meta-learners come from scikit-uplift, the uplift forest from causalml. The original seven rules use fixed parameters. The extended comparison includes a treated-only response model, regularized trees and nested selection.

## Structure

| Path | Contents |
|---|---|
| `scripts/` | scripts run from the command line |
| `src/` | reusable functions. Part 1: data loading (`data.py`), methods (`models.py`), five-fold evaluation (`evaluation.py`), randomization check (`checks.py`). Part 2: customers, outcome and baseline model (`bank.py`), campaign generator with a known effect (`semisynth.py`), own metrics (`metrics.py`), intervals (`intervals.py`), plan of the simulation (`design.py`), the simulation (`simulation.py`). Common: run modes (`runconfig.py`), figures (`plots.py`) |
| `tests/` | tests |
| `notebooks/` | reserved for notebooks. Experiments currently run as scripts |
| `results/` | tables with metrics and figures based on open data; all key numbers are in `results/SUMMARY.md`, figure descriptions in `results/figures/README.md` |
| `results_private/` | results based on the bank data, not tracked by git |
| `data/` | data, not tracked by git |

## Original results

In the women’s email comparison, the five uplift methods beat Response-LR on normalized Qini in 245 of 250 paired method-by-split comparisons. In the men’s email comparison they did so in 38 of 250. These counts describe the splits and are dependent because customers recur across splits.

Part 1 (Hillstrom): all tables and key numbers are in `results/SUMMARY.md`, the tables themselves in `results/hillstrom/`, the figures in `results/figures/` with a description of every figure in `results/figures/README.md`.

Part 2: the definitions (outcome, scenarios, intervals, what counts as the truth) are fixed in `results/SUMMARY.md`, section 10. The numbers stay in `results_private/`.

## Limitations

- The bank data are not public, so the second part of the work cannot be reproduced without access to them. The first part (Hillstrom) is fully reproducible.
- The bank data contain no real marketing campaign. The treatment effect in the second part is set artificially; the conclusions concern the properties of metrics and intervals, not the real effectiveness of campaigns.
- The source code of Devriendt et al. (2018) is not publicly available; the experimental protocol is assembled from the description and common practice.
- Nested model selection compares a limited grid. The same trial informed study design and cannot serve as independent external confirmation.
- The spread from training is estimated by retraining a method on bootstrap copies of the training sample and evaluating on one fixed test sample. This estimate also contains test noise. Its contribution to interval coverage needs empirical evaluation.
- In part 2 samples are drawn with replacement from separate training and test pools, so large samples contain repeated customers.
- Both campaigns share the no-email controls. Results depend on the comparison, baseline, budget and evaluation design.

## References

- Devriendt F., Moldovan D., Verbeke W. A literature survey and experimental evaluation of the state-of-the-art in uplift modeling. Big Data, 2018, 6(1), 13-41. doi: 10.1089/big.2017.0104
- Yadlowsky S., Fleming S., Shah N., Brunskill E., Wager S. Evaluating Treatment Prioritization Rules via Rank-Weighted Average Treatment Effects. Journal of the American Statistical Association, 2025, 120(549), 38-51. doi: 10.1080/01621459.2024.2393466
- Liu Y., Yuan C. We Have It Covered: A Resampling-based Method for Uplift Model Comparison. arXiv:2509.04315, 2025.
- Bokelmann B., Lessmann S. Improving uplift model evaluation on randomized controlled trial data. European Journal of Operational Research, 2024, 313(2), 691-707. doi: 10.1016/j.ejor.2023.09.018
- Guleva V.Yu., Kovatsev A.N., Surikov A.G., Chunaev P.V., Gornova G.V., Boukhanovskiy A.V. Value-based modeling of economic decision making in conditions of unsteady environment. Scientific and Technical Journal of Information Technologies, Mechanics and Optics, 2023, vol. 23, no. 1, pp. 121-135 (in Russian). doi: 10.17586/2226-1494-2023-23-1-121-135
- Hillstrom K. The MineThatData E-Mail Analytics and Data Mining Challenge. MineThatData blog, 2008.
