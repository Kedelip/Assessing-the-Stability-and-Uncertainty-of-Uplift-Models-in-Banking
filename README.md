# Assessing the Stability and Uncertainty of Uplift Models in Banking

Scientific internship research project at ITMO University, Master's programme in Big Data and Machine Learning, 2026/27.

**Author:** Alexandr Turkia  
**Supervisor:** V. N. Leonenko

## 1. Research objective

Uplift models estimate how a treatment, such as an email, a telephone call or a promotional offer, changes customer behaviour.

The performance of these models is commonly evaluated using the Qini coefficient and uplift at a specified contact budget. However, estimated performance depends on the customers selected for training and evaluation. Consequently, the ranking of competing models may change across samples.

This research investigates three questions:

1. How stable are comparisons between uplift models across different training and evaluation samples?
2. Does the model with the highest overall ranking performance also achieve the highest uplift under a limited contact budget?
3. How does model retraining contribute to uncertainty in performance estimates?

The model comparisons use the randomized Hillstrom retail email trial. Historical bank transactions support a separate simulation design with hypothetical offers.

## 2. Data

### Hillstrom email experiment

The Hillstrom dataset contains 64,000 customers randomly assigned to three groups:

- Women's merchandise email
- Men's merchandise email
- No email

The outcome is whether a customer visited the website within two weeks.

The primary comparison uses 42,693 customers from the women's email and control groups. Additional experiments examine the men's email and the combined email groups.

The dataset is publicly available and can be downloaded using the provided script.

### Banking transactions

The banking experiment uses historical transaction records to construct customer features. Treatment assignment and treatment effects are simulated, allowing the underlying individual treatment effects to be known.

Customer features describe spending, transaction frequency and purchasing activity across spending categories during the preceding 12 months.

The outcome indicates whether a customer purchases from a previously unused spending category during the following month.

Four campaign dates are considered:

- 1 April 2019
- 1 July 2019
- 1 October 2019
- 1 October 2021

Spending thresholds are calculated separately for each historical period using transactions available before the corresponding campaign date.

The banking dataset is confidential. Raw transactions, customer-level features and private simulation outputs are excluded from this repository.

## 3. Methods

The primary experiment compares 11 targeting rules.

| Method | Description |
|---|---|
| Random | Random customer ranking |
| Response-LR | Logistic regression predicting response across both treatment groups |
| Response-treated | Logistic regression trained exclusively on treated customers |
| T-LR | Two separate logistic regression models for treated and control customers |
| CT-LR | Class transformation with logistic regression |
| S-GB | Gradient boosting with treatment assignment as an additional feature |
| S-GB-reg | Regularized single-model gradient boosting |
| T-GB | Separate gradient boosting models for treated and control customers |
| T-GB-reg | Regularized two-model gradient boosting |
| URF | Uplift random forest |
| URF-reg | Regularized uplift random forest |

The implementations use scikit-learn, scikit-uplift and CausalML.

## 4. Experimental design

### Model evaluation

The primary experiment uses repeated stratified five-fold cross-validation with ten repetitions, producing 50 matched evaluation splits.

All competing methods are evaluated on identical partitions within each comparison. Categorical encoding and scaling use training observations only.

For a fixed budget, customers are ranked by decreasing score. Ties retain their input order. The selected count is the contact fraction times the sample size, rounded down to stay within the budget. The holdout, cross-validation, bootstrap resamples and simulated population use the same rule. At 30% of 12,808 customers this gives 3,842 contacts. The continuous Qini curves in Figure 1 interpolate between ranking positions.

The evaluation metrics include:

- Normalized Qini coefficient
- Normalized area under the uplift curve (AUUC)
- Uplift at the top 10%, 20% and 30% of customers
- Standard deviation of performance across splits
- Paired differences between competing methods

### Stability and uncertainty

The analysis examines:

- Variation in performance across training and evaluation samples
- Bootstrap confidence intervals
- Dependence between repeated cross-validation splits
- Nadeau-Bengio corrected confidence intervals
- Sensitivity to model regularization
- Sensitivity to the choice of response baseline
- Repeated customer profiles across folds
- Nested model selection
- Treatment permutation tests

### Semi-synthetic banking experiment

The banking simulation considers four treatment-effect scenarios:

| Scenario | Description |
|---|---|
| Even | Constant probability of an additional purchase among baseline non-buyers |
| Growing | Treatment response increases with the baseline probability ranking |
| Segment | Treatment response is concentrated within a selected customer segment |
| Adverse | Treatment may generate additional purchases or prevent purchases among selected customers |

The simulation distinguishes uncertainty for a fixed fitted model from uncertainty after retraining. Adding variation across refits widens the test interval. Coverage for either target remains unverified.

## 5. Main results

### Women's email experiment

The following results are averages across 50 evaluation splits. Uplift values are expressed in percentage points.

| Method | Mean Qini | Uplift @ 30% |
|---|---:|---:|
| Random | 0.0025 | 4.79 |
| Response-LR | 0.0170 | 5.63 |
| Response-treated | 0.0366 | 6.96 |
| T-LR | **0.0633** | 7.32 |
| CT-LR | 0.0612 | 7.75 |
| S-GB | 0.0575 | 6.83 |
| S-GB-reg | 0.0606 | 6.95 |
| T-GB | 0.0552 | 7.08 |
| T-GB-reg | 0.0566 | 6.80 |
| URF | 0.0583 | 7.66 |
| URF-reg | 0.0620 | **7.78** |

T-LR achieved the highest mean normalized Qini coefficient, while the regularized uplift random forest achieved the highest mean uplift at the 30% contact budget.

Across all 11 rules, T-LR ranked first on normalized Qini in 9 of 50 splits. URF-reg ranked first on uplift at 30% in 9 of 50. The splits share customers, so these frequencies describe this experiment. They do not estimate the probability of winning a future campaign.

Using unrounded split scores, URF-reg led CT-LR by 0.024 percentage points at 30%. The corrected interval below allows either rule to perform better.

### Effect of the response baseline

The estimated advantage of CT-LR depends on the response model used for comparison. Differences and corrected intervals use unrounded paired scores.

| Comparison at 30% | Mean difference (pp) | Corrected 95% confidence interval (pp) |
|---|---:|---:|
| CT-LR vs. Random | +2.96 | [1.22, 4.71] |
| CT-LR vs. Response-LR | +2.13 | [0.75, 3.51] |
| CT-LR vs. Response-treated | +0.79 | [-0.50, 2.08] |
| CT-LR vs. T-LR | +0.43 | [-0.61, 1.48] |
| CT-LR vs. URF-reg | -0.02 | [-1.21, 1.16] |

Training the response model exclusively on treated customers reduced the estimated advantage of CT-LR from 2.13 to 0.79 percentage points. The corrected confidence interval for the latter comparison includes zero.

### Additional findings

- Regularization reduced the difference between training and evaluation performance for all three tree-based model families.
- Model rankings depended on the email campaign and contact budget.
- In the men's email experiment, the treated-only response model achieved higher mean uplift at 30% than CT-LR.
- Accounting for dependence between evaluation splits widened confidence intervals.
- The model with the highest overall Qini coefficient did not necessarily provide the highest uplift at a fixed contact budget.

### Result files

| File | Contents |
|---|---|
| [summary.csv](results/revision/summary.csv) | Performance metrics for the extended model comparison |
| [paired.csv](results/revision/paired.csv) | Paired differences and corrected confidence intervals |
| [ranks.csv](results/revision/ranks.csv) | Ranks and first-place counts across all rules in each setting (11 for the primary comparison) |
| [nested_outer.csv](results/revision/nested_outer.csv) | Outer-fold performance after nested model selection |
| [null_summary.csv](results/revision/null_summary.csv) | Treatment permutation results |
| [max_abs_original_change.csv](results/revision/max_abs_original_change.csv) | Matched differences between the two archived score tables at commit `cb946b4` |
| [SUMMARY.md](results/SUMMARY.md) | Seven-method benchmark, diagnostics, uncertainty estimates and banking experiment definitions |
| [Figures](results/figures/) | Graphical results from the seven-method benchmark |

## 6. Installation

The project uses Python 3.12.

Clone the repository:

```bash
git clone https://github.com/Kedelip/Assessing-the-Stability-and-Uncertainty-of-Uplift-Models-in-Banking.git
cd Assessing-the-Stability-and-Uncertainty-of-Uplift-Models-in-Banking
```

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/check_env.py
```

### Linux and macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/check_env.py
```

A successful environment check ends with:

```text
RESULT: everything works
```

Messages concerning the optional `duecredit` dependency and the unavailable `sklift.viz` module are expected.

The complete dependency snapshot is available in [requirements-lock.txt](requirements-lock.txt).

## 7. Reproducing the public experiments

Run the following commands from the repository root with the virtual environment activated.

### Step 1. Download the Hillstrom dataset

```bash
python scripts/download_hillstrom.py
```

The dataset is saved to `data/hillstrom.csv`.

### Step 2. Reproduce the seven-method benchmark

```bash
python scripts/run_all.py --only hillstrom,robustness,diagnostics,intervals,figures,summary --redo --jobs 4
```

This command produces the benchmark performance tables, robustness checks, confidence intervals, diagnostic statistics and figures.

The outputs are stored in:

- `results/hillstrom/`
- `results/figures/`
- `results/SUMMARY.md`

### Step 3. Reproduce the extended 11-method comparison

```bash
python scripts/revalidate.py --jobs 4
python scripts/summarize_revision.py
```

These scripts reproduce the extended comparison, including the treated-only response baseline, regularized models, repeated-profile experiments, nested model selection and treatment permutation tests.

The outputs are stored in `results/revision/`.

Select `setting=womens` in `summary.csv`, `paired.csv` and `ranks.csv` for the eleven-rule results. In `ranks.csv`, `first_count` includes shared first places and `top_share` divides that count by the number of splits. Each ranking uses every rule evaluated in that setting. The seven-rule benchmark has its own tables and figures.

### Archived preprocessing comparison

Section 4.4 of the report compares the two score tables saved in [commit cb946b4](https://github.com/Kedelip/Assessing-the-Stability-and-Uncertainty-of-Uplift-Models-in-Banking/tree/cb946b4282d953c5de17e9ec7a22d9fde2aac05f/results). The comparison matches the seven original rules by method, repetition and fold. Both current runners fit the encoder within each training fold.

A standard run preserves `max_abs_original_change.csv`. To reproduce that historical table, extract the archived commit separately. Point the optional argument at its `results` directory, which must contain `hillstrom/cv_metrics.csv` and `revision/womens.csv`.

```bash
python scripts/summarize_revision.py --archive "../archived-cb946b4/results"
```

The archived tables predate the current tie rule. Their differences describe those two runs and cannot isolate the effect of encoding alone.

### Short experimental run

A reduced experiment can be executed using:

```bash
python scripts/revalidate.py --quick --jobs 4
python scripts/summarize_revision.py --quick
```

Short-run results are written to `results_quick/revision/` and do not overwrite the full experimental results.

### Tests

The tests cover contact counts, ties, weighted resampling, ranking frequencies, paired differences and the timing of the bank features. They use synthetic inputs.

```bash
python scripts/test_all.py
```

## 8. Reproducing the banking experiment

Access to the confidential transaction dataset is required.

Prepare the historical customer panels:

```bash
python scripts/prepare_data.py --transactions "PATH_TO_PRIVATE_CSV"
```

The default output directory is `results_private/panels/`.

Run a reduced banking experiment:

```bash
python scripts/run_all.py --only prepare,sim_A,sim_N,sim_B,sim_C,summarize --quick --jobs 4
```

Run the full simulation:

```bash
python scripts/run_all.py --only prepare,sim_A,sim_N,sim_B,sim_C,summarize --jobs 4
```

To use historical panels stored elsewhere, specify their directory using `--data`.

Full simulation outputs remain private. Confidence interval coverage under the date-specific preprocessing procedure has not yet been established.

## 9. Repository structure

| Directory or file | Purpose |
|---|---|
| `data/` | Local storage for downloaded public data |
| `scripts/` | Executable experiment and data preparation scripts |
| `src/` | Model implementations, evaluation metrics and simulation functions |
| `tests/` | Automated tests |
| `notebooks/` | Directory reserved for exploratory notebooks |
| `results/hillstrom/` | Seven-method benchmark results |
| `results/revision/` | Extended model comparisons and statistical analyses |
| `results/figures/` | Figures in PNG and PDF formats |
| `results/SUMMARY.md` | Benchmark results and simulation definitions |
| `requirements.txt` | Required Python packages |
| `requirements-lock.txt` | Dependency versions used in the experimental environment |

Private data, simulation outputs, temporary files and execution logs are excluded through `.gitignore`.

## 10. Limitations

- The public experiment uses a single randomized retail dataset. Its findings may differ across industries and campaign types.
- Website visits provide no direct estimate of the financial return of a banking campaign.
- Repeated cross-validation splits share observations. The corrected confidence intervals provide an approximate adjustment for this dependence.
- The evaluation of multiple targeting rules introduces uncertainty associated with model selection.
- Identical customer profiles do not necessarily represent the same individual.
- The banking experiment uses simulated treatment effects. Its results cannot establish the effectiveness of an actual banking campaign.
- Independent randomized banking experiments would be required to confirm the practical effectiveness of the targeting rules.

## 11. References

1. Devriendt, F., Moldovan, D., & Verbeke, W. (2018). A literature survey and experimental evaluation of the state-of-the-art in uplift modeling. *Big Data, 6*(1), 13–41. https://doi.org/10.1089/big.2017.0104

2. Hillstrom, K. (2008). The MineThatData E-Mail Analytics and Data Mining Challenge. MineThatData.

3. Yadlowsky, S., Fleming, S., Shah, N., Brunskill, E., & Wager, S. (2025). Evaluating treatment prioritization rules via rank-weighted average treatment effects. *Journal of the American Statistical Association, 120*(549), 38–51. https://doi.org/10.1080/01621459.2024.2393466

4. Bokelmann, B., & Lessmann, S. (2024). Improving uplift model evaluation on randomized controlled trial data. *European Journal of Operational Research, 313*(2), 691–707. https://doi.org/10.1016/j.ejor.2023.09.018

5. Liu, Y., & Yuan, C. (2025). We Have It Covered: A Resampling-based Method for Uplift Model Comparison. https://arxiv.org/abs/2509.04315

6. Guleva, V. Yu., Kovatsev, A. N., Surikov, A. G., Chunaev, P. V., Gornova, G. V., & Boukhanovskiy, A. V. (2023). Value-based modeling of economic decision making in conditions of unsteady environment. *Scientific and Technical Journal of Information Technologies, Mechanics and Optics, 23*(1), 121–135. https://doi.org/10.17586/2226-1494-2023-23-1-121-135

7. Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning, 52*, 239–281. https://doi.org/10.1023/A:1024068626366