# Figures

All figures are built by `python scripts/make_figures.py` from the tables in `results/`. All tables and key numbers are collected in `results/SUMMARY.md`. Each figure is saved as PNG (300 dpi, large font, for slides) and as PDF (for the paper). The style and the method colours are defined once in `src/plots.py`.

The numbers in the conclusions come from runs of `scripts/run_hillstrom.py`, `scripts/run_hillstrom_robustness.py`, `scripts/run_hillstrom_diagnostics.py` and `scripts/run_hillstrom_intervals.py`; the run parameters are stored in `results/hillstrom/run_info.json` and `robustness_run_info.json`. After a new run the numbers must be checked against the tables.

Method names: LR = logistic regression, boosting = gradient boosting. See the table of methods in the main README.

## Available figures

### fig1_qini_curves

- **What it shows.** Qini curves of the methods on one 70/30 split (test set of 12,808 customers): how many incremental visits the campaign brings if only the customers ranked highest by the method receive the e-mail.
- **Main conclusion.** At a targeting rate of 30%, the five uplift methods give an estimated 135-161 incremental visits versus 110 for the response model and 81 for random targeting. The curves of the uplift methods cross each other many times, so one split is not enough to name the best method.

### fig2_cv_spread

- **What it shows.** The Qini coefficient of every method on 50 splits (5-fold cross-validation repeated 10 times). A point is one split. The box is the middle 50% of the splits, the line inside is the median, the whiskers show the full range.
- **Main conclusion.** The mean Qini of the five uplift methods differs by about 0.008 at most (from 0.055 to 0.063), while the spread over the splits is about twice as large for each of them (standard deviation 0.016-0.019). Each of the five methods was the best one on at least 4 splits out of 50. One conclusion is stable within this setting: uplift methods beat the response model (in 245 comparisons out of 250). It does not carry over to the men's e-mail, see figS1.

What else this figure shows:
- Random targeting has a Qini of 0 by definition, but on single splits it gets values from -0.036 to +0.044. This is the noise level of the metric itself.
- The response model got a Qini below zero on 11 splits out of 50.
- Same family, different base learner: T-LR is ahead of T-GB on 38 splits out of 50 (mean difference 0.008). On this dataset the simpler base learner is at least as good.
- Same base learner, different family: S-GB is ahead of T-GB on 27 splits out of 50, which is close to a coin flip.

### fig3_spread_sources

- **What it shows.** Two sources of spread of Qini on one split. Grey: the model is frozen and the composition of the test sample changes (bootstrap of the test set, 1,000 repetitions). Orange: the test set is frozen and the model is trained again on a training sample drawn with replacement (100 repetitions).
- **Main conclusion.** The spread from the test sample is almost the same for all methods, 0.014-0.015. The orange bars are 50-91% of it for the uplift methods (0.008-0.013) and 29% for the response model. The orange bar is an upper bound of the spread from training, not its value, so the figure shows that the spread from training may matter, not how large it is.

How to read the orange bars. All retrained models are evaluated on the same finite test sample. Two models that rank customers differently also get different test noise, and this noise is part of the orange bar. A random order, which has no training at all, would get an orange bar almost as long as its grey one (0.0017 against 0.0018 for the own Qini, `results/SUMMARY.md`, section 9). The response model, whose ranking hardly changes between retrainings, gets a short bar.

What else this figure shows:
- T-GB and CT-LR have the longest orange bars: their rankings change most between retrainings. S-GB, which shares one model between treated and control customers, has a bar about 40% shorter than T-GB with the same base learner.

Caveats for figure 3: one base split; the orange bar mixes the spread from training with test noise (see above); separating them is left for further work; adding the two sources assumes they are independent.

General caveat for figure 2: the spread over the splits is not a confidence interval. The splits reuse the same customers, so they are dependent.

### figS1_cv_spread_mens (supplementary)

- **What it shows.** The same plot as figure 2 for the robustness check in which the men's e-mail is the treatment (42,613 customers, the same 5-fold cross-validation repeated 10 times).
- **Main conclusion.** The ordering of figure 2 is not reproduced. The response model has the highest mean Qini (0.027), the uplift methods are between -0.008 and 0.013, and they beat the response model in only 38 comparisons out of 250. The noise level is the same as in the main setting (standard deviation 0.013-0.018), so rankings can vary across splits.

What else this figure shows:
- The average effect of the men's e-mail is larger than that of the women's e-mail (7.7 versus 4.5 percentage points), but all Qini values are close to zero. The reason is checked in figS2: the effect of the men's e-mail differs little between customers, so there is little to rank on.
- The uplift random forest is below zero on average (-0.008): on this setting it ranks customers slightly worse than random targeting.

### figS2_subgroup_effects (supplementary)

- **What it shows.** The effect of each e-mail on the visit rate in simple subgroups of customers, computed on the training part of the base split (about 29,900 customers per setting). A point is the effect in the subgroup, the bar is its 95% interval, the dashed line is the average effect of the e-mail.
- **Main conclusion.** The two e-mails differ in how unevenly they work. The women's e-mail works mainly on customers who bought women's items before: 7.1 percentage points against 1.4 for the others, a difference of 7.5 standard errors. The men's e-mail works almost equally on everybody: all subgroup effects are between 6.8 and 9.5 percentage points, and the largest difference within one feature is 1.8 standard errors. With an effect this even, uplift methods have almost nothing to rank on, which explains figS1.

What else the diagnostics show (tables in `results/SUMMARY.md`, section 7):
- The effect of the men's e-mail is somewhat larger for customers who are likely to visit anyway: 6.0 percentage points in the fifth of customers with the lowest baseline probability of a visit and 9.1 in the highest fifth (2.5 standard errors), although the growth is not steady: the fourth fifth is at 6.8. The response model ranks customers by exactly this probability, which is why it gets a small positive Qini there. For the women's e-mail there is no such pattern (4.8 and 2.9).
- A direct trend check agrees: the effect of the men's e-mail grows by 1.1 percentage points per standard deviation of last-year spending (2.7 standard errors), while for the women's e-mail no trend with baseline probability or activity goes beyond noise. Section 8 of the summary links the two e-mails to the scenarios of the semi-synthetic experiment.
- For the men's e-mail, the uplift methods produce thousands of different values, a spread of 2-4 percentage points, and they do not copy the response model (rank correlation from -0.06 to 0.48).

Caveats for figure S2: one base split; many subgroups are compared without a correction for multiple comparisons, so this is a description, not a formal test; subgroups overlap (the same customers appear under several features).

The second robustness check (the main setting without the feature `history_segment`) has no figure; its numbers are in `results/SUMMARY.md`, section 6. The conclusions of the main setting do not change.

### fig5_pair_intervals

- **What it shows.** The difference in unnormalized Qini between two methods on the base split (12,808 test customers), with three 95% intervals: bootstrap of the test sample, half-sample bootstrap, and bootstrap plus the spread from training. Both methods are always evaluated on the same resamples and the same retrainings.
- **Main conclusion.** Only the comparison of an uplift method with the response model is clear: T-LR minus Response-LR is 0.0059, and all three intervals exclude zero. The three comparisons between uplift methods (T-LR and T-GB, S-GB and T-GB, URF and T-LR) have differences below 0.001, and every interval includes zero.

What else is visible (numbers in `results/SUMMARY.md`, section 9):
- The half-sample and plain bootstrap give similar standard errors for individual methods.
- For a difference of two uplift methods the estimated spread from training is as large as the spread from the test sample (for example 0.00126 against 0.00105 for T-LR minus T-GB), so the interval that includes it is about 1.5 times wider. As in figure 3, this estimate is an upper bound, and the interval with it is conservative.
- Over the 50 cross-validation splits the naive interval for T-LR minus T-GB excludes zero, while the interval with the Nadeau-Bengio correction includes it: treating dependent splits as independent makes a difference between uplift methods look significant.

Caveats for figure 5: one base split; the interval with the spread from training adds two variances estimated in different ways, and whether it really covers the truth is checked in part 2.

## Figures of part 2 (bank data, not in the repository)

These figures are built by the same script from the tables in `results_private/reports/` and saved to `results_private/figures/`, which is not tracked by git until there is permission to publish summary results. What each figure shows is fixed here; the conclusions are added when the results are released.

| Figure | What it shows |
|---|---|
| `fig4_interval_width` | Mean width of the 95% interval for Qini against the test sample size, one line per effect strength, with and without the spread from training; one panel per scenario |
| `fig7_coverage` | Share of intervals that cover the truth against the test sample size, for three intervals, with the simulation error and the 95% line. Upper row: truth A (this trained model); lower row: truth B (the method on average); one column per scenario; average over the uplift methods |
| `fig8_true_effect_by_score` | Mean true effect in ten groups of customers ordered by the score of each method (group 1 = highest score), scenario with the effect in a segment. Built from one trained model per method (the first repetition), not an average over trainings |
| `fig9_decisions` | How often the comparison by Qini on one test sample picks the truly better of two methods (T-LR and the response model), against the test sample size and the effect strength |
| `figS3_true_quality` | True Qini of every method in every scenario (truth B), with its spread over trainings |
| `figS4_coverage_by_date` | Coverage of truth B on every campaign date |
| `figS5_decisions_uplift_pair` | As figure 9, for two uplift methods (T-LR and T-GB) |

Figure 6 (scheme of the semi-synthetic experiment) is drawn by hand, not by the script.
