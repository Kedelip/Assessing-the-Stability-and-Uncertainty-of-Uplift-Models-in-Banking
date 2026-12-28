# All figures of the project. Each function takes result tables and returns a figure.
# Saving is done by scripts/make_figures.py: it calls every function twice,
# for slides (PNG, large font) and for the paper (PDF).

import matplotlib.pyplot as plt
import numpy as np

# ------------------------------------------------------------------
# One style for all figures
# ------------------------------------------------------------------
INK = "#0b0b0b"          # main text
INK_SOFT = "#52514e"     # axis labels
GRID = "#e6e5e1"         # grid: thin and pale, so that it does not compete with the data

# The colour is tied to the method family and is the same in every figure.
# The colours stay distinguishable for colour-blind readers: blue, vermilion and green
# from the Okabe-Ito palette, plus a darker purple that does not merge with the green.
# Baselines are grey. Besides colour, every method has its own marker and line type,
# so the figure is readable in black-and-white print as well.
# T-LR and T-GB belong to one family: same colour, the boosting variant is dashed
# with a hollow marker.
METHOD_STYLE = {
    "Random":      dict(color="#9a9993", linestyle=(0, (4, 3)), marker=None, hollow=False),
    "Response-LR": dict(color="#3d3d3a", linestyle=(0, (1, 1.5)), marker=None, hollow=False),
    "T-LR":        dict(color="#D55E00", linestyle="-", marker="s", hollow=False),
    "CT-LR":       dict(color="#009E73", linestyle="-", marker="^", hollow=False),
    "S-GB":        dict(color="#0072B2", linestyle="-", marker="o", hollow=False),
    "T-GB":        dict(color="#D55E00", linestyle=(0, (5, 2)), marker="s", hollow=True),
    "URF":         dict(color="#AA4499", linestyle="-", marker="D", hollow=False),
}
METHOD_LABEL = {
    "Random": "Random targeting",
    "Response-LR": "Response model (LR)",
    "T-LR": "Two models, T (LR)",
    "CT-LR": "Class transformation (LR)",
    "S-GB": "Single model, S (boosting)",
    "T-GB": "Two models, T (boosting)",
    "URF": "Uplift random forest",
}
# The two sources of spread are not methods, so they get their own colours
SOURCE_STYLE = {
    "sd_test": dict(color="#52514e", label="test sample (model frozen)"),
    "sd_train": dict(color="#E69F00", label="training (test set frozen)"),
}

# Two modes: the same figure for slides and for the paper
MODES = {
    "slides": dict(ext="png", figsize=(8.0, 4.5), font=14),
    "paper": dict(ext="pdf", figsize=(6.0, 3.6), font=9),
}


def style(mode):
    """Matplotlib settings for the mode 'slides' or 'paper'."""
    m = MODES[mode]
    return {
        "figure.figsize": m["figsize"], "figure.dpi": 100, "savefig.dpi": 300,
        "savefig.bbox": "tight", "figure.facecolor": "white", "axes.facecolor": "white",
        "font.family": "DejaVu Sans", "font.size": m["font"],
        "axes.labelsize": m["font"], "xtick.labelsize": m["font"] - 1,
        "ytick.labelsize": m["font"] - 1, "legend.fontsize": m["font"] - 1,
        "text.color": INK, "axes.labelcolor": INK_SOFT,
        "xtick.color": INK_SOFT, "ytick.color": INK_SOFT,
        "axes.edgecolor": "#b5b4ae", "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "lines.linewidth": 2.0, "lines.markersize": 6,
        "legend.frameon": False,
        "pdf.fonttype": 42,          # fonts are embedded in the PDF, journals require this
    }


# ------------------------------------------------------------------
# Figure 1. Qini curves of the methods
# ------------------------------------------------------------------
def fig_qini_curves(curves):
    """curves: table qini_curves.csv (method, share, extra_visits)."""
    fig, ax = plt.subplots()
    total = curves["extra_visits"][curves["share"] == 1.0].iloc[0]   # common end point of all curves

    # in theory random targeting gives a straight line from zero to the common end point
    ax.plot([0, 100], [0, total], label=METHOD_LABEL["Random"],
            color=METHOD_STYLE["Random"]["color"], linestyle=METHOD_STYLE["Random"]["linestyle"])

    for method, part in curves.groupby("method", sort=False):
        if method == "Random":
            continue
        st = METHOD_STYLE[method]
        ax.plot(part["share"] * 100, part["extra_visits"], label=METHOD_LABEL[method],
                color=st["color"], linestyle=st["linestyle"], marker=st["marker"],
                markevery=(5, 10), markeredgewidth=1.2,
                markerfacecolor="white" if st["hollow"] else st["color"],
                markeredgecolor=st["color"] if st["hollow"] else "white")

    ax.set_xlabel("Share of customers targeted, ranked by method score, %")
    ax.set_ylabel("Incremental visits\n(cumulative)")
    ax.set_xlim(0, 100)
    ax.set_ylim(bottom=0)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))     # legend on the right, outside the plot
    return fig


# ------------------------------------------------------------------
# Figure 2. Spread of Qini over the splits
# ------------------------------------------------------------------
def fig_cv_spread(cv_metrics):
    """cv_metrics: table cv_metrics.csv (method, repeat, fold, qini, ...)."""
    fig, ax = plt.subplots()
    methods = list(dict.fromkeys(cv_metrics["method"]))       # same order as in the table
    rng = np.random.default_rng(0)                            # vertical jitter of the points

    for pos, method in enumerate(methods):
        values = cv_metrics.loc[cv_metrics["method"] == method, "qini"].to_numpy()
        st = METHOD_STYLE[method]
        color = st["color"]
        # each point is one split
        ax.scatter(values, pos + rng.uniform(-0.16, 0.16, len(values)), s=14,
                   facecolors="white" if st["hollow"] else color, edgecolors=color,
                   alpha=0.6 if st["hollow"] else 0.45,
                   linewidths=0.9 if st["hollow"] else 0, zorder=2)
        # box: middle 50% of the splits, line inside: median, whiskers: full range
        line = "--" if st["hollow"] else "-"
        ax.boxplot(values, positions=[pos], vert=False, widths=0.5, whis=(0, 100),
                   showfliers=False, zorder=3,
                   boxprops=dict(color=color, linewidth=1.4, linestyle=line),
                   whiskerprops=dict(color=color, linewidth=1.2, linestyle=line),
                   capprops=dict(color=color, linewidth=1.2),
                   medianprops=dict(color=INK, linewidth=1.6))

    ax.axvline(0, color=INK_SOFT, linewidth=1.0, zorder=1)    # Qini = 0: no better than random targeting
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels([METHOD_LABEL[m] for m in methods])
    ax.invert_yaxis()                                         # first method on top
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Qini coefficient on one split (0 = random targeting)")
    return fig


def fig_cv_spread_mens(robustness_cv_metrics):
    """Supplementary figure: the same plot as figure 2 for the men's e-mail."""
    table = robustness_cv_metrics
    return fig_cv_spread(table[table["variant"] == "mens_email"])


# ------------------------------------------------------------------
# Supplementary figure S2. Effect of each e-mail in simple subgroups
# ------------------------------------------------------------------
SUBGROUP_LABEL = {"mens": "Bought men's items", "womens": "Bought women's items",
                  "newbie": "New customer", "channel": "Channel", "zip_code": "Area",
                  "recency_group": "Months since last purchase"}
SETTING_LABEL = {"womens": "Women's e-mail", "mens": "Men's e-mail"}


def fig_subgroup_effects(subgroups, effects):
    """subgroups: diagnostics_subgroups.csv, effects: diagnostics_effect.csv."""
    width, height = plt.rcParams["figure.figsize"]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(width, height * 1.35))

    first = subgroups[subgroups["setting"] == "womens"]
    yes_no = {"0": "no", "1": "yes"}
    labels = [f"{SUBGROUP_LABEL[f]}: {yes_no.get(str(l), l)}" for f, l in zip(first["feature"], first["level"])]
    pos = np.arange(len(labels))

    for ax, setting in zip(axes, ["womens", "mens"]):
        part = subgroups[subgroups["setting"] == setting]
        average = effects.loc[effects["setting"] == setting, "effect"].iloc[0] * 100
        # dashed line: average effect of this e-mail over all customers
        ax.axvline(average, color=INK_SOFT, linestyle=(0, (4, 3)), linewidth=1.2, zorder=1)
        # point: effect in the subgroup; bar: 95% interval (1.96 standard errors each way)
        ax.errorbar(part["effect"] * 100, pos, xerr=1.96 * part["se"] * 100, fmt="o",
                    color=INK, ecolor=INK_SOFT, elinewidth=1.4, capsize=3, markersize=5, zorder=3)
        ax.set_title(SETTING_LABEL[setting], fontsize=plt.rcParams["font.size"], color=INK)
        ax.set_xlim(-1, 13)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(pos)
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    fig.supxlabel("Effect of the e-mail on the visit rate, percentage points (dashed line: average effect)",
                  fontsize=plt.rcParams["axes.labelsize"], color=INK_SOFT)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------
# Figure 3. Spread from the test sample versus spread from training
# ------------------------------------------------------------------
def fig_spread_sources(spread):
    """spread: table spread_sources.csv (method, qini, sd_test, sd_train)."""
    fig, ax = plt.subplots()
    methods = list(spread["method"])
    pos = np.arange(len(methods))
    height = 0.34

    for shift, column in [(-height / 2 - 0.02, "sd_test"), (height / 2 + 0.02, "sd_train")]:
        st = SOURCE_STYLE[column]
        bars = ax.barh(pos + shift, spread[column], height=height, color=st["color"], label=st["label"])
        ax.bar_label(bars, fmt="%.4f", padding=4, color=INK_SOFT,
                     fontsize=plt.rcParams["font.size"] - 2)

    ax.set_yticks(pos)
    ax.set_yticklabels([METHOD_LABEL[m] for m in methods])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, spread[["sd_test", "sd_train"]].to_numpy().max() * 1.22)
    ax.set_xlabel("Standard deviation of the Qini coefficient")
    ax.legend(title="Source of spread", loc="upper center", bbox_to_anchor=(0.5, -0.22),
              ncol=1, alignment="left")
    return fig


# ------------------------------------------------------------------
# Figures of part 2 (intervals and their coverage)
# ------------------------------------------------------------------
# Colours of the three intervals: grey = test sample only (as in figure 3),
# blue = half-sample, orange = with the spread from training (as in figure 3).
INTERVAL_STYLE = {
    "plain": dict(color="#52514e", marker="o", label="bootstrap of the test sample"),
    "half": dict(color="#0072B2", marker="s", label="half-sample bootstrap"),
    "train": dict(color="#E69F00", marker="D", label="with the spread from training"),
}
TRUTH_STYLE = {
    "a": dict(color="#52514e", marker="o", label="truth A: this trained model"),
    "b": dict(color="#E69F00", marker="s", label="truth B: the method on average"),
}
# Effect strength: one hue from light to dark, plus different markers
STRENGTH_COLORS = ["#9ecae1", "#4292c6", "#084594"]
STRENGTH_MARKERS = ["o", "s", "^"]
SCENARIO_LABEL = {"even": "Even effect", "grows": "Grows with baseline",
                  "segment": "Effect in a segment", "negative": "Negative for some"}
GROUP = "uplift methods"


def _main_grid(table):
    """Rows of the main date, main training size and main share (effect strength may vary)."""
    main = table[table["main"]].iloc[0]
    keep = (table["date"] == main["date"]) & (table["n_train"] == main["n_train"]) & (table["share"] == main["share"])
    return table[keep]


def _panels(names, sharey=True):
    """One small plot per scenario, in a row."""
    width, height = plt.rcParams["figure.figsize"]
    fig, axes = plt.subplots(1, len(names), sharey=sharey, figsize=(width * max(1, len(names) / 2.2), height))
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names):
        ax.set_title(SCENARIO_LABEL.get(name, name), fontsize=plt.rcParams["font.size"], color=INK)
    return fig, axes


def _scenarios(table):
    return [s for s in SCENARIO_LABEL if s in set(table["scenario"])]


def _legend_below(fig, ax, title=None, ncol=3):
    """One legend under the figure; entries are collected from all panels, each label once."""
    entries = {}
    for panel in fig.axes:
        for handle, label in zip(*panel.get_legend_handles_labels()):
            entries.setdefault(label, handle)
    fig.legend(entries.values(), entries.keys(), title=title, loc="upper center",
               bbox_to_anchor=(0.5, 0.02), ncol=ncol)


def fig_interval_width(coverage):
    """Figure 4. coverage: bank_coverage.csv. Width of the Qini interval against the test size."""
    data = _main_grid(coverage)
    data = data[(data["metric"] == "qini") & (data["method"] == GROUP) & data["interval"].isin(["plain", "train"])]
    names = _scenarios(data)
    fig, axes = _panels(names)
    for ax, scenario in zip(axes, names):
        part = data[data["scenario"] == scenario]
        for i, strength in enumerate(sorted(part["strength"].unique())):
            for interval, line in [("plain", "-"), ("train", (0, (4, 2)))]:
                rows = part[(part["strength"] == strength) & (part["interval"] == interval)].sort_values("n_test")
                ax.plot(rows["n_test"], rows["mean_width"], color=STRENGTH_COLORS[i % 3], linestyle=line,
                        marker=STRENGTH_MARKERS[i % 3],
                        label=f"strength {strength:.2f}, " + ("test sample only" if interval == "plain" else "with training"))
        ax.set_xscale("log")
        ax.set_xticks(sorted(part["n_test"].unique()))
        ax.set_xticklabels([str(n) for n in sorted(part["n_test"].unique())])
        ax.minorticks_off()
        ax.set_xlabel("Test sample size")
    axes[0].set_ylabel("Width of the 95% interval for Qini")
    _legend_below(fig, axes[-1], ncol=2)
    return fig


def fig_pair_intervals(pairs):
    """Figure 5. pairs: intervals_pairs.csv (Hillstrom). Difference of two methods with three intervals."""
    data = pairs[pairs["metric"] == "qini"].reset_index(drop=True)
    fig, ax = plt.subplots()
    pos = np.arange(len(data))
    ax.axvline(0, color=INK_SOFT, linewidth=1.0, zorder=1)
    for shift, (name, st) in zip([-0.22, 0.0, 0.22], INTERVAL_STYLE.items()):
        low, high = data[f"low_{name}"], data[f"high_{name}"]
        ax.errorbar(data["difference"], pos + shift, xerr=[data["difference"] - low, high - data["difference"]],
                    fmt=st["marker"], color=st["color"], capsize=3, markersize=5, label=st["label"], zorder=3)
    ax.set_yticks(pos)
    ax.set_yticklabels([p.replace(" - ", " minus ") for p in data["pair"]])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Difference in Qini (unnormalized) with a 95% interval")
    ax.legend(title="Interval", loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, alignment="left")
    return fig


def fig_coverage(coverage):
    """Figure 7. coverage: bank_coverage.csv. Coverage of three intervals for two definitions of the truth.

    Upper row: truth A (this trained model), lower row: truth B (the method on average).
    Horizontal axis: test sample size. Average over the uplift methods, main configurations.
    """
    data = coverage[coverage["main"] & (coverage["metric"] == "qini") & (coverage["method"] == GROUP)]
    names, sizes = _scenarios(data), sorted(data["n_test"].unique())
    width, height = plt.rcParams["figure.figsize"]
    fig, axes = plt.subplots(2, len(names), sharex=True, sharey=True, squeeze=False,
                             figsize=(width * max(1, len(names) / 2.2), height * 1.6))
    pos = np.arange(len(sizes))
    for row, (truth, title) in enumerate([("a", "truth A:\nthis trained model"), ("b", "truth B:\nthe method on average")]):
        for ax, scenario in zip(axes[row], names):
            part = data[data["scenario"] == scenario]
            ax.axhline(0.95, color=INK_SOFT, linestyle=(0, (4, 3)), linewidth=1.2, zorder=1)
            for shift, (interval, st) in zip([-0.15, 0.0, 0.15], INTERVAL_STYLE.items()):
                line = part[part["interval"] == interval].set_index("n_test").reindex(sizes)
                ax.errorbar(pos + shift, line[f"coverage_{truth}"], yerr=1.96 * line[f"mc_error_{truth}"],
                            marker=st["marker"], color=st["color"], capsize=3, markersize=5, linewidth=1.5,
                            label=st["label"], zorder=3)
            ax.set_xticks(pos)
            ax.set_xticklabels([str(n) for n in sizes])
            ax.grid(axis="x", visible=False)
            if row == 0:
                ax.set_title(SCENARIO_LABEL.get(scenario, scenario), fontsize=plt.rcParams["font.size"], color=INK)
            else:
                ax.set_xlabel("Test sample size")
        axes[row][0].set_ylabel("Share of intervals\nthat cover " + title)
    axes[0][0].set_ylim(top=1.005)                   # a share cannot be above 1
    fig.tight_layout()
    _legend_below(fig, axes[-1][-1], ncol=3)
    return fig


def fig_deciles(deciles):
    """Figure 8. deciles: bank_deciles.csv. True effect in ten groups of customers ordered by score."""
    scenario = "segment" if "segment" in set(deciles["scenario"]) else deciles["scenario"].iloc[0]
    data = deciles[deciles["scenario"] == scenario]
    fig, ax = plt.subplots()
    for method, st in METHOD_STYLE.items():
        rows = data[data["method"] == method].sort_values("group")
        if len(rows):
            ax.plot(rows["group"], rows["mean_true_effect"] * 100, color=st["color"], linestyle=st["linestyle"],
                    marker=st["marker"], markerfacecolor="white" if st["hollow"] else st["color"],
                    label=METHOD_LABEL[method])
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Tenth of customers by score (1 = highest scores)")
    ax.set_ylabel("True effect, percentage points")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    return fig


def _fig_decisions(pairs, pair):
    data = _main_grid(pairs)
    data = data[(data["metric"] == "qini") & (data["pair"] == pair)]
    names = _scenarios(data)
    fig, axes = _panels(names)
    for ax, scenario in zip(axes, names):
        part = data[data["scenario"] == scenario]
        ax.axhline(0.5, color=INK_SOFT, linestyle=(0, (4, 3)), linewidth=1.2, zorder=1)
        for i, strength in enumerate(sorted(part["strength"].unique())):
            rows = part[part["strength"] == strength].sort_values("n_test")
            ax.errorbar(rows["n_test"], rows["picks_truly_better"], yerr=1.96 * rows["mc_error_picks"],
                        color=STRENGTH_COLORS[i % 3], marker=STRENGTH_MARKERS[i % 3], capsize=3,
                        label=f"effect strength {strength:.2f}")
        ax.set_xscale("log")
        ax.set_xticks(sorted(part["n_test"].unique()))
        ax.set_xticklabels([str(n) for n in sorted(part["n_test"].unique())])
        ax.minorticks_off()
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Test sample size")
    axes[0].set_ylabel("Share of test samples where the\ntruly better method has the higher Qini")
    _legend_below(fig, axes[-1])
    return fig


def fig_decisions(pairs):
    """Figure 9. pairs: bank_pairs.csv. How often the comparison by Qini picks the truly better method."""
    return _fig_decisions(pairs, "T-LR - Response-LR")


def fig_decisions_uplift_pair(pairs):
    """Supplementary figure S5. The same as figure 9 for two uplift methods."""
    return _fig_decisions(pairs, "T-LR - T-GB")


def fig_true_quality(truth):
    """Supplementary figure S3. truth: bank_truth.csv. True Qini of every method in every scenario."""
    data = truth[truth["main"] & (truth["metric"] == "qini")]
    names = _scenarios(data)
    fig, axes = _panels(names, sharey=True)
    methods = list(METHOD_STYLE)
    for ax, scenario in zip(axes, names):
        part = data[data["scenario"] == scenario].set_index("method").loc[methods]
        ax.axvline(0, color=INK_SOFT, linewidth=1.0, zorder=1)
        for pos, method in enumerate(methods):
            st = METHOD_STYLE[method]
            ax.errorbar(part.loc[method, "truth_b"], pos, xerr=part.loc[method, "sd_over_trainings"],
                        fmt=st["marker"] or "o", color=st["color"], capsize=3,
                        markerfacecolor="white" if st["hollow"] else st["color"])
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("True Qini")
    axes[0].set_yticks(range(len(methods)))
    axes[0].set_yticklabels([METHOD_LABEL[m] for m in methods])
    axes[0].invert_yaxis()
    return fig


def fig_coverage_by_date(coverage):
    """Supplementary figure S4. coverage: bank_coverage.csv. Coverage of truth B on every campaign date."""
    main = coverage[coverage["main"]].iloc[0]
    data = coverage[(coverage["metric"] == "qini") & (coverage["method"] == GROUP)
                    & (coverage["strength"] == main["strength"]) & (coverage["share"] == main["share"])
                    & (coverage["n_train"] == main["n_train"]) & coverage["interval"].isin(["plain", "train"])]
    sizes = sorted(data["n_test"].unique())
    data = data[data["n_test"] == sizes[-2 if len(sizes) > 1 else -1]]
    names = _scenarios(data)
    fig, axes = _panels(names)
    for ax, scenario in zip(axes, names):
        part = data[data["scenario"] == scenario]
        dates = sorted(part["date"].unique())
        ax.axhline(0.95, color=INK_SOFT, linestyle=(0, (4, 3)), linewidth=1.2, zorder=1)
        for shift, interval in zip([-0.12, 0.12], ["plain", "train"]):
            rows = part[part["interval"] == interval].set_index("date").reindex(dates)
            st = INTERVAL_STYLE[interval]
            ax.errorbar(np.arange(len(dates)) + shift, rows["coverage_b"], yerr=1.96 * rows["mc_error_b"],
                        fmt=st["marker"], color=st["color"], capsize=3, label=st["label"])
        ax.set_xticks(np.arange(len(dates)))
        ax.set_xticklabels([d[:7] for d in dates], rotation=45, ha="right")
        ax.set_xlim(-0.5, len(dates) - 0.5)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Share of intervals that cover truth B")
    _legend_below(fig, axes[-1], title="Campaign date on the horizontal axis", ncol=2)
    return fig
