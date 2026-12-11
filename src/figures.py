"""Build the portfolio figures from the archived aggregate CSVs."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd


INK = "#162D44"
SECONDARY = "#53667C"
GRID = "#DBE5ED"
PAPER = "#FFFFFF"
NAVY = "#24579A"
TEAL = "#087B70"
GRAY = "#656F7B"
VIOLET = "#7A5A9B"
AMBER = "#A45314"
RED = "#9C4936"
POLICIES = {
    "primary_ebm": ("First-stage EBM", GRAY, "o", ":"),
    "expanded_ebm": ("Expanded EBM", NAVY, "s", "-"),
    "evolutionary": ("Evolved rules", TEAL, "o", "-"),
    "greedy": ("Greedy rules", AMBER, "^", "--"),
    "simple": ("Single rule", RED, "v", ":"),
    "second_stage": ("Residual logistic", VIOLET, "D", "--"),
    "random_mean": ("Random mean", GRAY, "x", "--"),
    "evolutionary_max1": ("Single-rule limit", RED, "v", ":"),
    "evolutionary_max2": ("Two-rule limit", VIOLET, "D", "--"),
}
CORE_BUDGETS = (0.0025, 0.005)


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "axes.labelcolor": INK,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "text.color": INK,
        "xtick.color": SECONDARY,
        "ytick.color": SECONDARY,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "lines.solid_capstyle": "round",
    })


def canvas(columns=1, *, height=5.0, left=0.12, right=0.965, bottom=0.24, top=0.73, wspace=0.34):
    fig, axes = plt.subplots(1, columns, figsize=(11.2, height), squeeze=False)
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom, wspace=wspace)
    return fig, axes.ravel()


def save(fig, axes, path, *, scope, title, summary, source, legend=False, legend_y=0.82):
    fig.text(0.05, 0.953, scope.upper(), color=TEAL, weight="bold", fontsize=9.3, va="top")
    fig.text(0.05, 0.889, title, fontsize=22, weight="bold", va="top")
    fig.text(0.05, 0.81, summary, fontsize=10.2, color=SECONDARY, va="top")
    fig.text(0.05, 0.045, source, fontsize=8.6, color=SECONDARY, va="bottom")
    if legend:
        handles = {}
        for ax in axes:
            for handle, name in zip(*ax.get_legend_handles_labels()):
                handles.setdefault(name, handle)
        fig.legend(handles.values(), handles.keys(), loc="upper left", bbox_to_anchor=(0.043, legend_y),
                   frameon=False, ncol=min(4, len(handles)), fontsize=9.0, columnspacing=1.7)
    fig.savefig(path, dpi=240, facecolor=PAPER, metadata={"Software": "Matplotlib"})
    plt.close(fig)


def source_table(root, path, columns):
    file = root / path
    if not file.is_file():
        raise FileNotFoundError(f"Figure input is missing: {path}. Restore the archived aggregate table.")
    frame = pd.read_csv(file)
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing figure fields: {', '.join(missing)}")
    return frame


def fixed(frame, mode, *, core=False):
    subset = frame[(frame["mode"] == mode) & (frame["scenario"] == "fixed_extra")]
    if core:
        subset = subset[subset["extra_rate"].isin(CORE_BUDGETS)]
    return subset


def row_at(frame, policy, budget):
    rows = frame.loc[frame["policy"].eq(policy) & np.isclose(frame["extra_rate"], budget)]
    if len(rows) != 1:
        raise ValueError(f"Expected one aggregate row for {policy} at {budget:.2%}, got {len(rows)}")
    return rows.iloc[0]


def budget_label(rate):
    return f"+{rate:.2%}"


def fmt_signed(value):
    return f"{value:+.0f}".replace("-", "−") if value else "0"


def policy_style(policy):
    return POLICIES[policy]


def grid(ax, axis):
    ax.grid(axis=axis, visible=True)


def baseline_figure(baseline, output):
    labels = {
        "EBM": "Explainable Boosting\nMachine",
        "XGBoost": "XGBoost",
        "LogisticRegression": "Logistic regression",
        "DecisionTree_d5": "Decision tree (depth 5)",
    }
    b = baseline.sort_values("pr_auc", ascending=True)
    y = np.arange(len(b))
    fig, axes = canvas(2, height=4.85, left=0.225, bottom=0.20, top=0.669)
    for ax, column, title, xmax, gap in zip(
        axes, ["pr_auc", "roc_auc"], ["Average precision", "ROC AUC"], [0.13, 1.12], [0.004, 0.026]
    ):
        values = b[column].to_numpy()
        colors = [TEAL if key == "EBM" else NAVY for key in b["model"]]
        ax.barh(y, values, height=0.49, color=colors, alpha=0.93)
        ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=11)
        ax.set_xlabel("Score")
        ax.set_xlim(0, xmax)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        ax.set_yticks(y, labels=[labels[key] for key in b["model"]] if ax is axes[0] else [""] * len(b))
        ax.tick_params(axis="y", pad=12)
        for ypos, value in zip(y, values):
            ax.text(value + gap, ypos, f"{value:.4f}", va="center", weight="bold", fontsize=10)
        grid(ax, "x")
    dataset = f"Month 7 out-of-time holdout · {int(b.n_test.iloc[0]):,} applications · {int(b.n_fraud.iloc[0]):,} fraud cases."
    save(fig, axes, output / "01_baseline_benchmarks.png", scope="Historical benchmark",
         title="Conventional fraud models", summary=dataset, source="Source: results/historical/baseline_benchmarks.csv")


def frontier_figure(corrected, output):
    frame = fixed(corrected, "corrected")
    fig, axes = canvas(2, height=5.75, top=0.60, left=0.10, right=0.96, bottom=0.19)
    for ax, metric, title in zip(
        axes, ("tp", "incremental_precision"), ("Total fraud captured", "Precision in the added queue")
    ):
        for key in ("expanded_ebm", "evolutionary", "greedy", "simple", "second_stage", "random_mean"):
            series = frame[frame["policy"].eq(key)].sort_values("review_rate")
            if key == "expanded_ebm" and metric == "tp":
                first = frame[frame["policy"].eq("primary_ebm")].iloc[:1]
                series = pd.concat([first, series], ignore_index=True)
            label, color, marker, line = policy_style(key)
            emphasis = 2.55 if key in {"expanded_ebm", "evolutionary"} else 1.35
            ax.plot(series["review_rate"], series[metric], color=color, marker=marker, ms=4.8,
                    lw=emphasis, linestyle=line, label=label, zorder=3 if emphasis > 2 else 2)
        ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=11)
        ax.set_xlabel("Total applications reviewed")
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=2))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        grid(ax, "both")
    axes[0].set_ylabel("Fraud cases")
    axes[1].set_ylabel("Fraud share of extra reviews")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    axes[1].set_ylim(bottom=0)
    save(fig, axes, output / "02_matched_budget_frontier.png", scope="Leakage-corrected evaluation",
         title="Fraud capture at matched review counts",
         summary="All policies use the same first-stage EBM scores and the same extra review count within each budget.",
         source="Source: results/corrected/matched_budget_results.csv · Three pooled test months", legend=True, legend_y=0.76)


def replay_figure(historical, corrected, output):
    cases = [
        ("Historical replay · realized volume",
         historical[historical["scenario"].eq("exact_historical_volume")]),
        ("Corrected run · fixed capacity", fixed(corrected, "corrected")),
    ]
    fig, axes = canvas(2, height=5.35, top=0.622, bottom=0.23, left=0.105, right=0.97)
    ymax = max(float(row_at(f, key, rate)["extra_tp"]) for _, f in cases
               for rate in CORE_BUDGETS for key in ("evolutionary", "expanded_ebm"))
    for ax, (title, frame) in zip(axes, cases):
        for key, offset in (("evolutionary", -0.165), ("expanded_ebm", 0.165)):
            label, color, _, _ = policy_style(key)
            values = [row_at(frame, key, rate)["extra_tp"] for rate in CORE_BUDGETS]
            bars = ax.bar(np.arange(len(CORE_BUDGETS)) + offset, values, color=color, width=0.30, label=label)
            ax.bar_label(bars, labels=[f"{value:,.0f}" for value in values], padding=5, weight="bold", fontsize=10)
        ax.set_title(title, loc="left", fontsize=12.25, weight="bold", pad=10)
        ax.set_xticks(range(len(CORE_BUDGETS)),
                      [f"{budget_label(rate)} nominal\n{row_at(frame, 'evolutionary', rate)['extra_reviews']:,.0f} extra reviews"
                       for rate in CORE_BUDGETS])
        ax.tick_params(axis="x", pad=8)
        ax.set_ylim(0, 1.16 * ymax)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        grid(ax, "y")
    axes[0].set_ylabel("Additional fraud cases")
    save(fig, axes, output / "03_historical_vs_corrected.png", scope="Protocol comparison",
         title="What did the additional reviews find?",
         summary="Compare the two policies within each pair. The panels use different first-stage policies and review counts.",
         source="Sources: historical and corrected matched_budget_results.csv · Pooled counts", legend=True, legend_y=0.755)


def uncertainty_figure(historical, corrected, output):
    history_actual = historical[historical["scenario"].eq("exact_historical_volume")]
    blocks = [
        ("Replay · realized", history_actual, AMBER),
        ("Replay · fixed", fixed(historical, "historical_replay"), RED),
        ("Corrected · fixed", fixed(corrected, "corrected"), TEAL),
    ]
    fig, axes = canvas(height=5.55, left=0.235, right=0.80, bottom=0.20, top=0.729)
    ax = axes[0]
    y = [5, 4, 2.5, 1.5, 0, -1]
    labels = []
    i = 0
    minimum, maximum = 0, 0
    for block, frame, color in blocks:
        for rate in CORE_BUDGETS:
            row = row_at(frame, "evolutionary", rate)
            point = row["delta_tp_vs_expanded"]
            low, high = row["delta_tp_ci_low"], row["delta_tp_ci_high"]
            minimum, maximum = min(minimum, low), max(maximum, high)
            ax.hlines(y[i], low, high, color=color, linewidth=2.35)
            ax.scatter(point, y[i], color=color, s=48, zorder=3)
            ax.text(1.033, y[i], f"{fmt_signed(point)}  [{fmt_signed(low)}, {fmt_signed(high)}]",
                    transform=ax.get_yaxis_transform(), color=color, va="center", fontsize=10, weight="bold")
            labels.append(f"{block}  {budget_label(rate)}")
            i += 1
    ax.axvline(0, color=SECONDARY, linewidth=1.05)
    ax.set_xlim(minimum - 14, maximum + 8)
    ax.set_ylim(-1.65, 5.65)
    ax.set_yticks(y, labels=labels)
    ax.set_xlabel("Fraud cases caught by evolved rules minus expanded EBM")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.tick_params(axis="y", pad=8)
    grid(ax, "x")
    save(fig, axes, output / "04_paired_uncertainty.png", scope="Paired comparison",
         title="Capture differences and uncertainty",
         summary="Intervals show paired 95% bootstrap uncertainty, conditional on the selected policies and observed months.",
         source="Sources: historical and corrected matched_budget_results.csv · Differences in pooled counts")


def coverage_figure(corrected, output):
    frame = fixed(corrected, "corrected")
    fig, axes = canvas(height=4.75, left=0.185, right=0.96, top=0.674, bottom=0.24)
    ax = axes[0]
    values = [row_at(frame, "evolutionary", rate) for rate in CORE_BUDGETS]
    evolved = [int(row["policy_only_tp"]) for row in values]
    expanded = [int(row["expanded_only_tp"]) for row in values]
    shared = [int(row["tp"] - row["policy_only_tp"]) for row in values]
    y = np.arange(len(CORE_BUDGETS))
    for counts, color, sign in ((evolved, TEAL, -1), (expanded, NAVY, 1)):
        ax.barh(y, sign * np.array(counts), color=color, height=0.48)
        for position, count in enumerate(counts):
            ax.text(sign * count * 0.5, position, str(count), color=PAPER,
                    va="center", ha="center", fontsize=12, weight="bold")
    ax.text(0.02, 1.04, "Evolved rules only", transform=ax.transAxes, color=TEAL, weight="bold", va="bottom")
    ax.text(0.98, 1.04, "Expanded EBM only", transform=ax.transAxes, color=NAVY, weight="bold", va="bottom", ha="right")
    ax.axvline(0, color=GRID, linewidth=1.05)
    limit = max(max(evolved), max(expanded)) * 1.08
    ax.set_xlim(-limit, limit)
    ax.set_ylim(len(y) - 0.52, -0.52)
    ax.set_xticks([])
    ax.set_yticks(y, [f"{budget_label(rate)} capacity\n{count:,} caught by both" for rate, count in zip(CORE_BUDGETS, shared)])
    ax.tick_params(axis="y", pad=12)
    ax.set_xlabel("Fraud cases caught by only one of the two policies")
    save(fig, axes, output / "05_complementary_coverage.png", scope="Leakage-corrected evaluation",
         title="Which fraud cases did each policy catch?",
         summary="Equal capacity can produce different alert queues. The bars count fraud cases uniquely captured by each policy.",
         source="Source: results/corrected/matched_budget_results.csv · Expanded EBM and evolved rules")


def complexity_figure(folds, output):
    frame = fixed(folds, "corrected", core=True)
    keys = ("evolutionary_max1", "evolutionary_max2", "greedy", "evolutionary")
    subset = frame[frame["policy"].isin(keys)].dropna(subset=["n_conditions"])
    fig, axes = canvas(2, height=5.2, left=0.105, right=0.96, top=0.62, bottom=0.21)
    ymin = min(subset["delta_tp_vs_expanded"].min(), 0) - 2
    ymax = max(subset["delta_tp_vs_expanded"].max(), 0) + 2
    xmax = int(subset["n_conditions"].max())
    for ax, rate in zip(axes, CORE_BUDGETS):
        rows = subset[subset["extra_rate"].eq(rate)]
        for key in keys:
            part = rows[rows["policy"].eq(key)]
            if part.empty:
                continue
            label, color, marker, _ = policy_style(key)
            ax.scatter(part["n_conditions"], part["delta_tp_vs_expanded"], color=color, marker=marker,
                       s=52, linewidth=0.65, edgecolors=PAPER, alpha=0.92, label=label)
        ax.axhline(0, color=SECONDARY, linewidth=0.9)
        ax.set_title(f"{budget_label(rate)} capacity", loc="left", fontsize=13, weight="bold", pad=8)
        ax.set_ylim(ymin, ymax)
        ax.set_xlim(0.5, xmax + 0.5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.set_xlabel("Predicates in selected rules")
        grid(ax, "both")
    axes[0].set_ylabel("Fraud cases vs expanded EBM")
    save(fig, axes, output / "06_rule_complexity.png", scope="Leakage-corrected evaluation",
         title="More predicates did not ensure better capture",
         summary="Each point represents a fitted fold and policy. Rule-set choices were made using validation data.",
         source="Source: results/corrected/fold_level_results.csv · Points at identical outcomes may overlap",
         legend=True, legend_y=0.75)


def fairness_figure(corrected, subgroups, output):
    frame = fixed(corrected, "corrected")
    group = fixed(subgroups, "corrected")
    group = group[group["aggregation"].eq("pooled") & np.isclose(group["extra_rate"], CORE_BUDGETS[-1])]
    fig, axes = canvas(3, height=5.65, left=0.093, right=0.965, top=0.649, bottom=0.19, wspace=0.44)
    y = np.arange(2)
    age_names = ["<=50", ">50"]
    bars = [("primary_ebm", -0.215), ("expanded_ebm", 0.0), ("evolutionary", 0.215)]
    for ax, metric, title, xlabel in zip(
        axes, ("review_rate", "fpr"), ("Review burden", "False-positive rate"),
        ("Applications reviewed", "Non-fraud applications reviewed")
    ):
        for policy, offset in bars:
            label, color, _, _ = policy_style(policy)
            rates = group[group["policy"].eq(policy)].set_index("age_group").loc[age_names, metric].to_numpy()
            artists = ax.barh(y + offset, rates, height=0.19, color=color, label=label)
            ax.bar_label(artists, labels=[f"{value:.2%}" for value in rates], padding=3, fontsize=8.1,
                         color=INK)
        ax.set_title(title, loc="left", fontsize=12.3, weight="bold", pad=9)
        ax.set_yticks(y, ["Age ≤50", "Age >50"] if ax is axes[0] else [""] * len(y))
        ax.set_ylim(1.55, -0.54)
        ax.set_xlim(0, 1.28 * group[metric].max())
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.set_xlabel(xlabel, fontsize=9.3)
        grid(ax, "x")

    work = axes[2]
    for policy, offset in (("expanded_ebm", -0.12), ("evolutionary", 0.12)):
        label, color, _, _ = policy_style(policy)
        counts = [row_at(frame, policy, rate)["reviews_per_extra_tp"] for rate in CORE_BUDGETS]
        artists = work.barh(y + offset, counts, height=0.21, color=color, label=label)
        work.bar_label(artists, labels=[f"{value:.2f}" for value in counts], padding=3, fontsize=8.5, color=INK)
    work.set_title("Reviewer workload", loc="left", fontsize=12.3, weight="bold", pad=9)
    work.set_yticks(y, [budget_label(rate) for rate in CORE_BUDGETS])
    work.set_ylim(1.55, -0.54)
    work.set_xlim(0, 9.2)
    work.set_xlabel("Extra reviews per added fraud", fontsize=9.3)
    work.xaxis.set_major_locator(MaxNLocator(nbins=4))
    grid(work, "x")
    save(fig, axes, output / "07_fairness_and_workload.png", scope="Leakage-corrected evaluation",
         title="How the review load was distributed",
         summary="Age-group rates use the +0.50% capacity point. Workload is reported at both primary budgets.",
         source="Sources: results/corrected/subgroup_results.csv and matched_budget_results.csv · Encoded BAF age bins",
         legend=True, legend_y=0.748)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Repository root containing archived results/")
    parser.add_argument("--output-dir", type=Path, help="Destination (defaults to figures/ under the repository root)")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    output = args.output_dir.resolve() if args.output_dir else root / "figures"
    output.mkdir(exist_ok=True, parents=True)
    style()

    baseline = source_table(root, "results/historical/baseline_benchmarks.csv",
                            ["model", "pr_auc", "roc_auc", "n_test", "n_fraud"])
    fields = ["mode", "scenario", "policy", "extra_rate", "tp", "extra_tp", "extra_reviews", "review_rate",
              "incremental_precision", "reviews_per_extra_tp", "delta_tp_vs_expanded", "policy_only_tp",
              "expanded_only_tp", "delta_tp_ci_low", "delta_tp_ci_high"]
    historical = source_table(root, "results/historical/matched_budget_results.csv", fields)
    corrected = source_table(root, "results/corrected/matched_budget_results.csv", fields)
    folds = source_table(root, "results/corrected/fold_level_results.csv",
                         ["mode", "scenario", "policy", "extra_rate", "n_conditions", "delta_tp_vs_expanded"])
    subgroups = source_table(root, "results/corrected/subgroup_results.csv",
                             ["mode", "scenario", "aggregation", "policy", "extra_rate", "age_group", "review_rate", "fpr"])
    baseline_figure(baseline, output)
    frontier_figure(corrected, output)
    replay_figure(historical, corrected, output)
    uncertainty_figure(historical, corrected, output)
    coverage_figure(corrected, output)
    complexity_figure(folds, output)
    fairness_figure(corrected, subgroups, output)


if __name__ == "__main__":
    main()

