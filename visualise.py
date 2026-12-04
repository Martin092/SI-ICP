import argparse
import copy
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde, f



def flatten(values):
    return np.asarray(values, dtype=float).reshape(-1)

def write_json(log, folder, name):
    with (folder / name).open("w", encoding="utf-8") as file:
        json.dump(log, file, indent=2)
        file.write("\n")


def summarise_statistic(nums):
    return {
        "mean": np.mean(nums),
        "var": np.var(nums)
    }

def _summarise_optional(values):
    """Summarise a list that may contain None; returns None if nothing to summarise."""
    present = [v for v in values if v is not None]
    return summarise_statistic(present) if present else None


def _summarise_model(models):
    """models: list of {"slope": ..., "intercept": ...} or None entries."""
    present = [m for m in models if m is not None]
    if not present:
        return None
    return {
        "slope": summarise_statistic([m["slope"] for m in present]),
        "intercept": summarise_statistic([m["intercept"] for m in present]),
    }


def summarise_direction(trials, direction):
    results = [t["results"][direction] for t in trials]
    return {
        "expected_reject": results[0]["expected_reject"],
        "rejection_rate": summarise_statistic([r["rejected_null"] for r in results]),
        "correct": summarise_statistic([r["correct"] for r in results]),
        "p_null": summarise_statistic([r["p_null"] for r in results]),
        "p_alt": _summarise_optional([r["p_alt"] for r in results]),
        "model_null": _summarise_model([r["model_null"] for r in results]),
        "model_alt": _summarise_model([r["model_alt"] for r in results]),
    }


def summarise_log(log, folder_path):
    summary = copy.deepcopy(log)  # don't destroy the caller's log
    for setting in summary["settings"]:
        trials = setting.pop("trials")
        setting["results"] = {
            direction: summarise_direction(trials, direction)
            for direction in ("x->y", "y->x")
        }

    write_json(summary, folder_path, "summary.json")
    return summary


def fitted_parameter(model, name):
    values = flatten(model[name])
    if values.size != 1:
        raise ValueError(f"Expected one {name} value, got {values.size}")
    return float(values[0])

def plot_regression(
        ax, 
        xs, ys, 
        xf, yf,
        xy_slope, xy_intercept, 
        yx_slope, yx_intercept,
        real_slope, real_intercept, 
        yx_direction
    ):

    pad_x = 0.05 * (xs.max() - xs.min() or 1.0)
    minx = min(xf[0] if xf is not None else float('inf'), xs.min()) - pad_x
    maxx = max(xf[0] if xf is not None else -float('inf'), xs.max()) + pad_x
    x_line = np.linspace(minx, maxx, 200)

    ax.scatter(xs, ys, s=10, alpha=0.4, color="gray", label="data")
    if xf is not None and yf is not None:
        ax.scatter(xf, yf, s=40, color="red", label="intervention", marker="*", zorder=10)


    label = "x->y" if not yx_direction else "y->x"
    ax.plot(x_line, xy_slope * x_line + xy_intercept, linewidth=2, label=f"null fit ({label})", linestyle="--")

    ax.plot(x_line, real_slope * x_line + real_intercept, linewidth=2, label="real model")

    # y -> x model: x = c*y + d, inverted to y = (x - d) / c so it lives on the same axes
    label = "x->y" if yx_direction else "y->x"
    if yx_slope != 0:
        ax.plot(x_line, x_line * yx_slope + yx_intercept, linewidth=2, linestyle="--", label=f"alt fit ({label})")
    else:
        # slope 0 means x is constant, i.e. a vertical line at x = d
        ax.axvline(yx_intercept, linewidth=2, linestyle="--", label="y → x fit")

    # keep the view on the data, since steep inverted lines can blow up the y-range
    pad = 0.05 * (ys.max() - ys.min() or 1.0)
    ax.set_ylim(min(ys.min(), yf[0] if yf is not None else float('inf')) - pad, max(yf[0] if yf is not None else -float('inf'), ys.max()) + pad)
    ax.set_xlim(minx, maxx)

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()



def plot_residuals(ax, residuals, residual_f, xf, yf, name, pval=None, color="tab:blue", kde=False):

    # histogram normalized so its area is 1, i.e. an empirical density
    counts, bins, _ = ax.hist(residuals, bins="auto", density=True,
            color=color, alpha=0.35, edgecolor="white", linewidth=0.5)

    y_top = counts.max()

    if xf and yf:
        # ax.scatter([residual_f], [0.05], color="red", s=40, marker="*")
        ax.vlines(residual_f, ymin=0, ymax=y_top, color="red", linestyle="--", label="faulty residual")

    grid = np.linspace(residuals.min(), residuals.max(), 300)

    # smooth density estimate of the residuals
    if residuals.std() > 0 and kde:
        ax.plot(grid, gaussian_kde(residuals)(grid),
                color=color, linewidth=2, label="KDE")

    ax.axvline(0, color="gray", linewidth=0.8, alpha=0.7)  # zero-residual reference

    mu, sigma = residuals.mean(), residuals.std()
    
    textstr = '\n'.join((
        r'$\mu=%.2f$' % (mu, ),
        r'$\sigma=%.2f$' % (sigma, )))

    if pval is not None:
        textstr += "\n" + r"p-value=%.3f" % (pval, )

    ax.text(0.1, 0.95, textstr, transform=ax.transAxes, fontsize=14,
        verticalalignment='top')

    ax.set_ylim(0, y_top * 1.15)

    ax.set_title(name, fontsize=15)
    ax.set_xlabel("residual")
    ax.set_ylabel("density")
    ax.set_yticks([])  # absolute density values rarely matter here
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(frameon=False, fontsize=12)

def plot_f_dist(ax, residuals, residual_f, name, alpha=0.05):
    statistic = residual_f / residuals.mean()
    crit_value = f.ppf(q=1-alpha, dfn=1, dfd=len(residuals))

    dfn, dfd = 1, len(residuals)

    x_max = max(statistic, crit_value) * 1.3
    grid = np.linspace(1e-3, x_max, 500)
    ys = f.pdf(grid, dfn, dfd)

    ax.plot(grid, ys,
            color="tab:orange", linewidth=2,
            label=f"F({dfn}, {dfd})")

    reject = grid >= crit_value
    ax.fill_between(grid[reject], 0, ys[reject], color="tab:red", alpha=0.25)

    # axvline spans the full axes height, so it doesn't depend on the pdf scale
    ax.axvline(statistic, color="blue", linestyle="--", label="test statistic")
    ax.axvline(crit_value, color="red", linestyle="--", label=f"critical value ({alpha})")

    ax.set_xlim(0, x_max)
    ax.set_ylim(0, f.pdf(0.1, dfn, dfd) * 1.1)

    ax.set_title(name, fontsize=15)
    ax.set_xlabel("residual")
    ax.set_ylabel("density")
    ax.set_yticks([])  # absolute density values rarely matter here
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(frameon=False, fontsize=12)

    
def compute_residuals(xs, ys, xf, yf, slope, intercept):
    residuals = (slope * xs + intercept - ys) ** 2
    if xf and yf:
        xf = xf[0]
        yf = yf[0]
        residual_f = (slope * xf + intercept - yf) ** 2

    return residuals, residual_f

def plot_trial(xs, ys, xf, yf, xy_slope, xy_intercept, yx_slope, yx_intercept,
               real_slope, real_intercept,
               p_null, p_alt,
               output_folder, kde, yx_direction, significance_level, filename="trial.png"):
    xs = np.asarray(xs).ravel()
    ys = np.asarray(ys).ravel()

    # sklearn's coef_ / intercept_ may be arrays, so reduce them to scalars
    xy_slope, xy_intercept = float(np.ravel(xy_slope)[0]), float(np.ravel(xy_intercept)[0])
    yx_slope, yx_intercept = float(np.ravel(yx_slope)[0]), float(np.ravel(yx_intercept)[0])

    fig, ax = plt.subplots(nrows=3, ncols=2, figsize=(11, 16))
    plot_regression(ax[0, 0], xs, ys, xf, yf, xy_slope, xy_intercept, yx_slope, yx_intercept, real_slope, real_intercept, yx_direction)

    residuals_real, residuals_faulty_real = compute_residuals(xs, ys, xf, yf, real_slope, real_intercept)
    plot_residuals(ax[0, 1], residuals_real, residuals_faulty_real, xf, yf, "Real residuals", kde=kde)

    residuals_xy, residuals_faulty_xy = compute_residuals(xs, ys, xf, yf, xy_slope, xy_intercept)
    plot_residuals(ax[1, 0], residuals_xy, residuals_faulty_xy, xf, yf, "null is X->Y", p_null, kde=kde)
    plot_f_dist(ax[2, 0], residuals_xy, residuals_faulty_xy, "F-dist under X->Y", alpha=significance_level)

    residuals_yx, residuals_faulty_yx = compute_residuals(xs, ys, xf, yf, yx_slope, yx_intercept)
    plot_residuals(ax[1, 1], residuals_yx, residuals_faulty_yx, xf, yf, "null is Y->X", p_alt, kde=kde)
    plot_f_dist(ax[2, 1], residuals_yx, residuals_faulty_yx, "F-dist under Y->X", alpha=significance_level)

    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    path = output_folder / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)  # avoids piling up open figures when called in a loop
    return path

def model_params(model, yx_direction):
    if yx_direction:
        a = model["slope"]
        b = model["intercept"]
        a = np.asarray(a)
        b = np.asarray(b)
        return 1 / a, -b / a
            
    return model["slope"], model["intercept"]

def visualise(log, folder, yx_direction, kde, max_per_class=10):
    folder = Path(folder)
    
    output_root = "plots" / folder / "plots"
    created = 0

    real_slope = log["meta"]["causal_model"]["slope"]
    real_intercept = log["meta"]["causal_model"]["intercept"]
    significance_level = log["meta"]["significance_level"]

    for setting in log["settings"]:
        setting_name = f"{setting['x_distribution']}_{setting['noise_distribution']}"
        setting_folder = output_root / setting_name

        correct = 0
        incorrect = 0

        for trial in setting["trials"]:
            if correct >= max_per_class and incorrect >= max_per_class:
                break

            result = trial["results"]["x->y"]
            if yx_direction:
                result = trial["results"]["y->x"]

            if result["correct"]:
                if correct >= max_per_class:
                    continue
                correct += 1
                label = "correct"
            else:
                if incorrect >= max_per_class:
                    continue
                incorrect += 1
                label = "incorrect"

            null_slope, null_intercept = model_params(result["model_null"], yx_direction)

            one_direction = result["model_alt"] is None
            if one_direction:
                alt_slope, alt_intercept = None, None
            else:
                alt_slope, alt_intercept = model_params(result["model_alt"], not yx_direction)

            data = trial["data"]
            plot_trial(
                data["x"], data["y"],
                data.get("x_f"), data.get("y_f"),
                null_slope, null_intercept,
                alt_slope, alt_intercept,
                real_slope, real_intercept,
                result["p_null"], result["p_alt"],
                setting_folder, kde, yx_direction, significance_level,
                filename=f"{label}_trial_{trial['trial']}.png",
            )
            created += 1

    print(f"Created {created} plots in {output_root}")

            


def setting_key(setting):
    return (setting["x_distribution"], setting["noise_distribution"])

DIRECTIONS = ["x->y", "y->x"]

def plot_success(summaries, output_path=None, show_errorbars=True, annotate=None):
    """
    summaries: list of loaded summary dicts (one per algorithm, named by meta.name).
    Settings are matched across algorithms by (x_distribution, noise_distribution),
    not by index, so the algorithms don't need identical setting orderings.
    """
    names = [s["meta"]["name"] for s in summaries]

    # union of settings, in order of first appearance
    keys = []
    for s in summaries:
        for st in s["settings"]:
            k = setting_key(st)
            if k not in keys:
                keys.append(k)

    n_alg, n_set = len(summaries), len(keys)
    if annotate is None:
        annotate = n_alg * n_set <= 30  # only print values when it stays readable

    # per algorithm / direction / setting: success rate and standard error
    rate = np.full((n_alg, len(DIRECTIONS), n_set), np.nan)
    sem = np.full_like(rate, np.nan)
    for a, s in enumerate(summaries):
        for st in s["settings"]:
            j = keys.index(setting_key(st))
            n = st.get("n_trials", s["meta"].get("trials", 1))
            for d, direction in enumerate(DIRECTIONS):
                rate[a, d, j] = st["success_rate"][direction]
                var = st["results"][direction]["correct"]["var"]
                sem[a, d, j] = np.sqrt(var / n)

    fig, axes = plt.subplots(
        nrows=len(DIRECTIONS), ncols=1, sharex=True, sharey=True,
        figsize=(max(8, 1.8 * n_set + 2), 8),
    )

    width = 0.8 / n_alg
    x = np.arange(n_set)
    colors = plt.get_cmap("tab10")(np.arange(n_alg))

    for d, (ax, direction) in enumerate(zip(axes, DIRECTIONS)):
        for a in range(n_alg):
            offset = (a - (n_alg - 1) / 2) * width
            bars = ax.bar(
                x + offset, rate[a, d], width * 0.92,
                yerr=sem[a, d] if show_errorbars else None,
                capsize=3, color=colors[a], label=names[a],
                edgecolor="white", linewidth=0.5,
                error_kw=dict(elinewidth=1, alpha=0.7),
            )
            if annotate:
                for bar, v in zip(bars, rate[a, d]):
                    if not np.isnan(v):
                        ax.annotate(
                            f"{v:.0%}", (bar.get_x() + bar.get_width() / 2, v),
                            xytext=(0, 4 if not show_errorbars else 8),
                            textcoords="offset points",
                            ha="center", va="bottom", fontsize=8,
                        )

        ax.set_title(f"Direction: {direction}", loc="left", fontsize=12, fontweight="bold")
        ax.set_ylabel("success rate")
        ax.set_ylim(0, 1.15)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.yaxis.grid(True, alpha=0.3)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(
        [f"X: {xd}\nN: {nd}" for xd, nd in keys], fontsize=9
    )
    axes[-1].set_xlabel("setting (X distribution / noise distribution)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(n_alg, 5),
               frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    return fig

def read_log(folder):
    folder_path = Path(folder)
    if folder_path.is_file():
        log_path = folder_path
    else:
        if not folder_path.exists():
            folder_path = Path("results") / folder
        log_path = folder_path if folder_path.name == "log.json" else folder_path / "log.json"

    log_path = Path(log_path)
    
    with log_path.open("r", encoding="utf-8") as log_file:
        log = json.load(log_file)

    return log, folder_path
        
def main():
    parser = argparse.ArgumentParser(description="Plot benchmark trials for one or more result folders")
    parser.add_argument(
        "folders",
        nargs="*",
        help="Folder names under results/, or paths to result folders or log.json files",
    )
    parser.add_argument(
        "--alt_correct",
        action="store_true",
        help="Visualize the algorithm in the setting where the alternative hypothesis is correct. The null has to be rejected in order for the correct causal order to be discovered.",
    )
    parser.add_argument(
        "--kde",
        action="store_true",
        help="Plot the distributions of the residuals using kernel density estimation (KDE).",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare all of the algorithms given as parameters. Note that if this is set to true, the other visualisations are not performed",
    )
    args = parser.parse_args()
    
    summaries = []
    folders = args.folders
    for folder in folders:
        log, folder_path = read_log(folder)
        if args.alt_correct:
            folder += "_alt_correct"
        else:
            folder += "_null_correct"

        if not args.compare:
            visualise(log, folder, args.alt_correct, args.kde)

        summary = summarise_log(log, folder_path)

        summaries.append(summary)

    if args.compare:
        plot_success(summaries, output_path="comparison.png")


if __name__ == "__main__":
    main()
 